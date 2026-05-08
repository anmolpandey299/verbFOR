"""
finetune.py

LoRA fine-tuning run for the Cheap Forgetting paper.
Configuration:
  - LoRA targets all 7 projections (q, k, v, o, gate, up, down)
  - Rank 32, alpha 64, dropout 0.05
  - AdamW optimizer, learning rate 5e-4, weight decay 0.01
  - 3 epochs, effective batch size 16
  - Cosine schedule with 5% linear warmup
  - Random seed 42

Saves LoRA adapter checkpoints at 25%, 50%, 75%, and 100% of total training steps.
Output directory: results/finetune/
"""

import json
import math
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

MODEL_NAME = "meta-llama/Llama-3.2-1B"
TRAIN_FILE = Path("./data/train.jsonl")
OUTPUT_DIR = Path("./results/finetune_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]

NUM_EPOCHS = 3
PER_DEVICE_BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05
LR_SCHEDULER = "cosine"
MAX_SEQ_LEN = 512
SEED = 42

CHECKPOINT_PCTS = [25, 50, 75, 100]


def load_train_dataset(tokenizer):
    print(f"Loading {TRAIN_FILE}...")
    texts = []
    with open(TRAIN_FILE) as f:
        for line in f:
            texts.append(json.loads(line)["text"])
    print(f"  {len(texts)} training sequences.")
    ds = Dataset.from_dict({"text": texts})

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"], truncation=True, max_length=MAX_SEQ_LEN, padding=False,
        )

    print("Tokenizing...")
    ds = ds.map(tokenize_fn, batched=True, remove_columns=["text"], num_proc=4)
    return ds


class PercentageCheckpointCallback(TrainerCallback):
    def __init__(self, percentages, total_steps, output_dir):
        self.percentages = sorted(percentages)
        self.total_steps = total_steps
        self.output_dir = Path(output_dir)
        self.targets = {
            pct: max(1, math.ceil(total_steps * pct / 100))
            for pct in self.percentages
        }
        self.saved = set()
        print(f"\nCheckpoint schedule:")
        for pct, step in sorted(self.targets.items()):
            print(f"  {pct}% -> step {step}")

    def on_step_end(self, args, state, control, **kwargs):
        for pct, target_step in self.targets.items():
            if pct in self.saved:
                continue
            if state.global_step >= target_step:
                self._save(pct, kwargs.get("model"))
                self.saved.add(pct)

    def _save(self, pct, model):
        path = self.output_dir / f"checkpoint-{pct}pct"
        print(f"\n[checkpoint] Saving {pct}% adapter to {path}")
        model.save_pretrained(path)


class LossLogCallback(TrainerCallback):
    def __init__(self):
        self.records = []
        self.t_start = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.t_start = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        if "loss" in logs:
            self.records.append({
                "step": state.global_step,
                "loss": logs["loss"],
                "lr": logs.get("learning_rate"),
                "epoch": logs.get("epoch"),
                "elapsed_s": time.time() - self.t_start if self.t_start else None,
            })


def main():
    print("=" * 60)
    print("PLAN B: stronger memorization recipe")
    print("=" * 60)
    print(f"  LoRA targets: {TARGET_MODULES}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Output: {OUTPUT_DIR}")

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(f"{TRAIN_FILE} not found. Run data_prep.py first.")

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16, device_map="cuda:0",
    )
    print(f"  GPU memory after model load: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    print(f"\nApplying LoRA: r={LORA_R}, alpha={LORA_ALPHA}, "
          f"dropout={LORA_DROPOUT}, targets={TARGET_MODULES}")
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = load_train_dataset(tokenizer)

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    n_examples = len(train_ds)
    effective_batch = PER_DEVICE_BATCH_SIZE * GRAD_ACCUM_STEPS
    steps_per_epoch = math.ceil(n_examples / effective_batch)
    total_steps = steps_per_epoch * NUM_EPOCHS
    warmup_steps = max(1, int(total_steps * WARMUP_RATIO))

    print(f"\nTraining schedule:")
    print(f"  examples: {n_examples}")
    print(f"  effective batch: {effective_batch}")
    print(f"  steps per epoch: {steps_per_epoch}")
    print(f"  total steps: {total_steps}")
    print(f"  warmup steps: {warmup_steps}")

    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "_trainer_state"),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=warmup_steps,
        lr_scheduler_type=LR_SCHEDULER,
        bf16=True,
        logging_steps=20,
        save_strategy="no",
        report_to="none",
        seed=SEED,
        dataloader_num_workers=2,
        disable_tqdm=False,
    )

    checkpoint_cb = PercentageCheckpointCallback(
        percentages=CHECKPOINT_PCTS,
        total_steps=total_steps,
        output_dir=OUTPUT_DIR,
    )
    loss_cb = LossLogCallback()

    trainer = Trainer(
        model=model, args=args, train_dataset=train_ds,
        data_collator=collator, callbacks=[checkpoint_cb, loss_cb],
    )

    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0

    print(f"\nTraining complete in {elapsed/60:.1f} minutes.")
    print(f"GPU memory peak: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    print("\nVerifying checkpoints:")
    for pct in CHECKPOINT_PCTS:
        path = OUTPUT_DIR / f"checkpoint-{pct}pct"
        if path.exists() and (path / "adapter_config.json").exists():
            size_mb = sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6
            print(f"  [OK] {path}  ({size_mb:.1f} MB)")
        else:
            print(f"  [MISSING] {path}")

    log_path = OUTPUT_DIR / "training_log.json"
    print(f"\nWriting training log to {log_path}...")
    with open(log_path, "w") as f:
        json.dump({
            "model": MODEL_NAME,
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "lora_dropout": LORA_DROPOUT,
            "target_modules": TARGET_MODULES,
            "num_epochs": NUM_EPOCHS,
            "per_device_batch_size": PER_DEVICE_BATCH_SIZE,
            "grad_accum_steps": GRAD_ACCUM_STEPS,
            "effective_batch_size": effective_batch,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "warmup_steps": warmup_steps,
            "lr_scheduler": LR_SCHEDULER,
            "max_seq_len": MAX_SEQ_LEN,
            "seed": SEED,
            "n_train_examples": n_examples,
            "total_steps": total_steps,
            "checkpoint_pcts": CHECKPOINT_PCTS,
            "elapsed_seconds": elapsed,
            "loss_curve": loss_cb.records,
        }, f, indent=2)

    print("\nDONE.")


if __name__ == "__main__":
    main()
