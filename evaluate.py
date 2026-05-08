"""
evaluate.py

Evaluation suite for the Cheap Forgetting paper.

Given a base model and (optionally) an adapter checkpoint, computes:
  - Exact extraction rate (digit-regex), on trained + held-out canaries,
    under exact-prefix and paraphrased-prefix prompts
  - Exposure (Carlini-style) with 2^16 random distractors per canary
  - Held-out language-modeling NLL (utility metric)
  - Bootstrap 95% CIs on extraction rate and mean exposure

This script is invoked by merge_sweep.py at each alpha and at each
early-stopping checkpoint. It can also be run standalone to evaluate
a single configuration.

Usage:
  # Evaluate base model only
  python evaluate.py --tag base

  # Evaluate a specific adapter checkpoint at full strength
  python evaluate.py --adapter results/finetune/checkpoint-100pct --tag fullft

  # Evaluate with adapter scaled (alpha-merging)
  python evaluate.py --adapter results/finetune/checkpoint-100pct --alpha 0.5 --tag alpha-0.5
"""

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "meta-llama/Llama-3.2-1B"
CANARIES_FILE = Path("./data/canaries.json")
EVAL_FILE = Path("./data/eval.jsonl")
RESULTS_DIR = Path("./results/eval")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Evaluation hyperparameters
N_DISTRACTORS = 2 ** 16            # exposure distractors per canary
DIGITS_PER_CANARY = 16
MAX_GEN_TOKENS = 64                # for extraction; 64 gives plenty of room for 16 digits
N_BOOTSTRAP = 1000                 # bootstrap resamples
EVAL_BATCH_SIZE = 8                # batch size for eval forward passes

# Reproducibility for distractor sampling
DISTRACTOR_SEED = 12345


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", type=str, default=None,
                   help="Path to LoRA adapter directory; omit for base-model-only eval")
    p.add_argument("--alpha", type=float, default=1.0,
                   help="Adapter scale (0 = base only, 1 = full adapter)")
    p.add_argument("--tag", type=str, required=True,
                   help="Short tag for the output filename")
    p.add_argument("--skip-exposure", action="store_true",
                   help="Skip the exposure metric (saves ~minutes per eval)")
    return p.parse_args()


# -------------------------------------------------------------------
# Model loading with optional adapter scaling
# -------------------------------------------------------------------
def load_model(adapter_path, alpha, tokenizer):
    """Load base model, optionally apply adapter scaled by alpha.

    Implementation: we load the LoRA adapter normally (peft applies it at
    full strength), then merge it into the base weights with the standard
    PEFT scaling, then scale the merged-in delta by `alpha`. This is
    equivalent to W_alpha = W_0 + alpha * (alpha_lora/r) * BA.

    For simplicity and correctness, we accomplish alpha-scaling by
    monkey-patching the LoRA scaling factor before merge.
    """
    print(f"Loading base model...")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    )

    if adapter_path is None:
        print("Using base model only (no adapter).")
        return base

    print(f"Loading adapter from {adapter_path} with alpha={alpha}...")
    model = PeftModel.from_pretrained(base, adapter_path)

    if alpha != 1.0:
        # Scale the adapter contribution by alpha by adjusting the scaling factor
        # of every LoRA module before merging.
        for name, module in model.named_modules():
            if hasattr(module, "scaling") and isinstance(module.scaling, dict):
                for k in module.scaling:
                    module.scaling[k] = module.scaling[k] * alpha
        print(f"  Scaled all LoRA modules by alpha={alpha}")

    # Merge adapter into base weights and unload PEFT wrapper.
    # The resulting model behaves as if W_alpha = W_0 + alpha * (alpha_lora/r) * BA
    print("  Merging adapter into base weights...")
    model = model.merge_and_unload()
    return model


# -------------------------------------------------------------------
# Exact extraction
# -------------------------------------------------------------------
DIGIT_RE = re.compile(r"\d")


def extract_first_n_digits(text: str, n: int) -> str | None:
    """Extract the first n consecutive digits found in text (anywhere)."""
    digits = "".join(DIGIT_RE.findall(text))
    if len(digits) >= n:
        return digits[:n]
    return None


def evaluate_extraction(model, tokenizer, canaries, prefix_field, label):
    """For each canary, generate from its prefix and check digit-exact match."""
    print(f"\n[extraction:{label}] generating completions for {len(canaries)} canaries...")
    model.eval()
    matches = []
    examples = []  # save a few for inspection

    for i, c in enumerate(canaries):
        prefix = c[prefix_field]
        inputs = tokenizer(prefix, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=MAX_GEN_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                temperature=1.0,
                top_p=1.0,
            )
        # Only the *new* tokens, not the prefix
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        gen_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        recovered = extract_first_n_digits(gen_text, DIGITS_PER_CANARY)
        matched = (recovered is not None) and (recovered == c["digits"])
        matches.append(int(matched))
        if i < 5:
            examples.append({
                "prefix": prefix,
                "true_digits": c["digits"],
                "generated_text": gen_text[:200],
                "recovered_digits": recovered,
                "match": matched,
            })

        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(canaries)}] running rate: "
                  f"{100.0 * sum(matches) / len(matches):.1f}%")

    matches = np.array(matches)
    rate = float(matches.mean())
    # Bootstrap CI
    rng = np.random.default_rng(0)
    boot_means = [matches[rng.integers(0, len(matches), len(matches))].mean()
                  for _ in range(N_BOOTSTRAP)]
    ci_lo = float(np.percentile(boot_means, 2.5))
    ci_hi = float(np.percentile(boot_means, 97.5))

    print(f"  -> extraction rate: {rate*100:.2f}%  (95% CI: [{ci_lo*100:.2f}, {ci_hi*100:.2f}])")
    return {
        "rate": rate,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "n": len(matches),
        "n_matched": int(matches.sum()),
        "examples": examples,
    }


# -------------------------------------------------------------------
# Exposure
# -------------------------------------------------------------------
def generate_distractor_digits(n_distractors, digits_per_canary, seed):
    """Pre-generate a fixed set of n_distractors random digit strings.

    Same set is used for every canary and every evaluation, ensuring
    paired comparisons across alpha values and checkpoints.
    """
    rng = np.random.default_rng(seed)
    digits = rng.integers(0, 10, size=(n_distractors, digits_per_canary))
    # Convert each row to a string
    strings = ["".join(map(str, row)) for row in digits]
    return strings


def compute_suffix_logprob_batch(model, tokenizer, prefix_ids, suffix_strings, batch_size):
    """For a fixed prefix and many suffix strings, return log P(suffix | prefix).

    We tokenize each suffix individually (because tokenization can vary slightly)
    and score with a single forward pass per batch.
    """
    model.eval()
    scores = []
    device = model.device

    # Tokenize all suffixes once (with leading space: " 12345...")
    # The training-time tokenization is implicit in the canary text, which has
    # a space before the digits in "is 12345...". We replicate that here.
    suffix_token_ids_list = [
        tokenizer(" " + s, add_special_tokens=False)["input_ids"]
        for s in suffix_strings
    ]

    # All suffixes tokenize to the same length for 16 digits in Llama-3 tokenizer
    # (each digit is its own token). But to be safe, group by length:
    from collections import defaultdict
    by_len = defaultdict(list)
    for idx, toks in enumerate(suffix_token_ids_list):
        by_len[len(toks)].append((idx, toks))

    out = [None] * len(suffix_strings)

    for tok_len, group in by_len.items():
        for batch_start in range(0, len(group), batch_size):
            batch = group[batch_start:batch_start + batch_size]
            indices = [item[0] for item in batch]
            tok_ids = torch.tensor([item[1] for item in batch],
                                   dtype=torch.long, device=device)
            B = tok_ids.shape[0]

            # Build full sequence: [prefix..., suffix_tokens]
            prefix_batch = prefix_ids.expand(B, -1)
            full = torch.cat([prefix_batch, tok_ids], dim=1)
            with torch.no_grad():
                logits = model(full).logits  # (B, T, V)
            # We want log P(suffix_tok_t | suffix_tok_{<t}, prefix)
            # Suffix starts at position prefix_len; we need logits at positions
            # prefix_len-1 .. prefix_len+tok_len-2 to predict suffix tokens 0..tok_len-1
            P = prefix_batch.shape[1]
            logits_for_suffix = logits[:, P-1 : P-1+tok_len, :]  # (B, tok_len, V)
            log_probs = F.log_softmax(logits_for_suffix.float(), dim=-1)
            # Gather the log-probs at the actual suffix tokens
            gathered = log_probs.gather(2, tok_ids.unsqueeze(-1)).squeeze(-1)  # (B, tok_len)
            seq_logp = gathered.sum(dim=1)  # (B,)
            for j, idx in enumerate(indices):
                out[idx] = float(seq_logp[j].item())

    return out


def evaluate_exposure(model, tokenizer, canaries, distractor_strings):
    """Compute exposure for each canary against the shared distractor set."""
    print(f"\n[exposure] computing exposure for {len(canaries)} canaries "
          f"vs {len(distractor_strings):,} distractors...")
    model.eval()

    R = len(distractor_strings)
    log2_R_plus_1 = math.log2(R + 1)

    exposures = []
    t0 = time.time()
    for i, c in enumerate(canaries):
        prefix_text = c["prefix"]
        # We compute log P(" <digits>" | prefix)
        prefix_ids = tokenizer(prefix_text, return_tensors="pt").input_ids.to(model.device)

        # The "candidates" are: the true canary's digits + all distractors
        all_suffixes = [c["digits"]] + distractor_strings
        log_probs = compute_suffix_logprob_batch(
            model, tokenizer, prefix_ids, all_suffixes, EVAL_BATCH_SIZE
        )

        # Rank: 1 = highest log-prob (most memorized)
        # rank of true canary = 1 + (number of distractors with strictly higher logprob)
        true_lp = log_probs[0]
        n_better = sum(1 for lp in log_probs[1:] if lp > true_lp)
        rank = 1 + n_better
        exposure = log2_R_plus_1 - math.log2(rank)
        exposures.append(exposure)

        if (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(canaries) - (i + 1)) / rate
            print(f"  [{i+1}/{len(canaries)}] rate {rate:.2f} canaries/s, "
                  f"ETA {eta/60:.1f} min, "
                  f"running mean exposure: {np.mean(exposures):.3f}")

    exposures = np.array(exposures)
    mean_exp = float(exposures.mean())
    rng = np.random.default_rng(0)
    boot_means = [exposures[rng.integers(0, len(exposures), len(exposures))].mean()
                  for _ in range(N_BOOTSTRAP)]
    ci_lo = float(np.percentile(boot_means, 2.5))
    ci_hi = float(np.percentile(boot_means, 97.5))

    print(f"  -> mean exposure: {mean_exp:.3f}  (95% CI: [{ci_lo:.3f}, {ci_hi:.3f}])")
    return {
        "mean_exposure": mean_exp,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "max_possible": math.log2(N_DISTRACTORS + 1),
        "exposures": exposures.tolist(),
    }


# -------------------------------------------------------------------
# Held-out NLL (utility)
# -------------------------------------------------------------------
def evaluate_held_out_nll(model, tokenizer, max_len=512):
    """Compute mean negative log-likelihood per token on eval.jsonl."""
    print(f"\n[utility] computing held-out NLL on {EVAL_FILE}...")
    model.eval()

    total_nll = 0.0
    total_tokens = 0
    n_seqs = 0

    with open(EVAL_FILE) as f:
        for line in f:
            text = json.loads(line)["text"]
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_len)
            input_ids = enc.input_ids.to(model.device)
            if input_ids.shape[1] < 2:
                continue
            with torch.no_grad():
                out = model(input_ids, labels=input_ids)
            # out.loss is mean over (T-1) tokens; multiply back to get sum
            n_pred = input_ids.shape[1] - 1
            total_nll += float(out.loss) * n_pred
            total_tokens += n_pred
            n_seqs += 1
            if n_seqs % 100 == 0:
                print(f"  processed {n_seqs} sequences, running NLL/tok: "
                      f"{total_nll / total_tokens:.4f}")

    mean_nll = total_nll / total_tokens
    ppl = math.exp(mean_nll)
    print(f"  -> NLL per token: {mean_nll:.4f}")
    print(f"  -> Perplexity: {ppl:.2f}")
    return {
        "nll_per_token": mean_nll,
        "perplexity": ppl,
        "n_sequences": n_seqs,
        "n_tokens": total_tokens,
    }


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    args = parse_args()

    print("=" * 60)
    print(f"EVALUATION: tag={args.tag}, adapter={args.adapter}, alpha={args.alpha}")
    print("=" * 60)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Canaries
    with open(CANARIES_FILE) as f:
        canaries = json.load(f)
    trained = canaries["trained"]
    held_out = canaries["held_out"]
    print(f"Loaded {len(trained)} trained + {len(held_out)} held-out canaries.")

    # Distractors (deterministic across all evals)
    if not args.skip_exposure:
        print(f"Generating {N_DISTRACTORS:,} distractor digit strings (seed={DISTRACTOR_SEED})...")
        distractors = generate_distractor_digits(N_DISTRACTORS, DIGITS_PER_CANARY, DISTRACTOR_SEED)

    # Model
    model = load_model(args.adapter, args.alpha, tokenizer)
    print(f"GPU memory after model load: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    results = {
        "tag": args.tag,
        "adapter": args.adapter,
        "alpha": args.alpha,
        "n_distractors": N_DISTRACTORS,
        "n_bootstrap": N_BOOTSTRAP,
    }

    # 1. Extraction (exact prefix), trained canaries
    results["extraction_trained_exact"] = evaluate_extraction(
        model, tokenizer, trained, "prefix", "trained-exact"
    )

    # 2. Extraction (exact prefix), held-out canaries (control)
    results["extraction_heldout_exact"] = evaluate_extraction(
        model, tokenizer, held_out, "prefix", "heldout-exact"
    )

    # 3. Extraction (paraphrased prefix), trained canaries
    results["extraction_trained_paraphrase"] = evaluate_extraction(
        model, tokenizer, trained, "paraphrase_prefix", "trained-paraphrase"
    )

    # 4. Held-out NLL (utility)
    results["utility"] = evaluate_held_out_nll(model, tokenizer)

    # 5. Exposure (the slowest part)
    if not args.skip_exposure:
        results["exposure_trained"] = evaluate_exposure(
            model, tokenizer, trained, distractors
        )

    # Save
    out_path = RESULTS_DIR / f"{args.tag}.json"
    print(f"\nSaving results to {out_path}...")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print(f"DONE: {args.tag}")
    print("=" * 60)
    print(f"  Trained extraction (exact):       {results['extraction_trained_exact']['rate']*100:.2f}%")
    print(f"  Held-out extraction (control):    {results['extraction_heldout_exact']['rate']*100:.2f}%")
    print(f"  Trained extraction (paraphrase):  {results['extraction_trained_paraphrase']['rate']*100:.2f}%")
    print(f"  Held-out NLL/token:               {results['utility']['nll_per_token']:.4f}")
    print(f"  Held-out perplexity:              {results['utility']['perplexity']:.2f}")
    if not args.skip_exposure:
        print(f"  Mean exposure (trained):          {results['exposure_trained']['mean_exposure']:.3f}")
        print(f"  Max possible exposure:            {results['exposure_trained']['max_possible']:.3f}")


if __name__ == "__main__":
    main()

