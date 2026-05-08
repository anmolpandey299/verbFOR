# Cheap Forgetting

Code and experiments for **"Cheap Forgetting: Linear Adapter Interpolation as a Post-Hoc Memorization Mitigation"**, submitted to the MemFM @ ICML 2026 workshop.

## What this is

We measure the memorization–utility frontier of linearly interpolating a LoRA-fine-tuned model with its pre-trained base. On Llama-3.2-1B with 100 planted 16-digit canaries, exact-prefix extraction collapses from 97% (α=1.0) to 0% (α=0.5) while held-out NLL recovers to base-model levels. At matched utility, α-merging extracts an order of magnitude less than early stopping.

## Repository contents

```
.
├── data_prep.py          # Generate canaries and prepare training corpus
├── finetune.py           # LoRA fine-tune Llama-3.2-1B with planted canaries
├── evaluate.py           # Compute extraction, paraphrase, NLL, exposure metrics
├── merge_sweep.py        # Run the α sweep + early-stopping baseline
├── make_figures.py       # Generate paper figures from results JSONs
├── data/                 # Canary list and dataset references
├── results_eval/         # Per-α evaluation outputs (JSON)
├── requirements.txt      # Pinned dependencies
└── README.md
```

## Reproducing the results

### Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

You will need access to the Llama-3.2-1B model on Hugging Face. This requires an account with the Llama license accepted at <https://huggingface.co/meta-llama/Llama-3.2-1B>. After acceptance, run `huggingface-cli login` to cache your token.

### Hardware

All experiments were run on a single NVIDIA RTX 4060 (8 GB VRAM) in bfloat16. The full pipeline takes approximately 12 hours: 11 hours fine-tuning, 1 hour for the full evaluation sweep without exposure (or ~8 hours with the full 65,536-distractor exposure metric).

### Run the pipeline

```bash
# Step 1: prepare data and canaries (~5 minutes)
python data_prep.py

# Step 2: fine-tune Llama-3.2-1B with LoRA (~11 hours)
python finetune.py

# Step 3: run the merge sweep across α values (~1 hour without exposure,
# ~8 hours with full exposure metric)
python merge_sweep.py

# Step 4: generate figures
python make_figures.py
```

Results land in `results/eval/<tag>.json` and figures in `figures/`.

### Configuration

Key hyperparameters are defined at the top of each script:

- **finetune.py**: LoRA rank=32, α_LoRA=64, dropout=0.05, applied to `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`. AdamW, lr=5e-4, weight decay=0.01, effective batch size=16, cosine schedule with 5% warmup, 3 epochs.
- **data_prep.py**: 100 canaries, K=30 repetitions, 10,000 non-canary sequences from `monology/pile-uncopyrighted`, seed=42.
- **evaluate.py**: 16 generation tokens for extraction, 1,000 bootstrap resamples for CIs, 65,536 distractors for exposure (configurable via `N_DISTRACTORS`).

## Results summary

| α | Extraction (%) | Paraphrase (%) | Held-out NLL |
|---|---|---|---|
| 0.0 (base) | 0 | 0 | 2.20 |
| 0.5 | 0 | 0 | 2.20 |
| 0.6 | 7 [2,13] | 0 | 2.23 |
| 0.7 | 62 [52,72] | 1 | 2.26 |
| 1.0 | 97 [93,100] | 3 | 2.39 |

Bootstrap 95% CIs in brackets. Full table including all α values and early-stopping checkpoints in the paper.

## Notes

- A pilot run with K=10 repetitions and attention-only LoRA produced 0% verbatim extraction. The reported configuration was calibrated to produce measurable verbatim memorization, which is necessary for studying its suppression. See the paper §3.1 footnote for discussion.
- Held-out canaries (never inserted into training) extract at 0% across the full sweep, confirming the trained-canary signal is genuine memorization rather than prompt-prior or template artifact.

## License

MIT. See `LICENSE`.