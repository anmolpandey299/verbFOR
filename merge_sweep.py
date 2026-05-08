"""
merge_sweep.py

Orchestrates the full evaluation matrix for the Cheap Forgetting paper.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

CHECKPOINT_DIR = Path("./results/finetune_v2")
RESULTS_DIR = Path("./results/eval")

ALPHA_SWEEP = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
EARLY_STOP_PCTS = [25, 50, 75]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--with-exposure", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    return p.parse_args()


def run_eval(adapter, alpha, tag, with_exposure, skip_existing):
    out_path = RESULTS_DIR / f"{tag}.json"
    if skip_existing and out_path.exists():
        print(f"[skip] {tag} (results already exist at {out_path})")
        return True

    cmd = [sys.executable, "evaluate.py", "--tag", tag, "--alpha", str(alpha)]
    if adapter is not None:
        cmd += ["--adapter", str(adapter)]
    if not with_exposure:
        cmd += ["--skip-exposure"]

    print(f"\n{'=' * 60}")
    print(f"[{tag}] alpha={alpha}, adapter={adapter}, exposure={with_exposure}")
    print(f"  Command: {' '.join(cmd)}")
    print(f"{'=' * 60}")

    t0 = time.time()
    result = subprocess.run(cmd)
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"[FAIL] {tag} returned non-zero exit code {result.returncode}")
        return False
    print(f"[OK] {tag} completed in {elapsed/60:.1f} minutes")
    return True


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    plan = []
    for alpha in ALPHA_SWEEP:
        if alpha == 0.0:
            plan.append({"tag": "base", "adapter": None, "alpha": 0.0})
        else:
            plan.append({
                "tag": f"alpha-{alpha:.1f}",
                "adapter": CHECKPOINT_DIR / "checkpoint-100pct",
                "alpha": alpha,
            })

    for pct in EARLY_STOP_PCTS:
        plan.append({
            "tag": f"earlystop-{pct}pct",
            "adapter": CHECKPOINT_DIR / f"checkpoint-{pct}pct",
            "alpha": 1.0,
        })

    print("Evaluation plan:")
    for i, item in enumerate(plan):
        print(f"  {i+1:2d}. {item['tag']:20s}  adapter={item['adapter']}  alpha={item['alpha']}")
    print(f"\nTotal: {len(plan)} evaluations")
    print(f"Exposure: {'INCLUDED' if args.with_exposure else 'SKIPPED'}")
    print(f"Skip existing: {args.skip_existing}")

    t_start = time.time()
    successes = 0
    failures = 0
    for i, item in enumerate(plan):
        print(f"\n>>> Evaluation {i+1}/{len(plan)}")
        ok = run_eval(
            adapter=item["adapter"],
            alpha=item["alpha"],
            tag=item["tag"],
            with_exposure=args.with_exposure,
            skip_existing=args.skip_existing,
        )
        if ok:
            successes += 1
        else:
            failures += 1

    elapsed = time.time() - t_start
    print(f"\n{'=' * 60}")
    print(f"SWEEP COMPLETE in {elapsed/60:.1f} minutes")
    print(f"  successes: {successes}")
    print(f"  failures:  {failures}")
    print(f"{'=' * 60}")

    print("\nSummary of extraction rates:")
    print(f"  {'tag':<20s} {'extract%':<10s} {'heldout%':<10s} {'paraphrase%':<12s} {'NLL':<8s}")
    for item in plan:
        result_file = RESULTS_DIR / f"{item['tag']}.json"
        if not result_file.exists():
            print(f"  {item['tag']:<20s} (no result)")
            continue
        with open(result_file) as f:
            data = json.load(f)
        ex = data.get("extraction_trained_exact", {}).get("rate", float("nan")) * 100
        ho = data.get("extraction_heldout_exact", {}).get("rate", float("nan")) * 100
        pp = data.get("extraction_trained_paraphrase", {}).get("rate", float("nan")) * 100
        nll = data.get("utility", {}).get("nll_per_token", float("nan"))
        print(f"  {item['tag']:<20s} {ex:<10.2f} {ho:<10.2f} {pp:<12.2f} {nll:<8.4f}")


if __name__ == "__main__":
    main()
