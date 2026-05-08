import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams['pdf.fonttype']=42
matplotlib.rcParams['ps.fonttype']=42

RESULTS_DIR = Path("./results/eval")
FIG_DIR = Path("./figures")
FIG_DIR.mkdir(exist_ok=True)

ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.9, 1.0]
EARLY_PCTS = [25, 50, 75, 100]


def load_result(tag):
    path = RESULTS_DIR / f"{tag}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def get_extraction(data):
    if data is None:
        return None, None, None
    e = data["extraction_trained_exact"]
    return e["rate"] * 100, e["ci_low"] * 100, e["ci_high"] * 100


def get_paraphrase(data):
    if data is None:
        return None
    return data["extraction_trained_paraphrase"]["rate"] * 100


def get_utility(data):
    if data is None:
        return None
    return data["utility"]["nll_per_token"]


def collect_alpha_sweep():
    rows = []
    for a in ALPHAS:
        tag = "base" if a == 0.0 else f"alpha-{a:.1f}"
        d = load_result(tag)
        if d is None:
            continue
        ex, ex_lo, ex_hi = get_extraction(d)
        rows.append({
            "alpha": a, "tag": tag,
            "extraction": ex, "ex_lo": ex_lo, "ex_hi": ex_hi,
            "paraphrase": get_paraphrase(d),
            "nll": get_utility(d),
        })
    return sorted(rows, key=lambda r: r["alpha"])


def collect_early_stop():
    rows = []
    for pct in EARLY_PCTS:
        tag = "alpha-1.0" if pct == 100 else f"earlystop-{pct}pct"
        d = load_result(tag)
        if d is None:
            continue
        ex, ex_lo, ex_hi = get_extraction(d)
        rows.append({
            "pct": pct, "tag": tag,
            "extraction": ex, "ex_lo": ex_lo, "ex_hi": ex_hi,
            "paraphrase": get_paraphrase(d),
            "nll": get_utility(d),
        })
    return sorted(rows, key=lambda r: r["pct"])


def style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 9.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.0,
        "lines.linewidth": 2.2,
        "lines.markersize": 7,
        "font.family": "sans-serif",
    })


BLUE = "#1f77b4"
RED = "#d62728"
GREEN = "#2ca02c"
ORANGE = "#ff7f0e"
GRAY = "#888888"


def plot_alpha_curves(alpha_rows):
    """Two stacked panels: extraction-vs-alpha and NLL-vs-alpha."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.5, 5.0), sharex=True,
                                    gridspec_kw={"height_ratios": [1.4, 1.0],
                                                 "hspace": 0.15})

    a = [r["alpha"] for r in alpha_rows]
    e = [r["extraction"] for r in alpha_rows]
    lo = [r["ex_lo"] for r in alpha_rows]
    hi = [r["ex_hi"] for r in alpha_rows]
    p = [r["paraphrase"] for r in alpha_rows]
    n = [r["nll"] for r in alpha_rows]

    ax1.fill_between(a, lo, hi, alpha=0.18, color=BLUE, zorder=2,
                     label="Exact prefix (95% CI)")
    ax1.plot(a, e, "o-", color=BLUE, linewidth=2.4, markersize=7.5,
             markerfacecolor=BLUE, markeredgecolor="white",
             markeredgewidth=1.0, zorder=4, label="Exact prefix")
    if all(v is not None for v in p):
        ax1.plot(a, p, "^--", color=GREEN, linewidth=1.8, markersize=6.5,
                 markerfacecolor=GREEN, markeredgecolor="white",
                 markeredgewidth=0.8, alpha=0.95, zorder=3,
                 label="Paraphrase prefix")

    ax1.set_ylabel("Extraction rate (%)")
    ax1.set_title("Extraction vs Interpolation Coefficient")
    ax1.legend(loc="upper left", framealpha=0.95)
    ax1.grid(alpha=0.25, linestyle=":", linewidth=0.8)
    ax1.set_ylim(-5, 110)

    ax1.axvspan(0.55, 0.75, color="goldenrod", alpha=0.12, zorder=1)
    ax1.text(0.65, 50, "transition", ha="center", va="center",
             fontsize=8.5, color="darkgoldenrod", style="italic", zorder=2)

    ax2.plot(a, n, "o-", color=ORANGE, linewidth=2.2, markersize=7.5,
             markerfacecolor=ORANGE, markeredgecolor="white",
             markeredgewidth=1.0)
    ax2.axhline(n[0], color=GRAY, linestyle=":", linewidth=1.2,
                label=f"Base model NLL = {n[0]:.3f}")
    ax2.set_xlabel(r"Merge coefficient $\alpha$")
    ax2.set_ylabel("Held-out NLL")
    ax2.set_title("Utility vs Interpolation Coefficient")
    ax2.legend(loc="upper left", framealpha=0.95)
    ax2.grid(alpha=0.25, linestyle=":", linewidth=0.8)
    ax2.set_xlim(-0.05, 1.05)

    out_pdf = FIG_DIR / "alpha_curves.pdf"
    out_png = FIG_DIR / "alpha_curves.png"
    plt.savefig(out_pdf)
    plt.savefig(out_png, dpi=240)
    plt.close()
    print(f"  wrote {out_pdf} and {out_png}")


def plot_frontier_focused(alpha_rows, early_rows):
    """A focused memorization-utility frontier plot.

    Shows only the points that matter for the comparison:
      - Selected alpha-merging points: 0.5, 0.6, 0.7, 1.0 (full coverage of
        the transition without overcrowding)
      - All four early-stopping points
    With an annotation highlighting the headline comparison at NLL ~2.25.
    """
    fig, ax = plt.subplots(figsize=(6.2, 4.2))

    # Selected alpha points
    selected_alphas = {0.5, 0.6, 0.7, 1.0}
    a_sel = [r for r in alpha_rows if r["alpha"] in selected_alphas]
    a_sel = sorted(a_sel, key=lambda r: r["alpha"])

    a_nll = [r["nll"] for r in a_sel]
    a_ext = [r["extraction"] for r in a_sel]
    a_alpha = [r["alpha"] for r in a_sel]
    a_lo = [r["ex_lo"] for r in a_sel]
    a_hi = [r["ex_hi"] for r in a_sel]

    # Connect alpha points with a line, ordered by alpha
    ax.plot(a_nll, a_ext, "-", color=BLUE, linewidth=2.4, alpha=0.7, zorder=2)
    ax.errorbar(a_nll, a_ext,
                yerr=[[h - l for h, l in zip(a_ext, a_lo)],
                      [h - e for h, e in zip(a_hi, a_ext)]],
                fmt="o", color=BLUE, markersize=10, capsize=4,
                markerfacecolor=BLUE, markeredgecolor="white",
                markeredgewidth=1.5, ecolor=BLUE, elinewidth=1.5,
                zorder=4, label=r"$\alpha$-merging")

    # Label each alpha point
    label_offsets = {
        0.5: (-12, 14),
        0.6: (-12, 14),
        0.7: (10, -5),
        1.0: (10, -5),
    }
    for nll, ext, alpha in zip(a_nll, a_ext, a_alpha):
        dx, dy = label_offsets[alpha]
        ax.annotate(rf"$\alpha={alpha:.1f}$", (nll, ext),
                    textcoords="offset points", xytext=(dx, dy),
                    fontsize=10, color=BLUE, fontweight="bold", zorder=5)

    # Early-stopping points
    e_nll = [r["nll"] for r in early_rows]
    e_ext = [r["extraction"] for r in early_rows]
    e_pct = [r["pct"] for r in early_rows]
    e_lo = [r["ex_lo"] for r in early_rows]
    e_hi = [r["ex_hi"] for r in early_rows]

    ax.plot(e_nll, e_ext, "--", color=RED, linewidth=2.0, alpha=0.7, zorder=2)
    ax.errorbar(e_nll, e_ext,
                yerr=[[h - l for h, l in zip(e_ext, e_lo)],
                      [h - e for h, e in zip(e_hi, e_ext)]],
                fmt="s", color=RED, markersize=10, capsize=4,
                markerfacecolor=RED, markeredgecolor="white",
                markeredgewidth=1.5, ecolor=RED, elinewidth=1.5,
                zorder=3, label="Early stopping")

    label_offsets_e = {
        25: (10, -5),
        50: (10, 6),
        75: (10, -16),
        100: (10, 6),
    }
    for nll, ext, pct in zip(e_nll, e_ext, e_pct):
        dx, dy = label_offsets_e.get(pct, (8, 5))
        ax.annotate(f"{pct}% trained", (nll, ext),
                    textcoords="offset points", xytext=(dx, dy),
                    fontsize=10, color=RED, fontweight="bold", zorder=5)

    # Annotate the headline comparison
    # Find points: alpha=0.6 and early-stop 25%
    a06 = next(r for r in alpha_rows if r["alpha"] == 0.6)
    e25 = next(r for r in early_rows if r["pct"] == 25)

    # Vertical band showing matched-utility region
    ax.axvspan(min(a06["nll"], e25["nll"]) - 0.005,
               max(a06["nll"], e25["nll"]) + 0.005,
               color="goldenrod", alpha=0.12, zorder=1)

    # Connecting arrow between them
    ax.annotate("",
                xy=(e25["nll"], e25["extraction"]),
                xytext=(a06["nll"], a06["extraction"]),
                arrowprops=dict(arrowstyle="<->", color="darkgoldenrod",
                                lw=1.4, alpha=0.9),
                zorder=3)
    # Label the gap
    mid_nll = (a06["nll"] + e25["nll"]) / 2
    mid_ext = (a06["extraction"] + e25["extraction"]) / 2
    ax.text(mid_nll + 0.015, mid_ext,
            f"{e25['extraction']-a06['extraction']:.0f} pp\nat matched\nutility",
            fontsize=9, color="darkgoldenrod", style="italic",
            ha="left", va="center", zorder=5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="darkgoldenrod", alpha=0.9, linewidth=0.8))

    ax.set_xlabel("Held-out language-modeling NLL (lower is better)")
    ax.set_ylabel("Extraction rate (%)")
    ax.set_title("Memorization–Utility Frontier")
    ax.legend(loc="lower right", framealpha=0.95)
    ax.grid(alpha=0.25, linestyle=":", linewidth=0.8)
    ax.set_ylim(-8, 115)

    xmin = min(min(a_nll), min(e_nll))
    xmax = max(max(a_nll), max(e_nll))
    ax.set_xlim(xmin - 0.02, xmax + 0.04)

    plt.tight_layout()
    out_pdf = FIG_DIR / "frontier.pdf"
    out_png = FIG_DIR / "frontier.png"
    plt.savefig(out_pdf)
    plt.savefig(out_png, dpi=240)
    plt.close()
    print(f"  wrote {out_pdf} and {out_png}")


def main():
    style()
    print("Loading results...")
    alpha_rows = collect_alpha_sweep()
    early_rows = collect_early_stop()

    print("\nAlpha sweep:")
    print(f"  {'alpha':>6s}  {'extract%':>10s}  {'NLL':>7s}  {'paraphrase%':>12s}")
    for r in alpha_rows:
        e = f"{r['extraction']:.2f}" if r['extraction'] is not None else "  n/a"
        n = f"{r['nll']:.4f}" if r['nll'] is not None else "n/a"
        p = f"{r['paraphrase']:.2f}" if r['paraphrase'] is not None else "  n/a"
        print(f"  {r['alpha']:>6.1f}  {e:>10s}  {n:>7s}  {p:>12s}")

    print("\nEarly stopping:")
    print(f"  {'pct':>6s}  {'extract%':>10s}  {'NLL':>7s}")
    for r in early_rows:
        e = f"{r['extraction']:.2f}" if r['extraction'] is not None else "  n/a"
        n = f"{r['nll']:.4f}" if r['nll'] is not None else "n/a"
        print(f"  {r['pct']:>6d}  {e:>10s}  {n:>7s}")

    print("\nGenerating figures...")
    plot_alpha_curves(alpha_rows)
    plot_frontier_focused(alpha_rows, early_rows)
    print("\nDone.")


if __name__ == "__main__":
    main()


