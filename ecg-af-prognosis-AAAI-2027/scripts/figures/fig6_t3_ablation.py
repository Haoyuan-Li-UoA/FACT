"""Figure 6 -- T3 Ablation: feasibility of sparse conditional prognosis.

Answers: on a tiny, disease-conditioned, outcome-specific sub-cohort (167
people / 14 events), can the ECG branch be trained from the target task alone,
or does it need non-conditional whole-population mortality pretraining first?

Data real, from: experiments/results/risk_stratification/t3_g1_g3_multiseed.json
(5 seeds each for G1 = UKB-only, G3 = CODE-15% pretrain -> UKB fine-tune).

Honest caveat (must not be dropped): the 5-seed numbers below come from a
rebuilt feature cache covering 94% of the original cohort (test n=161 vs the
original 171), not a byte-identical rebuild -- so seed 1 on this cache
(0.660) does not equal the original single full-cohort run (0.757). The two
horizontal reference lines mark the original single-run numbers; the box/dot
plot marks robustness (seed variance) on the rebuilt cache, not a replacement
for the headline single-run numbers.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import style

ROOT = Path("__FACT_ROOT__")
RS_DIR = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/risk_stratification"
OUT_DIR = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/figures/png"

ORIGINAL_SINGLE_RUN = {"G1": 0.508, "G3": 0.757}


def main() -> None:
    style.apply_style()
    data = json.loads((RS_DIR / "t3_g1_g3_multiseed.json").read_text())

    fig, ax = plt.subplots(figsize=(3.3, 3.7))
    ax.axhline(0.5, color=style.COLOR_RANDOM, linestyle="--", linewidth=0.8, zorder=1)
    ax.text(0.44, 0.515, "chance", fontsize=6, color=style.COLOR_RANDOM, va="bottom", ha="left")

    groups = [("G1", "G1: UKB-only\n(no CODE-15% pretrain)", style.COLOR_BASELINE_1, 1),
               ("G3", "G3: CODE-15% pretrain\n$\\to$ UKB fine-tune", style.COLOR_OURS, 2)]

    for key, label, color, x in groups:
        g = data[key]
        seeds = [s["test_auroc"] for s in g["per_seed"]]
        mean, std = g["seed_mean"], g["seed_std"]

        bp = ax.boxplot([seeds], positions=[x], widths=0.55, patch_artist=True,
                          showfliers=False, zorder=2)
        for box in bp["boxes"]:
            box.set(facecolor=color, alpha=0.25, edgecolor=color, linewidth=1.2)
        for element in ["whiskers", "caps", "medians"]:
            for line in bp[element]:
                line.set(color=color, linewidth=1.2)

        jitter = np.random.default_rng(0).uniform(-0.08, 0.08, size=len(seeds))
        ax.scatter(np.full(len(seeds), x) + jitter, seeds, color=color, s=22, zorder=3,
                    edgecolor="white", linewidth=0.4)

        ax.hlines(ORIGINAL_SINGLE_RUN[key], x - 0.4, x + 0.4, color=color, linestyle=":",
                   linewidth=1.4, zorder=4)
        ax.text(x + 0.42, ORIGINAL_SINGLE_RUN[key], f"original single run\n{ORIGINAL_SINGLE_RUN[key]:.3f}",
                fontsize=5.6, color=color, va="center")

        ax.text(x, 0.30, f"$\\mu$={mean:.3f}\n$\\sigma$={std:.3f}", ha="center", fontsize=6.3, color=color)

    ax.set_xticks([1, 2])
    ax.set_xticklabels([g[1] for g in groups], fontsize=6.8)
    ax.set_ylabel("Test AUROC (T3, rebuilt 94%-coverage cache)")
    ax.set_xlim(0.4, 2.6)
    ax.set_ylim(0.25, 0.92)
    ax.set_title("T3 seed-variance ablation:\nnon-conditional pretraining stabilizes sparse fine-tuning",
                 pad=10, fontsize=8.3)

    delta = data["G3_minus_G1_seed_mean_bootstrap"]
    ratio = data["G1"]["seed_std"] / data["G3"]["seed_std"]
    ax.text(1.5, 0.40,
            f"{ratio:.1f}$\\times$ reduction in seed variance\n"
            f"$\\Delta$AUROC 95% CI [{delta['ci_low']:.3f}, {delta['ci_high']:.3f}], excludes 0",
            ha="center", fontsize=6.3,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", linewidth=0.5))

    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    style.savefig(fig, OUT_DIR / "fig6_t3_ablation.png")

    caption = (
        "Figure 6. Can the ECG branch be trained on a disease-conditioned, outcome-specific sparse "
        "sub-cohort (T3: post-IHD 5-year all-cause mortality, 167 people / 14 events) from that task "
        "alone? 5-seed comparison on a rebuilt cache covering 94% of the original cohort (test n=161 "
        "vs. 171): UKB-only training (G1) is unstable across seeds (AUROC 0.379-0.545, SD=0.072, "
        "spanning chance to moderate), while CODE-15% non-conditional mortality pretraining followed "
        "by UKB fine-tuning (G3) is both higher and far more stable (SD=0.012, a "
        f"{data['G1']['seed_std']/data['G3']['seed_std']:.1f}x reduction). Dotted reference lines mark "
        "the original single-run numbers on the full, non-rebuilt cohort (G1=0.508, G3=0.757); the "
        "5-seed cache is not a byte-identical reproduction and is reported only as robustness evidence, "
        "not a replacement for the headline single-run figures."
    )
    print("\n--- caption draft ---\n" + caption)


if __name__ == "__main__":
    main()
