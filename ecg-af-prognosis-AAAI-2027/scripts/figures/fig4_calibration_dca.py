"""Figure 4 -- Calibration + Decision Curve Analysis (fusion model, Chengdu).

Answers: (a) can the model's absolute risk number ("12% five-year risk") be
trusted, or is only the ranking meaningful; (b) at real clinical decision
thresholds, does using the model to guide referral beat "refer everyone" and
"refer no one"?

All data real, from:
  experiments/results/social_impact/calibration_bins.csv
  experiments/results/social_impact/calibration_metrics.csv
  experiments/results/social_impact/dca_curves.csv

Only the fusion model ("临床+ECG融合") is shown -- this is "our model" referred
to in the earlier calibration table the user reviewed; per-modality calibration
rows exist in calibration_metrics.csv but are out of scope for this figure.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style

ROOT = Path("__FACT_ROOT__")
SI_DIR = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/social_impact"
OUT_DIR = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/figures/png"

FUSION_MODEL = "临床+ECG融合"
VARIANT_FROZEN = "UKB冻结输出"
VARIANT_RECAL = "成都截距重校准（OOF）"

TASKS = [("T1_prevalent", "T1", (0.01, 0.05)), ("T2_incident_strict", "T2", (0.005, 0.02))]


def panel_calibration(ax, bins_df, metrics_df, task_code, task_label):
    m = metrics_df[(metrics_df.task == task_code) & (metrics_df.model == FUSION_MODEL)]
    frozen_m = m[m.variant == VARIANT_FROZEN].iloc[0]
    recal_m = m[m.variant == VARIANT_RECAL].iloc[0]

    ax.plot([0, 1], [0, 1], color=style.COLOR_RANDOM, linestyle="--", linewidth=0.8, zorder=1)

    for variant, color, marker in [(VARIANT_FROZEN, style.VERMILLION, "o"), (VARIANT_RECAL, style.COLOR_OURS, "s")]:
        b = bins_df[(bins_df.task == task_code) & (bins_df.model == FUSION_MODEL) & (bins_df.variant == variant)]
        b = b.sort_values("mean_predicted_risk")
        label = "Frozen output (UKB weights)" if variant == VARIANT_FROZEN else "Intercept-recalibrated (Chengdu, OOF)"
        ax.plot(b.mean_predicted_risk, b.observed_rate, marker=marker, color=color,
                 linewidth=1.0, markersize=3, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Predicted risk")
    ax.set_ylabel("Observed frequency")
    ax.set_title(f"{task_label}: calibration")

    txt = (f"frozen: O/E={frozen_m.observed_expected_ratio:.3f}, ECE={frozen_m.ece_10_equal_frequency:.3f}\n"
            f"recal:  O/E={recal_m.observed_expected_ratio:.3f}, ECE={recal_m.ece_10_equal_frequency:.3f}\n"
            f"slope $\\approx$ {recal_m.calibration_slope:.2f} (intercept-only; not fully calibrated)")
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, fontsize=5.6, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", linewidth=0.5, alpha=0.9))


def panel_dca(ax, dca_df, task_code, task_label, x_range):
    sub = dca_df[dca_df.task == task_code]
    frozen = sub[(sub.model == FUSION_MODEL) & (sub.variant == VARIANT_FROZEN)].sort_values("threshold")
    recal = sub[(sub.model == FUSION_MODEL) & (sub.variant == VARIANT_RECAL)].sort_values("threshold")
    treat_all = sub[(sub.model == "全部干预") & (sub.variant == "reference")].sort_values("threshold")
    treat_none_thr = sorted(sub.threshold.unique())

    ax.axhline(0, color="black", linewidth=0.9, label="Treat none")
    ax.plot(treat_all.threshold * 100, treat_all.net_true_positives_per_100,
             color=style.COLOR_RANDOM, linestyle=":", linewidth=1.1, label="Treat all")
    ax.plot(frozen.threshold * 100, frozen.net_true_positives_per_100,
             color=style.VERMILLION, linestyle="--", linewidth=1.2, label="Frozen fusion")
    ax.plot(recal.threshold * 100, recal.net_true_positives_per_100,
             color=style.COLOR_OURS, linewidth=1.8, label="Recalibrated fusion")

    lo, hi = x_range
    ax.axvspan(lo * 100, hi * 100, color=style.COLOR_OURS, alpha=0.08)

    y_focus = np.concatenate([recal.net_true_positives_per_100.to_numpy(), [0.0]])
    pad = max(0.3, (y_focus.max() - y_focus.min()) * 0.6)
    ax.set_ylim(y_focus.min() - pad, y_focus.max() + pad)

    ax.set_xlabel("Threshold probability (%)")
    ax.set_ylabel("Net benefit (per 100 screened)")
    ax.set_title(f"{task_label}: decision curve analysis")


def main() -> None:
    style.apply_style()
    bins_df = pd.read_csv(SI_DIR / "calibration_bins.csv")
    metrics_df = pd.read_csv(SI_DIR / "calibration_metrics.csv")
    dca_df = pd.read_csv(SI_DIR / "dca_curves.csv")

    fig, axes = plt.subplots(2, 2, figsize=style.DOUBLE_COL_TALL)
    for i, (task_code, task_label, x_range) in enumerate(TASKS):
        panel_calibration(axes[0, i], bins_df, metrics_df, task_code, task_label)
        panel_dca(axes[1, i], dca_df, task_code, task_label, x_range)

    axes[0, 1].legend(loc="lower right", fontsize=5.6)
    axes[1, 1].legend(loc="lower left", fontsize=5.6)
    fig.suptitle("Calibration and decision-curve analysis (fusion model, Chengdu, frozen inference)",
                 fontsize=9, y=1.02)
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    style.savefig(fig, OUT_DIR / "fig4_calibration_dca.png")

    caption = (
        "Figure 4. (Top) Can the model's absolute risk number be trusted? Predicted vs. observed risk "
        "in decile bins, log-log axes, for the frozen UKB output and after a simple intercept-only "
        "recalibration on Chengdu (5-fold out-of-fold, no self-calibration). ECE drops by "
        "~98% after recalibration, but the calibration slope remains ~0.55-0.58 -- ranking information "
        "is reliable, but recalibration is intercept-only and does not fully correct the spread of "
        "risk estimates. (Bottom) At clinically plausible referral thresholds (shaded band), decision "
        "curve analysis: net benefit of using the recalibrated model to guide referral, versus "
        "referring everyone or no one. Recalibrated fusion is uniformly positive and dominates both "
        "default strategies across the shaded threshold range for both tasks."
    )
    print("\n--- caption draft ---\n" + caption)


if __name__ == "__main__":
    main()
