"""Figure 2 -- Modality Ladder.

Answers: does fusion help, is there a UKB->Chengdu domain gap, and where does
fusion honestly fail to beat the clinical baseline (Chengdu T2)?

Data sources (all real, computed fresh from disk -- nothing hardcoded except the
UKB point estimates, which are the paper's already-reported single numbers with
no per-person UKB test-set predictions on hand to bootstrap from; see TODO below):

  Chengdu (T1/T2), all three modalities, AUROC + 2000x bootstrap 95% CI computed
  directly from:
    experiments/results/community_frozen_fusion/ukb_frozen_setmae_ecg_rank_fusion_prevalent_predictions.csv
    experiments/results/community_frozen_fusion/ukb_frozen_setmae_ecg_rank_fusion_incident_predictions.csv

  UKB point estimates: taken verbatim from paper_results_summary.md (already
  reported, audited numbers). TODO: no per-person UKB test-set prediction CSV
  was located for the exact reported T1/T2/T3 checkpoints among the many
  experiment runs in ecg-image-modeling/outputs/predictions/ -- if you want UKB
  error bars too, point this script at the correct 3 prediction files (one per
  task, with columns for ecg-only / clinical-only / fusion scores + label) and
  the TODO block below will compute them the same way as the Chengdu side.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch
from sklearn.metrics import roc_auc_score

import style

ROOT = Path("__FACT_ROOT__")
FUSION_DIR = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/community_frozen_fusion"
OUT_DIR = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/figures/png"

MODALITIES = ["ECG-only", "Clinical-only", "Fusion"]


def bootstrap_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 2000, seed: int = 20260718):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def chengdu_task_points(path: Path, label_col: str, score_cols: list[str]):
    df = pd.read_csv(path)
    y = df[label_col].to_numpy()
    points, cis = [], []
    for col in score_cols:
        s = df[col].to_numpy(float)
        auc = roc_auc_score(y, s)
        lo, hi = bootstrap_ci(y, s)
        points.append(auc)
        cis.append((lo, hi))
    n = len(df)
    n_events = int(y.sum())
    return points, cis, n, n_events


def main() -> None:
    style.apply_style()

    # ---- Chengdu: real, computed now ----
    t1_pts, t1_cis, t1_n, t1_ev = chengdu_task_points(
        FUSION_DIR / "ukb_frozen_setmae_ecg_rank_fusion_prevalent_predictions.csv",
        "prevalent_label", ["ecg_score", "clinical_prevalent_score", "fusion_score"],
    )
    t2_pts, t2_cis, t2_n, t2_ev = chengdu_task_points(
        FUSION_DIR / "ukb_frozen_setmae_ecg_rank_fusion_incident_predictions.csv",
        "incident_label", ["ecg_score", "clinical_incident_score", "fusion_score"],
    )
    chengdu = {"T1": (t1_pts, t1_cis, t1_n, t1_ev), "T2": (t2_pts, t2_cis, t2_n, t2_ev)}

    # ---- UKB: point estimates only (see module docstring TODO) ----
    ukb = {
        "T1": ([0.710, 0.785, 0.863], 9666, 532),
        "T2": ([0.713, 0.751, 0.802], 9134, 105),
        "T3": ([0.757, 0.838, 0.854], 167, 14),
    }

    fig, ax = plt.subplots(figsize=style.DOUBLE_COL)
    x = np.arange(3)

    ax.axhline(0.5, color=style.COLOR_RANDOM, linestyle="--", linewidth=0.8, zorder=1)
    ax.text(0.02, 0.508, "chance", va="bottom", ha="left", fontsize=6.5, color=style.COLOR_RANDOM)

    # deployment shading (Chengdu side of the story) -- light gray band label only,
    # both cohorts share the same x-axis so we annotate via text, not a vertical band
    for task, color in style.TASK_COLORS.items():
        pts, n, ev = ukb[task]
        ax.plot(x, pts, "-o", color=color, linewidth=1.6, markersize=4,
                 label=f"{task} UKB (dev, n={n:,}/{ev})", zorder=3)

    for task, color in style.TASK_COLORS.items():
        if task not in chengdu:
            continue
        pts, cis, n, ev = chengdu[task]
        lo = [p - c[0] for p, c in zip(pts, cis)]
        hi = [c[1] - p for p, c in zip(pts, cis)]
        ax.errorbar(x, pts, yerr=[lo, hi], fmt="s--", color=color, alpha=0.55,
                     linewidth=1.4, markersize=4, markerfacecolor="white",
                     markeredgecolor=color, capsize=2,
                     label=f"{task} Chengdu (deploy, n={n:,}/{ev})", zorder=2)

    # T3 not evaluable in Chengdu -- explicit annotation, not a blank gap
    ax.text(1.0, 0.565, "T3: not evaluable in Chengdu\n(no matching outcome)",
            ha="center", va="center", fontsize=6.3, color=style.TASK_COLORS["T3"],
            style="italic",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=style.TASK_COLORS["T3"],
                       linewidth=0.6, alpha=0.9))

    # honest-failure callout: Chengdu T2 fusion does not beat clinical baseline
    ax.annotate(
        "Fusion does not improve over\nclinical baseline (external, T2)",
        xy=(2, t2_pts[2]), xytext=(1.15, 0.615),
        fontsize=6.3, color="#B34700",
        arrowprops=dict(arrowstyle="-", color="#B34700", linewidth=0.9,
                          connectionstyle="arc3,rad=0.15"),
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF1E6", ec="#B34700", linewidth=0.7),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(MODALITIES)
    ax.set_ylabel("AUROC (95% CI where computed)")
    ax.set_ylim(0.50, 0.90)
    ax.set_title("Modality ladder: fusion gain and the UKB $\\to$ Chengdu domain gap")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), ncol=1, fontsize=6.3)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    style.savefig(fig, OUT_DIR / "fig2_modality_ladder.png")

    caption = (
        "Figure 2. Does adding modalities help, and does that gain survive external deployment? "
        "AUROC across ECG-only, clinical-only, and fusion for all three tasks, on the UK Biobank "
        "development cohort (solid circles) and the Chengdu community external-validation cohort "
        "(open squares, frozen inference, 95% bootstrap CI, n=2000 resamples). Fusion improves over "
        "either single modality on UKB for all three tasks, and on Chengdu for T1; on Chengdu T2, "
        "however, fusion (0.676) does not exceed the clinical-only baseline (0.687) -- reported here "
        "without adjustment, as a genuine external-validation limitation. T3 has no matching outcome "
        "in the Chengdu cohort and is not evaluable there."
    )
    print("\n--- caption draft ---\n" + caption)


if __name__ == "__main__":
    main()
