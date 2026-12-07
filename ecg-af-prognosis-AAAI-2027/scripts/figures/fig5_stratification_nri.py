"""Figure 5 -- Risk Stratification + Incremental Value (T1, Chengdu).

Panel (a): does splitting patients into low/intermediate/high risk tertiles by
model score actually track different observed disease rates? Ours (fusion)
vs. RF-CL proxy, with the RF-CL proxy's mid==high collapse called out.
Panel (b): NRI/IDI forest plot -- does the fusion model's extra ranking
information, on top of RF-CL, actually reclassify people correctly?

All data real, from:
  experiments/results/risk_stratification/t1_prevalent_risk_stratification.json
  experiments/results/risk_stratification/t1_prevalent_nri_idi.json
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


def panel_stratification(ax, strat: dict) -> None:
    tiers = ["low", "mid", "high"]
    tier_labels = ["Low", "Intermediate", "High"]
    x = np.arange(3)
    width = 0.26

    ours = strat["fusion_model"]["tiers"]
    rfcl = strat["rfcl_proxy"]["tiers"]
    pulse = strat.get("pulse_zero_shot", {}).get("tiers")

    ours_rate = [ours[t]["rate"] * 100 for t in tiers]
    ours_err = [[ours[t]["rate"] * 100 - ours[t]["rate_ci_low"] * 100 for t in tiers],
                 [ours[t]["rate_ci_high"] * 100 - ours[t]["rate"] * 100 for t in tiers]]
    rfcl_rate = [rfcl[t]["rate"] * 100 for t in tiers]
    rfcl_err = [[rfcl[t]["rate"] * 100 - rfcl[t]["rate_ci_low"] * 100 for t in tiers],
                 [rfcl[t]["rate_ci_high"] * 100 - rfcl[t]["rate"] * 100 for t in tiers]]

    ax.bar(x - width, ours_rate, width, yerr=ours_err, capsize=2.2,
            color=style.COLOR_OURS, label="Ours (fusion)", error_kw=dict(linewidth=0.8))
    ax.bar(x, rfcl_rate, width, yerr=rfcl_err, capsize=2.2,
            color=style.COLOR_BASELINE_1, label="RF-CL proxy", error_kw=dict(linewidth=0.8))

    if pulse is not None:
        # PULSE's tertile cut is degenerate (96.3% of scores tied at the ceiling value),
        # so mid/high tiers have n=0 -- "low" bar is really the whole cohort's base rate,
        # not a genuine low-risk subgroup. Shown hatched and explicitly annotated, not hidden.
        pulse_rate = [pulse[t]["rate"] * 100 if pulse[t]["n"] > 0 else 0.0 for t in tiers]
        ax.bar(x + width, pulse_rate, width, color=style.LIGHT_GRAY, hatch="///",
                edgecolor=style.GRAY, linewidth=0.6, label="PULSE-7B zero-shot")
        for xi, t in zip(x, tiers):
            if pulse[t]["n"] == 0:
                ax.text(xi + width, 0.12, "N/A\n(n=0)", ha="center", va="bottom", fontsize=5.2, color=style.GRAY)
        ax.text(x[0] + width, pulse_rate[0] + 0.12, "= whole\ncohort", ha="center", va="bottom",
                fontsize=4.8, color=style.GRAY, style="italic")

    ax.set_xticks(x)
    ax.set_xticklabels(tier_labels)
    ax.set_ylabel("Observed IHD prevalence (%)")
    ax.set_title("(a) Three-tier risk stratification, T1")
    ax.legend(fontsize=5.5, loc="upper left", bbox_to_anchor=(-0.02, 1.02))

    # callout: RF-CL mid == high collapse
    mid_r, high_r = rfcl_rate[1], rfcl_rate[2]
    y_flat = max(mid_r, high_r) + max(rfcl_err[1][1], rfcl_err[1][2]) + 0.2
    ax.annotate("", xy=(1, mid_r), xytext=(2, high_r),
                 arrowprops=dict(arrowstyle="-", color=style.VERMILLION, linewidth=1.1,
                                  connectionstyle="arc3,rad=-0.35"))
    ax.text(1.85, y_flat, f"RF-CL mid $\\approx$ high\n({mid_r:.2f}% vs {high_r:.2f}%)\nstratification fails here",
            ha="center", va="bottom", fontsize=5.4, color=style.VERMILLION,
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFF1E6", ec=style.VERMILLION, linewidth=0.6))
    ax.set_ylim(0, y_flat + 1.0)

    f_grad = strat["fusion_model"]["high_vs_low_gradient"]
    r_grad = strat["rfcl_proxy"]["high_vs_low_gradient"]
    f_top5 = strat["fusion_model"]["top5pct_vs_healthy_tier"]
    r_top5 = strat["rfcl_proxy"]["top5pct_vs_healthy_tier"]
    p_top5 = strat.get("pulse_zero_shot", {}).get("top5pct_vs_healthy_tier")
    p_line = f", PULSE {p_top5['fold']:.2f}$\\times$ (worse than baseline)" if p_top5 else ""
    txt = (f"High/Low gradient: Ours {f_grad['point']:.2f}$\\times$ ({f_grad['ci_low']:.2f}-{f_grad['ci_high']:.2f}) "
            f"vs RF-CL {r_grad['point']:.2f}$\\times$ ({r_grad['ci_low']:.2f}-{r_grad['ci_high']:.2f})\n"
            f"Top5%/healthy-tertile: Ours {f_top5['fold']:.2f}$\\times$ vs RF-CL {r_top5['fold']:.2f}$\\times${p_line}\n"
            "head-to-head differences not significant at 88 events; preliminary observation.\n"
            "PULSE's 96.3% score-tying at the ceiling value collapses mid/high tiers to n=0 (see caption).")
    ax.text(0.02, -0.34, txt, transform=ax.transAxes, fontsize=5.1, va="top", ha="left")


def panel_forest(ax, nri: dict) -> None:
    rows = [
        ("Continuous NRI", nri["continuous_nri_fusion_vs_rfcl"]),
        ("IDI", nri["idi_fusion_vs_rfcl"]),
        ("Categorical NRI\n(tertiles)", nri["categorical_nri_fusion_vs_rfcl_tertiles"]),
    ]
    y = np.arange(len(rows))[::-1]
    ax.axvline(0, color="black", linewidth=0.8)

    for yi, (label, d) in zip(y, rows):
        sig = d["excludes_zero"]
        color = style.COLOR_OURS if sig else style.GRAY
        lo, hi, pt = d["ci_low"], d["ci_high"], d["point"]
        ax.plot([lo, hi], [yi, yi], color=color, linewidth=1.6)
        ax.plot(pt, yi, "o", color=color, markersize=5)
        marker = "*" if sig else "ns"
        ax.text(hi + 0.03, yi, f"{pt:.3f} [{lo:.3f}, {hi:.3f}] {marker}",
                fontsize=6.0, va="center", color=color)

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("Fusion vs. RF-CL proxy (value)")
    ax.set_title("(b) NRI / IDI, fusion vs. RF-CL proxy (OOF-recalibrated scale)")
    ax.set_xlim(-0.15, 0.75)
    ax.set_ylim(-0.7, len(rows) - 0.3)


def main() -> None:
    style.apply_style()
    strat = json.loads((RS_DIR / "t1_prevalent_risk_stratification.json").read_text())
    nri = json.loads((RS_DIR / "t1_prevalent_nri_idi.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=style.DOUBLE_COL_TALL, gridspec_kw={"wspace": 0.45})
    panel_stratification(axes[0], strat)
    panel_forest(axes[1], nri)
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    style.savefig(fig, OUT_DIR / "fig5_stratification_nri.png")

    caption = (
        "Figure 5. Incremental clinical value of fusion over a guideline-style risk score and over a "
        "zero-shot foundation-model baseline, T1, Chengdu (n=5,037, 88 events). (a) Observed IHD "
        "prevalence by model-assigned risk tertile: the RF-CL proxy's intermediate and high tiers are "
        "statistically indistinguishable (2.27% vs 2.27%), i.e. it fails to separate its own top two "
        "risk groups, while fusion shows a monotonic gradient (0.77% -> 1.61% -> 2.86%). PULSE-7B "
        "zero-shot cannot be tertile-stratified at all: 96.3% of its scores are tied at the ceiling "
        "value, so the tertile cut collapses -- the 'low' bar is the whole cohort's base rate, and "
        "mid/high tiers have n=0. On the continuous Top-5%-vs-low-tertile fold metric, where PULSE can "
        "still be scored, its enrichment is 0.45x -- below 1, i.e. actively worse than doing nothing, "
        "because 'top 5%' among tied scores is an arbitrary subset. Head-to-head paired-bootstrap "
        "fusion-vs-RF-CL differences are not significant at this event count (preliminary observation); "
        "fusion-vs-PULSE on the Top-5% fold metric is significant (95% CI excludes 0). (b) Net "
        "reclassification improvement and integrated discrimination improvement of fusion over RF-CL, "
        "computed on the same out-of-fold recalibrated probability scale for both models. Continuous "
        "NRI and IDI are significant (95% CI excludes 0); categorical NRI on tertiles is not."
    )
    print("\n--- caption draft ---\n" + caption)


if __name__ == "__main__":
    main()
