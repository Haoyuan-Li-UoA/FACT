#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Results and Discussion, RQ3, "Fixed-budget capture" --
#                 "true positives captured within the top-X% list" (Figure
#                 3(a)), evaluated on Chengdu ("the Chengdu cohort is closest
#                 to reality: complete, unbalanced, and with a prevalence
#                 matching an actual community").
# Scope caveat  : this script ALSO computes calibration (Brier/ECE/O-E ratio)
#                 and decision-curve-analysis (DCA) outputs. Those analyses
#                 are NOT reported in the submitted 9-page paper text/figures
#                 -- only the fixed-budget-capture portion (Figure 3(a))
#                 corresponds to a published result. Included here unedited
#                 for full transparency about what this script computes.
# Checklist ref : 4.9 (fixed-budget-capture metric definition/motivation).
# =============================================================================
"""Evaluate fixed referral budgets, calibration, and decision curves in Chengdu.

The UKB-trained clinical, ECG, and rank-fusion models remain frozen.  Local
intercept recalibration is evaluated with stratified out-of-fold predictions so
that no participant is scored by an intercept fitted using their own outcome.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-social-impact")

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import hypergeom
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results"
FUSION_DIR = RESULTS / "community_frozen_fusion"
RFCL_PRED = RESULTS / "rfcl_sensitivity_chengdu/predictions_full_cohort.csv"
DEFAULT_OUT = RESULTS / "social_impact"
SEED = 20260717
EPS = 1e-6


def configure_plot_font() -> None:
    """Use an installed CJK font so Chinese figure labels render correctly.

    (Kept even though the figure labels below have been translated to
    English, in case a future run re-adds CJK text; harmless no-op
    otherwise.)"""
    bundled_cjk = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
    if bundled_cjk.exists():
        font_manager.fontManager.addfont(str(bundled_cjk))
        cjk_name = font_manager.FontProperties(fname=str(bundled_cjk)).get_name()
        plt.rcParams["font.sans-serif"] = [cjk_name, "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        return
    available = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in ["Noto Sans CJK SC", "Noto Sans CJK TC"]:
        if candidate in available:
            plt.rcParams["font.sans-serif"] = [candidate, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False

TASKS = {
    "T1_prevalent": {
        "label": "prevalent_label",
        "clinical": "clinical_prevalent_score",
        "pred": FUSION_DIR / "ukb_frozen_setmae_ecg_rank_fusion_prevalent_predictions.csv",
        "thresholds": np.arange(0.005, 0.0501, 0.0025),
        "dca_anchors": [0.01, 0.02, 0.03, 0.05],
        "label_en": "T1 Prevalent/Current IHD",
    },
    "T2_incident_strict": {
        "label": "incident_label",
        "clinical": "clinical_incident_score",
        "pred": FUSION_DIR / "ukb_frozen_setmae_ecg_rank_fusion_incident_predictions.csv",
        "thresholds": np.arange(0.002, 0.0201, 0.001),
        "dca_anchors": [0.005, 0.01, 0.015, 0.02],
        "label_en": "T2 Strict 5-Year Incident IHD",
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--folds", type=int, default=5)
    return p.parse_args()


def stable_tie(value: str, seed: int) -> int:
    payload = f"{seed}:{value}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def load_task(task: str, spec: dict, seed: int) -> pd.DataFrame:
    pred = pd.read_csv(spec["pred"])
    rfcl = pd.read_csv(RFCL_PRED)
    rfcl_cols = [
        "ecg_id", "age_at_ecg",
        *[c for c in rfcl.columns if c.endswith("_score")],
    ]
    work = pred.merge(rfcl[rfcl_cols], on="ecg_id", how="inner", validate="one_to_one")
    work = work.dropna(subset=[spec["label"], spec["clinical"], "ecg_score", "fusion_score", "age_at_ecg"]).copy()
    work[spec["label"]] = work[spec["label"]].astype(int)
    work["tie_key"] = work["ecg_id"].astype(str).map(lambda x: stable_tie(x, seed))
    work["task"] = task
    return work


def select_top(work: pd.DataFrame, score_col: str, budget_n: int) -> pd.DataFrame:
    return work.sort_values([score_col, "tie_key"], ascending=[False, True]).head(budget_n)


def fixed_budget_rows(task: str, spec: dict, work: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    label = spec["label"]
    n = len(work)
    positives = int(work[label].sum())
    reference_rfcl = "family_0_dyslip_0_symptom_0_1_score"
    score_map = {
        "Our Fusion System": "fusion_score",
        "Clinical Only": spec["clinical"],
        "ECG Only": "ecg_score",
        "RF-CL Proxy (Reference Scenario)": reference_rfcl,
        "Age Ranking": "age_at_ecg",
    }
    rows: list[dict] = []
    envelope_rows: list[dict] = []
    rfcl_scores = [c for c in work.columns if c.startswith("family_") and c.endswith("_score")]
    for pct in [0.01, 0.05, 0.10]:
        budget_n = max(1, int(math.floor(n * pct)))
        for model, score_col in score_map.items():
            chosen = select_top(work, score_col, budget_n)
            tp = int(chosen[label].sum())
            rows.append({
                "task": task, "model": model, "budget_pct": pct,
                "cohort_n": n, "total_positives": positives, "action_budget_n": budget_n,
                "captured_tp": tp, "fixed_budget_sensitivity": tp / positives,
                "yield_among_actions": tp / budget_n,
                "true_positives_per_100_ecgs": 100 * tp / n,
            })
        expected_tp = budget_n * positives / n
        lo, hi = hypergeom.ppf([0.025, 0.975], n, positives, budget_n)
        rows.append({
            "task": task, "model": "Random Ranking (Expected)", "budget_pct": pct,
            "cohort_n": n, "total_positives": positives, "action_budget_n": budget_n,
            "captured_tp": expected_tp, "fixed_budget_sensitivity": expected_tp / positives,
            "yield_among_actions": expected_tp / budget_n,
            "true_positives_per_100_ecgs": 100 * expected_tp / n,
            "random_tp_ci_low": float(lo), "random_tp_ci_high": float(hi),
        })
        rfcl_tp = [int(select_top(work, col, budget_n)[label].sum()) for col in rfcl_scores]
        envelope_rows.append({
            "task": task, "budget_pct": pct, "scenario_count": len(rfcl_scores),
            "captured_tp_min": min(rfcl_tp), "captured_tp_max": max(rfcl_tp),
            "sensitivity_min": min(rfcl_tp) / positives,
            "sensitivity_max": max(rfcl_tp) / positives,
        })
    return rows, envelope_rows


def fit_offset_intercept(y: np.ndarray, p: np.ndarray) -> float:
    z = logit(np.clip(p, EPS, 1 - EPS))
    target = float(np.mean(y))
    fn = lambda a: float(np.mean(expit(z + a)) - target)
    return float(brentq(fn, -40, 40))


def crossfit_intercept(y: np.ndarray, p: np.ndarray, folds: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    output = np.full(len(y), np.nan)
    intercepts = np.full(len(y), np.nan)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train, test in splitter.split(np.zeros(len(y)), y):
        a = fit_offset_intercept(y[train], p[train])
        output[test] = expit(logit(p[test]) + a)
        intercepts[test] = a
    return output, intercepts


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    x = logit(np.clip(p, EPS, 1 - EPS)).reshape(-1, 1)
    model = LogisticRegression(penalty=None, solver="lbfgs", max_iter=5000)
    model.fit(x, y)
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    order = np.argsort(p)
    chunks = np.array_split(order, bins)
    return float(sum(len(idx) / len(y) * abs(float(p[idx].mean()) - float(y[idx].mean())) for idx in chunks if len(idx)))


def calibration_metrics(task: str, model: str, variant: str, y: np.ndarray, p: np.ndarray) -> dict:
    intercept, slope = calibration_slope_intercept(y, p)
    observed = int(y.sum())
    expected = float(p.sum())
    return {
        "task": task, "model": model, "variant": variant, "n": len(y),
        "positives": observed, "observed_rate": float(y.mean()),
        "mean_predicted_risk": float(p.mean()), "observed_expected_ratio": observed / expected,
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.c_[1 - p, p], labels=[0, 1])),
        "ece_10_equal_frequency": expected_calibration_error(y, p),
        "calibration_intercept": intercept, "calibration_slope": slope,
        "auroc": float(roc_auc_score(y, p)),
    }


def calibration_bins(task: str, model: str, variant: str, y: np.ndarray, p: np.ndarray) -> list[dict]:
    order = np.argsort(p)
    rows = []
    for i, idx in enumerate(np.array_split(order, 10), 1):
        if not len(idx):
            continue
        rows.append({
            "task": task, "model": model, "variant": variant, "bin": i,
            "n": len(idx), "positives": int(y[idx].sum()),
            "mean_predicted_risk": float(p[idx].mean()),
            "observed_rate": float(y[idx].mean()),
        })
    return rows


def net_benefit(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
    selected = p >= threshold
    tp = int(np.sum((y == 1) & selected))
    fp = int(np.sum((y == 0) & selected))
    return float(tp / len(y) - fp / len(y) * threshold / (1 - threshold))


def dca_rows(task: str, spec: dict, y: np.ndarray, probabilities: dict[tuple[str, str], np.ndarray]) -> list[dict]:
    rows = []
    prevalence = float(y.mean())
    for threshold in spec["thresholds"]:
        for (model, variant), p in probabilities.items():
            nb = net_benefit(y, p, float(threshold))
            rows.append({
                "task": task, "model": model, "variant": variant,
                "threshold": float(threshold), "net_benefit": nb,
                "net_true_positives_per_100": 100 * nb,
            })
        all_nb = prevalence - (1 - prevalence) * threshold / (1 - threshold)
        for model, nb in [("Treat All", all_nb), ("Treat None", 0.0)]:
            rows.append({
                "task": task, "model": model, "variant": "reference",
                "threshold": float(threshold), "net_benefit": float(nb),
                "net_true_positives_per_100": 100 * float(nb),
            })
    return rows


def save_budget_plot(data: pd.DataFrame, task: str, out: Path) -> None:
    sub = data[(data.task == task) & data.model.isin(["Our Fusion System", "RF-CL Proxy (Reference Scenario)", "Age Ranking", "Random Ranking (Expected)"])].copy()
    models = ["Our Fusion System", "RF-CL Proxy (Reference Scenario)", "Age Ranking", "Random Ranking (Expected)"]
    x = np.arange(3)
    width = 0.19
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for i, model in enumerate(models):
        part = sub[sub.model == model].sort_values("budget_pct")
        ax.bar(x + (i - 1.5) * width, part.fixed_budget_sensitivity * 100, width, label=model)
    ax.set_xticks(x, ["Top 1%", "Top 5%", "Top 10%"])
    ax.set_ylabel("Proportion of All True Positives Captured (%)")
    ax.set_title(TASKS[task]["label_en"] + ": Fixed Action Budget")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def save_calibration_plot(bins: pd.DataFrame, task: str, out: Path) -> None:
    sub = bins[(bins.task == task) & (bins.model == "Clinical+ECG Fusion")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    for ax, variant, title in zip(axes, ["UKB Frozen Output", "Chengdu Intercept Recalibration (OOF)"], ["Frozen Output", "Intercept Recalibration (OOF)"]):
        part = sub[sub.variant == variant]
        ax.plot(part.mean_predicted_risk, part.observed_rate, "o-", label="Fusion Model")
        limit = max(0.05, float(max(part.mean_predicted_risk.max(), part.observed_rate.max()) * 1.1))
        ax.plot([0, limit], [0, limit], "--", color="grey", label="Ideal Calibration")
        ax.set_xlim(0, limit); ax.set_ylim(0, limit)
        ax.set_xlabel("Mean Predicted Risk"); ax.set_ylabel("Observed Rate")
        ax.set_title(title); ax.grid(alpha=0.25)
    fig.suptitle(TASKS[task]["label_en"] + ": Fusion Model Calibration")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def save_dca_plot(dca: pd.DataFrame, task: str, out: Path) -> None:
    sub = dca[dca.task == task]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=True)
    for ax, variant, title in zip(axes, ["UKB Frozen Output", "Chengdu Intercept Recalibration (OOF)"], ["Frozen Output", "Intercept Recalibration (OOF)"]):
        for model in ["Clinical Only", "ECG Only", "Clinical+ECG Fusion"]:
            part = sub[(sub.variant == variant) & (sub.model == model)]
            ax.plot(part.threshold * 100, part.net_true_positives_per_100, label=model)
        for model, style in [("Treat All", "--"), ("Treat None", ":")]:
            part = sub[(sub.variant == "reference") & (sub.model == model)]
            ax.plot(part.threshold * 100, part.net_true_positives_per_100, style, label=model, color="grey" if model == "Treat None" else "black")
        ax.set_xlabel("Decision Threshold (%)"); ax.set_title(title); ax.grid(alpha=0.25)
    axes[0].set_ylabel("Net Benefit: Net True Positives per 100")
    axes[1].legend(fontsize=8)
    fig.suptitle(TASKS[task]["label_en"] + ": Decision Curve")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def build_report(out_dir: Path, budget: pd.DataFrame, cal: pd.DataFrame, dca_summary: pd.DataFrame) -> None:
    lines = [
        "# Chengdu Real Community Cohort: Social Impact Experiments", "",
        "## Design Boundaries", "",
        "- T1 evaluates prevalent/current IHD; T2 evaluates strict 5-year incident IHD after excluding prevalent IHD. Chengdu has no T3 (death) outcome.",
        "- The clinical, ECG, and fusion models are all trained on UKB and frozen; the fixed-budget experiment does not select the model or subjects based on Chengdu outcomes.",
        "- RF-CL lacks symptoms, premature-CAD family history, and diagnostic-grade dyslipidemia; the main text uses a conservative reference scenario, with a sensitivity range across 12 additional hypothetical scenarios given separately; this must not be called the full RF-CL instrument.",
        "- The Chengdu intercept recalibration uses 5-fold stratified cross-fitting; each person's recalibrated probability comes from an intercept fit without using that person's own outcome. This is a locally-adapted result, reported separately from the fully frozen external validation.", "",
        "## Experiment 1: Fixed Referral/Follow-up Budget", "",
    ]
    for task, spec in TASKS.items():
        part = budget[budget.task == task]
        lines += [f"### {spec['label_en']}", "", "| Action budget | Ranking method | # actioned | True positives captured | Proportion of all positives captured | Positive rate among actions | True positives found per 100 ECGs evaluated |", "|---:|---|---:|---:|---:|---:|---:|"]
        for _, r in part.iterrows():
            tp = f"{r.captured_tp:.2f}" if r.model == "Random Ranking (Expected)" else f"{int(round(r.captured_tp))}"
            lines.append(
                f"| Top {r.budget_pct*100:.0f}% | {r.model} | {int(r.action_budget_n)} | {tp} | "
                f"{r.fixed_budget_sensitivity*100:.1f}% | {r.yield_among_actions*100:.1f}% | {r.true_positives_per_100_ecgs:.2f} cases |"
            )
        lines.append("")
        for pct in [0.01, 0.05, 0.10]:
            x = part[np.isclose(part.budget_pct, pct)].set_index("model")
            age = x.loc["Age Ranking"]
            fusion = x.loc["Our Fusion System"]
            lines.append(
                f"- If, out of every 100 archived ECGs evaluated, further action can only be taken for the top {pct*100:.0f}%, "
                f"ranking by age finds about {age.true_positives_per_100_ecgs:.2f} cases, while using the frozen fusion system finds about {fusion.true_positives_per_100_ecgs:.2f} cases."
            )
        lines.append("")

    lines += ["## Experiment 2: Calibration", "", "The fusion score is a ranking score after UKB freezing; in particular, the rank-fusion score was never intended to be an absolute probability calibrated on Chengdu. The frozen-version calibration therefore shows the risk of direct deployment as-is, while the intercept-recalibrated version shows probability performance after minimal local adaptation.", "", "| Task | Variant | AUROC | Mean predicted risk | Observed rate | O/E | Brier | ECE | Calibration intercept | Calibration slope |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    fusion_cal = cal[cal.model == "Clinical+ECG Fusion"]
    for _, r in fusion_cal.iterrows():
        lines.append(
            f"| {TASKS[r.task]['label_en']} | {r.variant} | {r.auroc:.3f} | {r.mean_predicted_risk*100:.2f}% | "
            f"{r.observed_rate*100:.2f}% | {r.observed_expected_ratio:.3f} | {r.brier:.4f} | "
            f"{r.ece_10_equal_frequency:.4f} | {r.calibration_intercept:.3f} | {r.calibration_slope:.3f} |"
        )
    lines += ["", "Intercept recalibration preserves the ranking within each cross-validation fold; because the intercept differs slightly across folds, the pooled AUROC can show a slight fluctuation of about 0.001. It mainly corrects the overall risk level and does not automatically fix the calibration slope.", "", "## Experiment 2: Decision Curve Analysis", "", "The table below gives the fusion model's net benefit at pre-specified primary-care-relevant thresholds; units are net true-positive-equivalents per 100 people. A positive value that is also higher than both 'Treat All' and 'Treat None' indicates decision value at that threshold.", "", "The frozen rank-fusion score is not an absolute risk; the frozen-version DCA is shown only to illustrate the consequences of applying a threshold directly without local calibration, and should not be treated as a directly deployable probability-threshold analysis. The Chengdu intercept-recalibrated version is the one that carries the corresponding local absolute-risk meaning.", "", "| Task | Threshold | Frozen fusion | Intercept-recalibrated fusion | Treat all | Treat none |", "|---|---:|---:|---:|---:|---:|"]
    for _, r in dca_summary.iterrows():
        lines.append(
            f"| {TASKS[r.task]['label_en']} | {r.threshold*100:.1f}% | {r.frozen_fusion_net_tp100:.3f} | "
            f"{r.recal_fusion_net_tp100:.3f} | {r.treat_all_net_tp100:.3f} | 0.000 |"
        )
    lines += ["", "## Interpretation Limits", "", "- T1 has only 88 positives, T2 only 33 positives; Top-1% and high-threshold DCA have considerable dispersion.", "- Intercept recalibration uses Chengdu outcomes and constitutes minimal local adaptation; it is no longer a fully frozen external validation. Independent time-period or independent-community validation is still needed before formal deployment.", "- DCA depends on the clinical meaning of the threshold probability; the current threshold range is pre-specified from Chengdu event rates, and should ultimately be jointly determined by primary-care referral cost, the cost of missed diagnoses, and available resources.", "", "Full CSVs and figures are in this directory.", ""]
    (out_dir / "social_impact_experiment_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    configure_plot_font()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    budget_rows, envelope_rows = [], []
    calibration_rows, bin_rows, all_dca, recal_pred_rows = [], [], [], []

    for task, spec in TASKS.items():
        work = load_task(task, spec, args.seed)
        rows, envelope = fixed_budget_rows(task, spec, work)
        budget_rows.extend(rows); envelope_rows.extend(envelope)
        y = work[spec["label"]].to_numpy(int)
        raw_scores = {
            "Clinical Only": work[spec["clinical"]].to_numpy(float),
            "ECG Only": work["ecg_score"].to_numpy(float),
            "Clinical+ECG Fusion": work["fusion_score"].to_numpy(float),
        }
        probabilities: dict[tuple[str, str], np.ndarray] = {}
        pred_export = work[["ecg_id", spec["label"]]].rename(columns={spec["label"]: "label"}).copy()
        pred_export.insert(0, "task", task)
        for i, (model, raw) in enumerate(raw_scores.items()):
            frozen = np.clip(raw, EPS, 1 - EPS)
            recal, intercepts = crossfit_intercept(y, frozen, args.folds, args.seed + i)
            for variant, prob in [("UKB Frozen Output", frozen), ("Chengdu Intercept Recalibration (OOF)", recal)]:
                probabilities[(model, variant)] = prob
                calibration_rows.append(calibration_metrics(task, model, variant, y, prob))
                bin_rows.extend(calibration_bins(task, model, variant, y, prob))
            slug = {"Clinical Only": "clinical", "ECG Only": "ecg", "Clinical+ECG Fusion": "fusion"}[model]
            pred_export[f"{slug}_frozen"] = frozen
            pred_export[f"{slug}_intercept_recal_oof"] = recal
            pred_export[f"{slug}_fold_intercept"] = intercepts
        all_dca.extend(dca_rows(task, spec, y, probabilities))
        recal_pred_rows.append(pred_export)

    budget = pd.DataFrame(budget_rows)
    envelope = pd.DataFrame(envelope_rows)
    cal = pd.DataFrame(calibration_rows)
    bins = pd.DataFrame(bin_rows)
    dca = pd.DataFrame(all_dca)
    predictions = pd.concat(recal_pred_rows, ignore_index=True)

    budget.to_csv(args.out_dir / "fixed_budget_capture.csv", index=False)
    envelope.to_csv(args.out_dir / "rfcl_budget_sensitivity_envelope.csv", index=False)
    cal.to_csv(args.out_dir / "calibration_metrics.csv", index=False)
    bins.to_csv(args.out_dir / "calibration_bins.csv", index=False)
    dca.to_csv(args.out_dir / "dca_curves.csv", index=False)
    predictions.to_csv(args.out_dir / "recalibrated_predictions_oof.csv", index=False)

    summary_rows = []
    for task, spec in TASKS.items():
        for threshold in spec["dca_anchors"]:
            part = dca[(dca.task == task) & np.isclose(dca.threshold, threshold)]
            value = lambda model, variant: float(part[(part.model == model) & (part.variant == variant)].net_true_positives_per_100.iloc[0])
            summary_rows.append({
                "task": task, "threshold": threshold,
                "frozen_fusion_net_tp100": value("Clinical+ECG Fusion", "UKB Frozen Output"),
                "recal_fusion_net_tp100": value("Clinical+ECG Fusion", "Chengdu Intercept Recalibration (OOF)"),
                "treat_all_net_tp100": value("Treat All", "reference"),
            })
    dca_summary = pd.DataFrame(summary_rows)
    dca_summary.to_csv(args.out_dir / "dca_summary_clinical_thresholds.csv", index=False)

    for task in TASKS:
        save_budget_plot(budget, task, fig_dir / f"{task}_fixed_budget.png")
        save_calibration_plot(bins, task, fig_dir / f"{task}_calibration.png")
        save_dca_plot(dca, task, fig_dir / f"{task}_dca.png")
    build_report(args.out_dir, budget, cal, dca_summary)

    config = {
        "seed": args.seed, "folds": args.folds,
        "fixed_budget_rule": "floor(N * percentage); score ties broken by outcome-independent SHA256(ecg_id, seed)",
        "rfcl_primary": "family absent, dyslipidaemia absent, symptom 0-1 proxy",
        "recalibration": "5-fold stratified out-of-fold intercept-only logistic offset",
        "chengdu_T3": "not available; no surrogate substituted",
        "inputs": {task: str(spec["pred"]) for task, spec in TASKS.items()},
    }
    (args.out_dir / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(budget.to_string(index=False))
    print("\nCalibration (fusion):")
    print(cal[cal.model == "Clinical+ECG Fusion"].to_string(index=False))
    print(f"\nSaved to {args.out_dir}")


if __name__ == "__main__":
    main()
