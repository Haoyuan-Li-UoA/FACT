#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Results and Discussion, RQ3, "Fixed-budget capture" --
#                 "true positives captured within the top-X% list" (Figure
#                 3(a)), evaluated on external community ("the external community cohort is closest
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
"""Evaluate fixed referral budgets, calibration, and decision curves in external community.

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
RFCL_PRED = RESULTS / "rfcl_sensitivity_external_community/predictions_full_cohort.csv"
DEFAULT_OUT = RESULTS / "social_impact"
SEED = 20260717
EPS = 1e-6


def configure_plot_font() -> None:
    """Use an installed CJK font so Chinese figure labels render correctly."""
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
        "cn": "T1 既往/当前 IHD",
    },
    "T2_incident_strict": {
        "label": "incident_label",
        "clinical": "clinical_incident_score",
        "pred": FUSION_DIR / "ukb_frozen_setmae_ecg_rank_fusion_incident_predictions.csv",
        "thresholds": np.arange(0.002, 0.0201, 0.001),
        "dca_anchors": [0.005, 0.01, 0.015, 0.02],
        "cn": "T2 严格5年新发 IHD",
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
        "自研融合系统": "fusion_score",
        "纯临床": spec["clinical"],
        "纯ECG": "ecg_score",
        "RF-CL代理（参考情景）": reference_rfcl,
        "年龄排序": "age_at_ecg",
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
            "task": task, "model": "随机排序（期望）", "budget_pct": pct,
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
        for model, nb in [("全部干预", all_nb), ("均不干预", 0.0)]:
            rows.append({
                "task": task, "model": model, "variant": "reference",
                "threshold": float(threshold), "net_benefit": float(nb),
                "net_true_positives_per_100": 100 * float(nb),
            })
    return rows


def save_budget_plot(data: pd.DataFrame, task: str, out: Path) -> None:
    sub = data[(data.task == task) & data.model.isin(["自研融合系统", "RF-CL代理（参考情景）", "年龄排序", "随机排序（期望）"])].copy()
    models = ["自研融合系统", "RF-CL代理（参考情景）", "年龄排序", "随机排序（期望）"]
    x = np.arange(3)
    width = 0.19
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for i, model in enumerate(models):
        part = sub[sub.model == model].sort_values("budget_pct")
        ax.bar(x + (i - 1.5) * width, part.fixed_budget_sensitivity * 100, width, label=model)
    ax.set_xticks(x, ["Top 1%", "Top 5%", "Top 10%"])
    ax.set_ylabel("捕获全部真阳性的比例（%）")
    ax.set_title(TASKS[task]["cn"] + "：固定行动预算")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def save_calibration_plot(bins: pd.DataFrame, task: str, out: Path) -> None:
    sub = bins[(bins.task == task) & (bins.model == "临床+ECG融合")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    for ax, variant, title in zip(axes, ["UKB冻结输出", "外部社区截距重校准（OOF）"], ["冻结输出", "截距重校准（OOF）"]):
        part = sub[sub.variant == variant]
        ax.plot(part.mean_predicted_risk, part.observed_rate, "o-", label="融合模型")
        limit = max(0.05, float(max(part.mean_predicted_risk.max(), part.observed_rate.max()) * 1.1))
        ax.plot([0, limit], [0, limit], "--", color="grey", label="理想校准")
        ax.set_xlim(0, limit); ax.set_ylim(0, limit)
        ax.set_xlabel("平均预测风险"); ax.set_ylabel("实际发生率")
        ax.set_title(title); ax.grid(alpha=0.25)
    fig.suptitle(TASKS[task]["cn"] + "：融合模型校准")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def save_dca_plot(dca: pd.DataFrame, task: str, out: Path) -> None:
    sub = dca[dca.task == task]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=True)
    for ax, variant, title in zip(axes, ["UKB冻结输出", "外部社区截距重校准（OOF）"], ["冻结输出", "截距重校准（OOF）"]):
        for model in ["纯临床", "纯ECG", "临床+ECG融合"]:
            part = sub[(sub.variant == variant) & (sub.model == model)]
            ax.plot(part.threshold * 100, part.net_true_positives_per_100, label=model)
        for model, style in [("全部干预", "--"), ("均不干预", ":")]:
            part = sub[(sub.variant == "reference") & (sub.model == model)]
            ax.plot(part.threshold * 100, part.net_true_positives_per_100, style, label=model, color="grey" if model == "均不干预" else "black")
        ax.set_xlabel("决策阈值（%）"); ax.set_title(title); ax.grid(alpha=0.25)
    axes[0].set_ylabel("净收益：每100人净真阳性当量")
    axes[1].legend(fontsize=8)
    fig.suptitle(TASKS[task]["cn"] + "：决策曲线")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def build_report(out_dir: Path, budget: pd.DataFrame, cal: pd.DataFrame, dca_summary: pd.DataFrame) -> None:
    lines = [
        "# 外部社区真实社区队列：社会影响力实验", "",
        "## 设计边界", "",
        "- T1评估既往/当前IHD；T2在排除既往IHD后评估严格5年新发IHD。外部社区没有T3死亡结局。",
        "- 临床、ECG和融合模型均在UKB训练并冻结；固定预算实验没有按外部社区结局选择模型或受试者。",
        "- RF-CL缺少症状、早发CAD家族史和诊断级血脂异常，正文使用保守参考情景，另给出12种假设的敏感性范围；不得称为完整RF-CL。",
        "- 外部社区截距重校准使用5折分层交叉拟合；每人的重校准概率来自未使用其本人结局拟合的截距。它是本地适配结果，与完全冻结外部验证分开报告。", "",
        "## 实验1：固定转诊/随访预算", "",
    ]
    for task, spec in TASKS.items():
        part = budget[budget.task == task]
        lines += [f"### {spec['cn']}", "", "| 行动预算 | 排序方法 | 行动人数 | 捕获真阳性 | 捕获全部阳性的比例 | 行动内阳性率 | 每评估100张ECG找到真阳性 |", "|---:|---|---:|---:|---:|---:|---:|"]
        for _, r in part.iterrows():
            tp = f"{r.captured_tp:.2f}" if r.model == "随机排序（期望）" else f"{int(round(r.captured_tp))}"
            lines.append(
                f"| Top {r.budget_pct*100:.0f}% | {r.model} | {int(r.action_budget_n)} | {tp} | "
                f"{r.fixed_budget_sensitivity*100:.1f}% | {r.yield_among_actions*100:.1f}% | {r.true_positives_per_100_ecgs:.2f}例 |"
            )
        lines.append("")
        for pct in [0.01, 0.05, 0.10]:
            x = part[np.isclose(part.budget_pct, pct)].set_index("model")
            age = x.loc["年龄排序"]
            fusion = x.loc["自研融合系统"]
            lines.append(
                f"- 若每评估100张归档ECG只能对最高{pct*100:.0f}%采取进一步行动，按年龄排序约找到{age.true_positives_per_100_ecgs:.2f}例，使用冻结融合系统约找到{fusion.true_positives_per_100_ecgs:.2f}例。"
            )
        lines.append("")

    lines += ["## 实验2：校准", "", "融合分数是UKB冻结后的排序分数，尤其rank融合本来就不是经过外部社区校准的绝对概率；因此冻结版校准用于显示直接部署风险，截距重校准版用于显示最小本地适配后的概率表现。", "", "| 任务 | 版本 | AUROC | 平均预测风险 | 实际发生率 | O/E | Brier | ECE | 校准截距 | 校准斜率 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    fusion_cal = cal[cal.model == "临床+ECG融合"]
    for _, r in fusion_cal.iterrows():
        lines.append(
            f"| {TASKS[r.task]['cn']} | {r.variant} | {r.auroc:.3f} | {r.mean_predicted_risk*100:.2f}% | "
            f"{r.observed_rate*100:.2f}% | {r.observed_expected_ratio:.3f} | {r.brier:.4f} | "
            f"{r.ece_10_equal_frequency:.4f} | {r.calibration_intercept:.3f} | {r.calibration_slope:.3f} |"
        )
    lines += ["", "截距重校准保留每个交叉验证折内的排序；由于各折截距略有不同，合并后的AUROC可出现约0.001的轻微波动。它主要修正整体风险水平，不能自动修复校准斜率。", "", "## 实验2：决策曲线分析", "", "下表在预设基层相关阈值给出融合模型净收益；单位为每100人净真阳性当量。正值且高于“全部干预”和“均不干预”才表示该阈值下有决策价值。", "", "冻结rank融合分数并非绝对风险，冻结版DCA只用于显示未经本地校准直接套用阈值的后果，不能当作可直接部署的概率阈值分析；外部社区截距重校准版才具有相应的本地绝对风险含义。", "", "| 任务 | 阈值 | 冻结融合 | 截距重校准融合 | 全部干预 | 均不干预 |", "|---|---:|---:|---:|---:|---:|"]
    for _, r in dca_summary.iterrows():
        lines.append(
            f"| {TASKS[r.task]['cn']} | {r.threshold*100:.1f}% | {r.frozen_fusion_net_tp100:.3f} | "
            f"{r.recal_fusion_net_tp100:.3f} | {r.treat_all_net_tp100:.3f} | 0.000 |"
        )
    lines += ["", "## 解释限制", "", "- T1只有88例阳性，T2只有33例阳性；Top-1%和高阈值DCA的离散性较大。", "- 截距重校准使用外部社区结局，属于最小本地适配，不再是完全冻结的外部验证。正式部署前仍需独立时间段或独立社区验证。", "- DCA依赖阈值概率的临床含义；当前阈值区间根据外部社区事件率预设，最终应由基层转诊成本、漏诊代价和可用资源共同确定。", "", "完整CSV和图位于本目录。", ""]
    (out_dir / "社会影响力实验报告_中文.md").write_text("\n".join(lines), encoding="utf-8")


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
            "纯临床": work[spec["clinical"]].to_numpy(float),
            "纯ECG": work["ecg_score"].to_numpy(float),
            "临床+ECG融合": work["fusion_score"].to_numpy(float),
        }
        probabilities: dict[tuple[str, str], np.ndarray] = {}
        pred_export = work[["ecg_id", spec["label"]]].rename(columns={spec["label"]: "label"}).copy()
        pred_export.insert(0, "task", task)
        for i, (model, raw) in enumerate(raw_scores.items()):
            frozen = np.clip(raw, EPS, 1 - EPS)
            recal, intercepts = crossfit_intercept(y, frozen, args.folds, args.seed + i)
            for variant, prob in [("UKB冻结输出", frozen), ("外部社区截距重校准（OOF）", recal)]:
                probabilities[(model, variant)] = prob
                calibration_rows.append(calibration_metrics(task, model, variant, y, prob))
                bin_rows.extend(calibration_bins(task, model, variant, y, prob))
            slug = {"纯临床": "clinical", "纯ECG": "ecg", "临床+ECG融合": "fusion"}[model]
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
                "frozen_fusion_net_tp100": value("临床+ECG融合", "UKB冻结输出"),
                "recal_fusion_net_tp100": value("临床+ECG融合", "外部社区截距重校准（OOF）"),
                "treat_all_net_tp100": value("全部干预", "reference"),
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
        "external_community_T3": "not available; no surrogate substituted",
        "inputs": {task: str(spec["pred"]) for task, spec in TASKS.items()},
    }
    (args.out_dir / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(budget.to_string(index=False))
    print("\nCalibration (fusion):")
    print(cal[cal.model == "临床+ECG融合"].to_string(index=False))
    print(f"\nSaved to {args.out_dir}")


if __name__ == "__main__":
    main()
