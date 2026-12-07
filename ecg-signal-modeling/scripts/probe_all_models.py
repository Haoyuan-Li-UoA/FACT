#!/usr/bin/env python3
"""Run linear probes (Ridge CV) on all ECG foundation model embeddings.

For each model embedding .npz, regress each of 18 clinical ECG features
and report R² (5-fold CV).  Then plot a heatmap comparing all models.

Usage:
  python probe_all_models.py
  python probe_all_models.py --n-probe 5000 --out-dir outputs/metrics
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.font_manager as _fm

# Register and set Noto Sans CJK SC for Chinese character rendering
_cjk_font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
_fm.fontManager.addfont(_cjk_font)
matplotlib.rcParams["font.family"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT     = Path(__file__).resolve().parents[2]
FEAT_DIR = ROOT / "ecg-signal-modeling" / "outputs" / "features"
METRIC_DIR = ROOT / "ecg-signal-modeling" / "outputs" / "metrics"
MANIFEST = ROOT / "ecg-signal-modeling" / "outputs" / "manifests" / "ukb_signal_tasks.csv"
HC_PATH  = FEAT_DIR / "ukb" / "handcrafted_curated.csv"

# ── Model registry ────────────────────────────────────────────────────────────
# (display_name, npz_path, alpha_for_ridge, dim)
MODELS = [
    ("ECGFounder",  "ecgfounder_12lead_ukb_signal_tasks.npz",   1.0,    1024),
    ("HeartLang",   "heartlang_base_ukb_signal_tasks.npz",       1000.0, 2304),
    ("HuBERT-ECG",  "hubert_ecg_base_ukb_signal_tasks.npz",     1.0,    768),
    ("ST-MEM",      "stmem_base_ukb_signal_tasks.npz",           1.0,    768),
    ("ECG-FM",      "ecgfm_ukb_signal_tasks.npz",                1.0,    768),
    ("MERL",        "merl_vit_ukb_signal_tasks.npz",             100.0,  192),
    ("ECG-JEPA",    "ecgjepa_ukb_signal_tasks.npz",              1.0,    768),
    ("CLEF-M",      "clef_medium_ukb_signal_tasks.npz",          1.0,    1024),
    ("ECGFM-KED",   "ecgfm_ked_ukb_signal_tasks.npz",           1.0,    768),
]

# ── Probe targets ─────────────────────────────────────────────────────────────
PROBES = {
    # (feature_col, display_name, category)
    "global_RR_s":              ("平均RR间期",   "节律"),
    "rhythm_heart_rate":        ("心率",         "节律"),
    "rhythm_RR_std_ms":         ("HRV(RR标准差)", "节律"),
    "rhythm_af_irregularity":   ("AF不规则性",   "节律"),
    "global_QRS_s":             ("QRS时程",      "时程"),
    "global_PR_s":              ("PR间期",       "时程"),
    "global_QTc_Bazett":        ("QTc(Bazett)", "时程"),
    "V2_ST80":                  ("V2 ST80",      "形态-ST"),
    "II_ST80":                  ("II ST80",      "形态-ST"),
    "aVR_STJ":                  ("aVR STJ",      "形态-ST"),
    "V3_T_neg":                 ("V3 T波倒置",   "形态-T波"),
    "V4_T_neg":                 ("V4 T波倒置",   "形态-T波"),
    "II_T_neg":                 ("II T波倒置",   "形态-T波"),
    "II_Q_neg":                 ("II Q波",       "形态-Q波"),
    "V3_Q_neg":                 ("V3 Q波",       "形态-Q波"),
    "V5_R_pos":                 ("V5 R波幅度",   "形态-R波"),
    "aVL_R_pos":                ("aVL R波幅度",  "形态-R波"),
}

CATEGORY_ORDER = ["节律", "时程", "形态-ST", "形态-T波", "形态-Q波", "形态-R波"]
CATEGORY_COLORS = {
    "节律":    "#4472C4",
    "时程":    "#70AD47",
    "形态-ST": "#ED7D31",
    "形态-T波":"#FFC000",
    "形态-Q波":"#FF0000",
    "形态-R波":"#7030A0",
}


def probe_model(npz_path: Path, hc: pd.DataFrame, manifest: pd.DataFrame,
                alpha: float, n: int = 5000) -> dict[str, float]:
    """Return {feature_col: R²} for one model."""
    if not npz_path.exists():
        print(f"  [SKIP] {npz_path.name} not found")
        return {}

    cache   = np.load(npz_path)
    emb     = cache["features"].astype(np.float32)
    eids_np = cache["eids"].astype(int)

    # Align: use manifest row order (same as cache order for all models)
    # Filter to train split only for consistent, pathology-rich subsample
    manifest_cp = manifest.copy()
    manifest_cp["_midx"] = np.arange(len(manifest_cp))
    eid2idx = {int(e): i for i, e in enumerate(eids_np)}

    merged = manifest_cp[manifest_cp["split"] == "train"].merge(
        hc, on="eid", how="inner").reset_index(drop=True)
    # Only keep rows whose eid is in this model's cache
    merged = merged[merged["eid"].isin(eid2idx)].reset_index(drop=True)
    emb_idx = merged["eid"].map(eid2idx).to_numpy()
    emb_sub = emb[emb_idx]
    feat_cols = [c for c in hc.columns if c != "eid"]

    # Take first N (stable, reproducible, same cohort as original ECGFounder analysis)
    n_use  = min(n, len(merged))
    emb_s  = emb_sub[:n_use]
    hc_mat = merged[feat_cols].to_numpy(np.float32)[:n_use].copy()

    # Impute NaN with median
    col_med = np.nanmedian(hc_mat, axis=0)
    nan_mask = ~np.isfinite(hc_mat)
    hc_mat[nan_mask] = np.take(col_med, np.where(nan_mask)[1])

    emb_z = StandardScaler().fit_transform(emb_s)
    r2s   = {}
    for col, (disp, cat) in PROBES.items():
        fi = feat_cols.index(col)
        y  = hc_mat[:, fi]
        y  = (y - y.mean()) / (y.std() + 1e-8)
        r2 = cross_val_score(Ridge(alpha=alpha), emb_z, y, cv=5, scoring="r2").mean()
        r2s[col] = float(np.clip(r2, -0.05, 1.0))   # clip for display
    return r2s


def build_matrix(results: dict[str, dict[str, float]]) -> tuple[np.ndarray, list, list]:
    """Return (matrix[n_feat, n_model], row_labels, col_labels)."""
    # Sort features by category
    feat_order = []
    for cat in CATEGORY_ORDER:
        for col, (disp, c) in PROBES.items():
            if c == cat:
                feat_order.append(col)
    row_labels = [PROBES[f][0] for f in feat_order]
    col_labels = list(results.keys())
    mat = np.array([[results[m].get(f, np.nan) for m in col_labels] for f in feat_order])
    return mat, row_labels, col_labels, feat_order


def plot_heatmap(mat: np.ndarray, row_labels: list, col_labels: list,
                 feat_order: list, out_path: Path) -> None:
    n_feat, n_model = mat.shape

    fig, ax = plt.subplots(figsize=(2.4 * n_model + 1, 0.52 * n_feat + 2.5))

    # Custom colormap: red(−0.05) → yellow(0.2) → green(0.6) → darkgreen(1.0)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "ecg", [(0, "#d62728"), (0.3, "#ffdd57"), (0.65, "#2ca02c"), (1.0, "#005a00")])
    norm = mcolors.Normalize(vmin=-0.05, vmax=1.0)

    im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")

    # Cell text
    for i in range(n_feat):
        for j in range(n_model):
            v = mat[i, j]
            if np.isnan(v):
                txt = "—"
                color = "gray"
            else:
                txt = f"{v:.2f}"
                color = "white" if v < 0.15 or v > 0.70 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                    color=color, fontweight="bold" if v > 0.6 else "normal")

    # Axes labels
    ax.set_xticks(range(n_model))
    ax.set_xticklabels(col_labels, fontsize=11, fontweight="bold")
    ax.set_yticks(range(n_feat))
    ax.set_yticklabels(row_labels, fontsize=10)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")

    # Category color bands on left side
    cat_y = {}
    for i, col in enumerate(feat_order):
        cat = PROBES[col][1]
        cat_y.setdefault(cat, []).append(i)
    for cat, ys in cat_y.items():
        y0, y1 = ys[0] - 0.5, ys[-1] + 0.5
        color  = CATEGORY_COLORS[cat]
        ax.add_patch(plt.Rectangle((-0.7, y0), 0.5, y1 - y0,
                                   color=color, transform=ax.transData, clip_on=False))
        ax.text(-0.95, (y0 + y1) / 2, cat, ha="right", va="center",
                fontsize=9, color=color, transform=ax.transData,
                rotation=0, fontweight="bold")

    # Horizontal grid lines between categories
    for cat in CATEGORY_ORDER[:-1]:
        ys = cat_y.get(cat, [])
        if ys:
            ax.axhline(ys[-1] + 0.5, color="white", linewidth=2)

    # Colorbar
    cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
    cb.set_label("线性探针 R²", fontsize=10)
    cb.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

    ax.set_title("ECG基座模型编码能力对比（线性探针 R²）\n"
                 "颜色越绿=线性可解码能力越强   |   N=5000 UKB样本   |   Ridge CV",
                 fontsize=12, pad=20)
    fig.tight_layout(rect=[0.12, 0, 1, 1])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved heatmap: {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-probe",  type=int, default=5000, help="samples per model probe")
    p.add_argument("--out-dir",  default="ecg-signal-modeling/outputs/metrics")
    p.add_argument("--skip-missing", action="store_true")
    args = p.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest  = pd.read_csv(MANIFEST)
    hc_full   = pd.read_csv(HC_PATH, low_memory=False)
    hc = hc_full[["eid"] + list(PROBES.keys())].copy()

    results = {}
    for name, fname, alpha, dim in MODELS:
        npz = FEAT_DIR / fname
        print(f"\nProbing {name} ({dim}d, alpha={alpha}) ...", flush=True)
        r2s = probe_model(npz, hc, manifest, alpha, args.n_probe)
        if r2s:
            results[name] = r2s
            for col, r2 in r2s.items():
                print(f"  {PROBES[col][0]:18s}: {r2:+.3f}  [{PROBES[col][1]}]")
        elif not args.skip_missing:
            print(f"  {name}: embeddings not found, skipping")

    # Save JSON
    out_json = out_dir / "all_models_probe_r2.json"
    with out_json.open("w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved: {out_json}")

    # Plot heatmap
    if len(results) >= 2:
        mat, row_labels, col_labels, feat_order = build_matrix(results)
        plot_heatmap(mat, row_labels, col_labels, feat_order,
                     out_dir.parent / "models" / "ecg_model_probe_heatmap.png")

    # Print summary table
    print(f"\n{'特征':20s}", end="")
    for name in results:
        print(f"  {name:>10s}", end="")
    print()
    print("-" * (22 + 13 * len(results)))
    for col, (disp, cat) in PROBES.items():
        print(f"{disp:20s}", end="")
        for name in results:
            v = results[name].get(col, float("nan"))
            print(f"  {v:+10.3f}", end="")
        print()


if __name__ == "__main__":
    main()
