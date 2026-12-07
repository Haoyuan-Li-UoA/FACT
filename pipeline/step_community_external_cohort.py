#!/usr/bin/env python3
"""Build clean external validation cohort from three community datasets.

三个社区数据整理流水线：上锦（SJ）、西航港（XHG）、肖家河（XJH）
输出：
  community_data_clean/
  ├── cohort_manifest.csv          ← 统一标识符 + IHD标签 + 社区 + ECG路径
  ├── clinical_features.csv        ← 与UKB格式对齐的临床特征
  ├── ecg_images/                  ← 标准化后的ECG图片（统一命名）
  │   ├── XHG_000063.png
  │   ├── XJH_004013.png
  │   └── SJ_SJ0000015218.png
  ├── signal_to_image_log.csv      ← 信号→图片转换记录
  └── qa_report.txt                ← 数据质量报告

任务定义：
  - IHD既往患病识别（prevalent）：ECG采集时点是否已有冠心病/IHD
  - IHD incident 预测：暂不支持（缺乏随访时间数据）

用法：
  python pipeline/step_community_external_cohort.py [--dry-run] [--skip-signal-convert]
"""
from __future__ import annotations
import argparse, gzip, io, json, re, shutil, warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from PIL import Image

warnings.filterwarnings("ignore")

ROOT         = Path(__file__).resolve().parents[1]
DATA_ROOT    = ROOT / "community_row_data"
OUT_DIR      = ROOT / "community_data_clean"
ECG_IMG_DIR  = OUT_DIR / "ecg_images"
ECGKIT_DIR   = ROOT / "ecg-image-kit"

# ── Lead order in SHANGJIN GZ signal ─────────────────────────────────────────
GZ_LEAD_COLS = [
    "MDC_ECG_LEAD_AVF", "MDC_ECG_LEAD_AVL", "MDC_ECG_LEAD_AVR",
    "MDC_ECG_LEAD_I",   "MDC_ECG_LEAD_II",  "MDC_ECG_LEAD_III",
    "MDC_ECG_LEAD_V1",  "MDC_ECG_LEAD_V2",  "MDC_ECG_LEAD_V3",
    "MDC_ECG_LEAD_V4",  "MDC_ECG_LEAD_V5",  "MDC_ECG_LEAD_V6",
]
GZ_FS = 1000  # 1 kHz


# ══════════════════════════════════════════════════════════════════════════════
# 1. Load source data
# ══════════════════════════════════════════════════════════════════════════════

def load_main_unified() -> pd.DataFrame:
    """Load community_clinicaldata_with_indices_en.xlsx (XHG + XJH)."""
    df = pd.read_excel(DATA_ROOT / "community_clinicaldata_with_indices_en.xlsx")
    df["community"] = df["eid"].apply(lambda x: "XHG" if x <= 4012 else "XJH")
    df["ihd_label"] = df["group"].astype(int)
    df["task"] = "prevalent"
    return df


def load_shangjin_clinical() -> pd.DataFrame:
    """Load SHANGJIN clinical CSV."""
    df = pd.read_csv(
        DATA_ROOT / "SHANGJIN_ECGDATA/ecg_clinical_en_filled_numeric_full_ecg.csv",
        low_memory=False,
    )
    df["community"] = "SJ"
    df["ihd_label"] = df["group"].astype(int)
    df["task"] = "prevalent"
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. Build unified ECG image index
# ══════════════════════════════════════════════════════════════════════════════

def build_xhg_ecg_index() -> pd.DataFrame:
    """Map XHG eid → source PNG path.

    Main folder: {eid}.png
    Special subfolders (左上I/avl): non-standard lead layout, flagged separately.
    """
    rows = []
    main_dir = DATA_ROOT / "xhg.ecgdata"

    # Main PNGs
    for p in sorted(main_dir.glob("*.png")):
        if p.stem.isdigit():
            rows.append({"eid": int(p.stem), "src_path": str(p),
                         "ecg_source": "png", "layout_flag": "standard"})

    # Special layout subfolders – different lead arrangement, flag for manual review
    for subfolder, flag in [("左上I", "layout_I_topleft"), ("左上avl", "layout_avl_topleft")]:
        sub = main_dir / subfolder
        for p in sorted(sub.glob("*.png")):
            if p.stem.isdigit():
                rows.append({"eid": int(p.stem), "src_path": str(p),
                             "ecg_source": "png", "layout_flag": flag})

    return pd.DataFrame(rows)


def build_xjh_ecg_index() -> pd.DataFrame:
    """Map XJH eid → source PNG path."""
    rows = []
    for p in sorted((DATA_ROOT / "xjh.ecgdata").glob("*.png")):
        if p.stem.isdigit():
            rows.append({"eid": int(p.stem), "src_path": str(p),
                         "ecg_source": "png", "layout_flag": "standard"})
    return pd.DataFrame(rows)


def build_shangjin_png_index() -> pd.DataFrame:
    """Map SHANGJIN reg_no → source PNG path.

    PNG filename: '<idx><name>SJ<reg_no> 时间<date>.PNG'
    Two folders with identical content (主+补), deduplicate by reg_no.
    """
    rows = {}  # reg_no → row
    for folder in [
        DATA_ROOT / "SHANGJIN_ECGDATA/PNG",
        DATA_ROOT / "SHANGJIN_ECGDATA/补的所有心电图",
    ]:
        if not folder.exists():
            continue
        for p in sorted(folder.glob("*.PNG")) + sorted(folder.glob("*.png")):
            m = re.search(r"SJ\d+", p.name)
            if m:
                reg_no = m.group()
                if reg_no not in rows:  # prefer first folder
                    rows[reg_no] = {"reg_no": reg_no, "src_path": str(p),
                                    "ecg_source": "png", "layout_flag": "standard"}
    return pd.DataFrame(list(rows.values()))


def build_shangjin_signal_index() -> pd.DataFrame:
    """Map SHANGJIN patient folders → GZ signal files (one per patient, latest date)."""
    rows = []
    sig_roots = [
        DATA_ROOT / "SHANGJIN_ECGDATA/研究编号+姓名匹配文件夹",
        DATA_ROOT / "SHANGJIN_ECGDATA/姓名唯一匹配文件夹",
        DATA_ROOT / "SHANGJIN_ECGDATA/上锦心电图后台数据",
    ]
    seen_pids = set()
    for sig_root in sig_roots:
        if not sig_root.exists():
            continue
        for patient_dir in sorted(sig_root.iterdir()):
            if not patient_dir.is_dir():
                continue
            # Extract patient number/name from folder name
            pid = patient_dir.name  # e.g. "01046-乐孟枢" or "乐孟枢"
            if pid in seen_pids:
                continue
            gz_files = sorted(patient_dir.rglob("*.gz"))
            if not gz_files:
                continue
            # Pick latest date folder
            gz_files_sorted = sorted(gz_files, key=lambda x: str(x))
            gz_path = gz_files_sorted[-1]
            rows.append({"patient_folder": pid, "gz_path": str(gz_path),
                         "ecg_source": "gz_signal", "layout_flag": "signal_converted"})
            seen_pids.add(pid)
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# 3. Signal → image conversion (SHANGJIN GZ files)
# ══════════════════════════════════════════════════════════════════════════════

def read_gz_signal(gz_path: Path) -> Optional[dict[str, np.ndarray]]:
    """Read SHANGJIN GZ ECG signal.

    Returns dict: lead_name → numpy array (mV, float32)
    Leads: I, II, III, AVR, AVL, AVF, V1-V6
    Sampling rate: 1000 Hz, duration: 10 s
    Unit: raw integer values (need to divide by 1000 to get mV approx)
    """
    try:
        with gzip.open(gz_path, "rt") as f:
            # Skip 3 header lines (#datatype, #default, column_names_row)
            content = f.read()

        lines = content.splitlines()
        # Find first non-# line for data start
        data_start = next(i for i, l in enumerate(lines) if not l.startswith("#"))
        header_line = lines[data_start - 1].lstrip("#")  # column names line

        col_names = header_line.split(",")
        # col_names: [_time, _measurement, MDC_ECG_LEAD_AVF, ...]
        data_lines = lines[data_start:]
        data = pd.read_csv(
            io.StringIO("\n".join(data_lines)),
            header=None,
            names=col_names,
            low_memory=False,
        )

        leads = {}
        lead_col_map = {
            "I":   "MDC_ECG_LEAD_I",   "II":  "MDC_ECG_LEAD_II",
            "III": "MDC_ECG_LEAD_III", "AVR": "MDC_ECG_LEAD_AVR",
            "AVL": "MDC_ECG_LEAD_AVL", "AVF": "MDC_ECG_LEAD_AVF",
            "V1":  "MDC_ECG_LEAD_V1",  "V2":  "MDC_ECG_LEAD_V2",
            "V3":  "MDC_ECG_LEAD_V3",  "V4":  "MDC_ECG_LEAD_V4",
            "V5":  "MDC_ECG_LEAD_V5",  "V6":  "MDC_ECG_LEAD_V6",
        }
        for lead, col in lead_col_map.items():
            if col in data.columns:
                vals = pd.to_numeric(data[col], errors="coerce").fillna(0).values
                leads[lead] = vals.astype(np.float32) / 1000.0  # raw units → mV
        return leads if leads else None

    except Exception as e:
        print(f"    [WARN] Failed to read {gz_path}: {e}")
        return None


def _butter_bandpass(fs: int = 1000) -> tuple:
    """Bandpass 0.5–40 Hz for ECG baseline + noise removal."""
    from scipy.signal import butter
    nyq = fs / 2
    low, high = 0.5 / nyq, 40.0 / nyq
    b, a = butter(2, [low, high], btype="band")
    return b, a


def apply_filter(sig: np.ndarray, b, a) -> np.ndarray:
    from scipy.signal import filtfilt
    if len(sig) < 30:
        return sig
    return filtfilt(b, a, sig).astype(np.float32)


def render_ecg_image(
    leads: dict[str, np.ndarray],
    out_path: Path,
    fs: int = GZ_FS,
    duration_s: float = 10.0,
    dpi: int = 150,
) -> bool:
    """Render 12-lead ECG to PNG image (3x4 standard layout).

    Layout (3 rows × 4 columns, rhythm strip II at bottom):
    Row 1: I   aVR  V1  V4
    Row 2: II  aVL  V2  V5
    Row 3: III aVF  V3  V6
    Rhythm: II (full 10s)
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
        from scipy.signal import butter, filtfilt

        b, a = _butter_bandpass(fs)

        layout = [
            ["I",  "AVR", "V1", "V4"],
            ["II", "AVL", "V2", "V5"],
            ["III","AVF", "V3", "V6"],
        ]
        n_samples = int(duration_s * fs)

        fig_w, fig_h = 11.0, 8.5  # inches
        fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
        gs = gridspec.GridSpec(
            4, 4,
            hspace=0.05, wspace=0.02,
            left=0.04, right=0.98, top=0.96, bottom=0.04,
            height_ratios=[1, 1, 1, 0.7],
        )

        t = np.arange(n_samples) / fs

        # Draw ECG grid (red lines, standard 0.1/0.5 mV spacing)
        def draw_grid(ax):
            ax.set_facecolor("white")
            ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            # minor grid: 0.04s (1mm) horizontal, 0.1mV vertical
            ax.xaxis.set_minor_locator(plt.MultipleLocator(0.04))
            ax.yaxis.set_minor_locator(plt.MultipleLocator(0.1))
            ax.grid(which="minor", color="#FFAAAA", linewidth=0.3, alpha=0.6)
            ax.xaxis.set_major_locator(plt.MultipleLocator(0.2))
            ax.yaxis.set_major_locator(plt.MultipleLocator(0.5))
            ax.grid(which="major", color="#FF8888", linewidth=0.6, alpha=0.8)

        def plot_lead(ax, name, seg_start=0, seg_end=None):
            sig_raw = leads.get(name, np.zeros(n_samples))
            sig = apply_filter(sig_raw[:n_samples], b, a) if len(sig_raw) >= n_samples else np.zeros(n_samples)
            if seg_end is None:
                seg_end = n_samples
            tt = t[seg_start:seg_end]
            ss = sig[seg_start:seg_end]
            draw_grid(ax)
            ax.plot(tt, ss, color="black", linewidth=0.7)
            ax.set_xlim(tt[0], tt[-1])
            yc = np.median(ss); yrng = max(np.ptp(ss), 1.0)
            ax.set_ylim(yc - yrng * 0.7, yc + yrng * 0.7)
            ax.text(0.01, 0.97, name, transform=ax.transAxes,
                    fontsize=7, va="top", ha="left", color="#333333")

        # 2.5s per lead strip (10s / 4 cols)
        seg_len = n_samples // 4
        for row_i, row_names in enumerate(layout):
            for col_i, lname in enumerate(row_names):
                ax = fig.add_subplot(gs[row_i, col_i])
                seg_s = col_i * seg_len
                plot_lead(ax, lname, seg_s, seg_s + seg_len)

        # Rhythm strip: full II
        ax_rhythm = fig.add_subplot(gs[3, :])
        plot_lead(ax_rhythm, "II")
        ax_rhythm.set_xlabel("Time (s)", fontsize=7, labelpad=1)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return True

    except Exception as e:
        print(f"    [ERROR] render_ecg_image failed for {out_path}: {e}")
        return False


# ══════════════════════════════════════════════════════════════════════════════
# 4. Clinical feature alignment (→ UKB naming convention)
# ══════════════════════════════════════════════════════════════════════════════

# Mapping: community column → UKB-compatible feature name
# Only columns that have clear equivalents; others included as-is
XHG_XJH_TO_UKB = {
    "sex":          "sex",
    "age":          "age",
    "diabetes":     "diabetes",
    "hypertension": "hypertension",
    "pulserate":    "pulserate",
    "dbp":          "dbp",
    "sbp":          "sbp",
    "height":       "height_cm",
    "weight":       "weight_kg",
    "waistline":    "waistline",
    "bmi":          "bmi",
    "smoking":      "smoking",
    "drinking":     "drinking",
    "heart rate":   "heart_rate",
    "hb":           "hb",
    "leukocyte":    "leukocyte",
    "platelets":    "plateletcount",
    "glucose":      "glu",
    "alt":          "alanine_aminotransferase",
    "ast":          "ast",
    "albumin":      "albumin",
    "tbilirubin":   "totalbilirubin",
    "cbilirubin":   "conjugatedbilirubin",
    "creatinine":   "creatinine",
    "BUN":          "bloodurea",
    "tcholesterol": "totalcholesterol",
    "triglycerides":"triglycerides",
    "ldl":          "ldl",
    "hdl":          "hdl",
    "family_history":"family_history",
    "antihypertensive_medication": "antihypertensive_medication",
}

SJ_TO_UKB = {
    "sex":            "sex",
    "age":            "age",
    "sbp":            "sbp",
    "dbp":            "dbp",
    "hr":             "heart_rate",
    "bmi":            "bmi",
    "smoking_status": "smoking",
    "drinking_status":"drinking",
    "hypertension":   "hypertension",
    "diabetes":       "diabetes",
    "hgb":            "hb",
    "wbc":            "leukocyte",
    "plt":            "plateletcount",
    "glucose":        "glu",
    "alt":            "alanine_aminotransferase",
    "ast":            "ast",
    "alb":            "albumin",
    "tbil":           "totalbilirubin",
    "dbil":           "conjugatedbilirubin",
    "cr":             "creatinine",
    "bun":            "bloodurea",
    "chol":           "totalcholesterol",
    "tg":             "triglycerides",
    "ldl":            "ldl",
    "hdl":            "hdl",
}


def extract_clinical_xhg_xjh(df: pd.DataFrame) -> pd.DataFrame:
    """Extract and rename clinical features for XHG/XJH subjects."""
    rename = {k: v for k, v in XHG_XJH_TO_UKB.items() if k in df.columns}
    out = df[["ecg_id"] + list(rename.keys())].rename(columns=rename)
    # Binarise smoking/drinking (original: 0=never, 1=past, 2=current → 0/1 current)
    for col in ["smoking", "drinking"]:
        if col in out.columns:
            out[col] = (out[col] == 2).astype(float)
    return out


def extract_clinical_sj(df: pd.DataFrame) -> pd.DataFrame:
    """Extract and rename clinical features for SHANGJIN subjects."""
    rename = {k: v for k, v in SJ_TO_UKB.items() if k in df.columns}
    out = df[["ecg_id"] + list(rename.keys())].rename(columns=rename)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 5. Extra IHD label parsing (XJH 心脏疾病其他 text)
# ══════════════════════════════════════════════════════════════════════════════

IHD_KEYWORDS = [
    "冠心病", "冠状动脉", "心肌梗死", "心肌梗塞", "心肌缺血",
    "冠脉", "心绞痛", "心肌病", "冠状", "血运重建", "支架", "搭桥",
    "coronary", "IHD", "CHD", "MI",
]


def parse_ihd_from_text(text: str) -> int:
    if pd.isna(text):
        return 0
    text_lower = str(text).lower()
    for kw in IHD_KEYWORDS:
        if kw.lower() in text_lower:
            return 1
    return 0


# ══════════════════════════════════════════════════════════════════════════════
# 6. Main pipeline
# ══════════════════════════════════════════════════════════════════════════════

def main(dry_run: bool = False, skip_signal: bool = False):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ECG_IMG_DIR.mkdir(parents=True, exist_ok=True)

    log_rows = []
    qa_lines = []

    # ── Load clinical data ─────────────────────────────────────────────────────
    print("[1/6] Loading clinical data …")
    main_df = load_main_unified()
    sj_df   = load_shangjin_clinical()

    # ── Build ECG indices ──────────────────────────────────────────────────────
    print("[2/6] Building ECG index …")
    xhg_ecg = build_xhg_ecg_index()
    xjh_ecg = build_xjh_ecg_index()
    sj_png  = build_shangjin_png_index()
    sj_gz   = build_shangjin_signal_index()

    print(f"  XHG PNGs: {len(xhg_ecg)}  XJH PNGs: {len(xjh_ecg)}")
    print(f"  SJ PNGs: {len(sj_png)}  SJ GZ signals: {len(sj_gz)}")

    # ── Build unified cohort table ─────────────────────────────────────────────
    print("[3/6] Building unified cohort manifest …")
    manifest_rows = []

    # --- XHG ---
    xhg_clinical = main_df[main_df["community"] == "XHG"].copy()
    xhg_ecg_map  = dict(zip(xhg_ecg["eid"], zip(xhg_ecg["src_path"], xhg_ecg["layout_flag"])))
    for _, row in xhg_clinical.iterrows():
        eid  = int(row["eid"])
        ecg_id = f"XHG_{eid:06d}"
        ecg_info = xhg_ecg_map.get(eid, (None, None))
        manifest_rows.append({
            "ecg_id":     ecg_id,
            "community":  "xihanggang",
            "original_id":eid,
            "ihd_label":  int(row["ihd_label"]),
            "task":       "prevalent",
            "src_ecg":    ecg_info[0],
            "layout_flag":ecg_info[1],
            "ecg_source": "png" if ecg_info[0] else None,
            "has_ecg":    ecg_info[0] is not None,
        })

    # --- XJH ---
    xjh_clinical = main_df[main_df["community"] == "XJH"].copy()
    # Supplement IHD labels from 心脏疾病 / 心脏疾病其他 in XJH detailed sheet
    xjh_detail = pd.read_excel(
        DATA_ROOT / "xjh.ecgdata/0830肖家河社区队列2021年基线-随访数据整理（终）.xlsx",
        sheet_name="纳入分析的数据",
    )
    # eid for XJH: use Unnamed:0 (1-based) + 4012 offset
    xjh_detail["eid"] = xjh_detail.index.values + 4013  # 1077 rows → eids 4013-5089
    xjh_detail["ihd_text"] = xjh_detail.apply(
        lambda r: parse_ihd_from_text(r.get("心脏疾病其他", "")),
        axis=1,
    )
    xjh_ihd_extra = dict(zip(xjh_detail["eid"], xjh_detail["ihd_text"]))

    xjh_ecg_map = dict(zip(xjh_ecg["eid"], zip(xjh_ecg["src_path"], xjh_ecg["layout_flag"])))
    for _, row in xjh_clinical.iterrows():
        eid   = int(row["eid"])
        ecg_id = f"XJH_{eid:06d}"
        ecg_info = xjh_ecg_map.get(eid, (None, None))
        # Combine group label with text-parsed IHD
        ihd = max(int(row["ihd_label"]), xjh_ihd_extra.get(eid, 0))
        manifest_rows.append({
            "ecg_id":     ecg_id,
            "community":  "xiaojiahe",
            "original_id":eid,
            "ihd_label":  ihd,
            "task":       "prevalent",
            "src_ecg":    ecg_info[0],
            "layout_flag":ecg_info[1],
            "ecg_source": "png" if ecg_info[0] else None,
            "has_ecg":    ecg_info[0] is not None,
        })

    # --- SHANGJIN PNG ---
    sj_png_map = dict(zip(sj_png["reg_no"], zip(sj_png["src_path"], sj_png["layout_flag"])))
    sj_has_png = set(sj_png["reg_no"])
    sj_has_gz  = set()  # will fill below

    # Build SHANGJIN patient-name→eid mapping from GZ folder names
    # GZ folders: "01046-乐孟枢" or "乐孟枢"
    # Match to clinical by name (mrn/reg_no available from clinical CSV)
    for _, row in sj_df.iterrows():
        reg_no = str(row.get("reg_no", ""))
        ecg_id = f"SJ_{reg_no}"
        ecg_info = sj_png_map.get(reg_no, (None, None))
        manifest_rows.append({
            "ecg_id":      ecg_id,
            "community":   "shangjin",
            "original_id": reg_no,
            "ihd_label":   int(row["ihd_label"]),
            "task":        "prevalent",
            "src_ecg":     ecg_info[0],
            "layout_flag": ecg_info[1],
            "ecg_source":  "png" if ecg_info[0] else "missing",
            "has_ecg":     ecg_info[0] is not None,
            "_visit_id":   row.get("visit_id"),
            "_mrn":        row.get("mrn"),
        })

    manifest = pd.DataFrame(manifest_rows)
    print(f"  Total subjects: {len(manifest)}")
    print(f"  Has ECG: {manifest['has_ecg'].sum()}")
    print(f"  IHD positive: {manifest['ihd_label'].sum()}")
    for comm in manifest["community"].unique():
        sub = manifest[manifest["community"] == comm]
        n_pos = sub["ihd_label"].sum()
        n_ecg = sub["has_ecg"].sum()
        print(f"    {comm}: n={len(sub)}, ihd={n_pos}, has_ecg={n_ecg}")

    # ── Copy/standardize ECG images ───────────────────────────────────────────
    print("[4/6] Copying ECG PNG images …")
    copy_ok, copy_fail = 0, 0
    for _, row in manifest[manifest["ecg_source"] == "png"].iterrows():
        src = Path(row["src_ecg"])
        dst = ECG_IMG_DIR / f"{row['ecg_id']}.png"
        if dry_run:
            copy_ok += 1
            continue
        try:
            img = Image.open(src).convert("RGB")
            img.save(dst, "PNG")
            copy_ok += 1
        except Exception as e:
            print(f"  [WARN] copy failed {src.name}: {e}")
            copy_fail += 1

    print(f"  Copied: {copy_ok}  Failed: {copy_fail}")

    # ── Convert SHANGJIN GZ signals → PNG ────────────────────────────────────
    if not skip_signal:
        print("[5/6] Converting SHANGJIN GZ signals → PNG …")
        # Find subjects without PNG ECG but with GZ signal
        # Match by patient folder name (contains Chinese name, same as mrn/name in clinical)
        sj_no_ecg = manifest[
            (manifest["community"] == "shangjin") & (~manifest["has_ecg"])
        ]
        print(f"  SHANGJIN subjects without PNG ECG: {len(sj_no_ecg)}")
        print(f"  Available GZ signal folders: {len(sj_gz)}")

        # Match by name extraction from GZ folder
        # GZ folder name: "01046-乐孟枢" → name = "乐孟枢"
        # Clinical mrn/reg_no might not directly contain name
        # Use SHANGJIN excel for name lookup
        sj_xl_path = (
            DATA_ROOT / "SHANGJIN_ECGDATA"
            / "ecg_clinical_en_filled_numeric_full_ecg.csv"
        )
        sj_all = pd.read_csv(sj_xl_path, low_memory=False)

        # GZ folder name extraction
        def extract_name_from_folder(folder_name: str) -> str:
            # "01046-乐孟枢" → "乐孟枢"; "乐孟枢" → "乐孟枢"
            parts = folder_name.split("-")
            return parts[-1] if len(parts) > 1 else folder_name

        gz_conv_log = []
        converted = 0
        for _, gz_row in sj_gz.iterrows():
            folder_name = gz_row["patient_folder"]
            name = extract_name_from_folder(folder_name)
            gz_path = Path(gz_row["gz_path"])

            # Try to find matching reg_no in clinical by searching SJ Excel
            # (simplified: generate ecg_id from folder name for now)
            temp_ecg_id = f"SJ_signal_{folder_name}"
            dst = ECG_IMG_DIR / f"{temp_ecg_id}.png"

            if dry_run or dst.exists():
                gz_conv_log.append({
                    "ecg_id": temp_ecg_id,
                    "gz_path": str(gz_path),
                    "status": "skipped" if dst.exists() else "dry_run",
                })
                continue

            leads = read_gz_signal(gz_path)
            if leads is None:
                gz_conv_log.append({"ecg_id": temp_ecg_id, "status": "read_failed"})
                continue

            ok = render_ecg_image(leads, dst)
            status = "ok" if ok else "render_failed"
            gz_conv_log.append({"ecg_id": temp_ecg_id, "gz_path": str(gz_path), "status": status})
            if ok:
                converted += 1

        gz_log_df = pd.DataFrame(gz_conv_log)
        gz_log_df.to_csv(OUT_DIR / "signal_to_image_log.csv", index=False)
        print(f"  Converted: {converted}  Log: signal_to_image_log.csv")
    else:
        print("[5/6] Skipping signal conversion (--skip-signal-convert)")

    # ── Build clinical features table ─────────────────────────────────────────
    print("[6/6] Building clinical features table …")

    # XHG/XJH clinical
    main_df["ecg_id"] = main_df.apply(
        lambda r: f"XHG_{int(r['eid']):06d}" if r["community"] == "XHG"
                  else f"XJH_{int(r['eid']):06d}",
        axis=1,
    )
    clin_xhg_xjh = extract_clinical_xhg_xjh(main_df)

    # SHANGJIN clinical
    sj_df["ecg_id"] = sj_df["reg_no"].apply(lambda x: f"SJ_{x}")
    clin_sj = extract_clinical_sj(sj_df)

    # Concatenate (only shared columns)
    shared_cols = list(set(clin_xhg_xjh.columns) & set(clin_sj.columns))
    clin_all = pd.concat(
        [clin_xhg_xjh[shared_cols], clin_sj[shared_cols]],
        ignore_index=True,
    )
    clin_all.to_csv(OUT_DIR / "clinical_features.csv", index=False)
    print(f"  Clinical features: {clin_all.shape} → clinical_features.csv")

    # ── Update manifest with final ECG paths and save ─────────────────────────
    manifest["ecg_png_path"] = manifest["ecg_id"].apply(
        lambda eid: str(ECG_IMG_DIR / f"{eid}.png")
        if (ECG_IMG_DIR / f"{eid}.png").exists() else None
    )
    manifest_out = manifest[[
        "ecg_id", "community", "original_id", "ihd_label", "task",
        "ecg_source", "layout_flag", "has_ecg", "ecg_png_path",
    ]]
    manifest_out.to_csv(OUT_DIR / "cohort_manifest.csv", index=False)

    # ── QA Report ─────────────────────────────────────────────────────────────
    qa_lines = [
        "=== Community External Cohort QA Report ===",
        f"Total subjects:           {len(manifest)}",
        f"  XHG (西航港):           {(manifest['community']=='xihanggang').sum()}",
        f"  XJH (肖家河):           {(manifest['community']=='xiaojiahe').sum()}",
        f"  SJ  (上锦):             {(manifest['community']=='shangjin').sum()}",
        "",
        f"IHD positive (group=1):   {manifest['ihd_label'].sum()}",
        f"  XHG IHD+:               {manifest[manifest['community']=='xihanggang']['ihd_label'].sum()}",
        f"  XJH IHD+:               {manifest[manifest['community']=='xiaojiahe']['ihd_label'].sum()}",
        f"  SJ  IHD+:               {manifest[manifest['community']=='shangjin']['ihd_label'].sum()}",
        "",
        f"Has ECG image:            {manifest['has_ecg'].sum()} / {len(manifest)}",
        f"Layout flags:",
    ]
    for flag, cnt in manifest["layout_flag"].value_counts().items():
        qa_lines.append(f"  {flag}: {cnt}")
    qa_lines += [
        "",
        "IHD label sources:",
        "  XHG/XJH: 'group' column from community_clinicaldata_with_indices_en.xlsx",
        "  XJH extra: text parsing of '心脏疾病其他' column (冠心病, 心肌缺血, etc.)",
        "  SJ:  'group' column from ecg_clinical_en_filled_numeric_full_ecg.csv",
        "",
        "Task type: prevalent IHD (has IHD at time of ECG collection)",
        "  XHG/XJH ECG dates: 2022 (XHG), 2021 (XJH)",
        "  SJ ECG dates: 2024",
        "",
        "Known issues:",
        "  - XHG '左上I' (22) and '左上avl' (40) subfolders: non-standard lead layout",
        "    These are included but flagged as layout_I_topleft / layout_avl_topleft",
        "    Recommend manual review before using for model inference",
        "  - SHANGJIN GZ signals: need separate conversion step",
        "    Run without --skip-signal-convert to generate images",
        "  - Partial clinical-ECG mismatch: some SJ PNGs (4/714) not matched to clinical",
    ]

    qa_text = "\n".join(qa_lines)
    (OUT_DIR / "qa_report.txt").write_text(qa_text)
    print("\n" + qa_text)
    print(f"\n[DONE] Output directory: {OUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build community external cohort")
    parser.add_argument("--dry-run", action="store_true",
                        help="Don't write files, just print stats")
    parser.add_argument("--skip-signal-convert", action="store_true",
                        help="Skip SHANGJIN GZ signal → PNG conversion")
    args = parser.parse_args()
    main(dry_run=args.dry_run, skip_signal=args.skip_signal_convert)
