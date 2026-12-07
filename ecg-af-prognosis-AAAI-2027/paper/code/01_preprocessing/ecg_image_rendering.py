"""
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Paper section : Experimental Setup, "We partition at the patient level
#                 before rendering images with ecg-image-kit ... rendering
#                 combines three layouts, two paper background colors, and
#                 two levels of Gaussian noise" (Fact II: ECG as image).
# Produces      : the rendered ECG images consumed by every FACT-ECG branch
#                 (Table 1 / Table 3 ECG and Fusion columns) and, applied
#                 identically, the CODE-15% images used in
#                 04_prognosis_branch_t3/.
# Checklist ref : 4.3 (pre-processing code), 4.13 (rendering hyperparameters).
# =============================================================================
Step 3: ECG image generation pipeline
  Input : ukb_ecg_row/*.xml  +  data/ukb_ecg_clinical_labels.csv
  Output: external_data/ecg_images/{eid}_{date}_{layout}_s{styleN}.png

Pipeline:
  1. Parse XML -> 12-lead signal (mV, Resolution x LSB)
  2. 40 Hz zero-phase Butterworth low-pass filter
  3. Standard 12-lead image rendering (4 traditional styles by default, mixed
     portrait/landscape paper layouts)
  4. Every ECG generates all noise/style augmented variants; filtered by
     manifest at training time

Styles (restored 2026-07-30: the 8 styles below are what was actually used at
training time, including the black-grid color scheme; the 4 black-grid styles
were temporarily removed on 2026-07-09 for an unrelated experiment's needs,
and are now restored per the AAAI paper's Experimental Setup description of
"eight predefined strategies"):
  style1 : traditional style (pink paper + red grid + black trace) -- 12x1 layout (each lead its own row, full 10s)
  style2 : traditional style -- 6x2+1 layout
  style3 : traditional style -- 3x4+1 layout
  style4 : traditional style -- 3x4+1 layout + random Gaussian noise
  style5 : black-grid style (white paper + black/gray grid + black trace) -- 12x1 layout
  style6 : black-grid style -- 6x2+1 layout
  style7 : black-grid style -- 3x4+1 layout
  style8 : black-grid style -- 3x4+1 layout + random Gaussian noise

  Note (reproducibility disclosure): after style5-8's specific color constants
  were deleted on 2026-07-09, this repository has no version history to
  recover the original values from. The _BLACK_BG/_BLACK_MAJOR/_BLACK_MINOR
  values below are a reasonable reconstruction based on the written
  description "black grid, black trace," and are not guaranteed to match the
  original colors actually used at training time bit-for-bit. If the original
  color values can be found (e.g. old image files, old manifest records,
  external backups), the three constants below should be replaced.
"""
import os
import random
import argparse
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT      = Path(__file__).resolve().parents[1]
ECG_DIR   = ROOT / "ukb_ecg_row"
DATA_ROOT = Path(os.environ.get("PENG_THESIS_DATA_ROOT", ROOT / "external_data"))
OUT_DIR   = DATA_ROOT / "ecg_images"
LABEL_CSV = ROOT / "data" / "ukb_ecg_clinical_labels.csv"
if not LABEL_CSV.exists():
    LABEL_CSV = ROOT / "ukb_clincial_data_clean" / "ukb_ecg_clinical_labels.csv"

# -- ECG image parameters ------------------------------------------------
FS          = 500          # sampling rate, Hz
DURATION    = 10.0         # total duration, s
STRIP_SEC   = 2.5          # width per lead column, s
N_COLS      = 4            # number of columns
N_ROWS      = 3            # number of rows (excluding the rhythm strip)
MM_PER_SEC  = 25.0         # paper speed
MM_PER_MV   = 10.0         # gain
ROW_HEIGHT  = 2.5          # row-center spacing, mV; large enough for high-amplitude leads to avoid visual overlap between rows
FIG_W_IN    = 11.0         # figure width, inches
FIG_H_IN    = 8.5          # figure height, inches
DPI         = 58           # default batch output resolution; target ~100KB/image
OUTPUT_FORMAT = "jpg"      # jpg suits batch generation at the ~500K-image scale better than png
JPEG_QUALITY = 68

LAYOUTS = {
    "3x4+1": [
        ["I",   "aVR", "V1", "V4"],
        ["II",  "aVL", "V2", "V5"],
        ["III", "aVF", "V3", "V6"],
    ],
    "6x2+1": [
        ["I",   "V1"],
        ["II",  "V2"],
        ["III", "V3"],
        ["aVR", "V4"],
        ["aVL", "V5"],
        ["aVF", "V6"],
    ],
    # Full-disclosure layout: each lead gets its own row across the full
    # 10s strip, so no separate bottom rhythm strip is needed (see
    # `include_rhythm` in `_render_ecg`).
    "12x1": [
        ["I"], ["II"], ["III"], ["aVR"], ["aVL"], ["aVF"],
        ["V1"], ["V2"], ["V3"], ["V4"], ["V5"], ["V6"],
    ],
}
RHYTHM_LEAD = "II"

# Grid/paper color presets
# Traditional ECG paper: pink paper + red grid (calibrated against real ECG printout colors)
_TRAD_BG    = (0.988, 0.925, 0.914)
_TRAD_MAJOR = (0.86,  0.30,  0.32)
_TRAD_MINOR = (0.95,  0.70,  0.71)
_ECG_BLACK  = (0.0,   0.0,   0.0)
# Backward-compat: some scripts import _RED_MAJOR/_RED_MINOR by name
_RED_MAJOR  = _TRAD_MAJOR
_RED_MINOR  = _TRAD_MINOR

# Black-grid ECG paper: white paper + black/gray grid (reconstructed
# 2026-07-30, see the reproducibility disclosure in the module docstring
# above -- the original constants were lost along with the 2026-07-09
# deletion; these are a reasonable reconstruction based on the written
# description, and should be replaced if the original values are recovered).
_BLACK_BG    = (1.0,  1.0,  1.0)
_BLACK_MAJOR = (0.20, 0.20, 0.20)
_BLACK_MINOR = (0.75, 0.75, 0.75)

STYLE_NAMES = {
    1: "traditional_12x1",
    2: "traditional_6x2+1",
    3: "traditional_3x4+1",
    4: "traditional_3x4+1_noisy",
    5: "blackgrid_12x1",
    6: "blackgrid_6x2+1",
    7: "blackgrid_3x4+1",
    8: "blackgrid_3x4+1_noisy",
}

ALL_STYLES = sorted(STYLE_NAMES)
ALL_LAYOUTS = sorted(LAYOUTS)
DEFAULT_LAYOUTS = ["6x2+1"]
DEFAULT_STYLE_LAYOUTS = {
    1: "12x1",
    2: "6x2+1",
    3: "3x4+1",
    4: "3x4+1",
    5: "12x1",
    6: "6x2+1",
    7: "3x4+1",
    8: "3x4+1",
}


def style_render_params(style: int) -> dict:
    """Single source of truth for style -> (grid colors, paper background,
    noise) so step3 (UKB) and step4h (CODE-15%) render identically."""
    if style not in STYLE_NAMES:
        raise ValueError(f"Unknown style: {style}; expected one of {ALL_STYLES}")
    if style <= 4:
        return {
            "c_major": _TRAD_MAJOR,
            "c_minor": _TRAD_MINOR,
            "bg_color": _TRAD_BG,
            "grid": "red",
            "noisy": style == 4,
        }
    return {
        "c_major": _BLACK_MAJOR,
        "c_minor": _BLACK_MINOR,
        "bg_color": _BLACK_BG,
        "grid": "black",
        "noisy": style == 8,
    }


def expected_image_path(out_dir: Path, xml_path: Path, layout_name: str, style: int,
                        output_format: str = OUTPUT_FORMAT) -> Path:
    ext = "jpg" if output_format.lower() in {"jpg", "jpeg"} else "png"
    return out_dir / f"{xml_path.stem}_{layout_name}_s{style}.{ext}"


def image_is_valid(path: Path) -> bool:
    """For resume support: confirms the file exists and PIL can fully decode
    it, so a corrupt half-written image is not mistaken for a completed one."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
        return True
    except Exception:
        return False


def _atomic_save_image(img: Image.Image, dst_path: Path,
                       output_format: str = OUTPUT_FORMAT,
                       jpeg_quality: int = JPEG_QUALITY) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    fmt = output_format.lower()
    if fmt in {"jpg", "jpeg"}:
        img.convert("RGB").save(
            str(tmp_path),
            format="JPEG",
            quality=jpeg_quality,
            optimize=True,
            progressive=True,
            subsampling=0,
        )
    elif fmt == "png":
        img.convert("RGB").save(str(tmp_path), format="PNG", optimize=True)
    else:
        raise ValueError(f"Unsupported output format: {output_format}")
    tmp_path.replace(dst_path)


def variant_record(xml_path: Path, out_path: Path, layout_name: str, style: int,
                   status: str, **kwargs) -> dict:
    eid = int(xml_path.stem.split("_")[0])
    record = {
        "eid": eid,
        "xml_stem": xml_path.stem,
        "xml": str(xml_path),
        "image": str(out_path),
        "layout": layout_name,
        "style": style,
        "style_name": STYLE_NAMES[style],
        "status": status,
    }
    record.update(kwargs)
    return record


def add_label_metadata(record: dict, label_lookup: dict, variant_policy: str | None = None) -> dict:
    """Merge the label/clinical columns for the same eid from
    ukb_ecg_clinical_labels.csv into a manifest row."""
    label_info = label_lookup.get(record["eid"], {})
    merged = {**record, **label_info}
    af = int(merged.get("AF", 0) or 0)
    ihd = int(merged.get("IHD", 0) or 0)
    merged["is_disease_sample"] = int((af == 1) or (ihd == 1))
    if variant_policy is not None:
        merged["variant_policy"] = variant_policy
    elif "variant_policy" not in merged:
        merged["variant_policy"] = "all_styles_mixed_layouts"
    return merged


def save_manifest(manifest_path: Path, rows: list) -> None:
    """Merge the previous manifest with this run's records; for the same
    image, keep the most recent state."""
    frames = []
    if manifest_path.exists():
        try:
            frames.append(pd.read_csv(manifest_path, low_memory=False))
        except Exception as exc:
            print(f"[Step 3] Failed to read the existing manifest, rebuilding: {exc}")
    if rows:
        frames.append(pd.DataFrame(rows))
    if not frames:
        return
    manifest = pd.concat(frames, ignore_index=True)
    if "image" in manifest.columns:
        non_image_cols = [c for c in manifest.columns if c != "image"]
        manifest[non_image_cols] = (
            manifest.groupby("image", sort=False, dropna=False)[non_image_cols].ffill()
        )
        manifest = manifest.drop_duplicates(subset=["image"], keep="last")
    sort_cols = [c for c in ["xml", "layout", "style"] if c in manifest.columns]
    if sort_cols:
        manifest = manifest.sort_values(sort_cols)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)


# =========================================================================
# 1.  XML parsing
# =========================================================================
def parse_xml(xml_path: Path) -> dict:
    """Returns a {lead_name: np.ndarray (mV)} dict."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    strip = root.find(".//StripData")
    if strip is None:
        raise ValueError("No StripData found in the XML")
    res   = float(strip.findtext("Resolution"))        # uV / LSB
    leads = {}
    for wd in strip.findall("WaveformData"):
        name   = wd.get("lead")
        values = np.array([int(v) for v in wd.text.strip().split(",") if v.strip() != ""],
                          dtype=np.float32)
        sig = values * res / 1000.0                    # -> mV
        leads[name] = sig - np.median(sig)             # remove the XML/ADC DC offset
    expected = set().union(*(set(sum(layout, [])) for layout in LAYOUTS.values())) | {RHYTHM_LEAD}
    missing = sorted(expected - set(leads))
    if missing:
        raise ValueError(f"XML is missing leads: {', '.join(missing)}")
    return leads


# =========================================================================
# 2.  40 Hz low-pass filter
# =========================================================================
def lowpass_filter(leads: dict, cutoff: float = 40.0, fs: int = FS,
                   order: int = 4, baseline_cutoff: float = 0.5) -> dict:
    """Zero-phase filtering: first a 0.5Hz high-pass to remove baseline
    wander, then a 40Hz low-pass."""
    nyq = fs / 2.0
    bh, ah = butter(2, baseline_cutoff / nyq, btype="high")
    bl, al = butter(order, cutoff / nyq, btype="low")
    filtered = {}
    for name, sig in leads.items():
        sig = filtfilt(bh, ah, sig)
        filtered[name] = filtfilt(bl, al, sig)
    return filtered


def save_filter_preview(xml_files: list, out_path: Path, max_files: int = 10) -> None:
    """
    Saves a small filter QC figure: for each XML, take the first 4 seconds of
    lead II and overlay raw vs. 40Hz filtered.
    Used only when doing a trial run, to avoid dumping a large number of
    extra intermediate images per ECG.
    """
    rows = []
    for xml_path in xml_files[:max_files]:
        try:
            raw = parse_xml(xml_path)
            filtered = lowpass_filter(raw)
            rows.append((xml_path.stem, raw[RHYTHM_LEAD], filtered[RHYTHM_LEAD]))
        except Exception as exc:
            print(f"  [filter preview skipped] {xml_path.name}: {exc}")

    if not rows:
        return

    preview_sec = 4
    n_samples = int(preview_sec * FS)
    t = np.arange(n_samples) / FS
    fig_h = max(2.0, 1.2 * len(rows))
    fig, axes = plt.subplots(len(rows), 1, figsize=(10, fig_h), dpi=160, sharex=True)
    if len(rows) == 1:
        axes = [axes]

    for ax, (stem, raw_sig, filtered_sig) in zip(axes, rows):
        ax.plot(t, raw_sig[:n_samples], color=(0.65, 0.65, 0.65), linewidth=0.55, label="raw")
        ax.plot(t, filtered_sig[:n_samples], color=(0.0, 0.0, 0.0), linewidth=0.75, label="40Hz")
        ax.set_ylabel(stem.split("_")[0], fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(True, linewidth=0.2, color=(0.88, 0.88, 0.88))

    axes[0].legend(loc="upper right", fontsize=7)
    axes[-1].set_xlabel("seconds", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), facecolor="white")
    plt.close(fig)


# =========================================================================
# 3.  ECG image rendering
# =========================================================================
def _render_ecg(leads: dict, layout_name: str, color_major, color_minor, color_line,
                out_path: Path, line_width: float = 0.6, add_report_text: bool = False,
                bg_color=(1.0, 1.0, 1.0)) -> None:
    """
    Draws a standard 12-lead ECG + bottom rhythm strip on one figure and
    saves it as a PNG.
    Coordinate system: x-axis = time (s), y-axis = relative mV (each row
    offset-stacked by its center line)
    """
    n_samples   = int(DURATION * FS)
    layout = LAYOUTS[layout_name]
    n_rows = len(layout)
    n_cols = max(len(row) for row in layout)
    strip_sec = DURATION / n_cols
    strip_samp = int(strip_sec * FS)

    # Single-column (full-disclosure) layouts already show every lead across
    # the whole duration, so the extra bottom rhythm strip would just repeat
    # lead II a second time. Only add it for multi-column layouts.
    include_rhythm = n_cols > 1
    extra_rows = 1 if include_rhythm else 0

    # Row-center y-coordinate: multi-row leads stack top to bottom; when a
    # rhythm strip is present, it sits at the very bottom.
    def lead_row_center(row_idx):               # row_idx: 0=top row, 1=middle row, 2=bottom row...
        return ROW_HEIGHT * (n_rows - row_idx - 0.5 + extra_rows)

    def rhythm_row_center():
        return ROW_HEIGHT * 0.5

    total_height_mv = ROW_HEIGHT * (n_rows + extra_rows)
    x_per_strip = strip_sec

    fig_h_in = FIG_H_IN * (n_rows + extra_rows) / 4.0
    fig, ax = plt.subplots(figsize=(FIG_W_IN, fig_h_in), dpi=DPI)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, DURATION)
    ax.set_ylim(0, total_height_mv)
    ax.set_aspect("auto")
    ax.tick_params(
        which="both",
        left=False,
        right=False,
        top=False,
        bottom=False,
        labelleft=False,
        labelbottom=False,
    )
    for spine in ax.spines.values():
        spine.set_visible(False)

    # -- grid ------------------------------------------------------------
    x_minor = 1.0 / FS * 20    # 0.04 s minor grid (1 mm @ 25mm/s)
    x_major = 0.2               # 0.2 s major grid  (5 mm @ 25mm/s)
    y_minor = 0.1               # 0.1 mV minor grid
    y_major = 0.5               # 0.5 mV major grid

    ax.set_xticks(np.arange(0, DURATION + x_major, x_major))
    ax.set_yticks(np.arange(0, total_height_mv + y_major, y_major))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(x_minor))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(y_minor))
    ax.grid(which="major", linestyle="-", linewidth=0.5, color=color_major)
    ax.grid(which="minor", linestyle="-", linewidth=0.3, color=color_minor)
    ax.set_facecolor(bg_color)
    fig.patch.set_facecolor(bg_color)

    t = np.linspace(0, DURATION, n_samples, endpoint=False)

    # -- lead rows ---------------------------------------------------------
    for row_idx, row_leads in enumerate(layout):
        y_center = lead_row_center(row_idx)
        for col_idx, lead_name in enumerate(row_leads):
            if lead_name not in leads:
                continue
            x_start = col_idx * x_per_strip
            s_start = col_idx * strip_samp
            s_end   = s_start + strip_samp
            sig  = leads[lead_name][s_start:s_end]
            t_strip = np.arange(len(sig)) / FS + x_start
            ax.plot(t_strip, sig + y_center, color=color_line,
                    linewidth=line_width, rasterized=True)
            # lead label
            ax.text(x_start + 0.02, y_center + ROW_HEIGHT * 0.42,
                    lead_name, fontsize=5, color=color_line,
                    verticalalignment="top")

    # -- bottom rhythm strip (full-duration lead II; single-column layouts
    # already contain every lead in full, so this is skipped for them) -----
    if include_rhythm and RHYTHM_LEAD in leads:
        y_center = rhythm_row_center()
        sig = leads[RHYTHM_LEAD][:n_samples]
        ax.plot(t[:n_samples], sig + y_center, color=color_line,
                linewidth=line_width, rasterized=True)
        ax.text(0.02, y_center + ROW_HEIGHT * 0.42,
                f"{RHYTHM_LEAD} rhythm", fontsize=5, color=color_line,
                verticalalignment="top")

    # -- scale annotation --------------------------------------------------
    ax.text(0.05, total_height_mv - 0.05, "25 mm/s  10 mm/mV",
            fontsize=5, color=color_line,
            verticalalignment="top", horizontalalignment="left")
    if add_report_text:
        report_lines = [
            f"ID {random.randint(1000000, 9999999)}  RESTING ECG",
            f"{random.randint(45, 82)} yr  {random.choice(['M', 'F'])}  HR {random.randint(58, 118)} bpm",
            random.choice(["Unconfirmed report", "Auto interpretation", "Printed by CardioSoft"]),
        ]
        for i, text in enumerate(report_lines):
            ax.text(6.3, total_height_mv - 0.15 - i * 0.18, text,
                    fontsize=5, color=color_line, alpha=0.65,
                    verticalalignment="top", horizontalalignment="left")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), dpi=DPI, bbox_inches="tight",
                facecolor=bg_color, format="png")
    plt.close(fig)
    plt.clf()
    plt.cla()


# =========================================================================
# 4.  Image augmentation
# =========================================================================
def _add_gaussian_noise(img_arr: np.ndarray, std: float) -> np.ndarray:
    noise = np.random.normal(0, std, img_arr.shape)
    return np.clip(img_arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _warm_tint(img_arr: np.ndarray, r_gain=1.08, g_gain=1.03, b_gain=0.82) -> np.ndarray:
    """Simulates old-paper yellowing (boost R/G, reduce B)."""
    out = img_arr.astype(np.float32).copy()
    out[:, :, 0] = np.clip(out[:, :, 0] * r_gain, 0, 255)
    out[:, :, 1] = np.clip(out[:, :, 1] * g_gain, 0, 255)
    out[:, :, 2] = np.clip(out[:, :, 2] * b_gain, 0, 255)
    return out.astype(np.uint8)


def _strong_yellow_tint(img_arr: np.ndarray) -> np.ndarray:
    out = _warm_tint(img_arr, r_gain=1.12, g_gain=1.07, b_gain=0.62)
    paper = np.array([248, 231, 176], dtype=np.float32)
    out = out.astype(np.float32) * 0.80 + paper * 0.20
    return np.clip(out, 0, 255).astype(np.uint8)


def _rotate_image(img_arr: np.ndarray, angle: float) -> np.ndarray:
    """Rotates the image against a white background."""
    img_pil = Image.fromarray(img_arr)
    rotated = img_pil.rotate(angle, fillcolor=(255, 255, 255), expand=False)
    return np.array(rotated)


def _fade_to_paper(img_arr: np.ndarray, strength: float = 0.18) -> np.ndarray:
    paper = np.array([246, 242, 222], dtype=np.float32)
    out = img_arr.astype(np.float32)
    out = out * (1.0 - strength) + paper * strength
    return np.clip(out, 0, 255).astype(np.uint8)


def _add_scan_streaks(img_arr: np.ndarray, strength: float = 10.0) -> np.ndarray:
    h, w, _ = img_arr.shape
    col_noise = np.random.normal(0, strength, (1, w, 1))
    row_noise = np.random.normal(0, strength * 0.45, (h, 1, 1))
    out = img_arr.astype(np.float32) + col_noise + row_noise
    return np.clip(out, 0, 255).astype(np.uint8)


def _add_paper_creases(img_arr: np.ndarray, count: int = 5, strength: float = 26.0) -> np.ndarray:
    """Add broad fold shadows and thin crease highlights to mimic wrinkled ECG paper."""
    h, w, _ = img_arr.shape
    yy, xx = np.mgrid[0:h, 0:w]
    shading = np.zeros((h, w), dtype=np.float32)

    for _ in range(count):
        vertical = random.random() < 0.55
        pos = random.uniform(0.12, 0.88) * (w if vertical else h)
        width = random.uniform(10, 36)
        sign = random.choice([-1, 1])
        if vertical:
            wobble = random.uniform(10, 38) * np.sin(yy / random.uniform(80, 180))
            dist = np.abs(xx - (pos + wobble))
        else:
            wobble = random.uniform(8, 28) * np.sin(xx / random.uniform(90, 210))
            dist = np.abs(yy - (pos + wobble))
        fold = np.exp(-(dist ** 2) / (2 * width ** 2))
        crease = np.exp(-(dist ** 2) / (2 * random.uniform(1.2, 3.5) ** 2))
        shading += sign * strength * fold
        shading += -sign * strength * 0.45 * crease

    out = img_arr.astype(np.float32) + shading[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _add_camera_shadow(img_arr: np.ndarray, strength: float = 38.0) -> np.ndarray:
    h, w, _ = img_arr.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cx = random.uniform(0.2, 0.8) * w
    cy = random.uniform(0.2, 0.8) * h
    dist = ((xx - cx) / w) ** 2 + ((yy - cy) / h) ** 2
    vignette = dist / max(dist.max(), 1e-6)
    edge_shadow = -strength * vignette
    side_band = np.linspace(random.uniform(-16, 4), random.uniform(2, -20), w)[None, :]
    out = img_arr.astype(np.float32) + edge_shadow[:, :, None] + side_band[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _to_photocopy_gray(img_arr: np.ndarray, contrast: float = 1.45) -> np.ndarray:
    gray = np.array(Image.fromarray(img_arr).convert("L"), dtype=np.float32)
    gray = (gray - 128.0) * contrast + 128.0
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


def _draw_text(draw: ImageDraw.ImageDraw, pos: tuple[int, int], text: str,
               font: ImageFont.ImageFont, fill=(35, 35, 35)) -> None:
    draw.text(pos, text, font=font, fill=fill)


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _compose_report_page(img_arr: np.ndarray, xml_stem: str) -> np.ndarray:
    """
    Keep the final image size unchanged: top area is a fake report header,
    ECG paper is compressed into the lower frame.
    """
    src = Image.fromarray(img_arr).convert("RGB")
    w, h = src.size
    header_h = int(h * random.uniform(0.30, 0.38))
    margin = int(w * 0.035)
    canvas = Image.new("RGB", (w, h), (248, 247, 239))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(max(16, int(h * 0.012)))
    title_font = _load_font(max(20, int(h * 0.016)))
    small_font = _load_font(max(13, int(h * 0.009)))

    hospitals = [
        "North Valley Medical Center",
        "Riverside Cardiology Unit",
        "Metro Heart Institute",
        "General Hospital ECG Lab",
        "Community Health Clinic",
    ]
    surnames = ["MARTIN", "LEE", "PATEL", "WILSON", "ZHANG", "BROWN", "TAYLOR"]
    given = ["ALEX", "SAM", "JORDAN", "CHRIS", "MORGAN", "KAI", "RILEY"]
    pseudo_id = f"P{random.randint(100000, 999999)}"
    accession = f"ECG-{random.randint(10000000, 99999999)}"
    report_date = f"{random.randint(1, 28):02d}/{random.randint(1, 12):02d}/{random.randint(2015, 2025)}"
    age = random.randint(42, 86)
    sex = random.choice(["M", "F"])
    hr = random.randint(52, 124)

    band_h = int(header_h * 0.18)
    draw.rectangle((0, 0, w, band_h), fill=(35, 47, 58))
    _draw_text(draw, (margin, int(band_h * 0.22)), random.choice(hospitals), title_font, fill=(245, 245, 245))
    _draw_text(draw, (int(w * 0.66), int(band_h * 0.30)), "RESTING 12-LEAD ECG", font, fill=(245, 245, 245))

    panel_top = band_h + int(header_h * 0.06)
    panel_bottom = header_h - int(header_h * 0.12)
    left_x = margin
    mid_x = int(w * 0.50)
    right_x = int(w * 0.76)
    draw.rectangle((margin, panel_top, w - margin, panel_bottom), outline=(150, 150, 150), width=2)
    draw.line((mid_x, panel_top, mid_x, panel_bottom), fill=(165, 165, 165), width=1)
    draw.line((right_x, panel_top, right_x, panel_bottom), fill=(165, 165, 165), width=1)
    for frac in [0.34, 0.67]:
        y = panel_top + int((panel_bottom - panel_top) * frac)
        draw.line((margin, y, w - margin, y), fill=(190, 190, 190), width=1)

    _draw_text(draw, (left_x + 14, panel_top + 10), f"Patient: {random.choice(given)} {random.choice(surnames)}", font)
    _draw_text(draw, (left_x + 14, panel_top + int((panel_bottom-panel_top)*0.38)), f"Patient ID: {pseudo_id}", font)
    _draw_text(draw, (left_x + 14, panel_top + int((panel_bottom-panel_top)*0.71)), f"Accession: {accession}", font)
    _draw_text(draw, (mid_x + 14, panel_top + 10), f"Age/Sex: {age}/{sex}", font)
    _draw_text(draw, (mid_x + 14, panel_top + int((panel_bottom-panel_top)*0.38)), f"Date: {report_date}", font)
    _draw_text(draw, (mid_x + 14, panel_top + int((panel_bottom-panel_top)*0.71)), f"Heart rate: {hr} bpm", font)
    _draw_text(draw, (right_x + 14, panel_top + 10), random.choice([
        "Unconfirmed automated interpretation",
        "Preliminary report - physician review required",
        "Routine ECG acquisition",
        "Printed from ECG management system",
    ]), small_font)
    _draw_text(draw, (right_x + 14, panel_top + int((panel_bottom-panel_top)*0.38)), f"Device: ECG-{random.randint(1000, 9999)}", font, fill=(70, 70, 70))
    _draw_text(draw, (right_x + 14, panel_top + int((panel_bottom-panel_top)*0.71)), random.choice([
        "Normal calibration",
        "Filter: 0.5-40 Hz",
        "Speed 25 mm/s",
    ]), font, fill=(70, 70, 70))
    draw.line((margin, header_h - 8, w - margin, header_h - 8), fill=(80, 80, 80), width=2)

    ecg_top = header_h + int(h * 0.015)
    ecg_h = h - ecg_top - int(h * 0.02)
    ecg_w = w - 2 * margin
    resized = src.resize((ecg_w, ecg_h), Image.Resampling.BICUBIC)
    canvas.paste(resized, (margin, ecg_top))
    draw.rectangle((margin, ecg_top, margin + ecg_w - 1, ecg_top + ecg_h - 1),
                   outline=(125, 125, 125), width=1)
    return np.array(canvas)


def _apply_augmentation(img_arr: np.ndarray, noise_std: float,
                        rotate_deg: float, warm: bool,
                        blur_radius: float = 0.0,
                        paper_fade: float = 0.0,
                        scan_streaks: float = 0.0,
                        creases: bool = False,
                        camera_shadow: bool = False,
                        photocopy_gray: bool = False,
                        strong_yellow: bool = False) -> np.ndarray:
    out = img_arr.copy()
    if photocopy_gray:
        out = _to_photocopy_gray(out)
    if rotate_deg != 0:
        out = _rotate_image(out, rotate_deg)
    if strong_yellow:
        out = _strong_yellow_tint(out)
    if warm:
        out = _warm_tint(out)
    if paper_fade > 0:
        out = _fade_to_paper(out, paper_fade)
    if creases:
        out = _add_paper_creases(out, count=random.randint(3, 7), strength=random.uniform(16, 34))
    if camera_shadow:
        out = _add_camera_shadow(out, strength=random.uniform(24, 52))
    if scan_streaks > 0:
        out = _add_scan_streaks(out, scan_streaks)
    if blur_radius > 0:
        out = np.array(Image.fromarray(out).filter(ImageFilter.GaussianBlur(radius=blur_radius)))
    if noise_std > 0:
        out = _add_gaussian_noise(out, noise_std)
    return out


def _save_augmented(img_arr: np.ndarray, path: Path,
                    output_format: str = OUTPUT_FORMAT,
                    jpeg_quality: int = JPEG_QUALITY) -> None:
    _atomic_save_image(Image.fromarray(img_arr), path, output_format, jpeg_quality)


def _save_rgb_atomic(src_path: Path, dst_path: Path,
                     output_format: str = OUTPUT_FORMAT,
                     jpeg_quality: int = JPEG_QUALITY) -> None:
    with Image.open(str(src_path)) as img:
        _atomic_save_image(img.convert("RGB"), dst_path, output_format, jpeg_quality)


# =========================================================================
# 5.  Single-file processing
# =========================================================================
def process_one(xml_path: Path, variants: list, out_dir: Path, seed: int | None = None,
                overwrite: bool = False,
                output_format: str = OUTPUT_FORMAT,
                jpeg_quality: int = JPEG_QUALITY) -> list:
    """
    Generates ECG images for the given layout/style combinations from one
    XML file, and returns the generation records.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed % (2**32 - 1))

    stem = xml_path.stem          # e.g. "1000014_30112017"
    try:
        leads = parse_xml(xml_path)
        leads = lowpass_filter(leads)
    except Exception as e:
        print(f"  [skipped] {xml_path.name}: {e}")
        return []

    generated = []

    with tempfile.TemporaryDirectory(prefix="ecg_image_gen_") as tmp_dir:
        tmp_dir = Path(tmp_dir)
        for layout_name, style in variants:
            out_path = expected_image_path(out_dir, xml_path, layout_name, style, output_format)
            if not overwrite and image_is_valid(out_path):
                generated.append(variant_record(
                    xml_path,
                    out_path,
                    layout_name,
                    style,
                    "skipped_exists",
                ))
                continue

            # -- choose color/paper scheme (the single source of truth for styles 1-8) --
            params = style_render_params(style)
            c_major, c_minor, bg_color, grid = (
                params["c_major"], params["c_minor"], params["bg_color"], params["grid"]
            )

            # -- render the base image into a temp dir; auto-deleted once the final image is done --
            base_path = tmp_dir / f"{stem}_{layout_name}_s{style}_base.png"
            _render_ecg(
                leads,
                layout_name,
                c_major,
                c_minor,
                _ECG_BLACK,
                base_path,
                line_width=random.uniform(0.55, 0.9),
                add_report_text=False,
                bg_color=bg_color,
            )

            noise_std = 0.0
            paper_orientation = "portrait" if layout_name in ("6x2+1", "12x1") else "landscape"
            if not params["noisy"]:
                _save_rgb_atomic(base_path, out_path, output_format, jpeg_quality)
            else:
                img_arr = np.array(Image.open(str(base_path)).convert("RGB"))
                noise_std = random.uniform(8, 20)
                img_out = _apply_augmentation(img_arr, noise_std, 0.0, warm=False)
                _save_augmented(img_out, out_path, output_format, jpeg_quality)

            generated.append({
                **variant_record(xml_path, out_path, layout_name, style, "created"),
                "grid": grid,
                "gaussian_noise_std": round(noise_std, 3),
                "paper_orientation": paper_orientation,
            })

    return generated


# =========================================================================
# 6.  Batch entry point
# =========================================================================
def run(ecg_dir: Path = ECG_DIR,
        label_csv: Path = LABEL_CSV,
        out_dir: Path = OUT_DIR,
        eid_files: list[Path] | None = None,
        workers: int = 4,
        limit: int = 10,
        seed: int = 2026,
        dpi: int = DPI,
        filter_preview: bool = True,
        force_all_styles: bool = False,
        layouts: list[str] | None = None,
        styles: list[int] | None = None,
        all_layouts: bool = False,
        overwrite: bool = False,
        output_format: str = OUTPUT_FORMAT,
        jpeg_quality: int = JPEG_QUALITY):
    """
    Main entry point.
      limit > 0 : process only the first `limit` files (for debugging)
      workers   : number of parallel processes
      dpi       : output rendering resolution; default 58, target ~100KB/image
      layouts   : by default each style uses its preset portrait/landscape layout;
                  if `layouts` is given, generate that layout list x the selected styles instead
      styles    : default 1-8; for the clean, high-quality thesis style use --styles 1 (red grid only)
      all_layouts : if True, generate every layout x the 4 traditional styles
      force_all_styles : kept for backward compatibility; currently every sample always generates all styles
      overwrite : if True, ignore resume logic and regenerate images that already exist
      output_format : jpg or png; defaults to jpg for full-scale runs, to avoid PNG filling the disk
    """
    global DPI
    DPI = dpi
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    out_dir.mkdir(parents=True, exist_ok=True)
    if all_layouts:
        active_layouts = ALL_LAYOUTS
    elif layouts:
        active_layouts = layouts
    else:
        active_layouts = None
    if active_layouts is not None:
        unknown_layouts = sorted(set(active_layouts) - set(ALL_LAYOUTS))
        if unknown_layouts:
            raise ValueError(f"Unknown layout(s): {', '.join(unknown_layouts)}; choices: {', '.join(ALL_LAYOUTS)}")
    active_styles = styles if styles else ALL_STYLES
    unknown_styles = sorted(set(active_styles) - set(ALL_STYLES))
    if unknown_styles:
        raise ValueError(f"Unknown style(s): {unknown_styles}; choices: {ALL_STYLES}")

    # Load labels to determine which eids have AF/IHD; the manifest also
    # inherits the label/clinical columns from this table directly
    labels = pd.read_csv(label_csv, low_memory=False)
    if "IHD" not in labels.columns and "Ischemic_Heart_Disease" in labels.columns:
        labels["IHD"] = labels["Ischemic_Heart_Disease"]
    required_cols = {"eid", "AF", "IHD"}
    missing_cols = required_cols - set(labels.columns)
    if missing_cols:
        raise ValueError(f"Label table is missing column(s): {', '.join(sorted(missing_cols))}")
    labels["eid"] = labels["eid"].astype(int)
    labels = labels.drop_duplicates(subset=["eid"], keep="first").copy()
    label_lookup = labels.set_index("eid").to_dict(orient="index")
    disease_eids = set(labels[(labels["AF"] == 1) | (labels["IHD"] == 1)]["eid"])

    xml_files = sorted(ecg_dir.glob("*.xml"))
    if eid_files:
        requested_eids: set[int] = set()
        for eid_file in eid_files:
            requested = pd.read_csv(eid_file)
            if "eid" not in requested.columns:
                raise ValueError(f"eid file is missing an eid column: {eid_file}")
            requested_eids.update(pd.to_numeric(requested["eid"], errors="raise").astype(int))
        xml_files = [p for p in xml_files if int(p.stem.split("_")[0]) in requested_eids]
        found_eids = {int(p.stem.split("_")[0]) for p in xml_files}
        print(
            f"[Step 3] eid filter: requested {len(requested_eids)}, found XML for {len(found_eids)}, "
            f"missing {len(requested_eids - found_eids)}"
        )
    if limit > 0:
        xml_files = xml_files[:limit]

    print(f"[Step 3] Total ECG files: {len(xml_files)}")
    print(f"[Step 3] AF/IHD patient eid count: {len(disease_eids)}")
    print(f"[Step 3] DPI: {DPI}")
    print(f"[Step 3] Output format: {output_format.upper()}" + (f" quality={jpeg_quality}" if output_format.lower() in {"jpg", "jpeg"} else ""))
    if active_layouts is None:
        default_layout_desc = ", ".join(f"s{style}:{DEFAULT_STYLE_LAYOUTS[style]}" for style in active_styles)
        print(f"[Step 3] Current layout: style-specific ({default_layout_desc})")
        print(f"[Step 3] Images generated per ECG: {len(active_styles)} style(s) = {len(active_styles)} image(s) (mixed portrait/landscape paper)")
    else:
        print(f"[Step 3] Current layout: {', '.join(active_layouts)}")
        print(f"[Step 3] Current style: {', '.join(str(s) for s in active_styles)}")
        print(f"[Step 3] Images generated per ECG: {len(active_layouts)} layout(s) x {len(active_styles)} style(s) = {len(active_layouts) * len(active_styles)} image(s)")
    if limit > 0:
        print(f"[Step 3] Currently in trial mode: first {limit} XML file(s)")
    if force_all_styles:
        print("[Step 3] --force-all-styles is already the default behavior")
    if overwrite:
        print("[Step 3] overwrite mode: existing images will also be regenerated")

    if filter_preview:
        preview_path = out_dir / "filter_preview_leadII_raw_vs_40hz.png"
        save_filter_preview(xml_files, preview_path, max_files=min(10, len(xml_files)))
        print(f"[Step 3] Filter preview: {preview_path}")

    tasks = []
    manifest_rows = []
    skipped_existing = 0
    for idx, xf in enumerate(xml_files):
        missing_variants = []
        if active_layouts is None:
            variants = [(DEFAULT_STYLE_LAYOUTS[style], style) for style in active_styles]
            variant_policy = "all_styles_mixed_layouts"
        else:
            variants = [(layout, style) for layout in active_layouts for style in active_styles]
            variant_policy = "all_styles_selected_layouts"
        for layout_name, style in variants:
            out_path = expected_image_path(out_dir, xf, layout_name, style, output_format)
            if not overwrite and image_is_valid(out_path):
                skipped_existing += 1
                manifest_rows.append(add_label_metadata(
                    variant_record(
                        xf,
                        out_path,
                        layout_name,
                        style,
                        "skipped_exists",
                        variant_policy=variant_policy,
                    ),
                    label_lookup,
                ))
            else:
                missing_variants.append((layout_name, style))

        if missing_variants:
            tasks.append((idx, xf, missing_variants, out_dir, variant_policy))

    total_missing = sum(len(t[2]) for t in tasks)
    print(f"[Step 3] Already exist and valid, skipped: {skipped_existing}")
    print(f"[Step 3] Need to generate this run: {total_missing}")

    done = 0
    errors = 0
    if workers == 1:
        for idx, xf, variants, od, variant_policy in tasks:
            results = process_one(
                xf, variants, od, seed + idx, overwrite=overwrite,
                output_format=output_format, jpeg_quality=jpeg_quality,
            )
            done += len(results)
            manifest_rows.extend(add_label_metadata(r, label_lookup, variant_policy) for r in results)
            if not results:
                errors += 1
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(
                process_one, xf, variants, od, seed + idx, overwrite,
                output_format, jpeg_quality,
            ): variant_policy
                       for idx, xf, variants, od, variant_policy in tasks}
            for fut in as_completed(futures):
                variant_policy = futures[fut]
                results = fut.result()
                done   += len(results)
                manifest_rows.extend(add_label_metadata(r, label_lookup, variant_policy) for r in results)
                if not results:
                    errors += 1

    manifest_path = out_dir / "manifest.csv"
    if manifest_rows:
        save_manifest(manifest_path, manifest_rows)
        print(f"[Step 3] manifest: {manifest_path}")

    print(f"\n[Step 3] done: {done} image(s) newly generated/confirmed, skipped: {skipped_existing}, errors: {errors} file(s)")
    print(f"[Step 3] Output directory: {out_dir}")


# =========================================================================
# CLI
# =========================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ECG image generation pipeline")
    parser.add_argument("--ecg-dir",   default=str(ECG_DIR))
    parser.add_argument("--label-csv", default=str(LABEL_CSV))
    parser.add_argument("--out-dir",   default=str(OUT_DIR))
    parser.add_argument("--eid-files", type=Path, nargs="+", default=None,
                        help="Optional CSV(s) (must each contain an eid column); the union of eids is taken, generating only that fixed evaluation cohort")
    parser.add_argument("--workers",   type=int, default=4,
                        help="Number of parallel processes (1 = no parallelism)")
    parser.add_argument("--limit",     type=int, default=10,
                        help="Debug: process only the first N XML files; 0 processes all")
    parser.add_argument("--seed",      type=int, default=2026,
                        help="Random seed controlling the noise parameters")
    parser.add_argument("--dpi",       type=int, default=DPI,
                        help="Output rendering DPI; default 58, target ~100KB/image")
    parser.add_argument("--no-filter-preview", action="store_true",
                        help="Do not generate the lead II raw vs. 40Hz filtered preview image")
    parser.add_argument("--force-all-styles", action="store_true",
                        help="Kept for backward compatibility; every ECG now generates all styles by default")
    parser.add_argument("--layouts", nargs="+", choices=ALL_LAYOUTS, default=None,
                        help="Select which ECG layout(s) to generate; by default each style uses its preset portrait/landscape layout, so each ECG produces 8 images")
    parser.add_argument("--styles", nargs="+", type=int, choices=ALL_STYLES, default=None,
                        help="Select which style(s) to generate; e.g. for the clean high-quality thesis style use --styles 1")
    parser.add_argument("--all-layouts", action="store_true",
                        help="Generate every layout x every style; currently 3x4=12 images/ECG")
    parser.add_argument("--output-format", choices=["jpg", "jpeg", "png"], default=OUTPUT_FORMAT,
                        help="Output image format; defaults to jpg for full-scale runs to control file size")
    parser.add_argument("--jpeg-quality", type=int, default=JPEG_QUALITY,
                        help="JPEG quality, suggested range 80-92")
    parser.add_argument("--overwrite", action="store_true",
                        help="Disable resume-skip logic and regenerate images that already exist")
    args = parser.parse_args()

    run(ecg_dir  = Path(args.ecg_dir),
        label_csv= Path(args.label_csv),
        out_dir  = Path(args.out_dir),
        eid_files= args.eid_files,
        workers  = args.workers,
        limit    = args.limit,
        seed     = args.seed,
        dpi      = args.dpi,
        filter_preview=not args.no_filter_preview,
        force_all_styles=args.force_all_styles,
        layouts=args.layouts,
        styles=args.styles,
        all_layouts=args.all_layouts,
        overwrite=args.overwrite,
        output_format=args.output_format,
        jpeg_quality=args.jpeg_quality)
