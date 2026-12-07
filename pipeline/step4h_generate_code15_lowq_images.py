#!/usr/bin/env python3
"""Generate CODE-15% low-quality ECG images from HDF5 tracings.

This mirrors the UKB low-quality image strategy:
  - filter each ECG before plotting;
  - 8 mixed layout/style variants for positive samples;
  - 1 deterministic style for negative samples;
  - patient-level split is inherited from the CODE manifest.

The default task is 5-year mortality on the CODE index ECGs with follow-up.
"""
from __future__ import annotations

import argparse
import json
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image
from scipy.signal import butter, filtfilt

import step3_ecg_image_gen as ukb_img


ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external_data"
DEFAULT_MANIFEST = EXT / "code15_manifests" / "code15_task4_index_mortality_recovered_manifest.csv"
DEFAULT_OUT_DIR = EXT / "code15_images_lowq_5y_mortality"
CODE_FS = 400
CODE_DURATION = 4096 / CODE_FS
RHYTHM_LEAD = "II"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

_FILES: dict[str, h5py.File] = {}
_INDEX: dict[str, dict[int, int]] = {}


def configure_renderer(dpi: int) -> None:
    ukb_img.FS = CODE_FS
    ukb_img.DURATION = CODE_DURATION
    ukb_img.DPI = dpi


def image_is_valid(path: Path) -> bool:
    return ukb_img.image_is_valid(path)


def expected_image_path(out_dir: Path, exam_id: int, layout_name: str, style: int, output_format: str) -> Path:
    ext = "jpg" if output_format.lower() in {"jpg", "jpeg"} else "png"
    return out_dir / f"code15_exam{int(exam_id)}_{layout_name}_s{int(style)}.{ext}"


def stable_negative_style(patient_id: int, styles: list[int]) -> int:
    return styles[int(patient_id) % len(styles)]


def build_image_plan(
    manifest: pd.DataFrame,
    out_dir: Path,
    label_col: str,
    eligible_col: str,
    output_format: str,
    styles: list[int],
) -> pd.DataFrame:
    df = manifest.copy()
    if eligible_col:
        df = df[pd.to_numeric(df[eligible_col], errors="coerce").fillna(0).astype(int) == 1].copy()
    df[label_col] = pd.to_numeric(df[label_col], errors="coerce").fillna(0).astype(int)
    rows = []
    for row in df.to_dict(orient="records"):
        positive = int(row[label_col]) == 1
        active_styles = styles if positive else [stable_negative_style(int(row["patient_id"]), styles)]
        for style in active_styles:
            layout = ukb_img.DEFAULT_STYLE_LAYOUTS[int(style)]
            image = expected_image_path(out_dir, int(row["exam_id"]), layout, int(style), output_format)
            rows.append(
                {
                    "exam_id": int(row["exam_id"]),
                    "patient_id": int(row["patient_id"]),
                    "split": row["split"],
                    "trace_file": row["trace_file"],
                    "trace_path": row["trace_path"],
                    "image": str(image),
                    "layout": layout,
                    "style": int(style),
                    "style_name": ukb_img.STYLE_NAMES[int(style)],
                    "is_positive_task_sample": positive,
                    "variant_policy": "positive_all_styles_negative_one_style",
                    label_col: int(row[label_col]),
                    eligible_col: int(row[eligible_col]) if eligible_col else 1,
                    "death": row.get("death"),
                    "timey": row.get("timey"),
                    "AF": row.get("AF"),
                    "RBBB": row.get("RBBB"),
                    "LBBB": row.get("LBBB"),
                    "SB": row.get("SB"),
                    "ST": row.get("ST"),
                    "1dAVb": row.get("1dAVb"),
                    "normal_ecg": row.get("normal_ecg"),
                }
            )
    return pd.DataFrame(rows)


def save_manifest(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    out = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path, low_memory=False)
        out = pd.concat([old, out], ignore_index=True)
    out = out.drop_duplicates(["image"], keep="last")
    out = out.sort_values(["patient_id", "exam_id", "style"])
    out.to_csv(path, index=False)


def get_h5(trace_path: str) -> h5py.File:
    if trace_path not in _FILES:
        _FILES[trace_path] = h5py.File(trace_path, "r")
    return _FILES[trace_path]


def get_index(trace_path: str) -> dict[int, int]:
    if trace_path not in _INDEX:
        h5 = get_h5(trace_path)
        ids = h5["exam_id"][:]
        _INDEX[trace_path] = {int(exam_id): i for i, exam_id in enumerate(ids)}
    return _INDEX[trace_path]


def load_code_leads(trace_path: str, exam_id: int) -> dict[str, np.ndarray]:
    h5 = get_h5(trace_path)
    idx = get_index(trace_path)[int(exam_id)]
    x = h5["tracings"][idx].astype(np.float32)  # (4096, 12)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    leads = {}
    for j, lead in enumerate(LEADS):
        sig = x[:, j].astype(np.float32)
        leads[lead] = sig - np.median(sig)
    return leads


def filter_leads(leads: dict[str, np.ndarray], cutoff: float = 40.0, baseline_cutoff: float = 0.5) -> dict[str, np.ndarray]:
    nyq = CODE_FS / 2.0
    bh, ah = butter(2, baseline_cutoff / nyq, btype="high")
    bl, al = butter(4, cutoff / nyq, btype="low")
    out = {}
    for name, sig in leads.items():
        sig = filtfilt(bh, ah, sig)
        out[name] = filtfilt(bl, al, sig)
    return out


def render_variant(task: dict, dpi: int, output_format: str, jpeg_quality: int, overwrite: bool, seed: int) -> dict:
    configure_renderer(dpi)
    image_path = Path(task["image"])
    if not overwrite and image_is_valid(image_path):
        return {**task, "status": "skipped_exists"}

    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    leads = filter_leads(load_code_leads(str(task["trace_path"]), int(task["exam_id"])))
    layout_name = str(task["layout"])
    style = int(task["style"])

    with tempfile.TemporaryDirectory(prefix="code15_ecg_image_") as tmp_dir:
        tmp_dir = Path(tmp_dir)
        base_path = tmp_dir / f"exam{task['exam_id']}_{layout_name}_s{style}_base.png"
        params = ukb_img.style_render_params(style)
        c_major, c_minor, bg_color, grid = (
            params["c_major"], params["c_minor"], params["bg_color"], params["grid"]
        )

        ukb_img._render_ecg(
            leads,
            layout_name,
            c_major,
            c_minor,
            ukb_img._ECG_BLACK,
            base_path,
            line_width=random.uniform(0.55, 0.9),
            add_report_text=False,
            bg_color=bg_color,
        )

        noise_std = 0.0
        paper_orientation = "portrait" if layout_name in ("6x2+1", "12x1") else "landscape"

        if not params["noisy"]:
            ukb_img._save_rgb_atomic(base_path, image_path, output_format, jpeg_quality)
        else:
            img_arr = np.array(Image.open(str(base_path)).convert("RGB"))
            noise_std = random.uniform(8, 20)
            img_out = ukb_img._apply_augmentation(img_arr, noise_std, 0.0, warm=False)
            ukb_img._save_augmented(img_out, image_path, output_format, jpeg_quality)

    return {
        **task,
        "status": "created",
        "grid": grid,
        "gaussian_noise_std": round(noise_std, 3),
        "paper_orientation": paper_orientation,
        "filter_highpass_hz": 0.5,
        "filter_lowpass_hz": 40.0,
        "fs_hz": CODE_FS,
        "duration_sec": CODE_DURATION,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CODE-15% lowq ECG images.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--label-col", default="death_5y")
    parser.add_argument("--eligible-col", default="death_5y_eligible")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit-images", type=int, default=0, help="Debug cap after image-plan construction; 0 = no cap.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dpi", type=int, default=58)
    parser.add_argument("--output-format", choices=["jpg", "jpeg", "png"], default="jpg")
    parser.add_argument("--jpeg-quality", type=int, default=68)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--styles", nargs="+", type=int, default=ukb_img.ALL_STYLES, choices=ukb_img.ALL_STYLES)
    args = parser.parse_args()

    configure_renderer(args.dpi)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest, low_memory=False)
    plan = build_image_plan(
        manifest,
        args.out_dir,
        args.label_col,
        args.eligible_col,
        args.output_format,
        args.styles,
    )
    if args.limit_images and args.limit_images > 0:
        plan = plan.head(args.limit_images).copy()

    manifest_path = args.out_dir / "manifest.csv"
    tasks = []
    skipped_rows = []
    for i, row in enumerate(plan.to_dict(orient="records")):
        if not args.overwrite and image_is_valid(Path(row["image"])):
            skipped_rows.append({**row, "status": "skipped_exists"})
        else:
            tasks.append((i, row))

    summary = {
        "source_manifest": str(args.manifest),
        "out_dir": str(args.out_dir),
        "label_col": args.label_col,
        "eligible_col": args.eligible_col,
        "planned_images": int(len(plan)),
        "planned_exams": int(plan["exam_id"].nunique()) if len(plan) else 0,
        "positive_images": int(plan["is_positive_task_sample"].sum()) if len(plan) else 0,
        "positive_exams": int(plan.loc[plan["is_positive_task_sample"], "exam_id"].nunique()) if len(plan) else 0,
        "styles": args.styles,
        "fs_hz": CODE_FS,
        "duration_sec": CODE_DURATION,
        "dpi": args.dpi,
        "output_format": args.output_format,
        "jpeg_quality": args.jpeg_quality,
        "filter": "0.5Hz high-pass + 40Hz low-pass, zero-phase filtfilt",
        "already_valid_images": int(len(skipped_rows)),
        "images_to_generate": int(len(tasks)),
    }
    (args.out_dir / "generation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    rows: list[dict] = []
    rows.extend(skipped_rows)
    done = 0
    if args.workers == 1:
        for i, row in tasks:
            rows.append(render_variant(row, args.dpi, args.output_format, args.jpeg_quality, args.overwrite, args.seed + i))
            done += 1
            if done % 1000 == 0:
                print(f"[code15-images] done={done}/{len(tasks)}")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    render_variant,
                    row,
                    args.dpi,
                    args.output_format,
                    args.jpeg_quality,
                    args.overwrite,
                    args.seed + i,
                ): i
                for i, row in tasks
            }
            for fut in as_completed(futs):
                rows.append(fut.result())
                done += 1
                if done % 1000 == 0:
                    print(f"[code15-images] done={done}/{len(tasks)}")

    save_manifest(manifest_path, rows)
    print(f"[code15-images] manifest={manifest_path}")
    print(f"[code15-images] generated_or_confirmed={len(rows)}")


if __name__ == "__main__":
    main()
