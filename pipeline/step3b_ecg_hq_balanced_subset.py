#!/usr/bin/env python3
"""Generate a high-quality, size-capped ECG image subset for fusion experiments.

Policy:
  - Keep all AF/IHD positive eids.
  - Generate two high-quality variants for each positive eid by default:
    3x4+1 clean red grid and 6x2+1 clean red grid.
  - Sample AF/IHD negative eids so that total images are close to --target-images.
  - Generate one deterministic random variant for each sampled negative eid.

This is intentionally separate from the full ECG generator so low-quality external
validation-style images and high-quality Thesis-style images can coexist.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from step3_ecg_image_gen import (
    ECG_DIR,
    LABEL_CSV,
    OUT_DIR,
    add_label_metadata,
    image_is_valid,
    process_one,
    save_manifest,
    variant_record,
    expected_image_path,
)


HQ_VARIANTS = [
    ("3x4+1", 1),
    ("6x2+1", 1),
]


def one_xml_per_eid(ecg_dir: Path, seed: int) -> dict[int, Path]:
    """Pick one ECG XML per eid deterministically."""
    groups: dict[int, list[Path]] = {}
    for p in sorted(ecg_dir.glob("*.xml")):
        try:
            eid = int(p.stem.split("_")[0])
        except Exception:
            continue
        groups.setdefault(eid, []).append(p)
    chosen: dict[int, Path] = {}
    for eid, paths in groups.items():
        paths = sorted(paths)
        chosen[eid] = paths[(eid + seed) % len(paths)]
    return chosen


def run(
    ecg_dir: Path = ECG_DIR,
    label_csv: Path = LABEL_CSV,
    out_dir: Path = OUT_DIR.parent / "ecg_images_hq_balanced20k",
    target_images: int = 20_000,
    workers: int = 4,
    seed: int = 2026,
    dpi: int = 160,
    output_format: str = "jpg",
    jpeg_quality: int = 92,
    overwrite: bool = False,
) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(label_csv, low_memory=False)
    if "IHD" not in labels.columns and "Ischemic_Heart_Disease" in labels.columns:
        labels["IHD"] = labels["Ischemic_Heart_Disease"]
    required = {"eid", "AF", "IHD"}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"标签表缺少列: {', '.join(sorted(missing))}")
    labels["eid"] = pd.to_numeric(labels["eid"], errors="coerce")
    labels = labels.dropna(subset=["eid"]).copy()
    labels["eid"] = labels["eid"].astype(int)
    labels = labels.drop_duplicates("eid", keep="first")
    for c in ["AF", "IHD"]:
        labels[c] = pd.to_numeric(labels[c], errors="coerce").fillna(0).astype(int)
    label_lookup = labels.set_index("eid").to_dict(orient="index")

    xml_by_eid = one_xml_per_eid(ecg_dir, seed)
    labels = labels[labels["eid"].isin(xml_by_eid)].copy()
    pos_eids = sorted(labels[(labels["AF"] == 1) | (labels["IHD"] == 1)]["eid"].astype(int).tolist())
    neg_eids_all = sorted(labels[(labels["AF"] == 0) & (labels["IHD"] == 0)]["eid"].astype(int).tolist())

    pos_images = len(pos_eids) * len(HQ_VARIANTS)
    neg_needed = max(0, target_images - pos_images)
    neg_needed = min(neg_needed, len(neg_eids_all))
    rng = np.random.default_rng(seed)
    neg_eids = sorted(rng.choice(np.array(neg_eids_all, dtype=np.int64), size=neg_needed, replace=False).astype(int).tolist())

    selected: list[tuple[int, Path, list[tuple[str, int]], str]] = []
    for eid in pos_eids:
        selected.append((eid, xml_by_eid[eid], HQ_VARIANTS, "positive_all_hq2_variants"))
    for eid in neg_eids:
        variant = HQ_VARIANTS[(eid + seed) % len(HQ_VARIANTS)]
        selected.append((eid, xml_by_eid[eid], [variant], "negative_one_hq_variant"))

    print(f"[HQ subset] positive eids: {len(pos_eids)} -> {pos_images} images")
    print(f"[HQ subset] sampled negative eids: {len(neg_eids)} -> {len(neg_eids)} images")
    print(f"[HQ subset] target images: {target_images}, planned: {pos_images + len(neg_eids)}")
    print(f"[HQ subset] output: {out_dir}")
    print(f"[HQ subset] dpi={dpi} format={output_format} quality={jpeg_quality}")

    # Reuse step3's global DPI inside worker process.
    import step3_ecg_image_gen as gen
    gen.DPI = dpi

    rows = []
    tasks = []
    skipped = 0
    for idx, (eid, xml_path, variants, policy) in enumerate(selected):
        missing_variants = []
        for layout, style in variants:
            out_path = expected_image_path(out_dir, xml_path, layout, style, output_format)
            if not overwrite and image_is_valid(out_path):
                skipped += 1
                rows.append(add_label_metadata(
                    variant_record(xml_path, out_path, layout, style, "skipped_exists"),
                    label_lookup,
                    policy,
                ))
            else:
                missing_variants.append((layout, style))
        if missing_variants:
            tasks.append((idx, xml_path, missing_variants, policy))

    print(f"[HQ subset] valid existing images skipped: {skipped}")
    print(f"[HQ subset] images to generate: {sum(len(t[2]) for t in tasks)}")

    if workers == 1:
        for idx, xml_path, variants, policy in tasks:
            result = process_one(
                xml_path,
                variants,
                out_dir,
                seed=seed + idx,
                overwrite=overwrite,
                output_format=output_format,
                jpeg_quality=jpeg_quality,
            )
            rows.extend(add_label_metadata(r, label_lookup, policy) for r in result)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    process_one,
                    xml_path,
                    variants,
                    out_dir,
                    seed + idx,
                    overwrite,
                    output_format,
                    jpeg_quality,
                ): policy
                for idx, xml_path, variants, policy in tasks
            }
            for fut in as_completed(futures):
                policy = futures[fut]
                result = fut.result()
                rows.extend(add_label_metadata(r, label_lookup, policy) for r in result)

    manifest_path = out_dir / "manifest.csv"
    save_manifest(manifest_path, rows)
    manifest = pd.read_csv(manifest_path, low_memory=False)
    planned_eids = set(pos_eids) | set(neg_eids)
    manifest = manifest[pd.to_numeric(manifest["eid"], errors="coerce").astype("Int64").isin(planned_eids)]
    manifest.to_csv(manifest_path, index=False)

    summary = {
        "target_images": target_images,
        "planned_images": pos_images + len(neg_eids),
        "manifest_rows": int(len(manifest)),
        "positive_eids": int(len(pos_eids)),
        "negative_eids": int(len(neg_eids)),
        "positive_images": int(manifest["variant_policy"].eq("positive_all_hq2_variants").sum()),
        "negative_images": int(manifest["variant_policy"].eq("negative_one_hq_variant").sum()),
        "variants": [{"layout": layout, "style": style} for layout, style in HQ_VARIANTS],
        "dpi": dpi,
        "output_format": output_format,
        "jpeg_quality": jpeg_quality,
    }
    (out_dir / "subset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[HQ subset] summary:")
    print(json.dumps(summary, indent=2))
    print(f"[HQ subset] manifest: {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a high-quality balanced 20k ECG image subset.")
    parser.add_argument("--ecg-dir", default=str(ECG_DIR))
    parser.add_argument("--label-csv", default=str(LABEL_CSV))
    parser.add_argument("--out-dir", default=str(OUT_DIR.parent / "ecg_images_hq_balanced20k"))
    parser.add_argument("--target-images", type=int, default=20_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument("--output-format", choices=["jpg", "jpeg", "png"], default="jpg")
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run(
        ecg_dir=Path(args.ecg_dir),
        label_csv=Path(args.label_csv),
        out_dir=Path(args.out_dir),
        target_images=args.target_images,
        workers=args.workers,
        seed=args.seed,
        dpi=args.dpi,
        output_format=args.output_format,
        jpeg_quality=args.jpeg_quality,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
