#!/usr/bin/env python3
"""Select a small, disk-budget-friendly eid subset for an IHD-prevalent
ranking-loss ablation, and (after rendering) assemble the final image
manifest for PULSE feature extraction.

Two-step usage:
  1. `--stage select`  -> writes an eid list (CSV with an `eid` column) for
     pipeline/step3_ecg_image_gen.py's --eid-files to render 4 styles each.
  2. `--stage assemble` -> after rendering, builds the final manifest: train
     positives keep all 4 rendered styles, train negatives and all val/test
     eids keep exactly one style each (balanced across styles 1-4).

Design:
  - Positive/negative and split assignment always come from the existing
    canonical `clinical_ecg_matched_manifest.csv` (same split as every other
    reported result) intersected with eids that actually have a local XML
    signal file in ukb_ecg_row/ -- never re-split or reassign an eid.
  - Val/Test are kept at the natural IHD-prevalent prevalence (subsampled
    only for size), so Top-k% capture stays comparable in kind to other
    reported numbers. Train is deliberately rebalanced (~1:1 pos:neg eids)
    with positives getting all 4 styles, per instruction.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("__FACT_ROOT__")
CLINICAL_MANIFEST = ROOT / "ecg-image-modeling/outputs/manifests/clinical_ecg_matched_manifest.csv"
XML_DIR = ROOT / "ukb_ecg_row"
IMAGE_DIR = ROOT / "external_data/ecg_images"
STYLES = [1, 2, 3, 4]


def available_eids() -> set[int]:
    return {int(p.stem.split("_")[0]) for p in XML_DIR.glob("*.xml")}


def load_labelled_pool() -> pd.DataFrame:
    df = pd.read_csv(CLINICAL_MANIFEST, usecols=["eid", "split", "years_to_AF", "years_to_IHD"], low_memory=False)
    df["eid"] = pd.to_numeric(df["eid"], errors="coerce")
    df = df.dropna(subset=["eid"]).drop_duplicates("eid").copy()
    df["eid"] = df["eid"].astype(int)
    df["years_to_IHD"] = pd.to_numeric(df["years_to_IHD"], errors="coerce")
    df["ihd_prevalent"] = df["years_to_IHD"].notna() & (df["years_to_IHD"] <= 0)
    avail = available_eids()
    df = df[df.eid.isin(avail)].copy()
    return df


def xml_stem_for_eid(eid: int) -> str:
    matches = sorted(XML_DIR.glob(f"{eid}_*.xml"))
    if not matches:
        raise FileNotFoundError(eid)
    return matches[0].stem


def cmd_select(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    pool = load_labelled_pool()

    def sample(split_pool: pd.DataFrame, mask: pd.Series, n: int) -> np.ndarray:
        eids = split_pool.loc[mask, "eid"].to_numpy()
        n = min(n, len(eids))
        return rng.choice(eids, size=n, replace=False)

    train_pool = pool[pool.split == "train"]
    train_pos = sample(train_pool, train_pool.ihd_prevalent, args.train_pos_eids)
    train_neg = sample(train_pool, ~train_pool.ihd_prevalent, args.train_neg_eids)

    val_pool = pool[pool.split == "val"]
    val_eids = rng.choice(val_pool.eid.to_numpy(), size=min(args.val_eids, len(val_pool)), replace=False)

    test_pool = pool[pool.split == "test"]
    test_eids = rng.choice(test_pool.eid.to_numpy(), size=min(args.test_eids, len(test_pool)), replace=False)

    all_eids = np.unique(np.concatenate([train_pos, train_neg, val_eids, test_eids]))
    pd.DataFrame({"eid": all_eids}).to_csv(args.eid_out, index=False)

    role = pd.Series(index=all_eids, dtype=object)
    role.loc[train_pos] = "train_positive"
    role.loc[train_neg] = "train_negative"
    role.loc[val_eids] = "val"
    role.loc[test_eids] = "test"
    tagged = pool[pool.eid.isin(all_eids)].copy()
    tagged["role"] = tagged["eid"].map(role)
    tagged.to_csv(args.tagged_out, index=False)
    print(f"selected {len(all_eids)} eids -> {args.eid_out}")
    print(tagged.groupby(["split", "role"]).agg(n=("eid", "size"), prevalent=("ihd_prevalent", "sum")))


def cmd_assemble(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    tagged = pd.read_csv(args.tagged_out)
    rows = []
    style_cursor = 0
    for _, r in tagged.iterrows():
        eid = int(r["eid"])
        try:
            stem = xml_stem_for_eid(eid)
        except FileNotFoundError:
            continue
        rendered = {s: IMAGE_DIR / f"{stem}_{lay}_s{s}.jpg" for s, lay in zip(STYLES, ["12x1", "6x2+1", "3x4+1", "3x4+1"])}
        present = {s: p for s, p in rendered.items() if p.exists()}
        if not present:
            continue
        if r["role"] == "train_positive":
            chosen_styles = list(present.keys())
        else:
            # exactly one style per eid, round-robin across available styles for balance
            avail_styles = sorted(present.keys())
            chosen_styles = [avail_styles[style_cursor % len(avail_styles)]]
            style_cursor += 1
        for s in chosen_styles:
            rows.append({
                "eid": eid, "split": r["split"], "role": r["role"], "style": s,
                "image": str(present[s]),
                "years_to_AF": r["years_to_AF"], "years_to_IHD": r["years_to_IHD"],
                "ihd_prevalent": r["ihd_prevalent"],
            })
    out = pd.DataFrame(rows)
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.manifest_out, index=False)
    print(f"wrote {args.manifest_out}: {len(out)} rows, {out.eid.nunique()} eids")
    print(out.groupby(["split", "role"]).agg(rows=("eid", "size"), eids=("eid", "nunique")))
    print("style distribution (single-image rows only):")
    print(out[out.role != "train_positive"]["style"].value_counts().sort_index())
    for split_name in ("train", "val", "test"):
        u = out[out.split == split_name].drop_duplicates("eid")
        print(split_name, "eids=", len(u), "prevalent=", int(u.ihd_prevalent.sum()), "rate=", round(u.ihd_prevalent.mean(), 4))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["select", "assemble"], required=True)
    ap.add_argument("--train-pos-eids", type=int, default=600)
    ap.add_argument("--train-neg-eids", type=int, default=600)
    ap.add_argument("--val-eids", type=int, default=900)
    ap.add_argument("--test-eids", type=int, default=900)
    ap.add_argument("--seed", type=int, default=20260718)
    ap.add_argument("--eid-out", type=Path, default=ROOT / "ecg-image-modeling/outputs/manifests/ihd_small_rankloss_eids.csv")
    ap.add_argument("--tagged-out", type=Path, default=ROOT / "ecg-image-modeling/outputs/manifests/ihd_small_rankloss_eids_tagged.csv")
    ap.add_argument("--manifest-out", "--manifest_out", dest="manifest_out", type=Path,
                     default=ROOT / "ecg-image-modeling/outputs/manifests/ihd_prevalent_small_rankloss_manifest.csv")
    args = ap.parse_args()
    if args.stage == "select":
        cmd_select(args)
    else:
        cmd_assemble(args)


if __name__ == "__main__":
    main()
