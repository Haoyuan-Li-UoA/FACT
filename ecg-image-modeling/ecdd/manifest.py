from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False, **kwargs)


def normalize_eid(df: pd.DataFrame, col: str = "eid") -> pd.DataFrame:
    out = df.copy()
    out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
    return out.dropna(subset=[col])


def pick_balanced_negative_style(eid: int, styles: list[int]) -> int:
    """Deterministically pick one style for a negative eid."""
    if not styles:
        raise ValueError("styles cannot be empty")
    return styles[int(eid) % len(styles)]


def pick_one_xml_per_eid(img: pd.DataFrame) -> pd.DataFrame:
    """For eids with multiple ECG recordings, keep exactly one xml_stem.

    Selection is deterministic: sorted xml_stems, pick index = eid % n_xmls.
    This distributes the choice evenly across available recordings.
    """
    if "xml_stem" not in img.columns:
        return img
    # Build a mapping eid -> chosen xml_stem
    xml_groups = img.groupby("eid")["xml_stem"].unique()
    chosen: dict[int, str] = {}
    for eid, xmls in xml_groups.items():
        sorted_xmls = sorted(xmls)
        chosen[int(eid)] = sorted_xmls[int(eid) % len(sorted_xmls)]
    img = img.copy()
    img["_chosen_xml"] = img["eid"].astype(int).map(chosen)
    img = img[img["xml_stem"] == img["_chosen_xml"]].drop(columns=["_chosen_xml"])
    return img


def build_ecg_image_manifest(
    image_manifest: pd.DataFrame,
    split_df: pd.DataFrame,
    label_cols: list[str],
    expected_styles: list[int],
    positive_if_any: list[str],
    train_balance_pos_frac: float | None = None,
    seed: int = 2026,
) -> pd.DataFrame:
    """Return image rows for ECG-only training.

    Sampling rules (eid-level):
      - Each eid with multiple ECG recordings: one recording is selected
        deterministically before applying style rules.
      - Positive eids (positive_if_any): keep all 8 augmentation styles.
      - Negative eids: keep one deterministically selected style so that
        style counts are balanced across the full dataset.
      - Optionally downsample training negative eids to a target positive
        fraction; validation/test keep the original eid distribution.
    """
    img = normalize_eid(image_manifest)
    split = split_df[["eid", "split"] + [c for c in label_cols if c in split_df.columns]].copy()
    img = img.merge(split, on="eid", how="inner")
    for col in ["style"]:
        if col not in img.columns:
            raise ValueError(f"ECG image manifest missing required column: {col}")
    img["style"] = pd.to_numeric(img["style"], errors="coerce").astype("Int64")

    # Step 1: one xml_stem per eid (fixes multi-recording eids)
    img = pick_one_xml_per_eid(img)

    pos_cols = [c for c in positive_if_any if c in img.columns]
    if not pos_cols:
        raise ValueError("No positive label columns found for ECG sampling")
    img["is_positive_task_sample"] = (img[pos_cols].fillna(0).astype(int).sum(axis=1) > 0).astype("Int8")
    img["selected_style_for_negative"] = img["eid"].astype(int).map(
        lambda x: pick_balanced_negative_style(x, expected_styles)
    )
    # Step 2: style selection — positive keeps all 8, negative keeps 1
    keep = (img["is_positive_task_sample"] == 1) | (img["style"] == img["selected_style_for_negative"])
    img = img.loc[keep].copy()

    if train_balance_pos_frac is not None and train_balance_pos_frac > 0:
        target = float(train_balance_pos_frac)
        if not 0 < target < 1:
            raise ValueError(f"train_balance_pos_frac must be in (0, 1), got {target}")
        train = img[img["split"] == "train"].copy()
        other = img[img["split"] != "train"].copy()
        eid_labels = train[["eid", "is_positive_task_sample"]].drop_duplicates("eid")
        pos_eids = eid_labels[eid_labels["is_positive_task_sample"] == 1]["eid"].astype(int).to_numpy()
        neg_eids = eid_labels[eid_labels["is_positive_task_sample"] == 0]["eid"].astype(int).to_numpy()
        if len(pos_eids) > 0 and len(neg_eids) > 0:
            n_neg_keep = min(len(neg_eids), int(round(len(pos_eids) * (1.0 - target) / target)))
            rng = pd.Series(neg_eids).sample(n=n_neg_keep, random_state=seed).astype(int).to_numpy()
            keep_eids = set(pos_eids.tolist()) | set(rng.tolist())
            train = train[train["eid"].astype(int).isin(keep_eids)].copy()
            train["train_balance_pos_frac"] = target
            other["train_balance_pos_frac"] = pd.NA
            img = pd.concat([train, other], ignore_index=True)

    return img.copy()


def add_split(df: pd.DataFrame, split_df: pd.DataFrame) -> pd.DataFrame:
    cols = ["eid", "split"]
    return normalize_eid(df).merge(split_df[cols], on="eid", how="inner")
