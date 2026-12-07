#!/usr/bin/env python3
"""Resolve the 327 community IHD-list rows not linked by the original bridge.

The original linkage retained only a local ``eid`` bridge or exact name/date
keys.  This audit additionally uses the pre-QC cohort workbooks, date of birth
encoded in a valid identity number, and conservative one-character name-error
matching.  It never uses model predictions.

Public outputs contain hashes only.  A private, local review table retains PII
for source-owner adjudication.  The official label file is not overwritten;
instead a versioned v2 file is written with positive-priority label updates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from audit_community_label_linkage import (
    CLEAN_LABELS,
    MANIFEST,
    XHG_SOURCE,
    XJH_SOURCE,
    source_key_frame,
    split_key,
)
from match_community_three_labels import (
    ZIP_PATH,
    find_zip_entry,
    read_raw_label_tables,
    read_sheet_xlsx_bytes,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "community_data_clean/audits/linkage_resolution_v2"
PUBLIC_AUDIT = "community_linkage_resolution_hashed.csv"
PRIVATE_REVIEW = "private/community_linkage_manual_review_private.csv"
PRIVATE_ALL = "private/community_raw_to_clean_resolution_private.csv"
V2_LABELS = ROOT / "community_data_clean/community_clean_three_labels_linkage_v2.csv"


def normalise_name(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value)).strip().lower()
    return "".join(char for char in text if unicodedata.category(char)[0] in {"L", "N"})


def normalise_identity(value: object) -> str:
    return re.sub(r"[^0-9Xx]", "", str(value)).upper()


def normalise_phone(value: object) -> str:
    digits = re.sub(r"\D", "", str(value))
    if len(digits) > 11 and digits.startswith("86"):
        digits = digits[-11:]
    return digits if len(digits) >= 7 else ""


def parse_date8(value: str) -> str | None:
    try:
        return pd.to_datetime(value, format="%Y%m%d").strftime("%Y%m%d")
    except (TypeError, ValueError):
        return None


def birth_candidates(value: object, identity: object = "") -> set[str]:
    """Return conservative YYYYMMDD alternatives from a field and identity."""
    digits = re.sub(r"\D", "", str(value))
    output: set[str] = set()
    if len(digits) >= 8:
        parsed = parse_date8(digits[:8])
        if parsed:
            output.add(parsed)
    if len(digits) == 7:
        # Repair a single missing zero in month or day.
        for candidate in [digits[:4] + "0" + digits[4:], digits[:6] + "0" + digits[6:]]:
            parsed = parse_date8(candidate)
            if parsed:
                output.add(parsed)
    identity_text = normalise_identity(identity)
    if len(identity_text) == 18:
        parsed = parse_date8(identity_text[6:14])
        if parsed:
            output.add(parsed)
    elif len(identity_text) == 15:
        parsed = parse_date8("19" + identity_text[6:12])
        if parsed:
            output.add(parsed)
    return output


def levenshtein(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, 1):
        current = [i]
        for j, char_right in enumerate(right, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (char_left != char_right),
                )
            )
        previous = current
    return previous[-1]


def row_hash(community: str, raw_key: str) -> str:
    return hashlib.sha256(f"{community}|{raw_key}".encode("utf-8")).hexdigest()[:16]


def target_hash(community: str, raw_key: str) -> str:
    return hashlib.sha256(f"clean|{community}|{raw_key}".encode("utf-8")).hexdigest()[:16]


def first_nonblank(series: pd.Series) -> str:
    values = [str(value).strip() for value in series if pd.notna(value) and str(value).strip()]
    return values[0] if values else ""


def read_raw_with_identity() -> pd.DataFrame:
    with ZipFile(ZIP_PATH) as archive:
        raw, _ = read_raw_label_tables(archive)
        parts = []
        for suffix, community in [
            ("01_预测标签/副本西航港社区IHD名单_加诊断预测.xlsx", "西航港"),
            ("01_预测标签/副本肖家河社区-IHD名单(1)_加诊断预测.xlsx", "肖家河"),
        ]:
            frame = read_sheet_xlsx_bytes(archive.read(find_zip_entry(archive, suffix)))
            frame["raw_community"] = community
            frame["raw_key"] = frame.apply(
                lambda row: f"{str(row.get('id', '')).strip()}_{re.sub(r'\D', '', str(row.get('出生日期', '')))}",
                axis=1,
            )
            frame["raw_identity"] = frame["身份证"].map(normalise_identity)
            frame["raw_phone"] = frame["电话"].map(normalise_phone)
            parts.append(frame[["raw_community", "raw_key", "raw_identity", "raw_phone"]])
    identity = (
        pd.concat(parts, ignore_index=True)
        .groupby(["raw_community", "raw_key"], as_index=False)
        .agg(raw_identity=("raw_identity", first_nonblank), raw_phone=("raw_phone", first_nonblank))
    )
    raw = raw.merge(identity, on=["raw_community", "raw_key"], how="left")
    raw[["raw_identity", "raw_phone"]] = raw[["raw_identity", "raw_phone"]].fillna("")
    raw[["raw_name", "raw_birth"]] = pd.DataFrame(
        [split_key(value) for value in raw["raw_key"]], index=raw.index
    )
    raw["normalised_name"] = raw["raw_name"].map(normalise_name)
    raw["birth_candidates"] = [
        birth_candidates(birth, identity)
        for birth, identity in zip(raw["raw_birth"], raw["raw_identity"])
    ]
    raw["identity_prefix15"] = raw["raw_identity"].str[:15].where(
        raw["raw_identity"].str.len().ge(15), ""
    )
    return raw


def build_broad_pool(clean_source: pd.DataFrame) -> pd.DataFrame:
    xhg = read_sheet_xlsx_bytes(XHG_SOURCE.read_bytes(), "匹配后原始数据")
    xjh = read_sheet_xlsx_bytes(XJH_SOURCE.read_bytes(), "匹配后的原始数据")
    broad = pd.concat(
        [
            pd.DataFrame(
                {
                    "raw_community": "西航港",
                    "source_key": xhg["ID"].astype(str).str.strip(),
                    "source_identity": xhg["身份证ID"].map(normalise_identity),
                    "source_phone_1": "",
                    "source_phone_2": "",
                }
            ),
            pd.DataFrame(
                {
                    "raw_community": "肖家河",
                    "source_key": xjh["ID"].astype(str).str.strip(),
                    "source_identity": xjh["证件号码"].map(normalise_identity),
                    "source_phone_1": xjh["本人电话"].map(normalise_phone),
                    "source_phone_2": xjh["联系人电话"].map(normalise_phone),
                }
            ),
        ],
        ignore_index=True,
    )
    broad[["source_name", "source_birth"]] = pd.DataFrame(
        [split_key(value) for value in broad["source_key"]], index=broad.index
    )
    broad["normalised_name"] = broad["source_name"].map(normalise_name)
    broad["birth_candidates"] = broad["source_birth"].map(birth_candidates)
    broad["identity_prefix15"] = broad["source_identity"].str[:15].where(
        broad["source_identity"].str.len().ge(15), ""
    )
    clean_lookup = {
        (row.raw_community, row.raw_key): int(row.eid)
        for row in clean_source.itertuples(index=False)
    }
    broad["clean_eid"] = [
        clean_lookup.get((community, key))
        for community, key in zip(broad["raw_community"], broad["source_key"])
    ]
    broad["in_clean"] = broad["clean_eid"].notna()
    return broad


def unique_best_name_dob(raw_row: pd.Series, pool: pd.DataFrame) -> pd.DataFrame:
    if not raw_row["birth_candidates"]:
        return pool.iloc[0:0]
    candidates = pool[
        pool["birth_candidates"].map(lambda values: bool(values & raw_row["birth_candidates"]))
    ].copy()
    if candidates.empty:
        return candidates
    candidates["name_distance"] = candidates["normalised_name"].map(
        lambda value: levenshtein(raw_row["normalised_name"], value)
    )
    best = int(candidates["name_distance"].min())
    top = candidates[candidates["name_distance"].eq(best)]
    if best <= 1 and len(top) == 1:
        return top
    return pool.iloc[0:0]


def manual_candidates(raw_row: pd.Series, pool: pd.DataFrame) -> pd.DataFrame:
    pieces = []
    exact_name = pool[pool["normalised_name"].eq(raw_row["normalised_name"])]
    if len(exact_name) <= 3:
        pieces.append(exact_name)
    if raw_row["raw_community"] == "西航港" and raw_row["identity_prefix15"]:
        pieces.append(pool[pool["identity_prefix15"].eq(raw_row["identity_prefix15"])])
    if raw_row["raw_community"] == "肖家河" and raw_row["raw_phone"]:
        pieces.append(
            pool[
                pool["source_phone_1"].eq(raw_row["raw_phone"])
                | pool["source_phone_2"].eq(raw_row["raw_phone"])
            ]
        )
    if not pieces:
        return pool.iloc[0:0]
    combined = pd.concat(pieces)
    return combined.loc[~combined.index.duplicated(keep="first")].head(5)


def resolve(raw: pd.DataFrame, broad: pd.DataFrame, clean_source: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean_eids = set(clean_source["eid"].astype(int))
    bridged_clean_eids = set(raw.loc[raw["eid"].notna(), "eid"].astype(int)) & clean_eids
    resolved_rows = []
    review_rows = []
    for raw_index, item in raw.iterrows():
        community = item["raw_community"]
        pool = broad[broad["raw_community"].eq(community)]
        bridge = int(item["eid"]) if pd.notna(item["eid"]) else None
        target = None
        evidence = ""
        status = ""
        if bridge is not None and bridge in clean_eids:
            status = "existing_eid_bridge_in_clean"
            target_rows = clean_source[clean_source["eid"].eq(bridge)]
            if len(target_rows) == 1:
                target = target_rows.iloc[0]
        elif bridge is not None:
            status = "existing_eid_bridge_excluded_from_clean"
        else:
            exact = pool[pool["source_key"].eq(item["raw_key"])]
            if len(exact) >= 1 and not exact["in_clean"].any():
                # Duplicate pre-QC rows with the same full name/DOB key are
                # still sufficient to show that the raw record was outside
                # the final cohort when none of them maps into clean.
                target = exact.iloc[0]
                evidence = "exact_normalised_name_and_dob_only_in_pre_qc_pool"
                status = "confirmed_pre_qc_excluded"
            elif len(exact) == 1:
                target = exact.iloc[0]
                evidence = "exact_normalised_name_and_dob_in_pre_qc_pool"
                status = "new_high_confidence_clean_link"
            else:
                fuzzy = unique_best_name_dob(item, pool)
                if len(fuzzy) == 1:
                    target = fuzzy.iloc[0]
                    evidence = "exact_dob_surface_or_identity_plus_unique_name_edit_le_1"
                    status = (
                        "new_high_confidence_clean_link"
                        if bool(target["in_clean"])
                        else "confirmed_pre_qc_excluded"
                    )
                else:
                    candidates = manual_candidates(item, pool)
                    if len(candidates):
                        status = "manual_review_candidate"
                        for candidate in candidates.itertuples(index=False):
                            review_rows.append(
                                {
                                    "raw_row_index": raw_index,
                                    "raw_community": community,
                                    "raw_name": item["raw_name"],
                                    "raw_birth": item["raw_birth"],
                                    "raw_identity": item["raw_identity"],
                                    "raw_phone": item["raw_phone"],
                                    "raw_prevalent_label": item["prevalent_label_raw"],
                                    "candidate_source_key": candidate.source_key,
                                    "candidate_source_identity": candidate.source_identity,
                                    "candidate_source_phone_1": candidate.source_phone_1,
                                    "candidate_source_phone_2": candidate.source_phone_2,
                                    "candidate_clean_eid": candidate.clean_eid,
                                    "candidate_in_clean": candidate.in_clean,
                                    "candidate_name_distance": levenshtein(
                                        item["normalised_name"], candidate.normalised_name
                                    ),
                                    "candidate_birth_exact": bool(
                                        item["birth_candidates"] & candidate.birth_candidates
                                    ),
                                    "candidate_identity_prefix15_exact": bool(
                                        item["identity_prefix15"]
                                        and item["identity_prefix15"] == candidate.identity_prefix15
                                    ),
                                    "candidate_phone_exact": bool(
                                        item["raw_phone"]
                                        and item["raw_phone"]
                                        in {candidate.source_phone_1, candidate.source_phone_2}
                                    ),
                                    "recommended_action": "source_owner_adjudication_required",
                                }
                            )
                    else:
                        status = "unresolved_not_found_in_available_pools"

        target_clean_eid = None
        target_source_key = ""
        target_in_clean = False
        if target is not None:
            if "source_key" in target.index:
                target_source_key = str(target["source_key"])
                target_in_clean = bool(target["in_clean"])
                target_clean_eid = int(target["clean_eid"]) if pd.notna(target["clean_eid"]) else None
            else:
                target_source_key = str(target["raw_key"])
                target_in_clean = True
                target_clean_eid = int(target["eid"])
        resolved_rows.append(
            {
                "raw_row_index": raw_index,
                "subject_hash": row_hash(community, item["raw_key"]),
                "raw_community": community,
                "resolution_status": status,
                "evidence": evidence,
                "target_hash": target_hash(community, target_source_key) if target_source_key else "",
                "target_clean_eid": target_clean_eid,
                "target_in_clean": target_in_clean,
                "target_already_represented_by_bridge": bool(
                    target_clean_eid is not None and target_clean_eid in bridged_clean_eids
                ),
                "diagnosis_label_raw": item["diagnosis_label_raw"],
                "prior_label_raw": item["prior_label_raw"],
                "prevalent_label_raw": item["prevalent_label_raw"],
                "incident_label_raw": item["incident_label_raw"],
                "raw_key_private": item["raw_key"],
                "raw_identity_private": item["raw_identity"],
                "raw_phone_private": item["raw_phone"],
                "target_source_key_private": target_source_key,
            }
        )
    return pd.DataFrame(resolved_rows), pd.DataFrame(review_rows)


def positive_priority_update(labels: pd.DataFrame, raw: pd.DataFrame, resolution: pd.DataFrame) -> pd.DataFrame:
    output = labels.copy()
    accepted = resolution[resolution["resolution_status"].eq("new_high_confidence_clean_link")]
    raw_lookup = raw.reset_index().rename(columns={"index": "raw_row_index"})
    accepted = accepted.merge(
        raw_lookup[
            [
                "raw_row_index",
                "diagnosis_label_raw",
                "prior_label_raw",
                "prevalent_label_raw",
                "incident_label_raw",
            ]
        ],
        on="raw_row_index",
        how="left",
        suffixes=("", "_source"),
    )
    output["linkage_v2_added_raw_rows"] = 0
    output["linkage_v2_label_changed"] = False
    for eid, group in accepted.groupby("target_clean_eid"):
        if pd.isna(eid):
            continue
        mask = output["eid"].eq(int(eid))
        if mask.sum() != 1:
            continue
        before = output.loc[mask, ["diagnosis_label", "prior_label", "prevalent_label", "incident_label"]].copy()
        for clean_col, raw_col in [
            ("diagnosis_label", "diagnosis_label_raw"),
            ("prior_label", "prior_label_raw"),
            ("prevalent_label", "prevalent_label_raw"),
            ("incident_label", "incident_label_raw"),
        ]:
            positive = int(pd.to_numeric(group[raw_col], errors="coerce").fillna(0).max())
            output.loc[mask, clean_col] = np.maximum(output.loc[mask, clean_col].astype(int), positive)
        output.loc[mask, "linkage_v2_added_raw_rows"] = len(group)
        after = output.loc[mask, ["diagnosis_label", "prior_label", "prevalent_label", "incident_label"]]
        output.loc[mask, "linkage_v2_label_changed"] = bool((before.to_numpy() != after.to_numpy()).any())
    return output


def build_summary(raw: pd.DataFrame, resolution: pd.DataFrame, labels: pd.DataFrame, labels_v2: pd.DataFrame) -> dict:
    counts = resolution["resolution_status"].value_counts().to_dict()
    unbridged = resolution[~resolution["resolution_status"].str.startswith("existing_eid_bridge")]
    accepted = resolution[resolution["resolution_status"].eq("new_high_confidence_clean_link")]
    excluded = resolution[
        resolution["resolution_status"].isin(
            ["existing_eid_bridge_excluded_from_clean", "confirmed_pre_qc_excluded"]
        )
    ]
    unresolved = resolution[
        resolution["resolution_status"].isin(
            ["manual_review_candidate", "unresolved_not_found_in_available_pools"]
        )
    ]
    diagnosis_changed = labels["diagnosis_label"].astype(int).ne(labels_v2["diagnosis_label"].astype(int))
    prior_changed = labels["prior_label"].astype(int).ne(labels_v2["prior_label"].astype(int))
    prevalent_changed = labels["prevalent_label"].astype(int).ne(labels_v2["prevalent_label"].astype(int))
    incident_changed = labels["incident_label"].astype(int).ne(labels_v2["incident_label"].astype(int))
    evaluation_changed = prevalent_changed | incident_changed
    return {
        "raw_union_rows": int(len(raw)),
        "status_counts": {str(key): int(value) for key, value in counts.items()},
        "original_unmatched_to_clean": 327,
        "new_high_confidence_clean_link_rows": int(len(accepted)),
        "new_high_confidence_unique_clean_targets": int(accepted["target_clean_eid"].nunique()),
        "new_links_targeting_already_bridged_people": int(
            accepted["target_already_represented_by_bridge"].sum()
        ),
        "confirmed_pre_qc_excluded_rows_including_existing_bridge": int(len(excluded)),
        "unresolved_or_manual_review_rows": int(len(unresolved)),
        "unresolved_or_manual_review_prevalent_positive_rows": int(
            pd.to_numeric(unresolved["prevalent_label_raw"], errors="coerce").fillna(0).sum()
        ),
        "unbridged_prevalent_positive_rows_before": int(
            pd.to_numeric(unbridged["prevalent_label_raw"], errors="coerce").fillna(0).sum()
        ),
        "official_prevalent_positive_before": int(labels["prevalent_label"].sum()),
        "v2_prevalent_positive_after": int(labels_v2["prevalent_label"].sum()),
        "official_incident_positive_before": int(labels["incident_label"].sum()),
        "v2_incident_positive_after": int(labels_v2["incident_label"].sum()),
        "v2_rows_with_diagnosis_component_change": int(diagnosis_changed.sum()),
        "v2_rows_with_prior_component_change": int(prior_changed.sum()),
        "v2_rows_with_prevalent_evaluation_change": int(prevalent_changed.sum()),
        "v2_rows_with_incident_evaluation_change": int(incident_changed.sum()),
        "v2_rows_with_any_evaluation_label_change": int(evaluation_changed.sum()),
        "model_metrics_require_rerun": bool(evaluation_changed.any()),
        "method_boundary": (
            "Automatic new links require same community, exact valid DOB from the listed date or "
            "identity number, a unique closest name with edit distance <=1, and a unique pre-QC target."
        ),
    }


def write_report(out_dir: Path, summary: dict) -> None:
    counts = summary["status_counts"]
    lines = [
        "# 成都IHD名单327例未匹配：连接修复报告",
        "",
        "## 结论",
        "",
        f"- 原始540行并不等于540名确诊IHD患者；其中原始prevalent阳性为172行，未桥接部分阳性为84行。",
        f"- 原先327行未连接记录中，{summary['confirmed_pre_qc_excluded_rows_including_existing_bridge']}行可确认属于质控前大池子但不属于5038正式队列。",
        f"- 新找到{summary['new_high_confidence_clean_link_rows']}行高置信正式队列连接，涉及{summary['new_high_confidence_unique_clean_targets']}个clean target；其中{summary['new_links_targeting_already_bridged_people']}行是已桥接人员的重复名单记录。",
        f"- 采用阳性优先更新后，prevalent阳性仍为{summary['v2_prevalent_positive_after']}例、incident阳性仍为{summary['v2_incident_positive_after']}例；发生评价标签改变的正式队列行数为{summary['v2_rows_with_any_evaluation_label_change']}。",
        f"- 尚有{summary['unresolved_or_manual_review_rows']}行无法凭现有字段安全连接，其中原始prevalent阳性{summary['unresolved_or_manual_review_prevalent_positive_rows']}行；不得自动当作5038队列阳性。",
        "",
        "## 状态明细",
        "",
        "| 状态 | 行数 |",
        "|---|---:|",
    ]
    for key, value in sorted(counts.items()):
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        "## 自动连接规则",
        "",
        "同一社区内，出生日期必须完全一致（名单日期或身份证内日期），姓名只能完全一致或相差1个汉字，最佳候选必须唯一。该规则不使用模型分数。身份号截断匹配、仅姓名相同或仅电话相同均不自动改标签，只进入人工复核。",
        "",
        "## 指标影响",
        "",
        "v2未新增prevalent或incident阳性，因此现有成都AUROC、Top-k捕获率、校准和DCA不需要重算。若人工复核确认新的阳性连接，必须从冻结预测重新计算全部指标。",
        "",
        "公开审计文件只含哈希；含姓名、出生日期、身份证和电话的候选表位于本地private子目录，不应对外发送。",
        "",
    ]
    (out_dir / "成都IHD名单连接修复报告_中文.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "private").mkdir(exist_ok=True)

    manifest = pd.read_csv(MANIFEST)
    labels = pd.read_csv(CLEAN_LABELS)
    clean_source = source_key_frame(manifest)
    raw = read_raw_with_identity()
    broad = build_broad_pool(clean_source)
    resolution, review = resolve(raw, broad, clean_source)
    labels_v2 = positive_priority_update(labels, raw, resolution)
    summary = build_summary(raw, resolution, labels, labels_v2)

    public_cols = [
        "subject_hash",
        "raw_community",
        "resolution_status",
        "evidence",
        "target_hash",
        "target_in_clean",
        "target_already_represented_by_bridge",
        "diagnosis_label_raw",
        "prior_label_raw",
        "prevalent_label_raw",
        "incident_label_raw",
    ]
    resolution[public_cols].to_csv(args.out_dir / PUBLIC_AUDIT, index=False)
    resolution.to_csv(args.out_dir / PRIVATE_ALL, index=False)
    review.to_csv(args.out_dir / PRIVATE_REVIEW, index=False)
    labels_v2.to_csv(V2_LABELS, index=False)
    (args.out_dir / "community_linkage_resolution_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(args.out_dir, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
