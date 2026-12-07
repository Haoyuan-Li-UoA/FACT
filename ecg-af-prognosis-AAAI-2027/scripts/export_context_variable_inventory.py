"""Export column inventories and aggregate coverage; never persist patient rows."""
from pathlib import Path
from collections import Counter
import csv
import json
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/ukb_context_feasibility"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(ROOT / "modeling/outputs/version_snapshots/2026-06-04_current_best/predictions/04_prevalent_ihd_clinical_predictions.csv", usecols=["eid"])
    ids = set(base.eid)
    source_groups = {}
    for file, group in [("demographic_baseline.csv", "人口学、基线评估与生活方式"),
                        ("anthropometric.csv", "人体测量"), ("blood_count.csv", "血常规"),
                        ("biochemistry.csv", "血液生化"), ("nutrition_sarcopenia.csv", "营养与肌少症"),
                        ("lifestyle_social.csv", "生活方式与社会环境")]:
        for col in pd.read_csv(ROOT / "ukb_all" / file, nrows=0).columns:
            source_groups.setdefault(col, group)
    clinical = ROOT / "ukb_all/clinical_features_raw.csv"
    ukb_cols = list(pd.read_csv(clinical, nrows=0).columns)
    coverage = Counter()
    matched = 0
    for chunk in pd.read_csv(clinical, chunksize=25000, low_memory=False):
        chunk = chunk[chunk.eid.isin(ids)]
        matched += len(chunk)
        coverage.update(chunk.notna().sum().to_dict())
    assert matched == len(ids)
    labels = pd.read_csv(ROOT / "community_data_clean/community_clean_three_labels_linkage_v2.csv", usecols=["ecg_id", "has_ecg"])
    external_ids = set(labels.loc[labels.has_ecg.eq(True), "ecg_id"])
    community = pd.read_csv(ROOT / "community_data_clean/clinical_features.csv", low_memory=False)
    community = community[community.ecg_id.isin(external_ids)]
    assert not community.ecg_id.duplicated().any()
    assert len(community) == len(external_ids) == 5037
    rows = []
    for col in ukb_cols:
        rows.append({"cohort": "UKB", "source": str(clinical.relative_to(ROOT)), "field": col,
                     "category": source_groups.get(col, "派生指标或补充变量"),
                     "nonmissing": coverage[col], "denominator": len(ids),
                     "note": "原始特征表；大部分采于Instance 0。非ID列包含日期、中心、重复编码及派生值，不等于独立临床测量。"})
    for col in community.columns:
        rows.append({"cohort": "Chengdu", "source": "community_data_clean/clinical_features.csv", "field": col,
                     "category": "当前临床表", "nonmissing": int(community[col].notna().sum()),
                     "denominator": len(community),
                     "note": "当前处理后表覆盖；非空不保证原始未填补，采集时间与编码语义仍需核实。"})
    path = OUT / "clinical_variable_inventory.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    features = list(pd.read_csv(ROOT / "ecg-signal-modeling/outputs/features/ukb/handcrafted_curated.csv", nrows=0).columns)
    frows = []
    for col in features:
        if col in ["eid", "instance"]:
            continue
        if col.startswith("qc_"):
            group = "质量控制"
        elif col.startswith("global_"):
            group = "全局间期及QT校正"
        elif col.startswith("rhythm_"):
            group = "节律与RR变异"
        elif re.match(r"^(?:I|II|III|aVR|aVL|aVF|V[1-6])_", col):
            group = "逐导联形态"
        else:
            group = "区域及跨导联汇总"
        frows.append({"field": col, "group": group,
                      "source": "ecg-signal-modeling/outputs/features/ukb/handcrafted_curated.csv",
                      "note": "自动提取观测，未经独立临床概念验证；RR熵不等于房颤标签。"})
    groups = Counter(row["group"] for row in frows)
    assert len(frows) == 385
    assert sorted(groups.values()) == [6, 7, 9, 99, 264]
    with (OUT / "ecg_385_feature_inventory.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(frows[0]))
        writer.writeheader(); writer.writerows(frows)
    summary = {"ukb_cohort_n": len(ids), "ukb_columns_total": len(ukb_cols),
               "ukb_non_id_columns": len(ukb_cols)-1,
               "chengdu_cohort_n": len(community), "chengdu_non_id_fields": len(community.columns)-1,
               "chengdu_fields": [c for c in community if c != "ecg_id"],
               "shared_field_names": sorted((set(ukb_cols)-{"eid"}) & (set(community)-{"ecg_id"})),
               "ecg_feature_group_counts": dict(groups),
               "notes": ["同名字段不自动保证编码、单位或时间一致。", "成都当前正式队列以PNG接入，临床表无QRS时限或节律诊断。",
                         "UKB药物p20003_i0-i3和first-occurrence病史另存于上游文件，未列入当前137个非ID列。",
                         "所有输出为字段和聚合统计，没有患者明细。"]}
    (OUT / "variable_inventory_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
