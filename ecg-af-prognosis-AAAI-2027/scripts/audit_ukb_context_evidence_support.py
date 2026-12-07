"""Read-only UKB feasibility audit; persist aggregates only, never patient rows.

Machine ECG diagnoses and ST cutoffs below are exploratory proxies, not clinical
adjudication. Validation thresholds are fixed at 90% specificity for this audit.
"""
from pathlib import Path
from collections import Counter
import argparse
import html
import json
import math
import re
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "ecg-af-prognosis-AAAI-2027/experiments/results/ukb_context_feasibility"
SNAP = ROOT / "modeling/outputs/version_snapshots/2026-06-04_current_best/predictions"


def summary(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return {"n": len(s), "p05": float(s.quantile(.05)),
            "median": float(s.median()), "p95": float(s.quantile(.95))} if len(s) else {"n": 0}


def counts(d, mask):
    mask = mask.fillna(False)
    x = d.loc[mask]
    return {"n": len(x), "positive": int(x.label.sum()),
            "negative": int((x.label == 0).sum()),
            "by_split": x.groupby("split").label.agg(["size", "sum"]).rename(
                columns={"size": "n", "sum": "positive"}).to_dict("index")}


def ci(k, n):
    if not n:
        return None
    z = 1.95996398454
    p = k / n
    center = (p + z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0, center-half), min(1, center+half)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan-xml", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sources = []

    def load(path, **kw):
        path = ROOT / path
        sources.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
                        "mtime_ns": path.stat().st_mtime_ns})
        return pd.read_csv(path, low_memory=False, **kw)

    base = load(SNAP / "04_prevalent_ihd_clinical_predictions.csv")
    assert not base.eid.duplicated().any()
    report = {"notes": [
        "Exploratory feasibility audit; no training or clinical rule validation.",
        "T1 is the existing prevalent IHD label, not acute ischaemia adjudication.",
        "Medication missingness is unknown, not confirmed non-use.",
        "Machine diagnostic keyword flags require clinical validation; LBBB is not inferred from QRS duration alone.",
        "ST80 <= -0.1 mV in any non-aVR lead is only a screening proxy, not a validated diagnostic criterion.",
        "Subgroup error differences are descriptive, unadjusted and subject to multiple comparisons.",
    ], "cohort": counts(base, pd.Series(True, index=base.index))}
    clinical = load("ukb_clincial_data_clean/ukb_ecg_clinical_labels.csv",
                    usecols=["eid", "ECG_Date", "age", "sex", "bmi", "sbp", "dbp", "year_of_birth", "month_of_birth"])
    raw = load("ukb_all/clinical_features_raw.csv", usecols=["eid", "ukb_assessment_date", "age", "sex", "bmi", "sbp", "dbp"])
    raw_matched = base[["eid"]].merge(raw, on="eid", how="left", validate="one_to_one")
    report["raw_clinical_coverage"] = {c: int(raw_matched[c].notna().sum()) for c in ["age", "sex", "bmi", "sbp", "dbp"]}
    raw = raw[["eid", "ukb_assessment_date"]]
    d = base.merge(clinical, on="eid", how="left", validate="one_to_one").merge(
        raw, on="eid", how="left", validate="one_to_one")
    report["clinical_coverage"] = {c: int(d[c].notna().sum()) for c in clinical.columns if c != "eid"}
    dates = pd.to_datetime(d.ECG_Date, errors="coerce")
    baseline_dates = pd.to_datetime(d.ukb_assessment_date, errors="coerce")
    report["years_baseline_to_ecg"] = summary((dates-baseline_dates).dt.days/365.25)
    report["baseline_obesity"] = counts(d, d.bmi.ge(30))
    body = load("ukb_clinical_row/ukb_基线变量整理/身材汇总.csv")
    body = body.rename(columns={"Participant ID": "eid"})
    b = d[["eid", "label", "split"]].merge(body, on="eid", how="left", validate="one_to_one")
    for inst in [0, 1, 2, 3]:
        if inst == 0:
            continue
        h = pd.to_numeric(b[f"Standing height | Instance {inst}"], errors="coerce")
        w = pd.to_numeric(b[f"Weight | Instance {inst}"], errors="coerce")
        bmi = w / (h/100)**2
        bmi = bmi.where(h.between(100, 230) & w.between(20, 350))
        d[f"bmi_i{inst}"] = bmi.to_numpy()
        report[f"body_instance_{inst}"] = {"height_weight_derived_bmi": summary(bmi),
                                              "obese": counts(d, bmi.ge(30))}
    meds = load("ukb_clinical_row/ukb_基线变量整理/药物CODE_participant.csv")
    d = d.merge(meds, on="eid", how="left", validate="one_to_one")
    report["medications"] = {}
    for inst in range(4):
        c = f"p20003_i{inst}"
        s = d[c].astype("string")
        known = s.notna() & s.str.strip().ne("")
        flag = s.str.contains(r"digoxin|lanoxin|lanoxicaps", case=False, na=False)
        d[f"digoxin_i{inst}"] = flag
        report["medications"][c] = {"nonempty_record": int(known.sum()),
                                     "digoxin_or_brand": counts(d, flag)}
    feats = load("ecg-signal-modeling/outputs/features/ukb/handcrafted_curated_plus.csv",
                 usecols=["eid", "instance", "global_QRS_s", "global_QT_s", "global_PR_s",
                          "comp_n_ST80_dep_1mm", "comp_min_ST80", "comp_cornell_lvh", "comp_sokolow_lyon",
                          "comp_cornell_lvh_hi", "comp_sokolow_lvh_hi"] +
                         [f"{lead}_ST80" for lead in ["I", "II", "III", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]])
    d = d.merge(feats, on="eid", how="left", validate="one_to_one")
    report["feature_coverage"] = {c: int(d[c].notna().sum()) for c in feats.columns if c != "eid"}
    report["feature_qrs_seconds"] = summary(d.global_QRS_s)
    report["feature_instances"] = d.instance.value_counts(dropna=False).astype(int).to_dict()
    d["st_depression_proxy"] = d[[c for c in feats if c.endswith("_ST80")]].le(-.1).any(axis=1)
    d["wide_qrs_proxy"] = d.global_QRS_s.ge(.12)
    for key in ["st_depression_proxy", "wide_qrs_proxy"]:
        report[key] = counts(d, d[key])

    # Header-only reading avoids decompressing 58 GB of waveform content.
    if args.scan_xml:
        rows = []
        parse_fail = 0
        nbytes = 0
        pm = Counter()
        cohort_ids = set(d.eid)
        with zipfile.ZipFile(ROOT / "alldata.zip") as z:
            members = []
            for info in z.infolist():
                match = re.fullmatch(r"(\d+)_20205_([23])_0\.xml", Path(info.filename).name)
                if match and "(1)" not in info.filename and int(match[1]) in cohort_ids:
                    members.append((info, int(match[1]), int(match[2])))
            print("xml_headers_to_scan", len(members), flush=True)
            for k, (info, eid, inst) in enumerate(members, 1):
                with z.open(info) as h:
                    buf = h.read(16384)
                    while b"</RestingECGMeasurements>" not in buf and len(buf) < 262144:
                        part = h.read(16384)
                        if not part:
                            break
                        buf += part
                nbytes += len(buf)
                s = buf.decode("utf-8", errors="replace")

                def tag(t):
                    m = re.search(r"<"+t+r"(?:\s[^>]*)?>(.*?)</"+t+r">", s, re.S)
                    return html.unescape(re.sub(r"<[^>]*>", " ", m[1])).strip() if m else ""

                text = " ".join(html.unescape(x) for x in re.findall(
                    r"<(?:DiagnosisText|ConclusionText)(?:\s[^>]*)?>(.*?)</(?:DiagnosisText|ConclusionText)>", s, re.S)).lower()
                text = re.sub(r"<[^>]*>", " ", text)
                obs = re.search(r"<ObservationDateTime>(.*?)</ObservationDateTime>", s, re.S)
                date = None
                if obs:
                    vals = [re.search(r"<"+t+r">(\d+)</"+t+r">", obs[1]) for t in ["Year", "Month", "Day"]]
                    if all(vals):
                        date = "-".join([vals[0][1].zfill(4), vals[1][1].zfill(2), vals[2][1].zfill(2)])
                if date is None:
                    parse_fail += 1
                pm[tag("PaceMaker").lower()] += 1
                lbbb = bool(re.search(r"left bundle[ -]branch block|\blbbb\b", text))
                incomplete = bool(re.search(r"incomplete left bundle|incomplete lbbb", text))
                paced = bool(re.search(r"paced rhythm|electronic (?:ventricular|atrial) pacemaker|ventricular pacemaker|atrial pacemaker|ventricular pacing|atrial pacing|paced complexes", text))
                rows.append({"eid": eid, "xml_instance": inst, "xml_date": date,
                             "machine_lbbb": lbbb and not incomplete,
                             "machine_incomplete_lbbb": incomplete,
                             "machine_paced": paced, "diagnosis_nonempty": bool(text),
                             "xml_drug_nonempty": bool(tag("Drug")),
                             "xml_qrs_nonempty": bool(tag("QRSDuration"))})
                if k % 10000 == 0:
                    print("xml_headers_scanned", k, flush=True)
        x = pd.DataFrame(rows)
        x["xml_date"] = pd.to_datetime(x.xml_date, errors="coerce")
        x = x.merge(d[["eid", "ECG_Date"]], on="eid", validate="many_to_one")
        x["date_exact"] = x.xml_date.eq(pd.to_datetime(x.ECG_Date, errors="coerce"))
        x = x.sort_values(["eid", "date_exact", "xml_date"], ascending=[True, False, True]).drop_duplicates("eid")
        report["xml_header_scan"] = {"records_scanned": len(rows), "unique_matched_subjects": len(x),
            "header_bytes_read": nbytes, "missing_date": parse_fail, "pacemaker_metadata_values": dict(pm),
            "date_exact": int(x.date_exact.sum()), "diagnosis_nonempty": int(x.diagnosis_nonempty.sum()),
            "drug_tag_nonempty": int(x.xml_drug_nonempty.sum())}
        d = d.merge(x.drop(columns="ECG_Date"), on="eid", how="left", validate="one_to_one")
        d["bmi_at_ecg_visit"] = d.bmi_i2.where(d.xml_instance.eq(2), d.bmi_i3.where(d.xml_instance.eq(3)))
        d["digoxin_at_ecg_visit"] = d.digoxin_i2.where(d.xml_instance.eq(2), d.digoxin_i3.where(d.xml_instance.eq(3)))
        med_at_visit = d.p20003_i2.where(d.xml_instance.eq(2), d.p20003_i3.where(d.xml_instance.eq(3)))
        report["ecg_visit_clinical"] = {"bmi": summary(d.bmi_at_ecg_visit),
                                        "medication_record_nonempty": int(med_at_visit.notna().sum())}
        report["ecg_visit_obese"] = counts(d, d.bmi_at_ecg_visit.ge(30))
        for key in ["machine_lbbb", "machine_incomplete_lbbb", "machine_paced", "digoxin_at_ecg_visit"]:
            report[key] = counts(d, d[key].eq(True))
            report[key+"_and_st_proxy"] = counts(d, d[key].eq(True) & d.st_depression_proxy)
        report["feature_instance_matches_selected_xml"] = int(d.instance.eq(d.xml_instance).sum())

    groups = {"all": pd.Series(True, index=d.index), "baseline_obese": d.bmi.ge(30),
              "wide_qrs_proxy": d.wide_qrs_proxy, "st_depression_proxy": d.st_depression_proxy,
              "digoxin_i2_recorded": d.digoxin_i2}
    if args.scan_xml:
        groups.update({"ecg_visit_obese": d.bmi_at_ecg_visit.ge(30),
                       "machine_lbbb": d.machine_lbbb.eq(True), "machine_paced": d.machine_paced.eq(True),
                       "machine_lbbb_and_st_proxy": d.machine_lbbb.eq(True) & d.st_depression_proxy,
                       "digoxin_at_visit_and_st_proxy": d.digoxin_at_ecg_visit.eq(True) & d.st_depression_proxy})
    metrics = []
    for modality, file in [("clinical", "04_prevalent_ihd_clinical_predictions.csv"),
                           ("ecg", "05_prevalent_ihd_ecg_predictions.csv"),
                           ("fusion", "06_prevalent_ihd_fusion_predictions.csv")]:
        pred = load(SNAP / file)
        pred = pred.rename(columns={"score": "model_score", "label": "model_label", "split": "model_split"})
        merged = d.merge(pred[["eid", "model_score", "model_label", "model_split"]], on="eid", how="left", validate="one_to_one")
        assert merged.eid.equals(d.eid), "Subgroup masks must stay aligned with subject IDs"
        available = merged.model_label.notna()
        assert merged.loc[available, "label"].eq(merged.loc[available, "model_label"]).all()
        assert merged.loc[available, "split"].eq(merged.loc[available, "model_split"]).all()
        val = merged[merged.split.isin(["val", "validation"]) & merged.label.eq(0)]
        threshold = float(val.model_score.quantile(.9))
        for name, mask in groups.items():
            for complement in [False, True] if name != "all" else [False]:
                mask = mask.fillna(False)
                if complement:
                    # Restrict complements to observable conditions where relevant.
                    known = pd.Series(True, index=d.index)
                    if name == "baseline_obese": known = d.bmi.notna()
                    if name == "ecg_visit_obese": known = d.bmi_at_ecg_visit.notna()
                    if name.startswith("digoxin"):
                        known = d.p20003_i2.notna()
                    mask = known & ~mask
                for split in ["train", "val", "test"]:
                    a = merged.loc[mask & merged.split.eq(split) & merged.model_score.notna()]
                    npos, nneg = int(a.label.sum()), int(a.label.eq(0).sum())
                    yhat = a.model_score.ge(threshold)
                    fp = int((yhat & a.label.eq(0)).sum())
                    fn = int((~yhat & a.label.eq(1)).sum())
                    metrics.append({"modality": modality, "group": name + ("_complement" if complement else ""),
                        "split": split, "n": len(a), "positive": npos, "negative": nneg,
                        "threshold_val_specificity90": threshold,
                        "auroc": float(roc_auc_score(a.label, a.model_score)) if npos and nneg else None,
                        "fp": fp, "fn": fn, "fpr": fp/nneg if nneg else None,
                        "fnr": fn/npos if npos else None, "fpr_wilson95": ci(fp, nneg), "fnr_wilson95": ci(fn, npos)})
    report["sources"] = sources
    report["subgroup_metrics"] = metrics
    path = OUT / ("audit_with_xml.json" if args.scan_xml else "audit_tables.json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    print("aggregate_report", path.relative_to(ROOT), flush=True)
    print(json.dumps({k: v for k, v in report.items() if k not in ["sources", "subgroup_metrics"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
