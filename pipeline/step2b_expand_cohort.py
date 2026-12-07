"""
Step 2b: 将全UKB中不在ECG队列的AF/IHD患者追加到临床标签表
输出: ukb_clincial_data_clean/ukb_full_disease_cohort.csv

逻辑：
  1. 从 first occurrences 中找出全UKB所有AF(I48)和IHD(I20-I25)患者
  2. 过滤掉已在ECG队列的eid（他们已在 ukb_ecg_clinical_labels.csv 中）
  3. 从全量UKB源文件中拼出与 ukb_ecg_clinical_labels.csv 相同的22个临床特征列
  4. 用 p53_i0（第一次纳入UKB/Instance 0 assessment date）作为时间锚点
     重新计算 years_to_AF / years_to_IHD
  5. 同组标签均值插补缺失特征，整数列取整
  6. 与 ukb_ecg_clinical_labels.csv 纵向合并，输出大表
"""
import pandas as pd
import numpy as np
from pathlib import Path
import math

ROOT       = Path(__file__).resolve().parents[1]
CLINIC_DIR = ROOT / "ukb_clinical_row"
FO_DIR     = CLINIC_DIR / "ukb_疾病事件整理" / "first occurrences"
BL_DIR     = CLINIC_DIR / "ukb_基线变量整理"
OUT_DIR    = ROOT / "ukb_clincial_data_clean"

INT_FEAT_COLS  = ["sex", "age", "dbp", "sbp", "smoking", "drinking"]
LABEL_COLS_IMP = ["AF", "IHD", "High_Blood_Pressure", "Diabetes", "DM_type"]
FEAT_COLS = [
    "sex", "age", "bmi", "waistline", "dbp", "sbp", "smoking", "drinking",
    "hb", "leukocyte", "plateletcount",
    "glu", "tyg", "totalbilirubin", "conjugatedbilirubin",
    "albumin", "creatinine", "bloodurea",
    "totalcholesterol", "triglycerides", "ldl", "hdl",
]


def smart_read(path, **kwargs):
    for enc in ["utf-8", "utf-8-sig", "gbk", "latin1"]:
        try:
            return pd.read_csv(path, encoding=enc, on_bad_lines="skip",
                               low_memory=False, **kwargs)
        except Exception:
            continue
    raise ValueError(f"无法读取: {path}")


def any_date_col(df, cols):
    """给定若干日期列，只要任一有日期则返回1，否则0。"""
    existing = [c for c in cols if c in df.columns]
    if not existing:
        return pd.Series(0, index=df.index, dtype=int)
    return df[existing].apply(pd.to_datetime, errors="coerce").notna().any(axis=1).astype(int)


def earliest_date(df, cols):
    existing = [c for c in cols if c in df.columns]
    if not existing:
        return pd.Series(pd.NaT, index=df.index)
    return df[existing].apply(pd.to_datetime, errors="coerce").min(axis=1)


def years_relative_to_baseline(diag_date: pd.Series, baseline_date: pd.Series) -> pd.Series:
    """
    返回疾病首诊日期相对第一次纳入UKB日期的年数（非0整数）：
      正数 = 纳入后确诊
      负数 = 纳入前已有诊断记录
      同一天 = +1
    """
    delta_days = (diag_date - baseline_date).dt.days
    years = delta_days / 365.25

    result = pd.Series(index=years.index, dtype="Int64")
    has_val = years.notna()
    if not has_val.any():
        return result

    raw = years[has_val]
    rounded = np.where(raw >= 0, np.ceil(raw), np.floor(raw)).astype(int)
    same_day = rounded == 0
    rounded[same_day] = np.where(delta_days[has_val].values[same_day] >= 0, 1, -1)

    result[has_val] = rounded
    return result


def label_stratified_impute(df, label_cols, feat_cols, int_cols):
    missing_mask = df[feat_cols].isna().any(axis=1)
    n_miss = missing_mask.sum()
    if n_miss == 0:
        return df
    df = df.copy()
    label_means = {lbl: df.loc[df[lbl] == 1, feat_cols].mean() for lbl in label_cols}
    global_mean = df[feat_cols].mean()
    for idx in df.index[missing_mask]:
        active = [lbl for lbl in label_cols if df.at[idx, lbl] == 1]
        ref = (pd.concat([label_means[lbl] for lbl in active], axis=1).mean(axis=1)
               if active else global_mean)
        for feat in feat_cols:
            if pd.isna(df.at[idx, feat]):
                val = ref[feat]
                if feat in int_cols:
                    val = int(round(float(val)))
                df.at[idx, feat] = val
    print(f"  插补: {n_miss} 行缺失特征 → 完成")
    return df


def compute_tyg(tg_mmol, glu_mmol):
    """TyG = ln(TG_mg/dL × Glu_mg/dL / 2)"""
    tg_mg  = tg_mmol * 88.5457
    glu_mg = glu_mmol * 18.0153
    with np.errstate(invalid="ignore", divide="ignore"):
        tyg = np.log(tg_mg * glu_mg / 2)
    tyg[tg_mg <= 0] = np.nan
    tyg[glu_mg <= 0] = np.nan
    return tyg


def run():
    OUT_DIR.mkdir(exist_ok=True)

    # ── 0. 已有ECG队列的eid ─────────────────────────────────────────────
    ecg_df  = pd.read_csv(OUT_DIR / "ukb_ecg_clinical_labels.csv", low_memory=False)
    ecg_eids = set(ecg_df["eid"])
    print(f"[Step 2b] 已有ECG队列: {len(ecg_eids)} 人")

    # ── 1. 全UKB AF/IHD 患者（first occurrences）──────────────────────
    # I0-9 循环系统
    fo_i = smart_read(FO_DIR / "I0-9_循环系统.csv")
    fo_i = fo_i.iloc[1:].copy()   # 第0行中文标题
    fo_i["eid"] = pd.to_numeric(fo_i["eid"], errors="coerce")
    fo_i = fo_i.dropna(subset=["eid"])
    fo_i["eid"] = fo_i["eid"].astype(int)

    ihd_fo_cols = ["p131296","p131298","p131300","p131302","p131304","p131306"]
    hbp_fo_cols = ["p131286","p131288","p131290","p131292","p131294"]
    af_fo_col   = "p131350"

    # time_info 覆盖 ECG 队列和非 ECG AF/IHD 患者，用于 full cohort 的统一时间锚点
    time_info = fo_i[["eid", "p53_i0"]].copy()
    time_info["UKB_Assessment_Date"] = pd.to_datetime(time_info["p53_i0"], errors="coerce")
    time_info["IHD_Date"] = earliest_date(fo_i, ihd_fo_cols)
    time_info["AF_Date"] = pd.to_datetime(fo_i[af_fo_col], errors="coerce")
    time_info = (time_info.sort_values("UKB_Assessment_Date")
                          .drop_duplicates(subset="eid", keep="first")
                          [["eid", "UKB_Assessment_Date", "IHD_Date", "AF_Date"]])

    fo_i["IHD"]              = any_date_col(fo_i, ihd_fo_cols)
    fo_i["AF"]               = any_date_col(fo_i, [af_fo_col])
    fo_i["High_Blood_Pressure"] = any_date_col(fo_i, hbp_fo_cols)
    fo_i = fo_i[["eid","AF","IHD","High_Blood_Pressure"]].drop_duplicates(subset="eid")

    # E0-9 内分泌（糖尿病）
    fo_e = smart_read(FO_DIR / "E0-9_内分泌、营养和代谢疾病.csv")
    fo_e = fo_e.iloc[1:].copy()
    fo_e["eid"] = pd.to_numeric(fo_e["eid"], errors="coerce")
    fo_e = fo_e.dropna(subset=["eid"])
    fo_e["eid"] = fo_e["eid"].astype(int)
    dm_fo_cols = ["p130706","p130708","p130710","p130712","p130714"]
    fo_e["Diabetes"] = any_date_col(fo_e, dm_fo_cols)
    fo_e["DM_type"]  = any_date_col(fo_e, dm_fo_cols)
    fo_e = fo_e[["eid","Diabetes","DM_type"]].drop_duplicates(subset="eid")

    # 合并标签
    disease = fo_i.merge(fo_e, on="eid", how="outer")
    for c in ["AF","IHD","High_Blood_Pressure","Diabetes","DM_type"]:
        disease[c] = disease[c].fillna(0).astype(int)

    # 只取AF=1 或 IHD=1 的非ECG人群
    cond = (disease["AF"] == 1) | (disease["IHD"] == 1)
    new_pts = disease[cond & ~disease["eid"].isin(ecg_eids)].copy()
    print(f"[Step 2b] 非ECG队列中 AF或IHD 患者: {len(new_pts)} 人"
          f"  (AF={new_pts['AF'].sum()}, IHD={new_pts['IHD'].sum()})")

    # ── 2. 临床特征（全量UKB源文件）───────────────────────────────────
    target_eids = set(new_pts["eid"])

    # 2a. 基线变量.csv → sex, age, bmi, dbp, sbp, smoking, drinking
    bl = smart_read(BL_DIR / "基线变量.csv")
    bl["eid"] = pd.to_numeric(bl["eid"], errors="coerce")
    bl = bl[bl["eid"].isin(target_eids)][
        ["eid","Sex","Age at recruitment","Body mass index (BMI)","DBP","SBP","SmokingON2C","AlcoholON2C"]
    ].rename(columns={
        "Sex": "sex", "Age at recruitment": "age",
        "Body mass index (BMI)": "bmi", "DBP": "dbp", "SBP": "sbp",
        "SmokingON2C": "smoking", "AlcoholON2C": "drinking",
    })

    # 2b. 身材汇总.csv → waistline
    bm = smart_read(BL_DIR / "身材汇总.csv")
    bm = bm.rename(columns={"Participant ID": "eid"})
    bm["eid"] = pd.to_numeric(bm["eid"], errors="coerce")
    bm = bm[bm["eid"].isin(target_eids)][["eid","Waist circumference | Instance 0"]] \
           .rename(columns={"Waist circumference | Instance 0": "waistline"})

    # 2c. 血常规_participant.csv → hb, leukocyte, plateletcount
    bc = smart_read(BL_DIR / "血常规_participant.csv")
    bc = bc.rename(columns={"Participant ID": "eid"})
    bc["eid"] = pd.to_numeric(bc["eid"], errors="coerce")
    bc = bc[bc["eid"].isin(target_eids)][[
        "eid",
        "Haemoglobin concentration | Instance 0",
        "White blood cell (leukocyte) count | Instance 0",
        "Platelet count | Instance 0",
    ]].rename(columns={
        "Haemoglobin concentration | Instance 0": "hb",
        "White blood cell (leukocyte) count | Instance 0": "leukocyte",
        "Platelet count | Instance 0": "plateletcount",
    })

    # 2d. 血液生化_participant.csv → 血糖、胆红素、白蛋白、肌酐等
    bh = smart_read(BL_DIR / "血液生化_participant.csv")
    bh = bh.rename(columns={"Participant ID": "eid"})
    bh["eid"] = pd.to_numeric(bh["eid"], errors="coerce")
    bh = bh[bh["eid"].isin(target_eids)][[
        "eid",
        "Glucose | Instance 0",
        "Total bilirubin | Instance 0",
        "Direct bilirubin | Instance 0",
        "Albumin | Instance 0",
        "Creatinine | Instance 0",
        "Urea | Instance 0",
        "Cholesterol | Instance 0",
        "Triglycerides | Instance 0",
        "LDL direct | Instance 0",
        "HDL cholesterol | Instance 0",
    ]].rename(columns={
        "Glucose | Instance 0":           "glu",
        "Total bilirubin | Instance 0":   "totalbilirubin",
        "Direct bilirubin | Instance 0":  "conjugatedbilirubin",
        "Albumin | Instance 0":           "albumin",
        "Creatinine | Instance 0":        "creatinine",
        "Urea | Instance 0":              "bloodurea",
        "Cholesterol | Instance 0":       "totalcholesterol",
        "Triglycerides | Instance 0":     "triglycerides",
        "LDL direct | Instance 0":        "ldl",
        "HDL cholesterol | Instance 0":   "hdl",
    })

    # ── 3. 合并特征 ────────────────────────────────────────────────────
    feat = (new_pts[["eid"]]
            .merge(bl,   on="eid", how="left")
            .merge(bm,   on="eid", how="left")
            .merge(bc,   on="eid", how="left")
            .merge(bh,   on="eid", how="left"))

    # 计算 TyG 指数
    feat["tyg"] = compute_tyg(feat["triglycerides"].values, feat["glu"].values)

    # ── 4. 拼出与 ECG 表一致的列结构 ──────────────────────────────────
    new_rows = new_pts.merge(feat, on="eid", how="left")
    new_rows["ECG_Date"]    = pd.NaT
    # years_to_* 会在合并 ECG 队列和非 ECG 队列后统一按 UKB_Assessment_Date 重算
    new_rows["years_to_AF"] = pd.NA
    new_rows["years_to_IHD"] = pd.NA

    # 保持与 ECG 表相同的列顺序
    col_order = list(ecg_df.columns)
    for c in col_order:
        if c not in new_rows.columns:
            new_rows[c] = np.nan
    new_rows = new_rows[col_order]

    print(f"[Step 2b] 新增行特征覆盖率: "
          f"{new_rows['sex'].notna().sum()}/{len(new_rows)} "
          f"({new_rows['sex'].notna().mean()*100:.1f}%)")

    # ── 5. 标签分层均值插补（以 ECG 表作为均值基准）─────────────────────
    # 将 ECG 表和新行合并后整体插补，确保均值参考来自数据更丰富的 ECG 队列
    combined = pd.concat([ecg_df, new_rows], ignore_index=True)
    combined = combined.merge(time_info, on="eid", how="left")
    combined["years_to_IHD"] = years_relative_to_baseline(
        pd.to_datetime(combined["IHD_Date"], errors="coerce"),
        pd.to_datetime(combined["UKB_Assessment_Date"], errors="coerce"),
    )
    combined["years_to_AF"] = years_relative_to_baseline(
        pd.to_datetime(combined["AF_Date"], errors="coerce"),
        pd.to_datetime(combined["UKB_Assessment_Date"], errors="coerce"),
    )
    # full cohort 中若 first-occurrence 给出了疾病日期，则标签必须与时间特征一致
    combined.loc[combined["years_to_IHD"].notna(), "IHD"] = 1
    combined.loc[combined["years_to_AF"].notna(), "AF"] = 1
    combined = combined.drop(columns=["IHD_Date", "AF_Date"], errors="ignore")

    # 把 UKB 纳入日期放在 ECG_Date 后面，明确 years_to_* 的时间锚点
    if "UKB_Assessment_Date" in combined.columns:
        base_cols = list(combined.columns)
        base_cols.remove("UKB_Assessment_Date")
        insert_at = base_cols.index("ECG_Date") + 1 if "ECG_Date" in base_cols else 1
        base_cols.insert(insert_at, "UKB_Assessment_Date")
        combined = combined[base_cols]

    # 确保特征列全部为数值类型（CSV 读入可能为 object）
    for c in FEAT_COLS:
        combined[c] = pd.to_numeric(combined[c], errors="coerce")
    combined = label_stratified_impute(combined, LABEL_COLS_IMP, FEAT_COLS, INT_FEAT_COLS)

    # ── 6. 输出 ────────────────────────────────────────────────────────
    out_path = OUT_DIR / "ukb_full_disease_cohort.csv"
    combined.to_csv(out_path, index=False)

    print(f"\n[Step 2b] ✓ 输出: {out_path}")
    print(f"          shape: {combined.shape}")
    print(f"\n=== 合并后关键列统计 ===")
    ecg_flag = combined["ECG_Date"].notna()
    print(f"  有ECG记录:   {ecg_flag.sum()}")
    print(f"  无ECG记录:   {(~ecg_flag).sum()}")
    print(f"  AF=1:        {(combined['AF']==1).sum()}")
    print(f"  IHD=1:       {(combined['IHD']==1).sum()}")
    print(f"  特征缺失行:  {combined[FEAT_COLS].isna().any(axis=1).sum()}")


if __name__ == "__main__":
    run()
