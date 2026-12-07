"""
Step 2: 整合临床数据，生成有ECG记录人群的特征表
输出: data/ukb_ecg_clinical_labels.csv

数据来源：
  疾病标签  → ukb_ICD-9 10编码.../ukb_四个疾病合并代码/{ICD9_ICD10_detailed, ICD10_detailed}.csv
  AF标签    → ukb_疾病事件整理/first occurrences/I0-9_循环系统.csv（列 p131350，ICD-10 I48）
  临床特征  → ukb_clinical_row/ukdata.csv（血液生化、血常规、体格测量、生活方式，均来自 Instance 0）

关键列说明：
  AF / IHD              : 0/1 终身患病标签
  years_to_AF / _IHD    : 相对ECG日期的年数（负=ECG前确诊，正=ECG后确诊，非0整数）
  DM_type               : 任意 ICD-10 E10–E14 糖尿病编码（合并亚型）
  缺失特征              : 标签分层均值插补（按阳性标签分组均值加权平均）
"""
import pandas as pd
import numpy as np
from pathlib import Path

ROOT       = Path(__file__).resolve().parents[1]
ECG_DIR    = ROOT / "ukb_ecg_row"
CLINIC_DIR = ROOT / "ukb_clinical_row"
ICD_DIR    = CLINIC_DIR / "ukb_ICD-9 10编码-提取高血压 糖尿病 高脂血症 IHD信息" / "ukb_四个疾病合并代码"
FO_DIR     = CLINIC_DIR / "ukb_疾病事件整理" / "first occurrences"
OUT_DIR    = ROOT / "data"

# ukdata.csv 中属于结局标签的列，不作为模型输入特征
_UKDATA_LABEL_COLS = {"hypertension", "diabetes", "chd", "af.time5"}


def smart_read(path, **kwargs):
    for enc in ["utf-8", "utf-8-sig", "gbk", "latin1"]:
        try:
            return pd.read_csv(path, encoding=enc, on_bad_lines="skip",
                               low_memory=False, **kwargs)
        except Exception:
            continue
    raise ValueError(f"无法读取: {path}")


def dates_to_binary(df, exclude_cols=("eid",)):
    result = df.copy()
    for col in df.columns:
        if col in exclude_cols:
            continue
        result[col] = df[col].notna().astype(int)
    return result


def dedup_by_eid(df, disease_cols):
    other_cols = [c for c in df.columns if c not in disease_cols and c != "eid"]
    agg = {c: "max" for c in disease_cols}
    agg.update({c: "first" for c in other_cols})
    return df.groupby("eid", sort=False).agg(agg).reset_index()


def any_icd10(df, cols):
    """给定若干 ICD-10 日期列，只要任一有日期即返回 1，否则 0。"""
    existing = [c for c in cols if c in df.columns]
    if not existing:
        return pd.Series(0, index=df.index, dtype=int)
    date_df = df[existing].apply(pd.to_datetime, errors="coerce")
    return date_df.notna().any(axis=1).astype(int)


def years_relative_to_ecg(diag_date: pd.Series, ecg_date: pd.Series) -> pd.Series:
    """
    返回相对ECG日期的年数（非0整数）：
      正数 = ECG后确诊，负数 = ECG前确诊
      同一天情况：按 delta_days 正负判断为 +1 或 -1
    """
    delta_days = (diag_date - ecg_date).dt.days
    years = delta_days / 365.25

    result = pd.Series(index=years.index, dtype="Int64")
    has_val = years.notna()

    raw = years[has_val]
    rounded = np.where(raw >= 0, np.ceil(raw), np.floor(raw)).astype(int)
    same_day = rounded == 0
    rounded[same_day] = np.where(delta_days[has_val].values[same_day] >= 0, 1, -1)

    result[has_val] = rounded
    return result


def label_stratified_impute(df, label_cols, feat_cols, int_cols):
    """
    标签分层均值插补：
      对特征缺失的行，找出其所有阳性标签（=1），
      取各阳性标签组的特征均值的平均值作为插补值。
      若无任何阳性标签（全健康），则用全局均值。
      int_cols 中的列插补后四舍五入为整数。
    """
    missing_mask = df[feat_cols].isna().any(axis=1)
    n_miss = missing_mask.sum()
    if n_miss == 0:
        return df

    df = df.copy()

    # 预计算每个标签的特征均值（只基于有特征数据的行，skipna默认True）
    label_means = {lbl: df.loc[df[lbl] == 1, feat_cols].mean() for lbl in label_cols}
    global_mean = df[feat_cols].mean()

    miss_idx = df.index[missing_mask]
    for idx in miss_idx:
        active = [lbl for lbl in label_cols if df.at[idx, lbl] == 1]
        if active:
            # 各阳性标签均值按列再取平均
            ref = pd.concat([label_means[lbl] for lbl in active], axis=1).mean(axis=1)
        else:
            ref = global_mean

        for feat in feat_cols:
            if pd.isna(df.at[idx, feat]):
                val = ref[feat]
                if feat in int_cols:
                    val = int(round(val))
                df.at[idx, feat] = val

    print(f"[Step 2] 插补: {n_miss} 行缺失特征已完成标签分层均值插补")
    return df


def get_ecg_dates_from_filenames():
    """从 XML 文件名提取 eid 和 ECG 日期（DDMMYYYY 格式）。"""
    records = []
    for f in ECG_DIR.glob("*.xml"):
        parts = f.stem.split("_")
        if len(parts) != 2:
            continue
        eid_str, date_str = parts
        try:
            eid = int(eid_str)
            date = pd.to_datetime(date_str, format="%d%m%Y", errors="coerce")
            records.append({"eid": eid, "ECG_Date_file": date})
        except Exception:
            continue
    return pd.DataFrame(records)


def run():
    OUT_DIR.mkdir(exist_ok=True)

    # ── 1. ECG日期（优先用 ECG_Date_Clean.csv，缺失者从文件名补齐）────────
    # ECG_Date_Clean.csv 中缺少 663 人，这些人的日期可直接从重命名后的文件名提取
    ecg_from_file = get_ecg_dates_from_filenames()
    ecg_eids = set(ecg_from_file["eid"])
    print(f"[Step 2] ECG队列唯一eid数: {len(ecg_eids)}")

    ecg_dates_csv = smart_read(ICD_DIR / "ECG_Date_Clean.csv")
    ecg_dates_csv["eid"] = pd.to_numeric(ecg_dates_csv["eid"], errors="coerce")
    ecg_dates_csv = ecg_dates_csv.dropna(subset=["eid"])
    ecg_dates_csv["eid"] = ecg_dates_csv["eid"].astype(int)
    ecg_dates_csv = ecg_dates_csv[ecg_dates_csv["eid"].isin(ecg_eids)].copy()
    ecg_dates_csv["ECG_Date"] = pd.to_datetime(ecg_dates_csv["ECG_Date"], errors="coerce")
    ecg_dates_csv = (ecg_dates_csv.sort_values("ECG_Date")
                                  .drop_duplicates(subset="eid", keep="first")
                                  [["eid", "ECG_Date"]])

    # 用文件名日期补齐 CSV 中缺失的 eid（每人取最早文件日期）
    ecg_from_file_min = (ecg_from_file.sort_values("ECG_Date_file")
                                      .drop_duplicates(subset="eid", keep="first")
                                      .rename(columns={"ECG_Date_file": "ECG_Date"}))
    covered = set(ecg_dates_csv["eid"])
    supplement = ecg_from_file_min[~ecg_from_file_min["eid"].isin(covered)]

    ecg_dates = pd.concat([ecg_dates_csv, supplement], ignore_index=True)
    print(f"[Step 2] ECG日期表: {len(ecg_dates)} 行"
          f"（CSV={len(ecg_dates_csv)}，文件名补齐={len(supplement)}）")

    # ── 2. 主要疾病标签（HBP / DM / IHD）────────────────────────────────
    icd_main = smart_read(ICD_DIR / "ICD9_ICD10_detailed.csv")
    icd_main = icd_main[icd_main["eid"].isin(ecg_eids)].copy()

    # 保留IHD原始日期用于计算 years_to_IHD
    ihd_dates = icd_main[["eid", "Ischemic_Heart_Disease"]].copy()
    ihd_dates["IHD_Date"] = pd.to_datetime(ihd_dates["Ischemic_Heart_Disease"], errors="coerce")
    ihd_dates = ihd_dates.drop_duplicates(subset="eid", keep="first")[["eid", "IHD_Date"]]

    disease_main = ["High_Blood_Pressure", "Diabetes", "Hyperlipidemia", "Ischemic_Heart_Disease"]
    icd_main = dates_to_binary(icd_main, exclude_cols=("eid",))
    icd_main = dedup_by_eid(icd_main, disease_main)
    # 将 Ischemic_Heart_Disease 重命名为 IHD，删除 Hyperlipidemia（稀疏ICD-9字段）
    icd_main = icd_main.rename(columns={"Ischemic_Heart_Disease": "IHD"})
    icd_main = icd_main.drop(columns=["Hyperlipidemia"], errors="ignore")
    disease_main_clean = ["High_Blood_Pressure", "Diabetes", "IHD"]
    print(f"[Step 2] 主要疾病表: {len(icd_main)} 行  "
          f"HBP={icd_main['High_Blood_Pressure'].sum()}  "
          f"DM={icd_main['Diabetes'].sum()}  "
          f"IHD={icd_main['IHD'].sum()}")

    # ── 3. ICD-10细化编码（合并糖尿病亚型 / 脂代谢 / IHD子型）────────────
    icd10 = smart_read(ICD_DIR / "ICD10_detailed.csv")
    icd10 = icd10[icd10["eid"].isin(ecg_eids)].copy()

    dm_cols  = ["E10", "E11", "E12", "E13", "E14"]      # 糖尿病各亚型
    # E78.501（脂代谢紊乱）在本次UKB提取中无有效编码，高脂血症信息由连续血脂指标覆盖
    # I10-I15 已包含在 High_Blood_Pressure；I20-I25 已包含在 IHD，均不再单独保留

    icd10_merged = icd10[["eid"]].copy()
    icd10_merged["DM_type"] = any_icd10(icd10, dm_cols)
    icd10_merged = dedup_by_eid(icd10_merged, ["DM_type"])
    print(f"[Step 2] ICD10合并表: DM_type={icd10_merged['DM_type'].sum()}")

    # ── 4. AF（I48，心房颤动和扑动）─────────────────────────────────────
    fo_circ = smart_read(FO_DIR / "I0-9_循环系统.csv")
    fo_circ = fo_circ.iloc[1:].copy()   # 第0行是中文标签行
    fo_circ["eid"] = pd.to_numeric(fo_circ["eid"], errors="coerce")
    fo_circ = fo_circ.dropna(subset=["eid"])
    fo_circ["eid"] = fo_circ["eid"].astype(int)
    af = fo_circ[["eid", "p131350"]].rename(columns={"p131350": "AF_Date_raw"})
    af = af[af["eid"].isin(ecg_eids)].copy()
    af["AF_Date"] = pd.to_datetime(af["AF_Date_raw"], errors="coerce")
    af["AF"] = af["AF_Date"].notna().astype(int)
    af_dates  = af[["eid", "AF_Date"]].drop_duplicates(subset="eid", keep="first")
    af_binary = af[["eid", "AF"]].drop_duplicates(subset="eid", keep="first")
    print(f"[Step 2] AF表: ECG队列中有AF记录={af_binary['AF'].sum()}")

    # ── 5. ukdata.csv 临床特征（血液生化 + 血常规 + 体格测量 + 生活方式）──
    # 来源：ukb_基线+血液+代谢指标/，经ECG队列过滤后整合而成
    # 字段均采集自 Instance 0（入组时），具体溯源见文档
    ukdata = smart_read(CLINIC_DIR / "ukdata.csv")
    ukdata = ukdata[ukdata["eid"].isin(ecg_eids)].copy()
    # 去除结局标签列（hypertension/diabetes/chd/af.time5），仅保留特征列
    feature_cols = [c for c in ukdata.columns
                    if c not in _UKDATA_LABEL_COLS and c != "eid"]
    ukdata = ukdata[["eid"] + feature_cols]
    print(f"[Step 2] ukdata特征表: {len(ukdata)} 行  特征列数: {len(feature_cols)}")

    # ── 6. 合并──────────────────────────────────────────────────────────
    df = (icd_main
          .merge(icd10_merged, on="eid", how="left")
          .merge(af_binary,    on="eid", how="left")
          .merge(ecg_dates,    on="eid", how="left")
          .merge(ihd_dates,    on="eid", how="left")
          .merge(af_dates,     on="eid", how="left")
          .merge(ukdata,       on="eid", how="left"))

    # ── 7. 计算相对年数──────────────────────────────────────────────────
    df["years_to_IHD"] = years_relative_to_ecg(df["IHD_Date"], df["ECG_Date"])
    df["years_to_AF"]  = years_relative_to_ecg(df["AF_Date"],  df["ECG_Date"])

    # ── 8. 清理中间列，整型 disease 列────────────────────────────────────
    df = df.drop(columns=["IHD_Date", "AF_Date"], errors="ignore")
    all_disease_cols = disease_main_clean + ["DM_type", "AF"]
    for c in all_disease_cols:
        if c in df.columns:
            df[c] = df[c].fillna(0).astype(int)

    # ── 9. 标签分层均值插补（ukdata 未覆盖的 4,674 人）─────────────────────
    # 编码为整数的特征（分类/有序）插补后取整；连续变量保留浮点
    int_feat_cols  = ["sex", "age", "dbp", "sbp", "smoking", "drinking"]
    label_cols_imp = ["AF", "IHD", "High_Blood_Pressure", "Diabetes", "DM_type"]
    df = label_stratified_impute(df, label_cols_imp, feature_cols, int_feat_cols)

    out_path = OUT_DIR / "ukb_ecg_clinical_labels.csv"
    df.to_csv(out_path, index=False)

    print(f"\n[Step 2] ✓ 输出: {out_path}")
    print(f"         shape: {df.shape}")
    print(f"\n=== 关键列统计 ===")
    print(f"  AF=1:                {(df['AF']==1).sum()}")
    print(f"  IHD=1:               {(df['IHD']==1).sum()}")
    print(f"  DM_type=1:           {(df['DM_type']==1).sum()}")
    print(f"  years_to_AF  (有值): {df['years_to_AF'].notna().sum()}  "
          f"负(ECG前):{(df['years_to_AF']<0).sum()}  正(ECG后):{(df['years_to_AF']>0).sum()}")
    print(f"  years_to_IHD (有值): {df['years_to_IHD'].notna().sum()}  "
          f"负(ECG前):{(df['years_to_IHD']<0).sum()}  正(ECG后):{(df['years_to_IHD']>0).sum()}")
    print(f"  特征缺失行数(插补后): {df[feature_cols].isna().any(axis=1).sum()}")


if __name__ == "__main__":
    run()
