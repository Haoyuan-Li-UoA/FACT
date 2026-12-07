#!/usr/bin/env python3
# =============================================================================
# AAAI 2027 code appendix -- "Facing the FACTs for Primary Cardiac Care"
# Inclusion reason (NOT a paper-corresponding script on its own): included
# only because run_pulse_clinical_fusion_ukb.py and
# run_pulse_clinical_fusion_chengdu.py import shared cohort/prompt-text
# helpers from it (prepare_ukb, prepare_chengdu, clinical_text, FEATURES).
# This script's OWN headline results -- zero-shot Claude/Gemini/GPT-5.5
# baselines -- are NOT reported in the submitted 9-page paper (see
# ../README.md, "Scope: what is and is not included"). Kept unmodified so the
# two importing scripts remain runnable; do not cite its own AUROC numbers as
# paper content.
# =============================================================================
"""Build locked small cohorts, call three commercial multimodal LLMs, and evaluate AUROC.

Only temporary case IDs, selected clinical features, and ECG pixels are sent to
the APIs. Source identifiers, local paths, and outcomes never enter prompts.
Scores are ordinal ranking scores rather than calibrated probabilities.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml
from PIL import Image
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "ecg-af-prognosis-AAAI-2027"
DEFAULT_CONFIG = PROJECT / "configs/commercial_llm_ihd.yaml"
DEFAULT_OUT = PROJECT / "experiments/results/commercial_llm_ihd"
LOCKED_UKB = PROJECT / "experiments/data/vlm_balanced_three_task_sample_long.csv"
UKB_CLINICAL = ROOT / "ukb_clincial_data_clean/ukb_ecg_clinical_labels.csv"
# NOTE: this path is a literal on-disk directory name from the original
# project layout (not shipped with this appendix) and is intentionally left
# untranslated here -- renaming the string would break the file lookup,
# since the real directory itself is named in Chinese, not English.
ICD_DATES = ROOT / (
    "ukb_clinical_row/ukb_ICD-9 10编码-提取高血压 糖尿病 高脂血症 IHD信息/"
    "ukb_四个疾病合并代码/ICD9_ICD10_detailed.csv"
)
CD_LABELS = ROOT / "community_data_clean/community_clean_three_labels.csv"
CD_CLINICAL = ROOT / "community_data_clean/clinical_features.csv"
CREDENTIALS = ROOT / "LLMs_API"

FEATURES = [
    "age", "sex", "smoking", "hypertension", "diabetes", "sbp", "dbp",
    "bmi", "totalcholesterol", "ldl", "hdl", "glu",
]
FEATURE_LABELS = {
    "age": "age (years)", "sex": "sex", "smoking": "smoking history",
    "hypertension": "hypertension", "diabetes": "diabetes",
    "sbp": "systolic BP (mmHg)", "dbp": "diastolic BP (mmHg)",
    "bmi": "BMI (kg/m2)", "totalcholesterol": "total cholesterol (mmol/L)",
    "ldl": "LDL cholesterol (mmol/L)", "hdl": "HDL cholesterol (mmol/L)",
    "glu": "glucose (mmol/L)",
}
TASK_TEXT = {
    "T1_prevalent": "current or prior ischemic heart disease at the time of this ECG",
    "T2_incident_strict": (
        "new ischemic heart disease within 5 years after this ECG; all cases are "
        "defined as having no known ischemic heart disease at ECG time"
    ),
    "T3_IHD_death_5y": (
        "all-cause death within 5 years after this ECG; all cases have ischemic "
        "heart disease at ECG time"
    ),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--build-only", action="store_true")
    p.add_argument("--providers", nargs="*", choices=["anthropic", "google", "openai"])
    p.add_argument("--cohorts", nargs="+", choices=["UKB", "Chengdu"], default=["UKB"])
    p.add_argument("--overwrite-cache", action="store_true")
    p.add_argument(
        "--retry-failed", action="store_true",
        help="Reuse successful cache records and call the API again only for parse_ok=false records",
    )
    return p.parse_args()


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_keys(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    patterns = {
        "anthropic": r'claude\s*=\s*["\']([^"\']+)',
        "openai": r'openai\s*=\s*["\']([^"\']+)',
        "google": r'X-goog-api-key:\s*([^\s"\']+)',
    }
    keys = {}
    for provider, pattern in patterns.items():
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if not m:
            raise RuntimeError(f"Missing {provider} credential in {path}")
        keys[provider] = m.group(1).strip()
    return keys


def minimum_date(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    values = [pd.to_datetime(frame[c], errors="coerce") for c in columns]
    return pd.concat(values, axis=1).min(axis=1)


def prepare_ukb() -> pd.DataFrame:
    locked = pd.read_csv(LOCKED_UKB)
    clinical = pd.read_csv(UKB_CLINICAL)
    clinical["ECG_Date"] = pd.to_datetime(clinical["ECG_Date"], errors="coerce")
    birth_month = pd.to_datetime(clinical["month_of_birth"], format="%B", errors="coerce").dt.month
    clinical["age"] = (
        clinical["ECG_Date"].dt.year - clinical["year_of_birth"]
        - (clinical["ECG_Date"].dt.month < birth_month).astype("Int64")
    ).astype(float)
    clinical["bmi"] = clinical["bmi"].fillna(clinical["bmi_body_summary"]).fillna(clinical["bmi_baseline"])
    clinical["smoking"] = clinical["smoking"].map({0: "never", 1: "former", 2: "current"})
    clinical["sex"] = clinical["sex"].map({0: "female", 1: "male"})

    dates = pd.read_csv(ICD_DATES)
    for col in ["High_Blood_Pressure", "Diabetes"]:
        dates[col] = pd.to_datetime(dates[col], errors="coerce")
    dates = dates.groupby("eid", as_index=False)[["High_Blood_Pressure", "Diabetes"]].min()
    clinical = clinical.merge(dates, on="eid", how="left")
    clinical["hypertension"] = (clinical["High_Blood_Pressure"] <= clinical["ECG_Date"]).astype(int)
    clinical["diabetes"] = (clinical["Diabetes"] <= clinical["ECG_Date"]).astype(int)
    keep = ["eid", *FEATURES]
    out = locked.merge(clinical[keep], on="eid", how="left", validate="many_to_one")
    out["cohort"] = "UKB"
    out["source_id"] = out["eid"].astype(str)
    return out.drop(columns=["eid"])


def prepare_chengdu() -> pd.DataFrame:
    labels = pd.read_csv(CD_LABELS)
    clinical = pd.read_csv(CD_CLINICAL)
    # The shared clinical file also contains a few duplicate Songjiang IDs;
    # they are outside this two-community label cohort. Restrict first so the
    # merge invariant describes the actual Chengdu benchmark.
    clinical = clinical[clinical["ecg_id"].isin(labels["ecg_id"])].drop_duplicates("ecg_id")
    merged = labels.merge(clinical, on="ecg_id", how="inner", validate="one_to_one")
    merged = merged[merged["has_ecg"].eq(True)].copy()
    merged["sex"] = merged["sex"].map({0: "female", 1: "male"})
    merged["smoking"] = merged["smoking"].map({0: "no", 1: "yes"})
    rows = []
    definitions = [
        ("T1_prevalent", "prevalent_label", pd.Series(True, index=merged.index)),
        ("T2_incident_strict", "incident_label", merged["prevalent_label"].eq(0)),
    ]
    for task, label_col, eligible in definitions:
        part = merged[eligible].copy()
        part["task"] = task
        part["label"] = part[label_col].astype(int)
        part["image"] = part["ecg_png_path"]
        rows.append(part[["ecg_id", "label", "image", "task", *FEATURES]])
    out = pd.concat(rows, ignore_index=True)
    out["cohort"] = "Chengdu"
    out["source_id"] = out["ecg_id"].astype(str)
    return out.drop(columns=["ecg_id"])


def sample_balanced(frame: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    chunks = []
    task_order = ["T1_prevalent", "T2_incident_strict", "T3_IHD_death_5y"]
    for cohort in ["UKB", "Chengdu"]:
        for task in task_order:
            subset = frame[(frame["cohort"] == cohort) & (frame["task"] == task)].copy()
            if subset.empty:
                continue
            for label in [0, 1]:
                eligible = subset[subset["label"] == label].copy()
                eligible = eligible[eligible["image"].map(lambda p: Path(str(p)).is_file())]
                if len(eligible) < per_class:
                    raise RuntimeError(f"Insufficient {cohort}/{task}/label={label}: {len(eligible)}")
                salt = sum(ord(x) for x in f"{cohort}:{task}:{label}")
                chunks.append(eligible.sample(n=per_class, random_state=seed + salt))
    sample = pd.concat(chunks, ignore_index=True)
    sample = sample.sort_values(["cohort", "task", "label", "source_id"]).reset_index(drop=True)
    sample.insert(0, "sample_id", [f"S{i:04d}" for i in range(1, len(sample) + 1)])
    sample["sampling_seed"] = seed
    return sample


def write_sample(out_dir: Path, config: dict) -> pd.DataFrame:
    sample_path = out_dir / "locked_balanced_sample.csv"
    if sample_path.exists():
        return pd.read_csv(sample_path)
    all_rows = pd.concat([prepare_ukb(), prepare_chengdu()], ignore_index=True)
    sample = sample_balanced(all_rows, int(config["cases_per_class"]), int(config["sampling_seed"]))
    sample.to_csv(sample_path, index=False)
    audit = {
        "protocol_version": config["protocol_version"],
        "sampling_seed": config["sampling_seed"],
        "sampling_before_api_inference": True,
        "outcome_used_for_balancing_only": True,
        "identifiers_sent_to_api": False,
        "chengdu_T3_status": "not evaluable: no IHD-to-5-year-death endpoint available",
        "counts": sample.groupby(["cohort", "task", "label"]).size().rename("n").reset_index().to_dict("records"),
    }
    (out_dir / "sample_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return sample


def clean_value(key: str, value) -> str:
    if pd.isna(value):
        return "unavailable"
    if key in {"hypertension", "diabetes"}:
        return "yes" if int(float(value)) == 1 else "no"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.2f}"
    return str(value)


def clinical_text(row: pd.Series) -> str:
    return "; ".join(f"{FEATURE_LABELS[k]}: {clean_value(k, row[k])}" for k in FEATURES)


def image_b64(path: str) -> str:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        if max(rgb.size) > 1600:
            rgb.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        rgb.save(buffer, format="JPEG", quality=92, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def request_parts(batch: pd.DataFrame, task: str, modality: str) -> list[dict]:
    cases = [f"C{i:03d}" for i in range(1, len(batch) + 1)]
    modality_instruction = {
        "clinical": "Use only the clinical variables provided.",
        "ecg": "Use only each visible 12-lead ECG image.",
        "clinical_ecg": "Use both the clinical variables and the visible 12-lead ECG image.",
    }[modality]
    intro = (
        "You are ranking de-identified research cases for a retrospective benchmark. "
        f"Endpoint: {TASK_TEXT[task]}. {modality_instruction} "
        "For each case return an ordinal risk score from 0 (lowest) to 100 (highest). "
        "These scores are only for ranking and are not calibrated probabilities or clinical advice. "
        "Return compact, single-line JSON only with exactly this shape: "
        '{"scores":[{"case_id":"C001","score":0}]}. '
        f"Include every case exactly once. Expected case IDs: {', '.join(cases)}."
    )
    parts: list[dict] = [{"kind": "text", "value": intro}]
    for case_id, (_, row) in zip(cases, batch.iterrows()):
        description = f"Case {case_id}."
        if modality in {"clinical", "clinical_ecg"}:
            description += " Clinical variables: " + clinical_text(row) + "."
        if modality in {"ecg", "clinical_ecg"}:
            description += " The ECG image immediately follows."
        parts.append({"kind": "text", "value": description})
        if modality in {"ecg", "clinical_ecg"}:
            parts.append({"kind": "image", "value": image_b64(str(row["image"]))})
    return parts


def post_with_retry(url: str, headers: dict, payload: dict, timeout: int = 180) -> tuple[dict, int]:
    last = None
    for attempt in range(1, 5):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if response.status_code < 400:
                return response.json(), attempt - 1
            last = RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
            if response.status_code not in {408, 409, 429, 500, 502, 503, 504}:
                break
        except (requests.RequestException, ValueError) as exc:
            last = exc
        time.sleep(min(20, 2 ** attempt))
    raise RuntimeError(str(last))


def call_anthropic(model: str, key: str, parts: list[dict]) -> tuple[str, int, dict]:
    content = []
    for part in parts:
        if part["kind"] == "text":
            content.append({"type": "text", "text": part["value"]})
        else:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": part["value"]}})
    data, retries = post_with_retry(
        "https://api.anthropic.com/v1/messages",
        {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
        {"model": model, "max_tokens": 1200, "messages": [{"role": "user", "content": content}]},
    )
    raw = "\n".join(x.get("text", "") for x in data.get("content", []) if x.get("type") == "text")
    meta = {"stop_reason": data.get("stop_reason"), "usage": data.get("usage")}
    return raw, retries, meta


def call_google(model: str, key: str, parts: list[dict]) -> tuple[str, int, dict]:
    api_parts = []
    for part in parts:
        if part["kind"] == "text":
            api_parts.append({"text": part["value"]})
        else:
            api_parts.append({"inline_data": {"mime_type": "image/jpeg", "data": part["value"]}})
    data, retries = post_with_retry(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        {"x-goog-api-key": key, "content-type": "application/json"},
        {
            "contents": [{"role": "user", "parts": api_parts}],
            "generationConfig": {
                "maxOutputTokens": 4096,
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingLevel": "MINIMAL"},
            },
        },
    )
    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError(f"Google response has no candidates: {json.dumps(data)[:500]}")
    raw = "\n".join(x.get("text", "") for x in candidates[0].get("content", {}).get("parts", []) if not x.get("thought"))
    meta = {
        "finish_reason": candidates[0].get("finishReason"),
        "usage": data.get("usageMetadata"),
        "prompt_feedback": data.get("promptFeedback"),
    }
    return raw, retries, meta


def call_openai(model: str, key: str, parts: list[dict]) -> tuple[str, int, dict]:
    content = []
    for part in parts:
        if part["kind"] == "text":
            content.append({"type": "input_text", "text": part["value"]})
        else:
            content.append({"type": "input_image", "image_url": "data:image/jpeg;base64," + part["value"]})
    data, retries = post_with_retry(
        "https://api.openai.com/v1/responses",
        {"authorization": f"Bearer {key}", "content-type": "application/json"},
        {
            "model": model,
            "input": [{"role": "user", "content": content}],
            "max_output_tokens": 4096,
            "reasoning": {"effort": "none"},
            "text": {"format": {"type": "json_object"}},
        },
    )
    meta = {
        "status": data.get("status"),
        "incomplete_details": data.get("incomplete_details"),
        "usage": data.get("usage"),
        "error": data.get("error"),
    }
    if data.get("output_text"):
        return str(data["output_text"]), retries, meta
    texts = []
    for item in data.get("output", []):
        for block in item.get("content", []):
            if block.get("type") in {"output_text", "text", "refusal"}:
                texts.append(block.get("text", ""))
    return "\n".join(texts), retries, meta


CALLERS = {"anthropic": call_anthropic, "google": call_google, "openai": call_openai}


def parse_scores(text: str, expected: int) -> tuple[list[float | None], bool]:
    candidates = [text]
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        candidates.insert(0, m.group(0))
    value = None
    for candidate in candidates:
        try:
            value = json.loads(candidate)
            break
        except Exception:
            pass
    items = value.get("scores", []) if isinstance(value, dict) else []
    found = {}
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        case_id = str(item.get("case_id", ""))
        try:
            score = float(item.get("score"))
        except (TypeError, ValueError):
            continue
        found[case_id] = min(100.0, max(0.0, score))
    scores = [found.get(f"C{i:03d}") for i in range(1, expected + 1)]
    return scores, all(x is not None for x in scores)


def load_cache(path: Path, retry_failed: bool = False) -> dict[str, dict]:
    cache = {}
    if not path.exists():
        return cache
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if retry_failed and not bool(row.get("parse_ok")):
                    cache.pop(row["request_id"], None)
                else:
                    cache[row["request_id"]] = row
    return cache


def run_inference(
    sample: pd.DataFrame, config: dict, out_dir: Path, providers: list[str],
    overwrite: bool, retry_failed: bool,
) -> pd.DataFrame:
    keys = load_keys(CREDENTIALS)
    cache_path = out_dir / "api_cache.jsonl"
    if overwrite and cache_path.exists():
        cache_path.unlink()
    cache = load_cache(cache_path, retry_failed=retry_failed)
    prediction_rows = []
    batch_size = int(config["batch_size"])
    for provider in providers:
        model = config["models"][provider]
        for (cohort, task), group in sample.groupby(["cohort", "task"], sort=True):
            group = group.sort_values("sample_id").reset_index(drop=True)
            for modality in config["modalities"]:
                for start in range(0, len(group), batch_size):
                    batch = group.iloc[start:start + batch_size]
                    request_id = f"{provider}|{model}|{cohort}|{task}|{modality}|{start // batch_size:02d}"
                    if request_id in cache:
                        record = cache[request_id]
                    else:
                        parts = request_parts(batch, task, modality)
                        started = time.time()
                        raw, retries, response_meta = CALLERS[provider](model, keys[provider], parts)
                        scores, parse_ok = parse_scores(raw, len(batch))
                        record = {
                            "request_id": request_id, "provider": provider, "model": model,
                            "cohort": cohort, "task": task, "modality": modality,
                            "sample_ids": batch["sample_id"].tolist(), "scores": scores,
                            "parse_ok": parse_ok, "raw_output": raw, "retries": retries,
                            "response_meta": response_meta,
                            "elapsed_seconds": round(time.time() - started, 3),
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        }
                        with cache_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        cache[request_id] = record
                        print(f"completed {request_id} parse_ok={parse_ok}", flush=True)
                    score_map = dict(zip(record["sample_ids"], record["scores"]))
                    for _, row in batch.iterrows():
                        prediction_rows.append({
                            "sample_id": row["sample_id"], "cohort": cohort, "task": task,
                            "label": int(row["label"]), "provider": provider, "model": model,
                            "modality": modality, "score": score_map.get(row["sample_id"]),
                            "request_id": request_id, "batch_parse_ok": bool(record["parse_ok"]),
                            "retries": int(record["retries"]),
                        })
    predictions = pd.DataFrame(prediction_rows)
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    return predictions


def bootstrap_ci(y: np.ndarray, score: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    values = []
    for _ in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)]
        values.append(roc_auc_score(y[idx], score[idx]))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def evaluate(predictions: pd.DataFrame, sample: pd.DataFrame, config: dict, out_dir: Path) -> pd.DataFrame:
    rows = []
    seed = int(config["sampling_seed"])
    for i, (keys, group) in enumerate(predictions.groupby(["provider", "model", "cohort", "task", "modality"], sort=True)):
        provider, model, cohort, task, modality = keys
        valid = group.dropna(subset=["score"]).copy()
        y = valid["label"].astype(int).to_numpy()
        score = valid["score"].astype(float).to_numpy()
        if len(np.unique(y)) == 2:
            auc = float(roc_auc_score(y, score))
            lo, hi = bootstrap_ci(y, score, int(config["bootstrap_replicates"]), seed + i)
        else:
            auc = lo = hi = math.nan
        rows.append({
            "provider": provider, "model": model, "cohort": cohort, "task": task,
            "modality": modality, "requested_n": len(group), "valid_n": len(valid),
            "positives": int(valid["label"].sum()), "negatives": int(len(valid) - valid["label"].sum()),
            "parse_rate": float(group["score"].notna().mean()), "unique_scores": int(valid["score"].nunique()),
            "auroc": auc, "auroc_ci_low": lo, "auroc_ci_high": hi,
        })
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    unavailable = []
    if "Chengdu" in set(sample["cohort"]):
        unavailable.append({
            "cohort": "Chengdu", "task": "T3_IHD_death_5y", "status": "not_evaluable",
            "reason": "No IHD-to-5-year-death endpoint is present in the supplied Chengdu data.",
        })
    payload = {"protocol": config, "unavailable_endpoints": unavailable, "metrics": metrics.to_dict("records")}
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(metrics, sample, config, out_dir)
    return metrics


def fmt_metric(row: pd.Series) -> str:
    if pd.isna(row["auroc"]):
        return "not evaluable"
    if int(row["valid_n"]) < int(row["requested_n"]):
        return (
            f'{row["auroc"]:.3f}† (only {int(row["valid_n"])}/'
            f'{int(row["requested_n"])} cases)'
        )
    return f'{row["auroc"]:.3f} (95% CI {row["auroc_ci_low"]:.3f}-{row["auroc_ci_high"]:.3f})'


def write_report(metrics: pd.DataFrame, sample: pd.DataFrame, config: dict, out_dir: Path) -> None:
    task_en = {"T1_prevalent": "Prevalent/current IHD", "T2_incident_strict": "5-year incident IHD", "T3_IHD_death_5y": "5-year death after IHD"}
    modality_en = {"clinical": "Clinical only", "ecg": "ECG only", "clinical_ecg": "Clinical+ECG"}
    lines = [
        "# Small-sample IHD three-task results for three commercial multimodal LLMs", "",
        f"Protocol version: `{config['protocol_version']}`. For each evaluable cohort-task, a fixed draw of {config['cases_per_class']} positive and {config['cases_per_class']} negative cases (1:1) is taken, with sampling seed `{config['sampling_seed']}`; sampling is completed before any API inference. Model outputs are interpreted as 0-100 ranking scores, not calibrated probabilities.", "",
        "## AUROC Results", "",
        "| Cohort | Task | Model | Clinical only | ECG only | Clinical+ECG |", "|---|---|---|---:|---:|---:|",
    ]
    for (cohort, task, model), group in metrics.groupby(["cohort", "task", "model"], sort=True):
        vals = {r["modality"]: fmt_metric(r) for _, r in group.iterrows()}
        lines.append(f"| {cohort} | {task_en[task]} | {model} | {vals.get('clinical', '-')} | {vals.get('ecg', '-')} | {vals.get('clinical_ecg', '-')} |")
    if "Chengdu" in set(sample["cohort"]):
        lines.append("| Chengdu | 5-year death after IHD | all models | not evaluable | not evaluable | not evaluable |")
    lines += [
        "", "## Result Boundaries", "",
        "- Each cell is only 20 cases (10 positive, 10 negative); confidence intervals are wide. This is an API feasibility/ranking-ability trial, not a stable external-validation conclusion.",
        "- † indicates the API output is still incomplete: that cell is shown only as an exploratory illustration and does not participate in formal comparisons between complete cells.",
        "- The artificial 1:1 balancing changes the prevalence, so prevalence-dependent AUPRC is not reported, nor is a probability-calibration interpretation attempted.",
        "- The same locked sample is used across all three modalities. The API receives only a temporary case number, the necessary clinical variables, and/or ECG pixels; no eid, name, original path, or ground-truth label is ever sent.",
        "",
        "## Models Used", "",
    ]
    if "Chengdu" in set(sample["cohort"]):
        lines.insert(
            lines.index("## Models Used") - 1,
            "- UKB's smoking variable is 3-level (never/former/current); Chengdu's is 2-level (no/yes) -- note this definitional difference when comparing across cohorts.",
        )
    for provider, model in config["models"].items():
        lines.append(f"- {provider}: `{model}`")
    lines += ["", "Full per-case scores are in `predictions.csv`; machine-readable metrics are in `metrics.csv` and `metrics.json`.", ""]
    (out_dir / "commercial_llm_ihd_three_modality_results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sample = write_sample(args.out_dir, config)
    sample = sample[sample["cohort"].isin(args.cohorts)].copy()
    if sample.empty:
        raise RuntimeError(f"No rows available for requested cohorts: {args.cohorts}")
    print(sample.groupby(["cohort", "task", "label"]).size(), flush=True)
    if args.build_only:
        return
    providers = args.providers or list(config["models"])
    predictions = run_inference(
        sample, config, args.out_dir, providers, args.overwrite_cache, args.retry_failed
    )
    evaluate(predictions, sample, config, args.out_dir)


if __name__ == "__main__":
    main()
