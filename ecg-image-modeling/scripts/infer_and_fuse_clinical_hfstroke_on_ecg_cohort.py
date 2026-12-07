#!/usr/bin/env python3
"""Infer clinical HF/Stroke scores on ECG-anchor cohort, then fuse with ECG predictions.

Clinical models were trained on clinical-anchor cohort (n=8346 eligible).
We apply them to the ECG-anchor cohort (n=371) — some subjects are not
clinically eligible but the model still produces valid scores.

ECG model was trained on ECG-anchor cohort (n=361 HF-eligible).
ECG (AUROC 0.728 for HF) already beats clinical (AUROC 0.661 CLS).
Target: fusion beats BOTH clinical and ECG.

Fusion strategies (all include pure-ECG floor so val-selection >= ECG):
  prob_blend   -- p_final = alpha*p_clin + (1-alpha)*p_ecg, alpha in grid
  logit_blend  -- logit_final = logit_ecg + beta*logit_clin, beta in grid
  meta_logistic -- LR([logit_clin, logit_ecg]) trained on train set
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modeling.ecdd.clinical_setmae import ClinicalPreprocessor  # noqa: E402
from modeling.scripts.train_clinical_prognosis import (  # noqa: E402
    AttentionPoolPrognosisHead,
    ClinicalArrayForEncoding,
    EmbeddingPrognosisHead,
    TokenTransformerPrognosisHead,
    load_encoder,
)

ECG_PRED_FILE = (
    ROOT
    / "modeling/outputs/predictions"
    / "ecg_prognosis_af_5y_hf_stroke_bestpatch_frozen_predictions.csv"
)
CLINICAL_MODEL_DIRS = {
    "cls": ROOT / "modeling/outputs/models/clinical_prognosis_af_5y_hf_stroke_cls",
    "attn_pool": ROOT / "modeling/outputs/models/clinical_prognosis_af_5y_hf_stroke_attn_pool",
    "token_mean": ROOT / "modeling/outputs/models/clinical_prognosis_af_5y_hf_stroke_token_mean",
    "token_transformer": ROOT / "modeling/outputs/models/clinical_prognosis_af_5y_hf_stroke_token_transformer",
    "token_max": ROOT / "modeling/outputs/models/clinical_prognosis_af_5y_hf_stroke_token_max",
}
BASE_MODEL_DIR = ROOT / "modeling/outputs/models/clinical_setmae_multitask_allukb_mae_rawfeatures_no_label_impute"
CLINICAL_FEATURES = ROOT / "ukb_all/clinical_features_raw.csv"


# ── helpers ────────────────────────────────────────────────────────────────────

def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def safe_auroc(y, score) -> float:
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, np.asarray(score, dtype=float)))


def safe_auprc(y, score) -> float:
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, np.asarray(score, dtype=float)))


# ── ECG encode helpers (from infer_clinical_prognosis_on_ecg_cohort.py) ────────

class InferenceDataset(Dataset):
    def __init__(self, embeddings: np.ndarray, token_observed: np.ndarray | None = None) -> None:
        self.embeddings = torch.as_tensor(embeddings, dtype=torch.float32)
        self.token_observed = (
            None if token_observed is None else torch.as_tensor(token_observed, dtype=torch.float32)
        )

    def __len__(self) -> int:
        return int(self.embeddings.shape[0])

    def __getitem__(self, idx: int):
        if self.token_observed is None:
            return self.embeddings[idx]
        return self.embeddings[idx], self.token_observed[idx]


def build_head(representation: str, d_model: int, dropout: float, token_heads: int, token_layers: int, n_tasks: int = 2):
    if representation == "attn_pool":
        return AttentionPoolPrognosisHead(d_model, n_tasks=n_tasks, dropout=dropout)
    if representation == "token_transformer":
        return TokenTransformerPrognosisHead(d_model, n_tasks=n_tasks, dropout=dropout, n_heads=token_heads, n_layers=token_layers)
    return EmbeddingPrognosisHead(d_model, n_tasks=n_tasks, dropout=dropout)


@torch.no_grad()
def encode_clinical(encoder, preprocessor, df, batch_size, device, representation):
    values, observed = preprocessor.transform(df)
    loader = DataLoader(
        ClinicalArrayForEncoding(values, observed),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    encoder.eval()
    chunks, obs_chunks = [], []
    for batch_values, batch_observed in tqdm(loader, desc=f"encode [{representation}]", leave=False):
        obs = batch_observed.to(device)
        cls_emb, tokens = encoder(batch_values.to(device), obs)
        if representation == "cls":
            emb = cls_emb
        elif representation == "token_mean":
            w = obs.unsqueeze(-1)
            emb = (tokens * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        elif representation == "token_max":
            emb = tokens.masked_fill(obs.unsqueeze(-1) <= 0, -1e9).max(dim=1).values
            emb = torch.where(torch.isfinite(emb), emb, torch.zeros_like(emb))
        else:  # attn_pool or token_transformer
            emb = tokens
            obs_chunks.append(batch_observed.numpy().astype(np.float32))
        chunks.append(emb.cpu().numpy())
    token_obs = np.concatenate(obs_chunks, axis=0) if obs_chunks else None
    return np.concatenate(chunks, axis=0), token_obs


@torch.no_grad()
def predict_clinical(model, embeddings, token_observed, batch_size, device):
    loader = DataLoader(
        InferenceDataset(embeddings, token_observed),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model.eval()
    chunks = []
    for batch in tqdm(loader, desc="predict clinical", leave=False):
        if isinstance(batch, (list, tuple)):
            logits = model(batch[0].to(device), batch[1].to(device))
        else:
            logits = model(batch.to(device))
        chunks.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(chunks, axis=0)  # shape [N, 2]: col0=HF, col1=Stroke


# ── main inference ─────────────────────────────────────────────────────────────

def infer_representation(representation: str, ecg_eids: pd.Series, device: torch.device, batch_size: int) -> pd.DataFrame:
    """Return DataFrame with eid, clin_hf_score, clin_stroke_score for the given ECG-anchor eids."""
    model_dir = CLINICAL_MODEL_DIRS[representation]
    ckpt = torch.load(model_dir / "best.pt", map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {}) or {}
    dropout = float(ckpt_args.get("dropout", 0.20))
    token_heads = int(ckpt_args.get("token_heads", 4) or 4)
    token_layers = int(ckpt_args.get("token_layers", 1) or 1)

    preprocessor_path = Path(ckpt_args.get("clinical_preprocessor", str(BASE_MODEL_DIR / "preprocessor.json")))
    ckpt_model_path = Path(ckpt_args.get("clinical_ckpt", str(BASE_MODEL_DIR / "multitask_best.pt")))
    preprocessor = ClinicalPreprocessor.load(preprocessor_path)

    # Load clinical features for ECG-anchor subjects
    cols = ["eid", *preprocessor.feature_columns]
    raw = pd.read_csv(CLINICAL_FEATURES, usecols=cols, low_memory=False)
    raw["eid"] = pd.to_numeric(raw["eid"], errors="coerce").astype("Int64")
    ecg_eid_set = set(ecg_eids.astype("Int64"))
    df = raw[raw["eid"].isin(ecg_eid_set)].copy()
    missing = ecg_eid_set - set(df["eid"])
    if missing:
        print(f"  [{representation}] {len(missing)} ECG eids missing clinical features")

    encoder = load_encoder(preprocessor, ckpt_model_path, device)
    embeddings, token_obs = encode_clinical(encoder, preprocessor, df, batch_size, device, representation)

    model = build_head(representation, encoder.d_model, dropout, token_heads, token_layers, n_tasks=2).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    probs = predict_clinical(model, embeddings, token_obs, batch_size, device)  # [N, 2]

    out = pd.DataFrame({
        "eid": df["eid"].astype(int).to_numpy(),
        f"clin_hf_{representation}": probs[:, 0],
        f"clin_stroke_{representation}": probs[:, 1],
    })
    return out


# ── fusion strategies ──────────────────────────────────────────────────────────

def run_fusion(frames: dict[str, pd.DataFrame], task: str = "hf") -> dict:
    """
    frames: {split: df} with ecg_score, clin_score, label (eligible only)
    Returns best strategy metrics.
    """
    results = {}

    # Baselines
    for sp in ["val", "test"]:
        f = frames[sp]
        results[f"ecg_auroc_{sp}"] = safe_auroc(f["label"], f["ecg_score"])
        results[f"clin_auroc_{sp}"] = safe_auroc(f["label"], f["clin_score"])

    train, val, test = frames["train"], frames["val"], frames["test"]

    # 1. prob_blend: p_final = alpha*p_clin + (1-alpha)*p_ecg, alpha in [0,..1]
    best_alpha, best_val = 0.0, -1.0
    for alpha in np.arange(0.0, 1.05, 0.05):
        val_score = alpha * val["clin_score"] + (1 - alpha) * val["ecg_score"]
        au = safe_auroc(val["label"], val_score)
        if np.isfinite(au) and au > best_val:
            best_val, best_alpha = au, float(alpha)
    test_score = best_alpha * test["clin_score"] + (1 - best_alpha) * test["ecg_score"]
    results["prob_blend"] = {
        "alpha": best_alpha,
        "val_auroc": best_val,
        "test_auroc": safe_auroc(test["label"], test_score),
        "test_auprc": safe_auprc(test["label"], test_score),
        "test_n": int(len(test)),
        "test_pos": int(test["label"].sum()),
    }

    # 2. logit_blend: logit_final = logit_ecg + beta*logit_clin, beta in [-0.5,..1]
    ecg_lo = logit(train["ecg_score"].to_numpy())
    clin_lo = logit(train["clin_score"].to_numpy())
    ecg_lo_val = logit(val["ecg_score"].to_numpy())
    clin_lo_val = logit(val["clin_score"].to_numpy())
    ecg_lo_test = logit(test["ecg_score"].to_numpy())
    clin_lo_test = logit(test["clin_score"].to_numpy())

    best_beta, best_val_lb = 0.0, -1.0
    for beta in np.arange(-0.5, 1.05, 0.05):
        val_score = sigmoid(ecg_lo_val + beta * clin_lo_val)
        au = safe_auroc(val["label"], val_score)
        if np.isfinite(au) and au > best_val_lb:
            best_val_lb, best_beta = au, float(beta)
    test_score = sigmoid(ecg_lo_test + best_beta * clin_lo_test)
    results["logit_blend"] = {
        "beta": best_beta,
        "val_auroc": best_val_lb,
        "test_auroc": safe_auroc(test["label"], test_score),
        "test_auprc": safe_auprc(test["label"], test_score),
        "test_n": int(len(test)),
        "test_pos": int(test["label"].sum()),
    }

    # 3. meta_logistic: LR([logit_clin, logit_ecg]) on train, eval on val/test
    X_train = np.column_stack([logit(train["clin_score"].to_numpy()), logit(train["ecg_score"].to_numpy())])
    y_train = train["label"].to_numpy(int)
    X_val = np.column_stack([logit(val["clin_score"].to_numpy()), logit(val["ecg_score"].to_numpy())])
    X_test = np.column_stack([logit(test["clin_score"].to_numpy()), logit(test["ecg_score"].to_numpy())])
    if len(np.unique(y_train)) >= 2:
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500, random_state=42))
        lr.fit(X_train, y_train)
        val_score = lr.predict_proba(X_val)[:, 1]
        test_score = lr.predict_proba(X_test)[:, 1]
        results["meta_logistic"] = {
            "val_auroc": safe_auroc(val["label"], val_score),
            "test_auroc": safe_auroc(test["label"], test_score),
            "test_auprc": safe_auprc(test["label"], test_score),
            "test_n": int(len(test)),
            "test_pos": int(test["label"].sum()),
        }
    return results


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--representations", nargs="+",
                        default=["cls", "token_max"],
                        choices=list(CLINICAL_MODEL_DIRS.keys()),
                        help="Clinical representations to try")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--out-tag", default="clinical_ecg_hfstroke_fusion")
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))

    # Load ECG predictions (authoritative split and labels)
    ecg_df = pd.read_csv(ECG_PRED_FILE, low_memory=False)
    ecg_df["eid"] = pd.to_numeric(ecg_df["eid"], errors="coerce").astype("Int64")

    print(f"\n=== ECG-anchor cohort: {len(ecg_df)} total ===")
    for s in ["train", "val", "test"]:
        sub = ecg_df[ecg_df["split"] == s]
        hf = sub[sub["hf_eligible"] == 1]
        print(f"  {s}: n={len(sub)}, HF_elig={len(hf)} (pos={int(hf['hf_label'].sum())})")

    # Infer clinical scores for all ECG-anchor subjects
    all_clinical = {}
    for rep in args.representations:
        print(f"\n[+] Inferring clinical {rep} on ECG-anchor cohort ...")
        clin_df = infer_representation(rep, ecg_df["eid"], device, args.batch_size)
        all_clinical[rep] = clin_df
        print(f"    Got scores for {len(clin_df)} subjects")

    # Save clinical inference predictions
    pred_dir = ROOT / "modeling/outputs/predictions"
    metric_dir = ROOT / "modeling/outputs/metrics"
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    # Merge all clinical representations into one file
    merged_clin = ecg_df[["eid", "split", "hf_score", "hf_label", "hf_eligible",
                           "stroke_score", "stroke_label", "stroke_eligible"]].copy()
    for rep, clin_df in all_clinical.items():
        merged_clin = merged_clin.merge(clin_df, on="eid", how="left")
    merged_clin.to_csv(pred_dir / f"{args.out_tag}_ecg_aligned_clinical_predictions.csv", index=False)
    print(f"\n[+] Saved merged clinical predictions to {args.out_tag}_ecg_aligned_clinical_predictions.csv")

    # Fusion per representation per task
    summary_rows = []

    for rep in args.representations:
        print(f"\n{'='*60}")
        print(f"=== Fusion: clinical_{rep} + ECG (task=HF) ===")
        print(f"{'='*60}")

        clin_col = f"clin_hf_{rep}"

        # Build per-split frames restricted to HF-eligible subjects
        frames = {}
        for sp in ["train", "val", "test"]:
            sub = merged_clin[(merged_clin["split"] == sp) & (merged_clin["hf_eligible"] == 1)].copy()
            sub = sub.dropna(subset=[clin_col, "hf_score"])
            sub = sub.rename(columns={"hf_score": "ecg_score", "hf_label": "label", clin_col: "clin_score"})
            frames[sp] = sub

        for sp in ["train", "val", "test"]:
            f = frames[sp]
            print(f"  {sp}: n={len(f)}, pos={int(f['label'].sum())}")

        res = run_fusion(frames, task="hf")

        print(f"\n  ECG baseline:  val={res['ecg_auroc_val']:.4f}  test={res['ecg_auroc_test']:.4f}")
        print(f"  Clin baseline: val={res['clin_auroc_val']:.4f}  test={res['clin_auroc_test']:.4f}")

        for strat in ["prob_blend", "logit_blend", "meta_logistic"]:
            if strat not in res:
                continue
            r = res[strat]
            param_str = ""
            if "alpha" in r:
                param_str = f" α={r['alpha']:.2f}"
            elif "beta" in r:
                param_str = f" β={r['beta']:.2f}"
            print(f"  {strat}{param_str}: val={r['val_auroc']:.4f} test_AUROC={r['test_auroc']:.4f} "
                  f"test_AUPRC={r['test_auprc']:.4f} (n={r['test_n']}, pos={r['test_pos']})")

            row = {
                "rep": rep,
                "strategy": strat,
                **{k: v for k, v in r.items() if not isinstance(v, dict)},
                "ecg_test_auroc": res["ecg_auroc_test"],
                "clin_test_auroc": res["clin_auroc_test"],
            }
            summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = metric_dir / f"{args.out_tag}_fusion_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\n[+] Fusion summary saved to {summary_path}")

    # Best overall by val AUROC
    if not summary_df.empty:
        best_idx = summary_df["val_auroc"].idxmax()
        best = summary_df.loc[best_idx]
        print(f"\n=== Best fusion (by val AUROC) ===")
        print(f"  rep={best['rep']}, strategy={best['strategy']}")
        print(f"  val AUROC:  {best['val_auroc']:.4f}")
        print(f"  test AUROC: {best['test_auroc']:.4f}")
        print(f"  (ECG alone: {best['ecg_test_auroc']:.4f}, Clinical alone: {best['clin_test_auroc']:.4f})")


if __name__ == "__main__":
    main()
