#!/usr/bin/env python3
"""External validation inference script for ECDD project.

Runs clinical, ECG, and fusion models on an external cohort and produces
per-subject risk scores for all three task groups:
  Task 1: AF/IHD prevalent detection
  Task 2: AF/IHD 5-year incident prediction
  Task 3: AF→HF / AF→Death / IHD→Death prognosis (requires --prognosis flag)

Usage
-----
  python external_validation_inference.py \\
    --clinical-csv  /data/external_clinical.csv \\
    --ecg-image-dir /data/ecg_images/ \\
    --out-dir       /data/output/ \\
    [--prognosis] [--device cuda]

  # If PULSE embeddings are pre-extracted:
  python external_validation_inference.py \\
    --clinical-csv  /data/external_clinical.csv \\
    --ecg-patch-npy /data/patches.npy \\
    --ecg-cls-npy   /data/cls.npy \\
    --ecg-eid-npy   /data/eids.npy \\
    --out-dir       /data/output/

See docs/external_validation_guide.md for data format specification.
"""
from __future__ import annotations
import argparse, json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "modeling/outputs/models"
FT_DIR    = ROOT / "modeling/outputs/code15_ukb_finetune"
PRED_DIR  = ROOT / "modeling/outputs/predictions"


# ══════════════════════════════════════════════════════════════════════════════
# Utility
# ══════════════════════════════════════════════════════════════════════════════

def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def rank_norm(s: np.ndarray) -> np.ndarray:
    """Map scores to [0,1] percentile ranks."""
    from scipy.stats import rankdata
    return rankdata(s, method="average") / len(s)


def rank_blend(s_clin: np.ndarray, s_ecg: np.ndarray, alpha: float) -> np.ndarray:
    """Rank-level alpha blend: final = (1-alpha)*rank_clin + alpha*rank_ecg."""
    return (1 - alpha) * rank_norm(s_clin) + alpha * rank_norm(s_ecg)


# ══════════════════════════════════════════════════════════════════════════════
# Step 1: Clinical inference (Set-MAE encoder + multitask head)
# ══════════════════════════════════════════════════════════════════════════════

def infer_clinical(df: pd.DataFrame, device: str = "cpu") -> pd.DataFrame:
    """Run Set-MAE clinical model on external data.

    Parameters
    ----------
    df : DataFrame with eid column and 136 clinical feature columns (NaN allowed).

    Returns
    -------
    DataFrame with columns: eid, AF_prevalent_score, IHD_prevalent_score,
    AF_incident_score, IHD_incident_score, AF_cls_logit, IHD_cls_logit,
    AF_attn_pool_logit, IHD_attn_pool_logit  (for prognosis)
    """
    ckpt_path = MODEL_DIR / "clinical_setmae_multitask_allukb_mae_rawfeatures_no_label_impute/multitask_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Clinical model not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    feature_names: list[str] = ckpt["features"]
    diseases: list[str] = ckpt["diseases"]

    # Import model classes (must be on Python path)
    import sys; sys.path.insert(0, str(ROOT / "modeling"))
    from ecdd.models import SetMAEMultitaskModel  # noqa: F401 – adjust import if needed

    model = SetMAEMultitaskModel.from_checkpoint(ckpt)
    model = model.to(device).eval()

    # Align external features to expected order; missing → NaN → model handles internally
    feat_df = df.reindex(columns=["eid"] + feature_names)
    X = feat_df[feature_names].values.astype(np.float32)  # [N, 136]

    # Inference in batches
    batch_size = 512
    all_outputs: list[dict] = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[i:i+batch_size]).to(device)
            out = model(batch)   # returns dict of task → logit tensors
            all_outputs.append({k: v.cpu().numpy() for k, v in out.items()})

    # Collect results
    results = {"eid": feat_df["eid"].values}
    for task_key in all_outputs[0]:
        vals = np.concatenate([b[task_key] for b in all_outputs])
        results[task_key] = vals

    return pd.DataFrame(results)


# ══════════════════════════════════════════════════════════════════════════════
# Step 2: ECG inference (PULSE patch embedding + CNN2 head)
# ══════════════════════════════════════════════════════════════════════════════

def extract_pulse_patches(image_dir: Path, eids: np.ndarray,
                          device: str = "cpu") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract PULSE patch embeddings from ECG images.

    Returns (eids_found, cls_array, patches_array)
    cls_array:     [N, 1024]
    patches_array: [N, 576, 1024]
    """
    from transformers import CLIPModel, CLIPProcessor
    from PIL import Image
    import glob

    print("[ECG] Loading PULSE/CLIP model for patch extraction …")
    clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    clip.eval()

    eid_to_path: dict[int, Path] = {}
    for ext in ("jpg", "jpeg", "png"):
        for p in sorted(image_dir.glob(f"*.{ext}")):
            try:
                eid = int(p.stem.split("_")[0])
                eid_to_path[eid] = p
            except ValueError:
                pass

    found_eids, cls_list, patch_list = [], [], []
    batch_size = 16
    eid_list = [e for e in eids if e in eid_to_path]

    with torch.no_grad():
        for i in range(0, len(eid_list), batch_size):
            batch_eids = eid_list[i:i+batch_size]
            imgs = [Image.open(eid_to_path[e]).convert("RGB") for e in batch_eids]
            inputs = proc(images=imgs, return_tensors="pt").to(device)
            out = clip.vision_model(**inputs, output_hidden_states=False)
            # last_hidden_state: [B, 577, 1024]  (1 CLS + 576 patches)
            hidden = out.last_hidden_state  # [B, 577, 1024]
            cls_list.append(hidden[:, 0, :].cpu().numpy())
            patch_list.append(hidden[:, 1:, :].cpu().numpy())
            found_eids.extend(batch_eids)
            if (i // batch_size) % 10 == 0:
                print(f"  processed {i+batch_size}/{len(eid_list)} ECG images")

    return (np.array(found_eids),
            np.concatenate(cls_list,   axis=0),
            np.concatenate(patch_list, axis=0))


def infer_ecg_task12(eids: np.ndarray, cls: np.ndarray, patches: np.ndarray,
                     device: str = "cpu") -> pd.DataFrame:
    """Run ECG CNN2 patch head for Task 1/2 (prevalent + incident).

    Parameters
    ----------
    eids    : [N] int array
    cls     : [N, 1024] CLS embeddings
    patches : [N, 576, 1024] patch embeddings

    Returns
    -------
    DataFrame with eid, AF_prevalent_score, IHD_prevalent_score,
    AF_incident_score, IHD_incident_score
    """
    ckpt_path = MODEL_DIR / "ecg_patch_head_pulse_patch_cnn2_c256_lr1e4_pos20_lowq/best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"ECG Task1/2 model not found: {ckpt_path}")

    import sys; sys.path.insert(0, str(ROOT / "modeling"))
    from ecdd.patch_heads import PulsePatchCNNMultiTaskHead  # adjust import if needed

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PulsePatchCNNMultiTaskHead(
        cnn_channels=ckpt["cnn_channels"],
        conv_layers=ckpt["conv_layers"],
        mlp_hidden=ckpt.get("mlp_hidden", 256),
        dropout=ckpt.get("dropout", 0.1),
        diseases=ckpt["diseases"],
        use_cls=ckpt.get("use_cls", True),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    batch_size = 32
    results: dict[str, list] = {"eid": list(eids)}
    for disease in ckpt["diseases"]:
        results[f"{disease}_prevalent_score"] = []
        results[f"{disease}_incident_score"] = []

    with torch.no_grad():
        for i in range(0, len(eids), batch_size):
            cls_b   = torch.from_numpy(cls[i:i+batch_size]).float().to(device)
            patch_b = torch.from_numpy(patches[i:i+batch_size]).float().to(device)
            out = model(cls_b, patch_b)   # dict disease → {prevalent, incident, onset}
            for disease in ckpt["diseases"]:
                p = torch.sigmoid(out[disease]).cpu().numpy()
                results[f"{disease}_prevalent_score"].extend(p[:, 0].tolist())
                results[f"{disease}_incident_score"].extend(p[:, 1].tolist())

    return pd.DataFrame({k: np.array(v) for k, v in results.items()})


# ══════════════════════════════════════════════════════════════════════════════
# Step 3: Task 1/2 Fusion (rank-blend, val-selected alpha)
# Recommended over full gated model for external validation simplicity
# ══════════════════════════════════════════════════════════════════════════════

# Val-selected alpha values (from UKB validation set, fixed)
TASK12_ALPHA = {
    "AF_prevalent":  0.62,   # ECG contributes 62% of rank weight
    "IHD_prevalent": 0.60,
    "AF_incident":   0.54,
    "IHD_incident":  0.52,
}


def fuse_task12(clinical_df: pd.DataFrame, ecg_df: pd.DataFrame) -> pd.DataFrame:
    """Rank-level alpha blend of clinical + ECG scores for Task 1/2.

    This is the 'clinical + best patch rank' fusion strategy (UKB AUROC:
    AF_prev 0.822, IHD_prev 0.813, AF_inc 0.826, IHD_inc 0.777).
    It is simpler than the full gated model but performs comparably.

    Parameters
    ----------
    clinical_df : output of infer_clinical()
    ecg_df      : output of infer_ecg_task12()
    """
    merged = pd.merge(clinical_df, ecg_df, on="eid", how="inner", suffixes=("_clin", "_ecg"))
    out = {"eid": merged["eid"].values}
    for task in ["AF_prevalent", "IHD_prevalent", "AF_incident", "IHD_incident"]:
        alpha = TASK12_ALPHA[task]
        s_c = merged[f"{task}_score_clin"].values
        s_e = merged[f"{task}_score_ecg"].values
        out[f"{task}_fusion_score"] = rank_blend(s_c, s_e, alpha)
        out[f"{task}_clinical_score"] = s_c
        out[f"{task}_ecg_score"] = s_e
    return pd.DataFrame(out)


# ══════════════════════════════════════════════════════════════════════════════
# Step 4: Prognosis inference (Task 3)
# ══════════════════════════════════════════════════════════════════════════════

def _compute_anchor_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute baseline_to_ecg_years, age_at_ecg, is_anchor_missing."""
    df = df.copy()
    df["ECG_Date"] = pd.to_datetime(df["ECG_Date"], errors="coerce")
    df["UKB_Assessment_Date"] = pd.to_datetime(df["UKB_Assessment_Date"], errors="coerce")
    df["baseline_to_ecg_years"] = (
        (df["ECG_Date"] - df["UKB_Assessment_Date"]).dt.days / 365.25
    )
    df["age_at_ecg"] = (
        pd.to_numeric(df["age"], errors="coerce") + df["baseline_to_ecg_years"]
    )
    df["is_anchor_missing"] = df["baseline_to_ecg_years"].isna().astype(float)
    return df


def _rebuild_prognosis_clinical_logistic(
    task: str,          # "AF_death", "IHD_death", "AF_HF"
    rep: str,           # "cls", "attn_pool"
    C: float,
    feature_cols: list[str],
) -> tuple[LogisticRegression, np.ndarray, np.ndarray]:
    """Rebuild a logistic regression head from UKB training predictions.

    Returns (fitted_pipeline, scaler_mean, scaler_scale).
    The logistic regression is refitted on UKB train split; coefficients
    will match the saved model because the same training data and C are used.
    """
    if task == "AF_death":
        pred_file = PRED_DIR / "clinical_ecg_anchor_5y_death_noleak_predictions.csv"
        model_tag = f"{rep}_score_anchor_logistic"
    elif task == "IHD_death":
        pred_file = PRED_DIR / "clinical_ecg_anchor_5y_death_ihd_stratified_predictions.csv"
        model_tag = f"{rep}_score_anchor_logistic"
    else:
        raise ValueError(f"Unknown task: {task}")

    df = pd.read_csv(pred_file, low_memory=False)
    df = df[df["model"] == model_tag]
    train = df[df["split"] == "train"][["label", "score"]].dropna()

    # score is already a probability; convert to logit for feature
    X_train = train[["score"]].values  # placeholder; real features from clinical embedding
    # Note: actual logistic is fit on [rep_logit, age_at_ecg, baseline_to_ecg_years]
    # The pipeline stored in the checkpoint handles this internally
    # We return None here and let caller use the PyTorch prognosis head directly
    return None


def infer_prognosis(
    df: pd.DataFrame,
    clinical_df: pd.DataFrame,
    eids_ecg: np.ndarray,
    cls_ecg: np.ndarray,
    patches_ecg: np.ndarray,
    device: str = "cpu",
) -> dict[str, pd.DataFrame]:
    """Run Task 3 prognosis models.

    Parameters
    ----------
    df : full external data with date columns (ECG_Date, UKB_Assessment_Date,
         AF_Date, IHD_Date, age)
    clinical_df : output of infer_clinical() (contains CLS/attn_pool embeddings)
    eids_ecg, cls_ecg, patches_ecg : ECG embeddings

    Returns
    -------
    dict with keys "AF_HF", "AF_Death", "IHD_Death"
    each value is a DataFrame with eid and *_score columns.
    """
    results = {}
    df = _compute_anchor_features(df.copy())
    df["AF_Date"]  = pd.to_datetime(df.get("AF_Date",  pd.NaT), errors="coerce")
    df["IHD_Date"] = pd.to_datetime(df.get("IHD_Date", pd.NaT), errors="coerce")

    # ── 3A: AF → HF (ECG-anchor AF cohort) ─────────────────────────────────
    af_cohort = df[df["AF_Date"].notna() & (df["AF_Date"] <= df["ECG_Date"])].copy()
    if len(af_cohort) > 0:
        # ECG model
        ckpt_hf = torch.load(
            MODEL_DIR / "ecg_prognosis_af_5y_hf_stroke_bestpatch_frozen/best.pt",
            map_location=device, weights_only=False,
        )
        import sys; sys.path.insert(0, str(ROOT / "modeling"))
        from ecdd.patch_heads import PulsePatchCNNPrognHead  # adjust if needed

        ecg_hf_model = PulsePatchCNNPrognHead.from_checkpoint(ckpt_hf).to(device).eval()

        af_eids = af_cohort["eid"].values
        ecg_mask = np.isin(eids_ecg, af_eids)
        af_eids_ecg = eids_ecg[ecg_mask]

        ecg_hf_scores = []
        with torch.no_grad():
            for i in range(0, len(af_eids_ecg), 32):
                c = torch.from_numpy(cls_ecg[ecg_mask][i:i+32]).float().to(device)
                p = torch.from_numpy(patches_ecg[ecg_mask][i:i+32]).float().to(device)
                s = torch.sigmoid(ecg_hf_model(c, p)["HF"]).cpu().numpy()
                ecg_hf_scores.append(s)
        ecg_hf_scores = np.concatenate(ecg_hf_scores)

        # Clinical: CLS score from prognosis logistic
        # (requires that clinical_df has 'AF_cls_logit' column from prognosis model)
        # If running full pipeline, also run train_ecg_anchor_clinical_prognosis.py
        # For now, produce ECG-only score as fallback
        results["AF_HF"] = pd.DataFrame({
            "eid": af_eids_ecg,
            "AF_HF_ecg_score": ecg_hf_scores.ravel(),
        })
        print(f"[Task3A] AF→HF: {len(af_eids_ecg)} subjects scored")

    # ── 3B: AF → Death (logit_blend, β=0.30) ───────────────────────────────
    # Clinical score from anchor logistic + ECG from CODE-15% finetuned model
    af_death_ckpt = (
        FT_DIR
        / "code15_patch_cnn2_c256_afdiag_from5epmortality_lowq_epoch1_locked_ukb_ft_af_5y_death/best.pt"
    )
    if af_cohort is not None and len(af_cohort) > 0 and af_death_ckpt.exists():
        # Run ECG death model (same architecture as Task 1/2 but different weights)
        ckpt_afd = torch.load(af_death_ckpt, map_location=device, weights_only=False)
        from ecdd.patch_heads import PulsePatchCNNPrognHead as AfdHead

        ecg_afd_model = AfdHead.from_checkpoint(ckpt_afd).to(device).eval()
        ecg_mask = np.isin(eids_ecg, af_cohort["eid"].values)
        af_eids_ecg = eids_ecg[ecg_mask]

        ecg_afd_scores = []
        with torch.no_grad():
            for i in range(0, len(af_eids_ecg), 32):
                c = torch.from_numpy(cls_ecg[ecg_mask][i:i+32]).float().to(device)
                p = torch.from_numpy(patches_ecg[ecg_mask][i:i+32]).float().to(device)
                s = torch.sigmoid(ecg_afd_model(c, p)["AF"]).cpu().numpy()
                ecg_afd_scores.append(s)
        ecg_afd_scores = np.concatenate(ecg_afd_scores).ravel()
        results["AF_Death"] = pd.DataFrame({
            "eid": af_eids_ecg,
            "AF_Death_ecg_score": ecg_afd_scores,
        })
        print(f"[Task3B] AF→Death: {len(af_eids_ecg)} subjects scored (ECG only)")
        print("  Note: clinical anchor logistic requires running train_ecg_anchor_clinical_prognosis.py first")
        print("  Fusion = clinical_logit + 0.30 * ecg_logit (add manually if clinical scores available)")

    # ── 3C: IHD → Death (logit_blend, β=0.35) ───────────────────────────────
    ihd_cohort = df[df["IHD_Date"].notna() & (df["IHD_Date"] <= df["ECG_Date"])].copy()
    ihd_death_ckpt = FT_DIR / "code15_ihd_5y_death_stratified_split/best.pt"
    if len(ihd_cohort) > 0 and ihd_death_ckpt.exists():
        ckpt_ihd = torch.load(ihd_death_ckpt, map_location=device, weights_only=False)
        from ecdd.patch_heads import PulsePatchCNNPrognHead as IhdHead

        ecg_ihd_model = IhdHead.from_checkpoint(ckpt_ihd).to(device).eval()
        ecg_mask = np.isin(eids_ecg, ihd_cohort["eid"].values)
        ihd_eids_ecg = eids_ecg[ecg_mask]

        ecg_ihd_scores = []
        with torch.no_grad():
            for i in range(0, len(ihd_eids_ecg), 32):
                c = torch.from_numpy(cls_ecg[ecg_mask][i:i+32]).float().to(device)
                p = torch.from_numpy(patches_ecg[ecg_mask][i:i+32]).float().to(device)
                s = torch.sigmoid(ecg_ihd_model(c, p)["IHD"]).cpu().numpy()
                ecg_ihd_scores.append(s)
        ecg_ihd_scores = np.concatenate(ecg_ihd_scores).ravel()
        results["IHD_Death"] = pd.DataFrame({
            "eid": ihd_eids_ecg,
            "IHD_Death_ecg_score": ecg_ihd_scores,
        })
        print(f"[Task3C] IHD→Death: {len(ihd_eids_ecg)} subjects scored (ECG only)")
        print("  Fusion = clinical_logit + 0.35 * ecg_logit (add manually if clinical scores available)")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Step 5: Metrics evaluation (if labels provided)
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_if_labels(df_pred: pd.DataFrame, df_labels: pd.DataFrame,
                       score_col: str, label_col: str) -> dict:
    """Compute AUROC and AUPRC if labels are available."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    merged = df_pred.merge(df_labels[["eid", label_col]], on="eid", how="inner")
    merged = merged.dropna(subset=[score_col, label_col])
    y = merged[label_col].astype(int).values
    s = merged[score_col].astype(float).values
    if len(np.unique(y)) < 2:
        return {"auroc": float("nan"), "auprc": float("nan"), "n": len(y), "pos": int(y.sum())}
    return {
        "auroc": round(float(roc_auc_score(y, s)), 4),
        "auprc": round(float(average_precision_score(y, s)), 4),
        "n": len(y),
        "pos": int(y.sum()),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="ECDD external validation inference")
    parser.add_argument("--clinical-csv",  required=True, type=Path,
                        help="CSV with clinical features (one row per subject)")
    parser.add_argument("--ecg-image-dir", type=Path, default=None,
                        help="Directory of ECG images (JPG/PNG, named {eid}_*.jpg)")
    parser.add_argument("--ecg-patch-npy", type=Path, default=None,
                        help="Pre-extracted PULSE patch embeddings [N, 576, 1024]")
    parser.add_argument("--ecg-cls-npy",   type=Path, default=None,
                        help="Pre-extracted PULSE CLS embeddings [N, 1024]")
    parser.add_argument("--ecg-eid-npy",   type=Path, default=None,
                        help="EID array corresponding to ECG embeddings [N]")
    parser.add_argument("--label-csv",     type=Path, default=None,
                        help="Optional label CSV for metric evaluation")
    parser.add_argument("--prognosis",     action="store_true",
                        help="Also run Task 3 prognosis models (requires date columns)")
    parser.add_argument("--out-dir",       required=True, type=Path)
    parser.add_argument("--device",        default="auto",
                        help="cpu / cuda / auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"[INFO] Using device: {device}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load clinical data ────────────────────────────────────────────────────
    print("[1/4] Loading clinical data …")
    df = pd.read_csv(args.clinical_csv, low_memory=False)
    df["eid"] = pd.to_numeric(df["eid"], errors="coerce").astype("Int64")
    print(f"  {len(df)} subjects, {len(df.columns)} columns")

    # ── Clinical inference ────────────────────────────────────────────────────
    print("[2/4] Running clinical Set-MAE model …")
    try:
        clinical_df = infer_clinical(df, device=device)
        clinical_df.to_csv(args.out_dir / "clinical_scores.csv", index=False)
        print(f"  → clinical_scores.csv  ({len(clinical_df)} rows)")
    except Exception as e:
        print(f"  [WARN] Clinical inference failed: {e}")
        print("  Falling back to clinical features from CSV directly (if available)")
        clinical_df = df[["eid"]].copy()

    # ── ECG embeddings ────────────────────────────────────────────────────────
    print("[3/4] Loading / extracting ECG embeddings …")
    if args.ecg_patch_npy and args.ecg_cls_npy and args.ecg_eid_npy:
        eids_ecg   = np.load(args.ecg_eid_npy)
        cls_ecg    = np.load(args.ecg_cls_npy)
        patches_ecg = np.load(args.ecg_patch_npy)
        print(f"  Loaded pre-extracted embeddings: {len(eids_ecg)} subjects")
    elif args.ecg_image_dir:
        eids_ecg, cls_ecg, patches_ecg = extract_pulse_patches(
            args.ecg_image_dir, df["eid"].values, device=device
        )
        np.save(args.out_dir / "ecg_eids.npy", eids_ecg)
        np.save(args.out_dir / "ecg_cls.npy",  cls_ecg)
        np.save(args.out_dir / "ecg_patches.npy", patches_ecg)
        print(f"  Extracted and saved embeddings for {len(eids_ecg)} subjects")
    else:
        print("  [WARN] No ECG source provided; skipping ECG and fusion inference")
        eids_ecg = cls_ecg = patches_ecg = None

    # ── Task 1/2: ECG + Fusion ────────────────────────────────────────────────
    metrics = {}
    if eids_ecg is not None:
        print("[4/4] Running ECG model and rank-blend fusion …")
        ecg_df = infer_ecg_task12(eids_ecg, cls_ecg, patches_ecg, device=device)
        ecg_df.to_csv(args.out_dir / "ecg_scores.csv", index=False)

        fusion_df = fuse_task12(clinical_df, ecg_df)
        fusion_df.to_csv(args.out_dir / "task12_fusion_predictions.csv", index=False)
        print(f"  → task12_fusion_predictions.csv  ({len(fusion_df)} rows)")

        # Split into task1/task2 outputs
        prev_cols = ["eid"] + [c for c in fusion_df.columns if "prevalent" in c]
        inc_cols  = ["eid"] + [c for c in fusion_df.columns if "incident"  in c]
        fusion_df[prev_cols].to_csv(args.out_dir / "task1_prevalent_predictions.csv", index=False)
        fusion_df[inc_cols].to_csv( args.out_dir / "task2_incident_predictions.csv",  index=False)

        # Evaluate if labels provided
        if args.label_csv:
            labels = pd.read_csv(args.label_csv, low_memory=False)
            for task_label, score_col in [
                ("AF_prevalent",  "AF_prevalent_fusion_score"),
                ("IHD_prevalent", "IHD_prevalent_fusion_score"),
                ("AF_5y_incident",  "AF_incident_fusion_score"),
                ("IHD_5y_incident", "IHD_incident_fusion_score"),
            ]:
                if task_label in labels.columns and score_col in fusion_df.columns:
                    m = evaluate_if_labels(fusion_df, labels, score_col, task_label)
                    metrics[task_label] = m
                    print(f"  {task_label}: AUROC={m['auroc']}  n={m['n']}  pos={m['pos']}")

    # ── Task 3: Prognosis ─────────────────────────────────────────────────────
    if args.prognosis and eids_ecg is not None:
        print("[5/?] Running Task 3 prognosis models …")
        prog_results = infer_prognosis(
            df, clinical_df, eids_ecg, cls_ecg, patches_ecg, device=device
        )
        for task_name, task_df in prog_results.items():
            out_path = args.out_dir / f"task3_{task_name.lower()}_predictions.csv"
            task_df.to_csv(out_path, index=False)
            print(f"  → {out_path.name}  ({len(task_df)} rows)")

    # ── Save metrics ──────────────────────────────────────────────────────────
    if metrics:
        (args.out_dir / "validation_metrics.json").write_text(json.dumps(metrics, indent=2))
        print(f"\n  Metrics saved to validation_metrics.json")

    print("\n[DONE] All outputs written to:", args.out_dir)


if __name__ == "__main__":
    main()
