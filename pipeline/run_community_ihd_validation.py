#!/usr/bin/env python3
"""Task 1 IHD Prevalent – external validation on three community cohorts.

Usage:
    conda run -n ecdd python pipeline/run_community_ihd_validation.py [--device cuda]

Outputs in community_data_clean/validation_results/:
    predictions.csv   – per-subject scores + label
    metrics.json      – overall + per-community AUROC/AUPRC/Sens@Spec
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]          # Peng_Thesis/
ECG_ROOT = ROOT / "ecg-image-modeling"
DATA_DIR = ROOT / "community_data_clean"
OUT_DIR  = DATA_DIR / "validation_results"
PULSE_PATH = Path("__FACT_ROOT__/external_data/model_cache/PULSE-7B")

MODEL_BASE  = ECG_ROOT / "outputs" / "models"
CLIN_DIR    = MODEL_BASE / "clinical_setmae_multitask_allukb_mae_rawfeatures_no_label_impute"
ECG_CKPT    = MODEL_BASE / "ecg_patch_head_pulse_patch_cnn2_c256_lr1e4_pos20_lowq" / "best.pt"

IHD_ALPHA   = 0.60   # val-selected rank-blend weight for ECG


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def rank_norm(s: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    return rankdata(s, method="average") / len(s)


def rank_blend(s_clin: np.ndarray, s_ecg: np.ndarray, alpha: float) -> np.ndarray:
    return (1 - alpha) * rank_norm(s_clin) + alpha * rank_norm(s_ecg)


def sens_at_spec(y_true, y_score, target_spec: float = 0.90) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    spec = 1 - fpr
    idx = np.searchsorted(spec[::-1], target_spec, side="left")
    return float(tpr[::-1][min(idx, len(tpr) - 1)])


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray, label: str) -> dict:
    pos = y_true.sum()
    neg = len(y_true) - pos
    auroc = float(roc_auc_score(y_true, y_score)) if pos > 0 and neg > 0 else float("nan")
    auprc = float(average_precision_score(y_true, y_score)) if pos > 0 else float("nan")
    s90   = sens_at_spec(y_true, y_score) if pos > 0 and neg > 0 else float("nan")
    print(f"  {label:30s}  N={len(y_true):5d}  pos={int(pos):4d}  AUROC={auroc:.4f}  AUPRC={auprc:.4f}  Sens@Sp90={s90:.4f}")
    return {"n": int(len(y_true)), "n_pos": int(pos), "auroc": auroc, "auprc": auprc, "sens_at_spec90": s90}


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Clinical inference  (Set-MAE, 23/136 features available)
# ─────────────────────────────────────────────────────────────────────────────

def run_clinical(manifest: pd.DataFrame, device: str) -> pd.DataFrame:
    print("\n[1/3] Clinical model inference …")
    sys.path.insert(0, str(ECG_ROOT))
    from ecdd.clinical_setmae import ClinicalPreprocessor, ClinicalArrayDataset, ClinicalMultiTaskModel

    prep = ClinicalPreprocessor.load(CLIN_DIR / "preprocessor.json")

    ckpt = torch.load(CLIN_DIR / "multitask_best.pt", map_location=device, weights_only=False)

    # Rebuild model from checkpoint  (n_features=136, d_model=128, n_heads=4, n_layers=3)
    from ecdd.clinical_setmae import MissingAwareFeatureEncoder, ClinicalMultiTaskModel
    encoder = MissingAwareFeatureEncoder(n_features=136, d_model=128, n_heads=4, n_layers=3)
    model = ClinicalMultiTaskModel(encoder, n_diseases=2, n_onset_bins=5)
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    # Load community clinical features CSV
    clin_csv = DATA_DIR / "clinical_features.csv"
    clin_df  = pd.read_csv(clin_csv).drop_duplicates(subset=["ecg_id"])
    # merge with manifest to get ordering (preserve manifest row order)
    df = manifest[["ecg_id"]].merge(clin_df, on="ecg_id", how="left").drop_duplicates(subset=["ecg_id"])

    # Transform: prep knows 136 UKB features; community has 23 matching ones → rest NaN
    # Rename 'bmi' → already matches; diabetes/hypertension won't match (→ NaN = OK)
    values, observed = prep.transform(df)

    print(f"  Feature coverage: {observed.mean():.1%} of tokens observed on average")

    dataset = ClinicalArrayDataset(values, observed)
    loader  = torch.utils.data.DataLoader(dataset, batch_size=512, shuffle=False)

    # IHD is index 1 in diseases=['AF', 'IHD']
    ihd_logits: list[np.ndarray] = []
    with torch.no_grad():
        for vals_b, obs_b in loader:
            out = model(vals_b.to(device), obs_b.to(device))
            # out["prevalent_logits"] shape: (B, 2) → [:, 0]=AF, [:, 1]=IHD
            ihd_logits.append(out["prevalent_logits"][:, 1].cpu().numpy())

    clin_scores = np.concatenate(ihd_logits)
    return pd.DataFrame({"ecg_id": df["ecg_id"].values, "clinical_logit": clin_scores})


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: ECG inference  (PULSE → patch embeddings → CNN2 head)
# ─────────────────────────────────────────────────────────────────────────────

def run_ecg(manifest: pd.DataFrame, device: str) -> pd.DataFrame:
    print("\n[2/3] ECG model inference (PULSE + CNN2 head) …")
    sys.path.insert(0, str(ECG_ROOT))
    from ecdd.pulse_encoder import load_pulse_vision_tower
    from ecdd.patch_heads import PulsePatchCNNMultiTaskHead
    from transformers import CLIPImageProcessor

    # Load PULSE vision tower
    print("  Loading PULSE vision tower …")
    vit = load_pulse_vision_tower(PULSE_PATH, device=device)
    vit.eval()
    processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14-336")

    # Load CNN2 multitask head
    ckpt = torch.load(ECG_CKPT, map_location=device, weights_only=False)
    head = PulsePatchCNNMultiTaskHead(
        cnn_channels=ckpt["cnn_channels"],
        n_conv_layers=ckpt.get("conv_layers", 6),
        mlp_hidden=ckpt.get("mlp_hidden", 256),
        dropout=ckpt.get("dropout", 0.15),
        n_diseases=len(ckpt["diseases"]),
        n_onset_bins=len(ckpt.get("onset_bins", [0,1,3,5,10,999])) - 1,
        use_cls=ckpt.get("use_cls", True),
    ).to(device)
    head.load_state_dict(ckpt["model"])
    head.eval()
    diseases = ckpt["diseases"]
    ihd_idx = diseases.index("IHD")

    ecg_ids   = manifest["ecg_id"].values
    png_paths = manifest["ecg_png_path"].values
    has_ecg   = manifest["has_ecg_final"].values.astype(bool)

    results: list[dict] = []
    batch_size = 32   # 576×1024 patches, ~60MB per batch on GPU

    valid_idx = np.where(has_ecg)[0]
    print(f"  Processing {len(valid_idx)} / {len(ecg_ids)} subjects with ECG images …")

    with torch.no_grad():
        for start in range(0, len(valid_idx), batch_size):
            idxs = valid_idx[start:start + batch_size]
            imgs = []
            ok_idx = []
            for i in idxs:
                p = Path(png_paths[i])
                if p.exists():
                    try:
                        imgs.append(Image.open(p).convert("RGB"))
                        ok_idx.append(i)
                    except Exception:
                        pass

            if not imgs:
                continue

            inputs = processor(images=imgs, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device)

            out   = vit(pixel_values=pixel_values)
            hidden = out.last_hidden_state   # (B, 577, 1024)
            cls_t  = hidden[:, 0, :]          # (B, 1024)
            patch_t = hidden[:, 1:, :]        # (B, 576, 1024)

            head_out = head(cls_t, patch_t)
            # "prevalent_logits" shape: (B, 2) → [:, 0]=AF, [:, 1]=IHD
            ihd_logits_b = head_out["prevalent_logits"][:, 1].cpu().numpy()

            for j, idx in enumerate(ok_idx):
                results.append({"ecg_id": ecg_ids[idx], "ecg_logit": float(ihd_logits_b[j])})

            if (start // batch_size) % 50 == 0:
                print(f"  {start + batch_size}/{len(valid_idx)} done")

    ecg_df = pd.DataFrame(results)
    print(f"  ECG inference complete: {len(ecg_df)} subjects")
    return ecg_df


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Fusion + metrics
# ─────────────────────────────────────────────────────────────────────────────

def run_fusion_and_metrics(manifest: pd.DataFrame,
                           clin_df: pd.DataFrame,
                           ecg_df: pd.DataFrame) -> None:
    print("\n[3/3] Fusion and metrics …")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Merge everything (include task column for filtering)
    df = manifest[["ecg_id", "ihd_label", "community", "task"]].copy()
    df = df.merge(clin_df, on="ecg_id", how="left")
    df = df.merge(ecg_df,  on="ecg_id", how="left")

    # Scores: sigmoid of logits
    df["clinical_score"] = 1 / (1 + np.exp(-df["clinical_logit"].fillna(0)))
    df["ecg_score"]      = 1 / (1 + np.exp(-df["ecg_logit"].fillna(0)))

    # Fusion: rank blend on subjects with both scores
    has_both = df["clinical_logit"].notna() & df["ecg_logit"].notna()
    df["fusion_score"] = np.nan
    if has_both.sum() > 0:
        sub = df[has_both]
        df.loc[has_both, "fusion_score"] = rank_blend(
            sub["clinical_score"].values,
            sub["ecg_score"].values,
            alpha=IHD_ALPHA,
        )

    df.to_csv(OUT_DIR / "predictions.csv", index=False)
    print(f"  Saved predictions → {OUT_DIR / 'predictions.csv'}")

    # Split into community screening (XHG+XJH) vs hospital (SJ)
    prev_mask = df["task"] == "prevalent"
    hosp_mask = df["task"] == "hospital_ihd_vs_other"
    print(f"  Community screening (XHG+XJH): {prev_mask.sum()}  IHD+={df.loc[prev_mask,'ihd_label'].sum()}")
    print(f"  Hospital cohort (SJ):           {hosp_mask.sum()}  IHD+={df.loc[hosp_mask,'ihd_label'].sum()}")

    metrics: dict = {"ihd_prevalent_external_validation": {}, "shangjin_hospital_reference": {}}
    mv   = metrics["ihd_prevalent_external_validation"]
    mv_sj = metrics["shangjin_hospital_reference"]

    y_prev = df.loc[prev_mask, "ihd_label"].values.astype(int)
    y_hosp = df.loc[hosp_mask, "ihd_label"].values.astype(int)

    def eval_subset(sub_df, section_dict, label_prefix):
        y_sub = sub_df["ihd_label"].values.astype(int)
        for model_name, score_col in [
            ("clinical", "clinical_score"),
            ("ecg_cnn2", "ecg_score"),
            ("fusion",   "fusion_score"),
        ]:
            mask = sub_df[score_col].notna().values
            if mask.sum() == 0:
                continue
            section_dict[model_name] = compute_metrics(
                y_sub[mask], sub_df[score_col].values[mask],
                f"{label_prefix}/{model_name}"
            )

    print("\n  ── Community screening overall (XHG+XJH) ──")
    eval_subset(df[prev_mask], mv, "overall")

    print("\n  ── Per community (screening) ──")
    for comm in ["xihanggang", "xiaojiahe"]:
        cmask = (df["community"] == comm) & prev_mask
        mv[comm] = {}
        eval_subset(df[cmask], mv[comm], comm)

    print("\n  ── SJ hospital cohort (reference only, different task) ──")
    eval_subset(df[hosp_mask], mv_sj, "shangjin_hospital")

    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\n  Saved metrics    → {OUT_DIR / 'metrics.json'}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-ecg",      action="store_true", help="Skip ECG inference (reuse saved)")
    parser.add_argument("--skip-clinical", action="store_true", help="Skip clinical inference (reuse saved)")
    args = parser.parse_args()

    print(f"Device: {args.device}")
    manifest = pd.read_csv(DATA_DIR / "cohort_manifest.csv")
    print(f"Community cohort: {len(manifest)} subjects, {manifest['ihd_label'].sum()} IHD positive")

    # ── Clinical ──
    clin_cache = OUT_DIR / "clinical_scores.csv"
    if args.skip_clinical and clin_cache.exists():
        clin_df = pd.read_csv(clin_cache)
        print(f"[1/3] Loaded clinical scores from cache ({len(clin_df)})")
    else:
        clin_df = run_clinical(manifest, args.device)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        clin_df.to_csv(clin_cache, index=False)

    # ── ECG ──
    ecg_cache = OUT_DIR / "ecg_scores.csv"
    if args.skip_ecg and ecg_cache.exists():
        ecg_df = pd.read_csv(ecg_cache)
        print(f"[2/3] Loaded ECG scores from cache ({len(ecg_df)})")
    else:
        ecg_df = run_ecg(manifest, args.device)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        ecg_df.to_csv(ecg_cache, index=False)

    # ── Fusion + Metrics ──
    run_fusion_and_metrics(manifest, clin_df, ecg_df)


if __name__ == "__main__":
    main()
