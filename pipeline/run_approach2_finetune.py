#!/usr/bin/env python3
"""Approach 2: Fine-tune UKB best models on community data (XHG) → test on XJH+SJ.

Split:
  Fine-tune train/val: XHG (西航港) 80/20 stratified
  Test:                XJH (肖家河) + SJ (上锦)

Step A: Extract PULSE patch embeddings for all community images → cache .npy
Step B: Fine-tune Set-MAE clinical head (frozen encoder) on XHG clinical features
Step C: Fine-tune CNN2 ECG head (frozen PULSE) on XHG patch embeddings
Step D: Evaluate fine-tuned models on XJH+SJ; compare with baseline

Usage:
  conda run -n ecdd python pipeline/run_approach2_finetune.py [--device cuda]
  conda run -n ecdd python pipeline/run_approach2_finetune.py --skip-extract  # if embeddings cached
"""
from __future__ import annotations

import argparse, json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

ROOT      = Path(__file__).resolve().parents[1]
ECG_ROOT  = ROOT / "ecg-image-modeling"
DATA_DIR  = ROOT / "community_data_clean"
OUT_DIR   = DATA_DIR / "validation_results"
CACHE_DIR = DATA_DIR / "pulse_embeddings"

PULSE_PATH = Path("__FACT_ROOT__/external_data/model_cache/PULSE-7B")
CLIN_DIR   = ECG_ROOT / "outputs/models/clinical_setmae_multitask_allukb_mae_rawfeatures_no_label_impute"
ECG_CKPT   = ECG_ROOT / "outputs/models/ecg_patch_head_pulse_patch_cnn2_c256_lr1e4_pos20_lowq/best.pt"

FEATURES_22 = [
    "sex", "age", "bmi", "sbp", "dbp",
    "hb", "leukocyte", "plateletcount",
    "hdl", "ldl", "totalcholesterol", "triglycerides",
    "albumin", "creatinine", "alanine_aminotransferase", "ast",
    "totalbilirubin", "conjugatedbilirubin", "glu", "bloodurea",
    "drinking", "smoking",
]

# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def sens_at_spec(y_true, y_score, target_spec=0.90):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    spec = 1 - fpr
    idx = np.searchsorted(spec[::-1], target_spec, side="left")
    return float(tpr[::-1][min(idx, len(tpr) - 1)])


def compute_metrics(y_true, y_score, label):
    pos = int(y_true.sum())
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return {"n": len(y_true), "n_pos": pos, "auroc": float("nan")}
    auroc = float(roc_auc_score(y_true, y_score))
    auprc = float(average_precision_score(y_true, y_score))
    s90   = sens_at_spec(y_true, y_score)
    print(f"  {label:40s}  N={len(y_true):5d}  pos={pos:4d}  AUROC={auroc:.4f}  AUPRC={auprc:.4f}  Sens@Sp90={s90:.4f}")
    return {"n": len(y_true), "n_pos": pos, "auroc": auroc, "auprc": auprc, "sens_at_spec90": s90}


# ─────────────────────────────────────────────────────────────────────────────
# Step A: Extract PULSE patch embeddings
# ─────────────────────────────────────────────────────────────────────────────

def extract_pulse_embeddings(manifest: pd.DataFrame, device: str) -> None:
    """Extract and cache PULSE (cls, patches) for all community ECG images."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "embeddings.npz"
    if cache_file.exists():
        print(f"[A] PULSE embeddings cache exists: {cache_file}")
        return

    sys.path.insert(0, str(ECG_ROOT))
    from ecdd.pulse_encoder import load_pulse_vision_tower
    from transformers import CLIPImageProcessor
    from PIL import Image

    print("[A] Loading PULSE vision tower …")
    vit = load_pulse_vision_tower(PULSE_PATH, device=device)
    vit.eval()
    processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14-336")

    has_ecg = manifest["has_ecg_final"].values.astype(bool)
    ecg_ids = manifest["ecg_id"].values
    png_paths = manifest["ecg_png_path"].values

    all_ecg_ids, all_cls, all_patches = [], [], []
    batch_size = 32

    valid_idx = np.where(has_ecg)[0]
    print(f"[A] Extracting embeddings for {len(valid_idx)} images …")

    with torch.no_grad():
        for start in range(0, len(valid_idx), batch_size):
            idxs = valid_idx[start:start + batch_size]
            imgs, ok_ids = [], []
            for i in idxs:
                p = Path(png_paths[i])
                if p.exists():
                    try:
                        imgs.append(Image.open(p).convert("RGB"))
                        ok_ids.append(ecg_ids[i])
                    except Exception:
                        pass
            if not imgs:
                continue

            inputs = processor(images=imgs, return_tensors="pt")
            pv = inputs["pixel_values"].to(device)
            hidden = vit(pixel_values=pv).last_hidden_state  # (B, 577, 1024)
            all_cls.extend(hidden[:, 0, :].cpu().numpy())
            all_patches.extend(hidden[:, 1:, :].cpu().numpy())
            all_ecg_ids.extend(ok_ids)

            if (start // batch_size) % 50 == 0:
                print(f"  {start + batch_size}/{len(valid_idx)} done")

    np.savez_compressed(
        cache_file,
        ecg_ids=np.array(all_ecg_ids),
        cls=np.array(all_cls, dtype=np.float16),          # (N, 1024)
        patches=np.array(all_patches, dtype=np.float16),  # (N, 576, 1024)
    )
    print(f"[A] Saved embeddings: {len(all_ecg_ids)} subjects → {cache_file}")


# ─────────────────────────────────────────────────────────────────────────────
# Step B: Fine-tune clinical head on XHG
# ─────────────────────────────────────────────────────────────────────────────

def finetune_clinical(manifest: pd.DataFrame, device: str) -> pd.DataFrame:
    """Freeze Set-MAE encoder; fine-tune shared + prevalent_head on XHG."""
    print("\n[B] Fine-tuning clinical head on XHG …")
    sys.path.insert(0, str(ECG_ROOT))
    from ecdd.clinical_setmae import (
        ClinicalPreprocessor, MissingAwareFeatureEncoder,
        ClinicalMultiTaskModel, ClinicalArrayDataset,
    )

    prep = ClinicalPreprocessor.load(CLIN_DIR / "preprocessor.json")
    ckpt = torch.load(CLIN_DIR / "multitask_best.pt", map_location=device, weights_only=False)
    encoder = MissingAwareFeatureEncoder(n_features=136, d_model=128, n_heads=4, n_layers=3)
    model = ClinicalMultiTaskModel(encoder, n_diseases=2, n_onset_bins=5)
    model.load_state_dict(ckpt["model"])
    model = model.to(device)

    # Freeze encoder; only train shared MLP + prevalent_head
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    for p in model.incident_head.parameters():
        p.requires_grad_(False)
    for p in model.onset_head.parameters():
        p.requires_grad_(False)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params: {trainable:,}")

    # Load community clinical features
    clin_df = pd.read_csv(DATA_DIR / "clinical_features.csv").drop_duplicates("ecg_id")
    df = manifest[["ecg_id", "ihd_label", "community"]].merge(clin_df, on="ecg_id", how="left")

    # --- Split ---
    xhg = df[df["community"] == "xihanggang"].reset_index(drop=True)
    test_df = df[df["community"].isin(["xiaojiahe", "shangjin"])].reset_index(drop=True)

    xhg_train, xhg_val = train_test_split(
        xhg, test_size=0.20, random_state=42,
        stratify=xhg["ihd_label"].clip(0, 1),
    )
    print(f"  XHG train={len(xhg_train)} (pos={xhg_train['ihd_label'].sum()})")
    print(f"  XHG val  ={len(xhg_val)} (pos={xhg_val['ihd_label'].sum()})")
    print(f"  Test     ={len(test_df)} (pos={test_df['ihd_label'].sum()})")

    def make_dataset(sub_df):
        vals, obs = prep.transform(sub_df)
        labels = sub_df["ihd_label"].values.astype(np.float32).reshape(-1, 1)
        return ClinicalArrayDataset(vals, obs, labels)

    train_ds = make_dataset(xhg_train)
    val_ds   = make_dataset(xhg_val)

    n_pos = int(xhg_train["ihd_label"].sum())
    n_neg = len(xhg_train) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(device)

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader   = torch.utils.data.DataLoader(val_ds,   batch_size=256, shuffle=False)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_auc, best_state = 0.0, None
    for epoch in range(30):
        model.train()
        for vals_b, obs_b, lbl_b in train_loader:
            vals_b, obs_b, lbl_b = vals_b.to(device), obs_b.to(device), lbl_b.to(device)
            out = model(vals_b, obs_b)
            loss = criterion(out["prevalent_logits"][:, [1]], lbl_b)  # IHD only
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        # Val AUC
        model.eval()
        logits_list, labels_list = [], []
        with torch.no_grad():
            for vals_b, obs_b, lbl_b in val_loader:
                out = model(vals_b.to(device), obs_b.to(device))
                logits_list.append(out["prevalent_logits"][:, 1].cpu().numpy())
                labels_list.append(lbl_b[:, 0].numpy())
        val_logits = np.concatenate(logits_list)
        val_labels = np.concatenate(labels_list)
        val_auc = roc_auc_score(val_labels, val_logits) if val_labels.sum() > 0 else 0.0
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}  val AUROC={val_auc:.4f}  best={best_val_auc:.4f}")

    # Restore best
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    # Inference on all communities for comparison
    all_df = df.copy()
    vals_all, obs_all = prep.transform(all_df)
    all_ds = ClinicalArrayDataset(vals_all, obs_all)
    all_loader = torch.utils.data.DataLoader(all_ds, batch_size=512, shuffle=False)
    scores_list = []
    with torch.no_grad():
        for vals_b, obs_b in all_loader:
            out = model(vals_b.to(device), obs_b.to(device))
            scores_list.append(out["prevalent_logits"][:, 1].cpu().numpy())
    all_df["clin_ft_logit"] = np.concatenate(scores_list)
    return all_df[["ecg_id", "ihd_label", "community", "clin_ft_logit"]]


# ─────────────────────────────────────────────────────────────────────────────
# Step C: Fine-tune ECG CNN2 head on XHG
# ─────────────────────────────────────────────────────────────────────────────

def finetune_ecg(manifest: pd.DataFrame, device: str) -> pd.DataFrame:
    """Freeze PULSE; fine-tune CNN2 head on XHG PULSE patch embeddings."""
    print("\n[C] Fine-tuning ECG CNN2 head on XHG …")
    sys.path.insert(0, str(ECG_ROOT))
    from ecdd.patch_heads import PulsePatchCNNMultiTaskHead

    cache_file = CACHE_DIR / "embeddings.npz"
    data = np.load(cache_file, allow_pickle=False)
    emb_ids  = data["ecg_ids"].astype(str)
    emb_cls  = data["cls"].astype(np.float32)     # (N, 1024)
    emb_pat  = data["patches"].astype(np.float32) # (N, 576, 1024)
    id2idx   = {eid: i for i, eid in enumerate(emb_ids)}

    # Load pretrained CNN2 head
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

    # Freeze all except prevalent_head + shared (last MLP)
    for name, p in head.named_parameters():
        if any(k in name for k in ("prevalent_head", "shared")):
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
    trainable = sum(p.numel() for p in head.parameters() if p.requires_grad)
    print(f"  Trainable params: {trainable:,}")

    # Build per-community embedding indices
    df_all = manifest[["ecg_id", "ihd_label", "community"]].copy()
    df_all["has_emb"] = df_all["ecg_id"].isin(id2idx)

    xhg = df_all[df_all["community"] == "xihanggang"]
    test_df = df_all[df_all["community"].isin(["xiaojiahe", "shangjin"])]

    xhg_train, xhg_val = train_test_split(
        xhg, test_size=0.20, random_state=42,
        stratify=xhg["ihd_label"].clip(0, 1),
    )

    def to_tensors(sub_df):
        ids   = sub_df["ecg_id"].values
        lbls  = sub_df["ihd_label"].values.astype(np.float32)
        idxs  = [id2idx.get(eid, -1) for eid in ids]
        valid = [i for i, x in enumerate(idxs) if x >= 0]
        if not valid:
            return None, None, None
        v_idxs = [idxs[i] for i in valid]
        cls_t   = torch.from_numpy(emb_cls[v_idxs]).float()
        patch_t = torch.from_numpy(emb_pat[v_idxs]).float()
        lbl_t   = torch.from_numpy(lbls[valid]).float()
        return cls_t, patch_t, lbl_t

    tr_cls, tr_pat, tr_lbl = to_tensors(xhg_train)
    va_cls, va_pat, va_lbl = to_tensors(xhg_val)
    print(f"  XHG train={len(tr_lbl)} (pos={int(tr_lbl.sum())})")
    print(f"  XHG val  ={len(va_lbl)} (pos={int(va_lbl.sum())})")

    n_pos = int(tr_lbl.sum())
    n_neg = len(tr_lbl) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, head.parameters()),
        lr=1e-4, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

    batch_size = 64
    N_train = len(tr_lbl)
    best_val_auc, best_state = 0.0, None

    for epoch in range(30):
        head.train()
        perm = torch.randperm(N_train)
        for start in range(0, N_train, batch_size):
            idx = perm[start:start + batch_size]
            cls_b   = tr_cls[idx].to(device)
            patch_b = tr_pat[idx].to(device)
            lbl_b   = tr_lbl[idx].to(device)
            out = head(cls_b, patch_b)
            loss = criterion(out["prevalent_logits"][:, 1], lbl_b)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        # Val AUC (full val set in chunks)
        head.eval()
        val_logits_list = []
        with torch.no_grad():
            for start in range(0, len(va_lbl), 256):
                cls_b   = va_cls[start:start+256].to(device)
                patch_b = va_pat[start:start+256].to(device)
                out = head(cls_b, patch_b)
                val_logits_list.append(out["prevalent_logits"][:, 1].cpu().numpy())
        val_logits = np.concatenate(val_logits_list)
        val_auc = roc_auc_score(va_lbl.numpy(), val_logits) if va_lbl.sum() > 0 else 0.0
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}  val AUROC={val_auc:.4f}  best={best_val_auc:.4f}")

    head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    head.eval()

    # Inference on all subjects with embeddings
    results = []
    for eid in df_all["ecg_id"].values:
        idx = id2idx.get(eid, -1)
        if idx >= 0:
            results.append((eid, int(idx)))
    if not results:
        return df_all

    batch_eids = [r[0] for r in results]
    batch_idxs = [r[1] for r in results]
    all_logits = []
    with torch.no_grad():
        for start in range(0, len(batch_idxs), 256):
            c = torch.from_numpy(emb_cls[batch_idxs[start:start+256]]).float().to(device)
            p = torch.from_numpy(emb_pat[batch_idxs[start:start+256]]).float().to(device)
            out = head(c, p)
            all_logits.append(out["prevalent_logits"][:, 1].cpu().numpy())

    score_df = pd.DataFrame({"ecg_id": batch_eids, "ecg_ft_logit": np.concatenate(all_logits)})
    result_df = df_all.merge(score_df, on="ecg_id", how="left")
    return result_df[["ecg_id", "ihd_label", "community", "ecg_ft_logit"]]


# ─────────────────────────────────────────────────────────────────────────────
# Step D: Evaluate and compare
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_all(manifest: pd.DataFrame,
                 clin_ft_df: pd.DataFrame,
                 ecg_ft_df:  pd.DataFrame,
                 baseline_preds: pd.DataFrame) -> None:
    print("\n[D] Evaluation on XJH + SJ (held-out test) …")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = manifest[["ecg_id", "ihd_label", "community"]].copy()
    df = df.merge(clin_ft_df[["ecg_id", "clin_ft_logit"]], on="ecg_id", how="left")
    df = df.merge(ecg_ft_df[["ecg_id", "ecg_ft_logit"]],  on="ecg_id", how="left")
    df = df.merge(baseline_preds[["ecg_id", "clinical_score", "ecg_score", "fusion_score"]],
                  on="ecg_id", how="left")

    df.to_csv(OUT_DIR / "approach2_ft_predictions.csv", index=False)

    test_mask = df["community"].isin(["xiaojiahe", "shangjin"])
    test_df = df[test_mask]

    metrics = {}
    print("\n── Test (XJH + SJ) ──")
    for score_col, label in [
        ("clinical_score",  "baseline_clinical"),
        ("ecg_score",       "baseline_ecg"),
        ("fusion_score",    "baseline_fusion"),
        ("clin_ft_logit",   "approach2_clinical_ft"),
        ("ecg_ft_logit",    "approach2_ecg_ft"),
    ]:
        mask = test_df[score_col].notna()
        if mask.sum() == 0:
            continue
        m = compute_metrics(
            test_df["ihd_label"].values[mask],
            test_df[score_col].values[mask],
            label,
        )
        metrics[label] = m

    print("\n── All community (for reference) ──")
    for score_col, label in [
        ("clin_ft_logit",  "approach2_clinical_ft (all)"),
        ("ecg_ft_logit",   "approach2_ecg_ft (all)"),
    ]:
        mask = df[score_col].notna()
        if mask.sum() == 0:
            continue
        compute_metrics(df["ihd_label"].values[mask], df[score_col].values[mask], label)

    (OUT_DIR / "approach2_ft_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved → {OUT_DIR}/approach2_ft_metrics.json")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",       default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()
    print(f"Device: {args.device}")

    manifest = pd.read_csv(DATA_DIR / "cohort_manifest.csv")
    baseline = pd.read_csv(OUT_DIR / "predictions.csv")

    if not args.skip_extract:
        extract_pulse_embeddings(manifest, args.device)
    else:
        print(f"[A] Skipping PULSE extraction (--skip-extract)")

    clin_ft_df = finetune_clinical(manifest, args.device)
    ecg_ft_df  = finetune_ecg(manifest, args.device)
    evaluate_all(manifest, clin_ft_df, ecg_ft_df, baseline)


if __name__ == "__main__":
    main()
