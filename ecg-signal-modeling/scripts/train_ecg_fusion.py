#!/usr/bin/env python3
"""
ECG intra-modal fusion (single task per call).

Three pre-extracted branches, all encoders frozen:
  • 12-lead ECGFounder global      [N, 1024]     → Linear → d_proj
  • 12×1-lead ECGFounder per-lead  [N, 12, 1024] → lead-attn → Linear → d_proj
  • Handcrafted ECG features       [N, 385]       → BN+Linear → d_hc

concat → LayerNorm → Linear → GELU → Dropout → Linear(1)

Ablations via --no-hc / --no-1lead.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]

TASKS = {
    "af_prevalent":  {"split_col": "split",            "label": "AF",           "mask": None},
    "ihd_prevalent": {"split_col": "split",            "label": "IHD",          "mask": None},
    "af_5y":         {"split_col": "split",            "label": "AF_5y",        "mask": "eligible_AF_5y"},
    "ihd_5y":        {"split_col": "split",            "label": "IHD_5y",       "mask": "eligible_IHD_5y"},
    "af_hf":         {"split_col": "af_hf_split",      "label": "AF_HF_5y",     "mask": "eligible_AF_HF_5y"},
    "ihd_death":     {"split_col": "ihd_death_split",  "label": "IHD_death_5y", "mask": "eligible_IHD_death_5y"},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task",        required=True, choices=sorted(TASKS))
    p.add_argument("--manifest",    default="ecg-signal-modeling/outputs/manifests/ukb_signal_tasks.csv")
    p.add_argument("--feat12",      default="ecg-signal-modeling/outputs/features/ecgfounder_12lead_ukb_signal_tasks.npz")
    p.add_argument("--feat1l",      default="ecg-signal-modeling/outputs/features/ecgfounder_1lead_by12_ukb_signal_tasks.npz")
    p.add_argument("--hc-feats",    default="ecg-signal-modeling/outputs/features/ukb/handcrafted_curated.csv")
    p.add_argument("--no-hc",       action="store_true", help="Ablation: skip handcrafted branch")
    p.add_argument("--no-1lead",    action="store_true", help="Ablation: skip 12×1-lead branch")
    p.add_argument("--d-proj",      type=int,   default=256)
    p.add_argument("--d-hc",        type=int,   default=128)
    p.add_argument("--dropout",     type=float, default=0.3)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--weight-decay",type=float, default=1e-4)
    p.add_argument("--batch-size",  type=int,   default=512)
    p.add_argument("--epochs",      type=int,   default=80)
    p.add_argument("--patience",    type=int,   default=12)
    p.add_argument("--pos-frac",    type=float, default=0.25)
    p.add_argument("--device",      default="auto")
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--bootstrap",   type=int,   default=1000)
    p.add_argument("--out-dir",     default="ecg-signal-modeling/outputs/fusion")
    return p.parse_args()


# ── utils ────────────────────────────────────────────────────────────────────

def device_from_arg(s: str) -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if s == "auto" else torch.device(s)


def safe_auc(y, p, kind="roc") -> float:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p) if kind == "roc" else average_precision_score(y, p))


def bootstrap_ci(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    scores = [
        safe_auc(y[idx := rng.integers(0, len(y), len(y))], p[idx])
        for _ in range(n)
        if len(np.unique(y[rng.integers(0, len(y), len(y))])) >= 2
    ]
    # cleaner: regenerate properly
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) >= 2:
            scores.append(safe_auc(y[idx], p[idx]))
    scores = np.array(scores) if scores else np.array([float("nan")])
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


# ── dataset ──────────────────────────────────────────────────────────────────

class FusionDataset(Dataset):
    def __init__(self, gf, lf, hf, labels, masks):
        self.gf = gf.astype(np.float32)
        self.lf = lf.astype(np.float32) if lf is not None else None
        self.hf = hf.astype(np.float32) if hf is not None else None
        self.y  = labels.astype(np.float32)
        self.m  = masks.astype(np.float32)

    def __len__(self): return len(self.y)

    def __getitem__(self, i):
        g = torch.as_tensor(self.gf[i])
        l = torch.as_tensor(self.lf[i]) if self.lf is not None else torch.empty(0)
        h = torch.as_tensor(self.hf[i]) if self.hf is not None else torch.empty(0)
        return g, l, h, torch.as_tensor(self.y[i]), torch.as_tensor(self.m[i])


def make_loader(ds: FusionDataset, batch_size: int, train: bool, pos_frac: float) -> DataLoader:
    if not train:
        return DataLoader(ds, batch_size=batch_size, shuffle=False)
    any_pos = (ds.y == 1) & (ds.m == 1)
    n_pos, n_neg = int(any_pos.sum()), int((~any_pos).sum())
    if n_pos == 0 or n_neg == 0:
        return DataLoader(ds, batch_size=batch_size, shuffle=True)
    w_pos = (pos_frac / (1.0 - pos_frac)) * (n_neg / n_pos)
    weights = np.where(any_pos, float(w_pos), 1.0).astype(np.float32)
    sampler = WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)
    return DataLoader(ds, batch_size=batch_size, sampler=sampler)


# ── model ────────────────────────────────────────────────────────────────────

class FusionHead(nn.Module):
    def __init__(self, use_lead: bool, use_hc: bool,
                 d_global=1024, d_lead=1024, n_hc=385,
                 d_proj=256, d_hc=128, dropout=0.3):
        super().__init__()
        self.use_lead = use_lead
        self.use_hc   = use_hc

        self.global_proj = nn.Sequential(nn.Linear(d_global, d_proj), nn.GELU())

        if use_lead:
            self.lead_attn_w = nn.Sequential(nn.Linear(d_lead, 128), nn.Tanh(), nn.Linear(128, 1))
            self.lead_proj   = nn.Sequential(nn.Linear(d_lead, d_proj), nn.GELU())

        if use_hc:
            self.hc_proj = nn.Sequential(
                nn.BatchNorm1d(n_hc), nn.Linear(n_hc, d_hc), nn.GELU(), nn.Dropout(0.2)
            )

        in_dim = d_proj + (d_proj if use_lead else 0) + (d_hc if use_hc else 0)
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_proj), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_proj, 1),
        )

    def forward(self, g, l=None, h=None):
        parts = [self.global_proj(g)]
        if self.use_lead and l is not None and l.numel() > 0:
            w = torch.softmax(self.lead_attn_w(l).squeeze(-1), dim=1)  # [B, 12]
            parts.append(self.lead_proj(torch.einsum("bl,bld->bd", w, l)))
        if self.use_hc and h is not None and h.numel() > 0:
            parts.append(self.hc_proj(h))
        return self.head(torch.cat(parts, dim=1)).squeeze(1)


# ── evaluation ───────────────────────────────────────────────────────────────

@torch.no_grad()
def run_eval(model, loader, device):
    model.eval()
    ys, ms, ps = [], [], []
    for g, l, h, y, m in tqdm(loader, desc="eval", leave=False):
        logits = model(
            g.to(device),
            l.to(device) if l.numel() > 0 else None,
            h.to(device) if h.numel() > 0 else None,
        )
        ps.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y.numpy())
        ms.append(m.numpy())
    return np.concatenate(ys), np.concatenate(ms), np.concatenate(ps)


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = device_from_arg(args.device)
    spec = TASKS[args.task]

    # ── load manifest ────────────────────────────────────────────────────────
    manifest = pd.read_csv(ROOT / args.manifest)

    # ── load 12-lead ECGFounder global features ──────────────────────────────
    c12 = np.load(ROOT / args.feat12)
    eids12 = c12["eids"].astype(int)
    gf_all = c12["features"]          # [N, 1024] float16
    eid_to_12 = {int(e): i for i, e in enumerate(eids12)}

    # ── load 12×1-lead per-lead features ─────────────────────────────────────
    use_lead = not args.no_1lead
    if use_lead:
        c1l = np.load(ROOT / args.feat1l)
        eids1l = c1l["eids"].astype(int)
        lf_all = c1l["lead_features"]  # [N, 12, 1024] float16
        eid_to_1l = {int(e): i for i, e in enumerate(eids1l)}

    # ── load handcrafted features ────────────────────────────────────────────
    use_hc = not args.no_hc
    if use_hc:
        hc_df = pd.read_csv(ROOT / args.hc_feats)
        hc_feat_cols = [c for c in hc_df.columns if c not in {"eid", "instance"}]
        eid_to_hc = {int(r["eid"]): i for i, r in hc_df.iterrows()}

    # ── align on eid ─────────────────────────────────────────────────────────
    df = manifest[manifest["eid"].isin(eid_to_12)].copy()
    if use_lead:
        df = df[df["eid"].isin(eid_to_1l)]
    if use_hc:
        df = df[df["eid"].isin(eid_to_hc)]
    df = df[df[spec["split_col"]].isin(["train", "val", "test"])].reset_index(drop=True)
    print(f"Aligned {len(df)} records for task '{args.task}'")

    eids_arr  = df["eid"].to_numpy(int)
    splits    = df[spec["split_col"]].to_numpy()
    labels_raw = pd.to_numeric(df[spec["label"]], errors="coerce").fillna(0).to_numpy(np.float32)
    if spec["mask"] is not None:
        masks_raw = pd.to_numeric(df[spec["mask"]], errors="coerce").fillna(0).to_numpy(np.float32)
    else:
        masks_raw = np.ones(len(df), dtype=np.float32)

    # aligned global features
    idx12  = np.array([eid_to_12[e] for e in eids_arr])
    gf = np.array(gf_all[idx12], dtype=np.float32)

    lf = None
    if use_lead:
        idx1l = np.array([eid_to_1l[e] for e in eids_arr])
        lf = np.array(lf_all[idx1l], dtype=np.float32)

    hf = None
    if use_hc:
        hc_rows = np.array([eid_to_hc[e] for e in eids_arr])
        hf = hc_df.iloc[hc_rows][hc_feat_cols].to_numpy(np.float32)
        # fit imputer+scaler on all train rows
        tr_mask = splits == "train"
        imputer = SimpleImputer(strategy="median")
        scaler  = StandardScaler()
        hf[tr_mask]  = imputer.fit_transform(hf[tr_mask])
        hf[~tr_mask] = imputer.transform(hf[~tr_mask])
        hf[tr_mask]  = scaler.fit_transform(hf[tr_mask])
        hf[~tr_mask] = scaler.transform(hf[~tr_mask])

    # ── split indices ────────────────────────────────────────────────────────
    tr_idx = np.where(splits == "train")[0]
    va_idx = np.where((splits == "val")  & (masks_raw == 1))[0]
    te_idx = np.where((splits == "test") & (masks_raw == 1))[0]

    def make_ds(idx, full_mask=False):
        m = np.ones(len(idx), dtype=np.float32) if full_mask else masks_raw[idx]
        return FusionDataset(gf[idx], lf[idx] if lf is not None else None,
                             hf[idx] if hf is not None else None,
                             labels_raw[idx], m)

    train_ds = make_ds(tr_idx)
    val_ds   = make_ds(va_idx, full_mask=True)
    test_ds  = make_ds(te_idx, full_mask=True)

    # adaptive hyperparams for small cohorts (af_hf N~360, ihd_death N~1700)
    n_tr = len(tr_idx)
    if n_tr < 500:
        args.batch_size = 32;  args.patience = 30; args.epochs = 200
    elif n_tr < 5_000:
        args.batch_size = 128; args.patience = 20; args.epochs = 150
    elif n_tr > 100_000:
        args.batch_size = 2048; args.patience = 8;  args.epochs = 50

    train_loader = make_loader(train_ds, args.batch_size, train=True,  pos_frac=args.pos_frac)
    val_loader   = make_loader(val_ds,   args.batch_size, train=False, pos_frac=args.pos_frac)
    test_loader  = make_loader(test_ds,  args.batch_size, train=False, pos_frac=args.pos_frac)

    # ── model ────────────────────────────────────────────────────────────────
    n_hc = len(hc_feat_cols) if use_hc else 0
    model = FusionHead(
        use_lead=use_lead, use_hc=use_hc,
        d_global=1024, d_lead=1024, n_hc=n_hc,
        d_proj=args.d_proj, d_hc=args.d_hc, dropout=args.dropout,
    ).to(device)

    eligible_tr = masks_raw[tr_idx]
    pos_w_val = float(np.clip(
        (eligible_tr * (1 - labels_raw[tr_idx])).sum() /
        max(1.0, (eligible_tr * labels_raw[tr_idx]).sum()),
        1.0, 100.0,
    ))
    pos_weight = torch.tensor(pos_w_val, dtype=torch.float32, device=device)

    opt   = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

    # ── name tag ─────────────────────────────────────────────────────────────
    if use_lead and use_hc:
        variant = "full"
    elif use_lead and not use_hc:
        variant = "no_hc"
    elif not use_lead and use_hc:
        variant = "no_1lead"
    else:
        variant = "global_only"
    tag = f"{args.task}_{variant}"

    out_dir = (ROOT / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / f"{tag}_best.pt"

    # ── training loop ────────────────────────────────────────────────────────
    best_val_auroc = -np.inf
    bad = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, n_steps = 0.0, 0
        for g, l, h, y, m in train_loader:
            opt.zero_grad(set_to_none=True)
            g = g.to(device)
            l_in = l.to(device) if l.numel() > 0 else None
            h_in = h.to(device) if h.numel() > 0 else None
            logits = model(g, l_in, h_in)
            # masked BCE with pos_weight
            raw = nn.functional.binary_cross_entropy_with_logits(
                logits, y.to(device), reduction="none", pos_weight=pos_weight
            )
            loss = (raw * m.to(device)).sum() / m.to(device).sum().clamp_min(1.0)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.detach()); n_steps += 1
        sched.step()

        vy, _, vp = run_eval(model, val_loader, device)
        val_auroc = safe_auc(vy, vp)
        improved = np.isfinite(val_auroc) and val_auroc > best_val_auroc
        if improved:
            best_val_auroc = val_auroc
            bad = 0
            torch.save(model.state_dict(), best_path)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"  early stop at epoch {epoch}  best val AUROC={best_val_auroc:.4f}")
                break

        if epoch % 10 == 0 or epoch == 1:
            print(f"  epoch {epoch:4d}  loss={total_loss/n_steps:.4f}  val={val_auroc:.4f}  best={best_val_auroc:.4f}")

    # ── test evaluation ──────────────────────────────────────────────────────
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    ty, _, tp = run_eval(model, test_loader, device)

    test_auroc = safe_auc(ty, tp)
    test_auprc = safe_auc(ty, tp, "pr")
    ci_lo, ci_hi = bootstrap_ci(ty, tp, n=args.bootstrap)

    print(f"\n{'='*55}")
    print(f"  {tag}")
    print(f"  N train={n_tr}  val={len(va_idx)}  test={len(te_idx)} (pos={int(ty.sum())})")
    print(f"  Test AUROC = {test_auroc:.4f}  95%CI ({ci_lo:.3f}–{ci_hi:.3f})")
    print(f"  Test AUPRC = {test_auprc:.4f}")
    print(f"{'='*55}")

    results = {
        "task": args.task, "variant": variant,
        "n_train": n_tr, "n_val": int(len(va_idx)),
        "n_test": int(len(te_idx)), "n_pos_test": int(ty.sum()),
        "test_AUROC": round(test_auroc, 6),
        "test_AUROC_CI": [round(ci_lo, 4), round(ci_hi, 4)],
        "test_AUPRC": round(test_auprc, 6),
        "best_val_AUROC": round(best_val_auroc, 6),
    }
    (out_dir / f"{tag}_metrics.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame({"y_true": ty.astype(int), "y_pred": tp}).to_csv(
        out_dir / f"{tag}_predictions.csv", index=False
    )
    print(f"  saved → {out_dir / tag}_metrics.json")


if __name__ == "__main__":
    main()
