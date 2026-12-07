#!/usr/bin/env python3
"""
Neural network baselines on 385 handcrafted ECG features.
Architectures: mlp | lead_attn
Tasks: prevalent_af, prevalent_ihd, incident_af, incident_ihd,
       af_hf_prog, ihd_death_prog, code15_transfer
"""
import argparse, json, warnings, gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
torch.backends.cudnn.benchmark = True

ROOT      = Path("__FACT_ROOT__")
FEAT_UKB  = ROOT / "ecg-signal-modeling/outputs/features/ukb/handcrafted_curated.csv"
FEAT_C15  = ROOT / "ecg-signal-modeling/outputs/features/code15/handcrafted_curated.csv"
LABEL_CSV = ROOT / "ukb_clincial_data_clean/ukb_ecg_clinical_labels.csv"
EVENT_CSV = ROOT / "ukb_all/event_outcomes_by_eid.csv"
PROG_CSV  = ROOT / "ukb_all/ecg_af_ihd_prognosis_labels.csv"
SPLIT_CSV = ROOT / "ukb_all/ihd_prognosis_stratified_split.csv"
C15_MANIF = ROOT / "ecg-signal-modeling/outputs/signal_data/code15/manifest.csv"
OUT_DIR   = ROOT / "ecg-signal-modeling/outputs/handcrafted_nn"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_FEATS = ["P_pos","P_neg","P_abs","Q_neg","R_pos","R_abs","S_neg",
              "T_pos","T_neg","T_abs","STJ","ST40","ST60","ST80","ST120",
              "ST_slope","T_slope_up","T_slope_down",
              "P_area_signed","P_area_abs","T_area_signed","T_area_abs"]
LEAD_COL_SET = {f"{l}_{f}" for l in LEADS for f in LEAD_FEATS}


# ── helpers ───────────────────────────────────────────────────────────────────

def bootstrap_ci(y_true, y_prob, fn, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) == 2:
            scores.append(fn(y_true[idx], y_prob[idx]))
    return tuple(np.percentile(scores, [2.5, 97.5]))


def stratified_split_70_15_15(X, y, seed=42):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr_idx, tmp = next(sss.split(X, y))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    va_r, te_r = next(sss2.split(X[tmp], y[tmp]))
    return tr_idx, tmp[va_r], tmp[te_r]


def preprocess(X_tr, X_va, X_te):
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    X_tr = scl.fit_transform(imp.fit_transform(X_tr)).astype(np.float32)
    X_va = scl.transform(imp.transform(X_va)).astype(np.float32)
    X_te = scl.transform(imp.transform(X_te)).astype(np.float32)
    return X_tr, X_va, X_te


def load_ukb_feats():
    feats = pd.read_csv(FEAT_UKB, low_memory=False)
    return feats[feats["instance"] == 2].drop(columns=["instance"])


# ── data loaders ──────────────────────────────────────────────────────────────

def load_prevalent(label_col):
    feats = load_ukb_feats()
    labels = pd.read_csv(LABEL_CSV, low_memory=False)[["eid", label_col]]
    df = feats.merge(labels, on="eid", how="inner")
    feat_cols = [c for c in df.columns if c not in ("eid", label_col)]
    X = df[feat_cols].values.astype(np.float32)
    y = df[label_col].values.astype(int)
    tr, va, te = stratified_split_70_15_15(X, y)
    return X[tr], y[tr], X[va], y[va], X[te], y[te], feat_cols, df["eid"].values[te]


def load_incident(years_col):
    feats = load_ukb_feats()
    ev = pd.read_csv(EVENT_CSV)[["eid", years_col]]
    ev = ev[ev[years_col].isna() | (ev[years_col] > 0)].copy()
    ev["label"] = ((ev[years_col] > 0) & (ev[years_col] <= 5)).astype(int)
    df = feats.merge(ev[["eid", "label"]], on="eid", how="inner")
    feat_cols = [c for c in df.columns if c not in ("eid", "label")]
    X = df[feat_cols].values.astype(np.float32)
    y = df["label"].values
    tr, va, te = stratified_split_70_15_15(X, y)
    return X[tr], y[tr], X[va], y[va], X[te], y[te], feat_cols, df["eid"].values[te]


def load_af_hf_prog():
    feats = load_ukb_feats()
    prog = pd.read_csv(PROG_CSV, low_memory=False)
    cohort = prog[
        (prog["AF_ecg_prognosis_cohort"] == 1) &
        (prog["AF_ecg_prog_hf_5y_eligible"] == 1)
    ][["eid", "AF_ecg_prog_hf_5y"]].rename(columns={"AF_ecg_prog_hf_5y": "label"})
    df = feats.merge(cohort, on="eid", how="inner")
    df["label"] = df["label"].astype(int)
    feat_cols = [c for c in df.columns if c not in ("eid", "label")]
    X = df[feat_cols].values.astype(np.float32)
    y = df["label"].values
    tr, va, te = stratified_split_70_15_15(X, y)
    return X[tr], y[tr], X[va], y[va], X[te], y[te], feat_cols, df["eid"].values[te]


def load_ihd_death_prog():
    feats = load_ukb_feats()
    split = pd.read_csv(SPLIT_CSV)
    df = feats.merge(split, on="eid", how="inner")
    feat_cols = [c for c in df.columns
                 if c not in ("eid", "IHD_ecg_prog_death_5y", "ihd_prognosis_split")]
    tr = df[df["ihd_prognosis_split"] == "train"]
    va = df[df["ihd_prognosis_split"] == "val"]
    te = df[df["ihd_prognosis_split"] == "test"]
    lbl = "IHD_ecg_prog_death_5y"
    return (tr[feat_cols].values.astype(np.float32), tr[lbl].values.astype(int),
            va[feat_cols].values.astype(np.float32), va[lbl].values.astype(int),
            te[feat_cols].values.astype(np.float32), te[lbl].values.astype(int),
            feat_cols, te["eid"].values)


def load_code15_transfer():
    print("  Loading CODE-15% manifest …", flush=True)
    manifest = pd.read_csv(C15_MANIF)[["record_id", "death"]].dropna(subset=["death"])
    manifest["death"] = manifest["death"].astype(int)
    print(f"  CODE-15% known outcome: {len(manifest)} ({manifest['death'].sum()} deaths)", flush=True)

    print("  Loading CODE-15% features (~2GB, may take ~60s) …", flush=True)
    c15 = pd.read_csv(FEAT_C15, low_memory=False)
    df_c15 = c15.merge(manifest, on="record_id", how="inner")
    del c15; gc.collect()
    feat_cols = [c for c in df_c15.columns if c not in ("record_id", "death")]
    X_tr = df_c15[feat_cols].values.astype(np.float32)
    y_tr = df_c15["death"].values.astype(int)
    del df_c15; gc.collect()
    print(f"  Train: {len(y_tr)} ({y_tr.sum()} deaths)", flush=True)

    feats = load_ukb_feats()
    split = pd.read_csv(SPLIT_CSV)
    df_ukb = feats.merge(split, on="eid", how="inner")
    va = df_ukb[df_ukb["ihd_prognosis_split"] == "val"]
    te = df_ukb[df_ukb["ihd_prognosis_split"] == "test"]
    X_va = va[feat_cols].values.astype(np.float32)
    y_va = va["IHD_ecg_prog_death_5y"].values.astype(int)
    X_te = te[feat_cols].values.astype(np.float32)
    y_te = te["IHD_ecg_prog_death_5y"].values.astype(int)
    return X_tr, y_tr, X_va, y_va, X_te, y_te, feat_cols, te["eid"].values


TASK_LOADERS = {
    "prevalent_af":    lambda: load_prevalent("AF"),
    "prevalent_ihd":   lambda: load_prevalent("IHD"),
    "incident_af":     lambda: load_incident("years_to_AF_from_baseline"),
    "incident_ihd":    lambda: load_incident("years_to_IHD_from_baseline"),
    "af_hf_prog":      load_af_hf_prog,
    "ihd_death_prog":  load_ihd_death_prog,
    "code15_transfer": load_code15_transfer,
}

TASK_DISPLAY = {
    "prevalent_af":    "ukb_prevalent_af",
    "prevalent_ihd":   "ukb_prevalent_ihd",
    "incident_af":     "ukb_incident_af_5y",
    "incident_ihd":    "ukb_incident_ihd_5y",
    "af_hf_prog":      "ukb_af_hf_5y_prognosis",
    "ihd_death_prog":  "ukb_ihd_death_5y_prognosis",
    "code15_transfer": "code15_mortality_to_ukb_ihd_death_transfer",
}


# ── models ────────────────────────────────────────────────────────────────────

class MLP(nn.Module):
    """3-layer MLP: BN → 512 → 256 → 128 → 1, GELU + Dropout"""
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(in_dim),
            nn.Linear(in_dim, 512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, 256),    nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 128),    nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


class LeadAttn(nn.Module):
    """
    Per-lead morphology (12 × 22 feats) → Linear(22→d) → LayerNorm → 4-head SA → mean-pool → d
    Global features (timing+rhythm+regional+QC, ~121 feats) → Linear(n_global→d) → GELU → d
    Concat → Linear(2d→64) → GELU → Dropout → Linear(64→1)
    """
    def __init__(self, feat_cols: list, d: int = 64, nhead: int = 4):
        super().__init__()
        lead_idx   = [i for i, c in enumerate(feat_cols) if c in LEAD_COL_SET]
        global_idx = [i for i, c in enumerate(feat_cols) if c not in LEAD_COL_SET]
        n_global   = len(global_idx)
        # Register as buffers so they follow .to(device) calls
        self.register_buffer("lead_idx_t",   torch.tensor(lead_idx,   dtype=torch.long))
        self.register_buffer("global_idx_t", torch.tensor(global_idx, dtype=torch.long))
        self.lead_proj   = nn.Sequential(nn.Linear(22, d), nn.LayerNorm(d))
        self.attn        = nn.MultiheadAttention(d, nhead, dropout=0.1, batch_first=True)
        self.global_proj = nn.Sequential(nn.Linear(n_global, d), nn.GELU(), nn.Dropout(0.3))
        self.head        = nn.Sequential(
            nn.Linear(d * 2, 64), nn.GELU(), nn.Dropout(0.3), nn.Linear(64, 1)
        )

    def forward(self, x):
        xl = x[:, self.lead_idx_t].reshape(-1, 12, 22)  # [B, 12, 22]
        xg = x[:, self.global_idx_t]                     # [B, n_global]
        h = self.lead_proj(xl)         # [B, 12, d]
        h, _ = self.attn(h, h, h)     # [B, 12, d]
        h = h.mean(1)                  # [B, d]
        g = self.global_proj(xg)       # [B, d]
        return self.head(torch.cat([h, g], dim=1)).squeeze(1)


def build_model(arch: str, feat_cols: list, device):
    n_feats = len(feat_cols)
    if arch == "mlp":
        model = MLP(n_feats)
    elif arch == "lead_attn":
        model = LeadAttn(feat_cols)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model {arch}: {n_params:,} params", flush=True)
    return model.to(device)


# ── training ──────────────────────────────────────────────────────────────────

def train_model(model, X_tr, y_tr, X_va, y_va, device,
                batch_size, lr, max_epochs, patience):
    neg, pos = (y_tr == 0).sum(), (y_tr == 1).sum()
    pos_w = torch.tensor([neg / max(1, pos)], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.01)

    X_va_t = torch.tensor(X_va, dtype=torch.float32).to(device)
    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32),
                      torch.tensor(y_tr, dtype=torch.float32)),
        batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=2,
    )

    best_val, best_state, no_improve = -1.0, None, 0
    for epoch in range(max_epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            probs_va = torch.sigmoid(model(X_va_t)).cpu().numpy()

        if len(np.unique(y_va)) == 2:
            val_auc = roc_auc_score(y_va, probs_va)
            if val_auc > best_val:
                best_val = val_auc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if (epoch + 1) % 10 == 0:
                print(f"  epoch {epoch+1:3d}  val_AUROC={val_auc:.4f}  best={best_val:.4f}", flush=True)
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  Stopped epoch {epoch+1}, best val AUROC={best_val:.4f}", flush=True)
    return model


# ── evaluation ────────────────────────────────────────────────────────────────

def evaluate(model, X_te, y_te, device):
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(
            model(torch.tensor(X_te, dtype=torch.float32).to(device))
        ).cpu().numpy()

    if len(np.unique(y_te)) < 2:
        nan = float("nan")
        return probs, nan, nan, nan, (nan, nan), (nan, nan)

    auroc    = roc_auc_score(y_te, probs)
    auprc    = average_precision_score(y_te, probs)
    brier    = brier_score_loss(y_te, probs)
    auroc_ci = bootstrap_ci(y_te, probs, roc_auc_score)
    auprc_ci = bootstrap_ci(y_te, probs, average_precision_score)
    return probs, auroc, auprc, brier, auroc_ci, auprc_ci


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=list(TASK_LOADERS))
    parser.add_argument("--arch", required=True, choices=["mlp", "lead_attn"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Task={args.task}  Arch={args.arch}  Device={device}", flush=True)

    # load
    print("Loading data …", flush=True)
    X_tr, y_tr, X_va, y_va, X_te, y_te, feat_cols, ids_te = TASK_LOADERS[args.task]()
    print(f"  train {len(y_tr)} ({y_tr.sum()} pos) | "
          f"val {len(y_va)} ({y_va.sum()} pos) | "
          f"test {len(y_te)} ({y_te.sum()} pos)", flush=True)

    # preprocess (fit on train, apply to val/test)
    print("Preprocessing …", flush=True)
    X_tr, X_va, X_te = preprocess(X_tr, X_va, X_te)

    # training hyperparams based on cohort size
    n_tr = len(y_tr)
    if n_tr < 500:
        cfg = dict(batch_size=32,   lr=3e-4, max_epochs=200, patience=30)
    elif n_tr < 5_000:
        cfg = dict(batch_size=128,  lr=5e-4, max_epochs=150, patience=20)
    elif n_tr > 100_000:
        cfg = dict(batch_size=2048, lr=1e-3, max_epochs=50,  patience=8)
    else:
        cfg = dict(batch_size=512,  lr=1e-3, max_epochs=100, patience=15)

    print(f"  Config: {cfg}", flush=True)
    model = build_model(args.arch, feat_cols, device)
    model = train_model(model, X_tr, y_tr, X_va, y_va, device, **cfg)

    probs, auroc, auprc, brier, auroc_ci, auprc_ci = evaluate(model, X_te, y_te, device)

    def _r(v): return round(float(v), 4) if not np.isnan(v) else None

    metrics = {
        "task":  TASK_DISPLAY[args.task],
        "arch":  args.arch,
        "n_train": int(len(y_tr)), "n_val": int(len(y_va)), "n_test": int(len(y_te)),
        "pos_train": int(y_tr.sum()), "pos_val": int(y_va.sum()), "pos_test": int(y_te.sum()),
        "test_AUROC":    _r(auroc),
        "test_AUROC_CI": [_r(auroc_ci[0]), _r(auroc_ci[1])],
        "test_AUPRC":    _r(auprc),
        "test_AUPRC_CI": [_r(auprc_ci[0]), _r(auprc_ci[1])],
        "test_Brier":    _r(brier),
    }
    print(json.dumps(metrics, indent=2), flush=True)

    stem     = f"{args.task}_{args.arch}"
    out_json = OUT_DIR / f"{stem}_metrics.json"
    out_csv  = OUT_DIR / f"{stem}_predictions.csv"
    with open(out_json, "w") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame({"id": ids_te, "y_true": y_te, "y_prob": probs}).to_csv(out_csv, index=False)
    print(f"Saved → {out_json}", flush=True)


if __name__ == "__main__":
    main()
