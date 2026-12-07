#!/usr/bin/env python3
"""Extract frozen foundation-model embeddings for CODE-15% signal shards.

Supported first-pass models:
  - ECGFounder 12-lead
  - ST-MEM
  - ECG-JEPA

The script reads ``ecg-signal-modeling/outputs/signal_data/code15/manifest.csv``
and shard NPZ files produced by ``run_standardize_code15.sh``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
SIGNAL_ROOT = ROOT / "ecg-signal-modeling" / "outputs" / "signal_data"
DEFAULT_MANIFEST = SIGNAL_ROOT / "code15" / "manifest.csv"
OUT_DIR = ROOT / "ecg-signal-modeling" / "outputs" / "features"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["ecgfounder", "stmem", "ecgjepa"], required=True)
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--signal-root", default=str(SIGNAL_ROOT))
    p.add_argument("--out", default="")
    p.add_argument("--ids-file", default="", help="Optional CSV/TXT of CODE record_id/exam_id values to extract.")
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    p.add_argument("--no-compress", action="store_true")
    return p.parse_args()


def device_from_arg(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def preprocess_stmem(sig: np.ndarray, target_len: int = 2250) -> np.ndarray:
    sig = resample(sig.astype(np.float32), target_len, axis=1)
    mu = sig.mean()
    sd = sig.std() + 1e-8
    return ((sig - mu) / sd).astype(np.float32)


JEPA_LEADS = [0, 1, 2, 3, 4, 5, 6, 7]


def preprocess_ecgjepa(sig: np.ndarray, target_len: int = 2500) -> np.ndarray:
    sig = sig[JEPA_LEADS, :]
    sig = resample(sig.astype(np.float32), target_len, axis=1)
    mu = sig.mean(axis=1, keepdims=True)
    sd = sig.std(axis=1, keepdims=True) + 1e-8
    return ((sig - mu) / sd).astype(np.float32)


def load_model(model_name: str, device: torch.device):
    if model_name == "ecgfounder":
        sys.path.insert(0, str(ROOT / "ecg-signal-modeling" / "models"))
        from ecgfounder import load_ecgfounder, preprocess_ecg_signal

        model = load_ecgfounder("12lead", device=device, freeze=True)
        return model, lambda sig: preprocess_ecg_signal(sig, "12lead"), 1024

    if model_name == "stmem":
        stmem_src = ROOT / "ecg-signal-modeling" / "models" / "stmem" / "src"
        sys.path.insert(0, str(stmem_src))
        from models.encoder.st_mem_vit import ST_MEM_ViT

        ck = torch.load(ROOT / "ecg-signal-modeling" / "models" / "stmem" / "encoder.pth", map_location="cpu", weights_only=False)
        cfg = ck["config"]["model"]
        encoder = ST_MEM_ViT(
            seq_len=cfg["seq_len"],
            patch_size=cfg["patch_size"],
            num_leads=cfg["num_leads"],
            width=768,
            depth=12,
            mlp_dim=3072,
            heads=12,
            qkv_bias=True,
        )
        state = {k: v for k, v in ck["model"].items() if not k.startswith(("to_decoder_embedding", "mask_embedding", "decoder_"))}
        encoder.load_state_dict(state, strict=False)
        encoder.eval().to(device)
        return encoder, preprocess_stmem, 768

    if model_name == "ecgjepa":
        jepa_dir = ROOT / "ecg-signal-modeling" / "models" / "ecg_jepa"
        sys.path.insert(0, str(jepa_dir))
        from models import load_encoder

        encoder, embed_dim = load_encoder(str(ROOT / "ecg-signal-modeling" / "models" / "ecg_jepa" / "weights" / "ecg_jepa_random.pt"))
        encoder.eval().to(device)
        return encoder, preprocess_ecgjepa, int(embed_dim)

    raise ValueError(model_name)


@torch.no_grad()
def forward_model(model_name: str, model, x: torch.Tensor) -> np.ndarray:
    if model_name == "ecgfounder":
        feat, _ = model.forward_tokens(x)
        return feat.detach().cpu().numpy()
    if model_name == "stmem":
        return model(x).detach().cpu().numpy()
    if model_name == "ecgjepa":
        return model.representation(x).detach().cpu().numpy()
    raise ValueError(model_name)


def default_out(model_name: str) -> Path:
    names = {
        "ecgfounder": "ecgfounder_12lead_code15.npz",
        "stmem": "stmem_base_code15.npz",
        "ecgjepa": "ecgjepa_code15.npz",
    }
    return OUT_DIR / names[model_name]


def main() -> None:
    args = parse_args()
    device = device_from_arg(args.device)
    manifest = pd.read_csv(args.manifest)
    if args.ids_file:
        ids_path = Path(args.ids_file)
        if ids_path.suffix.lower() == ".csv":
            ids_df = pd.read_csv(ids_path)
            id_col = "record_id" if "record_id" in ids_df.columns else "exam_id"
            keep_ids = set(ids_df[id_col].astype(str))
        else:
            keep_ids = {line.strip() for line in ids_path.read_text(encoding="utf-8").splitlines() if line.strip()}
        manifest = manifest[manifest["record_id"].astype(str).isin(keep_ids)].copy()
    if args.limit:
        manifest = manifest.head(args.limit).copy()
    manifest = manifest.reset_index(drop=True)
    manifest["manifest_index"] = np.arange(len(manifest), dtype=np.int64)

    model, preprocess, embed_dim = load_model(args.model, device)
    print(
        json.dumps(
            {
                "model": args.model,
                "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                "embed_dim": embed_dim,
                "device": str(device),
                "n": int(len(manifest)),
            },
            indent=2,
        ),
        flush=True,
    )

    signal_root = Path(args.signal_root)
    all_ids, all_patients, all_midx, all_feats = [], [], [], []
    for shard_rel, group in tqdm(manifest.groupby("shard_path", sort=False), desc=f"{args.model} shards"):
        shard = np.load(signal_root / shard_rel)
        signals = shard["signals"]
        group = group.reset_index(drop=True)
        for start in range(0, len(group), args.batch_size):
            batch = group.iloc[start : start + args.batch_size]
            xs = []
            for _, row in batch.iterrows():
                sig = signals[int(row["shard_index"])]
                xs.append(preprocess(sig))
            x = torch.from_numpy(np.stack(xs)).to(device)
            feat = forward_model(args.model, model, x)
            all_feats.append(feat)
            all_ids.extend(batch["record_id"].astype(str).tolist())
            all_patients.extend(pd.to_numeric(batch["patient_id"], errors="coerce").fillna(-1).astype(int).tolist())
            all_midx.extend(batch["manifest_index"].astype(int).tolist())

    feat_arr = np.concatenate(all_feats, axis=0)
    if args.dtype == "float16":
        feat_arr = feat_arr.astype(np.float16)
    else:
        feat_arr = feat_arr.astype(np.float32)

    out = Path(args.out) if args.out else default_out(args.model)
    out = ROOT / out if not out.is_absolute() else out
    out.parent.mkdir(parents=True, exist_ok=True)
    save_fn = np.savez if args.no_compress else np.savez_compressed
    save_fn(
        out,
        record_id=np.asarray(all_ids),
        patient_id=np.asarray(all_patients, dtype=np.int64),
        manifest_index=np.asarray(all_midx, dtype=np.int64),
        features=feat_arr,
    )
    summary = {
        "model": args.model,
        "out": str(out),
        "n": int(feat_arr.shape[0]),
        "feature_shape": list(feat_arr.shape),
        "dtype": str(feat_arr.dtype),
        "manifest": str(Path(args.manifest)),
        "device": str(device),
        "compressed": not args.no_compress,
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
