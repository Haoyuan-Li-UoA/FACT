#!/usr/bin/env python3
"""Cache frozen ECGFounder features for UKB signal tasks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ecg-signal-modeling" / "models"))

from ecgfounder import load_ecgfounder, preprocess_ecg_signal  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="ecg-signal-modeling/outputs/manifests/ukb_signal_tasks.csv")
    p.add_argument("--signal-root", default="ecg-signal-modeling/outputs/signal_data")
    p.add_argument("--out", default="ecg-signal-modeling/outputs/features/ecgfounder_12lead_ukb_signal_tasks.npz")
    p.add_argument("--lead-mode", choices=["12lead", "1lead"], default="12lead")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    p.add_argument("--no-compress", action="store_true")
    return p.parse_args()


def device_from_arg(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def main() -> None:
    args = parse_args()
    device = device_from_arg(args.device)
    df = pd.read_csv(ROOT / args.manifest)
    if args.limit:
        df = df.head(args.limit).copy()

    model = load_ecgfounder(args.lead_mode, device=device, freeze=True)
    rows = []
    manifest_indexes = []
    features = []
    tokens = []
    signal_root = ROOT / args.signal_root

    for shard_rel, g in tqdm(df.groupby("shard_path", sort=False), desc="shards"):
        shard = np.load(signal_root / shard_rel)
        signals = shard["signals"]
        g = g.reset_index(drop=True)
        for start in range(0, len(g), args.batch_size):
            batch_df = g.iloc[start : start + args.batch_size]
            xs = []
            for _, row in batch_df.iterrows():
                sig = signals[int(row["shard_index"])]
                xs.append(preprocess_ecg_signal(sig, args.lead_mode))
            x = torch.from_numpy(np.stack(xs)).to(device)
            with torch.no_grad():
                feat, tok = model.forward_tokens(x)
            features.append(feat.cpu().numpy())
            tokens.append(tok.cpu().numpy())
            rows.extend(batch_df["eid"].astype(int).tolist())
            manifest_indexes.extend(batch_df.index.astype(int).tolist())

    feat_arr = np.concatenate(features, axis=0)
    tok_arr = np.concatenate(tokens, axis=0)
    if args.dtype == "float16":
        feat_arr = feat_arr.astype(np.float16)
        tok_arr = tok_arr.astype(np.float16)
    else:
        feat_arr = feat_arr.astype(np.float32)
        tok_arr = tok_arr.astype(np.float32)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    save_fn = np.savez if args.no_compress else np.savez_compressed
    save_fn(
        out,
        eids=np.asarray(rows, dtype=np.int64),
        manifest_index=np.asarray(manifest_indexes, dtype=np.int64),
        features=feat_arr,
        tokens=tok_arr,
    )
    summary = {
        "out": str(out),
        "n": int(len(rows)),
        "feature_shape": list(feat_arr.shape),
        "token_shape": list(tok_arr.shape),
        "lead_mode": args.lead_mode,
        "dtype": args.dtype,
        "device": str(device),
        "compressed": not args.no_compress,
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
