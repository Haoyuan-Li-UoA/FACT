#!/usr/bin/env python3
"""Build a downsampled raw ECG signal cache aligned to a manifest."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="ecg-signal-modeling/outputs/manifests/ukb_signal_tasks.csv")
    p.add_argument("--signal-root", default="ecg-signal-modeling/outputs/signal_data")
    p.add_argument("--out", required=True)
    p.add_argument("--target-len", type=int, default=500)
    p.add_argument("--id-col", default="eid")
    p.add_argument("--cache-shards", type=int, default=2)
    return p.parse_args()


def preprocess_signal(signal: np.ndarray, target_len: int) -> np.ndarray:
    x = signal.astype(np.float32, copy=False)
    if target_len and x.shape[-1] != target_len:
        old_len = x.shape[-1]
        if old_len % target_len == 0:
            factor = old_len // target_len
            x = x.reshape(x.shape[0], target_len, factor).mean(axis=-1)
        else:
            old_grid = np.linspace(0.0, 1.0, old_len, dtype=np.float32)
            new_grid = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
            x = np.vstack([np.interp(new_grid, old_grid, lead).astype(np.float32) for lead in x])
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return ((x - mean) / np.maximum(std, 1e-6)).astype(np.float16, copy=False)


def main() -> None:
    args = parse_args()
    df = pd.read_csv(ROOT / args.manifest)
    signal_root = ROOT / args.signal_root
    shard_cache: OrderedDict[str, np.ndarray] = OrderedDict()
    out = np.empty((len(df), 12, args.target_len), dtype=np.float16)

    def get_shard(shard_path: str) -> np.ndarray:
        if shard_path in shard_cache:
            shard_cache.move_to_end(shard_path)
            return shard_cache[shard_path]
        with np.load(signal_root / shard_path) as z:
            signals = z["signals"].astype(np.float32, copy=False)
        shard_cache[shard_path] = signals
        if len(shard_cache) > args.cache_shards:
            shard_cache.popitem(last=False)
        return signals

    for i, row in tqdm(df.iterrows(), total=len(df), desc="cache_raw"):
        signals = get_shard(str(row["shard_path"]))
        out[i] = preprocess_signal(signals[int(row["shard_index"])], args.target_len)

    ids = pd.to_numeric(df[args.id_col], errors="coerce").fillna(0).to_numpy(np.int64)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, signals=out, ids=ids, target_len=np.asarray(args.target_len, dtype=np.int32))
    print(f"Saved {out_path} signals={out.shape} ids={ids.shape}")


if __name__ == "__main__":
    main()
