#!/usr/bin/env python3
"""Cache per-lead ECGFounder embeddings for UKB signal tasks.

Each 12-lead ECG is split into 12 one-lead inputs and encoded with the
1-lead ECGFounder checkpoint. The output is one 1024-d embedding per lead:
`lead_features.shape == [n_records, 12, 1024]`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ecg-signal-modeling" / "models"))

from ecgfounder import LEADS_12, load_ecgfounder, preprocess_ecg_signal  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="ecg-signal-modeling/outputs/manifests/ukb_signal_tasks.csv")
    p.add_argument("--signal-root", default="ecg-signal-modeling/outputs/signal_data")
    p.add_argument("--out", default="ecg-signal-modeling/outputs/features/ecgfounder_1lead_by12_ukb_signal_tasks.npz")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=256, help="Number of one-lead waveforms per encoder batch.")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    p.add_argument("--no-compress", action="store_true")
    p.add_argument("--chunk-dir", default="", help="Optional directory for resumable per-shard chunks.")
    p.add_argument("--progress-log", default="", help="Optional JSONL progress log path.")
    p.add_argument("--resume", action="store_true", help="Reuse existing chunks in --chunk-dir.")
    return p.parse_args()


def device_from_arg(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def encode_one_shard_group(
    model,
    signals: np.ndarray,
    g: pd.DataFrame,
    batch_size: int,
    device: torch.device,
    progress_log: Path | None = None,
    shard_i: int = 0,
    n_shards: int = 0,
):
    rows = []
    manifest_indexes = []
    lead_features = []
    g = g.copy()
    records_per_batch = max(1, batch_size // 12)
    for start in range(0, len(g), records_per_batch):
        batch_df = g.iloc[start : start + records_per_batch]
        t0 = time.time()
        xs = []
        for _, row in batch_df.iterrows():
            sig = signals[int(row["shard_index"])]
            for lead_idx in range(12):
                xs.append(preprocess_ecg_signal(sig, "1lead", lead_index_for_1lead=lead_idx))
        x = torch.from_numpy(np.stack(xs)).to(device)
        feats = []
        with torch.no_grad():
            for offset in range(0, len(x), batch_size):
                feats.append(model(x[offset : offset + batch_size]).cpu().numpy())
        feat = np.concatenate(feats, axis=0).reshape(len(batch_df), 12, -1)
        lead_features.append(feat)
        rows.extend(batch_df["eid"].astype(int).tolist())
        manifest_indexes.extend(batch_df.index.astype(int).tolist())
        done = min(start + len(batch_df), len(g))
        log_progress(
            progress_log,
            {
                "event": "batch_done",
                "shard": shard_i,
                "n_shards": n_shards,
                "records_done_in_shard": int(done),
                "records_in_shard": int(len(g)),
                "percent_in_shard": round(100.0 * done / max(len(g), 1), 2),
                "batch_records": int(len(batch_df)),
                "seconds": round(time.time() - t0, 2),
            },
        )
    return rows, manifest_indexes, lead_features


def log_progress(path: Path | None, event: dict) -> None:
    event = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **event}
    line = json.dumps(event, ensure_ascii=False)
    print(line, flush=True)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def save_chunk(path: Path, rows: list[int], manifest_indexes: list[int], lead_features: list[np.ndarray], dtype: str) -> None:
    lead_arr = np.concatenate(lead_features, axis=0)
    lead_arr = lead_arr.astype(np.float16 if dtype == "float16" else np.float32)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        np.savez(
            f,
            eids=np.asarray(rows, dtype=np.int64),
            manifest_index=np.asarray(manifest_indexes, dtype=np.int64),
            lead_features=lead_arr,
            lead_names=np.asarray(LEADS_12),
        )
    tmp.replace(path)


def main() -> None:
    args = parse_args()
    device = device_from_arg(args.device)
    df = pd.read_csv(ROOT / args.manifest)
    if args.limit:
        df = df.head(args.limit).copy()

    model = load_ecgfounder("1lead", device=device, freeze=True)
    signal_root = ROOT / args.signal_root
    chunk_dir = ROOT / args.chunk_dir if args.chunk_dir else None
    progress_log = ROOT / args.progress_log if args.progress_log else None
    if chunk_dir is not None:
        chunk_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    manifest_indexes = []
    lead_features = []

    shard_groups = list(df.groupby("shard_path", sort=False))
    log_progress(
        progress_log,
        {"event": "start", "n_records": int(len(df)), "n_shards": int(len(shard_groups)), "batch_size": int(args.batch_size)},
    )

    chunk_paths = []
    for shard_i, (shard_rel, g) in enumerate(tqdm(shard_groups, desc="shards"), start=1):
        chunk_path = None
        if chunk_dir is not None:
            safe_name = Path(shard_rel).stem
            chunk_path = chunk_dir / f"{shard_i:04d}_{safe_name}.npz"
            chunk_paths.append(chunk_path)
            if args.resume and chunk_path.exists():
                log_progress(
                    progress_log,
                    {
                        "event": "skip_existing_chunk",
                        "shard": shard_i,
                        "n_shards": len(shard_groups),
                        "chunk": str(chunk_path),
                    },
                )
                continue
        t0 = time.time()
        log_progress(
            progress_log,
            {"event": "shard_start", "shard": shard_i, "n_shards": len(shard_groups), "shard_path": shard_rel, "n_records": int(len(g))},
        )
        shard = np.load(signal_root / shard_rel)
        shard_rows, shard_indexes, shard_features = encode_one_shard_group(
            model,
            shard["signals"],
            g,
            args.batch_size,
            device,
            progress_log=progress_log,
            shard_i=shard_i,
            n_shards=len(shard_groups),
        )
        if chunk_path is not None:
            save_chunk(chunk_path, shard_rows, shard_indexes, shard_features, args.dtype)
            chunk_paths[-1] = chunk_path
        else:
            rows.extend(shard_rows)
            manifest_indexes.extend(shard_indexes)
            lead_features.extend(shard_features)
        log_progress(
            progress_log,
            {
                "event": "shard_done",
                "shard": shard_i,
                "n_shards": len(shard_groups),
                "n_records": int(len(g)),
                "seconds": round(time.time() - t0, 2),
                "chunk": str(chunk_path) if chunk_path is not None else "",
            },
        )

    if chunk_dir is not None:
        rows = []
        manifest_indexes = []
        lead_features = []
        existing_chunks = sorted(chunk_dir.glob("*.npz"))
        if len(existing_chunks) != len(shard_groups):
            raise RuntimeError(f"Expected {len(shard_groups)} chunks, found {len(existing_chunks)} in {chunk_dir}")
        log_progress(progress_log, {"event": "combine_start", "n_chunks": len(existing_chunks)})
        for chunk_path in existing_chunks:
            chunk = np.load(chunk_path)
            rows.extend(chunk["eids"].astype(int).tolist())
            manifest_indexes.extend(chunk["manifest_index"].astype(int).tolist())
            lead_features.append(chunk["lead_features"])
        log_progress(progress_log, {"event": "combine_done", "n_records": len(rows)})

    lead_arr = np.concatenate(lead_features, axis=0)
    lead_arr = lead_arr.astype(np.float16 if args.dtype == "float16" else np.float32)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    save_fn = np.savez if args.no_compress else np.savez_compressed
    save_fn(
        out,
        eids=np.asarray(rows, dtype=np.int64),
        manifest_index=np.asarray(manifest_indexes, dtype=np.int64),
        lead_features=lead_arr,
        lead_names=np.asarray(LEADS_12),
    )
    summary = {
        "out": str(out),
        "n": int(len(rows)),
        "lead_feature_shape": list(lead_arr.shape),
        "lead_names": LEADS_12,
        "encoder": "ECGFounder 1lead",
        "dtype": args.dtype,
        "device": str(device),
        "compressed": not args.no_compress,
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log_progress(progress_log, {"event": "done", **summary})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
