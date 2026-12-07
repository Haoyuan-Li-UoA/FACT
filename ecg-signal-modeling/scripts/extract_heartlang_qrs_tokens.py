#!/usr/bin/env python3
"""Build HeartLang QRS-token sentence cache for local signal manifests.

HeartLang does not consume raw [12, 5000] ECG directly. It expects QRS sentence
arrays shaped [N, 256, 96] plus channel/time index matrices shaped [N, 256].
This script converts standardized signal shards into that format.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from wfdb import processing


ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="ecg-signal-modeling/outputs/manifests/ukb_signal_tasks.csv")
    p.add_argument("--signal-root", default="ecg-signal-modeling/outputs/signal_data")
    p.add_argument("--out-dir", default="ecg-signal-modeling/outputs/features/heartlang_qrs_ukb_signal_tasks")
    p.add_argument("--source-fs", type=int, default=500)
    p.add_argument("--target-fs", type=int, default=100)
    p.add_argument("--target-length", type=int, default=1000, help="10 s at 100 Hz for HeartLang tokenizer.")
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--token-len", type=int, default=96)
    p.add_argument("--used-channels", type=int, nargs="+", default=list(range(12)))
    p.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--id-col", default="auto", help="Manifest ID column to save as eids.npy. Use auto for eid, record_id, then patient_id.")
    p.add_argument("--no-zscore", action="store_true")
    return p.parse_args()


def resample_linear(signal: np.ndarray, target_length: int) -> np.ndarray:
    if signal.shape[-1] == target_length:
        return signal.astype(np.float32, copy=False)
    old_x = np.linspace(0.0, 1.0, signal.shape[-1], dtype=np.float32)
    new_x = np.linspace(0.0, 1.0, target_length, dtype=np.float32)
    out = np.empty((signal.shape[0], target_length), dtype=np.float32)
    for lead in range(signal.shape[0]):
        out[lead] = np.interp(new_x, old_x, signal[lead]).astype(np.float32)
    return out


def per_lead_zscore(signal: np.ndarray) -> np.ndarray:
    mean = signal.mean(axis=1, keepdims=True)
    std = signal.std(axis=1, keepdims=True)
    return (signal - mean) / np.maximum(std, 1e-6)


def detect_qrs(signal: np.ndarray, fs: int) -> np.ndarray:
    try:
        qrs = processing.xqrs_detect(sig=signal[0], fs=fs, verbose=False)
    except Exception:
        qrs = np.asarray([], dtype=np.int64)
    return np.asarray(qrs, dtype=np.int64)


def extract_qrs_segments(ecg_signal: np.ndarray, qrs_inds: np.ndarray, token_len: int) -> list[list[np.ndarray]]:
    channels, n = ecg_signal.shape
    channel_qrs_segments: list[list[np.ndarray]] = []
    for channel_index in range(channels):
        qrs_segments = []
        for i, center in enumerate(qrs_inds):
            center = int(center)
            if i == 0:
                start = max(center - token_len // 2, 0)
                end = (center + int(qrs_inds[i + 1])) // 2 if (i + 1) < len(qrs_inds) else min(start + token_len, n)
            elif i == len(qrs_inds) - 1:
                end = min(center + token_len // 2, n)
                start = (center + int(qrs_inds[i - 1])) // 2
            else:
                start = (center + int(qrs_inds[i - 1])) // 2
                end = (center + int(qrs_inds[i + 1])) // 2

            start = max(int(start), 0)
            end = min(int(end), n)
            if end - start > token_len:
                start = max(center - token_len // 2, 0)
                end = min(start + token_len, n)

            segment = np.zeros(token_len, dtype=np.float32)
            segment_start = max(token_len // 2 - (center - start), 0)
            segment_end = segment_start + (end - start)
            if segment_end > token_len:
                end -= segment_end - token_len
                segment_end = token_len
            if end > start and segment_end > segment_start:
                segment[segment_start:segment_end] = ecg_signal[channel_index, start:end]
            qrs_segments.append(segment)
        channel_qrs_segments.append(qrs_segments)
    return channel_qrs_segments


def qrs_to_sequence(
    channel_qrs_segments: list[list[np.ndarray]],
    qrs_inds: np.ndarray,
    used_channels: list[int],
    max_len: int,
    token_len: int,
    interval_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    qrs_sequence = []
    in_chans = []
    in_times = []

    time_blocks = [(int(ind) // interval_length) + 1 for ind in qrs_inds]
    for channel_index, channel_segments in enumerate(channel_qrs_segments):
        for segment, time_block in zip(channel_segments, time_blocks):
            qrs_sequence.append(segment)
            in_chans.append(int(used_channels[channel_index]) + 1)
            in_times.append(min(int(time_block), 15))

    if len(qrs_sequence) < max_len:
        padding = max_len - len(qrs_sequence)
        qrs_sequence.extend([np.zeros(token_len, dtype=np.float32) for _ in range(padding)])
        in_chans.extend([0] * padding)
        in_times.extend([0] * padding)
    elif len(qrs_sequence) > max_len:
        qrs_sequence = qrs_sequence[:max_len]
        in_chans = in_chans[:max_len]
        in_times = in_times[:max_len]

    return (
        np.stack(qrs_sequence).astype(np.float32),
        np.asarray(in_chans, dtype=np.int16),
        np.asarray(in_times, dtype=np.int16),
    )


def tokenize_signal(signal: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    signal = signal[np.asarray(args.used_channels, dtype=int)]
    signal = resample_linear(signal, args.target_length)
    if not args.no_zscore:
        signal = per_lead_zscore(signal)
    qrs_inds = detect_qrs(signal, args.target_fs)
    if len(qrs_inds) == 0:
        return (
            np.zeros((args.max_len, args.token_len), dtype=np.float32),
            np.zeros(args.max_len, dtype=np.int16),
            np.zeros(args.max_len, dtype=np.int16),
            0,
        )
    segments = extract_qrs_segments(signal, qrs_inds, args.token_len)
    data, chans, times = qrs_to_sequence(
        segments,
        qrs_inds,
        list(args.used_channels),
        args.max_len,
        args.token_len,
        interval_length=args.target_fs,
    )
    return data, chans, times, int(len(qrs_inds))


def main() -> None:
    args = parse_args()
    df = pd.read_csv(ROOT / args.manifest)
    if args.limit:
        df = df.head(args.limit).copy()
    if "shard_path" not in df.columns or "shard_index" not in df.columns:
        raise ValueError("manifest must contain shard_path and shard_index columns")
    if args.id_col == "auto":
        for candidate in ("eid", "record_id", "patient_id"):
            if candidate in df.columns:
                id_col = candidate
                break
        else:
            id_col = None
    else:
        id_col = args.id_col
        if id_col not in df.columns:
            raise ValueError(f"--id-col {id_col!r} is not present in manifest columns")

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(df)
    data_dtype = np.float16 if args.dtype == "float16" else np.float32
    data = np.lib.format.open_memmap(out_dir / "qrs_data.npy", mode="w+", dtype=data_dtype, shape=(n, args.max_len, args.token_len))
    chans = np.lib.format.open_memmap(out_dir / "qrs_in_chans.npy", mode="w+", dtype=np.int16, shape=(n, args.max_len))
    times = np.lib.format.open_memmap(out_dir / "qrs_in_times.npy", mode="w+", dtype=np.int16, shape=(n, args.max_len))

    signal_root = ROOT / args.signal_root
    eids: list[int] = []
    manifest_indexes: list[int] = []
    qrs_counts: list[int] = []
    out_i = 0
    for shard_rel, group in tqdm(df.groupby("shard_path", sort=False), desc="shards"):
        shard = np.load(signal_root / shard_rel)
        signals = shard["signals"]
        for manifest_i, row in tqdm(group.iterrows(), total=len(group), desc=Path(shard_rel).name, leave=False):
            qrs_data, in_chans, in_times, n_qrs = tokenize_signal(signals[int(row["shard_index"])], args)
            data[out_i] = qrs_data.astype(data_dtype, copy=False)
            chans[out_i] = in_chans
            times[out_i] = in_times
            eids.append(int(row[id_col]) if id_col is not None and pd.notna(row[id_col]) else int(manifest_i))
            manifest_indexes.append(int(manifest_i))
            qrs_counts.append(n_qrs)
            out_i += 1
        data.flush()
        chans.flush()
        times.flush()

    np.save(out_dir / "eids.npy", np.asarray(eids, dtype=np.int64))
    np.save(out_dir / "manifest_index.npy", np.asarray(manifest_indexes, dtype=np.int64))
    np.save(out_dir / "qrs_counts.npy", np.asarray(qrs_counts, dtype=np.int16))
    summary = {
        "out_dir": str(out_dir),
        "n": int(n),
        "data_shape": [int(n), args.max_len, args.token_len],
        "dtype": args.dtype,
        "source_fs": args.source_fs,
        "target_fs": args.target_fs,
        "target_length": args.target_length,
        "used_channels": list(args.used_channels),
        "zscore": not args.no_zscore,
        "zero_qrs_records": int(np.sum(np.asarray(qrs_counts) == 0)),
        "mean_qrs_per_record": float(np.mean(qrs_counts)) if qrs_counts else float("nan"),
        "manifest": args.manifest,
        "id_col": id_col,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
