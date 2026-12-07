#!/usr/bin/env python3
"""Diagnose HeartLang VQ-HBR codebook coverage on cached QRS sentences."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from timm import create_model
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
HEARTLANG_ROOT = ROOT / "HeartLang"
sys.path.insert(0, str(HEARTLANG_ROOT))

import modeling_vqhbr  # noqa: F401,E402 - registers vqhbr


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--qrs-dir", action="append", required=True, help="QRS cache directory. Can be supplied multiple times.")
    p.add_argument("--name", action="append", default=[], help="Display name for each --qrs-dir.")
    p.add_argument("--out", default="ecg-signal-modeling/outputs/audits/heartlang_vq_coverage.json")
    p.add_argument("--tokenizer-checkpoint", default="HeartLang/checkpoints/vqhbr/MIMIC-IV/checkpoint-100.pth")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--codebook-size", type=int, default=8192)
    p.add_argument("--top-k", type=int, nargs="+", default=[10, 50, 100, 500])
    return p.parse_args()


def device_from_arg(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class QRSDataset(Dataset):
    def __init__(self, qrs_dir: Path, limit: int = 0):
        self.qrs_dir = qrs_dir
        self.data = np.load(qrs_dir / "qrs_data.npy", mmap_mode="r")
        self.in_chans = np.load(qrs_dir / "qrs_in_chans.npy", mmap_mode="r")
        self.in_times = np.load(qrs_dir / "qrs_in_times.npy", mmap_mode="r")
        self.eids = np.load(qrs_dir / "eids.npy", mmap_mode="r")
        self.length = int(min(limit, len(self.eids))) if limit else int(len(self.eids))

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        return (
            torch.as_tensor(np.array(self.data[idx], copy=True), dtype=torch.float32),
            torch.as_tensor(np.array(self.in_chans[idx], copy=True), dtype=torch.long),
            torch.as_tensor(np.array(self.in_times[idx], copy=True), dtype=torch.long),
        )


def load_tokenizer(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    model = create_model(
        "vqhbr",
        pretrained=True,
        pretrained_weight=str(checkpoint_path),
        as_tokenzer=True,
        n_code=8192,
        code_dim=128,
    )
    model.to(device)
    model.eval()
    return model


def entropy_from_counts(counts: np.ndarray) -> tuple[float, float]:
    total = counts.sum()
    if total <= 0:
        return float("nan"), float("nan")
    p = counts[counts > 0].astype(np.float64) / float(total)
    entropy = float(-(p * np.log2(p)).sum())
    perplexity = float(2.0**entropy)
    return entropy, perplexity


def summarize_counts(counts: np.ndarray, top_k: list[int]) -> Dict[str, object]:
    total = int(counts.sum())
    used = int((counts > 0).sum())
    entropy, perplexity = entropy_from_counts(counts)
    sorted_counts = np.sort(counts)[::-1]
    out: Dict[str, object] = {
        "total_valid_tokens": total,
        "used_codes": used,
        "unused_codes": int(len(counts) - used),
        "used_code_fraction": float(used / len(counts)),
        "entropy_bits": entropy,
        "perplexity": perplexity,
        "max_code_fraction": float(sorted_counts[0] / total) if total else float("nan"),
    }
    for k in top_k:
        kk = min(k, len(sorted_counts))
        out[f"top_{k}_fraction"] = float(sorted_counts[:kk].sum() / total) if total else float("nan")
    top_idx = np.argsort(counts)[::-1][:20]
    out["top_codes"] = [{"code": int(i), "count": int(counts[i]), "fraction": float(counts[i] / total)} for i in top_idx if counts[i] > 0]
    return out


def js_divergence(p_counts: np.ndarray, q_counts: np.ndarray) -> float:
    p = p_counts.astype(np.float64)
    q = q_counts.astype(np.float64)
    p = p / max(p.sum(), 1.0)
    q = q / max(q.sum(), 1.0)
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float((a[mask] * np.log2(a[mask] / np.maximum(b[mask], 1e-300))).sum())

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


@torch.inference_mode()
def analyze_one(name: str, qrs_dir: Path, tokenizer: torch.nn.Module, device: torch.device, args: argparse.Namespace) -> dict:
    ds = QRSDataset(qrs_dir, args.limit)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    counts = np.zeros(args.codebook_size, dtype=np.int64)
    qrs_counts = np.load(qrs_dir / "qrs_counts.npy")[: len(ds)] if (qrs_dir / "qrs_counts.npy").exists() else None
    rec_sse = 0.0
    rec_n = 0
    zero_valid_records = 0

    for samples, in_chans, in_times in tqdm(loader, desc=name):
        samples = samples.to(device, non_blocking=True)
        in_chans = in_chans.to(device, non_blocking=True)
        in_times = in_times.to(device, non_blocking=True)
        valid = (in_chans > 0) & (samples.abs().sum(dim=-1) > 0)
        zero_valid_records += int((valid.sum(dim=1) == 0).sum().item())
        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            quantize, code_ids, _ = tokenizer.encode(samples, in_chan_matrix=in_chans, in_time_matrix=in_times)
            rec = tokenizer.decode(quantize, in_chan_matrix=in_chans, in_time_matrix=in_times)
        ids = code_ids.view(samples.shape[0], -1)[valid].detach().cpu().numpy()
        if ids.size:
            counts += np.bincount(ids.astype(np.int64), minlength=args.codebook_size)
        if valid.any():
            diff = (rec.float() - samples.float())[valid]
            rec_sse += float((diff * diff).sum().detach().cpu())
            rec_n += int(diff.numel())

    summary = summarize_counts(counts, args.top_k)
    summary.update(
        {
            "name": name,
            "qrs_dir": str(qrs_dir),
            "records": int(len(ds)),
            "zero_valid_records": int(zero_valid_records),
            "mean_qrs_per_record": float(np.mean(qrs_counts)) if qrs_counts is not None and len(qrs_counts) else float("nan"),
            "valid_token_mean_per_record": float(summary["total_valid_tokens"] / max(len(ds), 1)),
            "reconstruction_mse_valid": float(rec_sse / max(rec_n, 1)),
        }
    )
    return {"summary": summary, "counts": counts}


def main() -> None:
    args = parse_args()
    device = device_from_arg(args.device)
    names = args.name or [Path(p).name for p in args.qrs_dir]
    if len(names) != len(args.qrs_dir):
        raise ValueError("--name must be supplied the same number of times as --qrs-dir")
    tokenizer = load_tokenizer(ROOT / args.tokenizer_checkpoint, device)

    results = {}
    counts_by_name = {}
    for name, qrs_dir in zip(names, args.qrs_dir):
        item = analyze_one(name, ROOT / qrs_dir, tokenizer, device, args)
        results[name] = item["summary"]
        counts_by_name[name] = item["counts"]

    comparisons = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            comparisons[f"{a}_vs_{b}"] = {
                "js_divergence_bits": js_divergence(counts_by_name[a], counts_by_name[b]),
                "overlap_used_codes": int(((counts_by_name[a] > 0) & (counts_by_name[b] > 0)).sum()),
                "a_only_used_codes": int(((counts_by_name[a] > 0) & (counts_by_name[b] == 0)).sum()),
                "b_only_used_codes": int(((counts_by_name[a] == 0) & (counts_by_name[b] > 0)).sum()),
            }

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "tokenizer_checkpoint": str(ROOT / args.tokenizer_checkpoint),
        "device": str(device),
        "limit": int(args.limit),
        "datasets": results,
        "comparisons": comparisons,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
