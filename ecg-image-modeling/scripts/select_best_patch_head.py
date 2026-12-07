#!/usr/bin/env python3
"""Select the best patch-head run by validation mean AUROC."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def score_metrics(metrics: dict, diseases: list[str]) -> float:
    val = metrics.get("val", {})
    keys = [f"{d}_{task}_auroc" for d in diseases for task in ["prevalent", "incident"]]
    return float(np.nanmean([val.get(k, 0.5) for k in keys]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric-dir", default="modeling/outputs/metrics")
    parser.add_argument("--tags", nargs="+", required=True)
    parser.add_argument("--out", default="modeling/outputs/metrics/best_patch_head_selection.json")
    parser.add_argument("--diseases", nargs="+", default=["AF", "IHD"])
    args = parser.parse_args()

    metric_dir = Path(args.metric_dir)
    rows = []
    for tag in args.tags:
        path = metric_dir / f"ecg_patch_head_{tag}_metrics.json"
        if not path.exists():
            rows.append({"tag": tag, "path": str(path), "status": "missing", "score": float("nan")})
            continue
        metrics = json.loads(path.read_text())
        rows.append({"tag": tag, "path": str(path), "status": "ok", "score": score_metrics(metrics, args.diseases)})
    ok = [r for r in rows if r["status"] == "ok"]
    if not ok:
        raise SystemExit(f"No completed metrics found among tags: {args.tags}")
    best = max(ok, key=lambda r: r["score"])
    out = {"best": best, "candidates": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
