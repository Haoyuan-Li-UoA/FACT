#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


TASKS = ["AF_prevalent", "AF_incident", "IHD_prevalent", "IHD_incident"]


def mean_auc(metrics: dict) -> float:
    node = metrics.get("val", metrics)
    vals = [node.get(f"{t}_auroc", float("nan")) for t in TASKS]
    return float(np.nanmean(vals))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--metric-dir", default="modeling/outputs/metrics")
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--out", default="modeling/outputs/metrics/best_score_fusion_head_selection.json")
    args = p.parse_args()
    metric_dir = Path(args.metric_dir)
    candidates = []
    for tag in args.tags:
        path = metric_dir / f"{tag}_metrics.json"
        if not path.exists():
            candidates.append({"tag": tag, "path": str(path), "status": "missing", "score": float("nan")})
            continue
        data = json.loads(path.read_text())
        candidates.append({"tag": tag, "path": str(path), "status": "ok", "score": mean_auc(data)})
    ok = [c for c in candidates if c["status"] == "ok" and np.isfinite(c["score"])]
    if not ok:
        raise SystemExit("No valid fusion-head metrics found")
    best = max(ok, key=lambda x: x["score"])
    out = {"best": best, "candidates": candidates}
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
