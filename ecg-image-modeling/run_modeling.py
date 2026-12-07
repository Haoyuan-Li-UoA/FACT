#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


STEPS = {
    "manifests": ROOT / "modeling/scripts/build_manifests.py",
    "audit": ROOT / "modeling/scripts/audit_clinical_leakage.py",
    "clinical": ROOT / "modeling/scripts/train_clinical_multitask.py",
    "ecg": ROOT / "modeling/scripts/train_ecg_baseline.py",
    "fusion": ROOT / "modeling/scripts/train_fusion.py",
}

# Extra flags forwarded to specific steps.
STEP_EXTRA_FLAGS: dict[str, list[str]] = {
    "manifests": [],
}


def run_step(name: str, config: Path, extra_flags: list[str] | None = None) -> None:
    script = STEPS[name]
    cmd = [sys.executable, str(script), "--config", str(config)]
    cmd += STEP_EXTRA_FLAGS.get(name, [])
    if extra_flags:
        cmd += extra_flags
    print(f"[modeling] running {name}: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run model-side ECDD pipeline steps.")
    parser.add_argument(
        "--config",
        default=str(ROOT / "modeling/configs/default.yaml"),
        help="Modeling config YAML.",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        default=["manifests"],
        choices=["all", "clinical-only", *STEPS.keys()],
        help=(
            "Steps to run. 'all' = manifests audit clinical ecg fusion; "
            "'clinical-only' = manifests audit clinical."
        ),
    )
    parser.add_argument(
        "--allow-missing-images",
        action="store_true",
        help="Pass --allow-missing-images to the manifests step.",
    )
    args = parser.parse_args()

    config = Path(args.config)
    steps = list(args.steps)
    if "all" in steps:
        steps = ["manifests", "audit", "clinical", "ecg", "fusion"]
    elif "clinical-only" in steps:
        steps = ["manifests", "audit", "clinical"]

    manifest_flags = ["--allow-missing-images"] if args.allow_missing_images else []

    for step in steps:
        flags = manifest_flags if step == "manifests" else None
        run_step(step, config, extra_flags=flags)


if __name__ == "__main__":
    main()
