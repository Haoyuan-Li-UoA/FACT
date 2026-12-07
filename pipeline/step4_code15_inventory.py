#!/usr/bin/env python3
"""Inventory local CODE-15% archives without extracting large waveforms."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CODE15_RAW = ROOT / "external_data" / "code15_raw"
DEFAULT_INPUTS = [CODE15_RAW / "4916206.zip"]


def run_text(cmd: list[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, check=False, text=True, capture_output=True)
    except FileNotFoundError:
        return 127, ""
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def zipfile_entries(path: Path, limit: int | None = None) -> tuple[list[str], str | None]:
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            return (names[:limit] if limit else names), None
    except Exception as exc:  # noqa: BLE001 - report inventory failures explicitly.
        return [], f"{type(exc).__name__}: {exc}"


def external_entries(path: Path) -> list[str]:
    names: list[str] = []
    code, text = run_text(["zipinfo", "-1", str(path)])
    if code == 0 or text:
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("warning ") or line.startswith("("):
                continue
            if re.search(r"exams(?:_part\d+)?\.(?:zip|hdf5|csv)$", line):
                names.append(line)
    code, text = run_text(["7z", "l", str(path)])
    if code == 0 or text:
        for line in text.splitlines():
            match = re.search(r"\b(exams(?:_part\d+)?\.(?:zip|hdf5|csv))\b", line)
            if match:
                names.append(match.group(1))
    return sorted(set(names))


def strings_hits(path: Path, max_hits: int) -> list[str]:
    try:
        proc = subprocess.Popen(
            ["strings", "-a", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except FileNotFoundError:
        return []
    hits = []
    pattern = re.compile(r"exams(?:_part\d+)?\.(?:zip|hdf5|csv)")
    assert proc.stdout is not None
    for line in proc.stdout:
        for match in pattern.finditer(line):
            hits.append(match.group(0))
        if len(set(hits)) >= max_hits:
            proc.terminate()
            break
    proc.stdout.close()
    proc.wait(timeout=5)
    return sorted(set(hits))


def inspect_path(path: Path, max_hits: int, scan_strings: bool) -> dict:
    info = {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else None,
        "zipfile_error": None,
        "zipfile_entries_sample": [],
        "external_entries": [],
        "strings_hits": [],
        "looks_like_code15": False,
        "notes": [],
    }
    if not path.exists():
        return info

    entries, err = zipfile_entries(path, limit=max_hits)
    info["zipfile_entries_sample"] = entries
    info["zipfile_error"] = err
    info["external_entries"] = external_entries(path)
    info["strings_hits"] = strings_hits(path, max_hits=max_hits) if scan_strings else []

    all_names = set(entries) | set(info["external_entries"]) | set(info["strings_hits"])
    info["looks_like_code15"] = any(name == "exams.csv" for name in all_names) or any(
        re.fullmatch(r"exams_part\d+\.(zip|hdf5)", name) for name in all_names
    )
    if err:
        info["notes"].append("Python zipfile could not read this archive; it may be concatenated, partial, or malformed.")
    if any(name.endswith(".hdf5") for name in all_names):
        info["notes"].append("HDF5 waveform files are present or referenced.")
    if "exams.csv" in all_names:
        info["notes"].append("Metadata file exams.csv is present or visible in embedded strings.")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Inventory local CODE-15% archives.")
    parser.add_argument("inputs", nargs="*", default=[str(p) for p in DEFAULT_INPUTS])
    parser.add_argument("--out", default=str(ROOT / "external_data" / "code15_manifests" / "code15_inventory.json"))
    parser.add_argument("--max-hits", type=int, default=200)
    parser.add_argument(
        "--scan-strings",
        action="store_true",
        help="Scan raw bytes for embedded CODE-15% names. Useful for malformed archives, but slow on large non-CODE zips.",
    )
    args = parser.parse_args()

    report = [inspect_path(Path(p), max_hits=args.max_hits, scan_strings=args.scan_strings) for p in args.inputs]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[code15] wrote {out}")


if __name__ == "__main__":
    main()
