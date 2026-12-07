#!/usr/bin/env python3
"""Standardize ECG signal datasets into shardable model-ready arrays.

Output convention:
  signals: float32 array with shape [N, 12, L]
  ids:     record/exam identifiers aligned with axis 0

The script intentionally separates file-format standardization from numeric
normalization. By default it preserves the native waveform scale and only
standardizes lead order, axis order, shard layout, and manifests.
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

try:
    import h5py
except ImportError as exc:  # pragma: no cover - exercised in runtime envs
    h5py = None
    H5PY_IMPORT_ERROR = exc
else:
    H5PY_IMPORT_ERROR = None


LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


@dataclass
class SignalRecord:
    record_id: str
    signal: np.ndarray
    sample_rate: int
    source_path: str
    source_index: int | str
    metadata: dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["code15", "ukb", "all"], default="all")
    parser.add_argument(
        "--code15-root",
        type=Path,
        default=Path("external_data/code15_raw/extracted"),
        help="Directory containing exams.csv and exams_part*.hdf5.",
    )
    parser.add_argument(
        "--ukb-input",
        type=Path,
        action="append",
        default=[],
        help="UKB XML file, directory of XML files, or zip containing XML files. Can be repeated.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("ecg-signal-modeling/outputs/signal_data"),
    )
    parser.add_argument("--shard-size", type=int, default=2048)
    parser.add_argument("--target-length", type=int, default=None)
    parser.add_argument("--normalize", choices=["none", "per_record_lead_zscore"], default="none")
    parser.add_argument("--ukb-waveform", choices=["strip", "median"], default="strip")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def ensure_h5py() -> None:
    if h5py is None:
        raise RuntimeError(
            "h5py is required for CODE15 HDF5 conversion. "
            "Use the ecdd conda environment or install h5py."
        ) from H5PY_IMPORT_ERROR


def normalize_signal(signal: np.ndarray, mode: str) -> np.ndarray:
    signal = signal.astype(np.float32, copy=False)
    if mode == "none":
        return signal
    if mode == "per_record_lead_zscore":
        mean = signal.mean(axis=-1, keepdims=True)
        std = signal.std(axis=-1, keepdims=True)
        return (signal - mean) / np.maximum(std, 1e-6)
    raise ValueError(f"Unsupported normalize mode: {mode}")


def resample_or_crop(signal: np.ndarray, target_length: int | None) -> np.ndarray:
    if target_length is None or signal.shape[-1] == target_length:
        return signal
    old_len = signal.shape[-1]
    if old_len <= 1:
        out = np.zeros((signal.shape[0], target_length), dtype=np.float32)
        out[:, :old_len] = signal
        return out
    old_x = np.linspace(0.0, 1.0, old_len, dtype=np.float32)
    new_x = np.linspace(0.0, 1.0, target_length, dtype=np.float32)
    return np.vstack([np.interp(new_x, old_x, lead).astype(np.float32) for lead in signal])


def write_shard(
    out_dir: Path,
    dataset: str,
    shard_id: int,
    records: list[SignalRecord],
    root_for_manifest: Path,
) -> list[dict]:
    if not records:
        return []
    shard_dir = out_dir / dataset / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shard_dir / f"{dataset}_signals_{shard_id:05d}.npz"
    signals = np.stack([r.signal for r in records]).astype(np.float32, copy=False)
    ids = np.array([r.record_id for r in records])
    sample_rates = np.array([r.sample_rate for r in records], dtype=np.int32)
    np.savez_compressed(
        shard_path,
        signals=signals,
        ids=ids,
        sample_rates=sample_rates,
        lead_names=np.array(LEADS),
    )
    rel_shard = shard_path.relative_to(root_for_manifest)
    rows = []
    for i, rec in enumerate(records):
        row = {
            "dataset": dataset,
            "record_id": rec.record_id,
            "sample_rate": rec.sample_rate,
            "n_leads": int(rec.signal.shape[0]),
            "n_samples": int(rec.signal.shape[1]),
            "lead_order": ",".join(LEADS),
            "source_path": rec.source_path,
            "source_index": rec.source_index,
            "shard_path": str(rel_shard),
            "shard_index": i,
        }
        row.update(rec.metadata)
        rows.append(row)
    return rows


def flush_records(
    out_dir: Path,
    dataset: str,
    shard_id: int,
    records: list[SignalRecord],
    manifest_rows: list[dict],
) -> int:
    n_records = len(records)
    manifest_rows.extend(write_shard(out_dir, dataset, shard_id, records, out_dir))
    print(f"[{dataset}] wrote shard {shard_id:05d} records={n_records}", flush=True)
    records.clear()
    return shard_id + 1


def convert_code15(args: argparse.Namespace) -> dict:
    ensure_h5py()
    root = args.code15_root
    exams_csv = root / "exams.csv"
    if not exams_csv.exists():
        raise FileNotFoundError(exams_csv)
    out_base = args.out_dir / "code15"
    if out_base.exists() and not args.overwrite and any(out_base.rglob("*.npz")):
        raise FileExistsError(f"{out_base} already contains shards; pass --overwrite to add/overwrite.")
    out_base.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(exams_csv)
    meta_by_exam = meta.set_index("exam_id", drop=False)
    hdf5_files = sorted(root.glob("exams_part*.hdf5"))
    manifest_rows: list[dict] = []
    records: list[SignalRecord] = []
    shard_id = 0
    seen = 0

    for hdf5_path in hdf5_files:
        with h5py.File(hdf5_path, "r") as f:
            exam_ids = f["exam_id"][:]
            tracings = f["tracings"]
            for row_idx, exam_id in enumerate(exam_ids):
                if args.max_records is not None and seen >= args.max_records:
                    break
                signal = np.asarray(tracings[row_idx], dtype=np.float32).T
                signal = resample_or_crop(signal, args.target_length)
                signal = normalize_signal(signal, args.normalize)
                if int(exam_id) in meta_by_exam.index:
                    m = meta_by_exam.loc[int(exam_id)].to_dict()
                else:
                    m = {}
                records.append(
                    SignalRecord(
                        record_id=str(int(exam_id)),
                        signal=signal,
                        sample_rate=400,
                        source_path=str(hdf5_path),
                        source_index=int(row_idx),
                        metadata={
                            "patient_id": m.get("patient_id"),
                            "trace_file": m.get("trace_file", hdf5_path.name),
                            "age": m.get("age"),
                            "is_male": m.get("is_male"),
                            "AF": m.get("AF"),
                            "death": m.get("death"),
                            "timey": m.get("timey"),
                            "normal_ecg": m.get("normal_ecg"),
                            "native_units": "CODE15 native float32",
                        },
                    )
                )
                seen += 1
                if len(records) >= args.shard_size:
                    if args.dry_run:
                        records.clear()
                        shard_id += 1
                    else:
                        shard_id = flush_records(args.out_dir, "code15", shard_id, records, manifest_rows)
            if args.max_records is not None and seen >= args.max_records:
                break

    if records and not args.dry_run:
        shard_id = flush_records(args.out_dir, "code15", shard_id, records, manifest_rows)

    if not args.dry_run:
        manifest = pd.DataFrame(manifest_rows)
        manifest.to_csv(out_base / "manifest.csv", index=False)
    summary = {
        "dataset": "code15",
        "input_root": str(root),
        "records_seen": seen,
        "shards_written": 0 if args.dry_run else shard_id,
        "output_dir": str(out_base),
        "signal_shape": "[N, 12, L]",
        "sample_rate_hz": 400,
        "target_length": args.target_length,
        "normalize": args.normalize,
        "dry_run": args.dry_run,
    }
    if not args.dry_run:
        (out_base / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def iter_ukb_xml_inputs(inputs: list[Path]) -> Iterable[tuple[str, bytes]]:
    for path in inputs:
        if path.is_dir():
            for xml_path in sorted(path.rglob("*.xml")):
                yield str(xml_path), xml_path.read_bytes()
        elif path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as zf:
                for name in sorted(zf.namelist()):
                    if name.lower().endswith(".xml"):
                        yield f"{path}!{name}", zf.read(name)
        elif path.suffix.lower() == ".xml":
            yield str(path), path.read_bytes()


def first_text(parent: ET.Element, tag: str) -> str | None:
    elem = parent.find(tag)
    if elem is None or elem.text is None:
        return None
    return elem.text.strip()


def parse_int_list(text: str) -> np.ndarray:
    compact = re.sub(r"\s+", "", text or "")
    if not compact:
        return np.array([], dtype=np.float32)
    return np.fromstring(compact, sep=",", dtype=np.float32)


def extract_ukb_eid(source_path: str, root: ET.Element) -> str:
    name = Path(source_path.split("!")[-1]).name
    match = re.match(r"(\d+)", name)
    if match:
        return match.group(1)
    pid = root.find(".//PatientInfo/PID")
    if pid is not None and pid.text:
        return pid.text.strip()
    return Path(name).stem


def parse_ukb_xml(source_path: str, data: bytes, waveform: str, target_length: int | None, normalize: str) -> SignalRecord:
    root = ET.fromstring(data)
    container_tag = "StripData" if waveform == "strip" else "MedianSamples"
    container = root.find(f".//{container_tag}")
    if container is None:
        raise ValueError(f"No {container_tag} found in {source_path}")
    sample_rate = int(float(first_text(container, "SampleRate") or 500))
    expected_count = first_text(container, "ChannelSampleCountTotal")
    expected_n = int(expected_count) if expected_count else None
    lead_arrays = {}
    for elem in container.findall("WaveformData"):
        lead = elem.attrib.get("lead")
        if lead in LEADS:
            lead_arrays[lead] = parse_int_list(elem.text or "")
    missing = [lead for lead in LEADS if lead not in lead_arrays]
    if missing:
        raise ValueError(f"Missing leads in {source_path}: {missing}")
    lengths = [len(lead_arrays[lead]) for lead in LEADS]
    n = expected_n or min(lengths)
    n = min(n, min(lengths))
    signal = np.vstack([lead_arrays[lead][:n] for lead in LEADS]).astype(np.float32)
    signal = resample_or_crop(signal, target_length)
    signal = normalize_signal(signal, normalize)
    eid = extract_ukb_eid(source_path, root)
    date_parts = {
        "ecg_year": first_text(root, ".//ObservationDateTime/Year"),
        "ecg_month": first_text(root, ".//ObservationDateTime/Month"),
        "ecg_day": first_text(root, ".//ObservationDateTime/Day"),
    }
    metadata = {
        "eid": eid,
        "waveform": waveform,
        "native_units": "UKB XML native integer amplitude",
        **date_parts,
    }
    return SignalRecord(
        record_id=eid,
        signal=signal,
        sample_rate=sample_rate,
        source_path=source_path,
        source_index=waveform,
        metadata=metadata,
    )


def convert_ukb(args: argparse.Namespace) -> dict:
    inputs = args.ukb_input or [Path("alldata.zip")]
    out_base = args.out_dir / "ukb"
    if out_base.exists() and not args.overwrite and any(out_base.rglob("*.npz")):
        raise FileExistsError(f"{out_base} already contains shards; pass --overwrite to add/overwrite.")
    out_base.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict] = []
    records: list[SignalRecord] = []
    shard_id = 0
    seen = 0
    skipped = []

    for source_path, data in iter_ukb_xml_inputs(inputs):
        if args.max_records is not None and seen >= args.max_records:
            break
        try:
            rec = parse_ukb_xml(source_path, data, args.ukb_waveform, args.target_length, args.normalize)
        except Exception as exc:  # keep conversion moving on one bad XML
            skipped.append({"source_path": source_path, "error": repr(exc)})
            continue
        records.append(rec)
        seen += 1
        if len(records) >= args.shard_size:
            if args.dry_run:
                records.clear()
                shard_id += 1
            else:
                shard_id = flush_records(args.out_dir, "ukb", shard_id, records, manifest_rows)

    if records and not args.dry_run:
        shard_id = flush_records(args.out_dir, "ukb", shard_id, records, manifest_rows)

    if not args.dry_run:
        pd.DataFrame(manifest_rows).to_csv(out_base / "manifest.csv", index=False)
        pd.DataFrame(skipped).to_csv(out_base / "skipped.csv", index=False)
    summary = {
        "dataset": "ukb",
        "inputs": [str(p) for p in inputs],
        "records_seen": seen,
        "records_skipped": len(skipped),
        "shards_written": 0 if args.dry_run else shard_id,
        "output_dir": str(out_base),
        "signal_shape": "[N, 12, L]",
        "waveform": args.ukb_waveform,
        "target_length": args.target_length,
        "normalize": args.normalize,
        "dry_run": args.dry_run,
    }
    if not args.dry_run:
        (out_base / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    if args.dataset in {"code15", "all"}:
        summaries.append(convert_code15(args))
    if args.dataset in {"ukb", "all"}:
        summaries.append(convert_ukb(args))
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
