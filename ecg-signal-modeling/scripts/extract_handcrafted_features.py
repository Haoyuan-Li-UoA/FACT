#!/usr/bin/env python3
"""Extract 408 handcrafted ECG waveform features from UKB XML (MedianSamples).

This is NOT ECGFounder embedding extraction.
ECGFounder features: scripts/extract_ecgfounder_features.py
Full design rationale: docs/ecg_handcrafted_features.md

Pipeline
--------
  Input : <MedianSamples> in UKB ECG XML (600 samples, 500 Hz, 5 µV/LSB)
  Step 1: Convert LSB → mV  (× resolution, typically 0.005 mV/LSB)
  Step 2: Baseline removal  (Butterworth highpass 0.5 Hz, per lead)
  Step 3: Fiducial detection (hybrid: global XML for timing, per-lead for peaks)
  Step 4: Compute 12 leads × 34 features = 408 features
  Step 5: (Optional) validate against rest_2_dwt.csv / rest_3_dwt.csv

Known limitations (see docs/ecg_handcrafted_features.md for detail)
--------------------------------------------------------------------
  - R_Peaks  : r ≈ 0.29 vs reference (likely different input signal in ref)
  - T_Area   : bias +6.3 mm² (HP filter vs DWT amplitude mismatch)
  - Angles   : negative correlation (sensitive to exact fiducial positions)
  - QRS_Interval : same value for all 12 leads (global XML fiducial)

Usage
-----
  # From Peng_Thesis/ root:
  conda run -n ecdd python ecg-signal-modeling/scripts/extract_handcrafted_features.py \\
      --from-zip \\
      --eid-file /path/to/eids.txt \\
      --out-csv ecg-signal-modeling/outputs/features/handcrafted_features.csv

  # Validate against reference:
  conda run -n ecdd python ecg-signal-modeling/scripts/extract_handcrafted_features.py \\
      --from-zip \\
      --eid-file /path/to/eids.txt \\
      --out-csv ecg-signal-modeling/outputs/features/handcrafted_features.csv \\
      --ref-csv "ukb_ecg_row/ECG心电图指标提取说明/rest_2_dwt.csv"
"""
from __future__ import annotations
import argparse
import re
import warnings
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

warnings.filterwarnings("ignore")

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS          = 500    # Hz
MV_PER_LSB  = 5e-3  # 5 µV/LSB → mV (fallback if XML Resolution missing)

PAPER_SPEED_MMS = 25.0   # mm/s  (for area formula)
GAIN_MMMV       = 10.0   # mm/mV (for area formula)


# ─────────────────────────────────────────────────────────────────────────────
# XML parsing
# ─────────────────────────────────────────────────────────────────────────────

def _parse_int_list(text: str) -> np.ndarray:
    compact = re.sub(r"\s+", "", text or "")
    return np.fromstring(compact, sep=",", dtype=float) if compact else np.array([], dtype=float)


def _extract_eid(name: str) -> int:
    m = re.match(r"(\d+)", name)
    return int(m.group(1)) if m else -1


def parse_record(data: bytes) -> dict | None:
    """Parse one UKB XML; return dict with signals (12,N) and global fiducials."""
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return None

    ms = root.find(".//MedianSamples")
    if ms is None:
        return None

    res_el = ms.find("Resolution")
    resolution = float(res_el.text) * 1e-3 if res_el is not None else MV_PER_LSB

    lead_data: dict[str, np.ndarray] = {}
    for el in ms.findall("WaveformData"):
        lead = el.attrib.get("lead")
        if lead in LEADS:
            lead_data[lead] = _parse_int_list(el.text) * resolution

    if len(lead_data) < 12:
        return None

    n = min(len(lead_data[l]) for l in LEADS)
    signals = np.vstack([lead_data[l][:n] for l in LEADS])   # (12, N)

    def ms_to_samp(tag: str) -> int | None:
        el = root.find(f".//RestingECGMeasurements/{tag}")
        return int(round(float(el.text) * FS / 1000)) if (el is not None and el.text) else None

    def ms_val(tag: str) -> float | None:
        el = root.find(f".//RestingECGMeasurements/{tag}")
        return float(el.text) if (el is not None and el.text) else None

    return {
        "signals":  signals,
        "n_samples": n,
        "p_onset":  ms_to_samp("POnset"),
        "p_offset": ms_to_samp("POffset"),
        "q_onset":  ms_to_samp("QOnset"),
        "q_offset": ms_to_samp("QOffset"),
        "t_offset": ms_to_samp("TOffset"),
        "rr_ms":    ms_val("RRInterval"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Baseline removal
# ─────────────────────────────────────────────────────────────────────────────

def baseline_remove(sig: np.ndarray, cutoff: float = 0.5) -> np.ndarray:
    """3rd-order Butterworth highpass at 0.5 Hz — removes drift, preserves P/T waves.

    DWT (db4 level-6, cutoff ~3.9 Hz) was tried first but attenuated P/T wave
    amplitude by ~40%, reducing T_Peaks correlation from r=0.76 to r=0.35.
    """
    b, a = butter(3, cutoff / (FS / 2), btype="high")
    return filtfilt(b, a, sig)


# ─────────────────────────────────────────────────────────────────────────────
# Fiducial detection
# ─────────────────────────────────────────────────────────────────────────────

def _safe(idx: float, lo: int, hi: int) -> int:
    return max(lo, min(int(round(idx)), hi - 1))


def detect_fiducials(sig: np.ndarray, gf: dict) -> dict:
    """Detect P/Q/R/S/T fiducials using a hybrid global/per-lead strategy.

    Global XML fiducials (QOnset, QOffset, …) are used for all TIMING features
    (QRS_Interval, PR_Segment, ST_Segment, QT_Interval, Bazetts_QT_Interval).
    Per-lead threshold detection is used only for PEAK POSITIONS (Q/R/S/T peaks).

    T onset is anchored to the global QRS offset (not the per-lead J point) to
    prevent cascading bias in ST_Segment, T_Segment, T_Area, and angle features.
    """
    n = len(sig)
    p_on  = _safe(gf.get("p_onset")  or 100, 0, n)
    p_off = _safe(gf.get("p_offset") or 160, 0, n)
    q_on  = _safe(gf.get("q_onset")  or 200, 0, n)   # global QRS onset
    q_off = _safe(gf.get("q_offset") or 260, 0, n)   # global QRS offset = global J
    t_off = _safe(gf.get("t_offset") or 420, 0, n)   # global T offset

    # ── QRS peaks (per-lead) within global [q_on, q_off] ──────────────────────
    qrs_seg = sig[q_on: q_off + 1]

    if len(qrs_seg) < 3:
        r_idx = _safe((q_on + q_off) // 2, 0, n)
        q_pk  = q_on
        s_pk  = q_off
        j_idx = q_off
    else:
        # R peak: largest absolute deflection, sign preserved (aVR, V1 can be negative)
        r_local    = int(np.argmax(np.abs(qrs_seg)))
        r_idx      = _safe(q_on + r_local, 0, n)
        r_amp      = abs(sig[r_idx])
        qrs_thresh = max(r_amp * 0.10, 0.02)

        # Locate S peak first (needed as anchor for J-point scan)
        post_r_full = sig[r_idx: q_off + 1]
        s_pk_tmp    = _safe(r_idx + int(np.argmin(post_r_full)), 0, n)

        # Per-lead J point: scan right from S peak until |sig| ≤ threshold.
        # Scanning from S rather than R avoids false trigger on R→S zero-crossing.
        j_idx = q_off
        if r_amp > 0.02:
            for i in range(max(s_pk_tmp, r_idx), min(q_off + 1, n)):
                if abs(sig[i]) <= qrs_thresh:
                    j_idx = i
                    break

        q_pk = _safe(q_on + int(np.argmin(sig[q_on: r_idx + 1])), 0, n)
        s_pk = _safe(r_idx + int(np.argmin(sig[r_idx: j_idx + 1])), 0, n)

    # ── P peak (within global P window) ───────────────────────────────────────
    p_seg = sig[p_on: p_off + 1]
    p_pk  = (_safe(p_on + int(np.argmax(np.abs(p_seg))), 0, n)
             if len(p_seg) > 0 else _safe((p_on + p_off) // 2, 0, n))

    # ── T wave (anchored to global J = q_off) ─────────────────────────────────
    t_on  = q_off   # start T search from global J (avoids per-lead J bias)

    t_seg = sig[t_on: t_off + 1]
    if len(t_seg) > 0:
        t_local = int(np.argmax(np.abs(t_seg)))
        t_pk    = _safe(t_on + t_local, 0, n)
        t_amp   = abs(sig[t_pk])

        # Refine T onset: first point ≥ 10% of T peak
        t_thresh_on = t_amp * 0.10
        if t_thresh_on > 0.005:
            for i in range(t_on, t_pk + 1):
                if abs(sig[i]) >= t_thresh_on:
                    t_on = i
                    break

        # Refine T offset: first sustained (20 ms) drop below 5% of T peak.
        # Sustained criterion prevents late detection from residual oscillation.
        t_thresh_off = t_amp * 0.05
        sustain      = max(1, int(0.020 * FS))
        if t_thresh_off > 0.003:
            t_off_refined = t_pk
            for i in range(t_pk, min(t_off - sustain + 2, n)):
                if all(abs(sig[j]) < t_thresh_off
                       for j in range(i, min(i + sustain, n))):
                    t_off_refined = max(i - 1, t_pk)
                    break
            else:
                for i in range(t_pk, min(t_off + 1, n)):
                    if abs(sig[i]) >= t_thresh_off:
                        t_off_refined = i
            t_off = t_off_refined
    else:
        t_pk = _safe((t_on + t_off) // 2, 0, n)

    return {
        # Per-lead peak positions (amplitude features)
        "p_on":  p_on,  "p_pk": p_pk,  "p_off": p_off,
        "q_pk":  q_pk,
        "r_idx": r_idx,
        "s_pk":  s_pk,  "j_idx": j_idx,
        "t_on":  t_on,  "t_pk": t_pk,  "t_off": t_off,
        # Global timing boundaries (interval / segment features)
        "q_on_g": q_on,   # global QRS onset
        "j_g":    q_off,  # global J = QRS offset
    }


# ─────────────────────────────────────────────────────────────────────────────
# Feature computation  (34 features per lead)
# ─────────────────────────────────────────────────────────────────────────────

def compute_features(sig: np.ndarray, fid: dict, rr_s: float) -> dict:
    """Return dict of 34 scalar features for one lead."""
    n = len(sig)

    def a(idx: int) -> float:
        return float(sig[_safe(idx, 0, n)])

    def dur(i0: int, i1: int) -> float:
        return abs(int(i1) - int(i0)) / FS

    # Per-lead positions (for amplitude features)
    p_on, p_pk, p_off = fid["p_on"], fid["p_pk"], fid["p_off"]
    q_pk  = fid["q_pk"]
    r     = fid["r_idx"]
    s_pk  = fid["s_pk"]
    j     = fid["j_idx"]          # per-lead J: used only for S_Offsets amplitude
    t_on, t_pk, t_off = fid["t_on"], fid["t_pk"], fid["t_off"]

    # Global timing boundaries (for all interval / segment calculations)
    q_on_g = fid["q_on_g"]
    j_g    = fid["j_g"]

    p_w = dur(p_on, p_off)
    t_w = dur(t_on, t_off)
    qt  = dur(q_on_g, t_off)
    qtc = qt / np.sqrt(rr_s) if rr_s > 0 else float("nan")

    j80  = _safe(j_g + int(0.080 * FS), 0, n)
    j160 = _safe(j_g + int(0.160 * FS), 0, n)

    def qrt(lo: int, hi: int, frac: float) -> float:
        return a(int(lo + frac * (hi - lo)))

    def angle(on: int, pk: int, off: int) -> float:
        dt1, da1 = (pk - on) / FS, a(pk) - a(on)
        dt2, da2 = (off - pk) / FS, a(off) - a(pk)
        v1 = np.array([dt1, da1]); v2 = np.array([dt2, da2])
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 == 0 or n2 == 0:
            return float("nan")
        return float(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)))

    def st_angle() -> float:
        dt1, da1 = (j_g - s_pk) / FS, a(j_g) - a(s_pk)
        dt2, da2 = (j80 - j_g) / FS,  a(j80) - a(j_g)
        v1 = np.array([dt1, da1]); v2 = np.array([dt2, da2])
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 == 0 or n2 == 0:
            return float("nan")
        return float(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)))

    p_area = 0.5 * p_w * PAPER_SPEED_MMS * (a(p_pk) - 0.5 * (a(p_on) + a(p_off))) * GAIN_MMMV
    t_area = 0.5 * t_w * PAPER_SPEED_MMS * (a(t_pk) - 0.5 * (a(t_on) + a(t_off))) * GAIN_MMMV

    return {
        # Amplitudes (mV) — at fiducial positions
        "P_Onsets":            a(p_on),
        "P_Offsets":           a(p_off),
        "P_Peaks":             a(p_pk),
        "Q_Onsets":            a(q_on_g),
        "Q_Peaks":             a(q_pk),
        "R_Peaks":             a(r),
        "S_Peaks":             a(s_pk),
        "S_Offsets":           a(j_g),
        "T_Onsets":            a(t_on),
        "T_Peaks":             a(t_pk),
        "T_Offsets":           a(t_off),
        "J80":                 a(j80),
        "J160":                a(j160),
        "ST_Elevation":        a(j_g),
        # Timing (s) — all use global fiducials
        "ST_Segment":          dur(j_g, t_off),
        "P_Segment":           p_w,
        "QRS_Interval":        dur(q_on_g, j_g),
        "PR_Segment":          dur(p_on, q_on_g),
        "T_Segment":           t_w,
        "QT_Interval":         qt,
        "RR_Interval":         rr_s,
        "Bazetts_QT_Interval": qtc,
        # Area (mm²)
        "P_Area":              p_area,
        "T_Area":              t_area,
        # Quarter-point amplitudes
        "P_1/4":               qrt(p_on, p_off, 0.25),
        "P_2/4":               qrt(p_on, p_off, 0.50),
        "P_3/4":               qrt(p_on, p_off, 0.75),
        "T_1/4":               qrt(t_on, t_off, 0.25),
        "T_2/4":               qrt(t_on, t_off, 0.50),
        "T_3/4":               qrt(t_on, t_off, 0.75),
        # Angles (rad)
        "ST_Degree":           st_angle(),
        "R_Degree":            angle(q_on_g, r, j_g),
        "T_Degree":            angle(t_on, t_pk, t_off),
        "P_Degree":            angle(p_on, p_pk, p_off),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Record-level processor
# ─────────────────────────────────────────────────────────────────────────────

def process_record(data: bytes, eid: int, verbose: bool = False) -> dict | None:
    """XML bytes → flat feature dict (408 features + eid), or None on failure."""
    parsed = parse_record(data)
    if parsed is None:
        if verbose:
            print(f"  [SKIP] eid={eid}: parse failed")
        return None

    signals = parsed["signals"]
    rr_s    = (parsed["rr_ms"] or 1000.0) / 1000.0
    gf      = {k: parsed[k] for k in ("p_onset", "p_offset", "q_onset", "q_offset", "t_offset")}

    signals_den = np.vstack([baseline_remove(signals[i]) for i in range(12)])

    row = {"eid": eid}
    for li, lead in enumerate(LEADS):
        fids = detect_fiducials(signals_den[li], gf)
        feats = compute_features(signals_den[li], fids, rr_s)
        for k, v in feats.items():
            row[f"{lead}_{k}"] = v

    return row


# ─────────────────────────────────────────────────────────────────────────────
# Source iterators
# ─────────────────────────────────────────────────────────────────────────────

def iter_xml_dir(xml_dir: Path):
    """Yield (eid, filename, bytes) for all *.xml in a directory."""
    for xf in sorted(xml_dir.glob("*.xml")):
        yield _extract_eid(xf.name), xf.name, xf.read_bytes()


def iter_zip(zip_path: Path, eids: list[int] | None = None):
    """Yield (eid, name, bytes) for instance-2 XMLs from alldata.zip."""
    wanted = set(eids) if eids else None
    with zipfile.ZipFile(str(zip_path)) as zf:
        for name in zf.namelist():
            if "(1)" in name or not name.endswith(".xml"):
                continue
            m = re.match(r"(\d+)_20205_2_0\.xml", name)
            if not m:
                continue
            eid = int(m.group(1))
            if wanted and eid not in wanted:
                continue
            yield eid, name, zf.read(name)


# ─────────────────────────────────────────────────────────────────────────────
# Validation helper
# ─────────────────────────────────────────────────────────────────────────────

def validate(df_pred: pd.DataFrame, ref_csv: Path) -> None:
    ref2 = pd.read_csv(ref_csv)
    ref3 = ref_csv.parent / "rest_3_dwt.csv"
    ref  = (pd.concat([ref2, pd.read_csv(ref3)]).drop_duplicates("eid")
            if ref3.exists() else ref2)

    feat_cols = [c for c in df_pred.columns if c != "eid" and c in ref.columns]
    merged = df_pred[["eid"] + feat_cols].merge(
        ref[["eid"] + feat_cols], on="eid", suffixes=("_pred", "_ref"))
    print(f"\n── Validation vs reference CSV ──  Matched: {len(merged)} subjects")

    errors: dict[str, float] = {}
    for c in feat_cols:
        yp = merged[f"{c}_pred"].values.astype(float)
        yr = merged[f"{c}_ref"].values.astype(float)
        mask = ~(np.isnan(yp) | np.isnan(yr))
        if mask.sum():
            errors[c] = float(np.mean(np.abs(yp[mask] - yr[mask])))

    def grp(feats: list[str], unit: str) -> None:
        feats = [f for f in feats if f in errors]
        if not feats:
            return
        vals = [errors[k] for k in feats]
        print(f"\n  [{unit}]  n={len(feats)}")
        print(f"    mean={np.mean(vals):.5f}  median={np.median(vals):.5f}  max={np.max(vals):.5f}")
        for f in sorted(feats, key=errors.__getitem__, reverse=True)[:5]:
            print(f"    {f:42s} {errors[f]:.5f}")

    grp([k for k in errors if any(k.endswith(s) for s in
         ["_Onsets","_Offsets","_Peaks","J80","J160","ST_Elevation","_1/4","_2/4","_3/4"])],
        "Amplitude / mV")
    grp([k for k in errors if any(k.endswith(s) for s in
         ["_Segment","_Interval","Bazetts_QT_Interval"])],
        "Time / s")
    grp([k for k in errors if k.endswith("_Area")],  "Area / mm²")
    grp([k for k in errors if k.endswith("_Degree")], "Angle / rad")

    all_v = list(errors.values())
    print(f"\n  Overall MAE ({len(all_v)} features, {len(merged)} subjects): "
          f"mean={np.mean(all_v):.5f}  median={np.median(all_v):.5f}")

    if not merged.empty:
        row = merged.iloc[0]
        print(f"\n  ── Key features (eid={int(row['eid'])}) ──")
        for c in ["I_R_Peaks","II_R_Peaks","II_P_Peaks","II_T_Peaks",
                  "II_QRS_Interval","II_RR_Interval","II_QT_Interval","II_P_Segment"]:
            if f"{c}_pred" in merged.columns:
                print(f"    {c:30s}  pred={row[f'{c}_pred']:+.5f}  "
                      f"ref={row[f'{c}_ref']:+.5f}  Δ={abs(row[f'{c}_pred']-row[f'{c}_ref']):.5f}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    # ROOT = Peng_Thesis/  (this script lives at ecg-signal-modeling/scripts/)
    ROOT = Path(__file__).resolve().parents[2]

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--xml-dir",  type=Path,
                        default=ROOT / "questionable_data/ecg_raw_data",
                        help="Directory of standalone XML files (quick test)")
    parser.add_argument("--zip-path", type=Path,
                        default=ROOT / "alldata.zip",
                        help="alldata.zip with full UKB ECG XMLs (instance 2)")
    parser.add_argument("--from-zip", action="store_true",
                        help="Read from alldata.zip instead of --xml-dir")
    parser.add_argument("--eids",     nargs="*", type=int,
                        help="Specific EIDs (all if omitted)")
    parser.add_argument("--eid-file", type=Path,
                        help="Text file with one EID per line")
    parser.add_argument("--ref-csv",  type=Path,
                        default=ROOT / "ukb_ecg_row/ECG心电图指标提取说明/rest_2_dwt.csv",
                        help="Reference CSV for validation (rest_2_dwt.csv)")
    parser.add_argument("--out-csv",  type=Path,
                        default=Path(__file__).resolve().parents[1]
                                / "outputs/features/handcrafted_features.csv",
                        help="Output CSV path")
    parser.add_argument("--validate-only", action="store_true",
                        help="Skip extraction; validate existing --out-csv against ref")
    parser.add_argument("--verbose",  action="store_true")
    args = parser.parse_args()

    if args.validate_only and args.out_csv.exists():
        validate(pd.read_csv(args.out_csv), args.ref_csv)
        return

    eids: list[int] | None = args.eids
    if args.eid_file and args.eid_file.exists():
        eids = [int(x.strip()) for x in args.eid_file.read_text().splitlines() if x.strip()]

    if args.from_zip and args.zip_path.exists():
        source = iter_zip(args.zip_path, eids)
        print(f"Source: {args.zip_path}")
    else:
        source = iter_xml_dir(args.xml_dir)
        print(f"Source: {args.xml_dir}")

    rows = []
    for eid, name, data in source:
        if args.verbose:
            print(f"  eid={eid}  {name}")
        row = process_record(data, eid, verbose=args.verbose)
        if row:
            rows.append(row)

    if not rows:
        print("No records produced.")
        return

    df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"\nSaved → {args.out_csv}  ({len(df)} subjects, {df.shape[1]-1} features)")

    if args.ref_csv.exists():
        validate(df, args.ref_csv)


if __name__ == "__main__":
    main()
