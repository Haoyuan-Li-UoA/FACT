#!/usr/bin/env python3
"""[MOVED] Use ecg-signal-modeling/scripts/extract_handcrafted_features.py instead.

Reproduce ECG feature extraction (rest_2_dwt / rest_3_dwt).

Pipeline:
  Input : MedianSamples in UKB XML (600 samples, 500 Hz, 5 uV/LSB)
  Step 1: Convert LSB → mV (× 0.005)
  Step 2: Baseline removal (Butterworth highpass at 0.5 Hz)
  Step 3: Use global XML fiducials (POnset/POffset/QOnset/QOffset/TOffset) as
          search windows for each wave per lead
  Step 4: Compute 12 leads × 34 features = 408 features
  Step 5: Validate against rest_2_dwt.csv and rest_3_dwt.csv

Usage:
  conda run -n ecdd python pipeline/extract_ecg_features.py \\
      [--xml-dir questionable_data/ecg_raw_data] \\
      [--zip-path alldata.zip] \\
      [--ref-csv ukb_ecg_row/ECG心电图指标提取说明/rest_2_dwt.csv]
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

LEADS = ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]
FS    = 500        # Hz
MV_PER_LSB = 5e-3  # 5 µV/LSB → mV

PAPER_SPEED_MMS = 25.0   # mm/s  (for area formula)
GAIN_MMMV       = 10.0   # mm/mV (for area formula)


# ─────────────────────────────────────────────────────────────────────────────
# XML parsing helpers
# ─────────────────────────────────────────────────────────────────────────────

def parse_int_list(text: str) -> np.ndarray:
    compact = re.sub(r"\s+", "", text or "")
    return np.fromstring(compact, sep=",", dtype=float) if compact else np.array([], dtype=float)


def extract_eid(name: str) -> int:
    m = re.match(r"(\d+)", name)
    return int(m.group(1)) if m else -1


def parse_record(data: bytes) -> dict | None:
    """Parse one UKB XML and return signals + fiducials."""
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return None

    ms = root.find(".//MedianSamples")
    if ms is None:
        return None

    res_el = ms.find("Resolution")
    resolution = float(res_el.text) * 1e-3 if res_el is not None else MV_PER_LSB  # mV/LSB

    lead_data: dict[str, np.ndarray] = {}
    for el in ms.findall("WaveformData"):
        lead = el.attrib.get("lead")
        if lead in LEADS:
            lead_data[lead] = parse_int_list(el.text) * resolution

    if len(lead_data) < 12:
        return None

    n = min(len(lead_data[l]) for l in LEADS)
    signals = np.vstack([lead_data[l][:n] for l in LEADS])  # (12, n)

    # Global fiducials from RestingECGMeasurements (ms → sample index)
    def ms_to_samp(tag: str) -> int | None:
        el = root.find(f".//RestingECGMeasurements/{tag}")
        return int(round(float(el.text) * FS / 1000)) if (el is not None and el.text) else None

    def ms_val(tag: str) -> float | None:
        el = root.find(f".//RestingECGMeasurements/{tag}")
        return float(el.text) if (el is not None and el.text) else None

    return {
        "signals":    signals,
        "n_samples":  n,
        # Global fiducial sample indices (relative to beat start = 0)
        "p_onset":    ms_to_samp("POnset"),
        "p_offset":   ms_to_samp("POffset"),
        "q_onset":    ms_to_samp("QOnset"),
        "q_offset":   ms_to_samp("QOffset"),
        "t_offset":   ms_to_samp("TOffset"),
        # Raw ms values for timing features
        "rr_ms":      ms_val("RRInterval"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Baseline removal
# ─────────────────────────────────────────────────────────────────────────────

def baseline_remove(sig: np.ndarray, cutoff: float = 0.5) -> np.ndarray:
    """Remove baseline drift below 0.5 Hz with a 3rd-order Butterworth highpass.

    The previous DWT approach (db4 level-6) cut off at ~3.9 Hz, which distorted
    P- and T-wave amplitudes. A simple 0.5 Hz highpass preserves cardiac
    waveform morphology while still removing slow drift.
    """
    b, a = butter(3, cutoff / (FS / 2), btype="high")
    return filtfilt(b, a, sig)


# ─────────────────────────────────────────────────────────────────────────────
# Wave fiducial detection (per lead, on the median beat)
# ─────────────────────────────────────────────────────────────────────────────

def safe(idx: float, lo: int, hi: int) -> int:
    return max(lo, min(int(round(idx)), hi - 1))


def detect_fiducials(sig: np.ndarray, gf: dict) -> dict:
    """Detect P/Q/R/S/T fiducials for one lead.

    Strategy (hybrid):
      - Global XML fiducials (p_onset/q_onset/q_offset/t_offset) define the
        search windows and are stored as q_on_g / j_g for use in TIMING
        features (QRS_Interval, PR_Segment, ST_Segment, QT_Interval …).
      - Per-lead threshold detection refines Q/R/S peak POSITIONS within those
        windows. These only affect AMPLITUDE features (Q_Peaks, R_Peaks …).
      - T boundaries are anchored to j_g (global J) to avoid cascading bias
        in ST_Segment, T_Segment, T_Area, and angle features.
    """
    n = len(sig)
    p_on  = safe(gf.get("p_onset")  or 100, 0, n)
    p_off = safe(gf.get("p_offset") or 160, 0, n)
    q_on  = safe(gf.get("q_onset")  or 200, 0, n)   # global QRS onset
    q_off = safe(gf.get("q_offset") or 260, 0, n)   # global QRS offset = global J
    t_off = safe(gf.get("t_offset") or 420, 0, n)   # global T offset

    # ── QRS peaks (per-lead) within global [q_on, q_off] window ───────────────
    qrs_seg = sig[q_on:q_off + 1]

    if len(qrs_seg) < 3:
        r_idx  = safe((q_on + q_off) // 2, 0, n)
        q_pk   = q_on
        s_pk   = q_off
        j_idx  = q_off
    else:
        # R peak: largest absolute deflection (sign preserved for inverted leads)
        r_local = int(np.argmax(np.abs(qrs_seg)))
        r_idx   = safe(q_on + r_local, 0, n)
        r_amp   = abs(sig[r_idx])
        qrs_thresh = max(r_amp * 0.10, 0.02)

        # S peak via argmin in [R, global q_off] — needed before J search
        post_r_full = sig[r_idx: q_off + 1]
        s_pk_tmp    = safe(r_idx + int(np.argmin(post_r_full)), 0, n)

        # Per-lead J point: scan right from S peak until |sig| ≤ threshold.
        # Starting from S peak avoids false trigger on the R→S zero crossing.
        j_idx = q_off
        if r_amp > 0.02:
            for i in range(max(s_pk_tmp, r_idx), min(q_off + 1, n)):
                if abs(sig[i]) <= qrs_thresh:
                    j_idx = i
                    break

        # Q peak: deepest trough in [global q_on, R]
        q_pk = safe(q_on + int(np.argmin(sig[q_on: r_idx + 1])), 0, n)

        # S peak: deepest trough in [R, per-lead J]
        s_pk = safe(r_idx + int(np.argmin(sig[r_idx: j_idx + 1])), 0, n)

    # ── P wave peak (within global P window) ──────────────────────────────────
    p_seg = sig[p_on: p_off + 1]
    p_pk  = (safe(p_on + int(np.argmax(np.abs(p_seg))), 0, n)
             if len(p_seg) > 0 else safe((p_on + p_off) // 2, 0, n))

    # ── T wave (anchored to global J = q_off) ─────────────────────────────────
    # T onset uses global QRS offset so ST_Segment / T_Segment / T_Area are
    # not contaminated by per-lead J detection bias.
    t_on = q_off

    t_seg = sig[t_on: t_off + 1]
    if len(t_seg) > 0:
        t_local = int(np.argmax(np.abs(t_seg)))
        t_pk    = safe(t_on + t_local, 0, n)
        t_amp   = abs(sig[t_pk])

        # Refine T onset: first point ≥ 10% of T peak (entry into T deflection)
        t_thresh_on = t_amp * 0.10
        if t_thresh_on > 0.005:
            for i in range(t_on, t_pk + 1):
                if abs(sig[i]) >= t_thresh_on:
                    t_on = i
                    break

        # Refine T offset: first SUSTAINED drop below 5% of T peak (20 ms).
        # "Sustained" prevents late detection due to residual oscillation.
        t_thresh_off = t_amp * 0.05
        sustain      = max(1, int(0.020 * FS))   # 10 samples @ 500 Hz
        if t_thresh_off > 0.003:
            t_off_refined = t_pk
            for i in range(t_pk, min(t_off - sustain + 2, n)):
                if all(abs(sig[j]) < t_thresh_off
                       for j in range(i, min(i + sustain, n))):
                    t_off_refined = max(i - 1, t_pk)
                    break
            else:
                # Never found sustained drop — fall back to last point above thresh
                for i in range(t_pk, min(t_off + 1, n)):
                    if abs(sig[i]) >= t_thresh_off:
                        t_off_refined = i
            t_off = t_off_refined
    else:
        t_pk = safe((t_on + t_off) // 2, 0, n)

    return {
        # Per-lead peak positions (for amplitude features)
        "p_on":  p_on,  "p_pk": p_pk,  "p_off": p_off,
        "q_pk":  q_pk,
        "r_idx": r_idx,
        "s_pk":  s_pk,  "j_idx": j_idx,
        "t_on":  t_on,  "t_pk": t_pk,  "t_off": t_off,
        # Global timing boundaries (for interval / segment features)
        "q_on_g": q_on,   # global QRS onset
        "j_g":    q_off,  # global J point = QRS offset
    }


# ─────────────────────────────────────────────────────────────────────────────
# Compute 34 features from one lead's fiducials
# ─────────────────────────────────────────────────────────────────────────────

def compute_features(sig: np.ndarray, fid: dict, rr_s: float) -> dict:
    n = len(sig)

    def a(idx):
        return float(sig[safe(idx, 0, n)])

    def dur(i0, i1):
        return abs(int(i1) - int(i0)) / FS

    # Per-lead peak positions (for amplitude features)
    p_on, p_pk, p_off = fid["p_on"], fid["p_pk"], fid["p_off"]
    q_pk  = fid["q_pk"]
    r     = fid["r_idx"]
    s_pk  = fid["s_pk"]
    j     = fid["j_idx"]       # per-lead J (for S_Offsets amplitude only)
    t_on, t_pk, t_off = fid["t_on"], fid["t_pk"], fid["t_off"]

    # Global timing boundaries (for all interval / segment calculations)
    q_on_g = fid["q_on_g"]    # global QRS onset  → QRS_Interval, PR_Segment, QT_Interval
    j_g    = fid["j_g"]       # global J = QRS offset → ST_Segment, J80/J160, ST_Elevation

    p_w  = dur(p_on, p_off)
    t_w  = dur(t_on, t_off)
    qt   = dur(q_on_g, t_off)
    qtc  = qt / np.sqrt(rr_s) if rr_s > 0 else float("nan")

    # J+80ms and J+160ms anchored to global J (unaffected by per-lead detection)
    j80  = safe(j_g + int(0.080 * FS), 0, n)
    j160 = safe(j_g + int(0.160 * FS), 0, n)

    def qrt(lo, hi, frac):
        return a(lo + frac * (hi - lo))

    def angle(on, pk, off):
        dt1, da1 = (pk - on) / FS, a(pk) - a(on)
        dt2, da2 = (off - pk) / FS, a(off) - a(pk)
        v1 = np.array([dt1, da1]); v2 = np.array([dt2, da2])
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 == 0 or n2 == 0:
            return float("nan")
        return float(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)))

    def st_angle():
        # ST angle uses global J as the segment reference point
        dt1, da1 = (j_g - s_pk) / FS, a(j_g) - a(s_pk)
        dt2, da2 = (j80 - j_g) / FS,  a(j80) - a(j_g)
        v1 = np.array([dt1, da1]); v2 = np.array([dt2, da2])
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 == 0 or n2 == 0:
            return float("nan")
        return float(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)))

    p_area = 0.5 * p_w * PAPER_SPEED_MMS * (a(p_pk) - 0.5*(a(p_on)+a(p_off))) * GAIN_MMMV
    t_area = 0.5 * t_w * PAPER_SPEED_MMS * (a(t_pk) - 0.5*(a(t_on)+a(t_off))) * GAIN_MMMV

    return {
        # Amplitude at fiducial positions
        "P_Onsets":            a(p_on),
        "P_Offsets":           a(p_off),
        "P_Peaks":             a(p_pk),
        "Q_Onsets":            a(q_on_g),   # amplitude at global QRS onset
        "Q_Peaks":             a(q_pk),
        "R_Peaks":             a(r),
        "S_Peaks":             a(s_pk),
        "S_Offsets":           a(j_g),      # amplitude at global J point
        "T_Onsets":            a(t_on),
        "T_Peaks":             a(t_pk),
        "T_Offsets":           a(t_off),
        "J80":                 a(j80),      # global J + 80 ms
        "J160":                a(j160),     # global J + 160 ms
        "ST_Elevation":        a(j_g),      # J-point amplitude (global)
        # Timing features — all use global boundaries to avoid bias
        "ST_Segment":          dur(j_g, t_off),
        "P_Segment":           p_w,
        "QRS_Interval":        dur(q_on_g, j_g),
        "PR_Segment":          dur(p_on, q_on_g),
        "T_Segment":           t_w,
        "QT_Interval":         qt,
        "RR_Interval":         rr_s,
        "Bazetts_QT_Interval": qtc,
        # Area
        "P_Area":              p_area,
        "T_Area":              t_area,
        # Quarter-point amplitudes
        "P_1/4":               qrt(p_on, p_off, 0.25),
        "P_2/4":               qrt(p_on, p_off, 0.50),
        "P_3/4":               qrt(p_on, p_off, 0.75),
        "T_1/4":               qrt(t_on, t_off, 0.25),
        "T_2/4":               qrt(t_on, t_off, 0.50),
        "T_3/4":               qrt(t_on, t_off, 0.75),
        # Angles — use global J for R_Degree and ST_Degree
        "ST_Degree":           st_angle(),
        "R_Degree":            angle(q_on_g, r, j_g),
        "T_Degree":            angle(t_on, t_pk, t_off),
        "P_Degree":            angle(p_on, p_pk, p_off),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Process one record (XML bytes → feature dict)
# ─────────────────────────────────────────────────────────────────────────────

def process_record(data: bytes, eid: int, verbose: bool = False) -> dict | None:
    parsed = parse_record(data)
    if parsed is None:
        if verbose:
            print(f"  [SKIP] eid={eid}: parse failed")
        return None

    signals = parsed["signals"]        # (12, N)
    rr_s    = (parsed["rr_ms"] or 1000.0) / 1000.0
    gf = {k: parsed[k] for k in ("p_onset","p_offset","q_onset","q_offset","t_offset")}

    # Remove baseline drift from each lead independently
    signals_den = np.vstack([baseline_remove(signals[i]) for i in range(12)])

    row = {"eid": eid}
    for li, lead in enumerate(LEADS):
        sig  = signals_den[li]
        fids = detect_fiducials(sig, gf)
        f    = compute_features(sig, fids, rr_s)
        for k, v in f.items():
            row[f"{lead}_{k}"] = v

    return row


# ─────────────────────────────────────────────────────────────────────────────
# Source iterators
# ─────────────────────────────────────────────────────────────────────────────

def iter_xml_dir(xml_dir: Path):
    for xf in sorted(xml_dir.glob("*.xml")):
        yield extract_eid(xf.name), xf.name, xf.read_bytes()


def iter_zip(zip_path: Path, eids: list[int] | None = None):
    """Yield (eid, name, data) from alldata.zip, filtering by EIDs if given."""
    wanted = set(eids) if eids else None
    with zipfile.ZipFile(str(zip_path)) as zf:
        for name in zf.namelist():
            # Only instance 2, array 0 (no "(1)" suffix)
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
    ref3_path = ref_csv.parent / "rest_3_dwt.csv"
    ref = pd.concat([ref2, pd.read_csv(ref3_path)]).drop_duplicates("eid") if ref3_path.exists() else ref2

    FEAT = [c for c in df_pred.columns if c != "eid"]
    ref_cols = [c for c in FEAT if c in ref.columns]
    merged = df_pred[["eid"] + ref_cols].merge(
        ref[["eid"] + ref_cols], on="eid", suffixes=("_pred", "_ref"))
    print(f"\n── Validation vs. reference CSV ──  Matched subjects: {len(merged)}")

    errors: dict[str, float] = {}
    for c in ref_cols:
        yp = merged[f"{c}_pred"].values.astype(float)
        yr = merged[f"{c}_ref"].values.astype(float)
        mask = ~(np.isnan(yp) | np.isnan(yr))
        if mask.sum():
            errors[c] = float(np.mean(np.abs(yp[mask] - yr[mask])))

    def grp(feats, unit):
        feats = [f for f in feats if f in errors]
        if not feats:
            return
        vals = [errors[k] for k in feats]
        print(f"\n  [{unit}]  n={len(feats)}")
        print(f"    mean={np.mean(vals):.5f}  median={np.median(vals):.5f}  max={np.max(vals):.5f}")
        for f in sorted(feats, key=errors.get, reverse=True)[:5]:
            print(f"    {f:42s} {errors[f]:.5f}")

    amp_f  = [k for k in errors if any(k.endswith(s) for s in
               ["_Onsets","_Offsets","_Peaks","J80","J160","ST_Elevation",
                "_1/4","_2/4","_3/4"])]
    time_f = [k for k in errors if any(k.endswith(s) for s in
               ["_Segment","_Interval","Bazetts_QT_Interval"])]
    area_f = [k for k in errors if k.endswith("_Area")]
    ang_f  = [k for k in errors if k.endswith("_Degree")]

    grp(amp_f,  "Amplitude / mV")
    grp(time_f, "Time / s")
    grp(area_f, "Area / mm²")
    grp(ang_f,  "Angle / rad")

    all_v = list(errors.values())
    print(f"\n  Overall MAE ({len(all_v)} features, {len(merged)} subjects): "
          f"mean={np.mean(all_v):.5f}  median={np.median(all_v):.5f}")

    print("\n  ── Per-subject ──")
    for _, row in merged.iterrows():
        diffs = [abs(row[f"{c}_pred"] - row[f"{c}_ref"]) for c in ref_cols
                 if not (np.isnan(row[f"{c}_pred"]) or np.isnan(row[f"{c}_ref"]))]
        print(f"    eid={int(row['eid']):>8}  MAE={np.mean(diffs):.5f}  n={len(diffs)}")

    print("\n  ── Key feature comparison (first subject) ──")
    row = merged.iloc[0]
    print(f"  eid={int(row['eid'])}")
    for c in ["I_R_Peaks","II_R_Peaks","II_P_Peaks","II_T_Peaks",
              "II_QRS_Interval","II_RR_Interval","II_QT_Interval","II_P_Segment"]:
        if f"{c}_pred" in merged.columns:
            print(f"    {c:30s} pred={row[f'{c}_pred']:+.5f}  ref={row[f'{c}_ref']:+.5f}  "
                  f"Δ={abs(row[f'{c}_pred']-row[f'{c}_ref']):.5f}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ROOT = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml-dir", type=Path,
                        default=ROOT / "questionable_data/ecg_raw_data",
                        help="Directory of standalone XML files (for quick test)")
    parser.add_argument("--zip-path", type=Path,
                        default=ROOT / "alldata.zip",
                        help="alldata.zip containing full UKB ECG XMLs")
    parser.add_argument("--from-zip", action="store_true",
                        help="Read from alldata.zip (uses --eids if provided)")
    parser.add_argument("--eids", nargs="*", type=int,
                        help="Specific EIDs to extract from zip (all if not set)")
    parser.add_argument("--eid-file", type=Path,
                        help="Text file with one EID per line")
    parser.add_argument("--ref-csv", type=Path,
                        default=ROOT / "ukb_ecg_row/ECG心电图指标提取说明/rest_2_dwt.csv")
    parser.add_argument("--out-csv", type=Path,
                        default=Path("/tmp/ecg_features_reproduced.csv"))
    parser.add_argument("--validate-only", action="store_true",
                        help="Just validate existing --out-csv against reference")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.validate_only and args.out_csv.exists():
        df = pd.read_csv(args.out_csv)
        validate(df, args.ref_csv)
        return

    # ── Iterate source ───────────────────────────────────────────────────────
    eids = args.eids
    if args.eid_file and args.eid_file.exists():
        eids = [int(x.strip()) for x in args.eid_file.read_text().splitlines() if x.strip()]

    if args.from_zip and args.zip_path.exists():
        source = iter_zip(args.zip_path, eids)
        print(f"Reading from {args.zip_path}")
    else:
        source = iter_xml_dir(args.xml_dir)
        print(f"Reading from {args.xml_dir}")

    rows = []
    for eid, name, data in source:
        if args.verbose:
            print(f"  Processing eid={eid}  ({name})")
        row = process_record(data, eid, verbose=args.verbose)
        if row:
            rows.append(row)

    if not rows:
        print("No rows produced.")
        return

    df_pred = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_pred.to_csv(args.out_csv, index=False)
    print(f"\nSaved → {args.out_csv}  ({len(df_pred)} subjects, {df_pred.shape[1]-1} features)")

    validate(df_pred, args.ref_csv)


if __name__ == "__main__":
    main()
