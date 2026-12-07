#!/usr/bin/env python3
"""Handcrafted ECG features from CODE-15% NPZ shard files.

Same feature taxonomy as extract_ecg_features_curated.py (UKB) but adapted for:
  - 400 Hz sample rate  (UKB = 500 Hz)
  - No XML fiducials    (uses synthetic median beat + signal-based detection)
  - Input: NPZ shards accessed via manifest.csv

Groups:
  A  morphology_core   — amplitude / ST / area / timing  (~271 feats)
  B  rhythm_strip      — HRV stats from 10-s strip         (~9 feats)
  C  regional_summary  — lead-group aggregations           (~35 feats)
  QC                  — signal quality indicators          (~6 feats)

Group D (angle features) excluded — too sensitive to estimated fiducials.

NOTE: global_PR_s / global_QRS_s / global_QT_s are estimated from typical
ECG intervals (no CardioSoft XML). Other features use signal-based detection
and should be reliable.

Usage (from Peng_Thesis/ root):
  conda run -n ecdd python ecg-signal-modeling/scripts/extract_ecg_features_code15.py \\
      --out-csv ecg-signal-modeling/outputs/features/code15/handcrafted_curated.csv \\
      --workers 8
"""
from __future__ import annotations
import argparse
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
FS        = 400    # CODE-15% sample rate (Hz)
LEADS     = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
PAPER_SPD = 25.0   # mm/s
GAIN      = 10.0   # mm/mV

LEAD_GROUPS = {
    "inferior":   ["II", "III", "aVF"],
    "lateral":    ["I", "aVL", "V5", "V6"],
    "anterior":   ["V1", "V2", "V3", "V4"],
    "precordial": ["V1", "V2", "V3", "V4", "V5", "V6"],
}

# Beat extraction window around R peak
PRE_R_MS  = 300  # ms  → 120 samples @ 400 Hz
POST_R_MS = 500  # ms  → 200 samples @ 400 Hz


# ──────────────────────────────────────────────────────────────────────────────
# Filters  (all use module-level FS=400)
# ──────────────────────────────────────────────────────────────────────────────

def _hp(sig: np.ndarray, cutoff: float = 0.5) -> np.ndarray:
    b, a = butter(3, cutoff / (FS / 2), btype="high")
    return filtfilt(b, a, sig)

def _bp(sig: np.ndarray, lo: float = 5.0, hi: float = 15.0) -> np.ndarray:
    b, a = butter(3, [lo / (FS / 2), hi / (FS / 2)], btype="band")
    return filtfilt(b, a, sig)

def _lp(sig: np.ndarray, cutoff: float = 40.0) -> np.ndarray:
    b, a = butter(3, cutoff / (FS / 2), btype="low")
    return filtfilt(b, a, sig)


# ──────────────────────────────────────────────────────────────────────────────
# R-peak detection
# ──────────────────────────────────────────────────────────────────────────────

def _detect_r_peaks(lead_sig: np.ndarray) -> np.ndarray:
    """Pan-Tompkins-like: BP → square → smooth → find_peaks."""
    sig = _bp(lead_sig)
    sq  = sig ** 2
    win = max(1, int(0.100 * FS))
    sm  = np.convolve(sq, np.ones(win) / win, mode="same")
    thr = sm.mean() * 0.5
    peaks, _ = find_peaks(sm, height=thr, distance=int(0.250 * FS))
    return peaks


# ──────────────────────────────────────────────────────────────────────────────
# Median beat synthesis
# ──────────────────────────────────────────────────────────────────────────────

def build_median_beat(strip_signals: np.ndarray) -> tuple[np.ndarray | None, int]:
    """
    Detect R peaks in Lead II, align all 12 leads on each beat, take median.

    Returns
    -------
    (median_beat, r_in_beat) or (None, -1) on failure.
    median_beat shape: (12, PRE+POST) with R at index PRE.
    """
    pre  = int(PRE_R_MS  / 1000 * FS)   # 120
    post = int(POST_R_MS / 1000 * FS)   # 200
    n    = strip_signals.shape[1]

    peaks = _detect_r_peaks(strip_signals[1])           # Lead II
    peaks = peaks[(peaks >= pre) & (peaks <= n - post - 1)]

    if len(peaks) < 2:
        return None, -1

    beats = []
    for pk in peaks:
        beat = strip_signals[:, pk - pre: pk + post]
        if beat.shape[1] == pre + post:
            beats.append(beat)

    if not beats:
        return None, -1

    median_beat = np.median(np.stack(beats, axis=0), axis=0)  # (12, pre+post)
    return median_beat, pre   # R is at index `pre`


# ──────────────────────────────────────────────────────────────────────────────
# Fiducial estimation  (replaces CardioSoft XML measurements)
# ──────────────────────────────────────────────────────────────────────────────

def estimate_fiducials(r_idx: int) -> dict:
    """
    Estimate fiducial search windows from R peak position using typical ECG values.
    detect_fiducials() will further refine within these windows.

    Assumptions (at 400 Hz):
      PR   = 160 ms  → P ends ~160 ms before R
      P_dur= 100 ms  → P starts ~100 ms before P end
      QRS  =  80 ms  → QRS onset 40 ms before R, J point 40 ms after R
      QT   = 400 ms  → T end 400 ms from QRS onset
    """
    q_on  = r_idx - int(0.040 * FS)    # ~104
    q_off = r_idx + int(0.040 * FS)    # ~136  (J point)
    t_off = q_on  + int(0.400 * FS)    # ~264  (T end)
    p_off = r_idx - int(0.160 * FS)    # ~56   (P end / QRS start proxy)
    p_on  = p_off - int(0.100 * FS)    # ~16   (P start)
    return {
        "p_onset":  max(0, p_on),
        "p_offset": max(0, p_off),
        "q_onset":  max(0, q_on),
        "q_offset": q_off,
        "t_offset": t_off,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Fiducial detection  (identical to UKB curated script)
# ──────────────────────────────────────────────────────────────────────────────

def _s(idx: float, lo: int, hi: int) -> int:
    return max(lo, min(int(round(idx)), hi - 1))


def detect_fiducials(sig: np.ndarray, gf: dict) -> dict:
    n     = len(sig)
    p_on  = _s(gf.get("p_onset")  or 16,  0, n)
    p_off = _s(gf.get("p_offset") or 56,  0, n)
    q_on  = _s(gf.get("q_onset")  or 104, 0, n)
    q_off = _s(gf.get("q_offset") or 136, 0, n)
    t_off = _s(gf.get("t_offset") or 264, 0, n)

    qrs = sig[q_on: q_off + 1]
    if len(qrs) < 3:
        r_idx = _s((q_on + q_off) // 2, 0, n)
        q_pk  = q_on; s_pk = q_off; j_idx = q_off
    else:
        r_local = int(np.argmax(np.abs(qrs)))
        r_idx   = _s(q_on + r_local, 0, n)
        r_amp   = abs(sig[r_idx])
        thr     = max(r_amp * 0.10, 0.02)

        s_tmp = _s(r_idx + int(np.argmin(sig[r_idx: q_off + 1])), 0, n)
        j_idx = q_off
        if r_amp > 0.02:
            for i in range(max(s_tmp, r_idx), min(q_off + 1, n)):
                if abs(sig[i]) <= thr:
                    j_idx = i; break

        q_pk = _s(q_on + int(np.argmin(sig[q_on: r_idx + 1])), 0, n)
        s_pk = _s(r_idx + int(np.argmin(sig[r_idx: j_idx + 1])), 0, n)

    p_seg = sig[p_on: p_off + 1]
    p_pk  = (_s(p_on + int(np.argmax(np.abs(p_seg))), 0, n)
             if len(p_seg) > 0 else _s((p_on + p_off) // 2, 0, n))

    t_on  = q_off
    t_seg = sig[t_on: t_off + 1]
    if len(t_seg) > 0:
        t_local = int(np.argmax(np.abs(t_seg)))
        t_pk    = _s(t_on + t_local, 0, n)
        t_amp   = abs(sig[t_pk])

        if t_amp * 0.10 > 0.005:
            for i in range(t_on, t_pk + 1):
                if abs(sig[i]) >= t_amp * 0.10:
                    t_on = i; break

        sustain = max(1, int(0.020 * FS))
        t_thr   = t_amp * 0.05
        t_off_r = t_pk
        if t_thr > 0.003:
            for i in range(t_pk, min(t_off - sustain + 2, n)):
                if all(abs(sig[j]) < t_thr for j in range(i, min(i + sustain, n))):
                    t_off_r = max(i - 1, t_pk); break
            else:
                for i in range(t_pk, min(t_off + 1, n)):
                    if abs(sig[i]) >= t_thr:
                        t_off_r = i
            t_off = t_off_r
    else:
        t_pk = _s((t_on + t_off) // 2, 0, n)

    return {
        "p_on": p_on, "p_pk": p_pk, "p_off": p_off,
        "q_pk": q_pk, "r_idx": r_idx,
        "s_pk": s_pk, "j_idx": j_idx,
        "t_on": t_on, "t_pk": t_pk, "t_off": t_off,
        "q_on_g": q_on, "j_g": q_off,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Group A: morphology_core — per-lead features
# ──────────────────────────────────────────────────────────────────────────────

def morphology_per_lead(sig: np.ndarray, fid: dict) -> dict:
    """22 morphology features per lead. Amplitudes in mV."""
    n = len(sig)
    def v(i): return float(sig[_s(i, 0, n)])
    def seg(a, b): return sig[_s(a, 0, n): _s(b, 0, n) + 1]

    p_on, p_pk, p_off = fid["p_on"],   fid["p_pk"],  fid["p_off"]
    r                 = fid["r_idx"]
    t_on, t_pk, t_off = fid["t_on"],   fid["t_pk"],  fid["t_off"]
    q_on_g, j_g       = fid["q_on_g"], fid["j_g"]

    p_win  = seg(p_on, p_off)
    t_win  = seg(t_on, t_off)
    pre_r  = seg(q_on_g, r)
    post_r = seg(r, j_g)

    def _pna(arr):
        if len(arr) == 0:
            return float("nan"), float("nan"), float("nan")
        return float(arr.max()), float(arr.min()), float(np.abs(arr).max())

    p_pos, p_neg, p_abs = _pna(p_win)
    t_pos, t_neg, t_abs = _pna(t_win)
    r_pos = float(pre_r.max())  if len(pre_r)  > 0 else float("nan")
    r_abs = float(np.abs(seg(q_on_g, j_g)).max()) if len(seg(q_on_g, j_g)) > 0 else float("nan")
    q_neg = float(pre_r.min())  if len(pre_r)  > 0 else float("nan")
    s_neg = float(post_r.min()) if len(post_r) > 0 else float("nan")

    stj   = v(j_g)
    st40  = v(j_g + int(0.040 * FS))
    st60  = v(j_g + int(0.060 * FS))
    st80  = v(j_g + int(0.080 * FS))
    st120 = v(j_g + int(0.120 * FS))
    st_slope = (st80 - stj) / 0.080 if not np.isnan(stj) else float("nan")

    def _slope(i0, i1):
        dt = (i1 - i0) / FS
        return (v(i1) - v(i0)) / dt if dt > 0 else float("nan")

    t_slope_up   = _slope(t_on, t_pk)
    t_slope_down = _slope(t_pk, t_off)

    def _area(arr):
        if len(arr) < 2:
            return float("nan"), float("nan")
        return (float(np.trapz(arr) / FS * PAPER_SPD * GAIN),
                float(np.trapz(np.abs(arr)) / FS * PAPER_SPD * GAIN))

    p_area_signed, p_area_abs = _area(p_win)
    t_area_signed, t_area_abs = _area(t_win)

    return {
        "P_pos": p_pos, "P_neg": p_neg, "P_abs": p_abs,
        "Q_neg": q_neg, "R_pos": r_pos, "R_abs": r_abs, "S_neg": s_neg,
        "T_pos": t_pos, "T_neg": t_neg, "T_abs": t_abs,
        "STJ": stj, "ST40": st40, "ST60": st60, "ST80": st80, "ST120": st120,
        "ST_slope": st_slope,
        "T_slope_up": t_slope_up, "T_slope_down": t_slope_down,
        "P_area_signed": p_area_signed, "P_area_abs": p_area_abs,
        "T_area_signed": t_area_signed, "T_area_abs": t_area_abs,
    }


def global_timing(gf: dict, rr_s: float) -> dict:
    """7 global timing features. For CODE-15% these are estimated from signal."""
    q_on  = gf.get("q_onset")  or 104
    j_g   = gf.get("q_offset") or 136
    t_off = gf.get("t_offset") or 264
    p_on  = gf.get("p_onset")  or 16

    pr_s  = max((q_on - p_on) / FS, 0.0)
    qrs_s = max((j_g - q_on)  / FS, 0.0)
    qt_s  = max((t_off - q_on) / FS, 0.0)

    def _qtc(formula: str) -> float:
        if qt_s <= 0 or rr_s <= 0:
            return float("nan")
        if formula == "bazett":     return qt_s / np.sqrt(rr_s)
        if formula == "fridericia": return qt_s / (rr_s ** (1 / 3))
        if formula == "framingham": return qt_s + 0.154 * (1 - rr_s)
        return float("nan")

    return {
        "global_PR_s":           pr_s,
        "global_QRS_s":          qrs_s,
        "global_QT_s":           qt_s,
        "global_RR_s":           rr_s,
        "global_QTc_Bazett":     _qtc("bazett"),
        "global_QTc_Fridericia": _qtc("fridericia"),
        "global_QTc_Framingham": _qtc("framingham"),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Group B: rhythm_strip
# ──────────────────────────────────────────────────────────────────────────────

def rhythm_features(strip_signals: np.ndarray) -> dict:
    """HRV stats from Lead II (10-s strip)."""
    nan9 = {k: float("nan") for k in
            ["rhythm_heart_rate", "rhythm_beat_count",
             "rhythm_RR_mean_ms", "rhythm_RR_std_ms", "rhythm_RR_rmssd_ms",
             "rhythm_RR_cv", "rhythm_pNN20", "rhythm_pNN50", "rhythm_af_irregularity"]}

    if strip_signals is None or strip_signals.shape[1] < int(2.0 * FS):
        return nan9

    peaks = _detect_r_peaks(strip_signals[1])
    if len(peaks) < 3:
        return nan9

    rr_ms = np.diff(peaks) / FS * 1000
    rr_ms = rr_ms[(rr_ms > 300) & (rr_ms < 2000)]
    if len(rr_ms) < 2:
        return nan9

    diff_rr = np.abs(np.diff(rr_ms))
    rr_mean = float(rr_ms.mean())
    rr_std  = float(rr_ms.std())
    rmssd   = float(np.sqrt(np.mean(diff_rr ** 2)))
    cv      = rr_std / rr_mean if rr_mean > 0 else float("nan")

    hist, _ = np.histogram(rr_ms, bins=20)
    p = hist / hist.sum()
    p = p[p > 0]
    af_irr = float(-np.sum(p * np.log2(p)))

    return {
        "rhythm_heart_rate":      float(60000 / rr_mean) if rr_mean > 0 else float("nan"),
        "rhythm_beat_count":      float(len(rr_ms) + 1),
        "rhythm_RR_mean_ms":      rr_mean,
        "rhythm_RR_std_ms":       rr_std,
        "rhythm_RR_rmssd_ms":     rmssd,
        "rhythm_RR_cv":           cv,
        "rhythm_pNN20":           float(np.mean(diff_rr > 20.0)),
        "rhythm_pNN50":           float(np.mean(diff_rr > 50.0)),
        "rhythm_af_irregularity": af_irr,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Group C: regional_summary
# ──────────────────────────────────────────────────────────────────────────────

def regional_summary(per_lead: dict[str, dict]) -> dict:
    result: dict[str, float] = {}
    agg_feats = ["R_pos", "R_abs", "S_neg", "T_abs", "ST80", "T_area_abs"]

    for group_name, group_leads in LEAD_GROUPS.items():
        for feat in agg_feats:
            vals = [per_lead[l][feat] for l in group_leads
                    if l in per_lead and not np.isnan(per_lead[l].get(feat, float("nan")))]
            if vals:
                arr = np.array(vals)
                result[f"{group_name}_{feat}_mean"] = float(arr.mean())
                result[f"{group_name}_{feat}_max"]  = float(arr.max())
                result[f"{group_name}_{feat}_min"]  = float(arr.min())
                result[f"{group_name}_{feat}_std"]  = float(arr.std())
            else:
                for s in ("mean", "max", "min", "std"):
                    result[f"{group_name}_{feat}_{s}"] = float("nan")

    prec   = ["V1", "V2", "V3", "V4", "V5", "V6"]
    r_prog = [per_lead[l]["R_pos"] for l in prec
              if l in per_lead and not np.isnan(per_lead[l].get("R_pos", float("nan")))]
    slope  = (float(np.polyfit(np.arange(len(r_prog), dtype=float), r_prog, 1)[0])
              if len(r_prog) >= 3 else float("nan"))
    result["precordial_R_progression_slope"] = slope

    t_inv = sum(1 for l in LEADS if l in per_lead and per_lead[l].get("T_neg", 0.0) < -0.05)
    result["T_inversion_count"] = float(t_inv)
    result["T_inversion_ratio"] = float(t_inv / 12)
    return result


# ──────────────────────────────────────────────────────────────────────────────
# QC features
# ──────────────────────────────────────────────────────────────────────────────

def qc_features(median_beat: np.ndarray, gf: dict) -> dict:
    p_on     = gf.get("p_onset") or 16
    pre_p    = median_beat[:, :max(1, p_on)]
    baseline = float(np.sqrt(np.mean(pre_p ** 2)))

    noise_vals = []
    for i in range(12):
        lp = _lp(median_beat[i])
        noise_vals.append(float(np.sqrt(np.mean((median_beat[i] - lp) ** 2))))
    noise_rms = float(np.mean(noise_vals))

    clip_frac = float(np.mean(np.abs(median_beat) >= 2.0))
    lead_std  = float(np.mean([np.std(median_beat[i]) for i in range(12)]))

    return {
        "qc_strip_available": 1.0,
        "qc_lead_count":      12.0,
        "qc_baseline_rms":    baseline,
        "qc_noise_rms":       noise_rms,
        "qc_clip_fraction":   clip_frac,
        "qc_lead_signal_std": lead_std,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Record-level processor
# ──────────────────────────────────────────────────────────────────────────────

def process_record(
    strip_raw: np.ndarray,
    record_id: str,
    groups: frozenset[str] = frozenset({"A", "B", "C"}),
) -> dict | None:
    """
    Process one CODE-15% record.

    Parameters
    ----------
    strip_raw   : (12, 4096) float32, already in mV
    record_id   : string ID for this record
    groups      : which feature groups to compute

    Returns dict of features or None on failure.
    """
    try:
        if strip_raw.shape[0] != 12 or strip_raw.shape[1] < int(2.0 * FS):
            return None

        # Baseline removal per lead
        strip = np.vstack([_hp(strip_raw[i]) for i in range(12)])

        # Rhythm features first (RR needed for QTc)
        rhm   = rhythm_features(strip)
        rr_s  = float(rhm.get("rhythm_RR_mean_ms") or 1000.0) / 1000.0

        # Synthetic median beat + estimated fiducials
        median_beat, r_in_beat = build_median_beat(strip)
        if median_beat is None:
            return None
        gf = estimate_fiducials(r_in_beat)

        row: dict = {"record_id": record_id}
        row.update(qc_features(median_beat, gf))

        if "A" in groups:
            row.update(global_timing(gf, rr_s))
            per_lead: dict[str, dict] = {}
            for li, lead in enumerate(LEADS):
                fids  = detect_fiducials(median_beat[li], gf)
                morph = morphology_per_lead(median_beat[li], fids)
                per_lead[lead] = morph
                for k, val in morph.items():
                    row[f"{lead}_{k}"] = val
            if "C" in groups:
                row.update(regional_summary(per_lead))

        if "B" in groups:
            row.update(rhm)

        return row

    except Exception:
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Worker (module-level — required for multiprocessing pickle)
# ──────────────────────────────────────────────────────────────────────────────

_GROUPS = frozenset({"A", "B", "C"})


def _worker(task: tuple) -> dict | None:
    sig, rid = task
    return process_record(sig, rid, _GROUPS)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ROOT = Path(__file__).resolve().parents[2]   # Peng_Thesis/
    SHARD_BASE = ROOT / "ecg-signal-modeling/outputs/signal_data"

    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest",  type=Path,
                    default=SHARD_BASE / "code15/manifest.csv")
    ap.add_argument("--shard-dir", type=Path, default=SHARD_BASE,
                    help="Directory that contains code15/shards/ (default: signal_data/)")
    ap.add_argument("--out-csv",   type=Path,
                    default=ROOT / "ecg-signal-modeling/outputs/features/code15/handcrafted_curated.csv")
    ap.add_argument("--workers",   type=int, default=4,
                    help="Number of parallel worker processes (default: 4)")
    ap.add_argument("--limit",     type=int, default=None,
                    help="Process only first N records (for debugging)")
    ap.add_argument("--smoke",     action="store_true",
                    help="Smoke-test: process 10 records and print feature count")
    args = ap.parse_args()

    if args.smoke:
        args.limit = 10
        args.workers = 1

    mdf = pd.read_csv(args.manifest)
    if args.limit:
        mdf = mdf.head(args.limit)

    total       = len(mdf)
    shard_groups = mdf.groupby("shard_path")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    print(f"CODE-15% handcrafted feature extraction", flush=True)
    print(f"  Records  : {total:,}", flush=True)
    print(f"  Shards   : {mdf['shard_path'].nunique()}", flush=True)
    print(f"  Workers  : {args.workers}", flush=True)
    print(f"  Output   : {args.out_csv}", flush=True)

    done       = 0
    ok_total   = 0
    first_shard = True   # controls CSV header on append

    for shard_rel, sdf in shard_groups:
        shard_path = args.shard_dir / shard_rel
        if not shard_path.exists():
            print(f"  [WARN] shard not found: {shard_path}", flush=True)
            done += len(sdf)
            continue

        npz      = np.load(str(shard_path))
        sigs_all = npz["signals"]          # (N, 12, 4096)
        ids_all  = npz["ids"]

        id2idx = {str(rid): int(idx) for idx, rid in enumerate(ids_all)}

        tasks = []
        for _, row in sdf.iterrows():
            rid = str(row["record_id"])
            idx = id2idx.get(rid, int(row.get("shard_index", -1)))
            if 0 <= idx < len(sigs_all):
                tasks.append((sigs_all[idx].copy(), rid))   # copy to avoid mmap hold

        if args.workers > 1:
            with Pool(args.workers) as pool:
                results = pool.map(_worker, tasks)
        else:
            results = [_worker(t) for t in tasks]

        shard_rows = [r for r in results if r is not None]
        ok_total  += len(shard_rows)

        # Write incrementally — avoids accumulating all rows in RAM
        if shard_rows:
            df_shard = pd.DataFrame(shard_rows)
            df_shard.to_csv(args.out_csv, index=False,
                            mode="w" if first_shard else "a",
                            header=first_shard)
            first_shard = False
        del shard_rows, results, tasks   # free memory

        done += len(sdf)
        pct = 100 * done / max(total, 1)
        print(f"  {done:7,}/{total:,}  ({pct:5.1f}%)  shard={Path(shard_rel).name}"
              f"  ok={ok_total}", flush=True)

    if ok_total == 0:
        print("No records produced — check signal data.", flush=True)
        return

    print(f"\nSaved → {args.out_csv}", flush=True)
    print(f"  {ok_total:,} records written", flush=True)

    # Report feature count from header only (avoid reading full CSV)
    import csv as _csv
    with open(args.out_csv) as fh:
        n_feat = len(next(_csv.reader(fh))) - 1
    print(f"  {n_feat} features per record", flush=True)

    if args.smoke:
        df = pd.read_csv(args.out_csv, nrows=1)
        print("\n=== Smoke test: first row (selected features) ===")
        row0 = df.iloc[0]
        for k in ["rhythm_heart_rate", "global_QT_s", "II_R_pos", "II_T_abs",
                  "inferior_R_pos_mean", "qc_noise_rms"]:
            if k in row0.index:
                print(f"  {k:35s} = {row0[k]:.4f}")


if __name__ == "__main__":
    main()
