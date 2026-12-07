#!/usr/bin/env python3
"""Curated handcrafted ECG features from UKB XML — four feature groups.

NOT ECGFounder embedding. See docs/ecg_handcrafted_features.md for context.

Feature groups
--------------
A. morphology_core   — stable amplitude / ST / area / timing  (~271 features)
B. rhythm_strip      — HRV stats from 10-s StripData           (~9  features)
C. regional_summary  — lead-group aggregations                  (~35 features)
D. fragile_angles    — fiducial-sensitive angles (ablation only)(48  features)
   qc_*              — signal quality indicators               (~6  features)

Key improvements over extract_handcrafted_features.py (v1)
----------------------------------------------------------
- R_pos / R_abs / S_neg / Q_neg extracted separately (no sign ambiguity)
- Area: numerical integration (signed + abs) instead of triangular approx
- ST: expanded to STJ / ST40 / ST60 / ST80 / ST120 / ST_slope
- QTc: Bazett + Fridericia + Framingham
- Regional aggregations (inferior / lateral / anterior / precordial)
- Rhythm HRV features from StripData (RR_std, RMSSD, pNN20, pNN50, AF index)
- QC features (strip availability, noise RMS, clipping fraction)
- Angle features kept as optional Group D only

Usage
-----
  # From Peng_Thesis/ root — extract + validate
  conda run -n ecdd python ecg-signal-modeling/scripts/extract_ecg_features_curated.py \\
      --from-zip --eid-file /path/to/eids.txt \\
      --out-csv ecg-signal-modeling/outputs/features/handcrafted_curated.csv \\
      --ref-csv "ukb_ecg_row/ECG心电图指标提取说明/rest_2_dwt.csv" \\
      --groups A B C D

  # Groups defaults to A B C (angles excluded unless --groups includes D)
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
from scipy.signal import butter, filtfilt, find_peaks

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS          = 500      # Hz
MV_PER_LSB  = 5e-3    # fallback if XML Resolution missing
PAPER_SPD   = 25.0    # mm/s
GAIN        = 10.0    # mm/mV

LEAD_GROUPS = {
    "inferior":   ["II", "III", "aVF"],
    "lateral":    ["I", "aVL", "V5", "V6"],
    "anterior":   ["V1", "V2", "V3", "V4"],
    "precordial": ["V1", "V2", "V3", "V4", "V5", "V6"],
}


# ──────────────────────────────────────────────────────────────────────────────
# XML parsing
# ──────────────────────────────────────────────────────────────────────────────

def _parse_csv(text: str) -> np.ndarray:
    c = re.sub(r"\s+", "", text or "")
    return np.fromstring(c, sep=",", dtype=float) if c else np.array([], dtype=float)


def _eid(name: str) -> int:
    m = re.match(r"(\d+)", name)
    return int(m.group(1)) if m else -1


def parse_xml(data: bytes) -> dict | None:
    """Return dict with MedianSamples, StripData, and global fiducials."""
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return None

    # ── MedianSamples ─────────────────────────────────────────────────────────
    ms = root.find(".//MedianSamples")
    if ms is None:
        return None
    res_el     = ms.find("Resolution")
    resolution = float(res_el.text) * 1e-3 if res_el is not None else MV_PER_LSB

    med_data: dict[str, np.ndarray] = {}
    for el in ms.findall("WaveformData"):
        lead = el.attrib.get("lead")
        if lead in LEADS:
            med_data[lead] = _parse_csv(el.text) * resolution

    if len(med_data) < 12:
        return None
    n_med = min(len(med_data[l]) for l in LEADS)
    median_signals = np.vstack([med_data[l][:n_med] for l in LEADS])  # (12, N_med)

    # ── StripData ─────────────────────────────────────────────────────────────
    strip_signals: np.ndarray | None = None
    sd = root.find(".//StripData")
    if sd is not None:
        strip_data: dict[str, np.ndarray] = {}
        for el in sd.findall("WaveformData"):
            lead = el.attrib.get("lead")
            if lead in LEADS:
                strip_data[lead] = _parse_csv(el.text) * resolution
        if len(strip_data) == 12:
            n_str = min(len(strip_data[l]) for l in LEADS)
            strip_signals = np.vstack([strip_data[l][:n_str] for l in LEADS])

    # ── Global fiducials from RestingECGMeasurements ──────────────────────────
    def ms2s(tag: str) -> int | None:
        el = root.find(f".//RestingECGMeasurements/{tag}")
        return int(round(float(el.text) * FS / 1000)) if (el is not None and el.text) else None

    def msval(tag: str) -> float | None:
        el = root.find(f".//RestingECGMeasurements/{tag}")
        return float(el.text) if (el is not None and el.text) else None

    return {
        "median_signals": median_signals,
        "strip_signals":  strip_signals,
        "p_onset":  ms2s("POnset"),  "p_offset": ms2s("POffset"),
        "q_onset":  ms2s("QOnset"),  "q_offset": ms2s("QOffset"),
        "t_offset": ms2s("TOffset"), "rr_ms":    msval("RRInterval"),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Signal filtering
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
# Fiducial detection (same hybrid strategy as v1)
# ──────────────────────────────────────────────────────────────────────────────

def _s(idx: float, lo: int, hi: int) -> int:
    return max(lo, min(int(round(idx)), hi - 1))


def detect_fiducials(sig: np.ndarray, gf: dict) -> dict:
    n    = len(sig)
    p_on = _s(gf.get("p_onset")  or 100, 0, n)
    p_off= _s(gf.get("p_offset") or 160, 0, n)
    q_on = _s(gf.get("q_onset")  or 200, 0, n)
    q_off= _s(gf.get("q_offset") or 260, 0, n)
    t_off= _s(gf.get("t_offset") or 420, 0, n)

    qrs  = sig[q_on: q_off + 1]
    if len(qrs) < 3:
        r_idx = _s((q_on + q_off) // 2, 0, n)
        q_pk  = q_on; s_pk = q_off; j_idx = q_off
    else:
        r_local    = int(np.argmax(np.abs(qrs)))
        r_idx      = _s(q_on + r_local, 0, n)
        r_amp      = abs(sig[r_idx])
        thr        = max(r_amp * 0.10, 0.02)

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

    t_on = q_off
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
    """22 morphology features for one lead. All amplitude in mV."""
    n = len(sig)
    def v(i): return float(sig[_s(i, 0, n)])
    def seg(a, b): return sig[_s(a,0,n): _s(b,0,n)+1]

    p_on, p_pk, p_off = fid["p_on"], fid["p_pk"], fid["p_off"]
    q_pk, r, s_pk     = fid["q_pk"], fid["r_idx"], fid["s_pk"]
    j                 = fid["j_idx"]
    t_on, t_pk, t_off = fid["t_on"], fid["t_pk"], fid["t_off"]
    q_on_g, j_g       = fid["q_on_g"], fid["j_g"]

    # ── Amplitude: explicit pos / neg / abs for each wave ─────────────────────
    p_win = seg(p_on, p_off)
    qrs_win = seg(q_on_g, j_g)
    t_win = seg(t_on, t_off)

    def _pna(arr):
        """Return pos_peak, neg_peak, abs_peak of a segment."""
        if len(arr) == 0:
            return float("nan"), float("nan"), float("nan")
        return float(arr.max()), float(arr.min()), float(np.abs(arr).max())

    p_pos,  p_neg,  p_abs  = _pna(p_win)
    t_pos,  t_neg,  t_abs  = _pna(t_win)

    # QRS components — split at R index
    pre_r  = seg(q_on_g, r)
    post_r = seg(r, j_g)
    r_pos  = float(pre_r.max()) if len(pre_r) else float("nan")   # max positive before/at R
    r_abs  = float(np.abs(seg(q_on_g, j_g)).max()) if len(seg(q_on_g,j_g)) else float("nan")
    q_neg  = float(pre_r.min()) if len(pre_r) else float("nan")   # deepest Q trough
    s_neg  = float(post_r.min()) if len(post_r) else float("nan") # deepest S trough

    # ── ST features ───────────────────────────────────────────────────────────
    stj   = v(j_g)
    st40  = v(j_g + int(0.040 * FS))
    st60  = v(j_g + int(0.060 * FS))
    st80  = v(j_g + int(0.080 * FS))
    st120 = v(j_g + int(0.120 * FS))
    st_slope = (st80 - stj) / 0.080 if not np.isnan(stj) else float("nan")  # mV/s

    # ── T wave slopes ─────────────────────────────────────────────────────────
    def _slope(i0, i1):
        dt = (i1 - i0) / FS
        return (v(i1) - v(i0)) / dt if dt > 0 else float("nan")

    t_slope_up   = _slope(t_on, t_pk)
    t_slope_down = _slope(t_pk, t_off)

    # ── Area: numerical integration (mm²) ─────────────────────────────────────
    def _area(arr):
        if len(arr) < 2:
            return float("nan"), float("nan")
        signed = float(np.trapz(arr) / FS * PAPER_SPD * GAIN)
        absval = float(np.trapz(np.abs(arr)) / FS * PAPER_SPD * GAIN)
        return signed, absval

    p_area_signed, p_area_abs = _area(p_win)
    t_area_signed, t_area_abs = _area(t_win)

    return {
        # P wave
        "P_pos":          p_pos,
        "P_neg":          p_neg,
        "P_abs":          p_abs,
        # QRS
        "Q_neg":          q_neg,
        "R_pos":          r_pos,
        "R_abs":          r_abs,
        "S_neg":          s_neg,
        # T wave
        "T_pos":          t_pos,
        "T_neg":          t_neg,
        "T_abs":          t_abs,
        # ST
        "STJ":            stj,
        "ST40":           st40,
        "ST60":           st60,
        "ST80":           st80,
        "ST120":          st120,
        "ST_slope":       st_slope,
        # T slopes
        "T_slope_up":     t_slope_up,
        "T_slope_down":   t_slope_down,
        # Area
        "P_area_signed":  p_area_signed,
        "P_area_abs":     p_area_abs,
        "T_area_signed":  t_area_signed,
        "T_area_abs":     t_area_abs,
    }


def global_timing(gf: dict, rr_s: float) -> dict:
    """7 global timing features (same value across all 12 leads)."""
    q_on = gf.get("q_onset") or 200
    j_g  = gf.get("q_offset") or 260
    t_off= gf.get("t_offset") or 420
    p_on = gf.get("p_onset")  or 100

    pr_s  = max((q_on - (gf.get("p_onset") or 100)) / FS, 0.0)
    qrs_s = max((j_g - q_on) / FS, 0.0)
    qt_s  = max((t_off - q_on) / FS, 0.0)

    def _qtc(formula: str) -> float:
        if qt_s <= 0 or rr_s <= 0:
            return float("nan")
        if formula == "bazett":     return qt_s / np.sqrt(rr_s)
        if formula == "fridericia": return qt_s / (rr_s ** (1/3))
        if formula == "framingham": return qt_s + 0.154 * (1 - rr_s)
        return float("nan")

    return {
        "global_PR_s":          pr_s,
        "global_QRS_s":         qrs_s,
        "global_QT_s":          qt_s,
        "global_RR_s":          rr_s,
        "global_QTc_Bazett":    _qtc("bazett"),
        "global_QTc_Fridericia":_qtc("fridericia"),
        "global_QTc_Framingham":_qtc("framingham"),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Group B: rhythm_strip — HRV from StripData Lead II
# ──────────────────────────────────────────────────────────────────────────────

def _detect_r_peaks(strip_lead: np.ndarray) -> np.ndarray:
    """Simple Pan-Tompkins-like R-peak detector. Returns sample indices."""
    sig = _bp(strip_lead)        # 5-15 Hz bandpass
    squared = sig ** 2
    win = max(1, int(0.100 * FS))
    smooth = np.convolve(squared, np.ones(win) / win, mode="same")
    thr   = smooth.mean() * 0.5
    peaks, _ = find_peaks(smooth, height=thr, distance=int(0.250 * FS))
    return peaks


def rhythm_features(strip_signals: np.ndarray | None) -> dict:
    """HRV stats from Lead II StripData. Returns NaN dict if no strip."""
    nan9 = {k: float("nan") for k in
            ["rhythm_heart_rate","rhythm_beat_count",
             "rhythm_RR_mean_ms","rhythm_RR_std_ms","rhythm_RR_rmssd_ms",
             "rhythm_RR_cv","rhythm_pNN20","rhythm_pNN50",
             "rhythm_af_irregularity"]}

    if strip_signals is None or strip_signals.shape[1] < 1000:
        return nan9

    lead_ii_idx = 1   # Lead II
    peaks = _detect_r_peaks(strip_signals[lead_ii_idx])

    if len(peaks) < 3:
        return nan9

    rr_ms   = np.diff(peaks) / FS * 1000      # RR intervals in ms
    rr_ms   = rr_ms[(rr_ms > 300) & (rr_ms < 2000)]   # physiological range
    if len(rr_ms) < 2:
        return nan9

    diff_rr = np.abs(np.diff(rr_ms))
    rr_mean = float(rr_ms.mean())
    rr_std  = float(rr_ms.std())
    rmssd   = float(np.sqrt(np.mean(diff_rr ** 2)))
    cv      = rr_std / rr_mean if rr_mean > 0 else float("nan")

    # Shannon entropy of RR histogram (proxy for AF irregularity)
    hist, _ = np.histogram(rr_ms, bins=20)
    p = hist / hist.sum()
    p = p[p > 0]
    af_irr = float(-np.sum(p * np.log2(p)))

    return {
        "rhythm_heart_rate":       float(60000 / rr_mean) if rr_mean > 0 else float("nan"),
        "rhythm_beat_count":       float(len(rr_ms) + 1),
        "rhythm_RR_mean_ms":       rr_mean,
        "rhythm_RR_std_ms":        rr_std,
        "rhythm_RR_rmssd_ms":      rmssd,
        "rhythm_RR_cv":            cv,
        "rhythm_pNN20":            float(np.mean(diff_rr > 20.0)),
        "rhythm_pNN50":            float(np.mean(diff_rr > 50.0)),
        "rhythm_af_irregularity":  af_irr,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Group C: regional_summary
# ──────────────────────────────────────────────────────────────────────────────

def regional_summary(per_lead: dict[str, dict]) -> dict:
    """
    Aggregate key features over lead groups.
    per_lead: {lead_name: {feature_name: value}}
    """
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
                for s in ("mean","max","min","std"):
                    result[f"{group_name}_{feat}_{s}"] = float("nan")

    # R progression: slope of R_pos across V1→V6
    prec = ["V1","V2","V3","V4","V5","V6"]
    r_prog = [per_lead[l]["R_pos"] for l in prec
              if l in per_lead and not np.isnan(per_lead[l].get("R_pos", float("nan")))]
    if len(r_prog) >= 3:
        x = np.arange(len(r_prog), dtype=float)
        slope = float(np.polyfit(x, r_prog, 1)[0])
    else:
        slope = float("nan")
    result["precordial_R_progression_slope"] = slope

    # T inversion count / ratio (T_neg < −0.05 mV in any lead)
    t_inv = sum(1 for l in LEADS if l in per_lead and per_lead[l].get("T_neg", 0.0) < -0.05)
    result["T_inversion_count"] = float(t_inv)
    result["T_inversion_ratio"] = float(t_inv / 12)

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Group D: fragile_angles (ablation only)
# ──────────────────────────────────────────────────────────────────────────────

def angle_features(sig: np.ndarray, fid: dict) -> dict:
    """4 angle features per lead. NOT recommended for main models."""
    n = len(sig)
    def v(i): return float(sig[_s(i, 0, n)])

    def _angle(on, pk, off):
        dt1, da1 = (pk - on) / FS, v(pk) - v(on)
        dt2, da2 = (off - pk) / FS, v(off) - v(pk)
        v1 = np.array([dt1, da1]); v2 = np.array([dt2, da2])
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 == 0 or n2 == 0:
            return float("nan")
        return float(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)))

    j80 = _s(fid["j_g"] + int(0.080 * FS), 0, n)
    return {
        "angle_P_Degree":  _angle(fid["p_on"],  fid["p_pk"],  fid["p_off"]),
        "angle_R_Degree":  _angle(fid["q_on_g"], fid["r_idx"], fid["j_g"]),
        "angle_T_Degree":  _angle(fid["t_on"],  fid["t_pk"],  fid["t_off"]),
        "angle_ST_Degree": _angle(fid["s_pk"],  fid["j_g"],   j80),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Quality control features
# ──────────────────────────────────────────────────────────────────────────────

def qc_features(median_signals: np.ndarray, strip_signals: np.ndarray | None,
                gf: dict) -> dict:
    """Signal quality indicators."""
    p_on = gf.get("p_onset") or 100

    # Baseline wander: RMS of pre-P segment (first ~100 samples)
    pre_p = median_signals[:, :max(1, p_on)]
    baseline_rms = float(np.sqrt(np.mean(pre_p ** 2)))

    # High-frequency noise: RMS of (signal − LP40 filtered signal)
    noise_vals = []
    for i in range(12):
        lp = _lp(median_signals[i])
        noise_vals.append(float(np.sqrt(np.mean((median_signals[i] - lp) ** 2))))
    noise_rms = float(np.mean(noise_vals))

    # Clipping: fraction of samples at ±max range (±2.048 V = ±409.6 in 5µV units)
    clip_thr = 2.0   # mV — extremely unlikely in normal ECG
    clip_frac = float(np.mean(np.abs(median_signals) >= clip_thr))

    # Lead signal variance (low → possible flat/missing lead)
    lead_std = float(np.mean([np.std(median_signals[i]) for i in range(12)]))

    return {
        "qc_strip_available":  float(strip_signals is not None),
        "qc_lead_count":       12.0,
        "qc_baseline_rms":     baseline_rms,
        "qc_noise_rms":        noise_rms,
        "qc_clip_fraction":    clip_frac,
        "qc_lead_signal_std":  lead_std,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Record-level processor
# ──────────────────────────────────────────────────────────────────────────────

def process_record(data: bytes, eid: int,
                   groups: set[str] = frozenset({"A","B","C"}),
                   verbose: bool = False,
                   instance: int = 2) -> dict | None:
    parsed = parse_xml(data)
    if parsed is None:
        if verbose: print(f"  [SKIP] eid={eid}: parse failed")
        return None

    med = parsed["median_signals"]
    strip = parsed["strip_signals"]
    rr_s  = (parsed["rr_ms"] or 1000.0) / 1000.0
    gf    = {k: parsed[k] for k in ("p_onset","p_offset","q_onset","q_offset","t_offset")}

    # Baseline removal per lead (0.5 Hz HP)
    med_den = np.vstack([_hp(med[i]) for i in range(12)])

    row: dict = {"eid": eid, "instance": instance}

    # ── QC (always computed) ──────────────────────────────────────────────────
    row.update(qc_features(med_den, strip, gf))

    # ── Group A: morphology_core ──────────────────────────────────────────────
    if "A" in groups:
        row.update(global_timing(gf, rr_s))

        per_lead: dict[str, dict] = {}
        for li, lead in enumerate(LEADS):
            fids   = detect_fiducials(med_den[li], gf)
            morph  = morphology_per_lead(med_den[li], fids)
            per_lead[lead] = morph
            for k, val in morph.items():
                row[f"{lead}_{k}"] = val

            if "D" in groups:
                for k, val in angle_features(med_den[li], fids).items():
                    row[f"angle_{lead}_{k}"] = val   # e.g. angle_I_P_Degree

        # ── Group C: regional_summary (needs per-lead morphology) ─────────────
        if "C" in groups:
            row.update(regional_summary(per_lead))

    # ── Group B: rhythm_strip ─────────────────────────────────────────────────
    if "B" in groups:
        row.update(rhythm_features(strip))

    return row


# ──────────────────────────────────────────────────────────────────────────────
# Source iterators
# ──────────────────────────────────────────────────────────────────────────────

def iter_xml_dir(xml_dir: Path):
    for xf in sorted(xml_dir.glob("*.xml")):
        yield _eid(xf.name), xf.name, xf.read_bytes()


def iter_zip(zip_path: Path, eids: list[int] | None = None,
             instances: list[int] | None = None):
    """
    Yield (eid, instance, name, bytes) from alldata.zip.

    instances: which UKB imaging visits to include (default: [2, 3]).
    """
    wanted  = set(eids)      if eids      else None
    insts   = set(instances) if instances else {2, 3}
    pat = re.compile(r"(\d+)_20205_(\d+)_0\.xml")
    with zipfile.ZipFile(str(zip_path)) as zf:
        for name in zf.namelist():
            if "(1)" in name or not name.endswith(".xml"):
                continue
            m = pat.match(name)
            if not m:
                continue
            eid  = int(m.group(1))
            inst = int(m.group(2))
            if inst not in insts:
                continue
            if wanted and eid not in wanted:
                continue
            yield eid, inst, name, zf.read(name)


# ──────────────────────────────────────────────────────────────────────────────
# Multiprocessing worker  (module-level for pickle)
# ──────────────────────────────────────────────────────────────────────────────

def _ukb_worker(task: tuple) -> dict | None:
    """Unpack (data, eid, instance, groups) tuple — required for pool.imap."""
    data, eid, instance, groups = task
    return process_record(data, eid, groups=groups, instance=instance)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ROOT = Path(__file__).resolve().parents[2]   # Peng_Thesis/

    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip-path", type=Path, default=ROOT / "alldata.zip")
    ap.add_argument("--xml-dir",  type=Path, default=ROOT / "questionable_data/ecg_raw_data")
    ap.add_argument("--from-zip", action="store_true")
    ap.add_argument("--eids",     nargs="*", type=int)
    ap.add_argument("--eid-file", type=Path)
    ap.add_argument("--out-csv",  type=Path,
                    default=Path(__file__).resolve().parents[1]
                            / "outputs/features/handcrafted_curated.csv")
    ap.add_argument("--groups",   nargs="*", default=["A","B","C"],
                    choices=["A","B","C","D"],
                    help="Feature groups to compute (default: A B C; D=angles/ablation)")
    ap.add_argument("--instances", nargs="*", type=int, default=[2, 3],
                    help="UKB ECG instances to include (default: 2 3; use --instances 2 for instance 2 only)")
    ap.add_argument("--workers",  type=int, default=1,
                    help="Parallel worker processes (default: 1; pre-loads all XML before forking)")
    ap.add_argument("--verbose",  action="store_true")
    args = ap.parse_args()

    groups = set(args.groups)
    print(f"Feature groups: {sorted(groups)}", flush=True)
    print(f"Instances: {sorted(args.instances)}", flush=True)

    eids: list[int] | None = args.eids
    if args.eid_file and args.eid_file.exists():
        eids = [int(x.strip()) for x in args.eid_file.read_text().splitlines() if x.strip()]

    source = (iter_zip(args.zip_path, eids, instances=args.instances)
              if args.from_zip and args.zip_path.exists()
              else iter_xml_dir(args.xml_dir))
    print(f"Source: {args.zip_path if args.from_zip else args.xml_dir}", flush=True)

    rows: list[dict] = []

    if args.workers > 1:
        from multiprocessing import Pool

        def _task_gen():
            for eid, inst, _, data in source:
                yield (data, eid, inst, groups)

        print(f"Workers={args.workers}  streaming from zip via imap (memory-safe) …", flush=True)
        with Pool(args.workers) as pool:
            for i, row in enumerate(pool.imap(_ukb_worker, _task_gen(), chunksize=8)):
                if row is not None:
                    rows.append(row)
                if (i + 1) % 1000 == 0:
                    print(f"  {i+1:6d} processed, {len(rows)} succeeded", flush=True)
        print(f"Done: {len(rows):,} succeeded", flush=True)
    else:
        for i, (eid, inst, name, data) in enumerate(source):
            row = process_record(data, eid, groups=groups, verbose=args.verbose, instance=inst)
            if row:
                rows.append(row)
            if (i + 1) % 1000 == 0:
                print(f"  {i+1:6d} processed, {len(rows)} succeeded", flush=True)

    if not rows:
        print("No records produced.")
        return

    df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    n_feat = df.shape[1] - 1
    print(f"\nSaved → {args.out_csv}")
    print(f"  {len(df)} subjects × {n_feat} features")

    # Feature group summary
    a_cols = [c for c in df.columns if c != "eid" and not c.startswith(("global_","rhythm_","qc_","angle_")) and
              any(c.startswith(l+"_") for l in LEADS)]
    b_cols = [c for c in df.columns if c.startswith("rhythm_")]
    c_cols = [c for c in df.columns if any(c.startswith(g+"_") for g in LEAD_GROUPS) or
              c in ("T_inversion_count","T_inversion_ratio","precordial_R_progression_slope")]
    d_cols = [c for c in df.columns if c.startswith("angle_")]   # angle_{lead}_{feat}
    g_cols = [c for c in df.columns if c.startswith("global_")]
    qc_c   = [c for c in df.columns if c.startswith("qc_")]

    print(f"\n  A morphology per-lead : {len(a_cols):3d} features  (12 leads × ~{len(a_cols)//12})")
    print(f"    global timing       : {len(g_cols):3d} features")
    print(f"  B rhythm_strip        : {len(b_cols):3d} features")
    print(f"  C regional_summary    : {len(c_cols):3d} features")
    print(f"  D fragile_angles      : {len(d_cols):3d} features")
    print(f"    qc_*                : {len(qc_c):3d} features")


if __name__ == "__main__":
    main()
