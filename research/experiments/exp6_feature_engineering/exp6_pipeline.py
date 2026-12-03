"""
Experiment 6 — Causal Feature Engineering Pipeline
Computes:
  A. Baseline (18): 6 statistical features x 3 axes
  B. Frequency (24): 8 spectral features x 3 axes (DC-removed rFFT at 64 Hz)
  C. Temporal (9): causal first-order differences across contiguous windows + intra-window magnitude trend/shift
  D. Cross-Axis (12): 3 pairwise correlations + 3 covariances + 6 magnitude statistics
All features are strictly causal (using only samples <= window_end).
"""
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd

from research.experiments.exp4_dataset_window_benchmark.exp4_pipeline import (
    load_daphnet_recordings,
    compute_window_features,
)
from research.experiments.exp5_false_alarm_suppression.exp5_pipeline import extract_daphnet_exp5_data

AXES = ["fwd", "vert", "lat"]


def get_feature_names() -> Dict[str, List[str]]:
    base = []
    for ax in AXES:
        for stat in ["mean", "std", "min", "max", "rms", "mean_abs_diff"]:
            base.append(f"base_{ax}_{stat}")

    freq = []
    for ax in AXES:
        for fstat in [
            "dom_freq_hz", "spec_centroid_hz", "spec_entropy",
            "energy_loco_0_3hz", "energy_freeze_3_8hz", "energy_high_gt8hz",
            "freeze_index", "total_ac_energy"
        ]:
            freq.append(f"freq_{ax}_{fstat}")

    temp = [
        "temp_dmean_fwd", "temp_dmean_vert", "temp_dmean_lat",
        "temp_dvar_fwd", "temp_dvar_vert", "temp_dvar_lat",
        "temp_drms_total", "temp_mag_slope", "temp_mag_var_ratio"
    ]

    cross = [
        "cross_corr_xy", "cross_corr_xz", "cross_corr_yz",
        "cross_cov_xy", "cross_cov_xz", "cross_cov_yz",
    ] + [f"cross_mag_{s}" for s in ["mean", "std", "min", "max", "rms", "mean_abs_diff"]]

    return {
        "base": base,
        "freq": freq,
        "temp": temp,
        "cross": cross,
    }


def compute_frequency_features(seg: np.ndarray, fs: float = 64.0) -> List[float]:
    """8 DC-removed spectral features per axis (24 total)."""
    n = seg.shape[0]
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    # Exclude DC (index 0)
    ac_freqs = freqs[1:]
    feats = []
    for c in range(seg.shape[1]):
        sig = seg[:, c] - np.mean(seg[:, c])
        spec = np.abs(np.fft.rfft(sig))[1:] ** 2
        total_e = float(np.sum(spec))
        if total_e <= 1e-12:
            feats.extend([0.0] * 8)
            continue
        p = spec / total_e
        dom_freq = float(ac_freqs[int(np.argmax(spec))])
        centroid = float(np.sum(ac_freqs * p))
        p_nz = p[p > 1e-12]
        entropy = float(-np.sum(p_nz * np.log2(p_nz)) / np.log2(len(p))) if len(p) > 1 else 0.0

        loco_e = float(np.sum(spec[(ac_freqs >= 0.5) & (ac_freqs <= 3.0)]))
        freeze_e = float(np.sum(spec[(ac_freqs > 3.0) & (ac_freqs <= 8.0)]))
        high_e = float(np.sum(spec[ac_freqs > 8.0]))
        freeze_idx = float(freeze_e / (loco_e + 1e-9))

        feats.extend([dom_freq, centroid, entropy, loco_e, freeze_e, high_e, freeze_idx, total_e])
    return feats


def compute_cross_axis_features(seg: np.ndarray) -> List[float]:
    """3 pairwise correlations + 3 covariances + 6 magnitude stats (12 total)."""
    x, y, z = seg[:, 0], seg[:, 1], seg[:, 2]
    cov_mat = np.cov(seg, rowvar=False)
    cov_xy, cov_xz, cov_yz = float(cov_mat[0, 1]), float(cov_mat[0, 2]), float(cov_mat[1, 2])

    def _safe_corr(a, b, cov_ab):
        sa, sb = np.std(a), np.std(b)
        if sa < 1e-9 or sb < 1e-9:
            return 0.0
        return float(np.clip(cov_ab / (sa * sb), -1.0, 1.0))

    corr_xy = _safe_corr(x, y, cov_xy)
    corr_xz = _safe_corr(x, z, cov_xz)
    corr_yz = _safe_corr(y, z, cov_yz)

    mag = np.sqrt(np.sum(seg * seg, axis=1, keepdims=True))
    mag_stats = compute_window_features(mag)
    return [corr_xy, corr_xz, corr_yz, cov_xy, cov_xz, cov_yz] + mag_stats


def extract_all_features_daphnet() -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Reuses Experiment 4/5's exact DAPHNET windowing & label construction (52,180 windows),
    and extracts Frequency (24), Temporal (9), and Cross-Axis (12) causal features
    for those exact windows.
    """
    Xb, y, subj_arr, meta_df, _ = extract_daphnet_exp5_data()
    recs = {r["recording_id"]: r["acc"] for r in load_daphnet_recordings()}

    n_win = len(y)
    Xf = np.zeros((n_win, 24), dtype=np.float32)
    Xt = np.zeros((n_win, 9), dtype=np.float32)
    Xc = np.zeros((n_win, 12), dtype=np.float32)

    window_samples = 32
    stride_samples = 16
    fs = 64.0
    t_idx = np.arange(window_samples, dtype=float)
    t_centered = t_idx - np.mean(t_idx)
    t_denom = float(np.sum(t_centered ** 2))

    # Process chronologically per recording so causal temporal dynamics are exact
    for rec_id, rec_g in meta_df.groupby("recording_id", sort=False):
        acc = recs[rec_id]
        rec_g = rec_g.sort_values("window_end_sample")
        prev_w_start = None
        prev_means = None
        prev_vars = None
        prev_rms_tot = None

        for idx, row in rec_g.iterrows():
            w_start = int(row["window_start_sample"])
            w_end = int(row["window_end_sample"])
            seg = acc[w_start:w_end]

            Xf[idx] = compute_frequency_features(seg, fs=fs)
            Xc[idx] = compute_cross_axis_features(seg)

            cur_means = np.mean(seg, axis=0)
            cur_vars = np.var(seg, axis=0)
            cur_rms_tot = float(np.sqrt(np.mean(np.sum(seg * seg, axis=1))))

            if prev_w_start is not None and (w_start - prev_w_start) <= stride_samples:
                dmean = (cur_means - prev_means).tolist()
                dvar = (cur_vars - prev_vars).tolist()
                drms = cur_rms_tot - prev_rms_tot
            else:
                dmean = [0.0, 0.0, 0.0]
                dvar = [0.0, 0.0, 0.0]
                drms = 0.0

            prev_w_start = w_start
            prev_means = cur_means
            prev_vars = cur_vars
            prev_rms_tot = cur_rms_tot

            mag = np.sqrt(np.sum(seg * seg, axis=1))
            slope = float(np.sum(t_centered * (mag - np.mean(mag))) / t_denom)
            half = window_samples // 2
            v1 = float(np.var(mag[:half]))
            v2 = float(np.var(mag[half:]))
            var_ratio = float(v2 / (v1 + 1e-6))
            Xt[idx] = dmean + dvar + [drms, slope, var_ratio]

    feature_dict = {
        "Baseline_18": Xb,
        "Baseline_Plus_Frequency_42": np.hstack([Xb, Xf]),
        "Baseline_Plus_Temporal_27": np.hstack([Xb, Xt]),
        "Baseline_Plus_CrossAxis_30": np.hstack([Xb, Xc]),
        "Combined_All_63": np.hstack([Xb, Xf, Xt, Xc]),
    }
    return feature_dict, y, subj_arr, meta_df
