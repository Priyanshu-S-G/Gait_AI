"""
Experiment 5 — Core Pipeline: Causal Thresholding, Temporal Confirmation, Cooldown, and Evaluation
Reuses Experiment 4's validated DAPHNET loader & feature extractor without modifying Experiments 1-4.
"""
from collections import deque
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from research.experiments.exp4_dataset_window_benchmark.exp4_pipeline import (
    load_daphnet_recordings,
    extract_windows_from_recordings,
    build_model,
    compute_interval_union_sec,
    group_false_warnings,
)


def extract_daphnet_exp5_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, Dict[str, Any]]:
    """
    Extracts the fixed Experiment 4 baseline DAPHNET dataset:
      - Left shank [1, 2, 3], 64 Hz
      - Window = 0.5 s (32 samples), Stride = 0.25 s (16 samples)
      - Horizon = 3.0 s (192 samples)
    """
    recs = load_daphnet_recordings()
    return extract_windows_from_recordings(
        recs, window_samples=32, stride_samples=16, horizon_sec=3.0, use_magnitude_only=False
    )


def apply_causal_postprocessing(
    meta_df: pd.DataFrame,
    raw_warning: np.ndarray,
    k: int = 1,
    n: int = 1,
    cooldown_sec: float = 0.0,
    stride_samples: int = 16,
) -> Dict[str, Any]:
    """
    Applies causal temporal confirmation (k-of-n) and causal cooldown chronologically per recording.

    Rules:
      1. Windows within each recording are sorted chronologically by window_end_sample.
      2. Confirmation buffer (deque of length n) resets at recording boundaries and across
         discontinuities (gaps > stride_samples, e.g. label 0 pauses).
      3. A confirmed warning is emitted at window_end_sec of the k-th positive window
         (never retrospectively).
      4. If cooldown_sec > 0.0: an emitted warning suppresses subsequent triggers until
         (window_end_sec - last_emitted_sec >= cooldown_sec).
      5. If cooldown_sec == 0.0: contiguous/overlapping Non-FoG confirmed warnings are grouped
         via gap <= 0.0 s (matching Experiment 2/4 baseline event grouping).
    """
    df = meta_df.copy()
    df["orig_idx"] = np.arange(len(df))
    df["raw_warning"] = raw_warning.astype(int)

    confirmed_arr = np.zeros(len(df), dtype=int)
    emitted_arr = np.zeros(len(df), dtype=int)

    for _, rec_g in df.groupby("recording_id", sort=False):
        rec_g = rec_g.sort_values("window_end_sample")
        buf = deque(maxlen=n)
        prev_w_start: Optional[int] = None
        last_emitted_time: Optional[float] = None

        for row in rec_g.itertuples(index=False):
            idx = row.orig_idx
            w_start = int(row.window_start_sample)
            w_end_sec = float(row.window_end_sec)
            r_warn = int(row.raw_warning)

            # Reset confirmation buffer on discontinuity (e.g. unannotated label 0 gap)
            if prev_w_start is not None and (w_start - prev_w_start) > stride_samples:
                buf.clear()
            prev_w_start = w_start

            buf.append(r_warn)
            is_confirmed = 1 if (len(buf) >= k and sum(buf) >= k) else 0
            confirmed_arr[idx] = is_confirmed

            if is_confirmed == 1:
                if cooldown_sec > 0.0:
                    if last_emitted_time is None or (w_end_sec - last_emitted_time) >= cooldown_sec - 1e-9:
                        emitted_arr[idx] = 1
                        last_emitted_time = w_end_sec
                else:
                    emitted_arr[idx] = 1

    df["confirmed_warning"] = confirmed_arr
    df["emitted_warning"] = emitted_arr

    # Secondary window-level metrics (comparing emitted/confirmed Pre-FoG decision vs actual_class == 1)
    y_true_bin = (df["actual_class"].to_numpy() == 1).astype(int)
    y_pred_bin = df["confirmed_warning"].to_numpy()
    prec, rec, f1, _ = precision_recall_fscore_support(y_true_bin, y_pred_bin, labels=[0, 1], zero_division=0)

    # Episode-level advance warning evaluation using emitted_warning (strictly lead_time_sec > 0)
    prefog_df = df[df["actual_class"] == 1].copy()
    if prefog_df.empty:
        eligible_eps = 0
        warned_eps = 0
        coincident_eps = 0
        lead_times = []
    else:
        prefog_df["lead_time_sec"] = prefog_df["fog_onset_sec"] - prefog_df["window_end_sec"]
        ep_groups = prefog_df.groupby("fog_episode_id", sort=False)
        eligible_eps = len(ep_groups)
        warned_eps = 0
        coincident_eps = 0
        lead_times = []
        for _, ep_g in ep_groups:
            pos = ep_g[ep_g["emitted_warning"] == 1]
            if not pos.empty:
                adv = pos[pos["lead_time_sec"] > 1e-9]
                if not adv.empty:
                    warned_eps += 1
                    lead_times.append(float(adv["lead_time_sec"].max()))
                elif (pos["lead_time_sec"] >= -1e-9).any():
                    coincident_eps += 1

    # Non-FoG exposure (interval union) & false warnings
    nonfog_df = df[df["actual_class"] == 0]
    exposure_sec = 0.0
    if not nonfog_df.empty:
        for _, rg in nonfog_df.groupby("recording_id", sort=False):
            exposure_sec += compute_interval_union_sec(
                rg["window_start_sec"].to_numpy(),
                rg["window_end_sec"].to_numpy(),
            )
    exposure_hours = exposure_sec / 3600.0

    raw_nonfog_warnings = int((nonfog_df["raw_warning"] == 1).sum())
    if cooldown_sec > 0.0:
        # Each emitted warning during Non-FoG is already separated by >= cooldown_sec
        false_warning_events = int((nonfog_df["emitted_warning"] == 1).sum())
    else:
        # Group contiguous/overlapping confirmed Non-FoG warnings per recording
        fa_df = nonfog_df[nonfog_df["emitted_warning"] == 1]
        false_warning_events = group_false_warnings(fa_df, gap_sec=0.0)

    fa_per_hour = (false_warning_events / exposure_hours) if exposure_hours > 0 else 0.0
    ep_sens_pct = (100.0 * warned_eps / eligible_eps) if eligible_eps > 0 else 0.0

    return {
        "eligible_episodes": int(eligible_eps),
        "warned_episodes": int(warned_eps),
        "missed_episodes": int(eligible_eps - warned_eps),
        "onset_coincident_only": int(coincident_eps),
        "episode_sensitivity_pct": round(ep_sens_pct, 2),
        "lead_time_median_sec": round(float(np.median(lead_times)), 3) if lead_times else None,
        "lead_time_mean_sec": round(float(np.mean(lead_times)), 3) if lead_times else None,
        "lead_times_sec": [round(float(x), 3) for x in lead_times],
        "nonfog_exposure_hours": round(exposure_hours, 4),
        "raw_nonfog_warning_windows": raw_nonfog_warnings,
        "post_processing_fa_events": int(false_warning_events),
        "false_warnings_per_hour": round(fa_per_hour, 2),
        "prefog_window_precision": round(float(prec[1]), 4),
        "prefog_window_recall": round(float(rec[1]), 4),
        "prefog_window_f1": round(float(f1[1]), 4),
    }
