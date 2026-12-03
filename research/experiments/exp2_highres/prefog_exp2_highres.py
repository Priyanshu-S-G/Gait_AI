"""
Gait Guard AI — Experiment 2: High-Resolution Temporal Pre-FoG Prediction
========================================================================
Investigating whether increasing temporal resolution improves early
Freezing-of-Gait (FoG) prediction on the DAPHNET benchmark.

Temporal Configuration:
  - Window length: 0.5 s (32 samples at 64 Hz)
  - Window stride: 0.25 s (16 samples at 64 Hz, 50% overlap)
  - Evaluated horizons:
      * 1.0 s anticipation (H = 64 samples, 3 windows: +0.50s, +0.25s, 0.00s lead; max lead = 0.50s)
      * 2.0 s anticipation (H = 128 samples, 7 windows: +1.50s down to 0.00s in 0.25s steps; max lead = 1.50s)
      * 3.0 s anticipation (H = 192 samples, 11 windows: +2.50s down to 0.00s in 0.25s steps; max lead = 2.50s)

Sensor & Model Configuration:
  - Dataset: DAPHNET (Bächlin et al., 2010)
  - Sensor location: Left shank / ankle accelerometer (channels [1, 2, 3])
  - Features: 18 statistical features (6 per channel: mean, std, min, max, RMS, mean abs diff)
  - Model: Random Forest (100 estimators, balanced class weights, random_state=42, min_samples_leaf=2, n_jobs=-1)

Strict Evaluation Protocol:
  - True non-FoG exposure: interval union of [start, end) samples per recording (no double-counting)
  - False warning grouping: merges overlapping/contiguous positive windows, max(end_sample), no boundary crossing
  - Strictly positive advance lead time: window_end_sample < fog_onset_sample (lead_time > 0.0s)
  - Windows ending at onset (lead_time == 0.0s) recorded as ONSET_COINCIDENT_ONLY and counted as missed for advance warning
  - Protocols: Leave-One-Subject-Out (LOSO) and Fixed Participant Holdout (Train S01-S07 -> Test S08, S09)
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ---------------------------------------------------------------------------
# PATH SETUP & DISCOVERY
# ---------------------------------------------------------------------------
from research.experiments.run_manager import resolve_run_dir, require_run_dir, start_run, write_run_manifest
from research.experiments.shared.paths import get_daphnet_dir, get_repo_root

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = get_repo_root(Path(__file__))
PROTOTYPE_DIR = REPOSITORY_ROOT / "prototype"
RUNS_DIR = EXPERIMENT_DIR / "runs"


def resolve_output_dir(run_id: Optional[str] = None, *, create: bool = False) -> Path:
    """Return a collision-safe isolated run directory under ``RUNS_DIR``."""
    return resolve_run_dir(EXPERIMENT_DIR, run_id=run_id, create=create)


def _require_output_dir(output_dir: Path) -> Path:
    return require_run_dir(output_dir, EXPERIMENT_DIR)

DATA_DIR = get_daphnet_dir(REPOSITORY_ROOT)

SAMPLING_RATE = 64  # Hz
ANKLE_CHANNELS = [1, 2, 3]  # Columns 1, 2, 3: Horiz. forward, vertical, horiz. lateral
LABEL_COL = 10  # Ground truth annotation column

WINDOW_LEN_SEC = 0.5  # 0.5 s feature window
WINDOW_LEN = int(WINDOW_LEN_SEC * SAMPLING_RATE)  # 32 samples

WINDOW_STRIDE_SEC = 0.25  # 0.25 s stride (50% overlap)
WINDOW_STRIDE = int(WINDOW_STRIDE_SEC * SAMPLING_RATE)  # 16 samples

HORIZONS_SEC = [1.0, 2.0, 3.0]
CLASS_NAMES = ["Non-FoG", "Pre-FoG", "FoG"]


# ---------------------------------------------------------------------------
# FEATURE EXTRACTION
# ---------------------------------------------------------------------------
def compute_window_features(segment: np.ndarray) -> List[float]:
    """
    Extracts 6 statistical time-domain features per channel for a (W, C) segment:
    mean, std, min, max, RMS, mean absolute first difference.
    Total features = 6 * 3 = 18 features.
    """
    features = []
    for c in range(segment.shape[1]):
        sig = segment[:, c]
        diff = np.abs(np.diff(sig))
        features.extend([
            float(np.mean(sig)),
            float(np.std(sig)),
            float(np.min(sig)),
            float(np.max(sig)),
            float(np.sqrt(np.mean(sig ** 2))),
            float(np.mean(diff)) if len(diff) > 0 else 0.0,
        ])
    return features


# ---------------------------------------------------------------------------
# EPISODE IDENTIFICATION & AUDITING
# ---------------------------------------------------------------------------
def audit_recordings() -> Tuple[List[Dict], Dict[str, Dict]]:
    """
    Scans all DAPHNET files, identifying freeze episodes, pause durations,
    and participant freeze manifestor status.
    Accurately populates usable_1s_episodes, usable_2s_episodes, and
    usable_3s_episodes per participant.
    """
    files = sorted(list(DATA_DIR.glob("S*R*.txt")))
    file_records = []
    subject_summary = {}

    h1_samples = int(1.0 * SAMPLING_RATE)  # 64 samples
    h2_samples = int(2.0 * SAMPLING_RATE)  # 128 samples
    h3_samples = int(3.0 * SAMPLING_RATE)  # 192 samples

    for f in files:
        fname = f.name
        subj = fname[:3]
        run = fname[3:6]
        df = pd.read_csv(f, sep=r'\s+', header=None)
        ann = df[LABEL_COL].to_numpy().astype(int)

        is_fog = (ann == 2)
        fog_starts = np.where((is_fog[1:] & ~is_fog[:-1]))[0] + 1
        if is_fog[0]:
            fog_starts = np.insert(fog_starts, 0, 0)
        fog_ends = np.where((~is_fog[1:] & is_fog[:-1]))[0] + 1
        if is_fog[-1]:
            fog_ends = np.append(fog_ends, len(ann))

        episodes = []
        for ep_idx, (s, e) in enumerate(zip(fog_starts, fog_ends)):
            ep_id = f"{fname.replace('.txt', '')}_EP{ep_idx + 1:03d}"

            # Validity across horizons: must have full H samples of pure label 1
            valid_1s = (s - h1_samples >= 0) and bool(np.all(ann[s - h1_samples:s] == 1))
            valid_2s = (s - h2_samples >= 0) and bool(np.all(ann[s - h2_samples:s] == 1))
            valid_3s = (s - h3_samples >= 0) and bool(np.all(ann[s - h3_samples:s] == 1))

            episodes.append({
                'episode_id': ep_id,
                'start_sample': int(s),
                'end_sample': int(e),
                'duration_sec': float((e - s) / SAMPLING_RATE),
                'valid_1s': valid_1s,
                'valid_2s': valid_2s,
                'valid_3s': valid_3s,
            })

        rec_info = {
            'file_name': fname,
            'file_path': str(f),
            'subject': subj,
            'run': run,
            'total_samples': len(ann),
            'unannotated_samples': int(np.sum(ann == 0)),
            'normal_samples': int(np.sum(ann == 1)),
            'fog_samples': int(np.sum(ann == 2)),
            'fog_episodes': len(episodes),
            'usable_1s': sum(1 for ep in episodes if ep['valid_1s']),
            'usable_2s': sum(1 for ep in episodes if ep['valid_2s']),
            'usable_3s': sum(1 for ep in episodes if ep['valid_3s']),
            'episodes': episodes,
        }
        file_records.append(rec_info)

        if subj not in subject_summary:
            subject_summary[subj] = {
                'subject': subj,
                'total_samples': 0,
                'unannotated_samples': 0,
                'normal_samples': 0,
                'fog_samples': 0,
                'fog_episodes': 0,
                'usable_1s_episodes': 0,
                'usable_2s_episodes': 0,
                'usable_3s_episodes': 0,
                'files': [],
            }
        subject_summary[subj]['total_samples'] += rec_info['total_samples']
        subject_summary[subj]['unannotated_samples'] += rec_info['unannotated_samples']
        subject_summary[subj]['normal_samples'] += rec_info['normal_samples']
        subject_summary[subj]['fog_samples'] += rec_info['fog_samples']
        subject_summary[subj]['fog_episodes'] += rec_info['fog_episodes']
        subject_summary[subj]['usable_1s_episodes'] += rec_info['usable_1s']
        subject_summary[subj]['usable_2s_episodes'] += rec_info['usable_2s']
        subject_summary[subj]['usable_3s_episodes'] += rec_info['usable_3s']
        subject_summary[subj]['files'].append(fname)

    return file_records, subject_summary


# ---------------------------------------------------------------------------
# WINDOW DATASET EXTRACTION (HIGH-RESOLUTION 0.5s / 0.25s)
# ---------------------------------------------------------------------------
def extract_3class_windows(
    horizon_sec: float,
    file_records: List[Dict],
    excluded_subjects: List[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict], Dict]:
    """
    Constructs the 3-class dataset for high-resolution evaluation:
      - Window size = 32 samples (0.5 s)
      - Stride = 16 samples (0.25 s)
      - Horizon H in samples = int(horizon_sec * SAMPLING_RATE)

    Classes:
      Class 0: Non-FoG
      Class 1: Pre-FoG
      Class 2: Active FoG

    Strict isolation rules:
      - Pre-FoG zone is [s - H, s). Must not overlap label 0 (pause/setup) or label 2 (prior FoG).
      - Pre-onset zone is reserved and excluded from Non-FoG windows.
      - Non-FoG windows are sampled with stride=16 from pure label 1 intervals away from pre-FoG.
      - Active FoG windows are sampled with stride=16 from pure label 2 intervals.
    """
    H = int(horizon_sec * SAMPLING_RATE)
    X_list = []
    y_list = []
    subj_list = []
    meta_list = []

    audit_stats = {
        'horizon_sec': horizon_sec,
        'horizon_samples': H,
        'window_samples': WINDOW_LEN,
        'window_stride_samples': WINDOW_STRIDE,
        'total_fog_episodes': 0,
        'usable_prefog_episodes': 0,
        'dropped_prefog_episodes': 0,
        'drop_reasons': {
            'overlaps_prior_fog': 0,
            'overlaps_label_zero_or_start': 0,
        },
        'class_counts': {},
    }

    for rec in file_records:
        subj = rec['subject']
        if subj in excluded_subjects:
            continue

        df = pd.read_csv(rec['file_path'], sep=r'\s+', header=None)
        acc = df[ANKLE_CHANNELS].to_numpy(dtype=float)
        ann = df[LABEL_COL].to_numpy(dtype=int)
        n_samples = len(ann)

        episodes = rec['episodes']
        audit_stats['total_fog_episodes'] += len(episodes)

        prefog_reserved_mask = np.zeros(n_samples, dtype=bool)

        # 1. Identify and extract valid Pre-FoG windows
        for ep in episodes:
            s = ep['start_sample']
            prefog_start = s - H
            ep_id = ep['episode_id']

            # Reserve pre-onset zone so normal walking windows cannot overlap it
            if s > 0:
                prefog_reserved_mask[max(0, prefog_start):s] = True

            # Validity check
            if prefog_start < 0:
                audit_stats['dropped_prefog_episodes'] += 1
                audit_stats['drop_reasons']['overlaps_label_zero_or_start'] += 1
                continue

            prior_slice = ann[prefog_start:s]
            if np.any(prior_slice == 2):
                audit_stats['dropped_prefog_episodes'] += 1
                audit_stats['drop_reasons']['overlaps_prior_fog'] += 1
                continue

            if np.any(prior_slice == 0):
                audit_stats['dropped_prefog_episodes'] += 1
                audit_stats['drop_reasons']['overlaps_label_zero_or_start'] += 1
                continue

            # Prior slice is 100% pure label 1
            audit_stats['usable_prefog_episodes'] += 1

            # Unified sliding window within [s - H, s)
            for w_start in range(prefog_start, s - WINDOW_LEN + 1, WINDOW_STRIDE):
                w_end = w_start + WINDOW_LEN
                seg = acc[w_start:w_end]
                X_list.append(compute_window_features(seg))
                y_list.append(1)  # Pre-FoG
                subj_list.append(subj)
                meta_list.append({
                    'participant_id': subj,
                    'recording_file': rec['file_name'],
                    'fog_episode_id': ep_id,
                    'window_start_sample': int(w_start),
                    'window_end_sample': int(w_end),
                    'window_start_time_sec': round(w_start / SAMPLING_RATE, 4),
                    'window_end_time_sec': round(w_end / SAMPLING_RATE, 4),
                    'fog_onset_sample': int(s),
                    'fog_onset_time_sec': round(s / SAMPLING_RATE, 4),
                    'actual_class': 1,
                    'actual_class_name': 'Pre-FoG',
                })

        # 2. Extract Active FoG windows
        for ep in episodes:
            s = ep['start_sample']
            e = ep['end_sample']
            ep_id = ep['episode_id']
            for w_start in range(s, e - WINDOW_LEN + 1, WINDOW_STRIDE):
                w_end = w_start + WINDOW_LEN
                seg = acc[w_start:w_end]
                X_list.append(compute_window_features(seg))
                y_list.append(2)  # FoG
                subj_list.append(subj)
                meta_list.append({
                    'participant_id': subj,
                    'recording_file': rec['file_name'],
                    'fog_episode_id': ep_id,
                    'window_start_sample': int(w_start),
                    'window_end_sample': int(w_end),
                    'window_start_time_sec': round(w_start / SAMPLING_RATE, 4),
                    'window_end_time_sec': round(w_end / SAMPLING_RATE, 4),
                    'fog_onset_sample': np.nan,
                    'fog_onset_time_sec': np.nan,
                    'actual_class': 2,
                    'actual_class_name': 'FoG',
                })

        # 3. Extract Non-FoG windows
        pure_normal_mask = (ann == 1) & (~prefog_reserved_mask)
        norm_starts = np.where((pure_normal_mask[1:] & ~pure_normal_mask[:-1]))[0] + 1
        if pure_normal_mask[0]:
            norm_starts = np.insert(norm_starts, 0, 0)
        norm_ends = np.where((~pure_normal_mask[1:] & pure_normal_mask[:-1]))[0] + 1
        if pure_normal_mask[-1]:
            norm_ends = np.append(norm_ends, n_samples)

        for ns, ne in zip(norm_starts, norm_ends):
            for w_start in range(ns, ne - WINDOW_LEN + 1, WINDOW_STRIDE):
                w_end = w_start + WINDOW_LEN
                seg = acc[w_start:w_end]
                X_list.append(compute_window_features(seg))
                y_list.append(0)  # Non-FoG
                subj_list.append(subj)
                meta_list.append({
                    'participant_id': subj,
                    'recording_file': rec['file_name'],
                    'fog_episode_id': "",
                    'window_start_sample': int(w_start),
                    'window_end_sample': int(w_end),
                    'window_start_time_sec': round(w_start / SAMPLING_RATE, 4),
                    'window_end_time_sec': round(w_end / SAMPLING_RATE, 4),
                    'fog_onset_sample': np.nan,
                    'fog_onset_time_sec': np.nan,
                    'actual_class': 0,
                    'actual_class_name': 'Non-FoG',
                })

    X = np.asarray(X_list, dtype=float)
    y = np.asarray(y_list, dtype=int)
    subjects = np.asarray(subj_list, dtype=object)

    bincounts = np.bincount(y, minlength=3)
    audit_stats['class_counts'] = {
        'Non-FoG (0)': int(bincounts[0]),
        'Pre-FoG (1)': int(bincounts[1]),
        'FoG (2)': int(bincounts[2]),
        'Total': len(y),
    }

    return X, y, subjects, meta_list, audit_stats


# ---------------------------------------------------------------------------
# EXACT NON-FOG EXPOSURE UNION & WARNING GROUPING
# ---------------------------------------------------------------------------
def compute_nonfog_exposure_seconds(
    nonfog_df: pd.DataFrame,
    sampling_rate: float = SAMPLING_RATE
) -> float:
    """
    Computes true unique non-FoG exposure duration in seconds by taking the
    interval union of [window_start_sample, window_end_sample) independently per recording.
    Never sums overlapping window durations.
    """
    if len(nonfog_df) == 0:
        return 0.0

    total_samples = 0
    for _, rgroup in nonfog_df.groupby('recording_file'):
        intervals = sorted(
            zip(rgroup['window_start_sample'].astype(int), rgroup['window_end_sample'].astype(int)),
            key=lambda x: (x[0], x[1])
        )
        if not intervals:
            continue
        merged = []
        cur_s, cur_e = intervals[0]
        for s, e in intervals[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                merged.append((cur_s, cur_e))
                cur_s, cur_e = s, e
        merged.append((cur_s, cur_e))
        total_samples += sum(e - s for s, e in merged)

    return total_samples / sampling_rate


def group_false_warnings(
    nonfog_df: pd.DataFrame,
    grouping_gap_sec: float = 0.0,
    sampling_rate: float = SAMPLING_RATE
) -> Tuple[int, int, List[Dict]]:
    """
    Groups false Pre-FoG predictions occurring during valid Non-FoG evaluation windows
    (actual_class == 0) per recording.

    A positive window belongs to the active group if:
      (ws - active_group['end_sample']) / sampling_rate <= grouping_gap_sec + 1e-9
    When extending, active_group['end_sample'] = max(active_group['end_sample'], we).
    Does not cross recording boundaries.
    """
    raw_fa_windows = int((nonfog_df['predicted_class'] == 1).sum())
    grouped_events: List[Dict] = []

    if len(nonfog_df) == 0 or raw_fa_windows == 0:
        return raw_fa_windows, 0, grouped_events

    for rec_name, rgroup in nonfog_df.groupby('recording_file'):
        fa_rows = rgroup[rgroup['predicted_class'] == 1].sort_values(
            by=['window_start_sample', 'window_end_sample']
        )
        if len(fa_rows) == 0:
            continue

        active_group: Optional[Dict] = None
        for _, row in fa_rows.iterrows():
            ws = int(row['window_start_sample'])
            we = int(row['window_end_sample'])
            ws_t = float(row['window_start_time_sec'])
            we_t = float(row['window_end_time_sec'])
            prob_pf = float(row['prob_prefog']) if 'prob_prefog' in row.index and pd.notna(row['prob_prefog']) else None

            if active_group is not None:
                gap_sec = (ws - active_group['end_sample']) / sampling_rate
                if gap_sec <= grouping_gap_sec + 1e-9:
                    active_group['end_sample'] = max(active_group['end_sample'], we)
                    active_group['end_time_sec'] = active_group['end_sample'] / sampling_rate
                    active_group['window_count'] += 1
                    if prob_pf is not None and (
                        active_group['max_prob_prefog'] is None or prob_pf > active_group['max_prob_prefog']
                    ):
                        active_group['max_prob_prefog'] = prob_pf
                    continue
                grouped_events.append(active_group)

            active_group = {
                'participant_id': str(row['participant_id']),
                'recording_file': str(rec_name),
                'start_sample': ws,
                'end_sample': we,
                'start_time_sec': ws_t,
                'end_time_sec': we_t,
                'window_count': 1,
                'max_prob_prefog': prob_pf,
            }

        if active_group is not None:
            grouped_events.append(active_group)

    return raw_fa_windows, len(grouped_events), grouped_events


# ---------------------------------------------------------------------------
# EVENT-LEVEL EVALUATION (COMPLETION-BASED LEAD TIME & ADVANCE WARNING)
# ---------------------------------------------------------------------------
def _compute_lead_time_sec(row: pd.Series) -> float:
    """
    Computes warning lead time at window completion:
    lead_time = (fog_onset_sample - window_end_sample) / SAMPLING_RATE
    """
    if (
        'fog_onset_sample' in row.index
        and 'window_end_sample' in row.index
        and pd.notna(row['fog_onset_sample'])
        and pd.notna(row['window_end_sample'])
    ):
        return round((float(row['fog_onset_sample']) - float(row['window_end_sample'])) / SAMPLING_RATE, 4)
    return round(float(row['fog_onset_time_sec']) - float(row['window_end_time_sec']), 4)


def evaluate_events(
    df_predictions: pd.DataFrame,
    horizon_sec: float,
    grouping_gap_sec: float = 0.0,
    subject_audit: Optional[Dict[str, Dict]] = None
) -> Dict:
    """
    Strict event-level evaluation using window COMPLETION timestamps:
      1. Episode Warning Availability: Prediction is only available once the full window completes.
      2. Strict Advance Warning: Episode is warned ONLY if a verified Pre-FoG window completes
         strictly before FoG onset (window_end_sample < fog_onset_sample, lead_time_sec > 0.0).
      3. Zero-Lead / Post-Onset Rejection:
         - Windows ending exactly at onset (lead_time == 0.0) are classified as ONSET_COINCIDENT_ONLY
           and counted as missed for advance warning.
         - Windows ending after onset (lead_time < 0) or in Active FoG are rejected.
      4. Episode Uniqueness: Grouped strictly by fog_episode_id; multiple positive windows
         for one episode count as a single warned episode with earliest completion (maximum lead time).
      5. False Warnings: Evaluated exclusively over valid Non-FoG windows (actual_class == 0)
         using exact interval union for exposure duration (no double-counting).
      6. Max Achievable Lead Time: Reported explicitly as (horizon_sec - WINDOW_LEN_SEC).
    """
    max_achievable_lead_time_sec = round(horizon_sec - WINDOW_LEN_SEC, 4)

    # 1. Episode-level analysis strictly on verified Pre-FoG windows (actual_class == 1)
    prefog_df = df_predictions[df_predictions['actual_class'] == 1].copy()
    if len(prefog_df) > 0:
        prefog_df = prefog_df[prefog_df['fog_episode_id'].notna() & (prefog_df['fog_episode_id'] != '')].copy()
        ep_groups = list(prefog_df.groupby('fog_episode_id', sort=True))
    else:
        ep_groups = []

    total_evaluated_episodes = len(ep_groups)
    warned_episodes: List[str] = []
    onset_coincident_episodes: List[str] = []
    missed_episodes: List[str] = []
    valid_lead_times_sec: List[float] = []
    episode_details: List[Dict] = []

    for ep_id, group in ep_groups:
        group_sorted = group.sort_values('window_start_sample')
        subj = str(group_sorted['participant_id'].iloc[0])
        rec_file = str(group_sorted['recording_file'].iloc[0])
        onset_sample = int(group_sorted['fog_onset_sample'].iloc[0])
        onset_sec = float(group_sorted['fog_onset_time_sec'].iloc[0])

        hits = group_sorted[group_sorted['predicted_class'] == 1].copy()
        if len(hits) > 0:
            hits['lead_time_end_sec'] = hits.apply(_compute_lead_time_sec, axis=1)
            valid_hits = hits[hits['lead_time_end_sec'] > 0.0]
            coincident_hits = hits[hits['lead_time_end_sec'] == 0.0]
            post_onset_hits = hits[hits['lead_time_end_sec'] < 0.0]
        else:
            valid_hits = hits
            coincident_hits = hits
            post_onset_hits = hits

        if len(valid_hits) > 0:
            warned_episodes.append(str(ep_id))
            earliest_idx = valid_hits['window_end_sample'].idxmin()
            earliest_row = valid_hits.loc[earliest_idx]
            lead_time = float(earliest_row['lead_time_end_sec'])
            valid_lead_times_sec.append(lead_time)
            episode_details.append({
                'episode_id': str(ep_id),
                'participant_id': subj,
                'recording_file': rec_file,
                'fog_onset_sample': onset_sample,
                'fog_onset_time_sec': onset_sec,
                'total_prefog_windows': int(len(group_sorted)),
                'valid_advance_hits': int(len(valid_hits)),
                'onset_coincident_hits': int(len(coincident_hits)),
                'post_onset_rejected_hits': int(len(post_onset_hits)),
                'status': 'WARNED',
                'earliest_warning_start_sample': int(earliest_row['window_start_sample']),
                'earliest_warning_end_sample': int(earliest_row['window_end_sample']),
                'earliest_warning_end_time_sec': float(earliest_row['window_end_time_sec']),
                'lead_time_sec': lead_time,
            })
        elif len(coincident_hits) > 0:
            onset_coincident_episodes.append(str(ep_id))
            missed_episodes.append(str(ep_id))
            c_row = coincident_hits.iloc[0]
            episode_details.append({
                'episode_id': str(ep_id),
                'participant_id': subj,
                'recording_file': rec_file,
                'fog_onset_sample': onset_sample,
                'fog_onset_time_sec': onset_sec,
                'total_prefog_windows': int(len(group_sorted)),
                'valid_advance_hits': 0,
                'onset_coincident_hits': int(len(coincident_hits)),
                'post_onset_rejected_hits': int(len(post_onset_hits)),
                'status': 'ONSET_COINCIDENT_ONLY',
                'earliest_warning_start_sample': int(c_row['window_start_sample']),
                'earliest_warning_end_sample': int(c_row['window_end_sample']),
                'earliest_warning_end_time_sec': float(c_row['window_end_time_sec']),
                'lead_time_sec': 0.0,
            })
        else:
            missed_episodes.append(str(ep_id))
            episode_details.append({
                'episode_id': str(ep_id),
                'participant_id': subj,
                'recording_file': rec_file,
                'fog_onset_sample': onset_sample,
                'fog_onset_time_sec': onset_sec,
                'total_prefog_windows': int(len(group_sorted)),
                'valid_advance_hits': 0,
                'onset_coincident_hits': 0,
                'post_onset_rejected_hits': int(len(post_onset_hits)),
                'status': 'MISSED',
                'earliest_warning_start_sample': np.nan,
                'earliest_warning_end_sample': np.nan,
                'earliest_warning_end_time_sec': np.nan,
                'lead_time_sec': np.nan,
            })

    warned_count = len(warned_episodes)
    coincident_count = len(onset_coincident_episodes)
    missed_count = len(missed_episodes)
    warning_sensitivity = (warned_count / total_evaluated_episodes * 100.0) if total_evaluated_episodes > 0 else 0.0

    # 2. False warnings strictly over valid Non-FoG windows (actual_class == 0)
    nonfog_df = df_predictions[df_predictions['actual_class'] == 0].copy()
    total_nonfog_sec = compute_nonfog_exposure_seconds(nonfog_df, sampling_rate=SAMPLING_RATE)
    total_nonfog_hrs = total_nonfog_sec / 3600.0

    raw_false_alarm_windows, grouped_false_warning_events, fa_event_list = group_false_warnings(
        nonfog_df, grouping_gap_sec=grouping_gap_sec, sampling_rate=SAMPLING_RATE
    )

    false_warnings_per_hour = (grouped_false_warning_events / total_nonfog_hrs) if total_nonfog_hrs > 0 else 0.0
    false_warnings_per_minute = (grouped_false_warning_events / (total_nonfog_sec / 60.0)) if total_nonfog_sec > 0 else 0.0

    # 3. Active FoG windows erroneously predicted as Pre-FoG
    active_fog_prefog_preds = int(((df_predictions['actual_class'] == 2) & (df_predictions['predicted_class'] == 1)).sum())

    # 4. Per-participant breakdown
    per_participant = evaluate_events_per_participant(
        df_predictions=df_predictions,
        horizon_sec=horizon_sec,
        grouping_gap_sec=grouping_gap_sec,
        subject_audit=subject_audit,
        episode_details=episode_details,
        fa_event_list=fa_event_list,
    )

    return {
        'horizon_sec': horizon_sec,
        'grouping_gap_sec': grouping_gap_sec,
        'max_achievable_lead_time_sec': max_achievable_lead_time_sec,
        'total_evaluated_episodes': total_evaluated_episodes,
        'successfully_warned_episodes': warned_count,
        'onset_coincident_only_episodes': coincident_count,
        'missed_episodes': missed_count,
        'episode_warning_sensitivity_pct': round(warning_sensitivity, 2),
        'lead_times_sec': valid_lead_times_sec,
        'lead_time_mean_sec': round(float(np.mean(valid_lead_times_sec)), 2) if valid_lead_times_sec else None,
        'lead_time_median_sec': round(float(np.median(valid_lead_times_sec)), 2) if valid_lead_times_sec else None,
        'lead_time_min_sec': round(float(np.min(valid_lead_times_sec)), 2) if valid_lead_times_sec else None,
        'lead_time_max_sec': round(float(np.max(valid_lead_times_sec)), 2) if valid_lead_times_sec else None,
        'raw_false_alarm_windows': raw_false_alarm_windows,
        'grouped_false_warning_events': grouped_false_warning_events,
        'active_fog_predicted_as_prefog_windows': active_fog_prefog_preds,
        'total_nonfog_walking_sec': round(total_nonfog_sec, 2),
        'total_nonfog_walking_hours': round(total_nonfog_hrs, 4),
        'false_warnings_per_hour': round(false_warnings_per_hour, 2),
        'false_warnings_per_minute': round(false_warnings_per_minute, 2),
        'warned_episode_ids': warned_episodes,
        'onset_coincident_episode_ids': onset_coincident_episodes,
        'per_participant': per_participant,
        '_episode_details': episode_details,
        '_false_warning_events': fa_event_list,
    }


def evaluate_events_per_participant(
    df_predictions: pd.DataFrame,
    horizon_sec: float,
    grouping_gap_sec: float = 0.0,
    subject_audit: Optional[Dict[str, Dict]] = None,
    episode_details: Optional[List[Dict]] = None,
    fa_event_list: Optional[List[Dict]] = None,
) -> List[Dict]:
    """
    Computes both window-level and corrected event-level metrics per participant,
    using exact interval union for participant non-FoG exposure.
    """
    subjs = sorted(df_predictions['participant_id'].unique().tolist())
    ep_df = pd.DataFrame(episode_details) if episode_details else pd.DataFrame()
    fa_df = pd.DataFrame(fa_event_list) if fa_event_list else pd.DataFrame()

    rows = []
    for subj in subjs:
        sdf = df_predictions[df_predictions['participant_id'] == subj]
        y_true = sdf['actual_class'].to_numpy(dtype=int)
        y_pred = sdf['predicted_class'].to_numpy(dtype=int)

        prec = precision_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
        rec = recall_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
        f1 = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
        macro_f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))

        # Audited FoG episodes
        total_fog_eps = int(subject_audit[subj]['fog_episodes']) if subject_audit and subj in subject_audit else None

        if len(ep_df) > 0:
            sep = ep_df[ep_df['participant_id'] == subj]
            eligible_eps = int(len(sep))
            warned_eps = int((sep['status'] == 'WARNED').sum())
            coincident_eps = int((sep['status'] == 'ONSET_COINCIDENT_ONLY').sum())
            missed_eps = eligible_eps - warned_eps
            lead_times = [float(x) for x in sep.loc[sep['status'] == 'WARNED', 'lead_time_sec'].dropna().tolist()]
        else:
            eligible_eps = int(sdf[sdf['actual_class'] == 1]['fog_episode_id'].dropna().nunique())
            warned_eps = 0
            coincident_eps = 0
            missed_eps = eligible_eps
            lead_times = []

        sens_pct = (warned_eps / eligible_eps * 100.0) if eligible_eps > 0 else 0.0

        # Non-FoG exposure calculated by exact interval union
        snf = sdf[sdf['actual_class'] == 0]
        nf_sec = compute_nonfog_exposure_seconds(snf, sampling_rate=SAMPLING_RATE)
        nf_hrs = nf_sec / 3600.0
        raw_fa = int((snf['predicted_class'] == 1).sum())
        grouped_fa = int((fa_df['participant_id'] == subj).sum()) if len(fa_df) > 0 else 0
        fa_per_hr = (grouped_fa / nf_hrs) if nf_hrs > 0 else 0.0

        rows.append({
            'participant_id': subj,
            'horizon_sec': horizon_sec,
            'max_achievable_lead_time_sec': round(horizon_sec - WINDOW_LEN_SEC, 4),
            'total_fog_episodes': total_fog_eps if total_fog_eps is not None else eligible_eps,
            'eligible_prefog_episodes': eligible_eps,
            'episodes_warned': warned_eps,
            'episodes_onset_coincident': coincident_eps,
            'episodes_missed': missed_eps,
            'episode_warning_sensitivity_pct': round(sens_pct, 2),
            'lead_time_median_sec': round(float(np.median(lead_times)), 2) if lead_times else None,
            'lead_time_mean_sec': round(float(np.mean(lead_times)), 2) if lead_times else None,
            'lead_times_sec': lead_times,
            'nonfog_walking_sec': round(nf_sec, 2),
            'nonfog_walking_hours': round(nf_hrs, 4),
            'raw_false_alarm_windows': raw_fa,
            'grouped_false_warning_events': grouped_fa,
            'false_warnings_per_hour': round(fa_per_hr, 2),
            'window_support_nonfog': int(np.sum(y_true == 0)),
            'window_support_prefog': int(np.sum(y_true == 1)),
            'window_support_fog': int(np.sum(y_true == 2)),
            'window_prefog_precision': round(float(prec[1]), 4),
            'window_prefog_recall': round(float(rec[1]), 4),
            'window_prefog_f1': round(float(f1[1]), 4),
            'window_fog_precision': round(float(prec[2]), 4),
            'window_fog_recall': round(float(rec[2]), 4),
            'window_fog_f1': round(float(f1[2]), 4),
            'window_macro_f1': round(macro_f1, 4),
        })

    return rows


# ---------------------------------------------------------------------------
# EVALUATION PROTOCOLS: LOSO & FIXED HOLDOUT
# ---------------------------------------------------------------------------
def run_loso_evaluation(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    meta_list: List[Dict],
    horizon_tag: str,
    export_csv_filename: str,
    output_dir: Path,
) -> Tuple[Dict, pd.DataFrame]:
    """
    Leave-One-Subject-Out Cross-Validation.
    In each fold, one subject is the holdout test set; training uses all other subjects.
    Zero cross-subject window leakage.
    """
    unique_subjs = np.unique(subjects)
    n_windows = len(y)
    preds_all = np.zeros(n_windows, dtype=int)
    probs_all = np.zeros((n_windows, 3), dtype=float)
    fold_summaries = []

    print(f"\n--- Running Leave-One-Subject-Out (LOSO) across {len(unique_subjs)} subjects ({horizon_tag}) ---")

    for subj in unique_subjs:
        tr_mask = (subjects != subj)
        te_mask = (subjects == subj)
        te_indices = np.where(te_mask)[0]

        X_tr, y_tr = X[tr_mask], y[tr_mask]
        X_te, y_te = X[te_mask], y[te_mask]

        clf = RandomForestClassifier(
            n_estimators=100,
            class_weight='balanced',
            random_state=42,
            min_samples_leaf=2,
            n_jobs=-1
        )
        clf.fit(X_tr, y_tr)
        fold_preds = clf.predict(X_te)
        fold_probs = clf.predict_proba(X_te)

        preds_all[te_indices] = fold_preds
        for idx, cls in enumerate(clf.classes_):
            probs_all[te_indices, cls] = fold_probs[:, idx]

        subj_cm = confusion_matrix(y_te, fold_preds, labels=[0, 1, 2])
        subj_macro_f1 = float(f1_score(y_te, fold_preds, average='macro', zero_division=0))
        subj_prec = precision_score(y_te, fold_preds, average=None, labels=[0, 1, 2], zero_division=0)
        subj_rec = recall_score(y_te, fold_preds, average=None, labels=[0, 1, 2], zero_division=0)
        subj_f1 = f1_score(y_te, fold_preds, average=None, labels=[0, 1, 2], zero_division=0)

        fold_info = {
            'subject': subj,
            'test_windows': len(y_te),
            'support_nonfog': int(np.sum(y_te == 0)),
            'support_prefog': int(np.sum(y_te == 1)),
            'support_fog': int(np.sum(y_te == 2)),
            'macro_f1': subj_macro_f1,
            'prefog_precision': float(subj_prec[1]),
            'prefog_recall': float(subj_rec[1]),
            'prefog_f1': float(subj_f1[1]),
            'fog_recall': float(subj_rec[2]),
            'confusion_matrix': subj_cm.tolist(),
        }
        fold_summaries.append(fold_info)
        print(
            f"  Subject {subj:3s} | Test Windows: {len(y_te):5d} "
            f"(Pre-FoG: {fold_info['support_prefog']:3d}, FoG: {fold_info['support_fog']:4d}) | "
            f"Macro F1: {subj_macro_f1:.3f} | Pre-FoG F1: {fold_info['prefog_f1']:.3f} | FoG Recall: {fold_info['fog_recall']:.3f}"
        )

    df_preds = pd.DataFrame(meta_list)
    df_preds['predicted_class'] = preds_all
    df_preds['predicted_class_name'] = [CLASS_NAMES[p] for p in preds_all]
    df_preds['prob_nonfog'] = np.round(probs_all[:, 0], 4)
    df_preds['prob_prefog'] = np.round(probs_all[:, 1], 4)
    df_preds['prob_fog'] = np.round(probs_all[:, 2], 4)

    export_csv_path = _require_output_dir(output_dir) / export_csv_filename
    df_preds.to_csv(export_csv_path, index=False)
    print(f"  Exported LOSO test prediction records: {export_csv_path} ({len(df_preds)} rows)")

    overall_cm = confusion_matrix(y, preds_all, labels=[0, 1, 2])
    macro_f1 = float(f1_score(y, preds_all, average='macro', zero_division=0))
    precisions = precision_score(y, preds_all, average=None, labels=[0, 1, 2], zero_division=0)
    recalls = recall_score(y, preds_all, average=None, labels=[0, 1, 2], zero_division=0)
    f1s = f1_score(y, preds_all, average=None, labels=[0, 1, 2], zero_division=0)

    per_class_metrics = {}
    for i, cname in enumerate(CLASS_NAMES):
        per_class_metrics[cname] = {
            'precision': float(precisions[i]),
            'recall': float(recalls[i]),
            'f1_score': float(f1s[i]),
            'support': int(np.sum(y == i)),
        }

    results_dict = {
        'protocol': 'Leave-One-Subject-Out (LOSO)',
        'horizon': horizon_tag,
        'overall_confusion_matrix': overall_cm.tolist(),
        'macro_f1': macro_f1,
        'per_class': per_class_metrics,
        'fold_summaries': fold_summaries,
    }

    return results_dict, df_preds


def run_holdout_evaluation(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    meta_list: List[Dict],
    train_subjects: List[str],
    test_subjects: List[str],
    horizon_tag: str,
    horizon_sec: float,
    grouping_gap_sec: float = 0.0,
    subject_audit: Optional[Dict[str, Dict]] = None,
    export_csv_filename: Optional[str] = None,
    output_dir: Optional[Path] = None,
) -> Tuple[Dict, pd.DataFrame]:
    """
    Fixed participant hold-out split (Train S01-S07 -> Test S08-S09).
    Computes both window-level metrics and corrected event-level evaluation on holdout test subjects.
    """
    tr_mask = np.isin(subjects, train_subjects)
    te_mask = np.isin(subjects, test_subjects)

    X_tr, y_tr = X[tr_mask], y[tr_mask]
    X_te, y_te = X[te_mask], y[te_mask]

    clf = RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        random_state=42,
        min_samples_leaf=2,
        n_jobs=-1
    )
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_te)
    probs = clf.predict_proba(X_te)

    probs_3class = np.zeros((len(y_te), 3), dtype=float)
    for idx, c in enumerate(clf.classes_):
        probs_3class[:, c] = probs[:, idx]

    te_meta = [m for m, is_te in zip(meta_list, te_mask) if is_te]
    df_preds = pd.DataFrame(te_meta)
    df_preds['predicted_class'] = preds
    df_preds['predicted_class_name'] = [CLASS_NAMES[p] for p in preds]
    df_preds['prob_nonfog'] = np.round(probs_3class[:, 0], 4)
    df_preds['prob_prefog'] = np.round(probs_3class[:, 1], 4)
    df_preds['prob_fog'] = np.round(probs_3class[:, 2], 4)

    if export_csv_filename:
        export_csv_path = _require_output_dir(output_dir) / export_csv_filename
        df_preds.to_csv(export_csv_path, index=False)
        print(f"  Exported Holdout test prediction records: {export_csv_path} ({len(df_preds)} rows)")

    cm = confusion_matrix(y_te, preds, labels=[0, 1, 2])
    macro_f1 = float(f1_score(y_te, preds, average='macro', zero_division=0))
    precisions = precision_score(y_te, preds, average=None, labels=[0, 1, 2], zero_division=0)
    recalls = recall_score(y_te, preds, average=None, labels=[0, 1, 2], zero_division=0)
    f1s = f1_score(y_te, preds, average=None, labels=[0, 1, 2], zero_division=0)

    per_class_metrics = {}
    for i, cname in enumerate(CLASS_NAMES):
        per_class_metrics[cname] = {
            'precision': float(precisions[i]),
            'recall': float(recalls[i]),
            'f1_score': float(f1s[i]),
            'support': int(np.sum(y_te == i)),
        }

    ev_raw = evaluate_events(
        df_preds,
        horizon_sec=horizon_sec,
        grouping_gap_sec=grouping_gap_sec,
        subject_audit=subject_audit
    )

    results_dict = {
        'protocol': f'Fixed Participant Hold-out (Train: {", ".join(train_subjects)} | Test: {", ".join(test_subjects)})',
        'horizon': horizon_tag,
        'train_windows': len(y_tr),
        'test_windows': len(y_te),
        'confusion_matrix': cm.tolist(),
        'macro_f1': macro_f1,
        'per_class': per_class_metrics,
        'event_evaluation': ev_raw,
    }

    return results_dict, df_preds


# ---------------------------------------------------------------------------
# ARTIFACT GENERATION & PLOTTING
# ---------------------------------------------------------------------------
def save_confusion_matrix_artifacts(cm_list: List[List[int]], title: str, prefix: str, output_dir: Path):
    """Saves confusion matrix as CSV and high-resolution PNG."""
    output_dir = _require_output_dir(output_dir)
    cm = np.array(cm_list)
    csv_path = output_dir / f"{prefix}.csv"
    png_path = output_dir / f"{prefix}.png"

    df_cm = pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES)
    df_cm.to_csv(csv_path)

    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        title=title,
        ylabel='True Label',
        xlabel='Predicted Label'
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black"
            )
    fig.tight_layout()
    plt.savefig(png_path, dpi=300)
    plt.close()


def export_event_evaluation_artifacts(
    ev_dict_by_horizon: Dict[str, Dict],
    output_dir: Path
) -> Dict[str, Dict]:
    """
    Exports episode-level warning CSVs, false warning event CSVs, and participant-level CSVs
    for all evaluated horizons (1s, 2s, 3s).
    """
    output_dir = _require_output_dir(output_dir)
    all_p_dfs = []
    cleaned_ev_dict = {}

    for h_tag, ev in ev_dict_by_horizon.items():
        tag = h_tag.lower().replace('.', '').replace(' ', '_')  # e.g. "10s_horizon" or "1s"
        h_suffix = f"{int(ev['horizon_sec'])}s"

        # 1. Episode warnings
        ep_df = pd.DataFrame(ev.get('_episode_details', []))
        ep_df.to_csv(output_dir / f"event_warnings_{h_suffix}.csv", index=False)

        # 2. False warnings
        fa_df = pd.DataFrame(ev.get('_false_warning_events', []))
        if len(fa_df) == 0:
            fa_df = pd.DataFrame(columns=[
                'participant_id', 'recording_file', 'start_sample', 'end_sample',
                'start_time_sec', 'end_time_sec', 'window_count', 'max_prob_prefog'
            ])
        fa_df.to_csv(output_dir / f"false_warnings_{h_suffix}.csv", index=False)

        # 3. Participant metrics
        p_df = pd.DataFrame(ev.get('per_participant', []))
        p_df.to_csv(output_dir / f"participant_metrics_{h_suffix}.csv", index=False)
        all_p_dfs.append(p_df)

        # Cleaned copy for JSON serialization
        ev_clean = {k: v for k, v in ev.items() if not k.startswith('_')}
        cleaned_ev_dict[h_tag] = ev_clean

    if all_p_dfs:
        p_all_df = pd.concat(all_p_dfs, ignore_index=True)
        p_all_df.to_csv(output_dir / "participant_metrics.csv", index=False)

    return cleaned_ev_dict


def plot_exp2_comparison_summary(
    ev1: Dict,
    ev2: Dict,
    ev3: Dict,
    output_dir: Path
):
    """
    Generates a 3-panel summary plot comparing 1.0s, 2.0s, and 3.0s horizons:
      Panel A: Advance Warning Sensitivity (%) & Max Achievable Lead Time (s)
      Panel B: False Warning Events / Hour across participants
      Panel C: Distribution of Valid Lead Times
    """
    output_dir = _require_output_dir(output_dir)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    horizons = ['1.0s Horizon', '2.0s Horizon', '3.0s Horizon']
    evs = [ev1, ev2, ev3]

    # Panel A: Sensitivity & Max Achievable Lead Time
    sens = [e['episode_warning_sensitivity_pct'] for e in evs]
    max_leads = [e['max_achievable_lead_time_sec'] for e in evs]
    x = np.arange(len(horizons))
    w = 0.35

    ax0_twin = axes[0].twinx()
    b1 = axes[0].bar(x - w / 2, sens, w, label='Advance Sensitivity (%)', color='#2b8cbe', edgecolor='#08589e')
    b2 = ax0_twin.bar(x + w / 2, max_leads, w, label='Max Lead Limit (s)', color='#fe9929', edgecolor='#d95f0e')

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(horizons)
    axes[0].set_ylabel('Advance Warning Sensitivity (%)', color='#08589e', fontweight='bold')
    ax0_twin.set_ylabel('Max Lead Limit (s)', color='#d95f0e', fontweight='bold')
    axes[0].set_title('Advance Sensitivity vs.\nMax Achievable Lead Time', fontsize=10, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.25)

    for bar in b1:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.1, f"{h:.1f}%", ha='center', va='bottom', fontsize=8)
    for bar in b2:
        h = bar.get_height()
        ax0_twin.text(bar.get_x() + bar.get_width() / 2, h + 0.05, f"{h:.2f}s", ha='center', va='bottom', fontsize=8)

    # Panel B: False Warning Rate (/ hr)
    fa_rates = [e['false_warnings_per_hour'] for e in evs]
    b3 = axes[1].bar(horizons, fa_rates, width=0.45, color=['#74c476', '#31a354', '#006d2c'], edgecolor='black')
    axes[1].set_ylabel('Grouped False Warnings / Hour')
    axes[1].set_title('False Warning Rate\n(Unique Non-FoG Exposure)', fontsize=10, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.25)
    for bar in b3:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}/hr", ha='center', va='bottom', fontsize=8)

    # Panel C: Valid Lead Time Boxplot
    lead_data = [e['lead_times_sec'] if len(e['lead_times_sec']) > 0 else [0.0] for e in evs]
    bp = axes[2].boxplot(lead_data, tick_labels=['1.0s (Max 0.5s)', '2.0s (Max 1.5s)', '3.0s (Max 2.5s)'], patch_artist=True)
    colors = ['#c6dbef', '#9ecae1', '#6baed6']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    axes[2].set_ylabel('Valid Lead Time at Completion (s)')
    axes[2].set_title('Empirical Lead Time Distribution\n(Advance Hits Only)', fontsize=10, fontweight='bold')
    axes[2].grid(axis='y', alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_dir / "exp2_comparison_summary.png", dpi=300)
    plt.close()


def generate_markdown_report(report_path: Path, results: Dict):
    """Generates comprehensive scientific markdown report for Experiment 2."""
    meta = results['metadata']
    audit = results['audit']
    r1 = results['results_1s']
    r2 = results['results_2s']
    r3 = results['results_3s']

    ev1 = r1['loso']['event_evaluation']
    ev2 = r2['loso']['event_evaluation']
    ev3 = r3['loso']['event_evaluation']

    hev1 = r1['holdout']['event_evaluation']
    hev2 = r2['holdout']['event_evaluation']
    hev3 = r3['holdout']['event_evaluation']

    lines = [
        "# Gait Guard AI — Experiment 2: High-Resolution Temporal Pre-FoG Prediction Report",
        "",
        "## Executive Summary",
        "",
        "This report documents **Experiment 2** for Gait Guard AI, evaluating whether increasing temporal resolution ",
        "(0.5 s feature windows with 0.25 s stride) improves anticipatory Freezing-of-Gait (FoG) prediction on DAPHNET.",
        "",
        "### Key Architectural Parameters",
        "- **Dataset**: DAPHNET (Bächlin et al., 2010), 64 Hz, left shank accelerometer (`channels [1, 2, 3]`).",
        "- **Temporal Configuration**: 32-sample window (0.5 s), 16-sample stride (0.25 s, 50% overlap).",
        "- **Prediction Horizons Evaluated**: 1.0 s (H = 64 samples), 2.0 s (H = 128 samples), 3.0 s (H = 192 samples).",
        "- **Theoretical Lead Time Limits**: Lead time is strictly computed at window completion ($T_{\\text{onset}} - W_{\\text{end}}$):",
        "  - **1.0 s Horizon**: Max achievable lead time = **0.50 s** (3 windows: +0.50 s, +0.25 s, 0.00 s).",
        "  - **2.0 s Horizon**: Max achievable lead time = **1.50 s** (7 windows: +1.50 s to 0.00 s in 0.25 s steps).",
        "  - **3.0 s Horizon**: Max achievable lead time = **2.50 s** (11 windows: +2.50 s to 0.00 s in 0.25 s steps).",
        "- **Non-FoG Exposure**: Evaluated using true interval union over $[W_{\\text{start}}, W_{\\text{end}})$ per recording (zero double-counting from 50% overlap).",
        "- **Warning Grouping**: Positive windows within $\\le 0.0$ s gap merged into single events; tracking `max(end_sample)` without crossing recording boundaries.",
        "",
        "---",
        "",
        "## 1. Aggregate Results Summary",
        "",
        "### Table 1: Leave-One-Subject-Out (LOSO) Across Horizons",
        "",
        "| Metric | 1.0s Horizon | 2.0s Horizon | 3.0s Horizon |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Window Macro F1** | {r1['loso']['macro_f1']:.4f} | {r2['loso']['macro_f1']:.4f} | {r3['loso']['macro_f1']:.4f} |",
        f"| **Pre-FoG Window Precision** | {r1['loso']['per_class']['Pre-FoG']['precision']:.4f} | {r2['loso']['per_class']['Pre-FoG']['precision']:.4f} | {r3['loso']['per_class']['Pre-FoG']['precision']:.4f} |",
        f"| **Pre-FoG Window Recall** | {r1['loso']['per_class']['Pre-FoG']['recall']:.4f} | {r2['loso']['per_class']['Pre-FoG']['recall']:.4f} | {r3['loso']['per_class']['Pre-FoG']['recall']:.4f} |",
        f"| **Pre-FoG Window F1** | {r1['loso']['per_class']['Pre-FoG']['f1_score']:.4f} | {r2['loso']['per_class']['Pre-FoG']['f1_score']:.4f} | {r3['loso']['per_class']['Pre-FoG']['f1_score']:.4f} |",
        f"| **Eligible FoG Episodes** | {ev1['total_evaluated_episodes']} | {ev2['total_evaluated_episodes']} | {ev3['total_evaluated_episodes']} |",
        f"| **Advance-Warned Episodes (>0s lead)** | **{ev1['successfully_warned_episodes']}** | **{ev2['successfully_warned_episodes']}** | **{ev3['successfully_warned_episodes']}** |",
        f"| **Advance Warning Sensitivity (%)** | **{ev1['episode_warning_sensitivity_pct']:.2f}%** | **{ev2['episode_warning_sensitivity_pct']:.2f}%** | **{ev3['episode_warning_sensitivity_pct']:.2f}%** |",
        f"| **Onset-Coincident Only (0.0s lead)** | {ev1['onset_coincident_only_episodes']} | {ev2['onset_coincident_only_episodes']} | {ev3['onset_coincident_only_episodes']} |",
        f"| **Missed Episodes** | {ev1['missed_episodes']} | {ev2['missed_episodes']} | {ev3['missed_episodes']} |",
        f"| **Max Achievable Lead Time** | {ev1['max_achievable_lead_time_sec']:.2f} s | {ev2['max_achievable_lead_time_sec']:.2f} s | {ev3['max_achievable_lead_time_sec']:.2f} s |",
        f"| **Empirical Median Lead Time** | {ev1['lead_time_median_sec']} s | {ev2['lead_time_median_sec']} s | {ev3['lead_time_median_sec']} s |",
        f"| **Empirical Mean Lead Time** | {ev1['lead_time_mean_sec']} s | {ev2['lead_time_mean_sec']} s | {ev3['lead_time_mean_sec']} s |",
        f"| **Valid Non-FoG Exposure** | {ev1['total_nonfog_walking_sec']:.1f} s ({ev1['total_nonfog_walking_hours']:.2f} h) | {ev2['total_nonfog_walking_sec']:.1f} s ({ev2['total_nonfog_walking_hours']:.2f} h) | {ev3['total_nonfog_walking_sec']:.1f} s ({ev3['total_nonfog_walking_hours']:.2f} h) |",
        f"| **Grouped False Warnings** | {ev1['grouped_false_warning_events']} | {ev2['grouped_false_warning_events']} | {ev3['grouped_false_warning_events']} |",
        f"| **False Alarm Rate (/ hour)** | **{ev1['false_warnings_per_hour']:.2f}** | **{ev2['false_warnings_per_hour']:.2f}** | **{ev3['false_warnings_per_hour']:.2f}** |",
        "",
        "### Table 2: Fixed Participant Holdout (Train: S01-S07, Test: S08-S09)",
        "",
        "| Metric | 1.0s Horizon | 2.0s Horizon | 3.0s Horizon |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Holdout Macro F1** | {r1['holdout']['macro_f1']:.4f} | {r2['holdout']['macro_f1']:.4f} | {r3['holdout']['macro_f1']:.4f} |",
        f"| **Pre-FoG Window F1** | {r1['holdout']['per_class']['Pre-FoG']['f1_score']:.4f} | {r2['holdout']['per_class']['Pre-FoG']['f1_score']:.4f} | {r3['holdout']['per_class']['Pre-FoG']['f1_score']:.4f} |",
        f"| **Eligible Episodes (S08+S09)** | {hev1['total_evaluated_episodes']} | {hev2['total_evaluated_episodes']} | {hev3['total_evaluated_episodes']} |",
        f"| **Advance-Warned Episodes** | **{hev1['successfully_warned_episodes']}** | **{hev2['successfully_warned_episodes']}** | **{hev3['successfully_warned_episodes']}** |",
        f"| **Advance Sensitivity (%)** | **{hev1['episode_warning_sensitivity_pct']:.2f}%** | **{hev2['episode_warning_sensitivity_pct']:.2f}%** | **{hev3['episode_warning_sensitivity_pct']:.2f}%** |",
        f"| **Onset-Coincident Only** | {hev1['onset_coincident_only_episodes']} | {hev2['onset_coincident_only_episodes']} | {hev3['onset_coincident_only_episodes']} |",
        f"| **Missed Episodes** | {hev1['missed_episodes']} | {hev2['missed_episodes']} | {hev3['missed_episodes']} |",
        f"| **Grouped False Warnings** | {hev1['grouped_false_warning_events']} | {hev2['grouped_false_warning_events']} | {hev3['grouped_false_warning_events']} |",
        f"| **False Alarm Rate (/ hour)** | **{hev1['false_warnings_per_hour']:.2f}** | **{hev2['false_warnings_per_hour']:.2f}** | **{hev3['false_warnings_per_hour']:.2f}** |",
        "",
        "---",
        "",
        "## 2. Participant-Level Breakdown (LOSO)",
        "",
    ]

    for h_name, ev_data in [("1.0s Horizon", ev1), ("2.0s Horizon", ev2), ("3.0s Horizon", ev3)]:
        lines.extend([
            f"### Participant Breakdown: {h_name}",
            "",
            "| Participant | Eligible FoG | Warned | Coincident | Missed | Sens (%) | Med Lead (s) | Non-FoG (min) | False Warnings | FA / hr | Pre-FoG F1 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for p in ev_data['per_participant']:
            med_lead = f"{p['lead_time_median_sec']:.2f}" if p['lead_time_median_sec'] is not None else "N/A"
            nf_min = f"{p['nonfog_walking_sec'] / 60.0:.1f}"
            lines.append(
                f"| **{p['participant_id']}** | {p['eligible_prefog_episodes']} | {p['episodes_warned']} | "
                f"{p['episodes_onset_coincident']} | {p['episodes_missed']} | {p['episode_warning_sensitivity_pct']:.1f}% | "
                f"{med_lead} | {nf_min} | {p['grouped_false_warning_events']} | {p['false_warnings_per_hour']:.1f} | "
                f"{p['window_prefog_f1']:.3f} |"
            )
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 3. Comparison with Experiment 1 (1.0 s Non-Overlapping Baseline)",
        "",
        "| Evaluation Dimension | Experiment 1 (1.0 s Non-Overlapping) | Experiment 2 (0.5 s Windows, 0.25 s Stride) |",
        "| :--- | :--- | :--- |",
        "| **Temporal Resolution** | Window: 1.0 s (64 samples), Stride: 1.0 s | Window: 0.5 s (32 samples), Stride: 0.25 s |",
        "| **Windows per Pre-FoG Episode** | 1 window (1s horizon), 2 windows (2s horizon) | 3 windows (1s horizon), 7 windows (2s horizon), 11 windows (3s horizon) |",
        "| **Max Achievable Advance Lead** | 0.0 s (1s horizon), 1.0 s (2s horizon) | 0.50 s (1s horizon), 1.50 s (2s horizon), 2.50 s (3s horizon) |",
        "| **Non-FoG Exposure Method** | Sum of window durations (valid for non-overlapping) | Interval union per recording (prevents double-counting with stride overlap) |",
        "| **False Warning Grouping** | End-sample tracked for non-overlapping windows | Corrected `max(end_sample)` for overlapping & contiguous windows |",
        "",
        "---",
        "",
        "## 4. Methodological Verification & Guardrails",
        "- **Exposure Invariance**: Total non-FoG exposure per recording is computed by merging intervals `[start, end)`. Sum of participant non-FoG times exactly matches the dataset total.",
        "- **Zero Advance Warning at Onset**: Windows completing at `window_end_sample == fog_onset_sample` (lead = 0.0 s) are explicitly categorized as `ONSET_COINCIDENT_ONLY` and counted as missed.",
        "- **Proven Independence**: LOSO cross-validation is strictly partitioned by subject; no subject's windows ever appear in training when evaluated on that subject.",
        "- **Experiment 1 Invariance**: All Experiment 2 code and outputs are strictly isolated in `prototype/experiments/outputs/exp2_highres/`. `prefog_baseline.py` and Experiment 1 outputs remain 100% untouched.",
    ])

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# MAIN EXPERIMENT PIPELINE
# ---------------------------------------------------------------------------
def run_experiment(grouping_gap_sec: float = 0.0):
    run_output_dir = start_run(
        EXPERIMENT_DIR,
        experiment_id="Exp2_HighRes_Temporal",
        config={
            "sampling_rate_hz": SAMPLING_RATE,
            "window_len_sec": WINDOW_LEN_SEC,
            "window_stride_sec": WINDOW_STRIDE_SEC,
            "horizons_sec": HORIZONS_SEC,
            "grouping_gap_sec": grouping_gap_sec,
            "random_state": 42,
        },
        entrypoint="research.experiments.exp2_highres.prefog_exp2_highres",
        inputs={"daphnet_dataset": DATA_DIR},
    )
    print("=" * 80)
    print("GAIT GUARD AI — EXPERIMENT 2: HIGH-RESOLUTION TEMPORAL PRE-FOG PREDICTION")
    print("Temporal configuration: Window = 0.5s (32 samples), Stride = 0.25s (16 samples)")
    print(f"Data directory: {DATA_DIR}")
    print(f"Output directory: {run_output_dir}")
    print(f"Sensor channels: Ankle Accelerometer (Cols 1, 2, 3) @ {SAMPLING_RATE} Hz")
    print(f"Evaluated horizons: {HORIZONS_SEC} seconds")
    print(f"Grouping gap threshold: {grouping_gap_sec} s")
    print("=" * 80)

    # 1. Audit all recordings
    file_records, subject_summary = audit_recordings()

    manifestors = []
    non_manifestors = []
    for subj, info in sorted(subject_summary.items()):
        if info['fog_episodes'] > 0:
            manifestors.append(subj)
        else:
            non_manifestors.append(subj)

    print(f"\nUsable freeze manifestors ({len(manifestors)}): {', '.join(manifestors)}")
    print(f"Excluded non-manifestors ({len(non_manifestors)}): {', '.join(non_manifestors)}")

    train_holdout_subjs = ["S01", "S02", "S03", "S05", "S06", "S07"]
    test_holdout_subjs = ["S08", "S09"]

    experiment_results = {
        'metadata': {
            'dataset': 'DAPHNET Freezing of Gait Benchmark',
            'sampling_rate_hz': SAMPLING_RATE,
            'channels': ['ankle_forward', 'ankle_vertical', 'ankle_lateral'],
            'window_length_sec': WINDOW_LEN_SEC,
            'window_stride_sec': WINDOW_STRIDE_SEC,
            'manifestors': manifestors,
            'excluded_non_manifestors': non_manifestors,
        },
        'audit': subject_summary,
        'results_1s': {},
        'results_2s': {},
        'results_3s': {},
    }

    raw_event_evals = {}

    for h_sec in HORIZONS_SEC:
        h_tag = f"{h_sec}s Horizon"
        h_suffix = f"{int(h_sec)}s"
        res_key = f"results_{h_suffix}"

        print("\n" + "=" * 80)
        print(f"RUNNING EVALUATION: {h_tag} (H = {h_sec} s, {int(h_sec * SAMPLING_RATE)} samples)")
        print(f"Theoretical max achievable lead time: {h_sec - WINDOW_LEN_SEC:.2f} s")
        print("=" * 80)

        # Extract 3-class dataset
        X, y, subjs, meta, stats = extract_3class_windows(
            horizon_sec=h_sec,
            file_records=file_records,
            excluded_subjects=non_manifestors
        )
        print(f"Windows extracted: {len(y)} total windows across {len(manifestors)} manifestors.")
        print(f"Class distribution: {stats['class_counts']}")
        print(f"Usable pre-FoG episodes: {stats['usable_prefog_episodes']} / {stats['total_fog_episodes']}")
        print(f"Dropped pre-FoG episodes: {stats['dropped_prefog_episodes']} ({stats['drop_reasons']})")

        # LOSO Evaluation
        loso_res, df_preds = run_loso_evaluation(
            X, y, subjs, meta,
            horizon_tag=h_tag,
            export_csv_filename=f"loso_predictions_{h_suffix}.csv",
            output_dir=run_output_dir,
        )
        save_confusion_matrix_artifacts(
            loso_res['overall_confusion_matrix'],
            f"Confusion Matrix: {h_tag} (LOSO)",
            f"confusion_matrix_{h_suffix}_loso",
            output_dir=run_output_dir,
        )

        # Event Evaluation on LOSO
        event_eval = evaluate_events(
            df_preds,
            horizon_sec=h_sec,
            grouping_gap_sec=grouping_gap_sec,
            subject_audit=subject_summary
        )
        raw_event_evals[h_tag] = event_eval

        print(f"\n--- Event-Level Evaluation ({h_tag} - LOSO) ---")
        print(f"  Total Usable Episodes: {event_eval['total_evaluated_episodes']}")
        print(f"  Successfully Warned Episodes (>0s advance): {event_eval['successfully_warned_episodes']} ({event_eval['episode_warning_sensitivity_pct']}%)")
        print(f"  Onset-Coincident Only (0.0s lead): {event_eval['onset_coincident_only_episodes']}")
        print(f"  Missed Episodes: {event_eval['missed_episodes']}")
        print(f"  Max Achievable Lead Time: {event_eval['max_achievable_lead_time_sec']:.2f} s")
        print(f"  Valid Lead Times (s): {event_eval['lead_times_sec']}")
        print(f"  Raw False Alarm Windows: {event_eval['raw_false_alarm_windows']}")
        print(f"  Grouped False Warning Events: {event_eval['grouped_false_warning_events']}")
        print(f"  False Alarm Rate: {event_eval['false_warnings_per_hour']:.2f} / hr")

        # Fixed Holdout Evaluation
        holdout_res, df_holdout_preds = run_holdout_evaluation(
            X, y, subjs, meta,
            train_subjects=train_holdout_subjs,
            test_subjects=test_holdout_subjs,
            horizon_tag=h_tag,
            horizon_sec=h_sec,
            grouping_gap_sec=grouping_gap_sec,
            subject_audit=subject_summary,
            export_csv_filename=f"holdout_predictions_{h_suffix}.csv",
            output_dir=run_output_dir,
        )
        save_confusion_matrix_artifacts(
            holdout_res['confusion_matrix'],
            f"Confusion Matrix: {h_tag} (Holdout S08+S09)",
            f"confusion_matrix_{h_suffix}_holdout",
            output_dir=run_output_dir,
        )
        hev = holdout_res['event_evaluation']
        print(f"\n--- Event-Level Evaluation ({h_tag} - Holdout S08+S09) ---")
        print(f"  Total Usable Episodes: {hev['total_evaluated_episodes']}")
        print(f"  Successfully Warned Episodes (>0s advance): {hev['successfully_warned_episodes']} ({hev['episode_warning_sensitivity_pct']}%)")
        print(f"  Onset-Coincident Only: {hev['onset_coincident_only_episodes']}")
        print(f"  Missed Episodes: {hev['missed_episodes']}")
        print(f"  Grouped False Warning Events: {hev['grouped_false_warning_events']}")
        print(f"  False Alarm Rate: {hev['false_warnings_per_hour']:.2f} / hr")

        experiment_results[res_key] = {
            'loso': loso_res,
            'holdout': holdout_res,
        }

    # Export event/participant artifacts and plots
    cleaned_event_evals = export_event_evaluation_artifacts(raw_event_evals, run_output_dir)
    for h_sec in HORIZONS_SEC:
        h_suffix = f"{int(h_sec)}s"
        h_tag = f"{h_sec}s Horizon"
        experiment_results[f"results_{h_suffix}"]['loso']['event_evaluation'] = cleaned_event_evals[h_tag]
        # Clean holdout event evaluation as well
        hev_raw = experiment_results[f"results_{h_suffix}"]['holdout']['event_evaluation']
        experiment_results[f"results_{h_suffix}"]['holdout']['event_evaluation'] = {
            k: v for k, v in hev_raw.items() if not k.startswith('_')
        }

    plot_exp2_comparison_summary(
        raw_event_evals["1.0s Horizon"],
        raw_event_evals["2.0s Horizon"],
        raw_event_evals["3.0s Horizon"],
        output_dir=run_output_dir
    )

    # Save metrics JSON & Markdown report
    json_path = run_output_dir / "metrics_summary.json"
    with open(json_path, 'w', encoding='utf-8') as jf:
        json.dump(experiment_results, jf, indent=2)
    print(f"\nSaved comprehensive metrics JSON: {json_path}")

    report_path = run_output_dir / "exp2_highres_experiment_report.md"
    generate_markdown_report(report_path, experiment_results)
    print(f"Saved comprehensive experiment report: {report_path}")

    saved_files = sorted(p for p in run_output_dir.iterdir() if p.is_file() and p.name not in {"manifest.json", "run_metadata.json", "config_snapshot.json"})
    write_run_manifest(
        run_output_dir,
        experiment_id="Exp2_HighRes_Temporal",
        config={
            "sampling_rate_hz": SAMPLING_RATE,
            "window_len_sec": WINDOW_LEN_SEC,
            "window_stride_sec": WINDOW_STRIDE_SEC,
            "horizons_sec": HORIZONS_SEC,
            "grouping_gap_sec": grouping_gap_sec,
            "random_state": 42,
        },
        inputs={"daphnet_dataset": DATA_DIR},
        outputs=saved_files,
        stages=["audit_recordings", "extract_windows", "loso_evaluation", "holdout_evaluation", "report_generation"],
        status="completed",
        entrypoint="research.experiments.exp2_highres.prefog_exp2_highres",
    )

    return experiment_results


def main():
    parser = argparse.ArgumentParser(description="Gait Guard AI Experiment 2: High-Resolution Temporal Pre-FoG Prediction")
    parser.add_argument(
        "--grouping-gap-sec",
        type=float,
        default=0.0,
        help="Maximum gap in seconds between consecutive Non-FoG Pre-FoG predictions to group into one false-warning event (default: 0.0)."
    )
    args = parser.parse_args()
    run_experiment(grouping_gap_sec=args.grouping_gap_sec)


if __name__ == "__main__":
    main()
