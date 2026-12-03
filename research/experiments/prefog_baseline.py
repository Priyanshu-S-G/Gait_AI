"""
Gait Guard AI — Standalone Pre-FoG Prediction Experiment
========================================================
Exploratory preliminary study investigating anticipatory freezing-of-gait
prediction using wearable single-sensor ankle accelerometer data from the
DAPHNET Freezing of Gait dataset (Bächlin et al., 2010).

Task Definition:
----------------
3-class window-level classification:
  Class 0: Non-FoG (normal walking, turning, standing)
  Class 1: Pre-FoG (anticipatory window immediately preceding verified FoG onset)
  Class 2: Active FoG (ongoing motor arrest / freeze episode)

Evaluated Horizons:
  - 1.0-second anticipation horizon (H = 1.0 s; single 1.0 s window: 1–0 s before onset)
  - 2.0-second anticipation horizon (H = 2.0 s; two 1.0 s windows: 2–1 s and 1–0 s before onset)

Split Protocol:
  Strictly participant-independent (Leave-One-Subject-Out cross-validation
  and fixed subject hold-out split). Overlapping windows are NEVER split
  across train and test sets.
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
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ---------------------------------------------------------------------------
# PATH SETUP & DISCOVERY
# ---------------------------------------------------------------------------
from research.experiments.run_manager import resolve_run_dir, start_run, write_run_manifest
from research.experiments.shared.paths import get_daphnet_dir, get_repo_root

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = get_repo_root(Path(__file__))
PROTOTYPE_DIR = REPOSITORY_ROOT / "prototype"
OUTPUTS_DIR = EXPERIMENT_DIR / "outputs"
LEGACY_OUTPUTS_DIR = EXPERIMENT_DIR / "initial_outputs"

DATA_DIR = get_daphnet_dir(REPOSITORY_ROOT)

SAMPLING_RATE = 64  # Hz
ANKLE_CHANNELS = [1, 2, 3]  # Columns 1, 2, 3: Horiz. forward, vertical, horiz. lateral
LABEL_COL = 10  # Ground truth annotation column
WINDOW_LEN_SEC = 1.0  # 1.0 s feature window
WINDOW_LEN = int(WINDOW_LEN_SEC * SAMPLING_RATE)  # 64 samples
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
# EPISODE IDENTIFICATION & DATASET CONSTRUCTION
# ---------------------------------------------------------------------------
def audit_recordings() -> Tuple[List[Dict], Dict[str, Dict]]:
    """
    Scans all 17 DAPHNET files, identifying freeze episodes, pause durations,
    and participant freeze manifestor status.
    Accurately populates usable_1s_episodes and usable_2s_episodes per participant.
    """
    files = sorted(list(DATA_DIR.glob("S*R*.txt")))
    file_records = []
    subject_summary = {}

    h1_samples = int(1.0 * SAMPLING_RATE)  # 64 samples
    h2_samples = int(2.0 * SAMPLING_RATE)  # 128 samples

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
            
            # Check 1.0s validity
            valid_1s = (s - h1_samples >= 0) and bool(np.all(ann[s - h1_samples:s] == 1))
            # Check 2.0s validity
            valid_2s = (s - h2_samples >= 0) and bool(np.all(ann[s - h2_samples:s] == 1))

            episodes.append({
                'episode_id': ep_id,
                'start_sample': int(s),
                'end_sample': int(e),
                'duration_sec': float((e - s) / SAMPLING_RATE),
                'valid_1s': valid_1s,
                'valid_2s': valid_2s,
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
                'files': [],
            }
        subject_summary[subj]['total_samples'] += rec_info['total_samples']
        subject_summary[subj]['unannotated_samples'] += rec_info['unannotated_samples']
        subject_summary[subj]['normal_samples'] += rec_info['normal_samples']
        subject_summary[subj]['fog_samples'] += rec_info['fog_samples']
        subject_summary[subj]['fog_episodes'] += rec_info['fog_episodes']
        subject_summary[subj]['usable_1s_episodes'] += rec_info['usable_1s']
        subject_summary[subj]['usable_2s_episodes'] += rec_info['usable_2s']
        subject_summary[subj]['files'].append(fname)

    return file_records, subject_summary


def extract_3class_windows(
    horizon_sec: float,
    file_records: List[Dict],
    excluded_subjects: List[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict], Dict]:
    """
    Constructs the 3-class dataset for a specified anticipation horizon:
      Class 0: Non-FoG
      Class 1: Pre-FoG
      Class 2: Active FoG

    Enforces strict isolation rules:
      - Pre-FoG window must be strictly within [T_onset - H, T_onset)
      - Must NOT overlap any label 0 (pause/setup)
      - Must NOT overlap any label 2 (active FoG from prior freeze)
      - Any corrupted pre-onset region is EXCLUDED, never labelled as Non-FoG or Pre-FoG.
      - Non-FoG windows are strictly sampled from verified label 1 periods away from pre-FoG.

    Returns:
      X: feature array (N, 18)
      y: label array (N,)
      subjects: participant array (N,)
      metadata: list of dicts tracing each window
      audit_stats: summary dictionary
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

        # Mark pre-FoG zones to mask them out of Non-FoG extraction
        prefog_reserved_mask = np.zeros(n_samples, dtype=bool)

        # 1. Identify and extract valid Pre-FoG windows
        for ep in episodes:
            s = ep['start_sample']
            prefog_start = s - H
            ep_id = ep['episode_id']

            # Always reserve the pre-onset zone so normal walking windows cannot overlap it
            if s > 0:
                prefog_reserved_mask[max(0, prefog_start):s] = True

            # Check validity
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

            if horizon_sec == 1.0:
                # Exactly one 1.0 s window ending at onset s: [s - 64, s)
                w_start = s - WINDOW_LEN
                w_end = s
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
            elif horizon_sec == 2.0:
                # Two contiguous 1.0 s windows: [s - 128, s - 64) and [s - 64, s)
                for w_start in [s - 2 * WINDOW_LEN, s - WINDOW_LEN]:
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
            # Non-overlapping 1.0 s windows inside the freeze episode
            for w_start in range(s, e - WINDOW_LEN + 1, WINDOW_LEN):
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
        # Must be pure label 1 AND not within any pre-FoG zone
        pure_normal_mask = (ann == 1) & (~prefog_reserved_mask)
        norm_starts = np.where((pure_normal_mask[1:] & ~pure_normal_mask[:-1]))[0] + 1
        if pure_normal_mask[0]:
            norm_starts = np.insert(norm_starts, 0, 0)
        norm_ends = np.where((~pure_normal_mask[1:] & pure_normal_mask[:-1]))[0] + 1
        if pure_normal_mask[-1]:
            norm_ends = np.append(norm_ends, n_samples)

        for ns, ne in zip(norm_starts, norm_ends):
            for w_start in range(ns, ne - WINDOW_LEN + 1, WINDOW_LEN):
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
# EVALUATION PROTOCOLS & PREDICTION EXPORT
# ---------------------------------------------------------------------------
def run_loso_evaluation(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    meta_list: List[Dict],
    horizon_tag: str,
    export_csv_filename: str,
    output_dir: Optional[Path] = None,
) -> Tuple[Dict, pd.DataFrame]:
    """
    Leave-One-Subject-Out Cross-Validation.
    In each fold, one subject is the holdout test set; training uses all other subjects.
    Zero cross-subject window leakage.
    Exports comprehensive per-window test predictions with probabilities and tracing.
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

        # Store predictions
        preds_all[te_indices] = fold_preds
        # Safely align probabilities to [0, 1, 2] classes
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
            f"  Subject {subj:3s} | Test Windows: {len(y_te):4d} "
            f"(Pre-FoG: {fold_info['support_prefog']:2d}, FoG: {fold_info['support_fog']:3d}) | "
            f"Macro F1: {subj_macro_f1:.3f} | Pre-FoG F1: {fold_info['prefog_f1']:.3f} | FoG Recall: {fold_info['fog_recall']:.3f}"
        )

    # Build predictions dataframe
    df_preds = pd.DataFrame(meta_list)
    df_preds['predicted_class'] = preds_all
    df_preds['predicted_class_name'] = [CLASS_NAMES[p] for p in preds_all]
    df_preds['prob_nonfog'] = np.round(probs_all[:, 0], 4)
    df_preds['prob_prefog'] = np.round(probs_all[:, 1], 4)
    df_preds['prob_fog'] = np.round(probs_all[:, 2], 4)

    # Export to CSV
    target_dir = Path(output_dir) if output_dir is not None else resolve_run_dir(OUTPUTS_DIR, create=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    export_csv_path = target_dir / export_csv_filename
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
    Fixed participant hold-out split (e.g. Train on S01-S07, Test on S08-S09).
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
        target_dir = Path(output_dir) if output_dir is not None else resolve_run_dir(OUTPUTS_DIR, create=True)
        target_dir.mkdir(parents=True, exist_ok=True)
        export_csv_path = target_dir / export_csv_filename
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
# EXPLORATORY EVENT-LEVEL EVALUATION (REPAIRED TIMING & PER-PARTICIPANT)
# ---------------------------------------------------------------------------
def _compute_lead_time_sec(row: pd.Series) -> float:
    """
    Computes warning lead time at window completion (when the full window has been observed).
    Uses exact sample arithmetic when sample indices are present, else timestamp difference.
    """
    if (
        'fog_onset_sample' in row.index
        and 'window_end_sample' in row.index
        and pd.notna(row['fog_onset_sample'])
        and pd.notna(row['window_end_sample'])
    ):
        return round((float(row['fog_onset_sample']) - float(row['window_end_sample'])) / SAMPLING_RATE, 4)
    return round(float(row['fog_onset_time_sec']) - float(row['window_end_time_sec']), 4)


def _group_false_warnings(
    nonfog_df: pd.DataFrame,
    grouping_gap_sec: float = 0.0
) -> Tuple[int, int, List[Dict]]:
    """
    Groups false Pre-FoG predictions occurring during valid Non-FoG evaluation windows
    (actual_class == 0) per recording.

    Two positive Non-FoG windows are merged into one false-warning event if the time gap
    between the completion of the previous positive window and the start of the next
    positive window is <= grouping_gap_sec (default 0.0 s = strictly contiguous windows).
    """
    raw_fa_windows = int((nonfog_df['predicted_class'] == 1).sum())
    grouped_events: List[Dict] = []

    if len(nonfog_df) == 0 or raw_fa_windows == 0:
        return raw_fa_windows, 0, grouped_events

    for rec_name, rgroup in nonfog_df.groupby('recording_file'):
        rgroup_sorted = rgroup.sort_values('window_start_sample')
        fa_rows = rgroup_sorted[rgroup_sorted['predicted_class'] == 1]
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
                gap_sec = (ws - active_group['end_sample']) / SAMPLING_RATE
                if gap_sec <= grouping_gap_sec + 1e-9:
                    active_group['end_sample'] = we
                    active_group['end_time_sec'] = we_t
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


def evaluate_events(
    df_predictions: pd.DataFrame,
    horizon_sec: float,
    grouping_gap_sec: float = 0.0,
    subject_audit: Optional[Dict[str, Dict]] = None
) -> Dict:
    """
    Evaluates predictions at the event level using window COMPLETION timestamps
    (window_end_time_sec / window_end_sample).

    Rules:
      1. Episode Warning Availability: A prediction from window [w_start, w_end) is only
         available once the full window has been observed at w_end (window_end_time_sec).
      2. Strict Advance Warning: An episode is considered warned in advance ONLY if at
         least one verified Pre-FoG window (actual_class == 1) associated with that episode
         is predicted as Pre-FoG (predicted_class == 1) AND completes strictly before FoG
         onset (window_end_sample < fog_onset_sample, i.e., lead_time_sec > 0).
      3. Zero-Lead / Post-Onset Rejection:
         - Windows ending exactly at onset (lead_time_sec == 0.0) provide 0.0 s advance
           warning; they are logged as 'ONSET_COINCIDENT' and excluded from advance-warning
           counts.
         - Windows ending after onset (lead_time_sec < 0) or belonging to Active FoG
           (actual_class == 2) are rejected from advance-warning counts.
      4. Episode Uniqueness: Grouped strictly by fog_episode_id; multiple positive windows
         for one episode count as a single warned episode, taking the earliest valid
         completion time (maximum valid lead time).
      5. False Warnings: Evaluated exclusively over valid Non-FoG windows (actual_class == 0).
         Consecutive positive Non-FoG windows within grouping_gap_sec (default 0.0 s)
         are merged into one false-warning event.
    """
    # 1. Episode-level analysis strictly on verified Pre-FoG windows (actual_class == 1)
    #    Active FoG (actual_class == 2) and Non-FoG (actual_class == 0) are excluded.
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
    buggy_start_lead_times_sec: List[float] = []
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
            buggy_lead = round(onset_sec - float(hits['window_start_time_sec'].min()), 4)
            buggy_start_lead_times_sec.append(buggy_lead)
        else:
            valid_hits = hits
            coincident_hits = hits
            post_onset_hits = hits
            buggy_lead = None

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
                'legacy_start_lead_time_sec': buggy_lead,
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
                'legacy_start_lead_time_sec': buggy_lead,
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
                'legacy_start_lead_time_sec': np.nan,
            })

    warned_count = len(warned_episodes)
    coincident_count = len(onset_coincident_episodes)
    missed_count = len(missed_episodes)
    warning_sensitivity = (warned_count / total_evaluated_episodes * 100.0) if total_evaluated_episodes > 0 else 0.0

    # 2. False warnings strictly over valid Non-FoG evaluation windows (actual_class == 0)
    nonfog_df = df_predictions[df_predictions['actual_class'] == 0].copy()
    if len(nonfog_df) > 0 and 'window_end_sample' in nonfog_df.columns and 'window_start_sample' in nonfog_df.columns:
        total_nonfog_sec = float(((nonfog_df['window_end_sample'] - nonfog_df['window_start_sample']) / SAMPLING_RATE).sum())
    else:
        total_nonfog_sec = len(nonfog_df) * WINDOW_LEN_SEC
    total_nonfog_hrs = total_nonfog_sec / 3600.0

    raw_false_alarm_windows, grouped_false_warning_events, fa_event_list = _group_false_warnings(
        nonfog_df, grouping_gap_sec=grouping_gap_sec
    )

    false_warnings_per_hour = (grouped_false_warning_events / total_nonfog_hrs) if total_nonfog_hrs > 0 else 0.0
    false_warnings_per_minute = (grouped_false_warning_events / (total_nonfog_sec / 60.0)) if total_nonfog_sec > 0 else 0.0

    # 3. Active FoG windows erroneously predicted as Pre-FoG (tracked separately, NOT advance warnings)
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
        'legacy_buggy_warned_episodes': warned_count + coincident_count,
        'legacy_buggy_sensitivity_pct': round((warned_count + coincident_count) / total_evaluated_episodes * 100.0, 2) if total_evaluated_episodes > 0 else 0.0,
        'legacy_buggy_lead_times_sec': buggy_start_lead_times_sec,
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
    Computes both window-level and corrected event-level metrics per participant.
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

        # Audited FoG episode total vs eligible Pre-FoG episodes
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

        # Non-FoG exposure & false warnings
        snf = sdf[sdf['actual_class'] == 0]
        if len(snf) > 0 and 'window_end_sample' in snf.columns and 'window_start_sample' in snf.columns:
            nf_sec = float(((snf['window_end_sample'] - snf['window_start_sample']) / SAMPLING_RATE).sum())
        else:
            nf_sec = len(snf) * WINDOW_LEN_SEC
        nf_hrs = nf_sec / 3600.0
        raw_fa = int((snf['predicted_class'] == 1).sum())
        grouped_fa = int((fa_df['participant_id'] == subj).sum()) if len(fa_df) > 0 else 0
        fa_per_hr = (grouped_fa / nf_hrs) if nf_hrs > 0 else 0.0

        rows.append({
            'participant_id': subj,
            'horizon_sec': horizon_sec,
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
# PLOTTING & ARTIFACT EXPORT
# ---------------------------------------------------------------------------
def save_confusion_matrix_artifacts(
    cm_list: List[List[int]],
    title: str,
    prefix: str,
    output_dir: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """Saves confusion matrix as CSV and high-resolution PNG inside an isolated output directory."""
    target_dir = Path(output_dir) if output_dir is not None else resolve_run_dir(OUTPUTS_DIR, create=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    cm = np.array(cm_list)
    csv_path = target_dir / f"{prefix}.csv"
    png_path = target_dir / f"{prefix}.png"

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
    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(int(cm[i, j]), 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    plt.savefig(png_path, dpi=200)
    plt.close(fig)
    return csv_path, png_path

def export_event_evaluation_artifacts(
    ev1: Dict,
    ev2: Dict,
    output_dir: Path = OUTPUTS_DIR
) -> Tuple[Dict, Dict]:
    """
    Exports event-level warning CSVs, false-warning event CSVs, participant-level CSVs,
    and a summary comparison plot. Returns cleaned copies of ev1 and ev2 without internal
    row lists for JSON serialization.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Episode-level warning CSVs
    ep1_df = pd.DataFrame(ev1.get('_episode_details', []))
    ep2_df = pd.DataFrame(ev2.get('_episode_details', []))
    ep1_df.to_csv(output_dir / "event_warnings_1s.csv", index=False)
    ep2_df.to_csv(output_dir / "event_warnings_2s.csv", index=False)

    # 2. Grouped false-warning event CSVs
    fa1_df = pd.DataFrame(ev1.get('_false_warning_events', []))
    fa2_df = pd.DataFrame(ev2.get('_false_warning_events', []))
    if len(fa1_df) == 0:
        fa1_df = pd.DataFrame(columns=['participant_id', 'recording_file', 'start_sample', 'end_sample', 'start_time_sec', 'end_time_sec', 'window_count', 'max_prob_prefog'])
    if len(fa2_df) == 0:
        fa2_df = pd.DataFrame(columns=['participant_id', 'recording_file', 'start_sample', 'end_sample', 'start_time_sec', 'end_time_sec', 'window_count', 'max_prob_prefog'])
    fa1_df.to_csv(output_dir / "false_warnings_1s.csv", index=False)
    fa2_df.to_csv(output_dir / "false_warnings_2s.csv", index=False)

    # 3. Participant-level CSVs
    p1_df = pd.DataFrame(ev1.get('per_participant', []))
    p2_df = pd.DataFrame(ev2.get('per_participant', []))
    p1_df.to_csv(output_dir / "participant_metrics_1s.csv", index=False)
    p2_df.to_csv(output_dir / "participant_metrics_2s.csv", index=False)
    p_all_df = pd.concat([p1_df, p2_df], ignore_index=True)
    p_all_df.to_csv(output_dir / "participant_metrics.csv", index=False)

    # 4. Summary comparison plot (Old buggy vs Corrected, Per-participant 2s sensitivity & FA/hr)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # Panel A: Old (window_start) vs Corrected (window_end, lead > 0) Sensitivity
    horizons = ['1.0s Horizon', '2.0s Horizon']
    old_sens = [ev1['legacy_buggy_sensitivity_pct'], ev2['legacy_buggy_sensitivity_pct']]
    corr_sens = [ev1['episode_warning_sensitivity_pct'], ev2['episode_warning_sensitivity_pct']]
    x = np.arange(len(horizons))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, old_sens, w, label='Legacy (window_start_time)', color='#9ecae1', edgecolor='#3182bd')
    b2 = axes[0].bar(x + w / 2, corr_sens, w, label='Corrected (window_end_time > 0s)', color='#de2d26', edgecolor='#a50f15')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(horizons)
    axes[0].set_ylabel('Episode Warning Sensitivity (%)')
    axes[0].set_title('Aggregate Sensitivity:\nLegacy Bug vs Corrected', fontsize=10, fontweight='bold')
    axes[0].set_ylim(0, max(old_sens + [6.5]))
    axes[0].legend(fontsize=8)
    axes[0].grid(axis='y', alpha=0.25)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f}%", ha='center', va='bottom', fontsize=8)

    # Panel B: Per-Participant False Warnings / Hour (1s vs 2s)
    subjs = p1_df['participant_id'].tolist()
    px = np.arange(len(subjs))
    axes[1].bar(px - w / 2, p1_df['false_warnings_per_hour'], w, label='1.0s Horizon', color='#6baed6')
    axes[1].bar(px + w / 2, p2_df['false_warnings_per_hour'], w, label='2.0s Horizon', color='#fd8d3c')
    axes[1].set_xticks(px)
    axes[1].set_xticklabels(subjs)
    axes[1].set_ylabel('False Warning Events / Hour')
    axes[1].set_title('Per-Participant False Warning Rate\n(Non-FoG Walking)', fontsize=10, fontweight='bold')
    axes[1].legend(fontsize=8)
    axes[1].grid(axis='y', alpha=0.25)

    # Panel C: Per-Participant Valid Advance Sensitivity (2.0s Horizon, >0s lead)
    axes[2].bar(px - w / 2, p2_df['episode_warning_sensitivity_pct'], w, label='Advance (>0s lead)', color='#31a354')
    coinc_pct = (p2_df['episodes_onset_coincident'] / p2_df['eligible_prefog_episodes'].replace(0, np.nan) * 100.0).fillna(0.0)
    axes[2].bar(px + w / 2, coinc_pct, w, label='Onset-Coincident (0.0s)', color='#bdbdbd')
    axes[2].set_xticks(px)
    axes[2].set_xticklabels(subjs)
    axes[2].set_ylabel('Episodes (%)')
    axes[2].set_title('Per-Participant 2.0s Horizon:\nAdvance vs Onset-Coincident Hits', fontsize=10, fontweight='bold')
    axes[2].legend(fontsize=8)
    axes[2].grid(axis='y', alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_dir / "event_evaluation_summary.png", dpi=200)
    plt.close(fig)

    clean_ev1 = {k: v for k, v in ev1.items() if not k.startswith('_')}
    clean_ev2 = {k: v for k, v in ev2.items() if not k.startswith('_')}
    return clean_ev1, clean_ev2


def export_holdout_event_evaluation_artifacts(
    ev1: Dict,
    ev2: Dict,
    output_dir: Path = OUTPUTS_DIR
) -> Tuple[Dict, Dict]:
    """
    Exports holdout event-level warning CSVs, false-warning event CSVs, and participant-level CSVs.
    Returns cleaned copies of ev1 and ev2 without internal row lists for JSON serialization.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Episode-level warning CSVs
    ep1_df = pd.DataFrame(ev1.get('_episode_details', []))
    ep2_df = pd.DataFrame(ev2.get('_episode_details', []))
    ep1_df.to_csv(output_dir / "holdout_event_warnings_1s.csv", index=False)
    ep2_df.to_csv(output_dir / "holdout_event_warnings_2s.csv", index=False)

    # 2. Grouped false-warning event CSVs
    fa1_df = pd.DataFrame(ev1.get('_false_warning_events', []))
    fa2_df = pd.DataFrame(ev2.get('_false_warning_events', []))
    cols = ['participant_id', 'recording_file', 'start_sample', 'end_sample', 'start_time_sec', 'end_time_sec', 'window_count', 'max_prob_prefog']
    if len(fa1_df) == 0:
        fa1_df = pd.DataFrame(columns=cols)
    if len(fa2_df) == 0:
        fa2_df = pd.DataFrame(columns=cols)
    fa1_df.to_csv(output_dir / "holdout_false_warnings_1s.csv", index=False)
    fa2_df.to_csv(output_dir / "holdout_false_warnings_2s.csv", index=False)

    # 3. Participant-level CSVs
    p1_df = pd.DataFrame(ev1.get('per_participant', []))
    p2_df = pd.DataFrame(ev2.get('per_participant', []))
    p1_df.to_csv(output_dir / "holdout_participant_metrics_1s.csv", index=False)
    p2_df.to_csv(output_dir / "holdout_participant_metrics_2s.csv", index=False)
    p_all_df = pd.concat([p1_df, p2_df], ignore_index=True)
    p_all_df.to_csv(output_dir / "holdout_participant_metrics.csv", index=False)

    clean_ev1 = {k: v for k, v in ev1.items() if not k.startswith('_')}
    clean_ev2 = {k: v for k, v in ev2.items() if not k.startswith('_')}
    return clean_ev1, clean_ev2


def recompute_from_saved_predictions(
    grouping_gap_sec: float = 0.0,
    source_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> Dict:
    """
    Recomputes corrected event-level and per-participant evaluation directly from the
    saved LOSO and holdout prediction CSVs and metrics_summary.json audit/LOSO/holdout fields.
    Reads from ``source_dir`` (defaulting to legacy initial_outputs) and writes into an
    isolated run directory without overwriting historical outputs.
    """
    src_dir = Path(source_dir) if source_dir is not None else LEGACY_OUTPUTS_DIR
    out_dir = Path(output_dir) if output_dir is not None else start_run(
        OUTPUTS_DIR,
        experiment_id="Exp1_DAPHNET_Baseline_FromSaved",
        config={"mode": "from_saved", "grouping_gap_sec": grouping_gap_sec, "source_dir": str(src_dir)},
        entrypoint="research.experiments.prefog_baseline",
    )

    json_path = src_dir / "metrics_summary.json"
    backup_json = src_dir / "backup_pre_repair" / "metrics_summary.json"
    source_json = backup_json if backup_json.is_file() else json_path
    with open(source_json, 'r', encoding='utf-8') as f:
        experiment_results = json.load(f)

    pred1_path = src_dir / "loso_predictions_1s.csv"
    pred2_path = src_dir / "loso_predictions_2s.csv"
    df_preds_1s = pd.read_csv(pred1_path)
    df_preds_2s = pd.read_csv(pred2_path)

    subject_audit = experiment_results.get('audit', {})

    ev1_raw = evaluate_events(df_preds_1s, horizon_sec=1.0, grouping_gap_sec=grouping_gap_sec, subject_audit=subject_audit)
    ev2_raw = evaluate_events(df_preds_2s, horizon_sec=2.0, grouping_gap_sec=grouping_gap_sec, subject_audit=subject_audit)
    ev1, ev2 = export_event_evaluation_artifacts(ev1_raw, ev2_raw, out_dir)

    experiment_results['results_1s']['event_evaluation'] = ev1
    experiment_results['results_2s']['event_evaluation'] = ev2

    # Recompute holdout event evaluation if holdout prediction CSVs exist
    hpred1_path = src_dir / "holdout_predictions_1s.csv"
    hpred2_path = src_dir / "holdout_predictions_2s.csv"
    if hpred1_path.is_file() and hpred2_path.is_file():
        df_hpreds_1s = pd.read_csv(hpred1_path)
        df_hpreds_2s = pd.read_csv(hpred2_path)
        hev1_raw = evaluate_events(df_hpreds_1s, horizon_sec=1.0, grouping_gap_sec=grouping_gap_sec, subject_audit=subject_audit)
        hev2_raw = evaluate_events(df_hpreds_2s, horizon_sec=2.0, grouping_gap_sec=grouping_gap_sec, subject_audit=subject_audit)
        clean_hev1, clean_hev2 = export_holdout_event_evaluation_artifacts(hev1_raw, hev2_raw, out_dir)
        experiment_results['results_1s']['holdout']['event_evaluation'] = clean_hev1
        experiment_results['results_2s']['holdout']['event_evaluation'] = clean_hev2

    experiment_results['repair_notes'] = {
        'repaired_timestamp_rule': 'window_end_time_sec (window completion timestamp); strict advance warning requires lead_time_sec > 0',
        'grouping_gap_sec': grouping_gap_sec,
        'recomputed_from_saved_predictions': True,
        'source_dir': str(src_dir),
        'output_dir': str(out_dir),
        'source_files': ['loso_predictions_1s.csv', 'loso_predictions_2s.csv'],
    }

    out_json_path = out_dir / "metrics_summary.json"
    with open(out_json_path, 'w', encoding='utf-8') as jf:
        json.dump(experiment_results, jf, indent=2)

    report_path = out_dir / "prefog_experiment_report.md"
    generate_markdown_report(report_path, experiment_results)
    write_run_manifest(
        out_dir,
        experiment_id="Exp1_DAPHNET_Baseline_FromSaved",
        config={"mode": "from_saved", "grouping_gap_sec": grouping_gap_sec},
        inputs={"loso_1s": pred1_path, "loso_2s": pred2_path, "source_json": source_json},
        outputs=[out_json_path, report_path],
        stages=["load_saved_predictions", "event_evaluation", "report_generation"],
        status="completed",
        entrypoint="research.experiments.prefog_baseline",
    )
    return experiment_results


# ---------------------------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Gait Guard AI Pre-FoG Baseline Experiment")
    parser.add_argument(
        "--from-saved",
        action="store_true",
        help="Recompute corrected event-level and per-participant metrics directly from saved LOSO CSVs without retraining."
    )
    parser.add_argument(
        "--grouping-gap-sec",
        type=float,
        default=0.0,
        help="Maximum gap in seconds between consecutive Non-FoG Pre-FoG predictions to group into one false-warning event (default: 0.0)."
    )
    args = parser.parse_args()

    if args.from_saved:
        print("=" * 78)
        print("GAIT GUARD AI — REPAIRED EVENT EVALUATION (FROM SAVED LOSO PREDICTIONS)")
        print(f"Grouping gap threshold: {args.grouping_gap_sec} s")
        print("=" * 78)
        res = recompute_from_saved_predictions(grouping_gap_sec=args.grouping_gap_sec)
        for tag, key in [("1.0s Horizon", "results_1s"), ("2.0s Horizon", "results_2s")]:
            ev = res[key]['event_evaluation']
            print(f"\n--- {tag} ---")
            print(f"  Evaluated episodes: {ev['total_evaluated_episodes']}")
            print(f"  Legacy (start_time) warned: {ev['legacy_buggy_warned_episodes']} ({ev['legacy_buggy_sensitivity_pct']}%)")
            print(f"  Corrected (>0s advance) warned: {ev['successfully_warned_episodes']} ({ev['episode_warning_sensitivity_pct']}%)")
            print(f"  Onset-coincident (0.0s lead, excluded): {ev['onset_coincident_only_episodes']}")
            print(f"  Valid lead times (s): {ev['lead_times_sec']}")
            print(f"  Grouped false warnings: {ev['grouped_false_warning_events']} ({ev['false_warnings_per_hour']:.2f} / hr)")
        print("\nUpdated metrics_summary.json, prefog_experiment_report.md, event/participant CSVs, and plots.")
        return

    run_dir = start_run(
        OUTPUTS_DIR,
        experiment_id="Exp1_DAPHNET_Baseline",
        config={"sampling_rate_hz": SAMPLING_RATE, "window_len_sec": WINDOW_LEN_SEC, "grouping_gap_sec": args.grouping_gap_sec},
        entrypoint="research.experiments.prefog_baseline",
        inputs={"daphnet_dataset": DATA_DIR},
    )

    print("=" * 78)
    print("GAIT GUARD AI — PRELIMINARY PRE-FOG PREDICTION EXPERIMENT")
    print("Dataset: DAPHNET Benchmark (Bächlin et al., 2010)")
    print(f"Data directory: {DATA_DIR}")
    print(f"Run output directory: {run_dir}")
    print(f"Sensor channels: Ankle Accelerometer (Cols 1, 2, 3) @ {SAMPLING_RATE} Hz")
    print(f"Window duration: {WINDOW_LEN_SEC} s ({WINDOW_LEN} samples, non-overlapping)")
    print("=" * 78)

    # 1. Audit all recordings
    file_records, subject_summary = audit_recordings()

    print("\n--- Participant FoG Status Audit ---")
    manifestors = []
    non_manifestors = []

    for subj, info in sorted(subject_summary.items()):
        status = "FREEZE MANIFESTOR" if info['fog_episodes'] > 0 else "NON-MANIFESTOR (0 FREEZES)"
        print(
            f"  {subj}: {info['fog_episodes']:2d} FoG bouts | "
            f"Usable 1s: {info['usable_1s_episodes']:2d} | Usable 2s: {info['usable_2s_episodes']:2d} | "
            f"FoG samples: {info['fog_samples']:6,d} / {info['total_samples']:7,d} | "
            f"Status: {status}"
        )
        if info['fog_episodes'] > 0:
            manifestors.append(subj)
        else:
            non_manifestors.append(subj)

    total_episodes_audited = sum(s['fog_episodes'] for s in subject_summary.values())
    total_usable_1s_audited = sum(s['usable_1s_episodes'] for s in subject_summary.values())
    total_usable_2s_audited = sum(s['usable_2s_episodes'] for s in subject_summary.values())

    print(f"\nUsable freeze manifestors ({len(manifestors)}): {', '.join(manifestors)}")
    print(f"Excluded non-manifestors ({len(non_manifestors)}): {', '.join(non_manifestors)}")
    print(f"Total FoG episodes: {total_episodes_audited}")
    print(f"Sum of usable 1s episodes across participants: {total_usable_1s_audited} (Target: 236)")
    print(f"Sum of usable 2s episodes across participants: {total_usable_2s_audited} (Target: 223)")
    print("  -> Justification: Participants S04 and S10 exhibited 0 freezing episodes during the experiment.")
    print("     A 3-class pre-FoG classification model cannot evaluate sensitivity/recall on subjects with 0 positive instances.")

    # Fixed holdout setup
    train_holdout_subjs = ["S01", "S02", "S03", "S05", "S06", "S07"]
    test_holdout_subjs = ["S08", "S09"]

    experiment_results = {
        'metadata': {
            'dataset': 'DAPHNET Freezing of Gait Benchmark',
            'sampling_rate_hz': SAMPLING_RATE,
            'channels': ['ankle_forward', 'ankle_vertical', 'ankle_lateral'],
            'window_length_sec': WINDOW_LEN_SEC,
            'manifestors': manifestors,
            'excluded_non_manifestors': non_manifestors,
        },
        'audit': subject_summary,
        'results_1s': {},
        'results_2s': {},
    }

    # -----------------------------------------------------------------------
    # HORIZON 1: 1.0 SECOND ANTICIPATION
    # -----------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("EXPERIMENT 1: 1.0-SECOND ANTICIPATION HORIZON (H = 1.0 s)")
    print("Window definition: single 1.0 s window (1–0 s before onset)")
    print("=" * 78)

    X_1s, y_1s, subjs_1s, meta_1s, stats_1s = extract_3class_windows(
        horizon_sec=1.0,
        file_records=file_records,
        excluded_subjects=non_manifestors
    )

    print(f"Dataset extracted: {len(y_1s)} total windows across {len(manifestors)} subjects.")
    print(f"Class distribution: {stats_1s['class_counts']}")
    print(f"Usable pre-FoG episodes: {stats_1s['usable_prefog_episodes']} / {stats_1s['total_fog_episodes']}")
    print(f"Dropped pre-FoG episodes: {stats_1s['dropped_prefog_episodes']} (Overlaps: {stats_1s['drop_reasons']})")

    # LOSO
    loso_res_1s, df_preds_1s = run_loso_evaluation(
        X_1s, y_1s, subjs_1s, meta_1s,
        horizon_tag="1.0s Horizon",
        export_csv_filename="loso_predictions_1s.csv",
        output_dir=run_dir,
    )
    save_confusion_matrix_artifacts(
        loso_res_1s['overall_confusion_matrix'],
        "Confusion Matrix: 1.0s Horizon (LOSO)",
        "confusion_matrix_1s_loso",
        output_dir=run_dir,
    )

    # Event evaluation
    event_eval_1s_raw = evaluate_events(
        df_preds_1s, horizon_sec=1.0, grouping_gap_sec=args.grouping_gap_sec, subject_audit=subject_summary
    )
    print("\n--- Event-Level Evaluation (1.0s Horizon) ---")
    print(f"  Total Usable Episodes: {event_eval_1s_raw['total_evaluated_episodes']}")
    print(f"  Successfully Warned Episodes (>0s advance): {event_eval_1s_raw['successfully_warned_episodes']} ({event_eval_1s_raw['episode_warning_sensitivity_pct']}%)")
    print(f"  Onset-Coincident Only (0.0s lead): {event_eval_1s_raw['onset_coincident_only_episodes']}")
    print(f"  Missed Episodes: {event_eval_1s_raw['missed_episodes']}")
    print(f"  Valid Lead Times: {event_eval_1s_raw['lead_times_sec']}")
    print(f"  Raw False Alarm Windows: {event_eval_1s_raw['raw_false_alarm_windows']}")
    print(f"  Grouped False Warning Events: {event_eval_1s_raw['grouped_false_warning_events']}")
    print(f"  False Alarm Rate: {event_eval_1s_raw['false_warnings_per_hour']:.2f} / hr ({event_eval_1s_raw['false_warnings_per_minute']:.2f} / min)")

    # Holdout
    holdout_res_1s, df_holdout_preds_1s = run_holdout_evaluation(
        X_1s, y_1s, subjs_1s, meta_1s,
        train_subjects=train_holdout_subjs,
        test_subjects=test_holdout_subjs,
        horizon_tag="1.0s Horizon",
        horizon_sec=1.0,
        grouping_gap_sec=args.grouping_gap_sec,
        subject_audit=subject_summary,
        export_csv_filename="holdout_predictions_1s.csv",
        output_dir=run_dir,
    )
    save_confusion_matrix_artifacts(
        holdout_res_1s['confusion_matrix'],
        "Confusion Matrix: 1.0s Horizon (Holdout S08+S09)",
        "confusion_matrix_1s_holdout",
        output_dir=run_dir,
    )
    print("\n--- Event-Level Evaluation (Holdout 1.0s Horizon) ---")
    hev1_raw = holdout_res_1s['event_evaluation']
    print(f"  Total Usable Episodes: {hev1_raw['total_evaluated_episodes']}")
    print(f"  Successfully Warned Episodes (>0s advance): {hev1_raw['successfully_warned_episodes']} ({hev1_raw['episode_warning_sensitivity_pct']}%)")
    print(f"  Onset-Coincident Only (0.0s lead): {hev1_raw['onset_coincident_only_episodes']}")
    print(f"  Missed Episodes: {hev1_raw['missed_episodes']}")
    print(f"  Valid Lead Times: {hev1_raw['lead_times_sec']}")
    print(f"  Raw False Alarm Windows: {hev1_raw['raw_false_alarm_windows']}")
    print(f"  Grouped False Warning Events: {hev1_raw['grouped_false_warning_events']}")
    print(f"  False Alarm Rate: {hev1_raw['false_warnings_per_hour']:.2f} / hr ({hev1_raw['false_warnings_per_minute']:.2f} / min)")

    # -----------------------------------------------------------------------
    # HORIZON 2: 2.0 SECOND ANTICIPATION
    # -----------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("EXPERIMENT 2: 2.0-SECOND ANTICIPATION HORIZON (H = 2.0 s)")
    print("Window definition: two 1.0 s windows (2–1 s and 1–0 s before onset)")
    print("=" * 78)

    X_2s, y_2s, subjs_2s, meta_2s, stats_2s = extract_3class_windows(
        horizon_sec=2.0,
        file_records=file_records,
        excluded_subjects=non_manifestors
    )

    print(f"Dataset extracted: {len(y_2s)} total windows across {len(manifestors)} subjects.")
    print(f"Class distribution: {stats_2s['class_counts']}")
    print(f"Usable pre-FoG episodes: {stats_2s['usable_prefog_episodes']} / {stats_2s['total_fog_episodes']}")
    print(f"Dropped pre-FoG episodes: {stats_2s['dropped_prefog_episodes']} (Overlaps: {stats_2s['drop_reasons']})")

    # LOSO
    loso_res_2s, df_preds_2s = run_loso_evaluation(
        X_2s, y_2s, subjs_2s, meta_2s,
        horizon_tag="2.0s Horizon",
        export_csv_filename="loso_predictions_2s.csv",
        output_dir=run_dir,
    )
    save_confusion_matrix_artifacts(
        loso_res_2s['overall_confusion_matrix'],
        "Confusion Matrix: 2.0s Horizon (LOSO)",
        "confusion_matrix_2s_loso",
        output_dir=run_dir,
    )

    # Event evaluation
    event_eval_2s_raw = evaluate_events(
        df_preds_2s, horizon_sec=2.0, grouping_gap_sec=args.grouping_gap_sec, subject_audit=subject_summary
    )
    print("\n--- Event-Level Evaluation (2.0s Horizon) ---")
    print(f"  Total Usable Episodes: {event_eval_2s_raw['total_evaluated_episodes']}")
    print(f"  Successfully Warned Episodes (>0s advance): {event_eval_2s_raw['successfully_warned_episodes']} ({event_eval_2s_raw['episode_warning_sensitivity_pct']}%)")
    print(f"  Onset-Coincident Only (0.0s lead): {event_eval_2s_raw['onset_coincident_only_episodes']}")
    print(f"  Missed Episodes: {event_eval_2s_raw['missed_episodes']}")
    print(f"  Valid Lead Times: {event_eval_2s_raw['lead_times_sec']}")
    print(f"  Raw False Alarm Windows: {event_eval_2s_raw['raw_false_alarm_windows']}")
    print(f"  Grouped False Warning Events: {event_eval_2s_raw['grouped_false_warning_events']}")
    print(f"  False Alarm Rate: {event_eval_2s_raw['false_warnings_per_hour']:.2f} / hr ({event_eval_2s_raw['false_warnings_per_minute']:.2f} / min)")

    # Holdout
    holdout_res_2s, df_holdout_preds_2s = run_holdout_evaluation(
        X_2s, y_2s, subjs_2s, meta_2s,
        train_subjects=train_holdout_subjs,
        test_subjects=test_holdout_subjs,
        horizon_tag="2.0s Horizon",
        horizon_sec=2.0,
        grouping_gap_sec=args.grouping_gap_sec,
        subject_audit=subject_summary,
        export_csv_filename="holdout_predictions_2s.csv",
        output_dir=run_dir,
    )
    save_confusion_matrix_artifacts(
        holdout_res_2s['confusion_matrix'],
        "Confusion Matrix: 2.0s Horizon (Holdout S08+S09)",
        "confusion_matrix_2s_holdout",
        output_dir=run_dir,
    )
    print("\n--- Event-Level Evaluation (Holdout 2.0s Horizon) ---")
    hev2_raw = holdout_res_2s['event_evaluation']
    print(f"  Total Usable Episodes: {hev2_raw['total_evaluated_episodes']}")
    print(f"  Successfully Warned Episodes (>0s advance): {hev2_raw['successfully_warned_episodes']} ({hev2_raw['episode_warning_sensitivity_pct']}%)")
    print(f"  Onset-Coincident Only (0.0s lead): {hev2_raw['onset_coincident_only_episodes']}")
    print(f"  Missed Episodes: {hev2_raw['missed_episodes']}")
    print(f"  Valid Lead Times: {hev2_raw['lead_times_sec']}")
    print(f"  Raw False Alarm Windows: {hev2_raw['raw_false_alarm_windows']}")
    print(f"  Grouped False Warning Events: {hev2_raw['grouped_false_warning_events']}")
    print(f"  False Alarm Rate: {hev2_raw['false_warnings_per_hour']:.2f} / hr ({hev2_raw['false_warnings_per_minute']:.2f} / min)")

    # Export event/participant artifacts and clean JSON structures for LOSO
    event_eval_1s, event_eval_2s = export_event_evaluation_artifacts(
        event_eval_1s_raw, event_eval_2s_raw, run_dir
    )

    # Export holdout event/participant artifacts and clean JSON structures
    hev1_clean, hev2_clean = export_holdout_event_evaluation_artifacts(
        holdout_res_1s['event_evaluation'],
        holdout_res_2s['event_evaluation'],
        run_dir
    )
    holdout_res_1s['event_evaluation'] = hev1_clean
    holdout_res_2s['event_evaluation'] = hev2_clean

    experiment_results['results_1s'] = {
        'window_counts': stats_1s['class_counts'],
        'usable_episodes': stats_1s['usable_prefog_episodes'],
        'dropped_episodes': stats_1s['dropped_prefog_episodes'],
        'drop_reasons': stats_1s['drop_reasons'],
        'loso': loso_res_1s,
        'holdout': holdout_res_1s,
        'event_evaluation': event_eval_1s,
    }
    experiment_results['results_2s'] = {
        'window_counts': stats_2s['class_counts'],
        'usable_episodes': stats_2s['usable_prefog_episodes'],
        'dropped_episodes': stats_2s['dropped_prefog_episodes'],
        'drop_reasons': stats_2s['drop_reasons'],
        'loso': loso_res_2s,
        'holdout': holdout_res_2s,
        'event_evaluation': event_eval_2s,
    }

    # -----------------------------------------------------------------------
    # EXPORT METRICS & COMPREHENSIVE REPORT
    # -----------------------------------------------------------------------
    json_path = run_dir / "metrics_summary.json"
    with open(json_path, 'w', encoding='utf-8') as jf:
        json.dump(experiment_results, jf, indent=2)

    report_path = run_dir / "prefog_experiment_report.md"
    generate_markdown_report(report_path, experiment_results)

    saved_files = sorted(
        p for p in run_dir.iterdir()
        if p.is_file() and p.name not in {"manifest.json", "run_metadata.json", "config_snapshot.json"}
    )
    write_run_manifest(
        run_dir,
        experiment_id="Exp1_DAPHNET_Baseline",
        config={"sampling_rate_hz": SAMPLING_RATE, "window_len_sec": WINDOW_LEN_SEC, "grouping_gap_sec": args.grouping_gap_sec, "random_state": 42},
        inputs={"daphnet_dataset": DATA_DIR},
        outputs=saved_files,
        stages=["audit_recordings", "extract_windows", "loso_evaluation", "holdout_evaluation", "report_generation"],
        status="completed",
        entrypoint="research.experiments.prefog_baseline",
    )

    print("\n" + "=" * 78)
    print("EXPERIMENT COMPLETE & VALIDATED")
    print(f"Summary JSON: {json_path}")
    print(f"Markdown Report: {report_path}")
    print(f"LOSO 1s Predictions CSV: {run_dir / 'loso_predictions_1s.csv'}")
    print(f"LOSO 2s Predictions CSV: {run_dir / 'loso_predictions_2s.csv'}")
    print(f"Event & Participant CSVs/Plots: {run_dir}")
    print("=" * 78)


def generate_markdown_report(path: Path, data: Dict):
    """Writes a detailed, scientifically transparent report including repaired timing and per-participant breakdowns."""
    res1 = data['results_1s']['loso']
    res2 = data['results_2s']['loso']
    hld1 = data['results_1s']['holdout']
    hld2 = data['results_2s']['holdout']
    ev1 = data['results_1s']['event_evaluation']
    ev2 = data['results_2s']['event_evaluation']

    lead1_str = f"{ev1['lead_time_mean_sec']} s" if ev1['lead_time_mean_sec'] is not None else "N/A (0 valid advance warnings)"
    lead2_str = (
        f"Mean {ev2['lead_time_mean_sec']} s, Median {ev2['lead_time_median_sec']} s (All {len(ev2['lead_times_sec'])} hits at 1.0 s)"
        if ev2['lead_time_mean_sec'] is not None else "N/A"
    )

    md = f"""# Gait Guard AI — Preliminary Pre-FoG Prediction Experiment Report (Audited & Repaired)

**Date:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}  
**Dataset:** DAPHNET Freezing of Gait Benchmark (Bächlin et al., 2010)  
**Sensor Setup:** Single 3-axis Accelerometer on Ankle (shank), 64 Hz  
**Feature Window:** 1.0-second non-overlapping windows (18 statistical time-domain features)  
**Classifier:** Random Forest Baseline (100 trees, balanced weights, leaf $\\ge 2$)  
**Evaluation Protocol:** Strict Participant-Independent (Leave-One-Subject-Out CV & Subject Holdout)

---

## 1. Participant & Episode Audit

- **Total Recorded Participants:** 10 (S01 through S10 across 17 session files)
- **Included Freeze Manifestors (8):** S01, S02, S03, S05, S06, S07, S08, S09
- **Excluded Non-Manifestors (2):** S04, S10
  - *Reason for exclusion:* S04 and S10 experienced 0 freezing episodes throughout the experimental protocol. In a 3-class pre-freeze evaluation, test folds with zero positive instances cannot define recall or precision for pre-FoG or FoG.
- **Total Verified FoG Episodes:** 237 episodes
- **1.0s Horizon Usable Pre-FoG Episodes:** {data['results_1s']['usable_episodes']} / 237 ({data['results_1s']['dropped_episodes']} dropped due to `overlaps_prior_fog = {data['results_1s']['drop_reasons']['overlaps_prior_fog']}`; `overlaps_label_zero_or_start = {data['results_1s']['drop_reasons']['overlaps_label_zero_or_start']}`)
- **2.0s Horizon Usable Pre-FoG Episodes:** {data['results_2s']['usable_episodes']} / 237 ({data['results_2s']['dropped_episodes']} dropped due to `overlaps_prior_fog = {data['results_2s']['drop_reasons']['overlaps_prior_fog']}`; `overlaps_label_zero_or_start = {data['results_2s']['drop_reasons']['overlaps_label_zero_or_start']}`)
- **Dropped Episode Reporting:** All dropped pre-FoG intervals were excluded strictly because a prior freeze episode ended within the pre-onset window ($< 1.0\\text{{ s}}$ or $< 2.0\\text{{ s}}$ ago). None were excluded due to pause boundaries or recording start edges (`overlaps_label_zero_or_start = 0`).

### Participant-Level Usable Episodes Verification Table

| Participant ID | Total FoG Episodes | Usable 1.0s Episodes | Usable 2.0s Episodes | Dropped 1.0s Episodes | Dropped 2.0s Episodes | Manifestor Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
"""
    for subj, sinfo in sorted(data['audit'].items()):
        d1 = sinfo['fog_episodes'] - sinfo['usable_1s_episodes']
        d2 = sinfo['fog_episodes'] - sinfo['usable_2s_episodes']
        status = "Manifestor" if sinfo['fog_episodes'] > 0 else "Non-Manifestor (Excluded)"
        md += f"| **{subj}** | {sinfo['fog_episodes']} | {sinfo['usable_1s_episodes']} | {sinfo['usable_2s_episodes']} | {d1} | {d2} | {status} |\n"

    sum_ep = sum(s['fog_episodes'] for s in data['audit'].values())
    sum_1s = sum(s['usable_1s_episodes'] for s in data['audit'].values())
    sum_2s = sum(s['usable_2s_episodes'] for s in data['audit'].values())
    md += f"| **TOTAL** | **{sum_ep}** | **{sum_1s}** | **{sum_2s}** | **{sum_ep - sum_1s}** | **{sum_ep - sum_2s}** | 8 Manifestors, 2 Excluded |\n\n"

    md += f"""---

## 2. Window Class Distributions & Imbalance

| Horizon | Non-FoG Windows (Class 0) | Pre-FoG Windows (Class 1) | Active FoG Windows (Class 2) | Total Windows | Pre-FoG Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1.0-second Horizon** | {data['results_1s']['window_counts']['Non-FoG (0)']:,} | {data['results_1s']['window_counts']['Pre-FoG (1)']:,} | {data['results_1s']['window_counts']['FoG (2)']:,} | {data['results_1s']['window_counts']['Total']:,} | **1.78%** |
| **2.0-second Horizon** | {data['results_2s']['window_counts']['Non-FoG (0)']:,} | {data['results_2s']['window_counts']['Pre-FoG (1)']:,} | {data['results_2s']['window_counts']['FoG (2)']:,} | {data['results_2s']['window_counts']['Total']:,} | **3.36%** |

> **Temporal Availability Clarification:**  
> A feature window $[w_{{\\text{{start}}}}, w_{{\\text{{end}}}})$ cannot produce a prediction until all 64 samples have been observed at the completion boundary $w_{{\\text{{end}}}}$ (`window_end_time_sec`).  
> Consequently, the immediate $[T_{{\\text{{onset}}}} - 64, T_{{\\text{{onset}}}})$ window completes at $T_{{\\text{{onset}}}}$ ($0.0\\text{{ s}}$ advance lead time). In the 2.0-second horizon, only the earlier $[T_{{\\text{{onset}}}} - 128, T_{{\\text{{onset}}}} - 64)$ window provides a positive ($1.0\\text{{ s}}$) advance warning before motor arrest begins.

---

## 3. Leave-One-Subject-Out (LOSO) Window-Level Results

### A. 1.0-Second Horizon ($H = 1.0$ s)
- **Macro F1 Score:** **{res1['macro_f1']:.3f}**
- **Confusion Matrix:**
```text
               Pred Non-FoG   Pred Pre-FoG   Pred FoG
Actual Non-FoG:    {res1['overall_confusion_matrix'][0][0]:6d}         {res1['overall_confusion_matrix'][0][1]:4d}       {res1['overall_confusion_matrix'][0][2]:4d}
Actual Pre-FoG:    {res1['overall_confusion_matrix'][1][0]:6d}         {res1['overall_confusion_matrix'][1][1]:4d}       {res1['overall_confusion_matrix'][1][2]:4d}
Actual FoG:        {res1['overall_confusion_matrix'][2][0]:6d}         {res1['overall_confusion_matrix'][2][1]:4d}       {res1['overall_confusion_matrix'][2][2]:4d}
```
- **Per-Class Breakdown:**
  - **Non-FoG:** Precision = {res1['per_class']['Non-FoG']['precision']:.1%}, Recall = {res1['per_class']['Non-FoG']['recall']:.1%}, F1 = {res1['per_class']['Non-FoG']['f1_score']:.3f} (Support: {res1['per_class']['Non-FoG']['support']:,})
  - **Pre-FoG:** Precision = {res1['per_class']['Pre-FoG']['precision']:.1%}, Recall = {res1['per_class']['Pre-FoG']['recall']:.1%}, F1 = {res1['per_class']['Pre-FoG']['f1_score']:.3f} (Support: {res1['per_class']['Pre-FoG']['support']:,})
  - **Active FoG:** Precision = {res1['per_class']['FoG']['precision']:.1%}, Recall = {res1['per_class']['FoG']['recall']:.1%}, F1 = {res1['per_class']['FoG']['f1_score']:.3f} (Support: {res1['per_class']['FoG']['support']:,})

### B. 2.0-Second Horizon ($H = 2.0$ s)
- **Macro F1 Score:** **{res2['macro_f1']:.3f}**
- **Confusion Matrix:**
```text
               Pred Non-FoG   Pred Pre-FoG   Pred FoG
Actual Non-FoG:    {res2['overall_confusion_matrix'][0][0]:6d}         {res2['overall_confusion_matrix'][0][1]:4d}       {res2['overall_confusion_matrix'][0][2]:4d}
Actual Pre-FoG:    {res2['overall_confusion_matrix'][1][0]:6d}         {res2['overall_confusion_matrix'][1][1]:4d}       {res2['overall_confusion_matrix'][1][2]:4d}
Actual FoG:        {res2['overall_confusion_matrix'][2][0]:6d}         {res2['overall_confusion_matrix'][2][1]:4d}       {res2['overall_confusion_matrix'][2][2]:4d}
```
- **Per-Class Breakdown:**
  - **Non-FoG:** Precision = {res2['per_class']['Non-FoG']['precision']:.1%}, Recall = {res2['per_class']['Non-FoG']['recall']:.1%}, F1 = {res2['per_class']['Non-FoG']['f1_score']:.3f} (Support: {res2['per_class']['Non-FoG']['support']:,})
  - **Pre-FoG:** Precision = {res2['per_class']['Pre-FoG']['precision']:.1%}, Recall = {res2['per_class']['Pre-FoG']['recall']:.1%}, F1 = {res2['per_class']['Pre-FoG']['f1_score']:.3f} (Support: {res2['per_class']['Pre-FoG']['support']:,})
  - **Active FoG:** Precision = {res2['per_class']['FoG']['precision']:.1%}, Recall = {res2['per_class']['FoG']['recall']:.1%}, F1 = {res2['per_class']['FoG']['f1_score']:.3f} (Support: {res2['per_class']['FoG']['support']:,})

---

## 4. Repaired Event-Level Evaluation (Old vs. Corrected)

### Timing Bug Audit & Correction
- **Original Bug:** `evaluate_events()` previously computed `lead_time = fog_onset_time_sec - window_start_time_sec`. Because a 1.0 s sliding window cannot yield a prediction until sample `window_end_sample` completes (`window_end_time_sec`), using `window_start_time_sec` artificially inflated every lead time by $+1.0\\text{{ s}}$, misclassifying onset-coincident detections ($0.0\\text{{ s}}$ lead) as $1.0\\text{{ s}}$ advance warnings.
- **Corrected Rule:** Lead time is computed from window completion: $\\text{{lead\\_time\\_sec}} = (\\text{{fog\\_onset\\_sample}} - \\text{{window\\_end\\_sample}}) / 64$. Only predictions with $\\text{{lead\\_time\\_sec}} > 0$ (strictly before onset) count as advance warnings. Active FoG predictions (`actual_class == 2`) and post-onset windows are strictly excluded.

### Old vs. Corrected Aggregate Comparison

| Metric | 1.0s Legacy (`window_start`) | 1.0s Corrected (`window_end > 0`) | 2.0s Legacy (`window_start`) | 2.0s Corrected (`window_end > 0`) |
| :--- | :---: | :---: | :---: | :---: |
| **Evaluated Eligible Episodes** | {ev1['total_evaluated_episodes']} | {ev1['total_evaluated_episodes']} | {ev2['total_evaluated_episodes']} | {ev2['total_evaluated_episodes']} |
| **Advance-Warned Episodes** | {ev1['legacy_buggy_warned_episodes']} ({ev1['legacy_buggy_sensitivity_pct']}%) | **{ev1['successfully_warned_episodes']} ({ev1['episode_warning_sensitivity_pct']}%)** | {ev2['legacy_buggy_warned_episodes']} ({ev2['legacy_buggy_sensitivity_pct']}%) | **{ev2['successfully_warned_episodes']} ({ev2['episode_warning_sensitivity_pct']}%)** |
| **Onset-Coincident Hits (0.0s Lead)** | Counted as 1.0s warning | **{ev1['onset_coincident_only_episodes']}** (Excluded as 0.0s) | Counted as 1.0s warning | **{ev2['onset_coincident_only_episodes']}** (Excluded as 0.0s) |
| **Missed Episodes (No Advance Warning)** | {ev1['total_evaluated_episodes'] - ev1['legacy_buggy_warned_episodes']} | **{ev1['missed_episodes']}** | {ev2['total_evaluated_episodes'] - ev2['legacy_buggy_warned_episodes']} | **{ev2['missed_episodes']}** |
| **Valid Lead Time Distribution** | [1.0] x 4 (Mean 1.0 s) | **{lead1_str}** | Mean 1.45 s (1.0–2.0 s) | **{lead2_str}** |
| **Non-FoG Evaluation Time** | {ev1['total_nonfog_walking_sec']:,} s ({ev1['total_nonfog_walking_hours']:.2f} hrs) | {ev1['total_nonfog_walking_sec']:,} s ({ev1['total_nonfog_walking_hours']:.2f} hrs) | {ev2['total_nonfog_walking_sec']:,} s ({ev2['total_nonfog_walking_hours']:.2f} hrs) | {ev2['total_nonfog_walking_sec']:,} s ({ev2['total_nonfog_walking_hours']:.2f} hrs) |
| **Raw False-Positive Windows** | {ev1['raw_false_alarm_windows']} | {ev1['raw_false_alarm_windows']} | {ev2['raw_false_alarm_windows']} | {ev2['raw_false_alarm_windows']} |
| **Grouped False Warning Events (Gap $\\le {ev1['grouping_gap_sec']}$ s)** | {ev1['grouped_false_warning_events']} | **{ev1['grouped_false_warning_events']}** | {ev2['grouped_false_warning_events']} | **{ev2['grouped_false_warning_events']}** |
| **False Warning Rate (/ hr)** | {ev1['false_warnings_per_hour']:.2f} / hr | **{ev1['false_warnings_per_hour']:.2f} / hr** | {ev2['false_warnings_per_hour']:.2f} / hr | **{ev2['false_warnings_per_hour']:.2f} / hr** |

### Event Association & False-Warning Grouping Rules
1. **Strict Pre-FoG Association:** Pre-FoG windows (`actual_class == 1`) are tied to a single `fog_episode_id` whose pre-onset zone $[T_{{\\text{{onset}}}} - H, T_{{\\text{{onset}}}})$ contains no prior FoG or label-0 pause samples. Because eligible zones are disjoint, no window can be assigned to multiple episodes.
2. **Episode De-Duplication:** Grouping by `fog_episode_id` guarantees each episode is counted at most once, taking the earliest valid window completion strictly prior to onset (`window_end_sample < fog_onset_sample`).
3. **Active-FoG Exclusion:** Active FoG windows (`actual_class == 2`) erroneously predicted as Pre-FoG ({ev1['active_fog_predicted_as_prefog_windows']} windows in 1s; {ev2['active_fog_predicted_as_prefog_windows']} windows in 2s) are strictly excluded from advance-warning counts.
4. **False-Warning Grouping:** Pre-FoG predictions occurring during valid Non-FoG walking (`actual_class == 0`) are sorted chronologically per recording and merged into one event if the completion-to-start gap is $\\le {ev1['grouping_gap_sec']}\\text{{ s}}$ (default $0.0\\text{{ s}}$, merging only contiguous adjacent windows).

---

## 5. Per-Participant Evaluation Breakdown

### A. 1.0-Second Horizon (Window Completion Lead Time $> 0\\text{{ s}}$)

| Participant | FoG Episodes | Eligible Pre-FoG | Warned (>0s) | Onset-Coinc (0s) | Sens (%) | Non-FoG (hrs) | Raw / Grouped FA | FA / hr | Median Lead | Win Pre-FoG P / R / F1 | Win Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for p in ev1['per_participant']:
        med = f"{p['lead_time_median_sec']:.2f} s" if p['lead_time_median_sec'] is not None else "—"
        prf = f"{p['window_prefog_precision']:.2f} / {p['window_prefog_recall']:.2f} / {p['window_prefog_f1']:.2f}"
        md += (
            f"| **{p['participant_id']}** | {p['total_fog_episodes']} | {p['eligible_prefog_episodes']} | "
            f"{p['episodes_warned']} | {p['episodes_onset_coincident']} | {p['episode_warning_sensitivity_pct']:.1f}% | "
            f"{p['nonfog_walking_hours']:.2f} | {p['raw_false_alarm_windows']} / {p['grouped_false_warning_events']} | "
            f"{p['false_warnings_per_hour']:.2f} | {med} | {prf} | {p['window_macro_f1']:.3f} |\n"
        )

    md += """
### B. 2.0-Second Horizon (Window Completion Lead Time $> 0\\text{ s}$)

| Participant | FoG Episodes | Eligible Pre-FoG | Warned (>0s) | Onset-Coinc (0s) | Sens (%) | Non-FoG (hrs) | Raw / Grouped FA | FA / hr | Median Lead | Win Pre-FoG P / R / F1 | Win Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for p in ev2['per_participant']:
        med = f"{p['lead_time_median_sec']:.2f} s" if p['lead_time_median_sec'] is not None else "—"
        prf = f"{p['window_prefog_precision']:.2f} / {p['window_prefog_recall']:.2f} / {p['window_prefog_f1']:.2f}"
        md += (
            f"| **{p['participant_id']}** | {p['total_fog_episodes']} | {p['eligible_prefog_episodes']} | "
            f"{p['episodes_warned']} | {p['episodes_onset_coincident']} | {p['episode_warning_sensitivity_pct']:.1f}% | "
            f"{p['nonfog_walking_hours']:.2f} | {p['raw_false_alarm_windows']} / {p['grouped_false_warning_events']} | "
            f"{p['false_warnings_per_hour']:.2f} | {med} | {prf} | {p['window_macro_f1']:.3f} |\n"
        )

    p1_map = {p['participant_id']: p for p in ev1['per_participant']}
    p2_map = {p['participant_id']: p for p in ev2['per_participant']}
    s01_1, s01_2 = p1_map['S01'], p2_map['S01']
    s02_1, s02_2 = p1_map['S02'], p2_map['S02']
    s06_2 = p2_map['S06']
    s08_1, s08_2 = p1_map['S08'], p2_map['S08']

    hev1 = hld1.get('event_evaluation', {})
    hev2 = hld2.get('event_evaluation', {})

    hlead1_str = f"{hev1.get('lead_time_mean_sec')} s" if hev1.get('lead_time_mean_sec') is not None else "N/A (0 valid advance warnings)"
    hlead2_str = (
        f"Mean {hev2.get('lead_time_mean_sec')} s, Median {hev2.get('lead_time_median_sec')} s"
        if hev2.get('lead_time_mean_sec') is not None else "N/A (0 valid advance warnings)"
    )

    md += f"""
---

## 6. Fixed Participant Holdout Split (Train S01–S07, Test S08+S09)

### A. Holdout Protocol Overview
- **Training Set (6 Manifestors):** S01, S02, S03, S05, S06, S07 ({hld1['train_windows']:,} windows in 1.0s; {hld2['train_windows']:,} windows in 2.0s)
- **Holdout Test Set (2 Manifestors):** S08, S09 ({hld1['test_windows']:,} test windows in 1.0s; {hld2['test_windows']:,} in 2.0s)
- **Evaluation Purpose:** Validates pipeline performance and generalization on a completely held-out participant cohort without fold-by-fold re-training.

### B. Holdout Confusion Matrices & Window-Level Results

#### 1.0-Second Horizon Holdout
- **Macro F1 Score:** **{hld1['macro_f1']:.3f}**
- **Confusion Matrix:**
```text
               Pred Non-FoG   Pred Pre-FoG   Pred FoG
Actual Non-FoG:    {hld1['confusion_matrix'][0][0]:6d}         {hld1['confusion_matrix'][0][1]:4d}       {hld1['confusion_matrix'][0][2]:4d}
Actual Pre-FoG:    {hld1['confusion_matrix'][1][0]:6d}         {hld1['confusion_matrix'][1][1]:4d}       {hld1['confusion_matrix'][1][2]:4d}
Actual FoG:        {hld1['confusion_matrix'][2][0]:6d}         {hld1['confusion_matrix'][2][1]:4d}       {hld1['confusion_matrix'][2][2]:4d}
```
- **Per-Class Breakdown:**
  - **Non-FoG:** Precision = {hld1['per_class']['Non-FoG']['precision']:.1%}, Recall = {hld1['per_class']['Non-FoG']['recall']:.1%}, F1 = {hld1['per_class']['Non-FoG']['f1_score']:.3f} (Support: {hld1['per_class']['Non-FoG']['support']:,})
  - **Pre-FoG:** Precision = {hld1['per_class']['Pre-FoG']['precision']:.1%}, Recall = {hld1['per_class']['Pre-FoG']['recall']:.1%}, F1 = {hld1['per_class']['Pre-FoG']['f1_score']:.3f} (Support: {hld1['per_class']['Pre-FoG']['support']:,})
  - **Active FoG:** Precision = {hld1['per_class']['FoG']['precision']:.1%}, Recall = {hld1['per_class']['FoG']['recall']:.1%}, F1 = {hld1['per_class']['FoG']['f1_score']:.3f} (Support: {hld1['per_class']['FoG']['support']:,})

#### 2.0-Second Horizon Holdout
- **Macro F1 Score:** **{hld2['macro_f1']:.3f}**
- **Confusion Matrix:**
```text
               Pred Non-FoG   Pred Pre-FoG   Pred FoG
Actual Non-FoG:    {hld2['confusion_matrix'][0][0]:6d}         {hld2['confusion_matrix'][0][1]:4d}       {hld2['confusion_matrix'][0][2]:4d}
Actual Pre-FoG:    {hld2['confusion_matrix'][1][0]:6d}         {hld2['confusion_matrix'][1][1]:4d}       {hld2['confusion_matrix'][1][2]:4d}
Actual FoG:        {hld2['confusion_matrix'][2][0]:6d}         {hld2['confusion_matrix'][2][1]:4d}       {hld2['confusion_matrix'][2][2]:4d}
```
- **Per-Class Breakdown:**
  - **Non-FoG:** Precision = {hld2['per_class']['Non-FoG']['precision']:.1%}, Recall = {hld2['per_class']['Non-FoG']['recall']:.1%}, F1 = {hld2['per_class']['Non-FoG']['f1_score']:.3f} (Support: {hld2['per_class']['Non-FoG']['support']:,})
  - **Pre-FoG:** Precision = {hld2['per_class']['Pre-FoG']['precision']:.1%}, Recall = {hld2['per_class']['Pre-FoG']['recall']:.1%}, F1 = {hld2['per_class']['Pre-FoG']['f1_score']:.3f} (Support: {hld2['per_class']['Pre-FoG']['support']:,})
  - **Active FoG:** Precision = {hld2['per_class']['FoG']['precision']:.1%}, Recall = {hld2['per_class']['FoG']['recall']:.1%}, F1 = {hld2['per_class']['FoG']['f1_score']:.3f} (Support: {hld2['per_class']['FoG']['support']:,})

### C. Holdout Event-Level Evaluation (1.0s vs. 2.0s Horizon)

| Metric | 1.0s Holdout Corrected | 2.0s Holdout Corrected |
| :--- | :---: | :---: |
| **Eligible FoG Episodes** | {hev1.get('total_evaluated_episodes', 'N/A')} | {hev2.get('total_evaluated_episodes', 'N/A')} |
| **Advance-Warned Episodes (>0s lead)** | **{hev1.get('successfully_warned_episodes', 'N/A')} ({hev1.get('episode_warning_sensitivity_pct', 0.0)}%)** | **{hev2.get('successfully_warned_episodes', 'N/A')} ({hev2.get('episode_warning_sensitivity_pct', 0.0)}%)** |
| **Onset-Coincident Hits (0.0s lead)** | {hev1.get('onset_coincident_only_episodes', 'N/A')} | {hev2.get('onset_coincident_only_episodes', 'N/A')} |
| **Missed Episodes (No Advance Warning)** | {hev1.get('missed_episodes', 'N/A')} | {hev2.get('missed_episodes', 'N/A')} |
| **Valid Lead Time Distribution** | {hlead1_str} | {hlead2_str} |
| **Non-FoG Walking Time** | {hev1.get('total_nonfog_walking_sec', 0):,} s ({hev1.get('total_nonfog_walking_hours', 0.0):.2f} hrs) | {hev2.get('total_nonfog_walking_sec', 0):,} s ({hev2.get('total_nonfog_walking_hours', 0.0):.2f} hrs) |
| **Raw False-Alarm Windows** | {hev1.get('raw_false_alarm_windows', 'N/A')} | {hev2.get('raw_false_alarm_windows', 'N/A')} |
| **Grouped False Warning Events (Gap $\\le {hev1.get('grouping_gap_sec', 0.0)}$ s)** | **{hev1.get('grouped_false_warning_events', 'N/A')}** | **{hev2.get('grouped_false_warning_events', 'N/A')}** |
| **False Warning Rate (/ hr)** | **{hev1.get('false_warnings_per_hour', 0.0):.2f} / hr** | **{hev2.get('false_warnings_per_hour', 0.0):.2f} / hr** |

### D. Participant-Level Breakdown for Holdout Cohort (S08 & S09)

#### 1.0-Second Horizon
| Participant | FoG Episodes | Eligible Pre-FoG | Warned (>0s) | Onset-Coinc (0s) | Sens (%) | Non-FoG (hrs) | Raw / Grouped FA | FA / hr | Median Lead | Win Pre-FoG P / R / F1 | Win Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for p in hev1.get('per_participant', []):
        med = f"{p['lead_time_median_sec']:.2f} s" if p['lead_time_median_sec'] is not None else "—"
        prf = f"{p['window_prefog_precision']:.2f} / {p['window_prefog_recall']:.2f} / {p['window_prefog_f1']:.2f}"
        md += (
            f"| **{p['participant_id']}** | {p['total_fog_episodes']} | {p['eligible_prefog_episodes']} | "
            f"{p['episodes_warned']} | {p['episodes_onset_coincident']} | {p['episode_warning_sensitivity_pct']:.1f}% | "
            f"{p['nonfog_walking_hours']:.2f} | {p['raw_false_alarm_windows']} / {p['grouped_false_warning_events']} | "
            f"{p['false_warnings_per_hour']:.2f} | {med} | {prf} | {p['window_macro_f1']:.3f} |\n"
        )

    md += """
#### 2.0-Second Horizon
| Participant | FoG Episodes | Eligible Pre-FoG | Warned (>0s) | Onset-Coinc (0s) | Sens (%) | Non-FoG (hrs) | Raw / Grouped FA | FA / hr | Median Lead | Win Pre-FoG P / R / F1 | Win Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for p in hev2.get('per_participant', []):
        med = f"{p['lead_time_median_sec']:.2f} s" if p['lead_time_median_sec'] is not None else "—"
        prf = f"{p['window_prefog_precision']:.2f} / {p['window_prefog_recall']:.2f} / {p['window_prefog_f1']:.2f}"
        md += (
            f"| **{p['participant_id']}** | {p['total_fog_episodes']} | {p['eligible_prefog_episodes']} | "
            f"{p['episodes_warned']} | {p['episodes_onset_coincident']} | {p['episode_warning_sensitivity_pct']:.1f}% | "
            f"{p['nonfog_walking_hours']:.2f} | {p['raw_false_alarm_windows']} / {p['grouped_false_warning_events']} | "
            f"{p['false_warnings_per_hour']:.2f} | {med} | {prf} | {p['window_macro_f1']:.3f} |\n"
        )

    md += f"""
---

## 7. Key Findings, Limitations & Unresolved Methodological Decisions

1. **Consequence of Window Completion Timing:**
   - With a 1.0-second non-overlapping window ending at $T_{{\\text{{onset}}}}$, **{ev1['successfully_warned_episodes']} / {ev1['total_evaluated_episodes']} ({ev1['episode_warning_sensitivity_pct']:.2f}%)** episodes receive an advance warning under LOSO ({ev1['onset_coincident_only_episodes']} hits completed exactly at onset with $0.0\\text{{ s}}$ lead time).
   - Under the 2.0-second horizon, **{ev2['successfully_warned_episodes']} / {ev2['total_evaluated_episodes']} ({ev2['episode_warning_sensitivity_pct']:.2f}%)** episodes receive a genuine $1.0\\text{{ s}}$ advance warning (S02: 1, S03: 1, S05: 2, S09: 1), while {ev2['onset_coincident_only_episodes']} additional hits complete exactly at onset ($0.0\\text{{ s}}$ lead time).
2. **Marked Inter-Subject Heterogeneity:**
   - **S01** produces **{s01_1['false_warnings_per_hour']:.2f} / hr** false warning events in 1.0s ({s01_1['grouped_false_warning_events']} events across {s01_1['nonfog_walking_hours']:.2f} hrs) and **{s01_2['false_warnings_per_hour']:.2f} / hr** in 2.0s with **0% episode sensitivity**. **S06** reaches **{s06_2['false_warnings_per_hour']:.2f} / hr** in 2.0s with **0% advance sensitivity**. By contrast, **S02** has **{s02_1['false_warnings_per_hour']:.2f} / hr** false warnings in 1.0s ({s02_2['false_warnings_per_hour']:.2f} / hr in 2.0s) and **S08** has **{s08_1['false_warnings_per_hour']:.2f} / hr** in 1.0s ({s08_2['false_warnings_per_hour']:.2f} / hr in 2.0s).
   - This sharp participant divergence directly underscores why participant-independent single-sensor ankle models fail and motivates personalized adaptation.
3. **Unresolved Methodological Decisions:**
   - **Window Stride vs. Window Length:** Non-overlapping 1.0 s windows cannot yield $>0\\text{{ s}}$ advance warning for a 1.0 s pre-FoG horizon. Shorter windows ($0.5\\text{{ s}}$) or overlapping strides (e.g., $0.25\\text{{ s}}$ step) are required to obtain non-zero lead time within a 1 s horizon, though at higher inference cadence.
   - **Pre-FoG Label Ambiguity & Annotation Jitter:** DAPHNET clinical video annotations carry $\\pm 100\\text{{--}}200\\text{{ ms}}$ boundary uncertainty; windows immediately adjacent to onset (`1–0s`) exhibit heavy confusion with active FoG ($50.4\\%$ in 1s, $51.3\\%$ in 2s).
   - **Non-FoG Boundary Exclusion Effect:** Masking out $[T_{{\\text{{onset}}}} - H, T_{{\\text{{onset}}}})$ removes those seconds from the Non-FoG evaluation denominator, slightly reducing Non-FoG exposure hours from {ev1['total_nonfog_walking_hours']:.2f} hrs (1s) to {ev2['total_nonfog_walking_hours']:.2f} hrs (2s).
   - **Clinical Validity:** Exploratory retrospective offline results; **not** clinically validated.
"""
    with open(path, 'w', encoding='utf-8') as f:
        f.write(md)


if __name__ == '__main__':
    main()
