"""
Gait Guard AI — Experiment 3: Participant-Specific Personalization on DAPHNET
=============================================================================
Compares a Global Random Forest model (B0) against participant-personalized
Random Forest models (B1, B2, B3) trained on other participants plus a limited
chronological calibration prefix of the target participant.

Fixed Experiment 2 Configuration:
  - Dataset: DAPHNET (64 Hz), Left shank accelerometer channels [1, 2, 3]
  - Participants: 8 manifestors (S01, S02, S03, S05, S06, S07, S08, S09); S04 & S10 excluded
  - Window: 0.5 s (32 samples), Stride: 0.25 s (16 samples)
  - Horizons: 1.0 s (64 samples), 2.0 s (128 samples), 3.0 s (192 samples)
  - Features: 18 statistical time-domain features
  - Classifier: RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                       random_state=42, min_samples_leaf=2, n_jobs=-1)

Split Protocol (Purged Chronological Episode-Anchored Block Split):
  - Runs per participant are ordered chronologically (R01, R02, R03).
  - Windows are extracted strictly per individual recording file (never crossing file boundaries).
  - Eligible FoG episodes for each horizon are ordered by cumulative sample position.
  - The 50%-usable-episode boundary defines the end of the calibration prefix (`test_cutoff_sample`).
  - A 5.0-second (320-sample) purge gap separates calibration from the held-out test suffix.
  - Nested budgets evaluated on the EXACT SAME held-out test suffix:
      B0: 0 target calibration episodes (Global)
      B1: First 3 usable calibration episodes
      B2: First 5 usable calibration episodes
      B3: First 50% of usable calibration episodes
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from research.experiments.exp2_highres import prefog_exp2_highres as exp2
from research.experiments.run_manager import resolve_run_dir, start_run, write_run_manifest
from research.experiments.shared.paths import get_repo_root

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = get_repo_root(Path(__file__))
PROTOTYPE_DIR = REPOSITORY_ROOT / "prototype"

RUNS_DIR = EXPERIMENT_DIR / "runs"


def resolve_output_dir(run_id: Optional[str] = None, *, create: bool = False) -> Path:
    """Return a collision-safe isolated run directory under ``RUNS_DIR``."""
    return resolve_run_dir(EXPERIMENT_DIR, run_id=run_id, create=create)

PURGE_SEC = 5.0
PURGE_SAMPLES = int(PURGE_SEC * exp2.SAMPLING_RATE)  # 320 samples

BUDGETS = [
    ("B0", 0, "Global (0 target eps)"),
    ("B1", 3, "First 3 usable eps"),
    ("B2", 5, "First 5 usable eps"),
    ("B3", "50%", "First 50% usable eps"),
]


def build_subject_chronology(
    subj: str,
    file_records: List[Dict],
    horizon_sec: float,
) -> Dict:
    """
    Orders a participant's recording files chronologically (R01, R02, R03) and
    maps eligible FoG episodes to cumulative sample coordinates without
    ever merging raw signal across recording boundaries.
    """
    recs = sorted([r for r in file_records if r['subject'] == subj], key=lambda x: x['run'])
    offset = 0
    rec_offsets = {}
    all_episodes = []
    valid_key = f"valid_{int(horizon_sec)}s"

    for r in recs:
        rec_offsets[r['file_name']] = offset
        for ep in r['episodes']:
            all_episodes.append({
                'episode_id': ep['episode_id'],
                'recording_file': r['file_name'],
                'run': r['run'],
                'local_start': int(ep['start_sample']),
                'local_end': int(ep['end_sample']),
                'cum_start': offset + int(ep['start_sample']),
                'cum_end': offset + int(ep['end_sample']),
                'valid': bool(ep[valid_key]),
            })
        offset += int(r['total_samples'])

    valid_eps = sorted([ep for ep in all_episodes if ep['valid']], key=lambda x: x['cum_start'])
    n_valid = len(valid_eps)
    n_cal_50 = n_valid // 2

    if n_cal_50 == 0 or n_valid - n_cal_50 == 0:
        test_cutoff_sample = None
        purge_end_sample = None
    else:
        test_cutoff_sample = int(valid_eps[n_cal_50 - 1]['cum_end'])
        purge_end_sample = test_cutoff_sample + PURGE_SAMPLES

    return {
        'subject': subj,
        'horizon_sec': horizon_sec,
        'rec_offsets': rec_offsets,
        'total_samples': offset,
        'valid_episodes': valid_eps,
        'n_valid_episodes': n_valid,
        'n_cal_50': n_cal_50,
        'test_cutoff_sample': test_cutoff_sample,
        'purge_end_sample': purge_end_sample,
    }


def partition_target_windows(
    subj_meta: List[Dict],
    chronology: Dict,
    horizon_sec: float,
    budget_spec,
) -> Tuple[List[int], List[int], Dict]:
    """
    Given the window metadata list for the target participant (aligned with X, y),
    returns (cal_indices, test_indices, budget_info) enforcing strict purge boundaries:
      - Test indices: ALWAYS strictly >= purge_end_sample (and Pre-FoG onset - H >= purge_end_sample).
        Identical across B0, B1, B2, B3.
      - Cal indices: strictly <= cal_cutoff_sample (where cal_cutoff_sample <= test_cutoff_sample).
    """
    H = int(horizon_sec * exp2.SAMPLING_RATE)
    rec_offsets = chronology['rec_offsets']
    valid_eps = chronology['valid_episodes']
    n_cal_50 = chronology['n_cal_50']
    test_cutoff = chronology['test_cutoff_sample']
    purge_end = chronology['purge_end_sample']

    if test_cutoff is None or purge_end is None:
        return [], [], {'available': False, 'reason': 'Insufficient valid episodes for 50% split'}

    # Determine calibration cutoff for this budget
    if budget_spec == 0:
        n_cal_eps = 0
        cal_cutoff = -1
    elif budget_spec == "50%":
        n_cal_eps = n_cal_50
        cal_cutoff = test_cutoff
    else:
        n_cal_eps = int(budget_spec)
        if n_cal_eps > n_cal_50:
            return [], [], {
                'available': False,
                'reason': f'Requested {n_cal_eps} cal episodes exceeds 50% prefix ({n_cal_50})'
            }
        cal_cutoff = int(valid_eps[n_cal_eps - 1]['cum_end'])

    cal_indices = []
    test_indices = []

    for idx, m in enumerate(subj_meta):
        offset = rec_offsets[m['recording_file']]
        cum_ws = offset + int(m['window_start_sample'])
        cum_we = offset + int(m['window_end_sample'])

        # 1. Calibration assignment (strictly <= cal_cutoff)
        if n_cal_eps > 0 and cum_we <= cal_cutoff:
            cal_indices.append(idx)

        # 2. Test assignment (strictly >= purge_end, including pre-onset zone)
        if cum_ws >= purge_end:
            if int(m['actual_class']) == 1:
                cum_onset = offset + int(m['fog_onset_sample'])
                if (cum_onset - H) < purge_end:
                    continue
            test_indices.append(idx)

    cal_duration_sec = (cal_cutoff / exp2.SAMPLING_RATE) if cal_cutoff > 0 else 0.0
    return cal_indices, test_indices, {
        'available': True,
        'cal_episodes_target': n_cal_eps,
        'cal_cutoff_sample': cal_cutoff,
        'cal_duration_sec': round(cal_duration_sec, 2),
        'cal_duration_min': round(cal_duration_sec / 60.0, 2),
        'cal_windows': len(cal_indices),
        'test_windows': len(test_indices),
        'test_cutoff_sample': test_cutoff,
        'purge_end_sample': purge_end,
    }


def make_rf_classifier() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        min_samples_leaf=2,
        n_jobs=-1,
    )


def run_experiment3(grouping_gap_sec: float = 0.0) -> Dict:
    exp3_cfg = {
        "purge_sec": PURGE_SEC,
        "purge_samples": PURGE_SAMPLES,
        "budgets": [b[0] for b in BUDGETS],
        "horizons_sec": exp2.HORIZONS_SEC,
        "grouping_gap_sec": grouping_gap_sec,
        "random_state": 42,
    }
    output_dir = start_run(
        EXPERIMENT_DIR,
        experiment_id="Exp3_Personalization",
        config=exp3_cfg,
        entrypoint="research.experiments.exp3_personalization.prefog_exp3_personalization",
        inputs={"daphnet_dataset": exp2.DATA_DIR},
    )
    report_dir = output_dir / "reports"
    report_dir.mkdir(exist_ok=False)
    print("=" * 80)
    print("GAIT GUARD AI — EXPERIMENT 3: PARTICIPANT-SPECIFIC PERSONALIZATION")
    print("Configuration: 0.5s window (32 smp), 0.25s stride (16 smp), RF (100 trees)")
    print(f"Purge gap: {PURGE_SEC} s ({PURGE_SAMPLES} samples)")
    print(f"Budgets: {[b[0] for b in BUDGETS]}")
    print("=" * 80)

    file_records, subject_summary = exp2.audit_recordings()
    manifestors = sorted([s for s, info in subject_summary.items() if info['fog_episodes'] > 0])
    non_manifestors = sorted([s for s, info in subject_summary.items() if info['fog_episodes'] == 0])

    print(f"Manifestors ({len(manifestors)}): {', '.join(manifestors)}")
    print(f"Excluded non-manifestors ({len(non_manifestors)}): {', '.join(non_manifestors)}")

    all_summary_rows = []
    pooled_summary = {}

    for h_sec in exp2.HORIZONS_SEC:
        h_tag = f"{int(h_sec)}s"
        print(f"\n{'=' * 80}\nHORIZON: {h_sec}s (H = {int(h_sec * exp2.SAMPLING_RATE)} samples)\n{'=' * 80}")

        X, y, subjects, meta_list, _ = exp2.extract_3class_windows(
            horizon_sec=h_sec,
            file_records=file_records,
            excluded_subjects=non_manifestors,
        )

        # Index windows by subject for fast, clean slicing
        subj_indices_map = {s: np.where(subjects == s)[0] for s in manifestors}
        budget_preds_dfs = {b[0]: [] for b in BUDGETS}

        for subj in manifestors:
            chronology = build_subject_chronology(subj, file_records, h_sec)
            other_mask = (subjects != subj)
            X_other, y_other = X[other_mask], y[other_mask]

            s_global_idx = subj_indices_map[subj]
            s_meta = [meta_list[i] for i in s_global_idx]
            X_subj, y_subj = X[s_global_idx], y[s_global_idx]

            # Verify identical test set across budgets
            ref_test_indices = None

            for b_code, b_spec, b_desc in BUDGETS:
                cal_local_idx, test_local_idx, b_info = partition_target_windows(
                    s_meta, chronology, h_sec, b_spec
                )

                if not b_info['available']:
                    print(f"  [{subj} | {h_tag} | {b_code}] UNAVAILABLE: {b_info['reason']}")
                    all_summary_rows.append({
                        'horizon_sec': h_sec,
                        'participant_id': subj,
                        'budget': b_code,
                        'budget_desc': b_desc,
                        'available': False,
                        'unavailable_reason': b_info['reason'],
                    })
                    continue

                if ref_test_indices is None:
                    ref_test_indices = test_local_idx
                else:
                    assert test_local_idx == ref_test_indices, (
                        f"Test set mismatch for {subj} {h_tag} {b_code}"
                    )

                # Build training set: Other participants + Target calibration prefix ONLY
                if len(cal_local_idx) > 0:
                    X_tr = np.vstack([X_other, X_subj[cal_local_idx]])
                    y_tr = np.concatenate([y_other, y_subj[cal_local_idx]])
                else:
                    X_tr, y_tr = X_other, y_other

                X_te = X_subj[test_local_idx]
                y_te = y_subj[test_local_idx]
                te_meta = [s_meta[i] for i in test_local_idx]

                clf = make_rf_classifier()
                clf.fit(X_tr, y_tr)
                preds = clf.predict(X_te)
                probs = clf.predict_proba(X_te)

                probs_3 = np.zeros((len(y_te), 3), dtype=float)
                for c_idx, cls in enumerate(clf.classes_):
                    probs_3[:, cls] = probs[:, c_idx]

                df_te = pd.DataFrame(te_meta)
                df_te['predicted_class'] = preds
                df_te['predicted_class_name'] = [exp2.CLASS_NAMES[p] for p in preds]
                df_te['prob_nonfog'] = np.round(probs_3[:, 0], 4)
                df_te['prob_prefog'] = np.round(probs_3[:, 1], 4)
                df_te['prob_fog'] = np.round(probs_3[:, 2], 4)
                df_te['budget'] = b_code
                df_te['horizon_sec'] = h_sec
                budget_preds_dfs[b_code].append(df_te)

                # Event evaluation strictly on this participant's held-out test suffix
                ev = exp2.evaluate_events(
                    df_te,
                    horizon_sec=h_sec,
                    grouping_gap_sec=grouping_gap_sec,
                    subject_audit=subject_summary,
                )

                # Count actual calibration Pre-FoG / Non-FoG / FoG windows
                cal_y = y_subj[cal_local_idx] if len(cal_local_idx) > 0 else np.array([], dtype=int)
                cal_pf_wins = int(np.sum(cal_y == 1))
                cal_fog_wins = int(np.sum(cal_y == 2))
                cal_nf_wins = int(np.sum(cal_y == 0))

                row = {
                    'horizon_sec': h_sec,
                    'participant_id': subj,
                    'budget': b_code,
                    'budget_desc': b_desc,
                    'available': True,
                    'cal_episodes': b_info['cal_episodes_target'],
                    'cal_duration_min': b_info['cal_duration_min'],
                    'cal_windows_total': b_info['cal_windows'],
                    'cal_windows_nonfog': cal_nf_wins,
                    'cal_windows_prefog': cal_pf_wins,
                    'cal_windows_fog': cal_fog_wins,
                    'eligible_test_episodes': ev['total_evaluated_episodes'],
                    'warned_episodes': ev['successfully_warned_episodes'],
                    'onset_coincident_episodes': ev['onset_coincident_only_episodes'],
                    'missed_episodes': ev['missed_episodes'],
                    'episode_sensitivity_pct': ev['episode_warning_sensitivity_pct'],
                    'lead_time_mean_sec': ev['lead_time_mean_sec'],
                    'lead_time_median_sec': ev['lead_time_median_sec'],
                    'grouped_false_warnings': ev['grouped_false_warning_events'],
                    'nonfog_test_exposure_hours': ev['total_nonfog_walking_hours'],
                    'false_warnings_per_hour': ev['false_warnings_per_hour'],
                }
                all_summary_rows.append(row)

                print(
                    f"  {subj} | {b_code} (Cal:{b_info['cal_episodes_target']:2d}ep/{b_info['cal_windows']:4d}w) -> "
                    f"Test: {ev['successfully_warned_episodes']:2d}/{ev['total_evaluated_episodes']:2d} "
                    f"({ev['episode_warning_sensitivity_pct']:5.1f}%) | "
                    f"MedLead: {str(ev['lead_time_median_sec']):>4s}s | "
                    f"FA: {ev['grouped_false_warning_events']:3d} ({ev['false_warnings_per_hour']:6.2f}/hr)"
                )

        # Save per-horizon prediction CSVs and compute pooled metrics per budget
        pooled_summary[h_tag] = {}
        for b_code, _, b_desc in BUDGETS:
            if budget_preds_dfs[b_code]:
                df_all_b = pd.concat(budget_preds_dfs[b_code], ignore_index=True)
                df_all_b.to_csv(output_dir / f"predictions_{h_tag}_{b_code}.csv", index=False)
                ev_pool = exp2.evaluate_events(
                    df_all_b,
                    horizon_sec=h_sec,
                    grouping_gap_sec=grouping_gap_sec,
                    subject_audit=subject_summary,
                )
                pooled_summary[h_tag][b_code] = {k: v for k, v in ev_pool.items() if not k.startswith('_')}
                print(
                    f"  >> POOLED [{h_tag} | {b_code}]: "
                    f"{ev_pool['successfully_warned_episodes']}/{ev_pool['total_evaluated_episodes']} "
                    f"({ev_pool['episode_warning_sensitivity_pct']:.2f}%) | "
                    f"MedLead={ev_pool['lead_time_median_sec']}s, MeanLead={ev_pool['lead_time_mean_sec']}s | "
                    f"FA={ev_pool['grouped_false_warning_events']} ({ev_pool['false_warnings_per_hour']:.2f}/hr) "
                    f"over {ev_pool['total_nonfog_walking_hours']:.4f}h"
                )

    df_summary = pd.DataFrame(all_summary_rows)
    df_summary.to_csv(output_dir / "exp3_participant_budget_summary.csv", index=False)

    with open(output_dir / "metrics_summary.json", "w", encoding="utf-8") as jf:
        json.dump({
            'metadata': {
                'experiment': 'Experiment 3: Participant-Specific Personalization',
                'purge_sec': PURGE_SEC,
                'purge_samples': PURGE_SAMPLES,
                'manifestors': manifestors,
                'excluded_non_manifestors': non_manifestors,
                'window_len_samples': exp2.WINDOW_LEN,
                'window_stride_samples': exp2.WINDOW_STRIDE,
                'sampling_rate_hz': exp2.SAMPLING_RATE,
            },
            'pooled': pooled_summary,
            'per_participant': all_summary_rows,
        }, jf, indent=2)

    generate_results_markdown(report_dir / "experiment3_results.md", pooled_summary, df_summary)
    saved_outputs = sorted(
        p for p in output_dir.rglob("*")
        if p.is_file() and p.name not in {"manifest.json", "run_metadata.json", "config_snapshot.json"}
    )
    write_run_manifest(
        output_dir,
        experiment_id="Exp3_Personalization",
        config=exp3_cfg,
        inputs={"daphnet_dataset": exp2.DATA_DIR},
        outputs=saved_outputs,
        stages=["audit_recordings", "chronology_partition", "calibration_and_eval", "report_generation"],
        status="completed",
        entrypoint="research.experiments.exp3_personalization.prefog_exp3_personalization",
    )
    print(f"\nSaved all Experiment 3 outputs to: {output_dir}")
    print(f"Saved Experiment 3 report to: {report_dir / 'experiment3_results.md'}")
    return pooled_summary


def generate_results_markdown(report_path: Path, pooled: Dict, df_summary: pd.DataFrame):
    lines = [
        "# Gait Guard AI — Experiment 3 Results: Participant-Specific Personalization on DAPHNET",
        "",
        "## 1. Experiment Overview & Protocol",
        "- **Objective**: Evaluate whether adding limited chronological target-participant calibration data (Budgets B1, B2, B3) improves early FoG prediction over the Global baseline (B0) on the **exact same held-out target-participant test suffix**.",
        "- **Fixed Model & Features**: Left shank accelerometer `[1, 2, 3]`, 64 Hz, 0.5 s window (32 samples), 0.25 s stride (16 samples), 18 statistical features, Random Forest (`n_estimators=100, class_weight='balanced', random_state=42, min_samples_leaf=2`).",
        "- **Purged Chronological Split**: Per participant and horizon, eligible FoG episodes are ordered chronologically; the 50%-usable-episode boundary ends the calibration prefix, followed by a **5.0 s (320-sample) purge gap** before the held-out test suffix.",
        "- **Retrospective Label Caveat**: DAPHNET Pre-FoG labels are retrospectively derived from video-annotated FoG onset ($\\pm 100\\text{–}200\\text{ ms}$ jitter), not independently clinically annotated.",
        "",
        "---",
        "",
        "## 2. Pooled Results Across Budgets (B0–B3)",
        "",
        "| Horizon | Budget | Calibration | Eligible Test Eps | Advance Warned | Sensitivity (%) | Median Lead (s) | Mean Lead (s) | Test Exposure (h) | Grouped FA | FA / hour |",
        "| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    budget_labels = {
        "B0": "0 target eps (Global)",
        "B1": "First 3 usable eps",
        "B2": "First 5 usable eps",
        "B3": "First 50% usable eps",
    }

    for h_tag in ["1s", "2s", "3s"]:
        for b_code in ["B0", "B1", "B2", "B3"]:
            p = pooled.get(h_tag, {}).get(b_code)
            if not p:
                continue
            med_l = f"{p['lead_time_median_sec']:.2f}" if p['lead_time_median_sec'] is not None else "N/A"
            mean_l = f"{p['lead_time_mean_sec']:.2f}" if p['lead_time_mean_sec'] is not None else "N/A"
            lines.append(
                f"| **{h_tag}** | **{b_code}** | {budget_labels[b_code]} | "
                f"{p['total_evaluated_episodes']} | **{p['successfully_warned_episodes']}** | "
                f"**{p['episode_warning_sensitivity_pct']:.2f}%** | {med_l} | {mean_l} | "
                f"{p['total_nonfog_walking_hours']:.4f} | {p['grouped_false_warning_events']} | "
                f"**{p['false_warnings_per_hour']:.2f}** |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Participant-Level Breakdown (3.0 s Horizon: B0 vs. B1 vs. B2 vs. B3)",
        "",
        "| Participant | Budget | Cal Eps (Win) | Test Eps | Warned | Coinc (0s) | Sens (%) | Med Lead (s) | Test Exp (h) | Grouped FA | FA / hour |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    df_3s = df_summary[df_summary['horizon_sec'] == 3.0]
    for _, r in df_3s.iterrows():
        if not r.get('available', True):
            continue
        med_l = f"{r['lead_time_median_sec']:.2f}" if pd.notna(r['lead_time_median_sec']) else "N/A"
        lines.append(
            f"| **{r['participant_id']}** | {r['budget']} | {int(r['cal_episodes'])} ({int(r['cal_windows_total'])}) | "
            f"{int(r['eligible_test_episodes'])} | {int(r['warned_episodes'])} | {int(r['onset_coincident_episodes'])} | "
            f"{r['episode_sensitivity_pct']:.1f}% | {med_l} | {r['nonfog_test_exposure_hours']:.4f} | "
            f"{int(r['grouped_false_warnings'])} | {r['false_warnings_per_hour']:.2f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Participant-Level Breakdown (2.0 s Horizon: B0 vs. B1 vs. B2 vs. B3)",
        "",
        "| Participant | Budget | Cal Eps (Win) | Test Eps | Warned | Coinc (0s) | Sens (%) | Med Lead (s) | Test Exp (h) | Grouped FA | FA / hour |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    df_2s = df_summary[df_summary['horizon_sec'] == 2.0]
    for _, r in df_2s.iterrows():
        if not r.get('available', True):
            continue
        med_l = f"{r['lead_time_median_sec']:.2f}" if pd.notna(r['lead_time_median_sec']) else "N/A"
        lines.append(
            f"| **{r['participant_id']}** | {r['budget']} | {int(r['cal_episodes'])} ({int(r['cal_windows_total'])}) | "
            f"{int(r['eligible_test_episodes'])} | {int(r['warned_episodes'])} | {int(r['onset_coincident_episodes'])} | "
            f"{r['episode_sensitivity_pct']:.1f}% | {med_l} | {r['nonfog_test_exposure_hours']:.4f} | "
            f"{int(r['grouped_false_warnings'])} | {r['false_warnings_per_hour']:.2f} |"
        )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    run_experiment3()
