"""
Unit Tests for Experiment 3: Participant-Specific Personalization
=================================================================
Covers all 15 mandatory methodological & leakage-prevention test scenarios:
  1. Chronological episode ordering across runs.
  2. Correct 50% episode boundary.
  3. Purge gap enforcement (5.0s / 320 samples).
  4. No overlapping raw samples across calibration/test.
  5. No overlapping windows across calibration/test.
  6. No label support (pre-onset horizon) crossing the boundary.
  7. B0 contains no target calibration samples.
  8. B1 uses exactly three eligible calibration episodes.
  9. B2 uses exactly five eligible calibration episodes.
  10. B3 uses the specified 50% chronological calibration portion.
  11. Identical test sets across budgets B0, B1, B2, B3.
  12. Target test samples never enter model fitting.
  13. False-warning exposure uses interval union.
  14. Warning lead uses window completion time.
  15. Episode warnings are counted at most once.
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

_EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent.parent / "research" / "experiments"
for _p in (str(_EXPERIMENTS_DIR), str(_EXPERIMENTS_DIR / "exp2_highres"), str(_EXPERIMENTS_DIR / "exp3_personalization")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import prefog_exp2_highres as exp2
import prefog_exp3_personalization as exp3


def _make_synthetic_file_records():
    """Creates synthetic 2-run records for S01 with 10 valid episodes (4 in R01, 6 in R02)."""
    # R01: 20,000 samples. Episodes at 1000..1200, 3000..3200, 5000..5200, 7000..7200
    # R02: 20,000 samples. Episodes at 1000..1200, 3000..3200, 5000..5200, 7000..7200, 9000..9200, 11000..11200
    r1_eps = [
        {'episode_id': f'S01R01_EP{i+1:03d}', 'start_sample': 1000 + i * 2000, 'end_sample': 1200 + i * 2000,
         'valid_1s': True, 'valid_2s': True, 'valid_3s': True}
        for i in range(4)
    ]
    r2_eps = [
        {'episode_id': f'S01R02_EP{i+1:03d}', 'start_sample': 1000 + i * 2000, 'end_sample': 1200 + i * 2000,
         'valid_1s': True, 'valid_2s': True, 'valid_3s': True}
        for i in range(6)
    ]
    return [
        {'subject': 'S01', 'run': 'R01', 'file_name': 'S01R01.txt', 'total_samples': 20000, 'episodes': r1_eps},
        {'subject': 'S01', 'run': 'R02', 'file_name': 'S01R02.txt', 'total_samples': 20000, 'episodes': r2_eps},
    ]


def _make_synthetic_subj_meta(file_records, horizon_sec=3.0):
    """Generates window metadata aligned with synthetic file records."""
    H = int(horizon_sec * 64)
    meta = []
    for rec in file_records:
        fname = rec['file_name']
        eps = rec['episodes']
        # Pre-FoG windows for each episode
        for ep in eps:
            s = ep['start_sample']
            for ws in range(s - H, s - 32 + 1, 16):
                meta.append({
                    'participant_id': 'S01',
                    'recording_file': fname,
                    'fog_episode_id': ep['episode_id'],
                    'window_start_sample': ws,
                    'window_end_sample': ws + 32,
                    'fog_onset_sample': s,
                    'actual_class': 1,
                })
        # Non-FoG windows sampled every 16 samples in safe regions (0..500, and between episodes)
        for ws in range(0, 500, 16):
            meta.append({
                'participant_id': 'S01',
                'recording_file': fname,
                'fog_episode_id': '',
                'window_start_sample': ws,
                'window_end_sample': ws + 32,
                'fog_onset_sample': np.nan,
                'actual_class': 0,
            })
        # Add Non-FoG windows near boundary in R02 around episode 1 (1000..1200) and purge zone (1200..1520)
        if fname == 'S01R02.txt':
            for ws in range(1184, 1600, 16):
                meta.append({
                    'participant_id': 'S01',
                    'recording_file': fname,
                    'fog_episode_id': '',
                    'window_start_sample': ws,
                    'window_end_sample': ws + 32,
                    'fog_onset_sample': np.nan,
                    'actual_class': 0,
                })
    return meta


class TestExperiment3Personalization(unittest.TestCase):

    def setUp(self):
        self.recs = _make_synthetic_file_records()
        self.chron = exp3.build_subject_chronology('S01', self.recs, horizon_sec=3.0)
        self.meta = _make_synthetic_subj_meta(self.recs, horizon_sec=3.0)

    def test_01_chronological_episode_ordering(self):
        """1. Episodes are ordered chronologically across R01 and R02."""
        cum_starts = [ep['cum_start'] for ep in self.chron['valid_episodes']]
        self.assertEqual(cum_starts, sorted(cum_starts))
        self.assertEqual(self.chron['valid_episodes'][0]['episode_id'], 'S01R01_EP001')
        self.assertEqual(self.chron['valid_episodes'][4]['episode_id'], 'S01R02_EP001')

    def test_02_correct_50_percent_episode_boundary(self):
        """2. 50% boundary picks the 5th episode (index 4) out of 10 valid episodes."""
        self.assertEqual(self.chron['n_valid_episodes'], 10)
        self.assertEqual(self.chron['n_cal_50'], 5)
        # 5th episode is S01R02_EP001: local_end=1200 + offset=20000 -> 21200
        self.assertEqual(self.chron['test_cutoff_sample'], 21200)

    def test_03_purge_gap_enforcement(self):
        """3. Purge gap is strictly 5.0s (320 samples) after test_cutoff_sample."""
        self.assertEqual(self.chron['purge_end_sample'], 21200 + 320)

    def test_04_no_overlapping_raw_samples_across_cal_test(self):
        """4. Max calibration sample end < min test sample start by at least 320 samples."""
        cal_idx, test_idx, _ = exp3.partition_target_windows(self.meta, self.chron, 3.0, "50%")
        offsets = self.chron['rec_offsets']
        max_cal_end = max(offsets[self.meta[i]['recording_file']] + self.meta[i]['window_end_sample'] for i in cal_idx)
        min_test_start = min(offsets[self.meta[i]['recording_file']] + self.meta[i]['window_start_sample'] for i in test_idx)
        self.assertLessEqual(max_cal_end, self.chron['test_cutoff_sample'])
        self.assertGreaterEqual(min_test_start, self.chron['purge_end_sample'])
        self.assertGreaterEqual(min_test_start - max_cal_end, exp3.PURGE_SAMPLES)

    def test_05_no_overlapping_windows_across_cal_test(self):
        """5. Calibration and test window index sets are strictly disjoint."""
        for b_spec in [0, 3, 5, "50%"]:
            cal_idx, test_idx, _ = exp3.partition_target_windows(self.meta, self.chron, 3.0, b_spec)
            self.assertEqual(set(cal_idx).intersection(set(test_idx)), set())

    def test_06_no_label_support_crossing_boundary(self):
        """6. Pre-FoG episode whose [onset - H, onset) zone overlaps purge gap is excluded from test."""
        # Add an episode whose onset is at local 1500 in R02 (cum 21500).
        # With H=192, onset - H = 21308 < purge_end (21520), even if a window [1488, 1520) has ws >= 21520? Wait: ws=1520 would be after onset.
        # Add window at local 1520? No, test onset at local 1600 (cum 21600): ws=1568 (cum 21568 >= 21520), but onset - 192 = 21408 < 21520!
        extra_meta = list(self.meta) + [{
            'participant_id': 'S01',
            'recording_file': 'S01R02.txt',
            'fog_episode_id': 'S01R02_BOUNDARY',
            'window_start_sample': 1568,
            'window_end_sample': 1600,
            'fog_onset_sample': 1600,
            'actual_class': 1,
        }]
        _, test_idx, _ = exp3.partition_target_windows(extra_meta, self.chron, 3.0, "50%")
        test_ep_ids = {extra_meta[i]['fog_episode_id'] for i in test_idx}
        self.assertNotIn('S01R02_BOUNDARY', test_ep_ids)

    def test_07_b0_contains_no_target_calibration_samples(self):
        """7. Budget B0 (0) returns empty calibration indices."""
        cal_idx, _, info = exp3.partition_target_windows(self.meta, self.chron, 3.0, 0)
        self.assertTrue(info['available'])
        self.assertEqual(len(cal_idx), 0)
        self.assertEqual(info['cal_episodes_target'], 0)

    def test_08_b1_uses_exactly_three_eligible_episodes(self):
        """8. Budget B1 uses exactly the first 3 usable calibration episodes."""
        cal_idx, _, info = exp3.partition_target_windows(self.meta, self.chron, 3.0, 3)
        self.assertTrue(info['available'])
        self.assertEqual(info['cal_episodes_target'], 3)
        cal_eps = {self.meta[i]['fog_episode_id'] for i in cal_idx if self.meta[i]['actual_class'] == 1}
        self.assertEqual(cal_eps, {'S01R01_EP001', 'S01R01_EP002', 'S01R01_EP003'})

    def test_09_b2_uses_exactly_five_eligible_episodes(self):
        """9. Budget B2 uses exactly the first 5 usable calibration episodes."""
        cal_idx, _, info = exp3.partition_target_windows(self.meta, self.chron, 3.0, 5)
        self.assertTrue(info['available'])
        self.assertEqual(info['cal_episodes_target'], 5)
        cal_eps = {self.meta[i]['fog_episode_id'] for i in cal_idx if self.meta[i]['actual_class'] == 1}
        self.assertEqual(len(cal_eps), 5)
        self.assertIn('S01R02_EP001', cal_eps)

    def test_10_b3_uses_50_percent_chronological_portion(self):
        """10. Budget B3 uses the 50% chronological calibration portion."""
        cal_idx_b2, _, _ = exp3.partition_target_windows(self.meta, self.chron, 3.0, 5)
        cal_idx_b3, _, info_b3 = exp3.partition_target_windows(self.meta, self.chron, 3.0, "50%")
        self.assertTrue(info_b3['available'])
        self.assertEqual(info_b3['cal_episodes_target'], 5)
        self.assertEqual(cal_idx_b2, cal_idx_b3)

    def test_11_identical_test_sets_across_budgets(self):
        """11. Test index sets are 100% identical across B0, B1, B2, and B3."""
        test_sets = []
        for b_spec in [0, 3, 5, "50%"]:
            _, test_idx, _ = exp3.partition_target_windows(self.meta, self.chron, 3.0, b_spec)
            test_sets.append(test_idx)
        for ts in test_sets[1:]:
            self.assertEqual(ts, test_sets[0])

    def test_12_target_test_samples_never_enter_model_fitting(self):
        """12. Calibration indices never include any index from test_idx."""
        for b_spec in [0, 3, 5, "50%"]:
            cal_idx, test_idx, _ = exp3.partition_target_windows(self.meta, self.chron, 3.0, b_spec)
            self.assertTrue(set(cal_idx).isdisjoint(set(test_idx)))

    def test_13_false_warning_exposure_uses_interval_union(self):
        """13. Overlapping Non-FoG windows use interval union rather than summing lengths."""
        df = pd.DataFrame([
            {'participant_id': 'S01', 'recording_file': 'S01R01.txt', 'window_start_sample': 0, 'window_end_sample': 32, 'actual_class': 0, 'predicted_class': 0},
            {'participant_id': 'S01', 'recording_file': 'S01R01.txt', 'window_start_sample': 16, 'window_end_sample': 48, 'actual_class': 0, 'predicted_class': 0},
        ])
        self.assertEqual(exp2.compute_nonfog_exposure_seconds(df), 0.75)

    def test_14_warning_lead_uses_window_completion_time(self):
        """14. Lead time is calculated from window completion (fog_onset - window_end)."""
        df = pd.DataFrame([
            {
                'participant_id': 'S01', 'recording_file': 'S01R02.txt', 'fog_episode_id': 'EP1',
                'window_start_sample': 592, 'window_end_sample': 624,
                'window_start_time_sec': 592 / 64.0, 'window_end_time_sec': 624 / 64.0,
                'fog_onset_sample': 640, 'fog_onset_time_sec': 640 / 64.0,
                'actual_class': 1, 'predicted_class': 1, 'prob_prefog': 0.8,
            },
            {
                'participant_id': 'S01', 'recording_file': 'S01R02.txt', 'fog_episode_id': 'EP2',
                'window_start_sample': 1568, 'window_end_sample': 1600,
                'window_start_time_sec': 1568 / 64.0, 'window_end_time_sec': 1600 / 64.0,
                'fog_onset_sample': 1600, 'fog_onset_time_sec': 1600 / 64.0,
                'actual_class': 1, 'predicted_class': 1, 'prob_prefog': 0.8,
            },
        ])
        res = exp2.evaluate_events(df, horizon_sec=1.0)
        self.assertEqual(res['successfully_warned_episodes'], 1)
        self.assertEqual(res['onset_coincident_only_episodes'], 1)
        self.assertEqual(res['lead_times_sec'], [0.25])

    def test_15_episode_warnings_counted_at_most_once(self):
        """15. Multiple positive windows for one episode count as a single warned episode."""
        df = pd.DataFrame([
            {
                'participant_id': 'S01', 'recording_file': 'S01R02.txt', 'fog_episode_id': 'EP1',
                'window_start_sample': 576, 'window_end_sample': 608,
                'window_start_time_sec': 576 / 64.0, 'window_end_time_sec': 608 / 64.0,
                'fog_onset_sample': 640, 'fog_onset_time_sec': 640 / 64.0,
                'actual_class': 1, 'predicted_class': 1, 'prob_prefog': 0.8,
            },
            {
                'participant_id': 'S01', 'recording_file': 'S01R02.txt', 'fog_episode_id': 'EP1',
                'window_start_sample': 592, 'window_end_sample': 624,
                'window_start_time_sec': 592 / 64.0, 'window_end_time_sec': 624 / 64.0,
                'fog_onset_sample': 640, 'fog_onset_time_sec': 640 / 64.0,
                'actual_class': 1, 'predicted_class': 1, 'prob_prefog': 0.9,
            },
        ])
        res = exp2.evaluate_events(df, horizon_sec=1.0)
        self.assertEqual(res['total_evaluated_episodes'], 1)
        self.assertEqual(res['successfully_warned_episodes'], 1)
        self.assertEqual(res['lead_times_sec'], [0.5])


if __name__ == "__main__":
    unittest.main()
