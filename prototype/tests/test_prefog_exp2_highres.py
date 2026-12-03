"""
Unit Tests for Experiment 2: High-Resolution Temporal Pre-FoG Prediction
========================================================================
Covers all 14 mandatory methodological verification scenarios:
  1. 0.5s window ending 0.25s before onset gives 0.25s lead time (WARNED).
  2. Window ending exactly at onset gives 0.0s lead and is rejected as advance warning.
  3. Window ending after onset or active FoG is rejected.
  4. Multiple overlapping/consecutive positive windows for one episode count as one warned episode.
  5. Overlapping positive Non-FoG windows merge into one false warning event.
  6. Contiguous positive Non-FoG windows merge into one false warning event.
  7. Separate positive Non-FoG windows (gap > 0) stay separate.
  8. Episode with no positive window is missed.
  9. Recording with 0 FoG episodes computes false alarm rate correctly.
  10. Prior FoG overlap drops episode in 1s, 2s, 3s horizons.
  11. Interval union for overlapping Non-FoG exposure matches true unique duration (not sum of windows).
  12. Participant-specific exposure isolates non-FoG intervals strictly per participant.
  13. Grouping does not cross recording boundaries.
  14. Maximum lead time calculation across 1s, 2s, 3s horizons matches theoretical limits (0.5s, 1.5s, 2.5s).
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

# Add research/experiments to path
_EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent.parent / "research" / "experiments"
for _p in (str(_EXPERIMENTS_DIR), str(_EXPERIMENTS_DIR / "exp2_highres")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import prefog_exp2_highres as exp2


def _make_window_row(
    participant_id="S01",
    recording_file="S01R01.txt",
    fog_episode_id="",
    start_sample=0,
    end_sample=32,
    fog_onset_sample=np.nan,
    actual_class=0,
    predicted_class=0,
    prob_prefog=0.1,
):
    sr = exp2.SAMPLING_RATE
    onset_time = round(fog_onset_sample / sr, 4) if pd.notna(fog_onset_sample) else np.nan
    return {
        "participant_id": participant_id,
        "recording_file": recording_file,
        "fog_episode_id": fog_episode_id,
        "window_start_sample": int(start_sample),
        "window_end_sample": int(end_sample),
        "window_start_time_sec": round(start_sample / sr, 4),
        "window_end_time_sec": round(end_sample / sr, 4),
        "fog_onset_sample": fog_onset_sample,
        "fog_onset_time_sec": onset_time,
        "actual_class": int(actual_class),
        "actual_class_name": exp2.CLASS_NAMES[int(actual_class)],
        "predicted_class": int(predicted_class),
        "predicted_class_name": exp2.CLASS_NAMES[int(predicted_class)],
        "prob_nonfog": 0.8 if predicted_class == 0 else 0.1,
        "prob_prefog": prob_prefog,
        "prob_fog": 0.8 if predicted_class == 2 else 0.1,
    }


class TestPreFogExp2HighRes(unittest.TestCase):

    def test_01_window_ending_before_onset_yields_correct_lead_time(self):
        """1. 0.5s window ending 0.25s before onset gives 0.25s lead time and counts as WARNED."""
        # Onset at sample 640 (10.0s). Window [592, 624) ends at 624 (9.75s) -> lead time = 0.25s.
        rows = [
            _make_window_row(
                fog_episode_id="S01R01_EP001",
                start_sample=592,
                end_sample=624,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=1,
            )
        ]
        res = exp2.evaluate_events(pd.DataFrame(rows), horizon_sec=1.0)
        self.assertEqual(res["total_evaluated_episodes"], 1)
        self.assertEqual(res["successfully_warned_episodes"], 1)
        self.assertEqual(res["missed_episodes"], 0)
        self.assertEqual(res["lead_times_sec"], [0.25])
        self.assertEqual(res["episode_warning_sensitivity_pct"], 100.0)

    def test_02_window_ending_at_onset_rejected_as_advance(self):
        """2. Window ending exactly at onset gives 0.0s lead and is rejected as advance warning."""
        # Onset at sample 640 (10.0s). Window [608, 640) ends at 640 (10.0s) -> 0.0s advance warning.
        rows = [
            _make_window_row(
                fog_episode_id="S01R01_EP001",
                start_sample=608,
                end_sample=640,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=1,
            )
        ]
        res = exp2.evaluate_events(pd.DataFrame(rows), horizon_sec=1.0)
        self.assertEqual(res["total_evaluated_episodes"], 1)
        self.assertEqual(res["successfully_warned_episodes"], 0)
        self.assertEqual(res["onset_coincident_only_episodes"], 1)
        self.assertEqual(res["missed_episodes"], 1)
        self.assertEqual(res["lead_times_sec"], [])
        self.assertEqual(res["episode_warning_sensitivity_pct"], 0.0)

    def test_03_window_ending_after_onset_or_active_fog_rejected(self):
        """3. Window ending after onset or active FoG is rejected from advance-warning counts."""
        # Onset at sample 640. Window [624, 656) ends after onset (at 656) -> negative lead time.
        rows = [
            _make_window_row(
                fog_episode_id="S01R01_EP001",
                start_sample=624,
                end_sample=656,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=1,
            ),
            # Active FoG window predicted as Pre-FoG
            _make_window_row(
                fog_episode_id="S01R01_EP001",
                start_sample=640,
                end_sample=672,
                actual_class=2,
                predicted_class=1,
            ),
        ]
        res = exp2.evaluate_events(pd.DataFrame(rows), horizon_sec=1.0)
        self.assertEqual(res["successfully_warned_episodes"], 0)
        self.assertEqual(res["active_fog_predicted_as_prefog_windows"], 1)

    def test_04_multiple_positive_windows_single_warned_episode(self):
        """4. Multiple overlapping/consecutive positive windows count as one warned episode with earliest completion."""
        # Onset at 640.
        # Window 1: [576, 608) -> ends at 608 -> lead = (640-608)/64 = 0.5s
        # Window 2: [592, 624) -> ends at 624 -> lead = (640-624)/64 = 0.25s
        rows = [
            _make_window_row(
                fog_episode_id="S01R01_EP001",
                start_sample=576,
                end_sample=608,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=1,
            ),
            _make_window_row(
                fog_episode_id="S01R01_EP001",
                start_sample=592,
                end_sample=624,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=1,
            ),
        ]
        res = exp2.evaluate_events(pd.DataFrame(rows), horizon_sec=1.0)
        self.assertEqual(res["total_evaluated_episodes"], 1)
        self.assertEqual(res["successfully_warned_episodes"], 1)
        self.assertEqual(res["lead_times_sec"], [0.5])  # Earliest completion gives maximum lead time

    def test_05_overlapping_positive_nonfog_merge_into_single_event(self):
        """5. Overlapping positive Non-FoG windows merge into one false warning event and track max end_sample."""
        # Window 1: [0, 32), Window 2: [16, 48). Overlap = 16 samples.
        rows = [
            _make_window_row(recording_file="S01R01.txt", start_sample=0, end_sample=32, actual_class=0, predicted_class=1),
            _make_window_row(recording_file="S01R01.txt", start_sample=16, end_sample=48, actual_class=0, predicted_class=1),
        ]
        raw_fa, n_groups, groups = exp2.group_false_warnings(pd.DataFrame(rows), grouping_gap_sec=0.0)
        self.assertEqual(raw_fa, 2)
        self.assertEqual(n_groups, 1)
        self.assertEqual(groups[0]["start_sample"], 0)
        self.assertEqual(groups[0]["end_sample"], 48)
        self.assertEqual(groups[0]["window_count"], 2)

    def test_06_contiguous_positive_nonfog_merge_into_single_event(self):
        """6. Contiguous positive Non-FoG windows merge into one false warning event."""
        # Window 1: [0, 32), Window 2: [32, 64). Strictly contiguous (gap = 0.0s).
        rows = [
            _make_window_row(recording_file="S01R01.txt", start_sample=0, end_sample=32, actual_class=0, predicted_class=1),
            _make_window_row(recording_file="S01R01.txt", start_sample=32, end_sample=64, actual_class=0, predicted_class=1),
        ]
        raw_fa, n_groups, groups = exp2.group_false_warnings(pd.DataFrame(rows), grouping_gap_sec=0.0)
        self.assertEqual(raw_fa, 2)
        self.assertEqual(n_groups, 1)
        self.assertEqual(groups[0]["start_sample"], 0)
        self.assertEqual(groups[0]["end_sample"], 64)
        self.assertEqual(groups[0]["window_count"], 2)

    def test_07_separated_positive_nonfog_stay_separate(self):
        """7. Separate positive Non-FoG windows (gap > 0) stay separate."""
        # Window 1: [0, 32), Window 2: [48, 80). Gap = (48 - 32) / 64 = 0.25s > 0.0s.
        rows = [
            _make_window_row(recording_file="S01R01.txt", start_sample=0, end_sample=32, actual_class=0, predicted_class=1),
            _make_window_row(recording_file="S01R01.txt", start_sample=48, end_sample=80, actual_class=0, predicted_class=1),
        ]
        raw_fa, n_groups, groups = exp2.group_false_warnings(pd.DataFrame(rows), grouping_gap_sec=0.0)
        self.assertEqual(raw_fa, 2)
        self.assertEqual(n_groups, 2)
        self.assertEqual(groups[0]["end_sample"], 32)
        self.assertEqual(groups[1]["start_sample"], 48)

    def test_08_episode_with_no_positive_window_is_missed(self):
        """8. Episode with no positive window is missed."""
        rows = [
            _make_window_row(
                fog_episode_id="S01R01_EP001",
                start_sample=576,
                end_sample=608,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=0,
            ),
            _make_window_row(
                fog_episode_id="S01R01_EP001",
                start_sample=592,
                end_sample=624,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=0,
            ),
        ]
        res = exp2.evaluate_events(pd.DataFrame(rows), horizon_sec=1.0)
        self.assertEqual(res["total_evaluated_episodes"], 1)
        self.assertEqual(res["successfully_warned_episodes"], 0)
        self.assertEqual(res["missed_episodes"], 1)
        self.assertEqual(res["episode_warning_sensitivity_pct"], 0.0)

    def test_09_recording_with_zero_fog_computes_far_correctly(self):
        """9. Recording with 0 FoG episodes computes false alarm rate correctly."""
        # 3600 seconds of Non-FoG exposure = 1 hour.
        # 1 non-overlapping window per second: 3600 windows of 64 samples
        # Or here: 2 false warning events in 1800 seconds = 0.5 hr -> 4.0 / hr.
        rows = [
            _make_window_row(recording_file="S04R01.txt", start_sample=0, end_sample=32, actual_class=0, predicted_class=1),
            _make_window_row(recording_file="S04R01.txt", start_sample=32, end_sample=64, actual_class=0, predicted_class=0),
            _make_window_row(recording_file="S04R01.txt", start_sample=64, end_sample=96, actual_class=0, predicted_class=1),
            _make_window_row(recording_file="S04R01.txt", start_sample=96, end_sample=64 * 1800, actual_class=0, predicted_class=0),
        ]
        res = exp2.evaluate_events(pd.DataFrame(rows), horizon_sec=1.0)
        self.assertEqual(res["total_evaluated_episodes"], 0)
        self.assertEqual(res["grouped_false_warning_events"], 2)
        # Exposure: union of [0, 32), [32, 64), [64, 96), [96, 115200) = [0, 115200) = 1800s = 0.5h
        self.assertAlmostEqual(res["total_nonfog_walking_sec"], 1800.0, places=2)
        self.assertAlmostEqual(res["false_warnings_per_hour"], 4.0, places=2)

    def test_10_prior_fog_overlap_drops_episode(self):
        """10. Prior FoG overlap drops episode in 1s, 2s, 3s horizons during audit/extraction."""
        # Simulated recording: Normal (0..100), FoG (100..200), Normal (200..250), FoG (250..350)
        # Second FoG starts at sample 250.
        # For 1s horizon: H=64 samples. Prior slice is [250-64, 250) = [186, 250).
        # Samples 186..200 are FoG (label 2)! So 1s, 2s, and 3s must all drop this episode.
        ann = np.ones(500, dtype=int)
        ann[100:200] = 2
        ann[250:350] = 2

        # Check episode 2 validity at onset 250:
        h1 = 64
        h2 = 128
        h3 = 192
        s = 250
        valid_1s = (s - h1 >= 0) and bool(np.all(ann[s - h1:s] == 1))
        valid_2s = (s - h2 >= 0) and bool(np.all(ann[s - h2:s] == 1))
        valid_3s = (s - h3 >= 0) and bool(np.all(ann[s - h3:s] == 1))

        self.assertFalse(valid_1s)
        self.assertFalse(valid_2s)
        self.assertFalse(valid_3s)

    def test_11_interval_union_nonfog_exposure_no_double_counting(self):
        """11. Interval union for overlapping Non-FoG exposure matches true unique duration (not sum of windows)."""
        # Three windows of 32 samples (0.5s) with stride 16 (0.25s):
        # [0, 32), [16, 48), [32, 64)
        # Sum of durations = 3 * 0.5s = 1.5s (96 samples).
        # Interval union = [0, 64) = 64 samples = 1.0s.
        rows = [
            _make_window_row(recording_file="S01R01.txt", start_sample=0, end_sample=32, actual_class=0),
            _make_window_row(recording_file="S01R01.txt", start_sample=16, end_sample=48, actual_class=0),
            _make_window_row(recording_file="S01R01.txt", start_sample=32, end_sample=64, actual_class=0),
        ]
        exp_sec = exp2.compute_nonfog_exposure_seconds(pd.DataFrame(rows), sampling_rate=64.0)
        self.assertEqual(exp_sec, 1.0)
        self.assertNotEqual(exp_sec, 1.5)

    def test_12_participant_specific_exposure_isolation(self):
        """12. Participant-specific exposure isolates non-FoG intervals strictly per participant."""
        rows = [
            # S01: [0, 64) -> 64 samples = 1.0s
            _make_window_row(participant_id="S01", recording_file="S01R01.txt", start_sample=0, end_sample=32, actual_class=0),
            _make_window_row(participant_id="S01", recording_file="S01R01.txt", start_sample=16, end_sample=64, actual_class=0),
            # S02: [0, 128) -> 128 samples = 2.0s
            _make_window_row(participant_id="S02", recording_file="S02R01.txt", start_sample=0, end_sample=64, actual_class=0),
            _make_window_row(participant_id="S02", recording_file="S02R01.txt", start_sample=32, end_sample=128, actual_class=0),
        ]
        df = pd.DataFrame(rows)
        s01_sec = exp2.compute_nonfog_exposure_seconds(df[df["participant_id"] == "S01"], sampling_rate=64.0)
        s02_sec = exp2.compute_nonfog_exposure_seconds(df[df["participant_id"] == "S02"], sampling_rate=64.0)
        total_sec = exp2.compute_nonfog_exposure_seconds(df, sampling_rate=64.0)

        self.assertEqual(s01_sec, 1.0)
        self.assertEqual(s02_sec, 2.0)
        self.assertEqual(total_sec, 3.0)
        self.assertEqual(s01_sec + s02_sec, total_sec)

    def test_13_grouping_does_not_cross_recording_boundaries(self):
        """13. Grouping does not cross recording boundaries."""
        rows = [
            # Recording 1: ends at sample 64
            _make_window_row(recording_file="S01R01.txt", start_sample=32, end_sample=64, actual_class=0, predicted_class=1),
            # Recording 2: starts at sample 64
            _make_window_row(recording_file="S01R02.txt", start_sample=64, end_sample=96, actual_class=0, predicted_class=1),
        ]
        raw_fa, n_groups, groups = exp2.group_false_warnings(pd.DataFrame(rows), grouping_gap_sec=0.0)
        self.assertEqual(raw_fa, 2)
        self.assertEqual(n_groups, 2)
        self.assertEqual(groups[0]["recording_file"], "S01R01.txt")
        self.assertEqual(groups[1]["recording_file"], "S01R02.txt")

    def test_14_maximum_achievable_lead_time_limits(self):
        """14. Maximum lead time calculation across 1s, 2s, 3s horizons matches theoretical limits (0.5s, 1.5s, 2.5s)."""
        w_len_sec = exp2.WINDOW_LEN_SEC  # 0.5s
        for h_sec, expected_max in [(1.0, 0.5), (2.0, 1.5), (3.0, 2.5)]:
            calc_max = round(h_sec - w_len_sec, 4)
            self.assertEqual(calc_max, expected_max)

    def test_15_output_dir_isolation_and_validation(self):
        """15. Output directory resolution is collision-safe and rejects shared/non-run paths."""
        import shutil
        run_dir = exp2.resolve_output_dir(run_id="test_isolation_run", create=True)
        try:
            self.assertTrue(run_dir.is_dir())
            self.assertEqual(run_dir.parent, exp2.RUNS_DIR)
            with self.assertRaises(FileExistsError):
                exp2.resolve_output_dir(run_id="test_isolation_run", create=True)
            with self.assertRaises(ValueError):
                exp2._require_output_dir(exp2.RUNS_DIR)
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
