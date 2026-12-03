"""
Experiment 4 — Automated Unit Tests
Verifies causal windowing, label isolation, NaN filtering, interval-union exposure,
recording-scoped false warning grouping, and advance warning lead-time criteria.
"""
import unittest
import numpy as np
import pandas as pd

from research.experiments.exp4_dataset_window_benchmark.exp4_pipeline import (
    extract_windows_from_recordings,
    compute_interval_union_sec,
    group_false_warnings,
    evaluate_predictions,
)


class TestExp4Benchmark(unittest.TestCase):
    def test_causal_window_and_advance_warning_rule(self):
        # Window ending at exact onset (lead_time == 0.0) must NOT count as advance warning
        meta = pd.DataFrame([
            {
                "participant_id": "S01",
                "recording_id": "R01",
                "fog_episode_id": "ep1",
                "window_start_sec": 9.0,
                "window_end_sec": 10.0,
                "fog_onset_sec": 10.0,
                "actual_class": 1,
            },
            {
                "participant_id": "S01",
                "recording_id": "R01",
                "fog_episode_id": "ep2",
                "window_start_sec": 18.5,
                "window_end_sec": 19.5,
                "fog_onset_sec": 20.0,
                "actual_class": 1,
            },
            {
                "participant_id": "S01",
                "recording_id": "R01",
                "fog_episode_id": "",
                "window_start_sec": 0.0,
                "window_end_sec": 1.0,
                "fog_onset_sec": np.nan,
                "actual_class": 0,
            },
        ])
        y_pred = np.array([1, 1, 0])
        res = evaluate_predictions(meta, y_pred)
        self.assertEqual(res["eligible_episodes"], 2)
        self.assertEqual(res["warned_episodes"], 1)  # Only ep2 has lead_time > 0
        self.assertEqual(res["onset_coincident_only"], 1)  # ep1 is onset coincident
        self.assertAlmostEqual(res["lead_time_median_sec"], 0.5, places=3)

    def test_interval_union_exposure_no_double_counting(self):
        # 3 overlapping 0.5 s windows with 0.25 s stride: [0, 0.5), [0.25, 0.75), [0.5, 1.0)
        # Sum would be 1.5 s, true union is 1.0 s
        starts = np.array([0.0, 0.25, 0.5])
        ends = np.array([0.5, 0.75, 1.0])
        union_dur = compute_interval_union_sec(starts, ends)
        self.assertAlmostEqual(union_dur, 1.0, places=6)

    def test_false_warning_grouping_respects_recording_boundaries(self):
        df_fa = pd.DataFrame([
            {"recording_id": "R01", "window_start_sec": 1.0, "window_end_sec": 1.5},
            {"recording_id": "R01", "window_start_sec": 1.25, "window_end_sec": 1.75},  # overlaps -> 1 group
            {"recording_id": "R02", "window_start_sec": 1.5, "window_end_sec": 2.0},  # different rec -> separate group
        ])
        grouped = group_false_warnings(df_fa, gap_sec=0.0)
        self.assertEqual(grouped, 2)

    def test_prefog_exclusion_and_nan_filtering(self):
        # Synthetic recording at 60 Hz (5 seconds = 300 samples)
        n = 300
        acc = np.ones((n, 3), dtype=float)
        # Inject NaN inside a normal window at sample 10
        acc[10, 0] = np.nan
        fog_mask = np.zeros(n, dtype=bool)
        # FoG episode at sample 240..280 (t = 4.0s)
        fog_mask[240:280] = True
        valid_nonfog = ~fog_mask
        invalid_mask = np.isnan(acc).any(axis=1)

        rec = [{
            "dataset": "TEST",
            "participant_id": "P1",
            "recording_id": "T1",
            "fs": 60.0,
            "acc": acc,
            "fog_mask": fog_mask,
            "valid_nonfog_mask": valid_nonfog,
            "prefog_allowed_mask": valid_nonfog & (~invalid_mask),
            "invalid_mask": invalid_mask,
        }]

        X, y, subj, meta, stats = extract_windows_from_recordings(rec, 30, 15, horizon_sec=2.0)
        # Should drop any window overlapping sample 10, keep episode at 240
        self.assertEqual(stats["usable_episodes"], 1)
        self.assertTrue(np.all(np.isfinite(X)))
        # Ensure all Pre-FoG windows end <= onset (240) and start >= 240 - 120 = 120
        pf = meta[meta["actual_class"] == 1]
        self.assertTrue((pf["window_end_sample"] <= 240).all())
        self.assertTrue((pf["window_start_sample"] >= 120).all())


if __name__ == "__main__":
    unittest.main()

