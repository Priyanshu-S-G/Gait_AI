"""
Experiment 5 — Automated Unit Tests
Verifies causal temporal confirmation, no retrospective timestamps, recording boundary resets,
discontinuity resets, causal cooldown suppression, and interval-union exposure.
"""
import unittest
import numpy as np
import pandas as pd

from research.experiments.exp5_false_alarm_suppression.exp5_pipeline import apply_causal_postprocessing


def _make_meta_row(rec_id, w_start_sample, w_end_sample, actual_class, ep_id="", onset_sample=np.nan, fs=64.0):
    return {
        "participant_id": "S01",
        "recording_id": rec_id,
        "fog_episode_id": ep_id,
        "window_start_sample": int(w_start_sample),
        "window_end_sample": int(w_end_sample),
        "window_start_sec": w_start_sample / fs,
        "window_end_sec": w_end_sample / fs,
        "fog_onset_sample": onset_sample,
        "fog_onset_sec": onset_sample / fs if not np.isnan(onset_sample) else np.nan,
        "actual_class": actual_class,
    }


class TestExp5Benchmark(unittest.TestCase):
    def test_temporal_confirmation_no_retrospective_timestamp(self):
        # Episode onset at sample 128 (t=2.0s).
        # Windows: [64, 96) ends 1.5s (lead=0.5s), [80, 112) ends 1.75s (lead=0.25s), [96, 128) ends 2.0s (lead=0.0s).
        meta = pd.DataFrame([
            _make_meta_row("R01", 64, 96, 1, "ep1", 128),
            _make_meta_row("R01", 80, 112, 1, "ep1", 128),
            _make_meta_row("R01", 96, 128, 1, "ep1", 128),
        ])
        # First and third windows are positive (2-of-3 confirms only at the 3rd window, lead=0.0s!)
        raw_warn = np.array([1, 0, 1])
        res = apply_causal_postprocessing(meta, raw_warn, k=2, n=3, cooldown_sec=0.0, stride_samples=16)
        self.assertEqual(res["warned_episodes"], 0)
        self.assertEqual(res["onset_coincident_only"], 1)

        # If first and second windows are positive, 2-of-2 confirms at 2nd window (lead=0.25s)
        raw_warn2 = np.array([1, 1, 0])
        res2 = apply_causal_postprocessing(meta, raw_warn2, k=2, n=2, cooldown_sec=0.0, stride_samples=16)
        self.assertEqual(res2["warned_episodes"], 1)
        self.assertAlmostEqual(res2["lead_time_median_sec"], 0.25, places=3)

    def test_recording_boundary_and_gap_reset_confirmation(self):
        # Positive at end of R01 and start of R02 must NOT confirm 2-of-2 across recordings
        # Also positive before and after a gap > stride_samples (16) must NOT confirm 2-of-2
        meta = pd.DataFrame([
            _make_meta_row("R01", 0, 32, 0),
            _make_meta_row("R02", 0, 32, 0),
            _make_meta_row("R02", 64, 96, 0),  # gap of 64 > stride 16
        ])
        raw_warn = np.array([1, 1, 1])
        res = apply_causal_postprocessing(meta, raw_warn, k=2, n=2, cooldown_sec=0.0, stride_samples=16)
        self.assertEqual(res["post_processing_fa_events"], 0)

    def test_causal_cooldown_suppresses_nonfog_and_subsequent_episode(self):
        # Non-FoG false warning at t=1.0s triggers 5.0s cooldown -> suppresses FA at t=3.0s
        # AND suppresses genuine Pre-FoG warning at t=4.0s (onset at t=5.0s)!
        meta = pd.DataFrame([
            _make_meta_row("R01", 32, 64, 0),       # ends at 1.0s
            _make_meta_row("R01", 160, 192, 0),     # ends at 3.0s
            _make_meta_row("R01", 224, 256, 1, "ep1", 320),  # ends at 4.0s, onset 5.0s
        ])
        raw_warn = np.array([1, 1, 1])
        res = apply_causal_postprocessing(meta, raw_warn, k=1, n=1, cooldown_sec=5.0, stride_samples=16)
        self.assertEqual(res["post_processing_fa_events"], 1)
        self.assertEqual(res["warned_episodes"], 0)  # suppressed by active cooldown from t=1.0s

    def test_cooldown_resets_across_recordings(self):
        meta = pd.DataFrame([
            _make_meta_row("R01", 32, 64, 0),   # ends 1.0s
            _make_meta_row("R02", 32, 64, 0),   # ends 1.0s in R02 -> must NOT be suppressed by R01
        ])
        raw_warn = np.array([1, 1])
        res = apply_causal_postprocessing(meta, raw_warn, k=1, n=1, cooldown_sec=10.0, stride_samples=16)
        self.assertEqual(res["post_processing_fa_events"], 2)


if __name__ == "__main__":
    unittest.main()

