"""
Unit Tests for Pre-FoG Event-Level Evaluation & Temporal Window Availability
Covers all 10 methodological verification scenarios required by Task 6.
"""

import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

# Add research/experiments to path
_EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent.parent / "research" / "experiments"
if str(_EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(_EXPERIMENTS_DIR))

import prefog_baseline as pfb


def _make_window_row(
    participant_id="S01",
    recording_file="S01R01.txt",
    fog_episode_id="",
    start_sample=0,
    end_sample=64,
    fog_onset_sample=np.nan,
    actual_class=0,
    predicted_class=0,
    prob_prefog=0.1,
):
    sr = pfb.SAMPLING_RATE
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
        "actual_class_name": pfb.CLASS_NAMES[int(actual_class)],
        "predicted_class": int(predicted_class),
        "predicted_class_name": pfb.CLASS_NAMES[int(predicted_class)],
        "prob_nonfog": 0.8 if predicted_class == 0 else 0.1,
        "prob_prefog": prob_prefog,
        "prob_fog": 0.8 if predicted_class == 2 else 0.1,
    }


class TestPreFogEventEvaluation(unittest.TestCase):
    def test_1_warning_ending_1s_before_onset(self):
        """1. Warning window ending 1.0s before onset yields lead_time = 1.0s and counts as WARNED."""
        # Onset at sample 640 (10.0s); window [512, 576) ends at 9.0s -> 1.0s lead time
        rows = [
            _make_window_row(
                fog_episode_id="S01R01_EP001",
                start_sample=512,
                end_sample=576,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=1,
            ),
            _make_window_row(
                fog_episode_id="S01R01_EP001",
                start_sample=576,
                end_sample=640,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=0,
            ),
        ]
        res = pfb.evaluate_events(pd.DataFrame(rows), horizon_sec=2.0)
        self.assertEqual(res["total_evaluated_episodes"], 1)
        self.assertEqual(res["successfully_warned_episodes"], 1)
        self.assertEqual(res["missed_episodes"], 0)
        self.assertEqual(res["lead_times_sec"], [1.0])

    def test_2_warning_ending_exactly_at_onset_rejected(self):
        """2. Warning window ending exactly at FoG onset gives 0.0s advance warning and is NOT counted as warned."""
        # Onset at sample 640 (10.0s); window [576, 640) ends at 10.0s -> 0.0s advance warning
        rows = [
            _make_window_row(
                fog_episode_id="S01R01_EP001",
                start_sample=576,
                end_sample=640,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=1,
            )
        ]
        res = pfb.evaluate_events(pd.DataFrame(rows), horizon_sec=1.0)
        self.assertEqual(res["total_evaluated_episodes"], 1)
        self.assertEqual(res["successfully_warned_episodes"], 0)
        self.assertEqual(res["onset_coincident_only_episodes"], 1)
        self.assertEqual(res["missed_episodes"], 1)
        self.assertEqual(res["lead_times_sec"], [])

    def test_3_window_ending_after_onset_and_active_fog_rejected(self):
        """3. Windows ending after onset or belonging to active FoG (class 2) are rejected as advance warnings."""
        rows = [
            # Hypothetical class-1 window ending 0.5s AFTER onset (672 > 640) -> rejected
            _make_window_row(
                fog_episode_id="S01R01_EP001",
                start_sample=608,
                end_sample=672,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=1,
            ),
            # Active FoG window (actual_class == 2) predicted as Pre-FoG -> rejected
            _make_window_row(
                fog_episode_id="S01R01_EP001",
                start_sample=640,
                end_sample=704,
                fog_onset_sample=np.nan,
                actual_class=2,
                predicted_class=1,
            ),
        ]
        res = pfb.evaluate_events(pd.DataFrame(rows), horizon_sec=1.0)
        self.assertEqual(res["total_evaluated_episodes"], 1)
        self.assertEqual(res["successfully_warned_episodes"], 0)
        self.assertEqual(res["missed_episodes"], 1)
        self.assertEqual(res["active_fog_predicted_as_prefog_windows"], 1)
        self.assertEqual(res["lead_times_sec"], [])

    def test_4_multiple_consecutive_positive_windows_one_episode(self):
        """4. Multiple positive windows for one upcoming episode count as ONE warned episode using earliest completion."""
        # Episode onset at 640 (10.0s); early [512, 576) ends at 9.0s (1.0s lead), immediate [576, 640) ends at 10.0s (0.0s lead)
        rows = [
            _make_window_row(
                fog_episode_id="S01R01_EP001",
                start_sample=512,
                end_sample=576,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=1,
            ),
            _make_window_row(
                fog_episode_id="S01R01_EP001",
                start_sample=576,
                end_sample=640,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=1,
            ),
        ]
        res = pfb.evaluate_events(pd.DataFrame(rows), horizon_sec=2.0)
        self.assertEqual(res["successfully_warned_episodes"], 1)
        self.assertEqual(res["lead_times_sec"], [1.0])
        # Also test two strictly valid windows (2s and 1s lead in a 3s horizon scenario)
        rows_two_valid = [
            _make_window_row(
                fog_episode_id="S01R01_EP002",
                start_sample=448,
                end_sample=512,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=1,
            ),
            _make_window_row(
                fog_episode_id="S01R01_EP002",
                start_sample=512,
                end_sample=576,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=1,
            ),
        ]
        res2 = pfb.evaluate_events(pd.DataFrame(rows_two_valid), horizon_sec=3.0)
        self.assertEqual(res2["successfully_warned_episodes"], 1)
        self.assertEqual(res2["lead_times_sec"], [2.0])

    def test_5_one_false_warning_group_multiple_windows(self):
        """5. Contiguous positive Non-FoG windows merge into ONE grouped false-warning event."""
        rows = [
            _make_window_row(start_sample=0, end_sample=64, actual_class=0, predicted_class=1),
            _make_window_row(start_sample=64, end_sample=128, actual_class=0, predicted_class=1),
            _make_window_row(start_sample=128, end_sample=192, actual_class=0, predicted_class=1),
        ]
        res = pfb.evaluate_events(pd.DataFrame(rows), horizon_sec=1.0, grouping_gap_sec=0.0)
        self.assertEqual(res["raw_false_alarm_windows"], 3)
        self.assertEqual(res["grouped_false_warning_events"], 1)

    def test_6_two_separate_false_warning_groups(self):
        """6. Positive Non-FoG windows separated by a negative window or gap > threshold yield TWO groups."""
        rows = [
            _make_window_row(start_sample=0, end_sample=64, actual_class=0, predicted_class=1),
            _make_window_row(start_sample=64, end_sample=128, actual_class=0, predicted_class=0),
            _make_window_row(start_sample=128, end_sample=192, actual_class=0, predicted_class=1),
        ]
        res = pfb.evaluate_events(pd.DataFrame(rows), horizon_sec=1.0, grouping_gap_sec=0.0)
        self.assertEqual(res["raw_false_alarm_windows"], 2)
        self.assertEqual(res["grouped_false_warning_events"], 2)

        # Verify configurable grouping_gap_sec merges when gap <= 1.0s
        res_merged = pfb.evaluate_events(pd.DataFrame(rows), horizon_sec=1.0, grouping_gap_sec=1.0)
        self.assertEqual(res_merged["grouped_false_warning_events"], 1)

    def test_7_episode_with_no_warning(self):
        """7. A FoG episode with all negative Pre-FoG predictions is recorded as MISSED."""
        rows = [
            _make_window_row(
                fog_episode_id="S01R01_EP001",
                start_sample=512,
                end_sample=576,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=0,
            ),
            _make_window_row(
                fog_episode_id="S01R01_EP001",
                start_sample=576,
                end_sample=640,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=0,
            ),
        ]
        res = pfb.evaluate_events(pd.DataFrame(rows), horizon_sec=2.0)
        self.assertEqual(res["total_evaluated_episodes"], 1)
        self.assertEqual(res["successfully_warned_episodes"], 0)
        self.assertEqual(res["missed_episodes"], 1)
        self.assertEqual(res["onset_coincident_only_episodes"], 0)
        self.assertEqual(res["_episode_details"][0]["status"], "MISSED")

    def test_8_recording_with_no_fog_episodes(self):
        """8. A recording with 0 FoG episodes has 0 eligible episodes while still computing false warning rate."""
        rows = [
            _make_window_row(
                participant_id="S03",
                recording_file="S03R03.txt",
                start_sample=i * 64,
                end_sample=(i + 1) * 64,
                actual_class=0,
                predicted_class=1 if i in (0, 5) else 0,
            )
            for i in range(10)
        ]
        res = pfb.evaluate_events(pd.DataFrame(rows), horizon_sec=1.0)
        self.assertEqual(res["total_evaluated_episodes"], 0)
        self.assertEqual(res["successfully_warned_episodes"], 0)
        self.assertEqual(res["episode_warning_sensitivity_pct"], 0.0)
        self.assertEqual(res["raw_false_alarm_windows"], 2)
        self.assertEqual(res["grouped_false_warning_events"], 2)
        self.assertEqual(res["total_nonfog_walking_sec"], 10.0)

    def test_9_episode_excluded_overlapping_prior_fog(self):
        """9. An episode whose pre-FoG horizon overlaps a prior FoG is dropped in extract_3class_windows."""
        # Build synthetic recording (1000 samples @ 64 Hz):
        # [0, 320): label 1 (normal)
        # [320, 448): label 2 (EP001, 2s freeze)
        # [448, 512): label 1 (only 1.0s gap before EP002)
        # [512, 640): label 2 (EP002, 2s freeze -> 2.0s pre-FoG overlaps EP001!)
        # [640, 1000): label 1 (normal)
        n = 1000
        ann = np.ones(n, dtype=int)
        ann[320:448] = 2
        ann[512:640] = 2

        with tempfile.TemporaryDirectory() as tmpdir:
            fpath = Path(tmpdir) / "S99R01.txt"
            data = np.zeros((n, 11))
            data[:, 0] = np.arange(n) * (1000.0 / 64.0)
            data[:, 1:4] = 100.0
            data[:, 10] = ann
            np.savetxt(fpath, data, fmt="%.4f " * 10 + "%d")

            rec_info = {
                "file_name": "S99R01.txt",
                "file_path": str(fpath),
                "subject": "S99",
                "episodes": [
                    {"episode_id": "S99R01_EP001", "start_sample": 320, "end_sample": 448},
                    {"episode_id": "S99R01_EP002", "start_sample": 512, "end_sample": 640},
                ],
            }

            _, y_2s, _, meta_2s, stats_2s = pfb.extract_3class_windows(
                horizon_sec=2.0,
                file_records=[rec_info],
                excluded_subjects=[],
            )
            self.assertEqual(stats_2s["total_fog_episodes"], 2)
            self.assertEqual(stats_2s["usable_prefog_episodes"], 1)
            self.assertEqual(stats_2s["dropped_prefog_episodes"], 1)
            self.assertEqual(stats_2s["drop_reasons"]["overlaps_prior_fog"], 1)

            # Verify EP002 has NO Pre-FoG windows and the [448, 512) gap was NOT labelled Non-FoG
            df_meta = pd.DataFrame(meta_2s)
            ep_ids_prefog = set(df_meta[df_meta["actual_class"] == 1]["fog_episode_id"])
            self.assertEqual(ep_ids_prefog, {"S99R01_EP001"})
            nonfog_rows = df_meta[df_meta["actual_class"] == 0]
            overlap_gap = nonfog_rows[
                (nonfog_rows["window_start_sample"] >= 448) & (nonfog_rows["window_start_sample"] < 512)
            ]
            self.assertEqual(len(overlap_gap), 0)

    def test_10_false_warnings_per_hour_calculation(self):
        """10. False warnings per hour equals grouped_events / (total_valid_nonfog_sec / 3600)."""
        # 1800 1s Non-FoG windows = 0.5 hours; 3 separate false-warning events -> 6.0 / hr
        fa_indices = {10, 100, 101, 500}  # 10 (group 1), 100-101 (group 2), 500 (group 3) = 3 events
        rows = [
            _make_window_row(
                start_sample=i * 64,
                end_sample=(i + 1) * 64,
                actual_class=0,
                predicted_class=1 if i in fa_indices else 0,
            )
            for i in range(1800)
        ]
        res = pfb.evaluate_events(pd.DataFrame(rows), horizon_sec=1.0, grouping_gap_sec=0.0)
        self.assertEqual(res["total_nonfog_walking_sec"], 1800.0)
        self.assertEqual(res["total_nonfog_walking_hours"], 0.5)
        self.assertEqual(res["raw_false_alarm_windows"], 4)
        self.assertEqual(res["grouped_false_warning_events"], 3)
        self.assertEqual(res["false_warnings_per_hour"], 6.0)

    def test_11_holdout_split_isolation_and_evaluation(self):
        """11. Holdout event evaluation isolates test participants and calculates metrics strictly on test exposure."""
        # Create mock dataset with 3 subjects: S01 (train), S08 (test), S09 (test)
        # S01 has 1 episode; S08 has 1 episode (advance warned); S09 has 1 episode (onset coincident)
        X = np.random.randn(30, 18)
        y = np.array([0] * 8 + [1] * 2 + [0] * 8 + [1] * 2 + [0] * 8 + [1] * 2)
        subjects = np.array(["S01"] * 10 + ["S08"] * 10 + ["S09"] * 10)

        meta = []
        for i in range(30):
            subj = subjects[i]
            cls = y[i]
            meta.append(_make_window_row(
                participant_id=subj,
                recording_file=f"{subj}R01.txt",
                fog_episode_id=f"{subj}_EP1" if cls == 1 else "",
                start_sample=i * 64,
                end_sample=(i + 1) * 64,
                fog_onset_sample=(i + 2) * 64 if cls == 1 and subj == "S08" else ((i + 1) * 64 if cls == 1 else np.nan),
                actual_class=cls,
                predicted_class=0,
            ))

        holdout_res, df_hpreds = pfb.run_holdout_evaluation(
            X=X,
            y=y,
            subjects=subjects,
            meta_list=meta,
            train_subjects=["S01"],
            test_subjects=["S08", "S09"],
            horizon_tag="Test Horizon",
            horizon_sec=2.0,
            subject_audit={
                "S01": {"fog_episodes": 1},
                "S08": {"fog_episodes": 1},
                "S09": {"fog_episodes": 1},
            }
        )

        self.assertIn("event_evaluation", holdout_res)
        ev = holdout_res["event_evaluation"]
        # Only S08 and S09 are in test set -> total test episodes evaluated = 2 (NOT S01's episode)
        self.assertEqual(ev["total_evaluated_episodes"], 2)
        # S08 and S09 test windows = 20 total
        self.assertEqual(len(df_hpreds), 20)
        self.assertEqual(set(df_hpreds["participant_id"].unique()), {"S08", "S09"})
        # Verify per_participant has exactly S08 and S09
        part_ids = [p["participant_id"] for p in ev["per_participant"]]
        self.assertEqual(part_ids, ["S08", "S09"])

    def test_12_holdout_event_metrics_structure(self):
        """12. Holdout event evaluation returns all required keys matching LOSO event evaluation."""
        rows = [
            # S08: 1 episode with 1.0s advance warning
            _make_window_row(
                participant_id="S08",
                fog_episode_id="S08_EP001",
                start_sample=512,
                end_sample=576,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=1,
            ),
            # S09: 1 episode with onset-coincident hit (0.0s lead)
            _make_window_row(
                participant_id="S09",
                fog_episode_id="S09_EP001",
                start_sample=576,
                end_sample=640,
                fog_onset_sample=640,
                actual_class=1,
                predicted_class=1,
            ),
            # Non-FoG windows for exposure
            _make_window_row(participant_id="S08", start_sample=0, end_sample=64, actual_class=0, predicted_class=0),
            _make_window_row(participant_id="S09", start_sample=0, end_sample=64, actual_class=0, predicted_class=1),
        ]
        ev = pfb.evaluate_events(pd.DataFrame(rows), horizon_sec=2.0)
        required_keys = [
            "total_evaluated_episodes",
            "successfully_warned_episodes",
            "episode_warning_sensitivity_pct",
            "onset_coincident_only_episodes",
            "missed_episodes",
            "lead_time_mean_sec",
            "lead_time_median_sec",
            "lead_times_sec",
            "total_nonfog_walking_sec",
            "total_nonfog_walking_hours",
            "raw_false_alarm_windows",
            "grouped_false_warning_events",
            "false_warnings_per_hour",
            "per_participant",
        ]
        for key in required_keys:
            self.assertIn(key, ev)

        self.assertEqual(ev["total_evaluated_episodes"], 2)
        self.assertEqual(ev["successfully_warned_episodes"], 1)
        self.assertEqual(ev["onset_coincident_only_episodes"], 1)
        self.assertEqual(ev["missed_episodes"], 1)
        self.assertEqual(ev["lead_times_sec"], [1.0])
        self.assertEqual(ev["raw_false_alarm_windows"], 1)
        self.assertEqual(ev["grouped_false_warning_events"], 1)

    def test_13_holdout_artifact_exporter(self):
        """13. export_holdout_event_evaluation_artifacts saves expected CSVs and cleans output dicts."""
        ev_mock = {
            "total_evaluated_episodes": 1,
            "successfully_warned_episodes": 0,
            "_episode_details": [{"participant_id": "S08", "status": "MISSED"}],
            "_false_warning_events": [{"participant_id": "S08", "window_count": 1}],
            "per_participant": [{"participant_id": "S08", "episodes_warned": 0}],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            c1, c2 = pfb.export_holdout_event_evaluation_artifacts(ev_mock, ev_mock, output_dir=out_dir)

            self.assertTrue((out_dir / "holdout_event_warnings_1s.csv").is_file())
            self.assertTrue((out_dir / "holdout_event_warnings_2s.csv").is_file())
            self.assertTrue((out_dir / "holdout_false_warnings_1s.csv").is_file())
            self.assertTrue((out_dir / "holdout_false_warnings_2s.csv").is_file())
            self.assertTrue((out_dir / "holdout_participant_metrics_1s.csv").is_file())
            self.assertTrue((out_dir / "holdout_participant_metrics_2s.csv").is_file())
            self.assertTrue((out_dir / "holdout_participant_metrics.csv").is_file())

            # Check that private underscore keys are stripped from returned dicts
            self.assertNotIn("_episode_details", c1)
            self.assertNotIn("_false_warning_events", c1)
            self.assertEqual(c1["total_evaluated_episodes"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
