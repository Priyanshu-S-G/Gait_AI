"""Regression tests for critical bug fixes across Experiments 1–10 and shared infra."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from research.experiments.exp4_dataset_window_benchmark.exp4_pipeline import build_model
from research.experiments.exp5_false_alarm_suppression.run_exp5_benchmark import (
    partition_subject_chronological_suffix,
)
from research.experiments.exp7_gyro_turning.exp7_report import generate_report_for_run
from research.experiments.exp8_turning_aware.exp8_pipeline import fit_stage2_subset_rf
from research.experiments.exp8_turning_aware.run_exp8_benchmark import (
    compute_stage2_routed_predictions,
    plot_exp8_tradeoff_ci,
)
from research.experiments.exp9_robustness_validation.exp9_analysis import (
    analyze_from_saved_predictions,
)
from research.experiments.exp10_reproducibility_audit.exp10_audit import (
    EXPERIMENT_SPECS,
    build_live_evidence_audit,
    validate_manifest_inputs,
    validate_manifest_outputs,
)
from research.experiments.prediction_schema import (
    validate_prediction_df,
    verify_paired_alignment,
)
from research.experiments.run_manager import (
    require_run_dir,
    resolve_run_dir,
    start_run,
    write_run_manifest,
)
from research.experiments.shared.model_utils import (
    SingleClassFallback,
    extract_class_probabilities,
    predict_positive_and_prob,
)


def _make_prediction_frame(
    *,
    config_id: str,
    include_onset: bool = True,
    include_start_sec: bool = True,
    fs_hz: float | None = 64.0,
) -> pd.DataFrame:
    n = 12
    fs = 64.0
    w_starts = np.arange(n, dtype=int) * 32
    w_ends = w_starts + 64
    y_true = np.array([0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0], dtype=int)
    prob = np.array([0.05, 0.10, 0.85, 0.90, 0.15, 0.20, 0.05, 0.12, 0.88, 0.80, 0.10, 0.08])
    if "C" in config_id:
        prob = np.clip(prob + 0.04, 0.0, 0.99)
    y_pred = (prob >= 0.5).astype(int)

    df = pd.DataFrame(
        {
            "config_id": config_id,
            "fold_id": [1] * 6 + [2] * 6,
            "participant_id": [1] * 6 + [2] * 6,
            "recording_id": ["rec_a"] * 6 + ["rec_b"] * 6,
            "activity_code": ["turn"] * 4 + ["walk"] * 4 + ["turn"] * 4,
            "window_start_sample": w_starts,
            "window_end_sample": w_ends,
            "window_end_sec": w_ends / fs,
            "y_true": y_true,
            "prob_prefog": prob,
            "y_pred": y_pred,
            "fog_episode_id": [
                -1,
                -1,
                10,
                10,
                -1,
                -1,
                -1,
                -1,
                20,
                20,
                -1,
                -1,
            ],
            "p_turn": [0.9] * 4 + [0.1] * 4 + [0.85] * 4,
            "pred_turn": [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1],
        }
    )
    if include_start_sec:
        df["window_start_sec"] = w_starts / fs
    if fs_hz is not None:
        df["sampling_rate_hz"] = fs_hz
    if include_onset:
        onsets = np.full(n, np.nan)
        onsets[2:4] = 3.0
        onsets[8:10] = 6.5
        df["fog_onset_sec"] = onsets
    return df


class RegressionFixTests(unittest.TestCase):
    def test_extract_class_probabilities_handles_missing_and_reversed_classes(self) -> None:
        X = np.array([[0.0], [1.0], [2.0], [3.0]])
        clf_missing_pos = LogisticRegression().fit(X, np.array([0, 0, 2, 2]))
        probs = extract_class_probabilities(clf_missing_pos, X, positive_class=1)
        np.testing.assert_allclose(probs, np.zeros(4))

        fallback = SingleClassFallback(constant_class=1)
        preds, fb_probs = predict_positive_and_prob(fallback, X, positive_class=1)
        np.testing.assert_array_equal(preds, np.ones(4, dtype=int))
        np.testing.assert_allclose(fb_probs, np.ones(4))

        class ReversedOrderClf:
            classes_ = np.array([1, 0])

            def predict_proba(self, data: np.ndarray) -> np.ndarray:
                return np.tile([0.8, 0.2], (len(data), 1))

            def predict(self, data: np.ndarray) -> np.ndarray:
                return np.ones(len(data), dtype=int)

        rev_preds, rev_probs = predict_positive_and_prob(ReversedOrderClf(), X)
        np.testing.assert_array_equal(rev_preds, np.ones(4, dtype=int))
        np.testing.assert_allclose(rev_probs, np.full(4, 0.8))

    def test_run_manager_collision_safe_and_failed_manifest_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp_demo"
            exp_dir.mkdir(parents=True)

            run1 = start_run(
                exp_dir,
                experiment_id="exp_demo",
                config={"seed": 42},
                entrypoint="test_entry",
                run_id="fixed_id",
            )
            # Duplicate explicit run_id must be rejected; auto-generated run_id must be unique.
            with self.assertRaises(FileExistsError):
                resolve_run_dir(exp_dir, run_id="fixed_id", create=True)

            auto_a = resolve_run_dir(exp_dir, run_id=None, create=True)
            auto_b = resolve_run_dir(exp_dir, run_id=None, create=True)
            self.assertNotEqual(auto_a, auto_b)
            self.assertTrue((run1 / "manifest.json").exists())
            # Unresolved path form (e.g. via '.' segment) must still pass require_run_dir.
            self.assertEqual(
                require_run_dir(exp_dir / "runs" / "." / run1.name, exp_dir).resolve(),
                run1.resolve(),
            )

            running_manifest = json.loads((run1 / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(running_manifest["status"], "running")
            self.assertIn("source_fingerprint", running_manifest)

            write_run_manifest(
                run1,
                experiment_id="exp_demo",
                config={"seed": 42},
                status="failed",
                error="Simulated Stage failure",
                entrypoint="test_entry",
            )
            failed_manifest = json.loads((run1 / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(failed_manifest["status"], "failed")
            self.assertEqual(failed_manifest["error"], "Simulated Stage failure")
            self.assertTrue((run1 / "config_snapshot.json").exists())
            self.assertTrue((run1 / "run_metadata.json").exists())

    def test_prediction_schema_anti_placeholder_and_alignment_checks(self) -> None:
        df_a = _make_prediction_frame(config_id="A")
        validate_prediction_df(df_a, require_turning_cols=True, expected_fs_hz=64.0)

        # All-zero prob_prefog alongside predicted positives must fail validation.
        df_zero = df_a.copy()
        df_zero["prob_prefog"] = 0.0
        with self.assertRaises(ValueError):
            validate_prediction_df(df_zero)

        # Sample rate mismatch must fail.
        with self.assertRaises(ValueError):
            validate_prediction_df(df_a, expected_fs_hz=128.0)

        # Non-positive window span must fail.
        df_bad_span = df_a.copy()
        df_bad_span.loc[0, "window_end_sample"] = df_bad_span.loc[0, "window_start_sample"]
        with self.assertRaises(ValueError):
            validate_prediction_df(df_bad_span)

        # Paired alignment checks.
        df_b = _make_prediction_frame(config_id="B")
        verify_paired_alignment(df_a, df_b, require_distinct_configs=True)

        with self.assertRaises(ValueError):
            verify_paired_alignment(df_a, df_a.copy(), require_distinct_configs=True)

        df_bad_y = df_b.copy()
        df_bad_y.loc[0, "y_true"] = 1 - int(df_bad_y.loc[0, "y_true"])
        with self.assertRaises(ValueError):
            verify_paired_alignment(df_a, df_bad_y)

        df_bad_fold = df_b.copy()
        df_bad_fold.loc[0, "fold_id"] = 99
        with self.assertRaises(ValueError):
            verify_paired_alignment(df_a, df_bad_fold)

    def test_exp4_build_model_honors_config_params(self) -> None:
        default_lr = build_model("LogisticRegression", random_state=42)
        self.assertEqual(default_lr.named_steps["clf"].max_iter, 1000)

        custom_lr = build_model(
            "LogisticRegression",
            random_state=7,
            model_params={"max_iter": 777, "tol": 1e-4, "class_weight": None},
        )
        self.assertEqual(custom_lr.named_steps["clf"].max_iter, 777)
        self.assertEqual(custom_lr.named_steps["clf"].tol, 1e-4)
        self.assertIsNone(custom_lr.named_steps["clf"].class_weight)

    def test_exp5_chronological_purge_excludes_window_start_overlap(self) -> None:
        # Subject with 4 episodes inside rec_0 (split_idx=2 -> cut ep onset = 1000) + 1 episode in rec_1.
        # Purge gap = [1000, 1320). Horizon = 192.
        rows = [
            # Cal ep 1 & 2 (ep 2 onset = 1000)
            ("rec_0", 200, 264, 1, 1, 500.0),
            ("rec_0", 800, 864, 1, 2, 1000.0),
            # Window overlapping purge gap via window_start_sample=1250 (< 1320) despite window_end=1350 (>= 1320)
            ("rec_0", 1250, 1350, 0, -1, np.nan),
            # Pre-FoG window after purge start (w_start=1350 >= 1320) whose episode onset-H = 1400-192 = 1208 < 1320!
            ("rec_0", 1350, 1400, 1, 3, 1400.0),
            # Clean Pre-FoG episode completely after purge: onset-H = 1800-192 = 1608 >= 1320
            ("rec_0", 1620, 1684, 1, 4, 1800.0),
            # Strictly subsequent recording with ep 5
            ("rec_1", 100, 164, 1, 5, 250.0),
        ]
        sub_meta = pd.DataFrame(
            rows,
            columns=[
                "recording_id",
                "window_start_sample",
                "window_end_sample",
                "actual_class",
                "fog_episode_id",
                "fog_onset_sample",
            ],
        )
        parts = partition_subject_chronological_suffix(
            sub_meta, purge_samples=320, horizon_samples=192
        )
        expected_test = np.array([False, False, False, False, True, True])
        np.testing.assert_array_equal(parts["test_mask"], expected_test)
        self.assertFalse(np.any(parts["test_mask"] & parts["b3_mask"]))

    def test_exp7_report_refuses_failed_or_non_run_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_run = Path(tmp) / "failed_run"
            bad_run.mkdir(parents=True)
            (bad_run / "manifest.json").write_text(
                json.dumps({"status": "failed", "error": "boom"}),
                encoding="utf-8",
            )
            with self.assertRaises((RuntimeError, ValueError, FileNotFoundError)):
                generate_report_for_run(bad_run)

            with self.assertRaises((ValueError, FileNotFoundError)):
                generate_report_for_run(Path(tmp) / "nonexistent")

    def test_exp8_config_c_routed_predictions_nonzero_and_empty_subset_fallback(self) -> None:
        rng = np.random.default_rng(42)
        X_train = rng.normal(size=(40, 6))
        y_train = np.array([0] * 25 + [1] * 15, dtype=int)
        X_train[y_train == 1] += 2.0

        # Empty turning subset -> must fall back without crashing.
        clf_empty_turn = fit_stage2_subset_rf(
            X_train[:0],
            y_train[:0],
            X_train,
            y_train,
            random_state=42,
            n_jobs=1,
        )
        # Single-class subset -> must fall back without crashing.
        clf_single_class = fit_stage2_subset_rf(
            X_train[:10],
            np.zeros(10, dtype=int),
            X_train,
            y_train,
            random_state=42,
            n_jobs=1,
        )
        clf_straight = fit_stage2_subset_rf(
            X_train,
            y_train,
            X_train,
            y_train,
            random_state=42,
            n_jobs=1,
        )

        X_te = np.vstack([np.zeros((5, 6)), np.full((5, 6), 2.5)])
        is_turn_te = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=bool)
        y_pred, prob = compute_stage2_routed_predictions(
            clf_straight, clf_empty_turn, X_te, is_turn_te
        )
        self.assertEqual(len(y_pred), len(X_te))
        self.assertEqual(len(prob), len(X_te))
        self.assertTrue(np.any(y_pred == 1))
        self.assertGreater(float(np.max(prob)), 0.5)
        self.assertFalse(np.any((y_pred == 1) & (prob == 0.0)))

        y_pred_sc, prob_sc = compute_stage2_routed_predictions(
            clf_straight, clf_single_class, X_te, is_turn_te
        )
        self.assertEqual(len(y_pred_sc), len(X_te))
        self.assertEqual(len(prob_sc), len(X_te))

    def test_exp9_decoupled_requires_valid_timebase_and_no_fabricated_onsets(self) -> None:
        from research.experiments.exp9_robustness_validation.exp9_analysis import EXP9_DIR
        runs_root = EXP9_DIR / "runs"
        existed_before = runs_root.exists()
        before_runs = set(runs_root.iterdir()) if existed_before else set()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                p7 = tmp_dir / "p7.csv"
                p8 = tmp_dir / "p8.csv"

                # Case 1: missing both window_start_sec and sampling_rate_hz with non-constant
                # window_end_sample/window_end_sec ratio must fail explicitly (no 60 Hz fallback).
                df7_bad = _make_prediction_frame(
                    config_id="D", include_start_sec=False, fs_hz=None
                )
                df8_bad = _make_prediction_frame(
                    config_id="C", include_start_sec=False, fs_hz=None
                )
                df7_bad["window_end_sec"] = df7_bad["window_end_sec"] + 10.0
                df8_bad["window_end_sec"] = df8_bad["window_end_sec"] + 10.0
                df7_bad.to_csv(p7, index=False)
                df8_bad.to_csv(p8, index=False)
                with self.assertRaises(ValueError):
                    analyze_from_saved_predictions(p7, p8)

                # Case 2: missing fog_onset_sec must report unavailable rather than fabricating +0.25s.
                df7_no_onset = _make_prediction_frame(
                    config_id="D", include_onset=False
                )
                df8_no_onset = _make_prediction_frame(
                    config_id="C", include_onset=False
                )
                df7_no_onset.to_csv(p7, index=False)
                df8_no_onset.to_csv(p8, index=False)
                out_no_onset = analyze_from_saved_predictions(p7, p8)
                lt_df = pd.read_csv(out_no_onset / "exp9_leadtime_analysis.csv")
                self.assertIn("unavailable", str(lt_df.loc[0, "status"]))

                # Case 3: full metadata generates complete CSV suite and manifest.
                df7_full = _make_prediction_frame(config_id="D", include_onset=True)
                df8_full = _make_prediction_frame(config_id="C", include_onset=True)
                df7_full.to_csv(p7, index=False)
                df8_full.to_csv(p8, index=False)
                out_full = analyze_from_saved_predictions(p7, p8)
                for fname in [
                    "exp9_participant_comparison.csv",
                    "exp9_recording_breakdown.csv",
                    "exp9_activity_normalized.csv",
                    "exp9_bootstrap_results.csv",
                    "exp9_leadtime_analysis.csv",
                    "manifest.json",
                ]:
                    self.assertTrue((out_full / fname).exists(), f"Missing Exp9 output {fname}")
                lt_full = pd.read_csv(out_full / "exp9_leadtime_analysis.csv")
                self.assertNotIn("unavailable", str(lt_full.iloc[0].to_dict()))
        finally:
            import shutil
            if runs_root.exists():
                for item in list(runs_root.iterdir()):
                    if item not in before_runs:
                        shutil.rmtree(item, ignore_errors=True)
                if not existed_before and runs_root.exists() and not any(runs_root.iterdir()):
                    runs_root.rmdir()

    def test_exp10_live_evidence_audit_schema_and_honesty(self) -> None:
        df = build_live_evidence_audit()
        expected_cols = {
            "experiment",
            "source_code_exists",
            "historical_outputs_exist",
            "runs_found",
            "latest_completed_run_id",
            "manifest_hashes_valid",
            "predictions_schema_valid",
            "metrics_recomputed_from_predictions",
            "independent_reproduction_claimed",
            "evidence_classification",
        }
        self.assertTrue(expected_cols.issubset(set(df.columns)))
        self.assertEqual(len(df), 9)
        self.assertTrue(set(df["independent_reproduction_claimed"]).issubset({"Yes", "No"}))
        # No experiment without a completed run + valid manifest hashes may claim Yes.
        valid_hashes = df["manifest_hashes_valid"].fillna(False).astype(bool)
        unverified = df[(df["runs_found"] == 0) | (~valid_hashes)]
        self.assertTrue((unverified["independent_reproduction_claimed"] == "No").all())

    def test_exp8_asymmetric_one_sided_bootstrap_ci_plot(self) -> None:
        df_ci = pd.DataFrame(
            [
                {
                    "configuration": "A_OneSidedRight",
                    "false_warnings_per_hour": 100.0,
                    "fa_ci_95_low": 140.0,  # Entire CI lies above point estimate (point - low < 0)
                    "fa_ci_95_high": 220.0,
                    "episode_sensitivity_pct": 40.0,
                    "sens_ci_95_low": 10.0,
                    "sens_ci_95_high": 32.0,  # Entire CI lies below point estimate (high - point < 0)
                },
                {
                    "configuration": "C_NormalAsymmetric",
                    "false_warnings_per_hour": 200.0,
                    "fa_ci_95_low": 150.0,
                    "fa_ci_95_high": 310.0,
                    "episode_sensitivity_pct": 35.0,
                    "sens_ci_95_low": 25.0,
                    "sens_ci_95_high": 45.0,
                },
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "plot_exp8_tradeoff_ci.png"
            written = plot_exp8_tradeoff_ci(df_ci, out_png)
            self.assertEqual(written, out_png)
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 0)

    def test_dataset_provenance_directory_hashing_and_runner_wiring(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            daph_dir = tmp_path / "daphnet"
            daph_dir.mkdir()
            (daph_dir / "S01R01.txt").write_text("0 1 2 3\n", encoding="utf-8")
            (daph_dir / "S01R02.txt").write_text("4 5 6 7\n", encoding="utf-8")
            cfg_file = tmp_path / "cfg.json"
            cfg_file.write_text("{}", encoding="utf-8")

            exp_dir = tmp_path / "exp_demo"
            exp_dir.mkdir()
            run_dir = start_run(
                exp_dir,
                experiment_id="Exp_Prov_Test",
                config={"seed": 42},
                inputs={"config": cfg_file, "daphnet_dataset": daph_dir},
            )
            out_file = run_dir / "summary.csv"
            out_file.write_text("a,b\n1,2\n", encoding="utf-8")
            mp = write_run_manifest(
                run_dir,
                experiment_id="Exp_Prov_Test",
                config={"seed": 42},
                inputs={"config": cfg_file, "daphnet_dataset": daph_dir},
                outputs=[out_file],
                status="completed",
            )
            manifest = json.loads(mp.read_text(encoding="utf-8"))
            self.assertTrue(validate_manifest_outputs(manifest))
            in_res = validate_manifest_inputs(manifest)
            self.assertTrue(in_res["inputs_valid"])
            self.assertTrue(in_res["dataset_provenance_recorded"])
            self.assertEqual(manifest["inputs"]["daphnet_dataset"]["kind"], "directory")
            self.assertEqual(manifest["inputs"]["daphnet_dataset"]["file_count"], 2)

            # Mutating raw dataset content must fail input hash validation
            (daph_dir / "S01R01.txt").write_text("9 9 9 9\n", encoding="utf-8")
            self.assertFalse(validate_manifest_inputs(manifest)["inputs_valid"])

        # Verify actual Exp1..Exp6 scripts wire dataset inputs into start_run/write_run_manifest
        from research.experiments.shared.paths import EXPERIMENTS_ROOT
        expected_tokens = {
            "prefog_baseline.py": ["daphnet_dataset"],
            "exp2_highres/prefog_exp2_highres.py": ["daphnet_dataset"],
            "exp3_personalization/prefog_exp3_personalization.py": ["daphnet_dataset"],
            "exp4_dataset_window_benchmark/run_exp4_benchmark.py": ["daphnet_dataset", "fogstar_sensor"],
            "exp5_false_alarm_suppression/run_exp5_benchmark.py": ["daphnet_dataset"],
            "exp6_feature_engineering/run_exp6_benchmark.py": ["daphnet_dataset"],
        }
        for rel_path, tokens in expected_tokens.items():
            src = (EXPERIMENTS_ROOT / rel_path).read_text(encoding="utf-8")
            for tok in tokens:
                self.assertIn(f'"{tok}"', src, f"{rel_path} missing input provenance key {tok}")

    def test_exp10_strict_manifest_status_and_exact_prediction_recomputation(self) -> None:
        orig_7 = dict(EXPERIMENT_SPECS[7])
        orig_8 = dict(EXPERIMENT_SPECS[8])
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                e7_dir = tmp_path / "exp7"
                e8_dir = tmp_path / "exp8"

                # Setup Exp7 completed run with malformed manifest output entry alongside valid file
                r7 = start_run(e7_dir, experiment_id="Exp7", config={}, run_id="20260101T000001Z_aaaaaa")
                p7_dir = r7 / "predictions"
                p7_dir.mkdir()
                df7 = _make_prediction_frame(config_id="D_AccGyro_Turning_132_RandomForest")
                df7["window_start_sec"] = df7["window_start_sample"] / 60.0
                df7["window_end_sec"] = df7["window_end_sample"] / 60.0
                df7["sampling_rate_hz"] = 60.0
                p7_d = p7_dir / "D_AccGyro_Turning_132_RandomForest.csv"
                p7_a = p7_dir / "A_Acc_63_RandomForest.csv"
                df7.to_csv(p7_d, index=False)
                df7.assign(config_id="A_Acc_63_RandomForest").to_csv(p7_a, index=False)
                write_run_manifest(r7, experiment_id="Exp7", config={}, outputs=[p7_d, p7_a], status="completed")

                # Inject a malformed output entry -> validate_manifest_outputs must reject!
                m7 = json.loads((r7 / "manifest.json").read_text(encoding="utf-8"))
                m7["outputs"]["corrupt_entry"] = "not_a_dict"
                self.assertFalse(validate_manifest_outputs(m7))
                (r7 / "manifest.json").write_text(json.dumps(m7), encoding="utf-8")

                # Setup Exp8 older completed run (C & D CSVs) + newer FAILED run
                r8_ok = start_run(e8_dir, experiment_id="Exp8", config={}, run_id="20260101T000001Z_111111")
                p8_dir = r8_ok / "predictions"
                p8_dir.mkdir()
                df8_c = _make_prediction_frame(config_id="C_TwoStage_Hierarchical")
                df8_c["window_start_sec"] = df8_c["window_start_sample"] / 60.0
                df8_c["window_end_sec"] = df8_c["window_end_sample"] / 60.0
                df8_c["sampling_rate_hz"] = 60.0
                df8_d = df8_c.assign(config_id="D_TurningConditioned_Logic")
                p8_c = p8_dir / "C_TwoStage_Hierarchical.csv"
                p8_d = p8_dir / "D_TurningConditioned_Logic.csv"
                df8_c.to_csv(p8_c, index=False)
                df8_d.to_csv(p8_d, index=False)
                write_run_manifest(r8_ok, experiment_id="Exp8", config={}, outputs=[p8_c, p8_d], status="completed")

                r8_fail = start_run(e8_dir, experiment_id="Exp8", config={}, run_id="20260101T000002Z_222222")
                write_run_manifest(r8_fail, experiment_id="Exp8", config={}, outputs=[], status="failed", error="boom")

                EXPERIMENT_SPECS[7] = {**orig_7, "dir": e7_dir}
                EXPERIMENT_SPECS[8] = {**orig_8, "dir": e8_dir}

                audit_df = build_live_evidence_audit()
                row7 = audit_df[audit_df["experiment"] == "Exp 7"].iloc[0]
                row8 = audit_df[audit_df["experiment"] == "Exp 8"].iloc[0]

                # Exp7 malformed output must fail manifest_hashes_valid, while recomputing exact D artifact
                self.assertFalse(bool(row7["manifest_hashes_valid"]))
                self.assertEqual(row7["recomputed_prediction_files"], "D_AccGyro_Turning_132_RandomForest.csv")

                # Exp8 must surface newer failed run separately AND recompute C_TwoStage_Hierarchical (not alphabetical D_)
                self.assertEqual(row8["latest_run_id"], "20260101T000002Z_222222")
                self.assertEqual(row8["latest_run_status"], "failed")
                self.assertEqual(row8["latest_completed_run_id"], "20260101T000001Z_111111")
                self.assertIn("status=failed", row8["evidence_classification"])
                self.assertEqual(row8["recomputed_prediction_files"], "C_TwoStage_Hierarchical.csv")
                self.assertIn("C_TwoStage_Hierarchical.csv:", row8["recomputed_summary"])
        finally:
            EXPERIMENT_SPECS[7] = orig_7
            EXPERIMENT_SPECS[8] = orig_8


if __name__ == "__main__":
    unittest.main()
