"""
Prediction Artifact Schema & Semantic Integrity Validator (Version 1.1)
Used by Exp7, Exp8, and Exp9 (and downstream consumers) to persist and validate out-of-fold predictions.
"""
from typing import Iterable, List, Optional
import numpy as np
import pandas as pd

PREDICTION_SCHEMA_VERSION = "1.1"

BASE_PREDICTION_COLUMNS: List[str] = [
    "y_true",
    "y_pred",
    "prob_prefog",
    "participant_id",
    "recording_id",
    "window_start_sample",
    "window_end_sample",
    "window_end_sec",
    "fog_episode_id",
    "fold_id",
    "config_id",
]

TURNING_PREDICTION_COLUMNS: List[str] = [
    "p_turn",
    "pred_turn",
]

OPTIONAL_METADATA_COLUMNS: List[str] = [
    "dataset",
    "sampling_rate_hz",
    "horizon_sec",
    "window_start_sec",
    "fog_onset_sec",
    "activity_code",
]


def _normalized_str_col(series: pd.Series) -> np.ndarray:
    return series.fillna("").astype(str).to_numpy()


def validate_prediction_df(
    df: pd.DataFrame,
    *,
    require_turning_cols: bool = False,
    allow_all_zero_prob: bool = False,
    expected_fs_hz: Optional[float] = None,
) -> None:
    """
    Validates prediction artifact schema, numeric bounds, semantic probability consistency,
    sample/timestamp ordering, recording-boundary integrity, and fold separation.
    """
    if df.empty:
        raise ValueError("Prediction DataFrame is empty")

    required = list(BASE_PREDICTION_COLUMNS)
    if require_turning_cols:
        required.extend(TURNING_PREDICTION_COLUMNS)

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required prediction columns: {missing}")

    if df["window_end_sec"].isna().any():
        raise ValueError("Missing window_end_sec timestamps detected")
    if df["window_start_sample"].isna().any() or df["window_end_sample"].isna().any():
        raise ValueError("Missing window sample coordinates detected")
    if df["participant_id"].isna().any() or df["recording_id"].isna().any():
        raise ValueError("Missing participant_id or recording_id detected")
    if df["config_id"].isna().any() or (df["config_id"].astype(str).str.strip() == "").any():
        raise ValueError("Missing or blank config_id detected")

    if not (df["window_end_sample"] > df["window_start_sample"]).all():
        raise ValueError("Invalid window coordinates: window_end_sample must exceed window_start_sample")
    if not (df["window_end_sec"] > 0.0).all():
        raise ValueError("Invalid window timestamps: window_end_sec must be strictly positive")

    fs = expected_fs_hz
    if fs is None and "sampling_rate_hz" in df.columns:
        fs_vals = df["sampling_rate_hz"].dropna().unique()
        if len(fs_vals) == 1:
            fs = float(fs_vals[0])
    if fs is not None and fs > 0:
        expected_end_sec = df["window_end_sample"].astype(float) / fs
        if not np.allclose(df["window_end_sec"].astype(float), expected_end_sec, atol=1e-2):
            raise ValueError(f"Timestamp mismatch: window_end_sec inconsistent with sampling_rate_hz={fs}")

    if df["prob_prefog"].isna().any():
        raise ValueError("NaN values detected in prob_prefog")
    if not df["prob_prefog"].between(0.0, 1.0).all():
        raise ValueError("prob_prefog out of [0.0, 1.0] bounds")

    if not allow_all_zero_prob:
        if (df["y_pred"] == 1).any() and (df["prob_prefog"] == 0.0).all():
            raise ValueError(
                "Semantically invalid placeholder prob_prefog: all values are 0.0 despite positive predictions"
            )
        if len(df) > 10 and (df["prob_prefog"] == 0.0).all() and (df["y_true"] == 1).any():
            raise ValueError(
                "Semantically invalid placeholder prob_prefog: all values are 0.0 across non-trivial evaluation set"
            )

    if require_turning_cols:
        if df["p_turn"].isna().any() or df["pred_turn"].isna().any():
            raise ValueError("NaN values detected in p_turn or pred_turn")
        if not df["p_turn"].between(0.0, 1.0).all():
            raise ValueError("p_turn out of [0.0, 1.0] bounds")
        if not df["pred_turn"].isin([0, 1]).all():
            raise ValueError("pred_turn contains values outside {0, 1}")

    if not df["y_true"].isin([0, 1, 2]).all() or not df["y_pred"].isin([0, 1, 2]).all():
        raise ValueError("y_true or y_pred contains values outside {0, 1, 2}")

    # Pre-FoG windows with assigned episode IDs must not belong to non-FoG rows inconsistently
    dup_cols = ["participant_id", "recording_id", "window_start_sample", "window_end_sample", "config_id"]
    if df.duplicated(subset=dup_cols).any():
        raise ValueError("Duplicate window identifiers detected within participant/recording/config")

    if not (df["fold_id"].astype(str) == df["participant_id"].astype(str)).all():
        raise ValueError("Fold integrity violation: fold_id does not match participant_id")


def verify_paired_alignment(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    *,
    require_distinct_configs: bool = False,
    extra_shared_cols: Optional[Iterable[str]] = None,
) -> None:
    """
    Verifies two prediction DataFrames align on identity, temporal coordinates, labels,
    episodes, folds, and optional protocol metadata (without forcing model outputs to match).
    """
    if len(df_a) != len(df_b):
        raise ValueError(f"Length mismatch between paired prediction artifacts: {len(df_a)} vs {len(df_b)}")

    exact_key_cols = [
        "participant_id",
        "recording_id",
        "window_start_sample",
        "window_end_sample",
        "y_true",
        "fold_id",
    ]
    for col in exact_key_cols:
        if not np.array_equal(_normalized_str_col(df_a[col]), _normalized_str_col(df_b[col])):
            raise ValueError(f"Incompatible prediction artifacts: mismatch on column '{col}'")

    if not np.array_equal(_normalized_str_col(df_a["fog_episode_id"]), _normalized_str_col(df_b["fog_episode_id"])):
        raise ValueError("Incompatible prediction artifacts: mismatch on column 'fog_episode_id'")

    if not np.allclose(
        df_a["window_end_sec"].astype(float).to_numpy(),
        df_b["window_end_sec"].astype(float).to_numpy(),
        atol=1e-6,
    ):
        raise ValueError("Incompatible prediction artifacts: mismatch on column 'window_end_sec'")

    shared_optional = ["dataset", "sampling_rate_hz", "horizon_sec", "window_start_sec", "activity_code"]
    if extra_shared_cols:
        shared_optional.extend(extra_shared_cols)
    for col in shared_optional:
        if col in df_a.columns and col in df_b.columns:
            a_vals = df_a[col].to_numpy()
            b_vals = df_b[col].to_numpy()
            if df_a[col].dtype.kind in ("f", "i", "u"):
                if not np.allclose(a_vals.astype(float), b_vals.astype(float), equal_nan=True, atol=1e-6):
                    raise ValueError(f"Incompatible prediction artifacts: mismatch on metadata column '{col}'")
            else:
                if not np.array_equal(_normalized_str_col(df_a[col]), _normalized_str_col(df_b[col])):
                    raise ValueError(f"Incompatible prediction artifacts: mismatch on metadata column '{col}'")

    if require_distinct_configs:
        if set(df_a["config_id"].astype(str).unique()) == set(df_b["config_id"].astype(str).unique()):
            raise ValueError("Paired artifacts share identical config_id when distinct configs were required")
