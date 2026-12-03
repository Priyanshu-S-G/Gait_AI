"""
Experiment 8 — Turning-Aware False-Alarm Suppression Pipeline
Reuses Experiment 7's cached FoG-STAR features (features_exp7.npz, meta_exp7.csv)
and Experiment 5's causal event-grouping (apply_causal_postprocessing, stride_samples=15).
"""
from pathlib import Path
from typing import Dict, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from research.experiments.exp4_dataset_window_benchmark.exp4_pipeline import build_model
from research.experiments.exp5_false_alarm_suppression.exp5_pipeline import apply_causal_postprocessing
from research.experiments.shared.model_utils import SingleClassFallback
from research.experiments.shared.paths import get_exp7_cache_paths


def load_exp7_cached(
    cache_dir: Optional[Path] = None,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Loads Experiment 7's cached FoG-STAR 6-axis features and metadata without modifying Exp 7.
    Defaults to historical Exp7 cache if ``cache_dir`` is omitted.
    """
    if cache_dir is not None:
        feat_path = Path(cache_dir) / "features_exp7.npz"
        meta_path = Path(cache_dir) / "meta_exp7.csv"
    else:
        feat_path, meta_path = get_exp7_cache_paths()

    with np.load(feat_path, allow_pickle=False) as data:
        y = data["y"]
        subj = data["subj"]
        features = {
            "B_Gyro_63": data["B_Gyro_63"],
            "D_AccGyro_Turning_132": data["D_AccGyro_Turning_132"],
        }
    meta_df = pd.read_csv(meta_path)
    if len(y) != len(meta_df) or len(subj) != len(meta_df):
        raise ValueError(f"Exp7 cache alignment error: y={len(y)}, subj={len(subj)}, meta={len(meta_df)}")
    return features, y, subj, meta_df


def train_turning_classifier(
    X_tr: np.ndarray,
    act_tr: np.ndarray,
    random_state: int = 42,
    n_jobs: int = -1,
):
    """
    Trains Stage-1 causal turning-context classifier on training participants ONLY.
    Target: 1 if activity_code in {6, 7} (Right/Left Turn), 0 if activity_code == 1 (Straight Walk).
    Safely falls back if a fold subset is empty or single-class.
    """
    valid = np.isin(act_tr, [1, 6, 7])
    if not np.any(valid):
        return SingleClassFallback(constant_class=0)
    y_turn = np.isin(act_tr[valid], [6, 7]).astype(int)
    if len(np.unique(y_turn)) < 2:
        return SingleClassFallback(constant_class=int(y_turn[0]))

    clf_turn = RandomForestClassifier(
        n_estimators=100, class_weight="balanced", min_samples_leaf=2,
        random_state=random_state, n_jobs=n_jobs
    )
    clf_turn.fit(X_tr[valid], y_turn)
    return clf_turn


def fit_stage2_subset_rf(
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    X_fallback: np.ndarray,
    y_fallback: np.ndarray,
    *,
    random_state: int = 42,
    n_jobs: int = -1,
):
    """
    Fits a Stage-2 Random Forest on a routed subset, safely handling empty
    routed partitions (falling back to full training fold) or single-class subsets.
    """
    if len(X_sub) == 0:
        X_use, y_use = X_fallback, y_fallback
    else:
        X_use, y_use = X_sub, y_sub

    if len(np.unique(y_use)) < 2:
        return SingleClassFallback(constant_class=int(y_use[0]) if len(y_use) > 0 else 0)

    clf = build_model("RandomForest", random_state=random_state, model_params={"n_jobs": n_jobs})
    clf.fit(X_use, y_use)
    return clf


def bootstrap_ci(
    meta_df: pd.DataFrame,
    raw_warn: np.ndarray,
    k: int,
    n: int,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """
    Computes 95% participant-cluster bootstrap confidence intervals for
    episode_sensitivity_pct and false_warnings_per_hour.
    """
    rng = np.random.default_rng(seed)
    participants = sorted(meta_df["participant_id"].unique().tolist())
    sub_stats = {}
    for sub in participants:
        sub_g = meta_df[meta_df["participant_id"] == sub]
        idx = sub_g.index.to_numpy()
        sub_stats[sub] = apply_causal_postprocessing(sub_g, raw_warn[idx], k=k, n=n, cooldown_sec=0.0, stride_samples=15)

    sens_samples, fa_samples = [], []
    n_subs = len(participants)
    for _ in range(n_boot):
        sampled = rng.choice(participants, size=n_subs, replace=True)
        tot_w = sum(sub_stats[s]["warned_episodes"] for s in sampled)
        tot_e = sum(sub_stats[s]["eligible_episodes"] for s in sampled)
        tot_fa = sum(sub_stats[s]["post_processing_fa_events"] for s in sampled)
        tot_h = sum(sub_stats[s]["nonfog_exposure_hours"] for s in sampled)
        if tot_e > 0:
            sens_samples.append(100.0 * tot_w / tot_e)
        if tot_h > 0:
            fa_samples.append(tot_fa / tot_h)

    sens_ci = (round(float(np.percentile(sens_samples, 2.5)), 2), round(float(np.percentile(sens_samples, 97.5)), 2)) if sens_samples else (0.0, 0.0)
    fa_ci = (round(float(np.percentile(fa_samples, 2.5)), 2), round(float(np.percentile(fa_samples, 97.5)), 2)) if fa_samples else (0.0, 0.0)
    return {
        "sens_ci_95": sens_ci,
        "fa_ci_95": fa_ci,
    }


def activity_fa_breakdown(meta_df: pd.DataFrame, raw_warn: np.ndarray) -> Dict[str, Any]:
    """Reports raw Non-FoG false warning windows separately for Straight (1), Right Turn (6), Left Turn (7)."""
    nf_mask = (meta_df["actual_class"].to_numpy() == 0)
    nf_act = meta_df.loc[nf_mask, "activity_code"].to_numpy()
    nf_warn = raw_warn[nf_mask]
    s_fa = int(np.sum((nf_act == 1) & (nf_warn == 1)))
    r_fa = int(np.sum((nf_act == 6) & (nf_warn == 1)))
    l_fa = int(np.sum((nf_act == 7) & (nf_warn == 1)))
    tot = max(1, s_fa + r_fa + l_fa)
    return {
        "raw_fa_straight_1": s_fa,
        "raw_fa_right_turn_6": r_fa,
        "raw_fa_left_turn_7": l_fa,
        "turning_fa_share_pct": round(100.0 * (r_fa + l_fa) / tot, 2),
    }
