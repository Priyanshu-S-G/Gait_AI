"""
Experiment 4 — Core Pipeline: Dataset Extraction, Models, and Event Evaluation
Completely isolated from Experiments 1-3.
"""
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_fscore_support

from research.experiments.shared.paths import (
    DAPHNET_DIR,
    FOGSTAR_SENSOR_FILE as FOGSTAR_FILE,
    get_repo_root,
)

ROOT = get_repo_root(Path(__file__))


def compute_window_features(segment: np.ndarray) -> List[float]:
    """
    Computes 6 statistical time-domain features per channel for a (W, C) segment:
    mean, std, min, max, RMS, mean absolute first difference.
    """
    feats = []
    for c in range(segment.shape[1]):
        sig = segment[:, c]
        diff = np.abs(np.diff(sig))
        feats.extend([
            float(np.mean(sig)),
            float(np.std(sig)),
            float(np.min(sig)),
            float(np.max(sig)),
            float(np.sqrt(np.mean(sig * sig))),
            float(np.mean(diff)) if len(diff) > 0 else 0.0,
        ])
    return feats


def build_model(
    model_name: str,
    random_state: int = 42,
    model_params: Optional[Dict[str, Any]] = None,
):
    """
    Returns a fresh, un-fitted classifier instance for the given model family.
    When ``model_params`` (e.g. from ``experiment4_config.json``) is supplied,
    its hyperparameters override defaults so JSON config stays authoritative.
    """
    params = dict(model_params or {})
    rs = int(params.get("random_state", random_state))

    if model_name == "LogisticRegression":
        lr_kwargs: Dict[str, Any] = {
            "class_weight": params.get("class_weight", "balanced"),
            "max_iter": int(params.get("max_iter", 1000)),
            "random_state": rs,
        }
        if "tol" in params:
            lr_kwargs["tol"] = float(params["tol"])
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(**lr_kwargs)),
        ])
    if model_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 100)),
            class_weight=params.get("class_weight", "balanced"),
            min_samples_leaf=int(params.get("min_samples_leaf", 2)),
            random_state=rs,
            n_jobs=int(params.get("n_jobs", -1)),
        )
    if model_name == "ExtraTrees":
        return ExtraTreesClassifier(
            n_estimators=int(params.get("n_estimators", 100)),
            class_weight=params.get("class_weight", "balanced"),
            min_samples_leaf=int(params.get("min_samples_leaf", 2)),
            random_state=rs,
            n_jobs=int(params.get("n_jobs", -1)),
        )
    if model_name == "HistGradientBoosting":
        return HistGradientBoostingClassifier(
            max_iter=int(params.get("max_iter", 100)),
            class_weight=params.get("class_weight", "balanced"),
            min_samples_leaf=int(params.get("min_samples_leaf", 20)),
            random_state=rs,
        )
    raise ValueError(f"Unknown model name: {model_name}")


def _extract_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Returns [(start, end), ...] half-open intervals of True runs in a boolean 1D array."""
    if len(mask) == 0 or not np.any(mask):
        return []
    starts = np.where(mask[1:] & ~mask[:-1])[0] + 1
    if mask[0]:
        starts = np.insert(starts, 0, 0)
    ends = np.where(~mask[1:] & mask[:-1])[0] + 1
    if mask[-1]:
        ends = np.append(ends, len(mask))
    return list(zip(starts.tolist(), ends.tolist()))


# ---------------------------------------------------------------------------
# DAPHNET EXTRACTION (64 Hz, Left Shank [1, 2, 3])
# ---------------------------------------------------------------------------
def load_daphnet_recordings() -> List[Dict[str, Any]]:
    """Loads all DAPHNET recordings for the 8 manifestors."""
    excluded = {"S04", "S10"}
    recordings = []
    for f in sorted(DAPHNET_DIR.glob("S*R*.txt")):
        subj = f.stem[:3]
        if subj in excluded:
            continue
        df = pd.read_csv(f, sep=r"\s+", header=None)
        acc = df[[1, 2, 3]].to_numpy(dtype=float)
        ann = df[10].to_numpy(dtype=int)
        recordings.append({
            "dataset": "DAPHNET",
            "participant_id": subj,
            "recording_id": f.name,
            "fs": 64.0,
            "acc": acc,
            "fog_mask": (ann == 2),
            "valid_nonfog_mask": (ann == 1),
            "invalid_mask": (ann == 0),
        })
    return recordings


# ---------------------------------------------------------------------------
# FOG-STAR EXTRACTION (60 Hz, Left Ankle ankleL_acc_{x,y,z})
# ---------------------------------------------------------------------------
def load_fogstar_recordings() -> List[Dict[str, Any]]:
    """Loads all FoG-STAR task segments for the 16 manifestors."""
    df = pd.read_csv(FOGSTAR_FILE)
    cols = ["ankleL_acc_x", "ankleL_acc_y", "ankleL_acc_z"]
    # Identify manifestors (subjects with >= 1 FoG sample)
    ep_counts = df.groupby("subjectID")["fog"].sum()
    manifestors = set(ep_counts[ep_counts > 0].index.tolist())

    recordings = []
    for (sub, sess, task), g in df.groupby(["subjectID", "sessionID", "taskID"], sort=False):
        sub_int = int(sub)
        if sub_int not in manifestors:
            continue
        g = g.reset_index(drop=True)
        acc = g[cols].to_numpy(dtype=float)
        fog = g["fog"].to_numpy(dtype=int)
        act = g["activity"].to_numpy(dtype=int)
        nan_mask = np.isnan(acc).any(axis=1)

        recordings.append({
            "dataset": "FoG-STAR",
            "participant_id": f"FS_{sub_int:02d}",
            "recording_id": f"S{sub_int:02d}_Sess{int(sess)}_T{int(task)}",
            "fs": 60.0,
            "acc": acc,
            "fog_mask": (fog == 1),
            # Strict gait/turning only for non-FoG exposure (excludes Sit=2, Stand=3, transitions=4,5, unannotated=0)
            "valid_nonfog_mask": (fog == 0) & np.isin(act, [1, 6, 7]) & (~nan_mask),
            # Pre-FoG validity requires fog==0 and activity!=0 and non-NaN
            "prefog_allowed_mask": (fog == 0) & (act != 0) & (~nan_mask),
            "invalid_mask": (act == 0) | nan_mask,
        })
    return recordings


def extract_windows_from_recordings(
    recordings: List[Dict[str, Any]],
    window_samples: int,
    stride_samples: int,
    horizon_sec: float,
    use_magnitude_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, Dict[str, Any]]:
    """
    Extracts causal 3-class windows (0=Non-FoG, 1=Pre-FoG, 2=Active FoG) across recordings.
    """
    X_rows = []
    y_rows = []
    subj_rows = []
    meta_rows = []

    total_episodes = 0
    usable_episodes = 0
    dropped_episodes = 0

    for rec in recordings:
        fs = rec["fs"]
        H = int(round(horizon_sec * fs))
        acc = rec["acc"]
        if use_magnitude_only:
            mag = np.sqrt(np.sum(acc * acc, axis=1, keepdims=True))
            acc = mag

        fog_mask = rec["fog_mask"]
        valid_nonfog_mask = rec["valid_nonfog_mask"]
        prefog_allowed = rec.get("prefog_allowed_mask", valid_nonfog_mask)
        invalid_mask = rec["invalid_mask"]
        n_samples = len(acc)

        episodes = _extract_runs(fog_mask)
        prefog_reserved = np.zeros(n_samples, dtype=bool)

        # 1. Pre-FoG windows
        for ep_idx, (s, e) in enumerate(episodes, start=1):
            total_episodes += 1
            ep_id = f"{rec['recording_id']}_ep{ep_idx}"
            prefog_start = s - H
            if s > 0:
                prefog_reserved[max(0, prefog_start):s] = True

            if prefog_start < 0:
                dropped_episodes += 1
                continue
            # Must not overlap prior FoG or invalid/unannotated/NaN samples
            if np.any(fog_mask[prefog_start:s]) or not np.all(prefog_allowed[prefog_start:s]):
                dropped_episodes += 1
                continue

            usable_episodes += 1
            # Causal windows inside [prefog_start, s)
            if s - window_samples < prefog_start:
                # Window length exceeds horizon; cannot fit inside [s - H, s)
                continue

            for w_start in range(prefog_start, s - window_samples + 1, stride_samples):
                w_end = w_start + window_samples
                seg = acc[w_start:w_end]
                if np.isnan(seg).any():
                    continue
                X_rows.append(compute_window_features(seg))
                y_rows.append(1)
                subj_rows.append(rec["participant_id"])
                meta_rows.append({
                    "participant_id": rec["participant_id"],
                    "recording_id": rec["recording_id"],
                    "fog_episode_id": ep_id,
                    "window_start_sample": int(w_start),
                    "window_end_sample": int(w_end),
                    "window_start_sec": w_start / fs,
                    "window_end_sec": w_end / fs,
                    "fog_onset_sample": int(s),
                    "fog_onset_sec": s / fs,
                    "actual_class": 1,
                })

        # 2. Active FoG windows
        for ep_idx, (s, e) in enumerate(episodes, start=1):
            ep_id = f"{rec['recording_id']}_ep{ep_idx}"
            for w_start in range(s, e - window_samples + 1, stride_samples):
                w_end = w_start + window_samples
                seg = acc[w_start:w_end]
                if np.isnan(seg).any():
                    continue
                X_rows.append(compute_window_features(seg))
                y_rows.append(2)
                subj_rows.append(rec["participant_id"])
                meta_rows.append({
                    "participant_id": rec["participant_id"],
                    "recording_id": rec["recording_id"],
                    "fog_episode_id": ep_id,
                    "window_start_sample": int(w_start),
                    "window_end_sample": int(w_end),
                    "window_start_sec": w_start / fs,
                    "window_end_sec": w_end / fs,
                    "fog_onset_sample": np.nan,
                    "fog_onset_sec": np.nan,
                    "actual_class": 2,
                })

        # 3. Pure Non-FoG walking/turning windows
        pure_nonfog = valid_nonfog_mask & (~prefog_reserved) & (~invalid_mask)
        for rs, re in _extract_runs(pure_nonfog):
            for w_start in range(rs, re - window_samples + 1, stride_samples):
                w_end = w_start + window_samples
                seg = acc[w_start:w_end]
                if np.isnan(seg).any():
                    continue
                X_rows.append(compute_window_features(seg))
                y_rows.append(0)
                subj_rows.append(rec["participant_id"])
                meta_rows.append({
                    "participant_id": rec["participant_id"],
                    "recording_id": rec["recording_id"],
                    "fog_episode_id": "",
                    "window_start_sample": int(w_start),
                    "window_end_sample": int(w_end),
                    "window_start_sec": w_start / fs,
                    "window_end_sec": w_end / fs,
                    "fog_onset_sample": np.nan,
                    "fog_onset_sec": np.nan,
                    "actual_class": 0,
                })

    X = np.asarray(X_rows, dtype=np.float32) if X_rows else np.empty((0, 6 if use_magnitude_only else 18), dtype=np.float32)
    y = np.asarray(y_rows, dtype=int)
    subj_arr = np.asarray(subj_rows)
    meta_df = pd.DataFrame(meta_rows)
    stats = {
        "total_episodes": total_episodes,
        "usable_episodes": usable_episodes,
        "dropped_episodes": dropped_episodes,
        "n_windows": len(y),
    }
    return X, y, subj_arr, meta_df, stats


# ---------------------------------------------------------------------------
# EVENT-LEVEL EVALUATION (STRICT CAUSAL LEAD TIME & UNION EXPOSURE)
# ---------------------------------------------------------------------------
def compute_interval_union_sec(starts: np.ndarray, ends: np.ndarray) -> float:
    """Computes exact union duration of [start_sec, end_sec) intervals."""
    if len(starts) == 0:
        return 0.0
    order = np.argsort(starts)
    s_sorted = starts[order]
    e_sorted = ends[order]
    total = 0.0
    cur_s, cur_e = float(s_sorted[0]), float(e_sorted[0])
    for s, e in zip(s_sorted[1:], e_sorted[1:]):
        if s <= cur_e:
            cur_e = max(cur_e, float(e))
        else:
            total += (cur_e - cur_s)
            cur_s, cur_e = float(s), float(e)
    total += (cur_e - cur_s)
    return total


def group_false_warnings(df_nonfog_pred1: pd.DataFrame, gap_sec: float = 0.0) -> int:
    """Groups consecutive/overlapping false Pre-FoG predictions per recording."""
    if df_nonfog_pred1.empty:
        return 0
    total_groups = 0
    for _, g in df_nonfog_pred1.groupby("recording_id", sort=False):
        g = g.sort_values("window_start_sec")
        starts = g["window_start_sec"].to_numpy()
        ends = g["window_end_sec"].to_numpy()
        groups = 1
        cur_end = ends[0]
        for s, e in zip(starts[1:], ends[1:]):
            if s - cur_end <= gap_sec + 1e-9:
                cur_end = max(cur_end, e)
            else:
                groups += 1
                cur_end = e
        total_groups += groups
    return total_groups


def evaluate_predictions(meta_df: pd.DataFrame, y_pred: np.ndarray) -> Dict[str, Any]:
    """
    Computes both window-level (secondary) and strict episode-level (primary) metrics.
    """
    df = meta_df.copy()
    df["pred_class"] = y_pred

    # Window-level secondary metrics
    y_true = df["actual_class"].to_numpy()
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    macro_f1 = float(np.mean(f1))

    # Episode-level evaluation on Pre-FoG episodes
    prefog_df = df[df["actual_class"] == 1].copy()
    if prefog_df.empty:
        eligible_eps = 0
        warned_eps = 0
        coincident_eps = 0
        lead_times = []
    else:
        prefog_df["lead_time_sec"] = prefog_df["fog_onset_sec"] - prefog_df["window_end_sec"]
        ep_groups = prefog_df.groupby("fog_episode_id", sort=False)
        eligible_eps = len(ep_groups)
        warned_eps = 0
        coincident_eps = 0
        lead_times = []
        for _, ep_g in ep_groups:
            pos = ep_g[ep_g["pred_class"] == 1]
            if not pos.empty:
                adv = pos[pos["lead_time_sec"] > 1e-9]
                if not adv.empty:
                    warned_eps += 1
                    lead_times.append(float(adv["lead_time_sec"].max()))
                elif (pos["lead_time_sec"] >= -1e-9).any():
                    coincident_eps += 1

    # Non-FoG exposure & grouped false warnings
    nonfog_df = df[df["actual_class"] == 0]
    exposure_sec = 0.0
    if not nonfog_df.empty:
        for _, rg in nonfog_df.groupby("recording_id", sort=False):
            exposure_sec += compute_interval_union_sec(
                rg["window_start_sec"].to_numpy(),
                rg["window_end_sec"].to_numpy()
            )
    exposure_hours = exposure_sec / 3600.0
    false_pred1 = nonfog_df[nonfog_df["pred_class"] == 1]
    grouped_fa = group_false_warnings(false_pred1, gap_sec=0.0)
    fa_per_hour = (grouped_fa / exposure_hours) if exposure_hours > 0 else 0.0
    ep_sens_pct = (100.0 * warned_eps / eligible_eps) if eligible_eps > 0 else 0.0

    return {
        "eligible_episodes": int(eligible_eps),
        "warned_episodes": int(warned_eps),
        "onset_coincident_only": int(coincident_eps),
        "episode_sensitivity_pct": round(ep_sens_pct, 2),
        "lead_time_median_sec": round(float(np.median(lead_times)), 3) if lead_times else None,
        "lead_time_mean_sec": round(float(np.mean(lead_times)), 3) if lead_times else None,
        "nonfog_exposure_hours": round(exposure_hours, 4),
        "grouped_false_warnings": int(grouped_fa),
        "false_warnings_per_hour": round(fa_per_hour, 2),
        "prefog_window_precision": round(float(prec[1]), 4),
        "prefog_window_recall": round(float(rec[1]), 4),
        "prefog_window_f1": round(float(f1[1]), 4),
        "macro_f1": round(macro_f1, 4),
    }
