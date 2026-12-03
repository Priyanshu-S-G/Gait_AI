"""
Experiment 4 — Raw Dataset Feasibility & Compatibility Inspection Script
Inspects DAPHNET and FoG-STAR directly from disk without assuming formats or parameters.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from research.experiments.shared.paths import (
    DAPHNET_DIR,
    FOGSTAR_CLINICAL_FILE as FOGSTAR_CLINICAL,
    FOGSTAR_SENSOR_FILE as FOGSTAR_FILE,
    get_repo_root,
)

ROOT = get_repo_root(Path(__file__))


def inspect_daphnet():
    files = sorted(DAPHNET_DIR.glob("S*R*.txt"))
    subjects = sorted(list({f.stem[:3] for f in files}))
    total_rows = 0
    nan_count = 0
    label_counts = {0: 0, 1: 0, 2: 0}
    episodes_per_sub = {s: 0 for s in subjects}
    dt_values = []

    for f in files:
        sub = f.stem[:3]
        df = pd.read_csv(f, sep=r"\s+", header=None)
        total_rows += len(df)
        nan_count += int(df.isna().sum().sum())
        ts = df[0].to_numpy()
        if len(ts) > 1:
            dt_values.extend(np.unique(np.diff(ts)).tolist())
        ann = df[10].to_numpy().astype(int)
        for k in [0, 1, 2]:
            label_counts[k] += int(np.sum(ann == k))
        is_fog = (ann == 2).astype(int)
        ep_count = int(np.sum((is_fog[1:] == 1) & (is_fog[:-1] == 0)) + (1 if is_fog[0] == 1 else 0))
        episodes_per_sub[sub] += ep_count

    manifestors = [s for s, c in episodes_per_sub.items() if c > 0]
    non_manifestors = [s for s, c in episodes_per_sub.items() if c == 0]
    return {
        "files_count": len(files),
        "subjects_count": len(subjects),
        "manifestors": manifestors,
        "non_manifestors": non_manifestors,
        "total_samples": total_rows,
        "nan_count": nan_count,
        "unique_dt_ms": sorted(list(set(dt_values)))[:10],
        "label_counts": label_counts,
        "total_episodes": sum(episodes_per_sub.values()),
        "episodes_per_subject": episodes_per_sub,
    }


def inspect_fogstar():
    df = pd.read_csv(FOGSTAR_FILE)
    cols = list(df.columns)
    subjects = sorted(df["subjectID"].unique().tolist())
    # Group by subjectID, sessionID, taskID to inspect recording continuity
    groups = df.groupby(["subjectID", "sessionID", "taskID"], sort=False)
    n_segments = len(groups)

    nan_per_col = df.isna().sum().to_dict()
    nan_cols = {k: int(v) for k, v in nan_per_col.items() if v > 0}

    dt_ms_set = set()
    discontinuities = 0
    total_episodes = 0
    episodes_per_sub = {int(s): 0 for s in subjects}
    pre_fog_valid_1s = 0
    pre_fog_valid_2s = 0
    pre_fog_valid_3s = 0
    pre_fog_walk_only_1s = 0
    pre_fog_walk_only_2s = 0
    pre_fog_walk_only_3s = 0

    for (sub, sess, task), g in groups:
        g = g.reset_index(drop=True)
        ts = g["timestamp"].to_numpy()
        if len(ts) > 1:
            diffs = np.round(np.diff(ts), 3)
            dt_ms_set.update(np.unique(diffs).tolist())
            if np.any(np.abs(diffs - 16.667) > 2.0):
                discontinuities += 1
        fog = g["fog"].to_numpy().astype(int)
        act = g["activity"].to_numpy().astype(int)
        starts = np.where((fog == 1) & (np.concatenate([[0], fog[:-1]]) == 0))[0]
        total_episodes += len(starts)
        episodes_per_sub[int(sub)] += len(starts)

        for st in starts:
            for h_sec, h_samp in [(1, 60), (2, 120), (3, 180)]:
                if st >= h_samp and not np.any(fog[st - h_samp:st] == 1):
                    # Valid no prior fog in horizon
                    if h_sec == 1: pre_fog_valid_1s += 1
                    elif h_sec == 2: pre_fog_valid_2s += 1
                    else: pre_fog_valid_3s += 1
                    # Also check if preceded by gait/turning (activity in 1, 6, 7) vs sit/stand (2,3,4,5)
                    if np.all(np.isin(act[st - h_samp:st], [1, 6, 7])):
                        if h_sec == 1: pre_fog_walk_only_1s += 1
                        elif h_sec == 2: pre_fog_walk_only_2s += 1
                        else: pre_fog_walk_only_3s += 1

    manifestors = [s for s, c in episodes_per_sub.items() if c > 0]
    non_manifestors = [s for s, c in episodes_per_sub.items() if c == 0]
    act_counts = df["activity"].value_counts().sort_index().to_dict()
    fog_counts = df["fog"].value_counts().sort_index().to_dict()

    return {
        "rows": len(df),
        "columns": cols,
        "subjects_count": len(subjects),
        "manifestors_count": len(manifestors),
        "non_manifestors": non_manifestors,
        "segments_count": n_segments,
        "nan_cols": nan_cols,
        "unique_dt_ms_sample": sorted(list(dt_ms_set))[:15],
        "discontinuities_gt_2ms": discontinuities,
        "activity_counts": {int(k): int(v) for k, v in act_counts.items()},
        "fog_counts": {int(k): int(v) for k, v in fog_counts.items()},
        "total_episodes": total_episodes,
        "episodes_per_subject": episodes_per_sub,
        "usable_episodes_no_prior_fog": {"1s": pre_fog_valid_1s, "2s": pre_fog_valid_2s, "3s": pre_fog_valid_3s},
        "usable_episodes_pure_gait_turn": {"1s": pre_fog_walk_only_1s, "2s": pre_fog_walk_only_2s, "3s": pre_fog_walk_only_3s},
    }


if __name__ == "__main__":
    out = {
        "daphnet": inspect_daphnet(),
        "fogstar": inspect_fogstar(),
    }
    print(json.dumps(out, indent=2))

