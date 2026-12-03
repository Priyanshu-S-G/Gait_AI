"""
Experiment 7 — Step 1: Causal 6-Axis IMU & Turning-Proxy Feature Extraction (FoG-STAR)
Strictly separated from model evaluation and reporting.
Saves:
  - features_exp7.npz (A_Acc_63, B_Gyro_63, C_AccGyro_126, D_AccGyro_Turning_132, y, subj)
  - meta_exp7.csv (window metadata + activity_code strictly for post-hoc FA error analysis)
"""
import argparse
import datetime
import json
from collections import deque
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

from research.experiments.exp4_dataset_window_benchmark.exp4_pipeline import _extract_runs, compute_window_features
from research.experiments.exp6_feature_engineering.exp6_pipeline import (
    compute_frequency_features,
    compute_cross_axis_features,
)
from research.experiments.run_manager import (
    compute_source_fingerprint,
    sha256_file,
    start_run,
    write_run_manifest,
)
from research.experiments.shared.paths import FOGSTAR_SENSOR_FILE as FOGSTAR_FILE, get_repo_root

EXP7_DIR = Path(__file__).resolve().parent
ROOT = get_repo_root(Path(__file__))


def compute_single_sensor_63_features(
    seg_list: list,
    w_starts: list,
    window_samples: int = 30,
    stride_samples: int = 15,
    fs: float = 60.0,
) -> np.ndarray:
    """
    Extracts 63 causal features (18 base + 24 freq + 9 temporal + 12 cross-axis)
    for a chronologically ordered list of (W, 3) segments within a single recording.
    """
    n = len(seg_list)
    X_out = np.zeros((n, 63), dtype=np.float32)

    t_idx = np.arange(window_samples, dtype=float)
    t_centered = t_idx - np.mean(t_idx)
    t_denom = float(np.sum(t_centered ** 2))

    prev_w_start = None
    prev_means = None
    prev_vars = None
    prev_rms_tot = None

    for i, (seg, w_start) in enumerate(zip(seg_list, w_starts)):
        base = compute_window_features(seg)
        freq = compute_frequency_features(seg, fs=fs)
        cross = compute_cross_axis_features(seg)

        cur_means = np.mean(seg, axis=0)
        cur_vars = np.var(seg, axis=0)
        cur_rms_tot = float(np.sqrt(np.mean(np.sum(seg * seg, axis=1))))

        if prev_w_start is not None and (w_start - prev_w_start) <= stride_samples:
            dmean = (cur_means - prev_means).tolist()
            dvar = (cur_vars - prev_vars).tolist()
            drms = cur_rms_tot - prev_rms_tot
        else:
            dmean = [0.0, 0.0, 0.0]
            dvar = [0.0, 0.0, 0.0]
            drms = 0.0

        prev_w_start = w_start
        prev_means = cur_means
        prev_vars = cur_vars
        prev_rms_tot = cur_rms_tot

        mag = np.sqrt(np.sum(seg * seg, axis=1))
        slope = float(np.sum(t_centered * (mag - np.mean(mag))) / t_denom)
        half = window_samples // 2
        v1 = float(np.var(mag[:half]))
        v2 = float(np.var(mag[half:]))
        var_ratio = float(v2 / (v1 + 1e-6))
        temp = dmean + dvar + [drms, slope, var_ratio]

        X_out[i] = base + freq + temp + cross
    return X_out


def compute_causal_turning_proxies(gyro_segs: list, w_starts: list, stride_samples: int = 15, fs: float = 60.0) -> np.ndarray:
    """
    Computes 6 strictly causal turning-proxy features from gyroscope angular velocity (deg/s):
      0: current window mean gyro magnitude
      1: current window integrated angular displacement (deg)
      2: trailing 1.0 s (4-window) mean gyro magnitude
      3: trailing 2.0 s (8-window) mean gyro magnitude
      4: trailing 2.0 s (8-window) max gyro magnitude
      5: ratio of current window gyro RMS to trailing 2.0 s gyro RMS
    Resets trailing history across discontinuity gaps (> stride_samples).
    """
    n = len(gyro_segs)
    X_turn = np.zeros((n, 6), dtype=np.float32)
    dt = 1.0 / fs
    hist_mag = deque(maxlen=8)
    hist_rms = deque(maxlen=8)
    prev_w_start = None

    for i, (g_seg, w_start) in enumerate(zip(gyro_segs, w_starts)):
        if prev_w_start is not None and (w_start - prev_w_start) > stride_samples:
            hist_mag.clear()
            hist_rms.clear()
        prev_w_start = w_start

        g_mag = np.sqrt(np.sum(g_seg * g_seg, axis=1))
        mean_mag = float(np.mean(g_mag))
        int_disp = float(np.sum(g_mag) * dt)
        cur_rms = float(np.sqrt(np.mean(g_mag * g_mag)))

        hist_mag.append(mean_mag)
        hist_rms.append(cur_rms)

        mean_1s = float(np.mean(list(hist_mag)[-4:]))
        mean_2s = float(np.mean(hist_mag))
        max_2s = float(np.max(hist_mag))
        rms_2s = float(np.mean(hist_rms))
        rms_ratio = float(cur_rms / (rms_2s + 1e-6))

        X_turn[i] = [mean_mag, int_disp, mean_1s, mean_2s, max_2s, rms_ratio]
    return X_turn


def extract_and_save(output_dir: Optional[Path] = None, *, run_id: Optional[str] = None) -> Path:
    print("Loading FoG-STAR sensor_data.csv...", flush=True)
    extraction_cfg = {
        "dataset": "FoG-STAR",
        "sensor_file": str(FOGSTAR_FILE),
        "sensor_location": "ankleL",
        "sampling_rate_hz": 60.0,
        "window_samples": 30,
        "stride_samples": 15,
        "horizon_samples": 180,
        "feature_sets": {
            "A_Acc_63": 63,
            "B_Gyro_63": 63,
            "C_AccGyro_126": 126,
            "D_AccGyro_Turning_132": 132,
        },
        "feature_version": "exp7_v1.1",
    }
    if output_dir is None:
        out_dir = start_run(
            EXP7_DIR,
            experiment_id="Exp7_Feature_Extraction",
            config=extraction_cfg,
            entrypoint="research.experiments.exp7_gyro_turning.exp7_feature_extraction",
            inputs={"fogstar_sensor": FOGSTAR_FILE},
            run_id=run_id,
        )
    else:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(FOGSTAR_FILE)
    acc_cols = ["ankleL_acc_x", "ankleL_acc_y", "ankleL_acc_z"]
    gyro_cols = ["ankleL_gyro_x", "ankleL_gyro_y", "ankleL_gyro_z"]

    ep_counts = df.groupby("subjectID")["fog"].sum()
    manifestors = set(ep_counts[ep_counts > 0].index.tolist())

    window_samples = 30  # 0.5 s at 60 Hz
    stride_samples = 15  # 0.25 s at 60 Hz
    fs = 60.0
    H = 180  # 3.0 s at 60 Hz

    X_acc_all, X_gyro_all, X_turn_all = [], [], []
    y_all, subj_all, meta_rows = [], [], []

    for (sub, sess, task), g in df.groupby(["subjectID", "sessionID", "taskID"], sort=False):
        sub_int = int(sub)
        if sub_int not in manifestors:
            continue
        g = g.reset_index(drop=True)
        acc = g[acc_cols].to_numpy(dtype=float)
        gyro = g[gyro_cols].to_numpy(dtype=float)
        fog = g["fog"].to_numpy(dtype=int)
        act = g["activity"].to_numpy(dtype=int)
        nan_mask = np.isnan(acc).any(axis=1) | np.isnan(gyro).any(axis=1)

        fog_mask = (fog == 1)
        valid_nonfog_mask = (fog == 0) & np.isin(act, [1, 6, 7]) & (~nan_mask)
        prefog_allowed = (fog == 0) & (act != 0) & (~nan_mask)
        invalid_mask = (act == 0) | nan_mask

        n_samples = len(g)
        episodes = _extract_runs(fog_mask)
        prefog_reserved = np.zeros(n_samples, dtype=bool)
        rec_id = f"S{sub_int:02d}_Sess{int(sess)}_T{int(task)}"
        subj_str = f"FS_{sub_int:02d}"

        rec_windows = []

        for ep_idx, (s, e) in enumerate(episodes, start=1):
            ep_id = f"{rec_id}_ep{ep_idx}"
            prefog_start = s - H
            if s > 0:
                prefog_reserved[max(0, prefog_start):s] = True
            if prefog_start < 0 or np.any(fog_mask[prefog_start:s]) or not np.all(prefog_allowed[prefog_start:s]):
                continue
            for w_start in range(prefog_start, s - window_samples + 1, stride_samples):
                w_end = w_start + window_samples
                rec_windows.append((w_start, w_end, 1, ep_id, s, int(act[w_end - 1])))

        for ep_idx, (s, e) in enumerate(episodes, start=1):
            ep_id = f"{rec_id}_ep{ep_idx}"
            for w_start in range(s, e - window_samples + 1, stride_samples):
                w_end = w_start + window_samples
                if np.any(nan_mask[w_start:w_end]):
                    continue
                rec_windows.append((w_start, w_end, 2, ep_id, np.nan, int(act[w_end - 1])))

        pure_nonfog = valid_nonfog_mask & (~prefog_reserved) & (~invalid_mask)
        for rs, re in _extract_runs(pure_nonfog):
            for w_start in range(rs, re - window_samples + 1, stride_samples):
                w_end = w_start + window_samples
                rec_windows.append((w_start, w_end, 0, "", np.nan, int(act[w_end - 1])))

        if not rec_windows:
            continue

        # Chronological sort within recording
        rec_windows.sort(key=lambda r: r[1])
        w_starts = [r[0] for r in rec_windows]
        acc_segs = [acc[r[0]:r[1]] for r in rec_windows]
        gyro_segs = [gyro[r[0]:r[1]] for r in rec_windows]

        X_acc_all.append(compute_single_sensor_63_features(acc_segs, w_starts, window_samples, stride_samples, fs))
        X_gyro_all.append(compute_single_sensor_63_features(gyro_segs, w_starts, window_samples, stride_samples, fs))
        X_turn_all.append(compute_causal_turning_proxies(gyro_segs, w_starts, stride_samples, fs))

        for w_start, w_end, cls, ep_id, onset_s, act_code in rec_windows:
            y_all.append(cls)
            subj_all.append(subj_str)
            meta_rows.append({
                "participant_id": subj_str,
                "recording_id": rec_id,
                "fog_episode_id": ep_id,
                "window_start_sample": int(w_start),
                "window_end_sample": int(w_end),
                "window_start_sec": w_start / fs,
                "window_end_sec": w_end / fs,
                "fog_onset_sample": onset_s,
                "fog_onset_sec": onset_s / fs if not np.isnan(onset_s) else np.nan,
                "actual_class": cls,
                "activity_code": act_code,
            })

    Xa = np.vstack(X_acc_all)
    Xg = np.vstack(X_gyro_all)
    Xt = np.vstack(X_turn_all)
    X_c = np.hstack([Xa, Xg])
    X_d = np.hstack([Xa, Xg, Xt])
    y_arr = np.asarray(y_all, dtype=int)
    subj_arr_out = np.asarray(subj_all)
    meta_df = pd.DataFrame(meta_rows)

    feat_out = out_dir / "features_exp7.npz"
    meta_out = out_dir / "meta_exp7.csv"
    prov_out = out_dir / "extraction_provenance.json"

    np.savez_compressed(
        feat_out,
        A_Acc_63=Xa,
        B_Gyro_63=Xg,
        C_AccGyro_126=X_c,
        D_AccGyro_Turning_132=X_d,
        y=y_arr,
        subj=subj_arr_out,
    )
    meta_df.to_csv(meta_out, index=False)

    prov = {
        "feature_version": "exp7_v1.1",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset": "FoG-STAR",
        "dataset_source": str(FOGSTAR_FILE),
        "dataset_sha256": sha256_file(FOGSTAR_FILE),
        "code_fingerprint": compute_source_fingerprint([EXP7_DIR]),
        "sampling_rate_hz": fs,
        "sensor": "ankleL_6axis",
        "window_samples": window_samples,
        "stride_samples": stride_samples,
        "horizon_samples": H,
        "n_windows": int(len(y_arr)),
        "n_participants": int(meta_df["participant_id"].nunique()),
        "n_recordings": int(meta_df["recording_id"].nunique()),
        "n_prefog_episodes": int(meta_df[meta_df["actual_class"] == 1]["fog_episode_id"].nunique()),
        "features_sha256": sha256_file(feat_out),
        "meta_sha256": sha256_file(meta_out),
    }
    prov_out.write_text(json.dumps(prov, indent=2), encoding="utf-8")

    write_run_manifest(
        out_dir,
        experiment_id="Exp7_Feature_Extraction",
        config=extraction_cfg,
        inputs={"fogstar_sensor": FOGSTAR_FILE},
        outputs=[feat_out, meta_out, prov_out],
        stages=["extract_features", "save_cache", "record_provenance"],
        status="completed",
        entrypoint="research.experiments.exp7_gyro_turning.exp7_feature_extraction",
    )
    print(f"Saved {len(y_arr)} windows to {out_dir}.", flush=True)
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experiment 7 Feature Extraction")
    parser.add_argument("--output-dir", type=Path, default=None, help="Explicit extraction directory (default: isolated run dir).")
    parser.add_argument("--run-id", type=str, default=None)
    args = parser.parse_args()
    extract_and_save(output_dir=args.output_dir, run_id=args.run_id)
