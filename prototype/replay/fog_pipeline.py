"""
Gait Guard AI — Replay Pipeline Core
Encapsulates DAPHNET data loading, feature extraction, and baseline Random Forest training.
Reuses the exact preprocessing, windowing, and classifier configuration from app.py.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

DAPHNET_SAMPLING_RATE = 64  # Hz
DAPHNET_CHANNELS = [
    'time_ms',
    'ankle_fwd', 'ankle_vert', 'ankle_lat',
    'thigh_fwd', 'thigh_vert', 'thigh_lat',
    'trunk_fwd', 'trunk_vert', 'trunk_lat',
    'annotation'
]
ANKLE_CHANNELS = ['ankle_fwd', 'ankle_vert', 'ankle_lat']


def locate_daphnet_file(filename: str = "S01R01.txt") -> Path:
    """Finds a DAPHNET text file in the local data directory."""
    candidates = [
        Path(__file__).resolve().parent.parent / "data" / "daphnet" / "dataset_fog_release" / "dataset" / filename,
        Path(__file__).resolve().parent.parent / "data" / "daphnet" / "dataset" / filename,
        Path(__file__).resolve().parent.parent / "data" / "daphnet" / filename,
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"DAPHNET recording {filename} not found in candidates.")


def load_daphnet_recording(file_path: Path | str) -> pd.DataFrame:
    """Loads a raw DAPHNET text file into a structured DataFrame with seconds timestamps."""
    p = Path(file_path)
    df = pd.read_csv(p, sep=r'\s+', header=None)
    df.columns = DAPHNET_CHANNELS[:df.shape[1]]
    df['time_s'] = df['time_ms'] / 1000.0
    return df


def extract_window_features(seg_arr: np.ndarray) -> np.ndarray:
    """
    Extracts the exact 6 statistical time-domain features per channel used in app.py:
    1. mean
    2. std
    3. min
    4. max
    5. rms (sqrt(mean(s^2)))
    6. mean absolute difference (mean(|diff(s)|))
    For 3 ankle channels, returns a 1D array of 18 features.
    """
    feats = []
    n_channels = seg_arr.shape[1]
    for j in range(n_channels):
        s = seg_arr[:, j]
        diff_s = np.abs(np.diff(s)) if len(s) > 1 else np.array([0.0])
        feats.extend([
            float(np.mean(s)),
            float(np.std(s)),
            float(np.min(s)),
            float(np.max(s)),
            float(np.sqrt(np.mean(s * s))),
            float(np.mean(diff_s))
        ])
    return np.asarray(feats, dtype=np.float64)


def extract_dataset_windows(df: pd.DataFrame, signal_cols: list[str] = ANKLE_CHANNELS,
                            window: int = 128, step: int = 64,
                            exclude_val: int = 0, positive_val: int = 2):
    """
    Extracts sliding windows from a complete recording dataframe.
    - Purges any window containing unannotated samples (exclude_val).
    - Assigns positive label (1) if any sample in the window matches positive_val (2).
    """
    arr = df[signal_cols].apply(pd.to_numeric, errors='coerce').to_numpy()
    lab = pd.to_numeric(df['annotation'], errors='coerce').fillna(0).to_numpy().astype(int)
    time_s = df['time_s'].to_numpy()
    
    rows, labels, starts, win_times = [], [], [], []
    for start in range(0, len(df) - window + 1, step):
        seg_lab = lab[start:start + window]
        if exclude_val is not None and np.any(seg_lab == exclude_val):
            continue
        seg = arr[start:start + window]
        if not np.isfinite(seg).all():
            continue
            
        feat = extract_window_features(seg)
        rows.append(feat)
        labels.append(int(np.any(seg_lab == positive_val)))
        starts.append(start)
        win_times.append(time_s[start])
        
    return np.asarray(rows), np.asarray(labels), np.asarray(starts), np.asarray(win_times)


class DaphnetFogClassifier:
    """
    Baseline Random Forest classifier trained on S01R01 using ankle accelerometer channels.
    Matches the exact app.py hyperparameters:
    RandomForestClassifier(n_estimators=150, class_weight='balanced', random_state=42, min_samples_leaf=2)
    """
    def __init__(self, train_recording: str = "S01R01.txt", window_sec: float = 2.0, overlap_pct: float = 50.0):
        self.train_recording = train_recording
        self.window_sec = window_sec
        self.overlap_pct = overlap_pct
        self.window = int(window_sec * DAPHNET_SAMPLING_RATE)
        self.step = int(self.window * (1.0 - overlap_pct / 100.0))
        self.signal_cols = ANKLE_CHANNELS
        self.model = RandomForestClassifier(
            n_estimators=150,
            class_weight='balanced',
            random_state=42,
            min_samples_leaf=2
        )
        self.is_trained = False
        self.train_metrics = {}

    def fit_baseline(self):
        """Loads train recording (S01R01) and trains the Random Forest classifier."""
        train_path = locate_daphnet_file(self.train_recording)
        df_train = load_daphnet_recording(train_path)
        X_tr, y_tr, _, _ = extract_dataset_windows(
            df_train,
            signal_cols=self.signal_cols,
            window=self.window,
            step=self.step,
            exclude_val=0,
            positive_val=2
        )
        self.model.fit(X_tr, y_tr)
        self.is_trained = True
        self.train_metrics = {
            'train_recording': self.train_recording,
            'train_windows': len(X_tr),
            'train_fog_windows': int(np.sum(y_tr)),
            'train_nonfog_windows': int(len(y_tr) - np.sum(y_tr)),
            'features_count': X_tr.shape[1],
            'classes': list(self.model.classes_)
        }
        return self.train_metrics

    def predict_window(self, seg_arr: np.ndarray) -> tuple[int, float]:
        """
        Runs inference on a single raw window segment (e.g. shape [128, 3]).
        Returns (predicted_class, fog_probability).
        """
        if not self.is_trained:
            self.fit_baseline()
        feat = extract_window_features(seg_arr).reshape(1, -1)
        pred = int(self.model.predict(feat)[0])
        prob = float(self.model.predict_proba(feat)[0, 1]) if len(self.model.classes_) == 2 else float(pred)
        return pred, prob
