"""
Gait Guard AI — Continuous DAPHNET Replay Engine
Replays recorded 64 Hz 3-axis ankle accelerometer data, feeds sliding windows into the
trained Random Forest baseline model, executes inference, triggers MQTT transitions,
and logs every event to a structured session log.
"""

import time
import datetime
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

from .fog_pipeline import (
    DAPHNET_SAMPLING_RATE,
    ANKLE_CHANNELS,
    load_daphnet_recording,
    locate_daphnet_file,
    DaphnetFogClassifier
)
from .mqtt_manager import MqttActuatorClient, CMD_FOG, CMD_CLEAR


class ReplayEngine:
    """
    Continuous 64 Hz sample-by-sample replay engine with windowed inference and MQTT actuation.
    """
    def __init__(
        self,
        classifier: DaphnetFogClassifier,
        mqtt_client: MqttActuatorClient,
        replay_recording: str = "S01R02.txt",
        window_sec: float = 2.0,
        overlap_pct: float = 50.0,
        initial_sample: int = 33800,
        log_dir: Optional[Path] = None
    ):
        self.classifier = classifier
        self.mqtt = mqtt_client
        self.replay_recording = replay_recording
        self.window_sec = window_sec
        self.overlap_pct = overlap_pct
        
        self.window_samples = int(window_sec * DAPHNET_SAMPLING_RATE)
        self.step_samples = int(self.window_samples * (1.0 - overlap_pct / 100.0))
        
        # Recording data cache
        self.df_recording: Optional[pd.DataFrame] = None
        self.accel_arr: Optional[np.ndarray] = None
        self.labels_arr: Optional[np.ndarray] = None
        self.times_arr: Optional[np.ndarray] = None
        self.total_samples = 0
        
        # State tracking
        self.current_idx = 0
        self.is_running = False
        self.is_paused = False
        self.is_finished = False
        self.samples_since_last_window = 0
        self.prev_prediction: Optional[int] = None
        
        # Real-time monitoring buffers
        self.live_buffer_samples = 256  # 4 seconds display buffer
        self.history_accel = np.zeros((self.live_buffer_samples, 3))
        self.history_time = np.zeros(self.live_buffer_samples)
        
        # Session metrics
        self.last_window_data = {
            'window_start_sec': 0.0,
            'window_end_sec': 0.0,
            'prediction': 0,
            'prediction_label': 'Non-FoG',
            'fog_probability': 0.0,
            'ground_truth_code': 1,
            'ground_truth_label': 'Non-FoG',
            'mqtt_command': None,
            'mqtt_status': 'INIT'
        }
        
        # Logging
        self.log_dir = log_dir or (Path(__file__).resolve().parent / "outputs")
        self.session_log = []
        
        self.load_recording(self.replay_recording, start_sample=initial_sample)

    def load_recording(self, recording_filename: str, start_sample: int = 0):
        """Loads and prepares the replay recording."""
        self.replay_recording = recording_filename
        rec_path = locate_daphnet_file(recording_filename)
        self.df_recording = load_daphnet_recording(rec_path)
        self.accel_arr = self.df_recording[ANKLE_CHANNELS].apply(pd.to_numeric, errors='coerce').to_numpy()
        self.labels_arr = pd.to_numeric(self.df_recording['annotation'], errors='coerce').fillna(0).to_numpy().astype(int)
        self.times_arr = self.df_recording['time_s'].to_numpy()
        self.total_samples = len(self.df_recording)
        self.reset(start_sample=start_sample)

    def reset(self, start_sample: int = 0):
        """Resets replay state to a specified starting sample index."""
        self.current_idx = max(0, min(start_sample, self.total_samples - 1))
        self.is_running = False
        self.is_paused = False
        self.is_finished = False
        self.samples_since_last_window = 0
        self.prev_prediction = None
        self.session_log = []
        
        # Seed display buffer with recent historical data around the start sample
        buf_start = max(0, self.current_idx - self.live_buffer_samples)
        buf_slice = self.accel_arr[buf_start:self.current_idx]
        time_slice = self.times_arr[buf_start:self.current_idx]
        
        self.history_accel = np.zeros((self.live_buffer_samples, 3))
        self.history_time = np.zeros(self.live_buffer_samples)
        if len(buf_slice) > 0:
            self.history_accel[-len(buf_slice):] = buf_slice
            self.history_time[-len(time_slice):] = time_slice

        # Deactivate actuator on reset
        self.mqtt.send_clear_on_stop()

        # Reset last window data to default Non-FoG
        curr_t = float(self.times_arr[self.current_idx]) if (self.times_arr is not None and len(self.times_arr) > self.current_idx) else 0.0
        self.last_window_data = {
            'window_start_sec': curr_t,
            'window_end_sec': curr_t,
            'prediction': 0,
            'prediction_label': 'Non-FoG',
            'fog_probability': 0.0,
            'ground_truth_code': 1,
            'ground_truth_label': 'Non-FoG',
            'mqtt_command': None,
            'mqtt_status': 'INIT'
        }

    def start(self, start_sample: Optional[int] = None):
        """Starts playback from the current position or specified sample."""
        if start_sample is not None:
            self.reset(start_sample)
        self.is_running = True
        self.is_paused = False
        self.is_finished = False

    def pause(self):
        """Pauses playback and clears actuator alerts to avoid stale buzzing."""
        self.is_paused = True
        self.mqtt.send_clear_on_stop()

    def resume(self):
        """Resumes playback from the current position."""
        if self.is_running:
            self.is_paused = False
            # Restore alert state if currently in a FoG prediction
            if self.prev_prediction == 1:
                self.mqtt.handle_transition(1)

    def stop(self):
        """Stops playback and sends a CLEAR command to the actuator."""
        self.is_running = False
        self.is_paused = False
        self.prev_prediction = None
        self.mqtt.send_clear_on_stop()
        if self.last_window_data:
            self.last_window_data['prediction'] = 0
            self.last_window_data['prediction_label'] = 'Non-FoG'
            self.last_window_data['fog_probability'] = 0.0

    def step_chunk(self, n_samples: int = 4) -> dict:
        """
        Advances the replay by n_samples.
        Evaluates sliding window inference when a step boundary is reached.
        Returns the updated state dictionary.
        """
        if not self.is_running or self.is_paused or self.is_finished:
            return self.get_status()

        end_idx = min(self.current_idx + n_samples, self.total_samples)
        actual_added = end_idx - self.current_idx
        if actual_added <= 0:
            self.is_finished = True
            self.is_running = False
            self.mqtt.send_clear_on_stop()
            return self.get_status()

        # Update circular display buffer
        new_accel = self.accel_arr[self.current_idx:end_idx]
        new_time = self.times_arr[self.current_idx:end_idx]
        self.history_accel = np.roll(self.history_accel, -actual_added, axis=0)
        self.history_accel[-actual_added:] = new_accel
        self.history_time = np.roll(self.history_time, -actual_added)
        self.history_time[-actual_added:] = new_time

        self.current_idx = end_idx
        self.samples_since_last_window += actual_added

        # Check if a new window step has completed
        if self.current_idx >= self.window_samples and self.samples_since_last_window >= self.step_samples:
            self.samples_since_last_window = 0
            self._evaluate_current_window()

        if self.current_idx >= self.total_samples:
            self.is_finished = True
            self.is_running = False
            self.mqtt.send_clear_on_stop()

        return self.get_status()

    def _evaluate_current_window(self):
        """Runs feature extraction and inference on the most recent window."""
        win_start = self.current_idx - self.window_samples
        win_end = self.current_idx
        
        seg_accel = self.accel_arr[win_start:win_end]
        seg_labels = self.labels_arr[win_start:win_end]
        
        win_start_time = float(self.times_arr[win_start])
        win_end_time = float(self.times_arr[win_end - 1])
        
        # Ground-truth reference:
        if np.any(seg_labels == 0):
            gt_code = 0
            gt_label = "Excluded (Rest/Setup)"
        elif np.any(seg_labels == 2):
            gt_code = 2
            gt_label = "FoG Event"
        else:
            gt_code = 1
            gt_label = "Non-FoG Walking"

        # Model inference using the exact 18-feature Random Forest baseline
        pred, prob = self.classifier.predict_window(seg_accel)
        pred_label = "FoG Detected" if pred == 1 else "Non-FoG"

        # MQTT State-Transition Publishing
        did_publish, cmd_sent = self.mqtt.handle_transition(pred)
        
        if did_publish:
            mqtt_status = f"PUBLISHED '{cmd_sent}'"
            self.prev_prediction = pred
        elif not self.mqtt.is_connected:
            mqtt_status = f"DISCONNECTED (Pending '{cmd_sent or self.mqtt.confirmed_actuator_state}')"
        elif cmd_sent is not None:
            mqtt_status = f"FAILED: {self.mqtt.last_error}"
        else:
            mqtt_status = f"UNCHANGED ({self.mqtt.confirmed_actuator_state})"
            self.prev_prediction = pred

        # Update last window stats
        self.last_window_data = {
            'window_start_sec': win_start_time,
            'window_end_sec': win_end_time,
            'prediction': pred,
            'prediction_label': pred_label,
            'fog_probability': prob,
            'ground_truth_code': gt_code,
            'ground_truth_label': gt_label,
            'mqtt_command': cmd_sent,
            'mqtt_status': mqtt_status
        }

        # Append to session log
        log_entry = {
            'wall_clock_time': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            'recording_id': self.replay_recording,
            'recording_relative_time_sec': round(win_end_time, 3),
            'window_start_sec': round(win_start_time, 3),
            'window_end_sec': round(win_end_time, 3),
            'model_prediction': pred,
            'model_prediction_label': pred_label,
            'fog_probability': round(prob, 4),
            'reference_label_code': gt_code,
            'reference_label_str': gt_label,
            'mqtt_command': cmd_sent or 'NONE',
            'mqtt_status': mqtt_status
        }
        self.session_log.append(log_entry)

    def get_status(self) -> dict:
        """Returns the full engine status for UI rendering."""
        curr_time = float(self.times_arr[self.current_idx - 1]) if self.current_idx > 0 else 0.0
        return {
            'is_running': self.is_running,
            'is_paused': self.is_paused,
            'is_finished': self.is_finished,
            'current_sample': self.current_idx,
            'total_samples': self.total_samples,
            'progress_pct': (self.current_idx / self.total_samples * 100.0) if self.total_samples else 0.0,
            'current_time_sec': curr_time,
            'last_window': self.last_window_data,
            'mqtt_connected': self.mqtt.is_connected,
            'mqtt_publish_count': self.mqtt.publish_count,
            'mqtt_last_command': self.mqtt.confirmed_actuator_state,
            'history_accel': self.history_accel,
            'history_time': self.history_time,
            'session_log_count': len(self.session_log)
        }

    def export_session_log_df(self) -> pd.DataFrame:
        """Returns the session log as a pandas DataFrame."""
        if not self.session_log:
            return pd.DataFrame(columns=[
                'wall_clock_time', 'recording_id', 'recording_relative_time_sec',
                'window_start_sec', 'window_end_sec', 'model_prediction',
                'model_prediction_label', 'fog_probability', 'reference_label_code',
                'reference_label_str', 'mqtt_command', 'mqtt_status'
            ])
        return pd.DataFrame(self.session_log)

    def save_session_log_csv(self, filename: Optional[str] = None) -> Path:
        """Saves session log to CSV."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if filename is None:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"replay_session_log_{ts}.csv"
        out_path = self.log_dir / filename
        df = self.export_session_log_df()
        df.to_csv(out_path, index=False)
        return out_path
