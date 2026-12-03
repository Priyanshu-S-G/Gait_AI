"""
Gait Guard AI — Python Serial Acquisition Module
Connects to ESP32 over USB Serial, parses and validates $GG telemetry frames,
detects missing sequence numbers and MCU resets, measures empirical sampling jitter,
applies optional static calibration, and logs validated sessions to CSV + JSON metadata.

Telemetry Protocol:
$GG,<seq>,<time_us>,<dt_us>,<missed_sched>,<ax_mg>,<ay_mg>,<az_mg>,<gx_dps>,<gy_dps>,<gz_dps>,<temp_c>*<CS>
"""

import collections
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
import serial
import serial.tools.list_ports

from .calibration import IMUCalibrator
from .session_recorder import SessionRecorder


@dataclass(frozen=True)
class GGTelemetryFrame:
    """Represents a validated $GG telemetry packet from the ESP32 MPU6050."""
    seq: int
    device_time_us: int
    dt_us: int
    missed_sched: int
    ax_mg: float
    ay_mg: float
    az_mg: float
    gx_dps: float
    gy_dps: float
    gz_dps: float
    temp_c: float
    host_time_s: float
    raw_frame: str


def calculate_checksum(payload_body: str) -> int:
    """Computes XOR checksum for characters between '$' and '*'."""
    xor_sum = 0
    start = 1 if payload_body.startswith('$') else 0
    for ch in payload_body[start:]:
        if ch == '*':
            break
        xor_sum ^= ord(ch)
    return xor_sum


def parse_gg_frame(line: str, host_time: Optional[float] = None) -> Optional[GGTelemetryFrame]:
    """
    Parses and validates a raw telemetry line formatted as:
    $GG,<seq>,<time_us>,<dt_us>,<missed_sched>,<ax_mg>,<ay_mg>,<az_mg>,<gx_dps>,<gy_dps>,<gz_dps>,<temp_c>*<CS>
    Returns GGTelemetryFrame if valid, None if invalid or corrupt.
    """
    if host_time is None:
        host_time = time.time()

    clean_line = line.strip()
    if not clean_line.startswith('$GG,') or '*' not in clean_line:
        return None

    try:
        body, cs_hex = clean_line.split('*', 1)
        expected_cs = int(cs_hex, 16)
        actual_cs = calculate_checksum(body)
        if expected_cs != actual_cs:
            return None

        tokens = body.split(',')
        if len(tokens) != 12:
            return None

        return GGTelemetryFrame(
            seq=int(tokens[1]),
            device_time_us=int(tokens[2]),
            dt_us=int(tokens[3]),
            missed_sched=int(tokens[4]),
            ax_mg=float(tokens[5]),
            ay_mg=float(tokens[6]),
            az_mg=float(tokens[7]),
            gx_dps=float(tokens[8]),
            gy_dps=float(tokens[9]),
            gz_dps=float(tokens[10]),
            temp_c=float(tokens[11]),
            host_time_s=host_time,
            raw_frame=clean_line,
        )
    except (ValueError, IndexError):
        return None


def find_available_ports() -> List[Tuple[str, str]]:
    """Returns a list of available serial port names and descriptions."""
    ports = serial.tools.list_ports.comports()
    return [(p.device, p.description) for p in ports]


class SerialAcquisitionClient:
    """
    Thread-safe USB Serial acquisition client for ESP32 MPU6050 stream.
    Features:
    - Dedicated background reading thread (never holds lock during blocking serial/disk I/O).
    - Immutable frame snapshots for UI consumption.
    - Checksum validation, sequence gap detection, and MCU sequence-reset tracking.
    - Optional resting-window IMUCalibrator integration preserving raw + calibrated values.
    - Overwrite-safe CSV + JSON metadata recording via SessionRecorder.
    """

    def __init__(
        self,
        port: Optional[str] = None,
        baudrate: int = 115200,
        timeout: float = 1.0,
        buffer_size: int = 2000,
        output_dir: Optional[Path] = None,
    ):
        self.port = port
        self.baudrate = int(baudrate)
        self.timeout = float(timeout)
        self.buffer_size = int(buffer_size)
        self.output_dir = Path(output_dir) if output_dir else (Path(__file__).resolve().parent.parent / "data" / "acquisitions")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self.serial_conn: Optional[Any] = None
        self.is_running = False
        self._thread: Optional[threading.Thread] = None
        self.last_error: Optional[str] = None

        # Protected data storage
        self.frame_buffer: collections.deque[GGTelemetryFrame] = collections.deque(maxlen=self.buffer_size)
        self.session_frames: List[GGTelemetryFrame] = []
        self.intervals_us: List[int] = []

        # Protected metrics & statistics
        self.total_frames_received = 0
        self.total_corrupt_frames = 0
        self.total_serial_dropped_samples = 0
        self.total_seq_resets = 0
        self.last_seq: Optional[int] = None
        self.last_reported_sched_misses = 0
        self.session_start_time: Optional[float] = None

        # Calibration state
        self.calibrator = IMUCalibrator()
        self.calibration_enabled = False
        self.calibration_target_axis = "az"
        self.calibration_summary: Dict[str, Any] = {}

        # Recording state
        self._recorder: Optional[SessionRecorder] = None
        self.csv_file_path: Optional[Path] = None
        self.meta_file_path: Optional[Path] = None
        self.last_recording_meta: Optional[Dict[str, Any]] = None

        # Listeners / callbacks
        self.callbacks: List[Callable[[GGTelemetryFrame], None]] = []

    def register_callback(self, cb: Callable[[GGTelemetryFrame], None]):
        """Registers a listener called when a valid frame arrives."""
        with self._lock:
            self.callbacks.append(cb)

    def connect(self, port: Optional[str] = None, baudrate: Optional[int] = None) -> bool:
        """Connects to the specified serial port or auto-detects one."""
        with self._lock:
            if port:
                self.port = port.strip()
            if baudrate is not None:
                self.baudrate = int(baudrate)

            target_port = self.port
            if not target_port:
                available = find_available_ports()
                if not available:
                    self.last_error = "No serial ports detected"
                    return False
                target_port = available[0][0]
                self.port = target_port

        try:
            conn = serial.Serial(
                port=target_port,
                baudrate=self.baudrate,
                timeout=self.timeout,
            )
            with self._lock:
                self.serial_conn = conn
                self.last_error = None
            return True
        except (serial.SerialException, OSError) as exc:
            with self._lock:
                self.serial_conn = None
                self.last_error = str(exc)
            return False

    def is_connected(self) -> bool:
        """Returns True if serial port is currently open."""
        with self._lock:
            return bool(self.serial_conn is not None and getattr(self.serial_conn, "is_open", False))

    def _reset_stream_counters(self) -> None:
        with self._lock:
            self.frame_buffer.clear()
            self.session_frames.clear()
            self.intervals_us.clear()
            self.total_frames_received = 0
            self.total_corrupt_frames = 0
            self.total_serial_dropped_samples = 0
            self.total_seq_resets = 0
            self.last_reported_sched_misses = 0
            self.last_seq = None
            self.session_start_time = time.time()

    def start_stream(self) -> bool:
        """Starts background UART streaming without necessarily opening a CSV recording."""
        with self._lock:
            if self.is_running:
                return True
            if not self.is_connected():
                if not self.connect():
                    return False
            self._reset_stream_counters()
            self.is_running = True
            self.last_error = None
            thread = threading.Thread(target=self._read_loop, daemon=True)
            self._thread = thread
        thread.start()
        return True

    def start_recording(
        self,
        session_id: Optional[str] = None,
        user_metadata: Optional[Dict[str, Any]] = None,
        allow_auto_suffix: bool = True,
    ) -> Path:
        """Starts an overwrite-safe CSV + JSON metadata recording session."""
        with self._lock:
            if self._recorder is not None:
                raise RuntimeError("A recording session is already active.")
            cal_info = self.get_calibration_info()
            port = self.port
            baudrate = self.baudrate

        recorder = SessionRecorder(
            output_dir=self.output_dir,
            session_id=session_id,
            port=port,
            baudrate=baudrate,
            calibration_info=cal_info,
            user_metadata=user_metadata,
            allow_auto_suffix=allow_auto_suffix,
        )
        with self._lock:
            self._recorder = recorder
            self.csv_file_path = recorder.csv_path
            self.meta_file_path = recorder.meta_path
        return recorder.csv_path

    def stop_recording(self, status: str = "COMPLETED") -> Optional[Dict[str, Any]]:
        """Stops and flushes any active recording session outside the lock."""
        with self._lock:
            recorder = self._recorder
            self._recorder = None
            if recorder is None:
                return None
            stats = self.get_statistics()
            recorder.calibration_info = self.get_calibration_info()

        meta = recorder.close(status=status, stats=stats, now_monotonic=time.monotonic())
        with self._lock:
            self.last_recording_meta = meta
        return meta

    def start_acquisition(self, session_name: Optional[str] = None) -> bool:
        """Backwards-compatible helper: starts live streaming AND CSV session recording."""
        if not self.start_stream():
            return False
        try:
            self.start_recording(session_id=session_name)
        except Exception as exc:
            with self._lock:
                self.last_error = str(exc)
            self.stop_stream()
            return False
        return True

    def _ingest_line(self, line_str: str) -> None:
        """Parses and processes one telemetry line (used by _read_loop and unit tests)."""
        if not line_str or line_str.startswith('#'):
            return

        frame = parse_gg_frame(line_str)
        if frame is None:
            with self._lock:
                self.total_corrupt_frames += 1
            return

        with self._lock:
            if self.last_seq is not None:
                if frame.seq < self.last_seq:
                    # ESP32 rebooted / sequence reset
                    self.total_seq_resets += 1
                elif frame.seq > self.last_seq + 1:
                    self.total_serial_dropped_samples += (frame.seq - (self.last_seq + 1))

            self.last_seq = frame.seq
            self.last_reported_sched_misses = frame.missed_sched
            self.total_frames_received += 1
            self.intervals_us.append(frame.dt_us)
            self.frame_buffer.append(frame)
            self.session_frames.append(frame)

            recorder = self._recorder
            use_cal = self.calibration_enabled and self.calibrator.is_calibrated
            cal_vals = (
                self.calibrator.apply_calibration(
                    frame.ax_mg, frame.ay_mg, frame.az_mg,
                    frame.gx_dps, frame.gy_dps, frame.gz_dps,
                )
                if use_cal
                else None
            )
            callbacks = list(self.callbacks)

        if recorder is not None:
            try:
                recorder.write_frame(frame, calibrated_values=cal_vals, now_monotonic=time.monotonic())
            except OSError as exc:
                with self._lock:
                    self.last_error = f"Recording write error: {exc}"

        for cb in callbacks:
            try:
                cb(frame)
            except Exception:
                pass

    def _read_loop(self) -> None:
        """Worker thread loop reading lines from UART without holding lock on I/O."""
        disconnected_error: Optional[str] = None
        while True:
            with self._lock:
                running = self.is_running
                conn = self.serial_conn
            if not running or conn is None or not getattr(conn, "is_open", False):
                break

            try:
                raw_line = conn.readline()
                if not raw_line:
                    continue
                line_str = raw_line.decode("utf-8", errors="replace").strip() if isinstance(raw_line, (bytes, bytearray)) else str(raw_line).strip()
                self._ingest_line(line_str)
            except (serial.SerialException, OSError) as exc:
                disconnected_error = str(exc) or "Serial connection dropped"
                break

        with self._lock:
            self.is_running = False
            if disconnected_error:
                self.last_error = disconnected_error
            has_recorder = self._recorder is not None

        if has_recorder:
            stop_status = "STOPPED_ON_DISCONNECT" if disconnected_error else "COMPLETED"
            self.stop_recording(status=stop_status)

    def stop_stream(self) -> None:
        """Stops the background UART reading thread cleanly."""
        with self._lock:
            self.is_running = False
            thread = self._thread
            self._thread = None

        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)

    def stop_acquisition(self) -> None:
        """Stops reading thread and flushes/closes any active recording."""
        self.stop_stream()
        self.stop_recording(status="COMPLETED")

    def disconnect(self) -> None:
        """Closes active recording, stops streaming, and closes serial port safely."""
        self.stop_acquisition()
        with self._lock:
            conn = self.serial_conn
            self.serial_conn = None
        if conn is not None and getattr(conn, "is_open", False):
            try:
                conn.close()
            except Exception:
                pass

    def reconnect(self, port: Optional[str] = None, restart_stream: bool = True) -> bool:
        """Cleanly disconnects and re-establishes the serial connection."""
        self.disconnect()
        ok = self.connect(port=port)
        if ok and restart_stream:
            return self.start_stream()
        return ok

    # ------------------------------------------------------------------
    # Thread-Safe Snapshots & Calibration Helpers
    # ------------------------------------------------------------------
    def get_recent_frames(self, max_frames: int = 256) -> List[GGTelemetryFrame]:
        """Returns an immutable list snapshot of the most recent frames."""
        with self._lock:
            if max_frames <= 0:
                return []
            frames = list(self.frame_buffer)
        return frames[-max_frames:]

    def get_recent_records(self, max_frames: int = 256) -> List[Dict[str, Any]]:
        """Returns recent frames with both raw and calibrated values for UI plotting."""
        frames = self.get_recent_frames(max_frames=max_frames)
        with self._lock:
            cal_active = self.calibration_enabled and self.calibrator.is_calibrated
            calibrator = self.calibrator

        records: List[Dict[str, Any]] = []
        for f in frames:
            if cal_active:
                c_ax, c_ay, c_az, c_gx, c_gy, c_gz = calibrator.apply_calibration(
                    f.ax_mg, f.ay_mg, f.az_mg, f.gx_dps, f.gy_dps, f.gz_dps
                )
            else:
                c_ax, c_ay, c_az, c_gx, c_gy, c_gz = (
                    f.ax_mg, f.ay_mg, f.az_mg, f.gx_dps, f.gy_dps, f.gz_dps
                )
            records.append({
                "seq": f.seq,
                "device_time_s": f.device_time_us / 1_000_000.0,
                "ax_mg_raw": f.ax_mg,
                "ay_mg_raw": f.ay_mg,
                "az_mg_raw": f.az_mg,
                "gx_dps_raw": f.gx_dps,
                "gy_dps_raw": f.gy_dps,
                "gz_dps_raw": f.gz_dps,
                "ax_mg_cal": c_ax,
                "ay_mg_cal": c_ay,
                "az_mg_cal": c_az,
                "gx_dps_cal": c_gx,
                "gy_dps_cal": c_gy,
                "gz_dps_cal": c_gz,
                "temp_c": f.temp_c,
                "host_time_s": f.host_time_s,
            })
        return records

    def calibrate_from_recent(
        self,
        n_samples: int = 128,
        target_gravity_axis: str = "az",
        target_gravity_mg: float = 1000.0,
    ) -> Dict[str, Any]:
        """Computes static IMU biases from the most recent resting frames."""
        frames = self.get_recent_frames(max_frames=n_samples)
        if len(frames) < 16:
            raise ValueError(f"Need at least 16 resting frames for calibration (have {len(frames)}).")

        df = pd.DataFrame([
            {
                "ax_mg": f.ax_mg,
                "ay_mg": f.ay_mg,
                "az_mg": f.az_mg,
                "gx_dps": f.gx_dps,
                "gy_dps": f.gy_dps,
                "gz_dps": f.gz_dps,
            }
            for f in frames
        ])
        cal = IMUCalibrator()
        summary = cal.compute_from_dataframe(
            df,
            target_gravity_axis=target_gravity_axis,
            target_gravity_mg=target_gravity_mg,
        )
        with self._lock:
            self.calibrator = cal
            self.calibration_enabled = True
            self.calibration_target_axis = target_gravity_axis
            self.calibration_summary = summary
        return summary

    def set_calibration_enabled(self, enabled: bool) -> None:
        with self._lock:
            self.calibration_enabled = bool(enabled)

    def get_calibration_info(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.calibration_enabled,
                "is_calibrated": self.calibrator.is_calibrated,
                "target_gravity_axis": self.calibration_target_axis,
                "accel_bias_mg": [round(float(x), 3) for x in self.calibrator.accel_bias_mg],
                "gyro_bias_dps": [round(float(x), 4) for x in self.calibrator.gyro_bias_dps],
                "summary": dict(self.calibration_summary),
            }

    def get_recording_status(self) -> Dict[str, Any]:
        with self._lock:
            rec = self._recorder
            if rec is None:
                return {
                    "is_recording": False,
                    "session_id": None,
                    "sample_count": 0,
                    "duration_s": 0.0,
                    "csv_path": str(self.csv_file_path) if self.csv_file_path else None,
                    "meta_path": str(self.meta_file_path) if self.meta_file_path else None,
                    "last_meta": self.last_recording_meta,
                }
            dur = (time.monotonic() - rec.start_monotonic) if rec.start_monotonic is not None else 0.0
            return {
                "is_recording": True,
                "session_id": rec.session_id,
                "sample_count": rec.sample_count,
                "duration_s": round(dur, 2),
                "csv_path": str(rec.csv_path),
                "meta_path": str(rec.meta_path),
                "last_meta": self.last_recording_meta,
            }

    def get_statistics(self) -> dict:
        """Returns empirical sampling metrics, distinguishing scheduler misses from transport drops."""
        with self._lock:
            duration_s = (time.time() - self.session_start_time) if self.session_start_time else 0.0
            intervals = list(self.intervals_us)
            total_rx = self.total_frames_received
            total_corrupt = self.total_corrupt_frames
            total_drops = self.total_serial_dropped_samples
            total_resets = self.total_seq_resets
            sched_misses = self.last_reported_sched_misses
            csv_path = str(self.csv_file_path) if self.csv_file_path else None

        n = len(intervals)
        if n > 1:
            eval_intervals = intervals[1:]
            mean_dt_us = sum(eval_intervals) / len(eval_intervals)
            min_dt_us = min(eval_intervals)
            max_dt_us = max(eval_intervals)
            variance = sum((x - mean_dt_us) ** 2 for x in eval_intervals) / len(eval_intervals)
            std_dt_us = variance ** 0.5
            effective_hz = (1_000_000.0 / mean_dt_us) if mean_dt_us > 0 else 0.0
        else:
            mean_dt_us = min_dt_us = max_dt_us = std_dt_us = effective_hz = 0.0

        return {
            "duration_s": round(duration_s, 2),
            "total_frames_received": total_rx,
            "total_corrupt_frames": total_corrupt,
            "serial_transport_drops": total_drops,
            "sequence_resets": total_resets,
            "esp32_scheduler_missed_periods": sched_misses,
            "target_interval_us": 15625,
            "mean_interval_us": round(mean_dt_us, 1),
            "std_interval_us": round(std_dt_us, 1),
            "min_interval_us": min_dt_us,
            "max_interval_us": max_dt_us,
            "effective_sampling_rate_hz": round(effective_hz, 2),
            "csv_path": csv_path,
        }

    def get_status(self) -> Dict[str, Any]:
        """Returns combined connection, streaming, recording, and error status."""
        with self._lock:
            return {
                "connected": self.is_connected(),
                "streaming": self.is_running,
                "port": self.port,
                "baudrate": self.baudrate,
                "last_error": self.last_error,
                "recording": self.get_recording_status(),
                "calibration": self.get_calibration_info(),
            }
