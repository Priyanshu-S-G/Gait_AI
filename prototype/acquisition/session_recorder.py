"""
Gait Guard AI — Overwrite-Safe Acquisition Session Recorder
Writes raw and calibrated 6-axis IMU telemetry to timestamped CSV files
alongside a structured JSON metadata sidecar, with safe flushing and closure.
"""

import datetime
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


CSV_HEADER = (
    "seq,device_time_us,dt_us,missed_sched,"
    "ax_mg_raw,ay_mg_raw,az_mg_raw,"
    "gx_dps_raw,gy_dps_raw,gz_dps_raw,"
    "ax_mg_cal,ay_mg_cal,az_mg_cal,"
    "gx_dps_cal,gy_dps_cal,gz_dps_cal,"
    "temp_c,host_time_s\n"
)


def _resolve_unique_paths(
    output_dir: Path,
    session_id: Optional[str] = None,
    allow_auto_suffix: bool = True,
) -> Tuple[str, Path, Path]:
    """
    Generates collision-safe CSV and metadata JSON paths inside output_dir.
    Never overwrites an existing session file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    if not session_id or not session_id.strip():
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"mpu6050_session_{ts}"
    else:
        safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in session_id.strip())
        base_name = safe.strip("_") or f"mpu6050_session_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

    if base_name.lower().endswith(".csv"):
        base_name = base_name[:-4]

    csv_path = output_dir / f"{base_name}.csv"
    meta_path = output_dir / f"{base_name}_meta.json"

    if csv_path.exists() or meta_path.exists():
        if not allow_auto_suffix:
            raise FileExistsError(f"Recording file already exists: {csv_path}")
        idx = 1
        while True:
            candidate = f"{base_name}_{idx:03d}"
            c_csv = output_dir / f"{candidate}.csv"
            c_meta = output_dir / f"{candidate}_meta.json"
            if not c_csv.exists() and not c_meta.exists():
                return candidate, c_csv, c_meta
            idx += 1

    return base_name, csv_path, meta_path


class SessionRecorder:
    """
    Manages a single physical IMU recording session (CSV + JSON metadata sidecar).
    Designed so callers write individual rows outside shared acquisition locks.
    """

    def __init__(
        self,
        output_dir: Path,
        session_id: Optional[str] = None,
        port: Optional[str] = None,
        baudrate: int = 115200,
        calibration_info: Optional[Dict[str, Any]] = None,
        user_metadata: Optional[Dict[str, Any]] = None,
        allow_auto_suffix: bool = True,
    ):
        self.output_dir = Path(output_dir)
        self.session_id, self.csv_path, self.meta_path = _resolve_unique_paths(
            self.output_dir, session_id=session_id, allow_auto_suffix=allow_auto_suffix
        )
        self.port = port
        self.baudrate = int(baudrate)
        self.calibration_info = calibration_info or {}
        self.user_metadata = user_metadata or {}

        self.start_time_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.end_time_iso: Optional[str] = None
        self.start_monotonic: Optional[float] = None
        self.sample_count = 0
        self.status = "RECORDING"
        self._handle = open(self.csv_path, "w", encoding="utf-8", buffering=1)
        self._handle.write(CSV_HEADER)
        self._handle.flush()
        self._write_metadata(stats={})

    def write_frame(
        self,
        frame: Any,
        calibrated_values: Optional[Tuple[float, float, float, float, float, float]] = None,
        now_monotonic: Optional[float] = None,
    ) -> None:
        """Writes one validated frame with raw and optional calibrated columns."""
        if self._handle is None or self._handle.closed:
            return
        if self.start_monotonic is None and now_monotonic is not None:
            self.start_monotonic = now_monotonic

        if calibrated_values is not None:
            c_ax, c_ay, c_az, c_gx, c_gy, c_gz = calibrated_values
            cal_str = f"{c_ax:.2f},{c_ay:.2f},{c_az:.2f},{c_gx:.2f},{c_gy:.2f},{c_gz:.2f}"
        else:
            cal_str = ",,,,,"

        line = (
            f"{frame.seq},{frame.device_time_us},{frame.dt_us},{frame.missed_sched},"
            f"{frame.ax_mg:.2f},{frame.ay_mg:.2f},{frame.az_mg:.2f},"
            f"{frame.gx_dps:.2f},{frame.gy_dps:.2f},{frame.gz_dps:.2f},"
            f"{cal_str},{frame.temp_c:.2f},{frame.host_time_s:.6f}\n"
        )
        self._handle.write(line)
        self.sample_count += 1

    def close(
        self,
        status: str = "COMPLETED",
        stats: Optional[Dict[str, Any]] = None,
        now_monotonic: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Flushes and closes the CSV file and writes final metadata JSON."""
        if self._handle is not None and not self._handle.closed:
            try:
                self._handle.flush()
                os.fsync(self._handle.fileno())
            except OSError:
                pass
            try:
                self._handle.close()
            except OSError:
                pass
        self._handle = None

        if self.end_time_iso is None:
            self.end_time_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.status = status
        duration_s = 0.0
        if self.start_monotonic is not None and now_monotonic is not None:
            duration_s = max(0.0, now_monotonic - self.start_monotonic)
        return self._write_metadata(stats=stats or {}, duration_s=duration_s)

    def _write_metadata(self, stats: Dict[str, Any], duration_s: float = 0.0) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "session_id": self.session_id,
            "csv_path": str(self.csv_path),
            "port": self.port,
            "baudrate": self.baudrate,
            "start_time_utc": self.start_time_iso,
            "end_time_utc": self.end_time_iso,
            "duration_s": round(duration_s, 3),
            "sample_count": self.sample_count,
            "calibration": self.calibration_info,
            "statistics": stats,
            "user_metadata": self.user_metadata,
            "status": self.status,
        }
        tmp_path = self.meta_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.meta_path)
        return payload
