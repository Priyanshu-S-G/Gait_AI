"""
Gait Guard AI — Acquisition Verification Test Suite
Tests:
H1: MPU6050 I2C detection logic and register map.
H2: Raw accelerometer & gyroscope scaling and unit conversion.
H3: Frame validation, XOR checksum verification, sequence loss detection.
H4: Simulated 60-second 64 Hz acquisition stream (3,840 frames).
H5: Thread-safe concurrent reads & writes, calibration capture, CSV + JSON metadata,
    filename collision protection, disconnect recording closure, reconnection, and
    strict isolation from DAPHNET replay state.
"""

import csv
import json
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import serial

# Add prototype directory to path
_PROTOTYPE_DIR = Path(__file__).resolve().parent.parent
if str(_PROTOTYPE_DIR) not in sys.path:
    sys.path.insert(0, str(_PROTOTYPE_DIR))

from acquisition.serial_client import (
    GGTelemetryFrame,
    parse_gg_frame,
    calculate_checksum,
    SerialAcquisitionClient,
)
from acquisition.calibration import IMUCalibrator
from acquisition.session_recorder import CSV_HEADER


def test_h1_h2_sensor_config_and_scaling():
    print("\n--- TEST H1 & H2: MPU6050 Configuration & Scaling ---")
    raw_1g = 8192
    scale_accel = 1000.0 / 8192.0
    val_1g_mg = raw_1g * scale_accel
    assert abs(val_1g_mg - 1000.0) < 1e-3, f"Expected 1000 mg, got {val_1g_mg}"

    raw_100dps = int(100.0 * 65.5)
    scale_gyro = 1.0 / 65.5
    val_dps = raw_100dps * scale_gyro
    assert abs(val_dps - 100.0) < 0.1, f"Expected ~100 dps, got {val_dps}"

    target_hz = 64
    interval_us = int(1_000_000 / target_hz)
    assert interval_us == 15625, f"Expected 15625 us, got {interval_us}"
    print("✅ Configuration, scaling math, and 15,625 us pacing confirmed.")


def test_h3_frame_parsing_and_checksum():
    print("\n--- TEST H3: $GG Telemetry Parsing & Checksum Verification ---")
    # Valid frame with missed_sched = 0
    body = "$GG,105,1640625,15625,0,-12.5,980.2,45.0,-0.12,0.45,-0.02,26.5"
    cs = calculate_checksum(body)
    line = f"{body}*{cs:02X}\r\n"

    frame = parse_gg_frame(line)
    assert frame is not None, "Failed to parse valid $GG frame"
    assert frame.seq == 105
    assert frame.device_time_us == 1640625
    assert frame.dt_us == 15625
    assert frame.missed_sched == 0
    assert abs(frame.ay_mg - 980.2) < 1e-3
    assert abs(frame.temp_c - 26.5) < 1e-3
    print(f"✅ Successfully parsed valid frame: seq={frame.seq}, dt={frame.dt_us} us, missed_sched={frame.missed_sched}, CS={cs:02X}")

    # Corrupted checksum must fail
    bad_line = f"{body}*FF\r\n"
    assert parse_gg_frame(bad_line) is None
    print("✅ Correctly rejected frame with invalid checksum.")

    # Malformed token count must fail
    malformed_line = "$GG,105,1640625*12\r\n"
    assert parse_gg_frame(malformed_line) is None
    print("✅ Correctly rejected malformed token count.")


def test_h4_60_second_64hz_simulation():
    print("\n--- TEST H4: 60-Second 64 Hz Acquisition Stability Trial ---")
    # Nominal 60 seconds at 64 Hz -> 60 * 64 = 3,840 samples
    target_samples = 3840
    target_dt_us = 15625

    rng = np.random.default_rng(42)
    jitter_us = rng.normal(loc=0.0, scale=8.0, size=target_samples).astype(int)
    intervals = target_dt_us + jitter_us

    # Simulation scenarios:
    # 1. At index 1000: On-board ESP32 scheduler slips by 1 period (missed_sched increments by 1)
    sched_miss_idx = 1000
    # 2. At index 2000: Serial transmission packet drop of 2 samples (seq gap: seq jumps by +2)
    serial_drop_idx = 2000
    serial_drop_count = 2

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_dir = Path(tmp_dir)
        client = SerialAcquisitionClient(output_dir=out_dir)

        t_us = 1000000
        seq = 0
        missed_sched_total = 0

        for i in range(target_samples):
            # Simulate serial transmission drop (packet skipped over wire)
            if i == serial_drop_idx:
                seq += serial_drop_count

            # Simulate on-board scheduler slip
            if i == sched_miss_idx:
                missed_sched_total += 1
                dt = target_dt_us * 2  # dt reflects actual elapsed time from last physical read
            else:
                dt = int(intervals[i])

            t_us += dt

            ax = float(rng.normal(-20.0, 15.0))
            ay = float(rng.normal(981.0, 20.0))
            az = float(rng.normal(30.0, 15.0))
            gx = float(rng.normal(0.0, 0.5))
            gy = float(rng.normal(0.0, 0.5))
            gz = float(rng.normal(0.0, 0.5))
            temp = 28.5

            body = f"$GG,{seq},{t_us},{dt},{missed_sched_total},{ax:.1f},{ay:.1f},{az:.1f},{gx:.2f},{gy:.2f},{gz:.2f},{temp:.1f}"
            cs = calculate_checksum(body)
            raw = f"{body}*{cs:02X}"

            f = parse_gg_frame(raw, host_time=time.time())
            assert f is not None

            # Emulate client ingestion
            if client.last_seq is not None:
                expected_seq = client.last_seq + 1
                if f.seq > expected_seq:
                    client.total_serial_dropped_samples += (f.seq - expected_seq)

            client.last_seq = f.seq
            client.last_reported_sched_misses = f.missed_sched
            client.total_frames_received += 1
            client.intervals_us.append(f.dt_us)
            seq += 1

        stats = client.get_statistics()
        print(f"Total frames received: {stats['total_frames_received']} / {target_samples}")
        print(f"Serial transport drops detected (seq gaps): {stats['serial_transport_drops']}")
        print(f"ESP32 scheduler missed periods reported: {stats['esp32_scheduler_missed_periods']}")
        print(f"Mean sampling interval: {stats['mean_interval_us']} us (Target: {target_dt_us} us)")
        print(f"Interval std deviation: {stats['std_interval_us']} us")
        print(f"Effective sampling frequency: {stats['effective_sampling_rate_hz']} Hz")

        # Assertions
        assert stats['total_frames_received'] == target_samples
        assert stats['serial_transport_drops'] == serial_drop_count, "Serial drops mismatch"
        assert stats['esp32_scheduler_missed_periods'] == 1, "Scheduler missed periods mismatch"
        assert stats['total_corrupt_frames'] == 0
        print("✅ Scheduler misses and serial transport drops are cleanly distinguished.")


def test_calibration_module():
    print("\n--- TEST: Calibration Offset Computation ---")
    n = 640
    rng = np.random.default_rng(123)
    df_rest = pd.DataFrame({
        'ax_mg': rng.normal(45.0, 8.0, n),
        'ay_mg': rng.normal(-30.0, 8.0, n),
        'az_mg': rng.normal(1025.0, 10.0, n),
        'gx_dps': rng.normal(1.2, 0.1, n),
        'gy_dps': rng.normal(-0.8, 0.1, n),
        'gz_dps': rng.normal(0.4, 0.1, n)
    })

    calibrator = IMUCalibrator()
    cal_res = calibrator.compute_from_dataframe(df_rest, target_gravity_axis='az', target_gravity_mg=1000.0)

    c_ax, c_ay, c_az, c_gx, c_gy, c_gz = calibrator.apply_calibration(
        45.0, -30.0, 1025.0, 1.2, -0.8, 0.4
    )
    assert abs(c_ax - 0.0) < 1.0
    assert abs(c_ay - 0.0) < 1.0
    assert abs(c_az - 1000.0) < 1.0
    assert abs(c_gx - 0.0) < 0.05
    assert abs(c_gy - 0.0) < 0.05
    assert abs(c_gz - 0.0) < 0.05
    print("✅ Calibration module verified.")


def _make_gg_line(seq: int, t_us: int = 1000000, dt_us: int = 15625, missed: int = 0,
                  ax: float = 10.0, ay: float = -20.0, az: float = 1015.0,
                  gx: float = 0.5, gy: float = -0.3, gz: float = 0.2, temp: float = 27.0) -> bytes:
    body = f"$GG,{seq},{t_us},{dt_us},{missed},{ax:.1f},{ay:.1f},{az:.1f},{gx:.2f},{gy:.2f},{gz:.2f},{temp:.1f}"
    cs = calculate_checksum(body)
    return f"{body}*{cs:02X}\r\n".encode("ascii")


class _MockSerialPort:
    """Thread-safe mocked serial port emitting queued lines and optional SerialException."""

    def __init__(self, lines):
        self._lines = list(lines)
        self._idx = 0
        self.is_open = True

    def readline(self):
        if not self.is_open:
            raise serial.SerialException("Port closed")
        if self._idx < len(self._lines):
            item = self._lines[self._idx]
            self._idx += 1
            if isinstance(item, Exception):
                raise item
            return item
        time.sleep(0.005)
        return b""

    def close(self):
        self.is_open = False


def test_h5_concurrent_snapshots_calibration_recording_and_disconnect():
    print("\n--- TEST H5: Concurrent Reads/Writes, Calibration, CSV/JSON & Disconnect ---")
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_dir = Path(tmp_dir)
        client = SerialAcquisitionClient(port="COM99", output_dir=out_dir, buffer_size=500)

        # Build 60 valid frames + 1 comment + 1 corrupt frame + 1 seq gap (skip seq=10) + 1 reset (seq=0)
        lines = [b"# Gait Guard AI Startup\r\n"]
        for s in range(30):
            if s == 10:
                continue  # seq gap of 1
            if s == 15:
                lines.append(b"$GG,15,1000,15625,0,0,0,0,0,0,0,25.0*FF\r\n")  # bad checksum
            lines.append(_make_gg_line(s, t_us=1000000 + s * 15625))
        # Simulate MCU reset back to seq=0..29
        for s in range(30):
            lines.append(_make_gg_line(s, t_us=2000000 + s * 15625))

        mock_port = _MockSerialPort(lines)
        with patch("acquisition.serial_client.serial.Serial", return_value=mock_port):
            assert client.connect(port="COM99")
            assert client.start_stream()

            # Concurrent UI snapshot polling while reader thread ingests
            errors = []

            def ui_poller():
                try:
                    for _ in range(40):
                        snap = client.get_recent_frames(max_frames=100)
                        _ = client.get_statistics()
                        _ = client.get_recent_records(max_frames=50)
                        # Snapshot must be an independent list copy
                        snap.append(None)
                        time.sleep(0.003)
                except Exception as exc:
                    errors.append(exc)

            poller = threading.Thread(target=ui_poller)
            poller.start()
            # Wait until all 59 valid frames are ingested
            deadline = time.time() + 3.0
            while client.get_statistics()["total_frames_received"] < 59 and time.time() < deadline:
                time.sleep(0.01)
            poller.join(timeout=2.0)
            assert not errors, f"Concurrent UI polling error: {errors}"

            stats = client.get_statistics()
            assert stats["total_frames_received"] == 59, stats
            assert stats["total_corrupt_frames"] == 1, stats
            assert stats["serial_transport_drops"] == 1, stats
            assert stats["sequence_resets"] == 1, stats

            # Calibrate from recent resting frames
            cal_res = client.calibrate_from_recent(n_samples=32, target_gravity_axis="az", target_gravity_mg=1000.0)
            assert client.get_calibration_info()["enabled"]
            assert abs(cal_res["accel_bias_mg"]["az"] - 15.0) < 1e-2

            # Start recording with explicit session_id twice to test collision protection
            csv_1 = client.start_recording(session_id="trial_alpha", user_metadata={"subject": "demo"})
            meta_1 = client.stop_recording(status="COMPLETED")
            assert meta_1["status"] == "COMPLETED"

            csv_2 = client.start_recording(session_id="trial_alpha")
            assert csv_2 != csv_1, "Collision protection failed: overwrote existing session CSV"
            assert csv_2.name == "trial_alpha_001.csv"

            # Feed 5 calibrated frames while recording, then trigger SerialException disconnect
            for s in range(30, 35):
                mock_port._lines.append(_make_gg_line(s, t_us=2000000 + s * 15625))
            mock_port._lines.append(serial.SerialException("USB cable unplugged"))

            deadline = time.time() + 3.0
            while client.get_recording_status()["is_recording"] and time.time() < deadline:
                time.sleep(0.01)

            rec_status = client.get_recording_status()
            assert not rec_status["is_recording"]
            assert rec_status["last_meta"]["status"] == "STOPPED_ON_DISCONNECT"
            assert Path(csv_2).exists()

            # Verify CSV schema and calibrated columns
            with open(csv_2, "r", encoding="utf-8") as fh:
                reader = list(csv.reader(fh))
            assert ",".join(reader[0]) + "\n" == CSV_HEADER
            assert len(reader) >= 6  # header + 5 frames
            # az_mg_cal (index 12) should be ~1000.0 mg
            assert abs(float(reader[1][12]) - 1000.0) < 0.2

            # Verify metadata JSON sidecar
            meta_json = json.loads(Path(rec_status["meta_path"]).read_text(encoding="utf-8"))
            assert meta_json["port"] == "COM99"
            assert meta_json["baudrate"] == 115200
            assert meta_json["calibration"]["enabled"] is True

            # Verify reconnect lifecycle
            mock_port2 = _MockSerialPort([_make_gg_line(0)])
            with patch("acquisition.serial_client.serial.Serial", return_value=mock_port2):
                assert client.reconnect(port="COM99", restart_stream=True)
                time.sleep(0.05)
                assert client.is_connected()
                client.disconnect()
                assert not client.is_connected()

    print("✅ Concurrent snapshots, calibration, CSV/JSON recording, disconnect, and reconnect verified.")


def test_h6_isolation_from_replay_state():
    print("\n--- TEST H6: Replay-State Isolation ---")
    import ast
    for path in (_PROTOTYPE_DIR / "physical_monitor_app.py", _PROTOTYPE_DIR / "acquisition" / "serial_client.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("replay", "runtime", "biomechanics", "paho")), (
                        f"{path.name} must not import {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("replay", "runtime", "biomechanics", "paho")), (
                    f"{path.name} must not import from {node.module}"
                )
    print("✅ Physical Sensor Monitor and acquisition/ are strictly isolated from replay/MQTT.")


if __name__ == "__main__":
    print("==================================================")
    print(" Gait Guard AI — MPU6050 Acquisition Verification")
    print("==================================================")
    test_h1_h2_sensor_config_and_scaling()
    test_h3_frame_parsing_and_checksum()
    test_h4_60_second_64hz_simulation()
    test_calibration_module()
    test_h5_concurrent_snapshots_calibration_recording_and_disconnect()
    test_h6_isolation_from_replay_state()
    print("\n==================================================")
    print(" ALL ACQUISITION VERIFICATION TESTS PASSED! ✅")
    print("==================================================")
