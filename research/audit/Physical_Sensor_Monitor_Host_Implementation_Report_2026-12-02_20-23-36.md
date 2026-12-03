# Gait Guard AI — Physical Sensor Monitor: Host-Side Implementation Report

**Timestamp:** 2026-12-02 20:23:36 IST  
**Scope:** Python host-side acquisition backend, independent Streamlit UI (`--server.port 8502`), firmware-host interface specification, and mocked-serial unit tests. No firmware, replay, MQTT, OpenSim, or ML files were modified.

---

## 1. Files Created and Modified

| File | Action | Purpose |
|---|---|---|
| `prototype/acquisition/session_recorder.py` | **Created** | Overwrite-safe dual raw + calibrated CSV logger and atomic JSON metadata sidecar (`SessionRecorder`). |
| `prototype/acquisition/serial_client.py` | **Modified** | Added `threading.RLock()` synchronization, non-blocking I/O lock discipline, immutable snapshots, calibration integration, sequence-reset tracking, decoupled stream/recording controls, and disconnect-safe closure. |
| `prototype/acquisition/__init__.py` | **Modified** | Exported `SessionRecorder` and `CSV_HEADER`. |
| `prototype/physical_monitor_app.py` | **Created** | Independent Streamlit Physical Sensor Monitor entry point (`--server.port 8502`). |
| `prototype/acquisition/FIRMWARE_HOST_INTERFACE.md` | **Created** | Standalone `$GG` serial protocol contract & firmware discrepancy report for the hardware workstream. |
| `prototype/tests/test_mpu6050_acquisition.py` | **Modified** | Added mocked-serial tests for concurrent snapshots, seq resets/gaps, checksum errors, calibration, CSV/JSON schema, collision protection, disconnect closure, reconnect, and replay-state isolation. |

---

## 2. Backend Implementation (`prototype/acquisition/`)

- **`serial_client.py`:** Preserves `GGTelemetryFrame` (now `frozen=True`), `calculate_checksum()`, `parse_gg_frame()`, `find_available_ports()`, and backwards-compatible `start_acquisition()` / `stop_acquisition()`. Adds separate `start_stream()` / `stop_stream()` and `start_recording()` / `stop_recording()` so users can connect, inspect live telemetry, and capture resting calibration before starting a CSV session.
- **Sequence & Disconnect Handling:** Tracks MCU reboots (`frame.seq < last_seq` $\rightarrow$ `sequence_resets`) separately from wire drops (`frame.seq > last_seq + 1` $\rightarrow$ `serial_transport_drops`). On `SerialException`/`OSError`, `_read_loop()` exits cleanly and closes any active `SessionRecorder` with `status="STOPPED_ON_DISCONNECT"`.

---

## 3. Thread-Safety Design

- `SerialAcquisitionClient._lock` (`threading.RLock`) guards `frame_buffer`, `session_frames`, `intervals_us`, statistics counters, lifecycle flags, calibration state, and `_recorder`.
- **Non-blocking I/O rule:** `serial_conn.readline()` and `parse_gg_frame()` execute **outside** `_lock`. `_lock` is held only briefly to append frames/counters and snapshot any needed recording inputs, then released before `recorder.write_frame()` or `recorder.close()` performs disk I/O.
- **Snapshot isolation:** `get_recent_frames()` and `get_recent_records()` return fresh list copies containing immutable `GGTelemetryFrame` / dict snapshots; internal buffers are never returned by reference.

---

## 4. Calibration and Limitations

- Reuses `IMUCalibrator` (`prototype/acquisition/calibration.py`). `calibrate_from_recent(n_samples, target_gravity_axis, target_gravity_mg=1000.0)` computes static accelerometer and gyroscope biases from recent resting frames and exposes `get_calibration_info()` and `set_calibration_enabled()`.
- **Explicit Limitation:** Flat-table resting calibration removes static sensor bias relative to `+1000 mg` along the chosen reference axis (`az` by default) and `0 mg` on orthogonal axes. It does **not** establish anatomical alignment for a shank-mounted sensor.

---

## 5. Recording Schema and Metadata (`prototype/acquisition/session_recorder.py`)

- **Output Directory:** `prototype/data/acquisitions/`
- **Collision Protection:** `_resolve_unique_paths()` never overwrites existing files; repeated `session_id` names receive `_001`, `_002`, etc.
- **CSV Columns (18):**  
  `seq,device_time_us,dt_us,missed_sched,ax_mg_raw,ay_mg_raw,az_mg_raw,gx_dps_raw,gy_dps_raw,gz_dps_raw,ax_mg_cal,ay_mg_cal,az_mg_cal,gx_dps_cal,gy_dps_cal,gz_dps_cal,temp_c,host_time_s`  
  *(Calibrated columns are populated when calibration is active and left blank otherwise.)*
- **Metadata JSON Sidecar (`<session_id>_meta.json`):** Stores `session_id`, `csv_path`, `port`, `baudrate`, `start_time_utc`, `end_time_utc`, `duration_s`, `sample_count`, `calibration`, `statistics`, `user_metadata`, and `status`, written atomically via temp file + `os.replace()`.

---

## 6. UI Functionality (`prototype/physical_monitor_app.py`)

- **Connection:** Port discovery (`find_available_ports()`), Refresh button, manual port entry, `115200` baud default, Connect/Disconnect, connection health & `last_error` display.
- **Calibration:** Configurable resting window (`1.0–5.0 s`), gravity reference axis (`az/ay/ax`), Capture Resting Calibration button, Apply/Disable checkbox, bias & noise std readout, and explicit gravity-convention notice.
- **Recording:** Optional Session/Trial ID & metadata notes, Start/Stop buttons, live duration & sample counter, CSV & metadata paths.
- **Live Telemetry (`@st.fragment(run_every=0.25)`):** Effective rate (Hz), received/corrupt/dropped/missed counters, IMU temperature, Raw vs. Calibrated toggle, and 4-second (256-sample) dual Accel/Gyro plots.
- **FoG Status:** Explicitly displays `UNKNOWN — LIVE FoG INFERENCE NOT INTEGRATED`. Zero imports from `replay/`, `runtime/`, `biomechanics/`, or `paho`.

---

## 7. Launch Instructions

Run independently alongside (or separately from) `app.py`:

```powershell
.\prototype\.venv\Scripts\python.exe -m streamlit run prototype\physical_monitor_app.py --server.port 8502
```

---

## 8. Tests and Results

| Check / Test | Command | Result | Scope |
|---|---|---|---|
| Syntax Check | `.\prototype\.venv\Scripts\python.exe -m py_compile .\prototype\acquisition\session_recorder.py .\prototype\acquisition\serial_client.py .\prototype\physical_monitor_app.py .\prototype\tests\test_mpu6050_acquisition.py` | **Passed** (exit 0) | All created/modified Python files |
| Acquisition & Isolation Suite | `.\prototype\.venv\Scripts\python.exe .\prototype\tests\test_mpu6050_acquisition.py` | **Passed** (H1–H6 all passed) | Mocked serial input; no physical hardware |
| Streamlit UI Render Smoke Check | `AppTest.from_file('prototype/physical_monitor_app.py')` | **Not completed (cancelled)** | Hung/cancelled in bare-mode `AppTest` with `@st.fragment(run_every=0.25)` |

---

## 9. Firmware Interface Specification

Created [FIRMWARE_HOST_INTERFACE.md](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/prototype/acquisition/FIRMWARE_HOST_INTERFACE.md) documenting baud rate (`115200` 8N1), `64 Hz` (`15,625 µs`) pacing, 12-field `$GG` frame syntax, units/scaling, 8-bit XOR checksum, `#` comment lines, sequence reset/disconnect rules, and observed differences between `hardware/esp32_mpu6050_acquisition/src/main.cpp` and `firmware/mpu6050_acquisition/mpu6050_acquisition.ino`.

---

## 10. Outstanding Integration Questions (ML Workstream)

1. Exact anatomical placement and physical axis-to-`[ankle_fwd, ankle_vert, ankle_lat]` mapping matrix for the mounted MPU6050.
2. Gravity handling alignment (flat-table `az=+1000 mg` vs. on-body shank projection vs. DAPHNET training convention).
3. Target inference window (`2.0 s` vs. `0.5 s / 0.25 s`) and 3-axis accel vs. 6-axis accel+gyro feature schema.

---

## 11. Physical Verification Still Required

- Actual USB-UART `COM` port enumeration and connection stability on physical ESP32 + MPU6050 hardware.
- Sustained 64 Hz (`15,625 µs`) live streaming throughput without unexpected `seq` drops or `missed_sched` slips.
- Resting calibration stability and physical axis polarity verification on the target ankle mount.
