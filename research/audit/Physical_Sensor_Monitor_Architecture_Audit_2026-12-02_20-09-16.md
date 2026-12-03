# Gait Guard AI — Physical Sensor Monitor: Architecture and Integration Investigation

**Audit Date:** 2026-12-02 20:09:16 IST  
**Mode:** Strictly read-only architecture investigation and planning. No source files, firmware, dependencies, or configurations were modified.

---

## 1. Current Repository Architecture

Under `prototype/`, the repository is organized into four runtime/application subsystems plus firmware, hardware build, and test suites:

- **Application Entry Point:** `prototype/app.py` — Streamlit multi-page application (`FoG Detection`, `DAPHNET Replay & Actuator`, `Biomechanics Reference`).
- **Historical Replay & Actuation (`prototype/replay/`):** `fog_pipeline.py`, `replay_engine.py`, `replay_page.py`, `mqtt_manager.py` — DAPHNET 64 Hz replay, 18-feature Random Forest inference, MQTT `FOG`/`CLEAR` publishing.
- **Cross-Session IPC (`prototype/runtime/`):** `state_store.py`, `replay_state.json` — Thread-safe, Windows-safe atomic JSON state used exclusively to synchronize `replay_page.py` with `biomechanics_page.py`.
- **Biomechanics Viewport (`prototype/biomechanics/`):** `biomechanics_page.py` — Passive OpenSim Gait2392 3D GLB viewer + status card polling `/replay_state.json`.
- **Host Acquisition (`prototype/acquisition/`):** `__init__.py`, `serial_client.py`, `calibration.py` — Standalone `$GG` UART parser, background serial reader thread, CSV logger, and static IMU calibrator (**currently not imported by `app.py` or any UI**).
- **Physical Hardware PlatformIO Project (`prototype/hardware/esp32_mpu6050_acquisition/`):** `platformio.ini` + `src/main.cpp` — Built firmware (`firmware.bin` / `firmware.elf`) targeting physical ESP32 DevKit (`COM3`, `115200` baud).
- **Wokwi Simulation Firmware (`prototype/firmware/mpu6050_acquisition/`):** `mpu6050_acquisition.ino`, `diagram.json`, `libraries.txt`, `wokwi.toml`.
- **Tests (`prototype/tests/`):** `test_mpu6050_acquisition.py`, `test_biomechanics_animation.py`, `test_biomechanics_indicator.py`, `test_replay_mqtt.py`, `smoke_test_app.py`, etc.

---

## 2. Existing Acquisition Implementation (`prototype/acquisition/`)

| Capability | Classification | Source Evidence & Notes |
|---|---|---|
| **Serial Port Discovery** | **Already implemented and reusable** | `find_available_ports()` (`serial_client.py:107-110`) returns `(device, description)` tuples via `serial.tools.list_ports.comports()`. |
| **`$GG` Frame Parser & XOR Checksum** | **Already implemented and reusable** | `calculate_checksum()` (`serial_client.py:40-48`) and `parse_gg_frame()` (`serial_client.py:51-104`) validate `$GG` prefix, 12 comma-separated fields, and hex XOR checksum. |
| **Threaded Background UART Reader** | **Already implemented and reusable** | `SerialAcquisitionClient.start_acquisition()` & `_read_loop()` (`serial_client.py:190-274`) run a daemon thread reading `serial_conn.readline()`, skipping `#` firmware banners, tracking `frame_buffer` (`deque(maxlen=2000)`), and updating drop/jitter stats. |
| **Sequence Gap & Jitter Diagnostics** | **Already implemented and reusable** | Distinguishes ESP32 `missed_sched` counter from host-side `seq` gaps (`total_serial_dropped_samples`, `serial_client.py:239-246`) and computes empirical `mean_dt_us`, `std_dt_us`, `effective_sampling_rate_hz` (`get_statistics()`, lines 299-328). |
| **Static IMU Calibration** | **Implemented but requiring modification** | `IMUCalibrator` (`calibration.py:13-107`) computes accel/gyro biases from a DataFrame and offers `apply_calibration()`. **Gap:** `SerialAcquisitionClient` does not invoke `IMUCalibrator` or log calibrated columns; calibration persistence/UI trigger is not built. |
| **CSV Session Logging** | **Implemented but requiring modification** | `SerialAcquisitionClient` writes raw `$GG` fields + `host_time_s` (`serial_client.py:201-204, 254-260`) to `prototype/data/acquisitions/mpu6050_session_YYYYMMDD_HHMMSS.csv`. **Gap:** Does not record calibrated columns, session metadata sidecar, or summary acquisition statistics on stop. |
| **Reconnect / Live Disconnect Recovery** | **Implemented but requiring modification** | `_read_loop()` catches `SerialException`/`OSError` and sets `is_running = False` (`serial_client.py:269-273`), but has no automatic reconnect loop and `frame_buffer` / `session_frames` lack a `threading.Lock` for concurrent UI reads. |

---

## 3. Hardware and Firmware Project Relationship

Comparing `prototype/hardware/esp32_mpu6050_acquisition/src/main.cpp` (PlatformIO physical build) and `prototype/firmware/mpu6050_acquisition/mpu6050_acquisition.ino` (Wokwi sketch):

- **Shared Protocol & Configuration:** Both target ESP32 (`SDA=GPIO 21`, `SCL=GPIO 22`, `400 kHz` I2C, `25 ms` timeout), `115200` baud UART, `64 Hz` (`15,625 us` monotonic `micros()` pacing), Accel `±4g` (`8192 LSB/g` -> `mg`), Gyro `±500 deg/s` (`65.5 LSB/(deg/s)` -> `deg/s`), DLPF Mode 4, `SMPLRT_DIV = 0`, and emit identical `$GG` telemetry frames with 8-bit XOR checksum.
- **Concrete Differences (Not Identical Interchangeable Files):**
  1. **I2C Address Probing:** `mpu6050_acquisition.ino` (`lines 96-116`) probes both `0x68` and `0x69` and checks `WHO_AM_I` (`0x68/0x72/0x70`). `src/main.cpp` (`lines 14, 107-114`) hardcodes `MPU6050_ADDR = 0x68` and omits `WHO_AM_I` verification, instead validating a 14-byte burst read (`tryInitializeSensor()`, lines 146-160).
  2. **Clock Wake Setting (`PWR_MGMT_1`):** `mpu6050_acquisition.ino` writes `0x01` (PLL with X-gyro reference, `line 120`), whereas `src/main.cpp` writes `0x00` (internal 8 MHz oscillator, `line 117`).
  3. **Serial Write & Buffer Guard:** `src/main.cpp` guards `txBuffer` bounds before appending `*CS\r\n` and uses `Serial.write(...)` (`lines 226-247`); `mpu6050_acquisition.ino` uses `Serial.print(txBuffer)`.
  4. **Build Target:** `hardware/esp32_mpu6050_acquisition/platformio.ini` builds `firmware.bin` for physical `esp32dev` (`COM3`), while `firmware/mpu6050_acquisition/` is wired for Wokwi (`wokwi.toml` + `diagram.json`).

---

## 4. Current Serial Protocol and Data Flow

- **Frame Format:** `$GG,<seq>,<time_us>,<dt_us>,<missed_sched>,<ax_mg>,<ay_mg>,<az_mg>,<gx_dps>,<gy_dps>,<gz_dps>,<temp_c>*<CS>\r\n` (12 comma-separated tokens before `*`, 2-hex-digit XOR checksum of bytes strictly between `$` and `*`).
- **Transport:** `115200` baud 8N1 over USB-UART.
- **Units & Scaling:**
  - Accelerometer: `ax_mg, ay_mg, az_mg` in milli-g (`raw * 1000.0 / 8192.0`), FSR `±4g`.
  - Gyroscope: `gx_dps, gy_dps, gz_dps` in `deg/s` (`raw / 65.5`), FSR `±500 deg/s`.
  - Temperature: `temp_c` in `°C` (`(rawTemp / 340.0) + 36.53`).
- **Host Data Flow:** `Serial.write()` $\rightarrow$ `pyserial` `readline()` $\rightarrow$ `parse_gg_frame()` $\rightarrow$ `GGTelemetryFrame` $\rightarrow$ `frame_buffer` (`deque(maxlen=2000)`) + `session_frames` + CSV line flush.

---

## 5. Existing Calibration and Recording Functionality

- **Calibration (`acquisition/calibration.py`):** `IMUCalibrator.compute_from_dataframe()` accepts a DataFrame with `ax_mg, ay_mg, az_mg, gx_dps, gy_dps, gz_dps`, subtracts `target_gravity_mg` (`1000.0` default) on `target_gravity_axis` (`'az'` default) and `0.0` on other axes/gyros, returning bias + noise std metrics. `apply_calibration()` subtracts stored offsets. **Not implemented:** live resting-window capture trigger, saving/loading calibration JSON profiles, or storing calibrated values in CSV.
- **Recording (`acquisition/serial_client.py`):** Opens `prototype/data/acquisitions/mpu6050_session_<YYYYMMDD_HHMMSS>.csv` on `start_acquisition()`, line-buffered (`buffering=1`), flushes and closes on `stop_acquisition()`. **Not implemented:** session metadata header/JSON (participant/trial/sensor placement/calibration offsets/stats), overwrite guard if custom `session_name` is supplied, and calibrated columns alongside raw columns.

---

## 6. Current Streamlit Application Architecture

- `prototype/app.py` executes top-to-bottom on every rerun, using a sidebar `st.radio` (`FoG Detection`, `DAPHNET Replay & Actuator`, `Biomechanics Reference`) with `st.stop()` guards.
- Replay (`replay_page.py`) uses `time.sleep(0.12)` + `st.rerun()` inside the same Streamlit process and writes `prototype/runtime/replay_state.json`.
- Biomechanics (`biomechanics_page.py`) passively polls `replay_state.json` via a read-only `ThreadingHTTPServer`.
- **Isolation Check:** `acquisition/` has **zero** imports or references to `replay/`, `runtime/replay_state.json`, or `biomechanics/`. Running a second Streamlit process on another port (e.g., `8502`) keeps `st.session_state` and runtime state completely isolated from `app.py` (`8501`).

---

## 7. Recommended Separate-Window Architecture

| Option | Assessment | Verdict |
|---|---|---|
| **A. Separate Streamlit entry point (`prototype/physical_monitor_app.py`)** | Runs as an independent OS process on its own port (`streamlit run physical_monitor_app.py --server.port 8502`). Completely isolated `st.session_state`, zero impact on `app.py` or `replay_state.json`, reuses `acquisition/` directly, uses `@st.fragment(run_every=...)` (supported in Streamlit 1.66.0) for smooth live telemetry without full-page reloads. | **RECOMMENDED** |
| **B. New page inside `prototype/app.py`** | Shares `app.py` process/CPU; navigating away interrupts/conflicts with `replay_page.py`'s `st.rerun()` loop; cannot run side-by-side in the same session. | Rejected |
| **C. Separate background daemon + custom web UI** | Over-engineered; adds new web stack/IPC dependencies unnecessarily when `SerialAcquisitionClient` already runs a background thread inside Python. | Rejected |

---

## 8. Proposed Directory / File Structure

Reuse `prototype/acquisition/` and `prototype/data/acquisitions/` rather than creating parallel directories:

```text
prototype/
├── physical_monitor_app.py        # NEW: Independent Streamlit entry point (port 8502)
├── acquisition/
│   ├── __init__.py                # Existing
│   ├── serial_client.py           # Existing (extend with thread lock + optional calibrated callback/stats)
│   ├── calibration.py             # Existing (add optional JSON save/load for resting bias profile)
│   └── session_recorder.py        # NEW (optional clean helper for raw+calibrated CSV + metadata JSON)
├── data/
│   └── acquisitions/              # Existing default CSV & metadata output directory
└── tests/
    └── test_mpu6050_acquisition.py # Existing (extend with thread-safety, CSV, & isolation tests)
```

---

## 9. Physical Sensor Monitor UI Design

Single-purpose Streamlit page (`st.set_page_config(page_title="Gait Guard AI | Physical Sensor Monitor", layout="wide")`):
1. **Sidebar — Connection & Calibration:**
   - Serial port selector (`find_available_ports()` + manual override + Refresh button), baud rate (`115200` fixed/default), Connect / Disconnect buttons, connection status badge.
   - Calibration panel: capture N-second resting window (`IMUCalibrator`), axis orientation selector, display computed biases + noise std.
2. **Main Panel — Live Telemetry (`@st.fragment(run_every=0.2)`):**
   - KPI strip: Connection Health, Effective Sampling Rate (`Hz`), Frames Received, Serial Drops (`seq` gaps), ESP32 Scheduler Misses (`missed_sched`), Corrupt Checksum Frames.
   - **FoG Status Card:** Explicitly displays **`NOT INTEGRATED / UNKNOWN (Hardware Acquisition Only)`** — never wired to the DAPHNET classifier until ML compatibility is validated.
   - Live dual-plot (recent ~4 s = 256 samples): 3-axis Accelerometer (`mg`, toggle Raw vs Calibrated) and 3-axis Gyroscope (`deg/s`, toggle Raw vs Calibrated).
3. **Session Recording Panel:**
   - Trial/placement metadata inputs (e.g., participant tag, sensor placement note), `Start Recording` / `Stop & Flush Recording` buttons, overwrite-safe unique timestamped filenames, download/path readout.

---

## 10. Recording and Data-Management Design

- **Directory:** `prototype/data/acquisitions/` (already created by `SerialAcquisitionClient.__init__`).
- **CSV Schema (Raw + Calibrated Preserved Together):**  
  `seq,device_time_us,dt_us,missed_sched,ax_mg_raw,ay_mg_raw,az_mg_raw,gx_dps_raw,gy_dps_raw,gz_dps_raw,ax_mg_cal,ay_mg_cal,az_mg_cal,gx_dps_cal,gy_dps_cal,gz_dps_cal,temp_c,host_time_s`
- **Metadata Sidecar (`<session_name>_meta.json`):** Written on start and finalized on stop with port, baud, calibration offsets (`is_calibrated`, `accel_bias_mg`, `gyro_bias_dps`), start/end timestamps, and `get_statistics()` summary (`total_frames_received`, `total_corrupt_frames`, `serial_transport_drops`, `esp32_scheduler_missed_periods`, `effective_sampling_rate_hz`).
- **Overwrite & Shutdown Safety:** Reject or auto-suffix existing filenames; flush CSV on every chunk/line and close cleanly on `Stop` or `Disconnect`.

---

## 11. ML Integration Boundary and Unresolved Dependencies

The current `prototype/replay/fog_pipeline.py` baseline (`DaphnetFogClassifier`) and `research/experiments/exp2_highres/prefog_exp2_highres.py` **cannot** be connected blindly to MPU6050 data:

| Boundary Dimension | DAPHNET Baseline (`fog_pipeline.py` / `exp2`) | Physical MPU6050 Node | Status / Required Resolution |
|---|---|---|---|
| **Sensor Placement** | Left shank / ankle (`ankle_fwd`, `ankle_vert`, `ankle_lat`) | Mounted on user/subject during lab testing | Must confirm exact anatomical mounting site matches training placement. |
| **Axis Orientation** | Cols 1–3: `fwd`, `vert`, `lat` | Chip `X, Y, Z` depend on PCB mounting orientation | Must define physical axis-mapping matrix `[ax, ay, az]` $\rightarrow$ `[fwd, vert, lat]` and sign conventions. |
| **Units & Gravity** | `mg` (`~1000 mg` on vertical axis at rest) | `mg` (`±4g` FSR) | Matches `mg`. `IMUCalibrator` (`calibration.py:59-61`) removes bias relative to `target_gravity_mg=1000.0` on `target_gravity_axis` (`'az'` by default, keeping `+1000 mg` at rest when horizontal), **but** on-body shank mounting changes the resting gravity projection across axes compared to flat-table calibration. |
| **Channels** | 3-axis accel only (18 features: mean, std, min, max, RMS, mean abs diff) | 6-axis (accel + gyro) | Live inference must either slice mapped 3-axis accel or use a retrained 6-axis model. |
| **Windowing** | `fog_pipeline.py`: 2.0 s (128 samples, 50% overlap); `exp2`: 0.5 s (32 samples, 0.25 s stride) | 64 Hz continuous stream | Must confirm target window length & stride for real-time vs pre-FoG task. |
| **Domain Shift** | 2010 ETH/Tel Aviv clinical sensors | GY-521 MPU6050 (`DLPF Mode 4`, ~20 Hz BW) | Must evaluate noise floor, clipping at `±4g`, and feature distribution shift before enabling live classification. |

---

## 12. Dependency and Environment Assessment

- `pyserial==3.5` is **already installed** in `prototype\.venv` and declared in `prototype/requirements.txt:6`.
- `streamlit==1.66.0`, `numpy==2.4.6`, `pandas==3.0.6`, `matplotlib` are already installed and working.
- Adding `prototype/physical_monitor_app.py` requires **zero new dependencies** and introduces zero `pip` conflicts.

---

## 13. Testing Strategy

- **Already Implemented (`prototype/tests/test_mpu6050_acquisition.py`):**
  - Scaling math (`±4g`, `±500 dps`, `15,625 us` pacing).
  - `$GG` frame parsing, XOR checksum rejection, malformed token rejection.
  - Synthetic 60 s (`3,840` frames) simulation verifying `missed_sched` vs `seq` gap tracking.
  - `IMUCalibrator` offset math and `apply_calibration()`.
- **Tests Needed for Physical Monitor Implementation (all mockable without hardware):**
  1. Thread-safe concurrent reads of `frame_buffer` during simulated `_read_loop()` ingestion.
  2. Dual raw + calibrated CSV schema integrity, metadata sidecar generation, and non-overwrite filename guard.
  3. Clean flush/close on simulated `SerialException` mid-recording.
  4. Disconnect/reconnect lifecycle state transitions.
  5. Isolation test verifying `physical_monitor_app.py` / acquisition never reads or writes `prototype/runtime/replay_state.json`.
- **Hardware Verification Required Separately (cannot be mocked):** Actual `COM` port enumeration, sustained 64 Hz UART throughput without `seq` drops, DLPF behavior, and physical axis orientation check.

---

## 14. Implementation Phases and Dependencies

1. **Phase 1 — Thread-Safe Acquisition & Dual Raw/Calibrated Recorder:** Add a `threading.Lock` around `frame_buffer` / stats in `serial_client.py`, add optional `IMUCalibrator` attachment + dual raw/calibrated CSV + metadata sidecar + overwrite guard. *(No ML or UI changes; testable offline with mock serial.)*
2. **Phase 2 — `prototype/physical_monitor_app.py` UI:** Independent Streamlit entry point (`--server.port 8502`) with port selection, connect/disconnect, resting calibration workflow, `@st.fragment` live telemetry plots, recording controls, and `NOT INTEGRATED` FoG status card. *(Testable with `AppTest` + mock serial stream.)*
3. **Phase 3 — Physical Hardware Bench Validation:** Flash `hardware/esp32_mpu6050_acquisition`, verify `COM` connection, 64 Hz empirical rate, drop rates, resting calibration, and recorded CSV quality.
4. **Phase 4 — ML Alignment (Blocked on ML Workstream):** Resolve gravity convention (`0 mg` vs `1000 mg`), axis mapping, and domain shift before wiring any classifier output.

---

## 15. Risks and Architectural Decisions

- **Process Isolation:** Launching `physical_monitor_app.py` on a separate port (`8502`) guarantees zero `session_state` or `replay_state.json` cross-contamination with `app.py` (`8501`).
- **Calibration & Mounting Axis Risk:** `IMUCalibrator` (`calibration.py:59-61`) calibrates against a flat-table reference (`target_gravity_axis='az'`, `target_gravity_mg=1000.0`, yielding `+1000 mg` on `az` at rest), whereas on-body shank mounting rotates the gravity vector relative to DAPHNET's `ankle_fwd/vert/lat` axes. Mixing raw/calibrated frames without explicit axis-orientation alignment will distort any DAPHNET-trained classifier.
- **Unprotected Shared Buffer:** `SerialAcquisitionClient.frame_buffer` and `session_frames` (`serial_client.py:147-148`) are currently mutated in `_read_loop()` without a lock; a Streamlit UI thread reading them concurrently needs a `threading.Lock` snapshot helper.
