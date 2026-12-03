# Gait Guard AI — Firmware ↔ Python Host Serial Interface Specification

**Audience:** ESP32 / MPU6050 Firmware Workstream  
**Host Parser Reference:** `prototype/acquisition/serial_client.py` (`parse_gg_frame`, `calculate_checksum`, `SerialAcquisitionClient`)

This document defines the exact wire contract expected by the Python host-side Physical Sensor Monitor.

---

## 1. Serial Transport Configuration

| Parameter | Expected Value |
|---|---|
| Interface | USB-UART Virtual COM Port |
| Baud Rate | `115200` bps (default) |
| Data Framing | `8N1` (8 data bits, no parity, 1 stop bit) |
| Line Ending | `\r\n` (CRLF) or `\n` (LF); host strips whitespace via `.strip()` |
| Encoding | ASCII / UTF-8 (`errors="replace"` on host decode) |

---

## 2. Sampling Rate & Pacing

- **Target Sampling Rate:** `64 Hz` (`SAMPLE_INTERVAL_US = 15625` microseconds).
- **Monotonic Pacing:** Firmware should pace reads using a monotonic microsecond deadline (`nextSampleTimeUs += 15625`) rather than blocking `delay()` calls.
- **Scheduler Miss Tracking:** If a sampling deadline slips by `k >= 1` full intervals, firmware must increment cumulative `missed_sched` by `k` and advance `nextSampleTimeUs` so `dt_us` reflects true elapsed time since the previous physical read.

---

## 3. Telemetry Frame Syntax

Each sample must be emitted as a single ASCII line:

```text
$GG,<seq>,<time_us>,<dt_us>,<missed_sched>,<ax_mg>,<ay_mg>,<az_mg>,<gx_dps>,<gy_dps>,<gz_dps>,<temp_c>*<CS>\r\n
```

### Field Order, Types, Units, and Scaling

| Index | Field | Type | Units / Scaling | Notes |
|---|---|---|---|---|
| 0 | Header | `str` | Literal `"$GG"` | Required frame prefix |
| 1 | `seq` | `int` | Monotonic counter (`0, 1, 2, ...`) | Increments strictly by `+1` per emitted sample |
| 2 | `time_us` | `uint32` | Microseconds (`µs`) | ESP32 `micros()` timestamp at read |
| 3 | `dt_us` | `uint32` | Microseconds (`µs`) | Actual elapsed time since previous sample |
| 4 | `missed_sched` | `uint32` | Count | Cumulative ESP32 scheduler missed periods |
| 5 | `ax_mg` | `float` | milli-g (`mg`) | MPU6050 `±4g` FSR (`8192 LSB/g` → `raw * 1000.0 / 8192.0`) |
| 6 | `ay_mg` | `float` | milli-g (`mg`) | Same as above |
| 7 | `az_mg` | `float` | milli-g (`mg`) | Same as above |
| 8 | `gx_dps` | `float` | `deg/s` | MPU6050 `±500 deg/s` FSR (`65.5 LSB/(deg/s)` → `raw / 65.5`) |
| 9 | `gy_dps` | `float` | `deg/s` | Same as above |
| 10 | `gz_dps` | `float` | `deg/s` | Same as above |
| 11 | `temp_c` | `float` | `°C` | `(rawTemp / 340.0) + 36.53` |
| `*<CS>` | Checksum | 2-char hex | 8-bit XOR | Uppercase or lowercase hex accepted by `int(cs_hex, 16)` |

---

## 4. Checksum Algorithm

8-bit XOR over all ASCII bytes strictly **after** `'$'` and **before** `'*'`:

```c
uint8_t checksum = 0;
for (size_t i = 0; payload[i] != '\0' && payload[i] != '*'; i++) {
    if (payload[i] != '$') {
        checksum ^= (uint8_t)payload[i];
    }
}
```

- Frames missing `'*'`, having fewer or more than 12 comma-separated fields before `'*'`, containing non-numeric values, or failing `expected_cs == actual_cs` are rejected and counted in `total_corrupt_frames`.

---

## 5. Startup Messages & Diagnostic Comments

- Any empty line or line starting with `#` (after `.strip()`) is treated as a diagnostic/startup comment and **silently ignored** by the telemetry parser (does **not** increment `total_corrupt_frames`).
- Any non-empty line **not** starting with `#` and **not** matching a valid `$GG,...*CS` frame increments `total_corrupt_frames`.
- **Requirement for Firmware:** Always prefix human-readable boot banners, `[OK]`, `[WARN]`, `[ERROR]`, and `[RECONNECTED]` messages with `# `.

---

## 6. Sequence Reset, Error, and Sensor Disconnect Behavior

- **Sequence Reset (MCU Reboot / Re-flash):** If `seq` drops below the previously received `last_seq` (e.g., ESP32 reboots and restarts at `seq = 0`), the host records a `sequence_resets` increment and re-anchors `last_seq` instead of reporting a bogus negative/huge drop.
- **Serial Transport Packet Drop:** If `frame.seq > last_seq + 1`, the host adds `frame.seq - (last_seq + 1)` to `serial_transport_drops`.
- **I2C Sensor Disconnect:** Firmware must NOT emit fabricated/stale values or hang indefinitely on I2C (`Wire.setTimeOut(25)`). It should emit `# [ERROR] ...` and pause `$GG` frames while attempting non-blocking I2C recovery; when recovery succeeds, emit `# [RECONNECTED] ...` and resume `$GG` frames.
- **USB Serial Disconnect:** If the USB serial port drops (`SerialException` / `OSError`), the host stops streaming, flushes and closes any active CSV recording with status `STOPPED_ON_DISCONNECT`, and surfaces `last_error`.

---

## 7. Observed Discrepancies Between Host Contract & Inspected Firmware

Inspection of `prototype/hardware/esp32_mpu6050_acquisition/src/main.cpp` (PlatformIO) and `prototype/firmware/mpu6050_acquisition/mpu6050_acquisition.ino` (Wokwi) shows both emit the exact `$GG` format expected by `parse_gg_frame()`, with the following implementation differences between the two firmware files:

1. **I2C Address Support:** `mpu6050_acquisition.ino` probes both `0x68` and `0x69` and checks `WHO_AM_I` (`0x68/0x72/0x70`), whereas `src/main.cpp` hardcodes `0x68` only and validates via a 14-byte burst read.
2. **Clock Source (`PWR_MGMT_1`):** `mpu6050_acquisition.ino` writes `0x01` (PLL with X-gyro reference), whereas `src/main.cpp` writes `0x00` (internal 8 MHz oscillator).
3. **Serial Buffer Guard:** `src/main.cpp` checks `snprintf` length bounds and writes via `Serial.write(txBuffer, totalLen)`, whereas `mpu6050_acquisition.ino` uses `Serial.print(txBuffer)` without a pre-checksum bounds check.
4. **Diagnostic Comment Prefixing:** Both properly prefix startup/error lines with `#`, matching the host parser's `#` skip rule.
