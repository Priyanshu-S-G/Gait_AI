# Experiment 7 — Dataset Feasibility Audit: Gyroscope Integration & Turning-Aware FoG Prediction

**Date:** 2026-11-30  
**Scope:** Pre-experiment audit of `DAPHNET` and `FoG-STAR` for genuine 6-axis IMU (accelerometer + gyroscope) and turning-context FoG prediction. No models were trained or modified.

---

## 1. Dataset Comparison Table

| Property | DAPHNET | FoG-STAR |
| :--- | :--- | :--- |
| **1. Available Sensor Channels** | 9 inertial channels: `ankle_fwd, ankle_vert, ankle_lat` (cols 1–3); `thigh_fwd, thigh_vert, thigh_lat` (cols 4–6); `trunk_fwd, trunk_vert, trunk_lat` (cols 7–9) | 24 inertial channels across 4 IMUs: `[ankleL, ankleR, back, wrist]_[acc, gyro]_[x, y, z]` |
| **2. Genuine Gyroscope Present?** | **NO (0 gyroscope channels)** | **YES** (`ankleL_gyro_{x,y,z}`, `ankleR_gyro_{x,y,z}`, `back_gyro_{x,y,z}`, `wrist_gyro_{x,y,z}`) |
| **3. Placement & Co-location** | 3 separate 3-axis accelerometers (left shank, thigh, trunk) | 4 co-located 6-axis IMUs (`ankleL` acc & gyro share identical `10,236`-row NaN mask, confirming single-sensor origin) |
| **4. Sampling Rate & Units** | **64 Hz**; Acceleration in `milli-g` (~1000 mg = 1 g) | **60 Hz** (`timestamp` in seconds, `dt = 0.017 s`); Acc in `g` (~1.0 g), Gyro in `deg/s` (range `-920.46` to `+884.08 deg/s`) |
| **5. Coordinate Conventions** | Anatomical labels (`fwd, vert, lat`); gravity on `+col 2` (`+792.8 mg` in `S01R01`) | Generic sensor axes (`x, y, z`); gravity on `-ankleL_acc_x` (`-1.003 g`); no anatomical axis mapping provided |
| **6. Missing Data & Usable Duration** | **0 NaNs**; `~3.08–3.21 hours` non-FoG walking (`label == 1`) across 8 manifestors | `ankleL`: **3.11% NaNs** (`10,236 / 329,027` rows); `46.86 min` valid `ankleL` gait (`fog==0 & activity in {1,6,7}`) across 22 subjects (`~34.58 min` / `~0.47–0.52 h` across 16 manifestors) |
| **7. FoG & Activity Annotations** | `0` (unannotated), `1` (walking/turning), `2` (FoG); **no turning-specific labels**; documented *"up to a couple of 100 ms of jitter"* | `fog` (`0/1`), `fog_severity` (`1–3`), `activity` (`1` Walk, `2` Sit, `3` Stand, `4–5` Sit/Stand transitions, `6` Turn-R, `7` Turn-L), `taskID` (`1–7`) |
| **8. Participants & Usable Episodes** | `10` subjects (`8` manifestors, `2` non-manifestors); `237` episodes (`236 / 223 / 206` usable at `1s / 2s / 3s`) | `22` subjects (`16` manifestors, `6` non-manifestors); `101` episodes (`94 / 92 / 89` usable with valid `ankleL` 6-axis & `activity != 0` at `1s / 2s / 3s`) |

---

## 2. Feasibility Assessment of Proposed Configurations

| Configuration | DAPHNET | FoG-STAR |
| :--- | :--- | :--- |
| **A. Exp 6 63-Feature Accelerometer Baseline** | **SUPPORTED** (Already benchmarked in Exp 6: `23.79%` sens at `53.57 FA/hr`; `18.45%` at `<50 FA/hr`) | **SUPPORTED** (Adapted to 60 Hz `ankleL_acc_{x,y,z}`, `89` episodes at 3.0 s) |
| **B. Gyroscope-Only Features** | **UNSUPPORTED** (No gyroscope channels exist) | **SUPPORTED** (`ankleL_gyro_{x,y,z}` at 60 Hz, `deg/s`, `89` episodes at 3.0 s) |
| **C. Accelerometer + Gyroscope Features (6-Axis IMU)** | **UNSUPPORTED** (No gyroscope channels exist) | **SUPPORTED** (`ankleL` 6-axis co-located IMU, `89` episodes at 3.0 s) |
| **D. Acc + Gyro + Turning-Context Features** | **UNSUPPORTED** (No gyroscope and no turning labels) | **SUPPORTED WITH CAVEAT** (Causal turning-proxy features from `gyro` angular velocity / yaw-rate magnitude are valid; using ground-truth `activity in {6,7}` as an input feature is **forbidden** due to label leakage, though it can be used for *post-hoc error analysis*!) |

---

## 3. Key Limitations & Risks for Experiment 7 on FoG-STAR

1. **Short Non-FoG Exposure (`~0.47–0.52 h`):** Across 16 manifestors, FoG-STAR has only ~28–31 minutes of valid non-FoG walking/turning after excluding sitting/standing (`activity in {2,3,4,5}`). Every single false alarm inflates `FA/hr` by `~2.0 FA/hr` (vs `~0.32 FA/hr` on DAPHNET).
2. **Small Episode Count (`89` at 3.0 s):** Averaging only `5.6` episodes per manifestor (range `1–13`), leading to high per-subject sensitivity variance (`0%` or `100%` jumps).
3. **No Cross-Dataset 6-Axis Transfer:** DAPHNET cannot be used for 6-axis training or testing.

---

## 4. Go / No-Go Recommendation

### **GO — Proceed with Experiment 7 Strictly on FoG-STAR (`ankleL` 6-Axis IMU)**

- **Do NOT** attempt 6-axis experiments on DAPHNET or derive synthetic gyroscope signals from accelerometers.
- **Recommended Experiment 7 Design (FoG-STAR, 60 Hz, `ankleL`, `0.5 s` window / `0.25 s` stride, `3.0 s` horizon, 16-fold LOSO):**
  1. **Config A:** `ankleL` 3-axis Accelerometer only (63 features, Exp 6 baseline adapted to 60 Hz)
  2. **Config B:** `ankleL` 3-axis Gyroscope only (63 features)
  3. **Config C:** `ankleL` 6-axis Accelerometer + Gyroscope (126 features)
  4. **Config D:** `ankleL` 6-axis + **Causal Turning-Proxy Features** (e.g., integrated angular displacement / cumulative yaw-rate magnitude over the last `1–2 s` of past windows, without using ground-truth `activity` labels as inputs).
- **Primary Evaluation:** Compare Configs A–D on FoG-STAR via 16-fold LOSO using both `single_window_1of1` and `causal_2of3` confirmation, plus a post-hoc breakdown of false alarms during straight walking (`activity == 1`) vs turning (`activity in {6, 7}`).
