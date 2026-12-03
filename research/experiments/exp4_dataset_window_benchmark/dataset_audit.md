# Experiment 4 — Dataset Feasibility & Compatibility Audit

**Date:** 2026-11-30  
**Scope:** Raw inspection of `DAPHNET` and `FoG-STAR` prior to Experiment 4 benchmarking.

---

## 1. Raw Dataset Specifications

| Property | DAPHNET | FoG-STAR |
| :--- | :--- | :--- |
| **Source Path** | `prototype/data/daphnet/dataset_fog_release/dataset/` | `prototype/data/FoG-star/sensor_data.csv` |
| **Participants** | **10** (`S01–S10`) | **22** (`subjectID` 1–22) |
| **Freeze Manifestors** | **8** (`S01, S02, S03, S05, S06, S07, S08, S09`) | **16** (`1–5, 9, 11–13, 15–17, 19–22`) |
| **Non-Manifestors (0 FoG)** | **2** (`S04, S10`) | **6** (`6, 7, 8, 10, 14, 18`) |
| **Recordings / Segments** | **17** continuous `.txt` sessions | **106** `(subjectID, sessionID, taskID)` task segments |
| **Total Samples** | `1,917,887` | `329,027` |
| **Sampling Frequency** | **64 Hz** (`dt` = 15–16 ms) | **60 Hz** (`timestamp` column is in **seconds**, `dt = 0.017 s`, despite README stating `ms`) |
| **Sensor Placements** | 3 accelerometers: Left shank (`[1,2,3]`), Thigh (`[4,5,6]`), Trunk (`[7,8,9]`) | 4 IMUs: `ankleL`, `ankleR`, `back`, `wrist` |
| **Modalities & Units** | 3-axis accelerometer only (`milli-g`, ~1000 mg = 1 g) | 3-axis accelerometer (`g`, ~1.0 g) + 3-axis gyroscope (`deg/s`) |
| **Missing Values (NaNs)** | **0** | **Substantial:** `ankleL` has `10,236` NaNs (3.11%); `ankleR` up to `11,771` (3.58%); `back` up to `27,016` (8.21%); `wrist` up to `16,122` (4.90%) |
| **Gravity / Axis Alignment** | `S01R01` vertical axis on `+col 2` (`ankle_vert` mean `+792.8 mg`) | `ankleL` vertical axis on `-acc_x` (`ankleL_acc_x` mean `-1.003 g`) |
| **Label Definitions** | `0`: unannotated/pause (`777,052`); `1`: walking/turning (`1,030,050`); `2`: FoG (`110,785`) | `fog`: `0` (`264,700`), `1` (`64,327`); `activity`: `0` (5,197), `1` Walk (124,913), `2` Sit (19,590), `3` Stand (47,806), `4` Sit-to-stand (9,924), `5` Stand-to-sit (7,977), `6` Turn-R (46,792), `7` Turn-L (66,828) |
| **Total FoG Episodes** | **237** | **101** |
| **Usable Pre-FoG Episodes** | `1s`: **236**; `2s`: **223**; `3s`: **206** | Valid `ankleL` & `activity!=0`: `1s`: **94**; `2s`: **92**; `3s`: **89** (pure gait/turn prior: `83 / 79 / 79`) |
| **Valid Non-FoG Gait Exposure** | ~3.1–3.2 hours across 8 manifestors (`label == 1`) | **46.86 min** (`ankleL` valid, `fog==0 & activity in {1,6,7}`) across 22 subjects (**34.58 min** across 16 manifestors) |

---

## 2. Single-IMU Prediction Feasibility & Compatibility Assessment

### 2.1 Individual Dataset Suitability
1. **DAPHNET (Primary Single-IMU Benchmark):**
   - Fully supports the intended single-IMU task using the left-shank 3-axis accelerometer (`channels [1, 2, 3]`, 64 Hz).
   - Zero missing data, ~3.1–3.2 hours of continuous non-FoG walking exposure, and 206–236 usable FoG episodes across 8 manifestors.
   - Pre-FoG labels (`Class 1`) are retrospectively defined on $[T_{\text{onset}} - H, T_{\text{onset}})$ where all samples are `label == 1`.
2. **FoG-STAR (Secondary / Independent Single-IMU Benchmark):**
   - Supports an **independent** single-IMU benchmark using `ankleL_acc_{x,y,z}` (left ankle, 60 Hz) across 16 manifestors (16-fold LOSO), subject to three strict constraints:
     - **NaN Filtering:** Any window containing `NaN` in `ankleL` accelerometer channels must be dropped.
     - **Non-FoG Activity Filtering:** Unlike DAPHNET (`label == 1` = walking/turning), FoG-STAR `fog == 0` includes sitting (`19,590` samples), standing (`47,806`), and postural transitions (`17,901`). Non-FoG exposure (`Class 0`) must be restricted to `fog == 0` **and** `activity in {1, 6, 7}` (Walk, Turn-right, Turn-left) to avoid evaluating false alarms during sedentary sitting/standing.
     - **Short Task Segments & Limited Exposure:** Divided into 106 short scripted task segments (~51 s average), yielding only ~34.58 minutes of manifestor gait exposure (`~0.58 h`), making false-alarm-per-hour estimates noisier than DAPHNET.

### 2.2 Why Direct Pooling Is Incompatible
DAPHNET and FoG-STAR **cannot be directly pooled** into a shared 3-axis feature pipeline without harmonization:
1. **Sampling Rate Mismatch:** 64 Hz (DAPHNET) vs. 60 Hz (FoG-STAR).
2. **Physical Unit Mismatch:** `milli-g` (~1000) vs. `g` (~1.0).
3. **Sensor Axis Orientation Mismatch:** Gravity aligns primarily with `+col 2` (`ankle_vert`) in DAPHNET, whereas gravity aligns with `-ankleL_acc_x` in FoG-STAR. Axis-wise statistics (`mean`, `min`, `max`) are therefore physically incompatible across datasets.
4. **Protocol & Label Semantics:** Continuous long lab sessions vs. short scripted tasks with explicit sitting/standing segments; DAPHNET documentation also warns of *"up to a couple of 100 ms of jitter"* on onset annotations.

### 2.3 Harmonization Protocol for Cross-Dataset Analysis (Section 6)
To test cross-dataset generalization without invalid axis-wise pooling, a **strictly separated** harmonized experiment is defined after independent benchmarks:
- Resample DAPHNET from 64 Hz to 60 Hz (linear interpolation) and convert `mg` to `g` (`/ 1000.0`).
- Extract **orientation-invariant 3D acceleration magnitude** ($\|a\| = \sqrt{a_x^2 + a_y^2 + a_z^2}$) and compute the 6 statistical features (`mean, std, min, max, rms, mean_abs_diff`).
- Evaluate bidirectional zero-shot transfer: Train DAPHNET $\rightarrow$ Test FoG-STAR, and Train FoG-STAR $\rightarrow$ Test DAPHNET.

