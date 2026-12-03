# Gait Guard AI — Dataset Feasibility Study: FoG-STAR and WearGait-PD vs. DAPHNET

**Document ID:** GAITGUARD-FEAS-2026-001  
**Date:** November 25, 2026  
**Status:** Verified & Finalized  
**Research Objective:** *Personalized Edge Intelligence for Early Freezing-of-Gait Prediction Using Single-Sensor Wearable Inertial Data*  
**Scope:** Feasibility analysis, file-level data audit, sensor configuration assessment, early-prediction analysis, and comparative benchmarking of **FoG-STAR** (Zenodo / *Scientific Data*) and **WearGait-PD** (Synapse / *Scientific Data*) against the existing **DAPHNET** baseline.

---

## Executive Summary

| Dataset | Total Subjects | Freeze Manifestors | FoG Episodes | Total Duration | Sampling Rate | Primary Sensor Modalities | Access Mode | Final Assigned Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| **DAPHNET** *(Current)* | 10 | 8 (80.0%) | 237 | ~8.3 hrs (~6.3 hrs manifestors) | 64 Hz | 3-axis Accelerometer ONLY (Ankle, Thigh, Trunk) | Open Public | **Primary early-prediction and personalization benchmark** |
| **FoG-STAR** *(Audited)* | 22 | 16 (72.7%) | 101 | 1.52 hrs (91.40 min; ~4.15 min/subj) | 60.0 Hz | 6-axis IMU (3D Accel + 3D Gyro at Ankles, Back, Wrist) | Open CC BY 4.0 | **Secondary 6-axis IMU and turning-context benchmark** |
| **WearGait-PD** *(Deferred)* | 185 (100 PD) | 12 (12.0% of PD) | 145 | 100+ hrs (Cohort) | 100 Hz | 13 IMUs (Accel, Gyro, Mag) + Smart Pressure Insoles | Gated (Synapse Account & Pledge) | **Deferred — retained as a future external validation reference only** |

### Core Strategic Decision
Neither candidate dataset can replace **DAPHNET** as the primary early-prediction and personalization benchmark:
1. **DAPHNET** remains the **primary early-prediction and personalization benchmark** because it provides multi-session continuous recordings (15–30 min per run, ~5.6 hours of non-FoG walking exposure across 8 manifestors) necessary for realistic false-alarm-per-hour estimation, subject-specific calibration with independent test periods, and continuous 64 Hz MQTT replay. Its main limitation is the absence of gyroscope channels.
2. **FoG-STAR** is assigned as the **secondary 6-axis IMU and turning-context benchmark**. It provides 6-DOF ankle IMU data (3D accelerometer + 3D gyroscope) matching our **MPU6050** hardware across 16 manifestors (`101` unique episodes) plus severity and activity labels. However, its total valid non-FoG gait exposure is only **33.20 minutes (`~2.08 min` per manifestor)** with valid `ankleR` channels, **91.06%** of FoG samples occur during turning, and recordings are too brief (`1.74–9.50 min` per subject) for personalization calibration or long-horizon false-alarm testing.
3. **WearGait-PD** is **deferred and retained as a future external validation reference only**. While it offers 13 IMUs (including bilateral shanks and ankles) and pressure insoles at 100 Hz, only `12 / 100` PD participants (`12.0%`) manifested FoG (`145` episodes), trials are discrete short tasks, and access is gated behind manual Synapse authentication.

> **Pre-FoG Label Provenance:** None of the three datasets provide clinically annotated pre-FoG intervals. In **DAPHNET**, **FoG-STAR**, and **WearGait-PD**, pre-FoG windows are **retrospectively derived** by counting backwards from expert-annotated FoG onset. They must never be described as independently annotated clinical pre-FoG.

---

## Part A — Source and Access Verification

### 1. Dataset 1: FoG-STAR (Freezing of Gait Severity, Tasks, Activities, and Ratings)
- **Primary Scientific Publication:** Borzì et al., *"A multi-level annotated sensor dataset of gait freezing manifestations and severity in Parkinson's disease"*, *Scientific Data* (Nature Portfolio), 2026 (`10.1038/s41597-026-06645-1`).
- **Repository & DOI:** Zenodo Record [16989602](https://zenodo.org/records/16989602) / DOI: `10.5281/zenodo.16989602` (associated record: `17838806`).
- **GitHub Repository:** [https://github.com/CristianTuretta/FoG-STAR](https://github.com/CristianTuretta/FoG-STAR) (`README.md`).
- **Access License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**). Open access; direct HTTP download without registration.
- **Verified File Structure (`research/dataset_feasibility/sources/`):**
  - `sensor_data.csv`: `119,568,742` bytes (~114.0 MB), `329,027` rows $\times$ `31` columns.
  - `clinical_data.csv`: `698` bytes, `22` participant records $\times$ `10` clinical variables (`subjectID`, `age`, `gender`, `disease_duration`, `h_y`, `updrs_iii`, `fog_q`, `moca`, `fes-i`, `pdq8`).
  - `FoG-Star_Analytics.ipynb`: `48.5` KB, authors' exploratory notebook.
- **Timestamp & Unit Verification (File-Level Audit Across All `329,027` Rows):**
  - *Documentation Discrepancy:* [README.md](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/dataset_feasibility/sources/FoG-STAR_repo/README.md#L45) states `timestamp` is in milliseconds. **File-level verification across all 329,027 rows proves `timestamp` is in seconds (`0.000000 s` to `5483.766667 s`, `0` NaNs).**
  - **Synthetic Concatenated Clock:** Across the entire file and all `106` contiguous `(subjectID, sessionID, taskID)` blocks, `max(|timestamp - np.arange(329027) / 60.0|) = 0.000000000 s`, with `min(dt) = median(dt) = max(dt) = 0.01666667 s` (**exact `60.0 Hz`**). `timestamp` does **not** reset per participant, session, or task—it is a single synthetic row-index timeline. **Never treat the global `timestamp` column as a recording-local clock**; always segment by `(subjectID, sessionID, taskID)` and use sample indices or block-relative offsets. *(Note: `FoG-Star_Analytics.ipynb` cell 5 casts `timestamp` to `int64`, truncating sub-second decimals and falling back to `row_count / 60.0 / 60.0`.)*
  - **Sensor Units:** Accelerometer (`*_acc_*`) in gravitational units ($g$); gyroscope (`*_gyro_*`) in degrees per second ($\degree/\text{s}$).
- **Annotation Semantics & Resolution:**
  - Sample-level (`60.0 Hz`, `16.67 ms` per sample):
  - `activity`: `0` = Unannotated/None, `1` = Walking, `2` = Sitting, `3` = Standing, `4` = Sit-to-Stand, `5` = Stand-to-Sit, `6` = Right Turn, `7` = Left Turn.
  - `fog`: Binary FoG label (`0` = No FoG, `1` = Active FoG).
  - `fog_severity`: `0` = No FoG, `1` = Shuffling forward, `2` = Trembling in place, `3` = Complete akinesia.
  - `taskID`: `1` = TUG, `2` = Standing 1 min, `3` = Walking back/forth, `4` = Doorway walking, `5` = Walking carrying water, `6` = Walking counting backwards, `7` = 360° turn.

### 2. Dataset 2: WearGait-PD *(Documentation-Level Audit)*
- **Primary Scientific Publication:** *"WearGait-PD: An Open-Access Wearables Dataset for Gait in Parkinson’s Disease and Age-Matched Controls"*, *Scientific Data* (Nature Portfolio), 2026. DOI: [10.1038/s41597-026-06806-2](https://doi.org/10.1038/s41597-026-06806-2).
- **Hosting Platform:** Sage Bionetworks Synapse, Project ID: [syn52540892](https://www.synapse.org/Synapse:syn52540892) (Wiki ID: `623751`).
- **Access License & Control:** **CC BY 4.0**, but **gated on Synapse**. Requires an active Synapse.org account, acceptance of Synapse Terms of Use and Code of Conduct, and signing the **Synapse Data Use Pledge** (no re-identification, no commercial advertising, strict data safeguarding).
- **Documented Structure & Formats (Unverified at File Level):**
  - MATLAB `.mat` and per-task `.csv` files organized by participant, session, and task.
  - Uniform `100 Hz` output sampling frequency across `13` IMUs (including bilateral shanks and ankles; 3D Accel, 3D Gyro, 3D Mag, Orientation), `16`-sensor pressure insoles, GAITRite walkway reference, and frame-by-frame video annotations.

---

## Part B — Actual Data Audit

### 1. FoG-STAR Verified File-Level Audit (`sensor_data.csv` & `clinical_data.csv`)

- **Total Samples & Duration:** `329,027` samples at `60.0 Hz` = `5,483.78 s` = **`91.40 minutes` (`1.52 hours`)**.
- **Participants (`22` total; `106` contiguous `(subjectID, sessionID, taskID)` blocks):**
  - **16 Freeze Manifestors (`72.7%`):** `subjectID` **1, 2, 3, 4, 5, 9, 11, 12, 13, 15, 16, 17, 19, 20, 21, 22**.
  - **6 Non-Manifestors (`27.3%`):** `subjectID` **6, 7, 8, 10, 14, 18** (`0` FoG episodes and `0` `fog == 1` samples during recording, though all 6 report positive `fog_q` scores of `7–22` in `clinical_data.csv`).
- **FoG Episode Verification (`101` unique episodes):**
  - Both global contiguous `fog == 1` segmentation (matching `compute_fog_events()` in `FoG-Star_Analytics.ipynb`) and within-`(subjectID, sessionID, taskID)` segmentation yield **exactly `101` unique episodes** (`0` episodes span across subject, session, or task boundaries).
  - **Activity Multiplicity Within Episodes:** `38 / 101` episodes (`37.6%`) contain `>1` `activity` label inside the freeze bout (e.g., `Right Turn` + `Walking`, `Left Turn` + `Standing`).
  - **Active FoG (`fog == 1`) Volume:** `64,327` samples = `1,072.12 s` = **`17.87 minutes`** (`19.55%` of total samples).
  - **Episode Duration Distribution:** Mean = `10.61 s`, Median = `5.30 s`, SD = `16.91 s`, Min = `0.60 s` (`36` samples), Max = `108.68 s` (`6,521` samples).
- **FoG Turning Statistics (All 3 Definitions):**
  - **By sample count / duration:** `58,579 / 64,327` FoG samples = **`91.06%`** (`976.32 s / 1,072.12 s`; Left Turn `53.27%`, Right Turn `37.79%`; Walking `6.66%`, Standing `2.15%`, Stand-to-Sit `0.12%`).
  - **By episode majority activity:** `93 / 101` episodes = **`92.08%`** (also `93 / 101` contain at least one turning sample; `59 / 101` = `58.42%` are exclusively turning).
  - **By activity at exact onset sample:** `87 / 101` episodes = **`86.14%`**.
- **FoG Severity Distribution (`fog == 1` samples):**
  - Level 3 (Complete akinesia): `44,355` (`68.95%`); Level 2 (Trembling): `13,976` (`21.73%`); Level 1 (Shuffling): `5,996` (`9.32%`).
- **Duration vs. Valid Non-FoG Gait Exposure (Corrected):**
  - **`73.53 minutes`** (`264,700` samples = `4,411.67 s`) is **all `fog == 0` samples across all 22 subjects**, **not** non-FoG walking exposure. It includes non-gait activities and unannotated rows:
    - `Walking` (`1`): `120,628` samples (`33.51 min`, `45.57%` of `fog == 0`)
    - `Turns` (`6, 7`): `55,041` samples (`15.29 min`, `20.79%`; Right `6.24 min`, Left `9.04 min`)
    - `Standing` (`3`): `46,421` samples (`12.89 min`, `17.54%`)
    - `Sitting` (`2`): `19,590` samples (`5.44 min`, `7.40%`)
    - `Transitions` (`4, 5`): `17,823` samples (`4.95 min`, `6.73%`)
    - `Unannotated` (`0`): `5,197` samples (`1.44 min`, `1.96%`)
  - **Valid Non-FoG Gait Exposure (`fog == 0` and `activity in {1, 6, 7}`):**
    - Across **all 22 participants:** **`48.80 minutes`** (`175,669` samples).
    - Across **all 22 participants with valid 6-channel `ankleR`:** **`46.55 minutes`** (`167,576` samples).
    - Across the **16 FoG manifestors:** **`34.58 minutes`** (`124,504` samples).
    - Across the **16 FoG manifestors with valid 6-channel `ankleR`:** **`33.20 minutes`** (`119,526` samples, averaging **`~2.08 minutes` per manifestor** before pre-FoG masking).
- **Sensor Channel Missingness Audit (All 24 Channels Checked):**
  Checking all 6 channels (`acc_x/y/z`, `gyro_x/y/z`) per IMU (`any of 6 channels NaN` vs. `all 6 NaN`):
  - **`ankleL`:** **`3.11%`** (`10,236 / 329,027` any & all 6 NaN) — Subj 5 (`1,661 / 9,445 = 17.59%`), Subj 9 (`1,342 / 16,231 = 8.27%`, including `1,002` FoG samples), Subj 17 (**`7,233 / 8,237 = 87.81%`**, including `297` FoG samples).
  - **`ankleR`:** **`3.58%`** (`11,771 / 329,027` rows have $\ge 1$ missing channel; `2.88%` / `9,490` all 6 NaN) — Subj 6 (`631 / 8,703 = 7.25%`, Task 7), Subj 8 (`1,235 / 7,442 = 16.60%`, Task 1), Subj 16 (`4,314 / 13,346 = 32.32%`, 100% of Tasks 3 & 7), Subj 17 (`3,310 / 8,237 = 40.18%`, 100% of Tasks 6 & 7), and **Subj 18** (`2,281 / 16,093 = 14.17%` in Task 4, where `acc_x` is present while `acc_y, acc_z, gyro_x, gyro_y, gyro_z` are all NaN).
  - **`back`:** **`8.62%`** (`28,358 / 329,027` rows have $\ge 1$ missing channel; `7.33%` / `24,120` all 6 NaN) — Subj 4, 8, 9 (`acc_y/z` only), 12 (`gyro` only), 17 (`87.81%`), 21 (`82.24%`), 22 (`55.02%`).
  - **`wrist`:** **`4.90%`** (`16,122 / 329,027` rows have $\ge 1$ missing channel; `3.10%` / `10,211` all 6 NaN) — Subj 4, 7, 13, 14, 19 (`gyro_x` only).
  - **Crucial `ankleR` Finding:** Despite `3.58%` overall missingness, **`ankleR` has `0` missing samples inside all `64,327` verified FoG samples and `0` missing samples across all usable `1s`, `2s`, and `3s` pre-FoG intervals** (because Subj 16's episode occurred in Task 6 and Subj 17's episodes occurred in Tasks 1 and 3).

### 2. WearGait-PD Data Audit *(Documentation & Specification Level)*
- **Cohort:** `185` total participants (`100` PD, `85` healthy controls).
- **Freeze Manifestor Yield:** Only **`12 / 100` PD participants (`12.0%`)** exhibited FoG (`145` episodes total; `88` PD participants had `0` freezes).
- **Unverified at File Level:** Exact per-subject episode durations, start-hesitation boundary truncations, valid non-FoG gait exposure among the `12` manifestors, and sensor missingness rates remain unverified pending Synapse login.

---

## Part C — Single-Sensor Feasibility & MPU6050 Compatibility

| Feature | DAPHNET | FoG-STAR | WearGait-PD | Hardware Target (MPU6050) |
| :--- | :---: | :---: | :---: | :---: |
| **Primary Placement** | Ankle / Shank | Left Ankle (`ankleL`) or Right Ankle (`ankleR`) | Shank or Ankle (bilateral) | Ankle / Distal Shank |
| **Accelerometer** | 3-axis ($x, y, z$) | 3-axis ($x, y, z$) in $g$ | 3-axis ($x, y, z$) in $\text{m/s}^2$ | 3-axis ($x, y, z$) |
| **Gyroscope** | **None** | **3-axis ($x, y, z$) in $\degree/\text{s}$** | **3-axis ($x, y, z$) in $\text{rad/s}$** | **3-axis ($x, y, z$) in $\degree/\text{s}$** |
| **Sampling Rate** | `64 Hz` | `60.0 Hz` | `100 Hz` | Configurable (`50–100 Hz`) |
| **MPU6050 Match** | Partial (No Gyro) | **Complete 6-DOF Match** | **Complete 6-DOF Match** | Target Configuration |
| **Single-Sensor Completeness** | High (`<0.1%` unannotated) | Qualified (`ankleR`: `0` NaN in FoG/pre-FoG; `32–40%` missing in Subj 16/17 non-FoG) | Reported high (unverified) | Hardware dependent |

- **Right Ankle vs. Left Ankle in FoG-STAR:** `ankleR` is strictly superior to `ankleL` for FoG/pre-FoG coverage (`0` missing samples in FoG/pre-FoG vs. `1,299` FoG samples and `4–6` pre-FoG windows affected on `ankleL`), but still drops `32.32%–40.18%` of non-FoG control tasks in Manifestors 16 and 17 and `14.17%` of 5/6 channels in Non-Manifestor 18. Therefore, `ankleR` is **not** uniformly complete across all 22 participants without task-level exclusions.

---

## Part D — Early FoG Prediction Feasibility

### 1. Derived vs. Clinical Pre-FoG Labels
- **No dataset has independently annotated clinical pre-FoG.** In all three datasets, pre-FoG intervals are **retrospectively derived** from expert-annotated FoG onset timestamps and inherit video annotation boundary jitter.

### 2. FoG-STAR Pre-FoG Horizon, Turning Context & Activity-Transition Audit

| Horizon $H$ | Usable Episodes | Dropped: Task Boundary | Dropped: Prior FoG | Pre-FoG Turning (Ep Majority) | Pre-FoG Turning (Sample Count) | Activity Transitions Inside Pre-FoG | Non-Gait (`Stand=3`) in Pre-FoG | Missing `ankleR` / `ankleL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.0s (`60` samp)** | **100 / 101 (`99.01%`)** | `1` (Ep 3: `0.80s`) | `0` | **76 / 100 (`76.00%`)** | **4,548 / 6,000 (`75.80%`)** | **14 / 100 (`14.00%`)** | `12 / 100` | `0` / `6` |
| **2.0s (`120` samp)** | **97 / 101 (`96.04%`)** | `2` (Ep 3, 28) | `2` (Ep 54, 101) | **63 / 97 (`64.95%`)** | **7,020 / 11,640 (`60.31%`)** | **57 / 97 (`58.76%`)** | `14 / 97` | `0` / `5` |
| **3.0s (`180` samp)** | **93 / 101 (`92.08%`)** | `5` (all Task 7 starts) | `3` (Ep 54, 69, 101) | **42 / 93 (`45.16%`)** | **8,010 / 16,740 (`47.85%`)** | **66 / 93 (`70.97%`)** | `10 / 93` | `0` / `4` |

- **Key Analytical Findings:**
  1. **Turning Dominance (`76.00%` at 1s):** At `1.0s`, `76 / 100` episodes (`48` Left Turn, `28` Right Turn) have turning as their majority pre-FoG activity (`75.80%` by sample count; `81.00%` at the exact sample before onset). As $H$ expands to `2.0s` (`64.95%`) and `3.0s` (`45.16%`), earlier straight walking enters the pre-onset window.
  2. **High Activity-Transition Rates:** Longer horizons frequently cross behavioral boundaries—**`58.76%`** of usable `2.0s` intervals and **`70.97%`** of usable `3.0s` intervals contain multiple activity states (predominantly `Walking -> Turn` or `Standing -> Turn`). A pre-FoG classifier at $H \ge 2.0\text{ s}$ risks detecting normal gait-to-turn transitions rather than true freeze precursors.
  3. **Severe Non-FoG Exposure & Personalization Deficit:** With only **`33.20 minutes`** (`~2.08 min/manifestor`) of valid `ankleR` non-FoG gait across the `16` manifestors (`1.74–9.50 min` total per subject), FoG-STAR cannot support reliable false-alarm-per-hour estimation or subject-specific calibration followed by an independent test session.

---

## Part E — Dataset Limitations & Final Roles

### Summary of Dataset Limitations
- **DAPHNET:** Accelerometer only (no gyroscope); small cohort (`8` manifestors); derived pre-FoG labels; minimal clinical metadata.
- **FoG-STAR:** Very short recordings (`91.40 min` total, `33.20 min` valid `ankleR` non-FoG gait in manifestors); strong turning bias (`91.06%` FoG samples, `76.00%` 1s pre-FoG); high transition rates in 2s–3s pre-FoG (`58.76%–70.97%`); channel dropouts (`ankleR` `3.58%`, `back` `8.62%`); synthetic concatenated `timestamp`; derived pre-FoG labels.
- **WearGait-PD:** Low manifestor yield (`12 / 100` PD participants); discrete task protocol; gated Synapse access; derived pre-FoG labels.

### Final Dataset Roles for Gait Guard AI
1. **DAPHNET — Primary early-prediction and personalization benchmark:** Used for continuous 64 Hz replay, event-level false-alarm exposure (`/hr`), LOSO evaluation, and subject-specific personalization experiments.
2. **FoG-STAR — Secondary 6-axis IMU and turning-context benchmark:** Used specifically to test whether adding 3-axis gyroscope channels (matching MPU6050) improves pre-FoG discrimination during turning-provoked freezes and across FoG severity subtypes.
3. **WearGait-PD — Deferred, retained as a future external validation reference only:** Reserved for downstream cross-cohort validation (e.g., shank vs. ankle comparison) if Synapse access is pursued later.

---

## Verified Sources & Manual Access Reference

- **FoG-STAR:** Zenodo Record `16989602` ([https://zenodo.org/records/16989602](https://zenodo.org/records/16989602)), GitHub ([https://github.com/CristianTuretta/FoG-STAR](https://github.com/CristianTuretta/FoG-STAR)), *Scientific Data* DOI `10.1038/s41597-026-06645-1`. File-level audit verified against local `sensor_data.csv`, `clinical_data.csv`, and `FoG-Star_Analytics.ipynb`.
- **WearGait-PD:** *Scientific Data* DOI `10.1038/s41597-026-06806-2`, Synapse Project `syn52540892` ([https://www.synapse.org/Synapse:syn52540892](https://www.synapse.org/Synapse:syn52540892)). Requires manual Synapse registration, acceptance of Terms of Use, and signing the Synapse Data Use Pledge if pursued later.
