# Gait Guard AI — Lab Demonstration Prototype

A local Streamlit prototype for loading real annotated gait sensor data (DAPHNET Freezing of Gait benchmark) as well as simulated waveforms, extracting sliding window features, training a Random Forest baseline, and inspecting window-level detections and replay.

---

## 1. Local Setup & Execution

### Prerequisites
- Python 3.10+
- Dependencies installed from `requirements.txt`

### Run on Windows

Open PowerShell or Command Prompt in the project folder:

```powershell
cd "c:\Users\Priyanshu\ML projects\gait-ai\prototype"
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

If PowerShell script execution is restricted, run via Command Prompt (`cmd.exe`):

```bat
cd "c:\Users\Priyanshu\ML projects\gait-ai\prototype"
.venv\Scripts\activate.bat
streamlit run app.py
```

Or invoke Python directly from the environment:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## 2. Dataset Formats & Schemas

### A. DAPHNET Freezing of Gait Dataset (Real)
- **Reference:** Bächlin et al. (2010), *IEEE Transactions on Information Technology in Biomedicine*, 14(2), 436–446.
- **Location:** `data/daphnet/dataset_fog_release/dataset/`
- **Sampling Rate:** 64 Hz (fixed, timestamps in milliseconds).
- **Physical Sensor Placements:**
  - **Ankle (shank):** 3-axis accelerometer (`ankle_fwd`, `ankle_vert`, `ankle_lat`) [Cols 1–3, units: $mg$]
  - **Thigh (above knee):** 3-axis accelerometer (`thigh_fwd`, `thigh_vert`, `thigh_lat`) [Cols 4–6, units: $mg$]
  - **Trunk (hip):** 3-axis accelerometer (`trunk_fwd`, `trunk_vert`, `trunk_lat`) [Cols 7–9, units: $mg$]
- **Ground Truth Annotation Codes (Col 10):**
  - `0`: **Not part of experiment** (sensors being placed/removed, pauses, resting, debriefing). **Must be excluded** from training and evaluation. Any sliding window containing an unannotated sample is dropped.
  - `1`: **Normal experimental activity** (standing, straight-line walking, turning, ADL tasks) $\rightarrow$ mapped to **Class 0 (Non-FoG)**.
  - `2`: **Freezing of Gait episode** (motor arrest, trembling in place, shuffling akinesia) $\rightarrow$ mapped to **Class 1 (FoG)**.
- **Recordings:** 17 files from 10 Parkinson's disease subjects (`S01R01.txt` to `S10R01.txt`). Runs with confirmed freeze events include `S01R01`, `S01R02`, `S02R01`, `S02R02`, `S03R01`, `S05R01`, `S05R02`, `S06R01`, `S07R01`, `S08R01`, `S09R01`.

### B. Built-in Simulated Demo (Synthetic)
- Purely synthetic periodic sine-wave waveforms with artificial disturbance patterns at 50 Hz.
- Columns: `time_s`, `acc_x`, `acc_y`, `acc_z`, `label`.
- Strictly for confirming that the software pipeline, UI layout, and plotting components run.

### C. Custom Uploaded CSV / TXT
- Supports comma-separated (`.csv`) or whitespace-delimited (`.txt`) files.
- Auto-detects 3-state DAPHNET annotations (`0, 1, 2`) or standard binary labels (`0, 1`).

### D. OpenSim Biomechanics Reference
- **Source:** OpenSim 4.6 `Gait2392_Simbody` tutorial normal gait model (`normal.mot`).
- **Location:** `biomechanics/outputs/normal_gait_joint_angles.csv`.
- **Purpose:** Serves as a physiological reference baseline for normal-gait lower-limb kinematics (right hip flexion, knee angle, ankle angle across a complete gait cycle).
- **Interpretation Boundary:** Demonstrates normal physiological kinematics for reference and comparison; it is **not** Parkinsonian gait, not a simulated freeze event, and not pre-onset FoG prediction.

---

## 3. Application Navigation & Workspace Modules

The Streamlit app (`prototype/app.py`) provides a 3-page sidebar selector:
- **`FoG Detection` (Default):** Sensor analytics pipeline supporting synthetic waveforms, real DAPHNET clinical recordings, and custom CSV uploads with leakage-free model evaluation (`0.5 s` / `2.0 s` windows, overlapping-sample purge gap, Random Forest).
- **`DAPHNET Replay & Actuator` (`prototype/replay/`):** Prerecorded DAPHNET 64 Hz replay, laptop-side inference, MQTT `FOG`/`CLEAR` publishing to Wokwi, and shared-state sync via `prototype/runtime/state_store.py` (`replay_state.json`).
- **`Biomechanics Reference` (`prototype/biomechanics/`):** Passive OpenSim `Gait2392` normal-gait 3D GLB viewer (`gait2392_normal_gait_preview.glb`, polling `/replay_state.json` every `250 ms`), 2D fallback skeleton, joint-angle plots, ROM summary table, and CSV export.

Standalone hardware/acquisition modules under `prototype/` (not imported by `app.py`):
- **`prototype/acquisition/`**: `$GG` serial telemetry reader/logger (`serial_client.py`) and static bias calibrator (`calibration.py`).
- **`prototype/hardware/esp32_mpu6050_acquisition/`**: PlatformIO ESP32 + MPU6050 physical build project.
- **`prototype/firmware/mpu6050_acquisition/`**: Wokwi simulation firmware (`mpu6050_acquisition.ino`, `wokwi.toml`).
- **Pre-FoG Research Benchmarks:** Relocated outside `prototype/` to [`research/experiments/`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/DEPENDENCY_GRAPH.md).

---

## 4. Methodological Rigor & Leakage Prevention

### Overlap Leakage Prevention
Sliding windows with step sizes smaller than the window length (e.g. 50% overlap) share raw sensor samples between adjacent windows. Shuffling windows randomly assigns overlapping segments to both training and test sets, artificially inflating cross-validation metrics.

To eliminate this flaw, the app provides:
1. **Contiguous Chronological Split (Within-Run, Recommended):**
   - Partitions time-series windows sequentially (e.g. first 70% of time for training, remaining 30% for testing).
   - Applies an **overlap purge gap** ($\lceil \text{window} / \text{step} \rceil$ windows) between the train and test sets to guarantee no shared raw samples exist across the split boundary.
2. **Cross-Recording Split (Subject Run Isolation):**
   - Trains the baseline model entirely on one recording session (e.g., `S01R01`) and tests on a completely separate session from the same participant (e.g., `S01R02`).
   - Completely isolates temporal context and tests subject-specific session generalization.
3. **Random Stratified Split (Educational Baseline):**
   - Retained only to demonstrate the magnitude of metric inflation caused by overlap leakage, marked with an explicit warning banner.

---

## 5. Scientific Task Scope

- **Task: Concurrent FoG Detection (Active Freeze Recognition)**
  The model detects whether an ongoing time-series window coincides with an active freeze episode according to video ground truth.
- **Not Pre-Onset Prediction:**
  The DAPHNET reference annotations label the active freeze duration. They do **not** define an anticipatory pre-freeze warning horizon (e.g., 1.0–3.0 s before onset). Predicting FoG before clinical motor arrest requires shifting label boundaries to an anticipatory prediction window.

---

## 6. Disclaimer

This software is an educational prototype and research laboratory demonstration. It is not clinical evidence and is not a medical device.
