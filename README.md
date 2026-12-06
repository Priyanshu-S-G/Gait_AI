<div align="center">

<img src="assets/branding/banner.png" alt="Gait Guard AI Banner" width="100%">

# Gait Guard AI

**Personalized Edge Intelligence for Early Freezing-of-Gait Prediction Using Single-Sensor Wearable Inertial Data**

![Python](https://img.shields.io/badge/Python-3.10%2B-0B1F3A?style=flat-square&logo=python&logoColor=22D3EE)
![Hardware](https://img.shields.io/badge/Target-ESP32%20%2B%20MPU6050-0B1F3A?style=flat-square&logo=espressif&logoColor=22D3EE)
![Datasets](https://img.shields.io/badge/Benchmarks-DAPHNET%20%C2%B7%20FoG--STAR-0891B2?style=flat-square)
![Status](https://img.shields.io/badge/Status-Experimental%20Research-0E7490?style=flat-square)

*An experimental research and engineering workspace exploring causal pre-FoG prediction, historical gait replay, normal-gait biomechanical visualization, and wearable IMU telemetry acquisition for Parkinson's disease.*

[Architecture](#project-architecture) · [Research Snapshot](#research-snapshot) · [Prototype](#prototype-preview) · [Status](#development-status) · [Documentation](#documentation-navigation)

</div>

---

## Overview

Freezing of Gait (FoG) is an episodic motor arrest in Parkinson's disease that frequently occurs during turning and gait initiation, increasing fall risk. While most wearable algorithms detect freezes **after** onset, **Gait Guard AI** investigates **causal pre-onset prediction** (`1.0–3.0 s` before annotated onset) from a single ankle/shank inertial sensor, alongside laboratory tooling for concurrent replay, simulated cue actuation, and hardware telemetry acquisition.

> [!NOTE]
> **Scientific Boundary:** Pre-FoG labels in DAPHNET and FoG-STAR are retrospectively constructed from video-annotated FoG onset rather than independent physiological pre-FoG ground truth. The research benchmarks, Streamlit replay prototype, simulated MQTT actuator, OpenSim normal-gait viewer, and physical ESP32/MPU6050 acquisition modules are **separate workstreams**, not a unified clinical or live-inference wearable system.

---

## Project Architecture

```mermaid
flowchart LR
    subgraph R["Offline Pre-FoG Research (Exp 1–10)"]
        direction TB
        DS["DAPHNET (64 Hz, 3-axis acc)\nFoG-STAR (60 Hz, 6-axis IMU)"] --> EXP["Causal Feature & LOSO Benchmarks"] --> AUD["Exp 10 SHA-256 Audit"]
    end

    subgraph P["Lab Prototype (prototype/app.py)"]
        direction TB
        DET["Concurrent FoG Detection"]
        REP["64 Hz DAPHNET Replay"] --> IPC["replay_state.json"] --> BIO["OpenSim Gait2392 Viewer\n(Normal-Gait Reference)"]
        REP -->|"MQTT QoS 0"| WOK["Wokwi ESP32 LED/Buzzer"]
    end

    subgraph H["Physical Acquisition (physical_monitor_app.py)"]
        direction TB
        ESP["ESP32 + MPU6050 (64 Hz)"] -->|"$GG UART 115200"| ACQ["Serial Client + Calibrator\n+ CSV Logger (No Live ML)"]
    end
```

---

## Research Snapshot

Across 10 audited offline experiments on **DAPHNET** (`8` manifestors, `~3.08 h` valid exposure at `3 s`) and **FoG-STAR** (`16` manifestors, `0.4704 h` valid walking/turning exposure), three findings define the current trajectory:

- **Short windows unlock lead time at high false-alarm cost (`Exp 2`):** On DAPHNET (`0.5 s` window / `0.25 s` stride, `3.0 s` horizon, `1-of-1` RF), advance sensitivity reaches `35.44%` (`73/206` episodes, `1.25 s` median lead), but generates `167.85 FA/hr`.
- **Alarm suppression & richer features improve the constrained frontier (`Exp 5–6`):** Under a nested inner-LOSO `<20 FA/hr` cap on DAPHNET (`3.0 s`), `63` causal acceleration features double sensitivity over the `18`-feature baseline (`12.14%` at `16.23 FA/hr` vs. `5.34%` at `15.26 FA/hr`), which remains insufficient for standalone cueing.
- **Turning dominates false alarms; two-stage routing is inconclusive (`Exp 7–9`):** On FoG-STAR `ankleL`, `59.5–65.3%` of raw RF false-warning windows occur during turns (`Exp 7`). Paired participant-cluster bootstrap testing (`Exp 9`, `n=1000`) shows two-stage turning routing (`Exp8_C`) yields no statistically significant sensitivity gain over `Exp7_D` (`+8.51 pp`, `95% CI: [-4.76, +20.00] pp`) while raising false alarms (`+52.55 FA/hr`).

<div align="center">
<table>
<tr>
<td width="50%" align="center">
<img src="research/experiments/exp5_false_alarm_suppression/plot_sensitivity_vs_fa.png" alt="Exp 5 Sensitivity vs False Alarms" width="100%">
<br><sub><b>Exp 5 (DAPHNET, 3 s):</b> Sensitivity vs. false-alarm trade-off across thresholds and causal confirmation.</sub>
</td>
<td width="50%" align="center">
<img src="research/experiments/exp7_gyro_turning/plot_exp7_activity_fa.png" alt="Exp 7 Activity Breakdown" width="100%">
<br><sub><b>Exp 7 (FoG-STAR, 60 Hz):</b> Raw non-FoG RF false warnings broken down by straight walking vs. turning.</sub>
</td>
</tr>
</table>
</div>

For full experiment tables, provenance manifests, and dataset-compatibility rules, see the [Experiment Catalogue](research/experiments/experiment_summary_1_10/experiment_catalogue.md) and [Research Progression](research/experiments/experiment_summary_1_10/research_progression.md).

---

## Prototype Preview

The [`prototype/`](prototype/README.md) workspace provides two isolated Streamlit applications:

- **`prototype/app.py` (3-Page Lab Demo):** Concurrent window-level FoG detection (synthetic `50 Hz` waveform, real `64 Hz` DAPHNET, or CSV upload with leakage-free chronological/cross-recording splits), `64 Hz` DAPHNET replay with simulated Wokwi MQTT (`test.mosquitto.org`, `QoS 0`), and a passive OpenSim `Gait2392` normal-gait 3D GLB reference viewer.
- **`prototype/physical_monitor_app.py` (`--server.port 8502`):** Standalone ESP32 + MPU6050 `$GG` UART monitor (`115200` baud, `64 Hz`), static resting calibration, and raw+calibrated CSV logging with live ML inference explicitly disabled (`UNKNOWN — LIVE FoG INFERENCE NOT INTEGRATED`).

<div align="center">
<table>
<tr>
<td width="50%" align="center">
<img src="assets/screenshots/fog_detection.png" alt="FoG Detection Dashboard" width="100%">
<br><sub><b>FoG Detection Dashboard:</b> Synthetic <code>50 Hz</code> waveform demo with leakage-free chronological train/test splitting and window-overlap purge.</sub>
</td>
<td width="50%" align="center">
<img src="assets/screenshots/replay_actuator.png" alt="DAPHNET Replay and Actuator" width="100%">
<br><sub><b>DAPHNET Replay &amp; Actuator:</b> Continuous <code>64 Hz</code> playback of <code>S01R02.txt</code> (trained on <code>S01R01.txt</code>) with live ankle accelerometer stream and MQTT status cards.</sub>
</td>
</tr>
<tr>
<td width="50%" align="center">
<img src="assets/demos/wokwi_mqtt_replay.gif" alt="Wokwi and MQTT Replay Demonstration" width="100%">
<br><sub><b>Live Replay → MQTT → Wokwi Demo:</b> Real-time state transitions from DAPHNET replay published via <code>test.mosquitto.org</code> (<code>QoS 0</code>) to the simulated ESP32 circuit.</sub>
</td>
<td width="50%" align="center">
<img src="assets/screenshots/wokwi_fog_detected.png" alt="Wokwi ESP32 FoG Alert Active" width="100%">
<br><sub><b>Wokwi Actuator Triggered:</b> Virtual ESP32 receiving a <code>FOG</code> command on <code>gaitguard/demo/ankle-fog-7f3a9c</code>, activating the GPIO 25 LED and GPIO 18 buzzer.</sub>
</td>
</tr>
<tr>
<td width="50%" align="center">
<img src="assets/demos/biomechanics.gif" alt="OpenSim Gait2392 3D Viewer Normal Gait" width="100%">
<br><sub><b>OpenSim Biomechanics Viewer (Normal):</b> Interactive 3D <code>Gait2392</code> normal-gait reference animation synced via <code>replay_state.json</code> while classifier status is <code>NORMAL</code>.</sub>
</td>
<td width="50%" align="center">
<img src="assets/screenshots/biomechanics_fog_detected.png" alt="OpenSim Gait2392 Paused on FoG Alert" width="100%">
<br><sub><b>Biomechanics Viewer (FoG Alert Cue):</b> Passive viewport pausing normal-gait playback at <code>t = 0.55 s</code> when replay reports <code>FOG ALERT ACTIVE</code> (not Parkinsonian kinematics).</sub>
</td>
</tr>
</table>
</div>

**Quick Launch** *(install from root [`requirements.txt`](requirements.txt); see [`prototype/README.md`](prototype/README.md) for local dataset placement)*:

```bash
pip install -r requirements.txt
streamlit run prototype/app.py
streamlit run prototype/physical_monitor_app.py --server.port 8502
```

---

## Development Status

| Workstream | Status | Scope & Qualification |
|---|---|---|
| **Offline Pre-FoG Benchmarks (`Exp 1–10`)** | **Completed (Retrospective)** | Audited with SHA-256 manifests (`Exp 1–6, 10` fresh Dec 2, 2026; `Exp 7–9` validated reuse Dec 1, 2026); non-clinical accuracy/FA |
| **Streamlit Detection, Replay & OpenSim Viewer** | **Implemented** | Concurrent detection and normal-gait reference only; requires local DAPHNET files for real-data replay |
| **Wokwi ESP32 MQTT Actuator** | **Simulated** | `QoS 0` over `test.mosquitto.org` driving a virtual LED/buzzer; no broker/actuator delivery ACK |
| **ESP32 + MPU6050 `$GG` Acquisition & Logger** | **Partially Validated (Mocked)** | Host parser, `RLock` buffering, calibration math, and CSV/JSON logging unit-tested with mocked serial; physical human-gait streaming unverified |
| **Live Physical Sensor → ML Inference & Clinical Use** | **Not Implemented / Unsupported** | Blocked on anatomical axis mapping, gravity alignment, and domain shift; no embedded ML or clinical validation |

---

## Documentation Navigation

| Topic | Document | What You Will Find |
|---|---|---|
| **Research Pipeline & Execution** | [`research/experiments/DEPENDENCY_GRAPH.md`](research/experiments/DEPENDENCY_GRAPH.md) | Module DAG, manifest/schema contracts, and CLI entrypoints for `Exp 1–10` |
| **Experiment Results** | [`research/experiments/experiment_summary_1_10/experiment_catalogue.md`](research/experiments/experiment_summary_1_10/experiment_catalogue.md) | Consolidated methodology, per-experiment metrics, and evidence classification |
| **Research Synthesis** | [`research/experiments/experiment_summary_1_10/research_progression.md`](research/experiments/experiment_summary_1_10/research_progression.md) | Cross-experiment takeaways, negative results, and DAPHNET vs. FoG-STAR rules |
| **Live-Run Execution & Audit** | [`GAIT_GUARD_AI_COMPLETE_EXECUTION_REPORT_20261202T0837.md`](GAIT_GUARD_AI_COMPLETE_EXECUTION_REPORT_20261202T0837.md) | Run IDs, SHA-256 digests, and historical-vs-fresh comparison (`Exp 1–10`) |
| **Prototype Usage & Setup** | [`prototype/README.md`](prototype/README.md) | Streamlit launch commands, dataset schemas, leakage prevention, and module guide |
| **Hardware & Serial Contract** | [`prototype/acquisition/FIRMWARE_HOST_INTERFACE.md`](prototype/acquisition/FIRMWARE_HOST_INTERFACE.md) | `$GG` UART frame syntax, XOR checksum, `64 Hz` pacing, and firmware differences |
| **Dataset Feasibility** | [`research/dataset_feasibility/dataset_feasibility_report.md`](research/dataset_feasibility/dataset_feasibility_report.md) | File-level FoG-STAR audit, WearGait-PD deferral, and compatibility constraints |
| **Repository Rules** | [`AGENT_RULES.md`](AGENT_RULES.md) | Naming, provenance, directory discipline, and research-integrity standards |

---

## Disclaimer and License

**Disclaimer:** Gait Guard AI is an experimental research and educational prototype. It is not a medical device and provides no clinical validation, diagnostic capability, or proven fall prevention.

**License:** No license has currently been specified for this repository. Public availability on GitHub does not grant permission to reuse, modify, redistribute, or commercially use the codebase or documentation. Third-party dependencies, datasets (including [DAPHNET](https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait) and [FoG-STAR](https://zenodo.org/records/16989602)), and OpenSim `Gait2392` assets remain subject to their own respective licenses and terms.
