# Gait Guard AI — Consolidated Experimental Results Report

> [!NOTE]
> **Historical Snapshot (`2026-11-25`, Exp 1–3 only):** Preserved early consolidation before Experiments 4–10 were added and before relocation to `research/experiments/`. For full Exp 1–10 consolidation, see [`research/experiments/experiment_summary_1_10/experiment_catalogue.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/experiment_summary_1_10/experiment_catalogue.md) and [`GAIT_GUARD_AI_COMPLETE_EXECUTION_REPORT_20261202T0837.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/GAIT_GUARD_AI_COMPLETE_EXECUTION_REPORT_20261202T0837.md).

**Date:** 2026-11-25  
**Research Topic:** *Personalized Edge Intelligence for Early Freezing-of-Gait Prediction Using Single-Sensor Wearable Inertial Data*  
**Status:** Experimental Phase Frozen & Independently Audited (Experiments 1, 2, and 3)  

---

## A. Research Objective

Gait Guard AI investigates:

> **Personalized Edge Intelligence for Early Freezing-of-Gait Prediction Using Single-Sensor Wearable Inertial Data**

This research rests on four coupled pillars:
1. **Early Prediction**: Detecting impending Freezing-of-Gait (FoG) strictly *before* clinical motor arrest onset (positive window-completion lead time $> 0.0\text{ s}$), distinguishing true anticipatory warning from concurrent FoG detection.
2. **Single-Sensor Inertial Sensing**: Restricting inference to a single wearable ankle/shank inertial sensor (`channels [1, 2, 3]`, 3-axis accelerometer in DAPHNET) to reflect practical patient wearability.
3. **Personalization**: Testing whether minimal chronological calibration data from a target individual improves early prediction sensitivity and/or false-alarm control compared to global cross-subject models.
4. **Edge Intelligence**: Constraining feature extraction and model complexity (`18` lightweight time-domain statistics + `100`-tree Random Forest) to representations potentially compatible with microcontroller-class edge targets, while distinguishing offline prototype evaluation from unvalidated embedded deployment.

---

## B. Experimental Methodology

### B.1 Dataset & Participant Selection
- **Dataset**: DAPHNET Freezing of Gait Benchmark (Bächlin et al., 2010), 17 recording sessions across 10 Parkinson's disease participants (`S01–S10`) performing straight-line walking, turning, and activities of daily living (ADL).
- **Participant Selection**:
  - **8 Freeze Manifestors Included**: `S01, S02, S03, S05, S06, S07, S08, S09` (237 total annotated FoG episodes).
  - **2 Non-Manifestors Excluded**: `S04` and `S10` (0 FoG episodes across ~50 min each; cannot evaluate Pre-FoG or FoG recall/sensitivity).

### B.2 Sensor Configuration, Windowing, and Features
- **Sensor**: Left shank/ankle 3-axis accelerometer (`channels [1, 2, 3]`: horizontal forward, vertical, horizontal lateral) at **64 Hz**.
- **Feature Set (Fixed Across All Experiments)**: 6 statistical time-domain features per axis (mean, standard deviation, min, max, RMS, mean absolute first difference) = **18 features total**.
- **Classifier (Fixed Across All Experiments)**: `RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, min_samples_leaf=2, n_jobs=-1)`. No global scaling or post-hoc threshold tuning on test sets.

### B.3 Pre-FoG Label Construction & Retrospective Nature
- **3-Class Labeling**:
  - **Class 0 (`Non-FoG`)**: Pure annotation label `1` outside all reserved pre-onset zones.
  - **Class 1 (`Pre-FoG`)**: Windows inside `[T_onset - H, T_onset)` for horizon $H \in \{1.0\text{ s}, 2.0\text{ s}, 3.0\text{ s}\}$. Episodes whose prior horizon overlaps label `0` (pause/unannotated) or label `2` (prior FoG) are strictly excluded (`236 / 237` usable at `1s`; `223 / 237` at `2s`; `206 / 237` at `3s`).
  - **Class 2 (`Active FoG`)**: Windows strictly inside annotated label `2` freeze bouts.
- **Retrospective Label Limitation**: DAPHNET does not contain independently annotated clinical prodromal Pre-FoG states. All Pre-FoG labels are **retrospectively derived** from video-annotated FoG onset, for which official DAPHNET documentation notes *"up to a couple of 100 ms of jitter between the onset of annotations and the effective occurrence of an event"* (`documentation.html`).

### B.4 Evaluation Protocols & Repaired Event Methodology
- **Window Completion Timing**: A prediction from window $[w_{\text{start}}, w_{\text{end}})$ is only available at window completion $w_{\text{end}}$. Lead time is computed as $(T_{\text{onset}} - w_{\text{end}}) / 64$.
- **Strict Advance Warning**: Only predictions with `lead_time_sec > 0.0` count as advance warnings. Predictions ending at `lead_time_sec == 0.0` are logged as `ONSET_COINCIDENT_ONLY` and excluded from advance warning sensitivity.
- **Unique Exposure & False-Warning Grouping**: Overlapping Non-FoG windows (Experiments 2 and 3) are merged via per-recording interval union so exposure is never double-counted. Consecutive or overlapping false Pre-FoG windows during Non-FoG walking (`gap <= 0.0 s`) are merged per recording into grouped false warning events.
- **Validation Protocols**:
  1. **Leave-One-Subject-Out (LOSO)** (Experiments 1 & 2): 8-fold participant-independent cross-validation.
  2. **Fixed Participant Holdout** (Experiments 1 & 2): Train `S01–S07` (excluding `S04`), test `S08 + S09`.
  3. **Purged Chronological Episode-Anchored Calibration/Test Split** (Experiment 3): Chronological prefix up to 50% of usable episodes + **5.0 s (320-sample) purge gap** $\rightarrow$ common held-out test suffix across budgets `B0–B3`.

---

## C. Experiment 1 — Initial Baseline (1.0 s Non-Overlapping Windows)

**Configuration**: `1.0 s` windows (`64` samples), non-overlapping (`stride = 64`), horizons `1.0 s` (1 window: $[T-64, T)$) and `2.0 s` (2 windows: $[T-128, T-64)$ and $[T-64, T)$). Theoretical maximum advance lead time: **0.00 s** (1s horizon) and **1.00 s** (2s horizon).

### Table C.1: Experiment 1 Corrected Results (LOSO & Holdout)
| Protocol | Horizon | Window Macro F1 | Pre-FoG F1 | Eligible Eps | Advance Warned | Episode Sensitivity | Onset-Coincident (0s) | Median / Mean Lead | Exposure (h) | Grouped FA | FA / hour |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LOSO** | **1.0 s** | 0.4126 | 0.0271 | 236 | **0** | **0.00%** | 4 | N/A | 3.1758 | 48 | **15.11** |
| **LOSO** | **2.0 s** | 0.4129 | 0.0355 | 223 | **5** | **2.24%** | 6 | 1.00 s / 1.00 s | 3.1139 | 111 | **35.65** |
| **Holdout** | **1.0 s** | 0.4467 | 0.0455 | 41 | **0** | **0.00%** | 1 | N/A | 0.5478 | 1 | **1.83** |
| **Holdout** | **2.0 s** | 0.4471 | 0.0755 | 41 | **1** | **2.44%** | 3 | 1.00 s / 1.00 s | 0.5364 | 9 | **16.78** |

**Key Experiment 1 Findings**:
- Repairing an initial lead-time bug (which had used `window_start_time_sec` instead of `window_end_time_sec`) eliminated the artificial $+1.0\text{ s}$ timing illusion: under the `1.0 s` horizon, a `1.0 s` window ending at onset yields **0.00 s** advance warning (**0.00% sensitivity**).
- Even at `2.0 s`, LOSO advance warning sensitivity was only **2.24%** (5/223 episodes) alongside **35.65 false warnings/hour**.

---

## D. Experiment 2 — Temporal Resolution (0.5 s Windows, 0.25 s Stride)

**Configuration**: `0.5 s` windows (`32` samples), `0.25 s` stride (`16` samples, 50% overlap), evaluated across `1.0 s`, `2.0 s`, and `3.0 s` horizons.
- **Theoretical Maximum Advance Lead Times**: **0.50 s** (1s: 3 windows), **1.50 s** (2s: 7 windows), **2.50 s** (3s: 11 windows).

### Table D.1: Experiment 2 Verified Results (LOSO & Holdout)
| Protocol | Horizon | Window Macro F1 | Pre-FoG F1 | Eligible Eps | Advance Warned | Episode Sensitivity | Onset-Coincident (0s) | Median / Mean Lead | Union Exposure (h) | Grouped FA | FA / hour |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LOSO** | **1.0 s** | 0.4033 | 0.0000 | 236 | **0** | **0.00%** | 0 | N/A | 3.2020 | 28 | **8.74** |
| **LOSO** | **2.0 s** | 0.4142 | 0.0365 | 223 | **24** | **10.76%** | 4 | 0.75 s / 0.81 s | 3.1385 | 180 | **57.35** |
| **LOSO** | **3.0 s** | 0.4274 | 0.0814 | 206 | **73** | **35.44%** | 2 | 1.25 s / 1.38 s | 3.0801 | 517 | **167.85** |
| **Holdout** | **1.0 s** | 0.4108 | 0.0000 | 41 | **0** | **0.00%** | 0 | N/A | 0.5534 | 1 | **1.81** |
| **Holdout** | **2.0 s** | 0.4337 | 0.0627 | 41 | **7** | **17.07%** | 0 | 0.75 s / 0.79 s | 0.5420 | 22 | **40.59** |
| **Holdout** | **3.0 s** | 0.4449 | 0.1124 | 41 | **18** | **43.90%** | 0 | 1.25 s / 1.26 s | 0.5306 | 63 | **118.73** |

### Comparison Against Experiment 1 & Sensitivity / False-Alarm Trade-Off
- **1.0 s Horizon**: Advance sensitivity stayed **0.00%** in both Experiment 1 and Experiment 2, while false alarms declined from `15.11` to `8.74 / hr` (LOSO).
- **2.0 s Horizon**: Increasing temporal resolution raised LOSO sensitivity nearly $5\times$ (**2.24% $\rightarrow$ 10.76%**, 5 $\rightarrow$ 24 episodes) and Holdout sensitivity from **2.44% $\rightarrow$ 17.07%**, at the cost of a `+60.9%` rise in LOSO false alarms (**35.65 $\rightarrow$ 57.35 / hr**).
- **3.0 s Horizon**: Extending the horizon enabled **35.44%** LOSO sensitivity (`73 / 206` episodes, median lead `1.25 s`), but caused false warnings to surge to **167.85 / hr** (~2.8 false alarms per minute of non-FoG walking).
- **Participant Concealment**: Pooled 2.0 s LOSO sensitivity (10.76%) masked **0.0% sensitivity in 3/8 participants (`S01, S06, S08`)**, while at 3.0 s `S06` reached **352.66 FA/hr** and Holdout `S08` remained **0.0% (0/14)** while `S09` drove all 18/27 warnings.

---

## E. Experiment 3 — Participant-Specific Personalization

**Protocol**: Purged chronological episode-anchored block split per participant and horizon (`50%` usable episodes prefix $\rightarrow$ **5.0 s / 320-sample purge gap** $\rightarrow$ held-out test suffix). Nested calibration budgets (`B0`: 0 target eps [Global]; `B1`: first 3 usable eps; `B2`: first 5 usable eps; `B3`: first 50% usable eps) were evaluated on the **exact same held-out test suffix** across all 8 manifestors (all budgets feasible for all 8 subjects; for `S06`, `B2 = B3 = 5` eps).

### Table E.1: Experiment 3 Pooled Micro-Averaged vs. Participant Macro-Averaged Results (B0–B3)
| Horizon | Budget | Calibration | Test Eps | Warned | Micro Sens (%) | Macro Sens (%) | Med / Mean Lead | Test Exp (h) | Grouped FA | Micro FA/hr | Macro FA/hr |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1s** | **B0** | Global (0 eps) | 117 | 0 | **0.00%** | 0.00% | N/A | 1.8279 | 15 | **8.21** | 7.92 |
| **1s** | **B1** | First 3 eps | 117 | 2 | **1.71%** | 1.79% | 0.25 s / 0.25 s | 1.8279 | 16 | **8.75** | 7.89 |
| **1s** | **B2** | First 5 eps | 117 | 2 | **1.71%** | 1.79% | 0.25 s / 0.25 s | 1.8279 | 19 | **10.39** | 9.17 |
| **1s** | **B3** | First 50% eps | 117 | 2 | **1.71%** | 1.43% | 0.38 s / 0.38 s | 1.8279 | 27 | **14.77** | 13.61 |
| **2s** | **B0** | Global (0 eps) | 111 | 13 | **11.71%** | 9.87% | 1.00 s / 0.88 s | 1.7951 | 97 | **54.04** | 51.84 |
| **2s** | **B1** | First 3 eps | 111 | 15 | **13.51%** | 11.84% | 1.00 s / 0.83 s | 1.7951 | 106 | **59.05** | 54.64 |
| **2s** | **B2** | First 5 eps | 111 | 17 | **15.32%** | 13.93% | 1.00 s / 0.94 s | 1.7951 | 101 | **56.27** | 53.65 |
| **2s** | **B3** | First 50% eps | 111 | 20 | **18.02%** | 15.92% | 0.88 s / 0.84 s | 1.7951 | 112 | **62.39** | 61.45 |
| **3s** | **B0** | Global (0 eps) | 102 | 38 | **37.25%** | 40.59% | 1.38 s / 1.33 s | 1.7722 | 319 | **180.01** | 168.06 |
| **3s** | **B1** | First 3 eps | 102 | 35 | **34.31%** | 34.97% | 1.25 s / 1.19 s | 1.7722 | 264 | **148.97** | 147.87 |
| **3s** | **B2** | First 5 eps | 102 | 36 | **35.29%** | 34.03% | 1.50 s / 1.36 s | 1.7722 | 275 | **155.18** | 166.30 |
| **3s** | **B3** | First 50% eps | 102 | 41 | **40.20%** | 41.37% | 1.50 s / 1.41 s | 1.7722 | 277 | **156.31** | 165.09 |

### Heterogeneous Outcomes & Calibration Data Requirements
- **Heterogeneous Personalization Effects**: Personalization produced **heterogeneous improvements rather than universal gains**:
  - *Positive Responders*: `S07` (`3s`: 9.1% $\rightarrow$ 36.4% sensitivity, FA 165.4 $\rightarrow$ 114.5/hr), `S08` (`3s` B3: 14.3% $\rightarrow$ 42.9%), `S03` (`2s` B3: 18.2% $\rightarrow$ 36.4%).
  - *Degradations / Non-Responders*: `S01` (`3s`: 27.3% $\rightarrow$ 18.2%), `S02` (`3s`: 90.0% B0 $\rightarrow$ 50.0% B2 / 80.0% B3 while FA surged 159.0 $\rightarrow$ 334.5/hr), `S06` (`3s`: 60.0% $\rightarrow$ 20.0%; `2s`: 0.0% across all budgets).
- **Micro vs. Macro FA/hr Divergence**: At `3.0 s`, pooled micro FA/hr dropped (`180.01 -> 156.31/hr`) primarily because `S06` (22.8% of total test non-FoG hours) dropped from `321.54 -> 89.04/hr`, whereas unweighted participant-averaged macro FA/hr was essentially unchanged (`168.06 -> 165.09/hr`). At `1.0 s` and `2.0 s`, FA/hr increased with personalization under both metrics.
- **Calibration Burden**: Achieving `B3` required `15.4–31.1 minutes` of chronological onboarding (`5–33` labeled FoG episodes, `1,720–4,220` windows), yet yielded only `+2.95 pp` micro (`+0.78 pp` macro) sensitivity change at `3.0 s`.

---

## F. Cross-Experiment Findings

1. **Temporal Resolution & Sensitivity**: Shorter, strided windows (`0.5 s` / `0.25 s` stride) materially increase advance warning opportunities compared to `1.0 s` non-overlapping windows (`2.0 s` LOSO sensitivity rose from `2.24%` to `10.76%`), because earlier sub-windows complete with positive lead time before motor arrest.
2. **Anticipation Horizon & False-Alarm Trade-Off**: Extending the horizon from `1.0 s` to `2.0 s` and `3.0 s` lifts LOSO sensitivity (`0.00%` $\rightarrow$ `10.76%` $\rightarrow$ `35.44%`), but triggers an exponential surge in false warning events (`8.74` $\rightarrow$ `57.35` $\rightarrow$ `167.85 / hr`).
3. **Participant Variability**: Cross-subject performance varies dramatically (`0%` to `90%` sensitivity; `0` to `352.7 FA/hr`). Pooled metrics routinely obscure non-responders (`S06`, `S08`) and exposure-heavy outliers (`S06`).
4. **Personalization Effectiveness**: Unweighted concatenation of target calibration windows into a ~45k-window global Random Forest pool dilutes target influence (~0.8%–8.5% sample share) and delivers modest, participant-dependent shifts rather than reliable clinical improvement.
5. **Practical Warning-System Limitations**: Across all three experiments, no tested configuration satisfies realistic closed-loop wearable cueing requirements—sensitivity above `35%` only occurs alongside `>150` false alarms per hour.

---

## G. Limitations

- **Retrospectively Derived Pre-FoG Labels**: DAPHNET does not annotate prodromal pre-FoG clinically; labels are backwards-shifted from active FoG onset.
- **Annotation Timing Uncertainty**: Official DAPHNET documentation notes *"up to a couple of 100 ms of jitter between the onset of annotations and the effective occurrence of an event"*, which directly impacts sub-second horizon precision (`0.5 s` windows, `1.0 s` horizon).
- **Small Cohort & Episode Counts**: Only `8` freeze manifestors (`206–236` usable episodes) and `2` holdout subjects (`S08`, `S09`).
- **Limited Continuous Duration**: Manifestor recordings span `35.6–65.9` minutes total per subject under scripted lab protocols (walking, turning, ADL).
- **High False-Warning Rates**: `57–180 false warnings/hour` at `2.0–3.0 s` horizons make real-time auditory/tactile cueing unusable as tested.
- **Participant-Dependent Performance**: Extreme sensitivity/FA variance across individuals prevents reliable global generalization.
- **Lack of Prospective Clinical Validation**: All evaluations are offline retrospective analyses on pre-recorded benchmarks.
- **No Demonstrated MPU6050 Acquisition Pipeline**: While an ESP32/MPU6050 acquisition sketch and host UART client exist in code (`prototype/firmware/mpu6050_acquisition/`, `prototype/acquisition/`), no physical hardware acquisition pipeline has been bench-validated on human gait.
- **No Demonstrated Embedded Inference on ESP32**: No quantized/ported Random Forest or feature pipeline executes on the ESP32 microcontroller.

---

## H. Overall Conclusion

Under strict, leakage-free event evaluation on DAPHNET using single-sensor left-shank accelerometer data and an 18-feature Random Forest baseline:
- **Increasing temporal resolution** (Experiment 2) and **extending the anticipation horizon to 2.0–3.0 s** enables measurable advance FoG warnings (`10.76%` at `2.0 s`; `35.44%` at `3.0 s` in LOSO), correcting the `0.00%` advance warning ceiling of `1.0 s` windows at a `1.0 s` horizon.
- **Unweighted chronological personalization** (Experiment 3) produces small pooled sensitivity gains at `2.0 s` (`11.71% -> 18.02%`) and `3.0 s` (`37.25% -> 40.20%` micro; `40.59% -> 41.37%` macro), but effects are heterogeneous across participants and fail to resolve prohibitive false-warning rates (`54–180 / hr`).
- **Clinical & Edge Readiness**: Neither clinically viable early FoG prediction nor validated ESP32 edge deployment has been achieved. Progress toward usable wearable pre-FoG prediction will likely require richer inertial sensing (e.g., 6-axis accelerometer + gyroscope context, particularly for turning-induced freezes as identified in FoG-STAR), target-weighted/adaptive personalization methods, false-alarm suppression/gating, and prospective physical hardware validation.
