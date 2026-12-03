# Gait Guard AI — Preliminary Pre-FoG Prediction Experiment Report

**Date:** 2026-11-18 07:58  
**Dataset:** DAPHNET Freezing of Gait Benchmark (Bächlin et al., 2010)  
**Sensor Setup:** Single 3-axis Accelerometer on Ankle (shank), 64 Hz  
**Feature Window:** 1.0-second non-overlapping windows (18 statistical time-domain features)  
**Classifier:** Random Forest Baseline (100 trees, balanced weights, leaf $\ge 2$)  
**Evaluation Protocol:** Strict Participant-Independent (Leave-One-Subject-Out CV & Subject Holdout)

---

## 1. Participant & Episode Audit

- **Total Recorded Participants:** 10 (S01 through S10 across 17 session files)
- **Included Freeze Manifestors (8):** S01, S02, S03, S05, S06, S07, S08, S09
- **Excluded Non-Manifestors (2):** S04, S10
  - *Reason for exclusion:* S04 and S10 experienced 0 freezing episodes throughout the experimental protocol. In a 3-class pre-freeze evaluation, test folds with zero positive instances cannot define recall or precision for pre-FoG or FoG.
- **Total Verified FoG Episodes:** 237 episodes
- **1.0s Horizon Usable Pre-FoG Episodes:** 236 / 237 (1 dropped due to `overlaps_prior_fog = 1`; `overlaps_label_zero_or_start = 0`)
- **2.0s Horizon Usable Pre-FoG Episodes:** 223 / 237 (14 dropped due to `overlaps_prior_fog = 14`; `overlaps_label_zero_or_start = 0`)
- **Dropped Episode Reporting:** All dropped pre-FoG intervals were excluded strictly because a prior freeze episode ended within the pre-onset window ($< 1.0\text{ s}$ or $< 2.0\text{ s}$ ago). None of the exclusions were due to pause boundaries or recording start edges (`overlaps_label_zero_or_start = 0`).

### Participant-Level Usable Episodes Verification Table

| Participant ID | Total FoG Episodes | Usable 1.0s Episodes | Usable 2.0s Episodes | Dropped 1.0s Episodes | Dropped 2.0s Episodes | Manifestor Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **S01** | 23 | 23 | 23 | 0 | 0 | Manifestor |
| **S02** | 24 | 24 | 22 | 0 | 2 | Manifestor |
| **S03** | 49 | 48 | 43 | 1 | 6 | Manifestor |
| **S04** | 0 | 0 | 0 | 0 | 0 | Non-Manifestor (Excluded) |
| **S05** | 66 | 66 | 60 | 0 | 6 | Manifestor |
| **S06** | 10 | 10 | 10 | 0 | 0 | Manifestor |
| **S07** | 24 | 24 | 24 | 0 | 0 | Manifestor |
| **S08** | 14 | 14 | 14 | 0 | 0 | Manifestor |
| **S09** | 27 | 27 | 27 | 0 | 0 | Manifestor |
| **S10** | 0 | 0 | 0 | 0 | 0 | Non-Manifestor (Excluded) |
| **TOTAL** | **237** | **236** | **223** | **1** | **14** | 8 Manifestors, 2 Excluded |

---

## 2. Window Class Distributions & Imbalance

| Horizon | Non-FoG Windows (Class 0) | Pre-FoG Windows (Class 1) | Active FoG Windows (Class 2) | Total Windows | Pre-FoG Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1.0-second Horizon** | 11,433 | 236 | 1,617 | 13,286 | **1.78%** |
| **2.0-second Horizon** | 11,210 | 446 | 1,617 | 13,273 | **3.36%** |

> **Temporal Structure Clarification (2-Second Horizon):**  
> The 2.0-second horizon consists of **two contiguous 1.0-second windows**:  
> 1. An early anticipation window covering **2–1 seconds before onset** ($[T_{\text{onset}} - 128, T_{\text{onset}} - 64)$).  
> 2. An immediate anticipation window covering **1–0 seconds before onset** ($[T_{\text{onset}} - 64, T_{\text{onset}})$).  
> Evaluating this 2-second horizon does **not** establish a guaranteed warning at exactly two seconds before onset; it evaluates whether pre-freeze gait patterns can be recognized across either sub-window in the 2-second lead-up to motor arrest.

---

## 3. Leave-One-Subject-Out (LOSO) Cross-Validation Results

### A. 1.0-Second Horizon ($H = 1.0$ s)
- **Macro F1 Score:** **0.413**
- **Confusion Matrix:**
```text
               Pred Non-FoG   Pred Pre-FoG   Pred FoG
Actual Non-FoG:      9351           51       2031
Actual Pre-FoG:       113            4        119
Actual FoG:           816            4        797
```

- **Per-Class Breakdown:**
  - **Non-FoG:** Precision = 91.0%, Recall = 81.8%, F1 = 0.861 (Support: 11,433)
  - **Pre-FoG:** Precision = 6.8%, Recall = 1.7%, F1 = 0.027 (Support: 236)
  - **Active FoG:** Precision = 27.0%, Recall = 49.3%, F1 = 0.349 (Support: 1,617)

### B. 2.0-Second Horizon ($H = 2.0$ s)
- **Macro F1 Score:** **0.413**
- **Confusion Matrix:**
```text
               Pred Non-FoG   Pred Pre-FoG   Pred FoG
Actual Non-FoG:      9091          119       2000
Actual Pre-FoG:       206           11        229
Actual FoG:           762           44        811
```

- **Per-Class Breakdown:**
  - **Non-FoG:** Precision = 90.4%, Recall = 81.1%, F1 = 0.855 (Support: 11,210)
  - **Pre-FoG:** Precision = 6.3%, Recall = 2.5%, F1 = 0.035 (Support: 446)
  - **Active FoG:** Precision = 26.7%, Recall = 50.2%, F1 = 0.348 (Support: 1,617)

---

## 4. Per-Participant Breakdown (LOSO Folds)

| Participant | Test Windows | Pre-FoG Windows | FoG Windows | Macro F1 (1.0s) | Pre-FoG F1 (1.0s) | Macro F1 (2.0s) | Pre-FoG F1 (2.0s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S01** | 1,880 | 23 | 95 | 0.295 | 0.000 | 0.272 | 0.000 |
| **S02** | 1,393 | 24 | 171 | 0.531 | 0.074 | 0.525 | 0.066 |
| **S03** | 1,962 | 48 | 263 | 0.493 | 0.069 | 0.486 | 0.019 |
| **S05** | 2,021 | 66 | 440 | 0.408 | 0.000 | 0.428 | 0.028 |
| **S06** | 1,979 | 10 | 126 | 0.428 | 0.000 | 0.436 | 0.037 |
| **S07** | 1,587 | 24 | 71 | 0.342 | 0.069 | 0.332 | 0.033 |
| **S08** | 756 | 14 | 196 | 0.342 | 0.000 | 0.351 | 0.000 |
| **S09** | 1,708 | 27 | 255 | 0.474 | 0.000 | 0.500 | 0.095 |

---

## 5. Exploratory Event-Level Evaluation

In addition to window-level metrics, predictions were analyzed at the **event level** to determine whether individual freeze episodes received an advance warning and how frequently false alarms occurred during normal walking.

### Event-Level Metrics Summary

| Metric | 1.0-Second Horizon | 2.0-Second Horizon |
| :--- | :---: | :---: |
| **Total Usable FoG Episodes Evaluated** | 236 | 223 |
| **Successfully Warned Episodes** ($\ge 1$ Pre-FoG Hit) | **4** (1.69%) | **11** (4.93%) |
| **Missed Episodes** (Zero Pre-FoG Warning) | **232** (98.3%) | **212** (95.1%) |
| **Warning Lead Time (Mean $\pm$ Range)** | 1.0 s (All 1.0 s) | 1.45 s (1.0–2.0 s) |
| **Total Non-FoG Walking Analyzed** | 11,433.0 s (3.18 hrs) | 11,210.0 s (3.11 hrs) |
| **Raw False Positive Windows** | 51 | 119 |
| **Grouped False Warning Events** (Consecutive Merged) | **48** | **111** |
| **False Warning Rate per Hour of Walking** | **15.11 / hr** | **35.65 / hr** |
| **False Warning Rate per Minute of Walking** | **0.25 / min** | **0.59 / min** |

### Event-Matching Rules & Methodological Limitations
1. **Matching Rule:** An episode is defined as successfully warned if at least one window within its verified pre-onset window is classified as Pre-FoG.
2. **Consecutive Grouping:** To prevent repeated consecutive window predictions from artificially inflating false alarm counts, adjacent Pre-FoG predictions during Non-FoG walking are merged into a single false warning event.
3. **Timing Uncertainty:** Clinical video annotation contains an inherent timing jitter of $\pm 100\text{–}200\text{ ms}$ around freeze boundaries.
4. **Offline Batch vs Causal Streaming:** These results reflect offline out-of-fold inference without online temporal filtering (such as debouncing or persistent trigger thresholds).
5. **Clinical Validity Boundary:** These event-level findings are exploratory retrospective lab calculations and do **not** demonstrate clinical efficacy or real-time safety.

---

## 6. Fixed Participant Holdout Split (Train S01–S07, Test S08+S09)

- **1.0s Horizon Macro F1:** **0.447** (Pre-FoG Precision = 33.3%, Recall = 2.4%, F1 = 0.045)
- **2.0s Horizon Macro F1:** **0.447** (Pre-FoG Precision = 16.7%, Recall = 4.9%, F1 = 0.075)

---

## 7. Key Scientific Findings & Discussion

1. **What Worked (Concurrent FoG Detection):**
   - Active FoG detection on unseen subjects remains viable (1.0s: Recall = 49.3%, Precision = 27.0%, F1 = 0.349; 2.0s: Recall = 50.2%, Precision = 26.7%, F1 = 0.348).
   - Non-FoG walking classification is robust across both horizons (1.0s: Precision = 91.0%, Recall = 81.8%, F1 = 0.861; 2.0s: Precision = 90.4%, Recall = 81.1%, F1 = 0.855).

2. **What Failed (Anticipatory Pre-FoG Prediction):**
   - **Severe Sensitivity Collapse:** Under strict participant-independent cross-validation, the single-sensor ankle baseline achieves Pre-FoG recall of only **1.7%** (1.0s horizon: 4/236 correctly detected) and **2.5%** (2.0s horizon: 11/446 correctly detected).
   - **Severe Event-Level Miss Rate:** At the event level, **98.3%** of freeze episodes in the 1.0s horizon and **95.1%** in the 2.0s horizon fail to receive any advance warning.
   - **Failure Modes:** In the 1.0s horizon, 47.9% (113/236) of pre-FoG windows are confused with ordinary walking and 50.4% (119/236) are confused with active freeze. In the 2.0s horizon, 46.2% (206/446) are confused with normal walking and 51.3% (229/446) are confused with active freeze.
   - **Extreme Prior Imbalance:** Pre-FoG represents only **1.78%** of total recording windows for the 1-second experiment and **3.36%** for the 2-second experiment.
   - **False Alarm Burden:** Grouped false warning events occur at **15.1 events/hour** (1.0s horizon) and **35.6 events/hour** (2.0s horizon). In a clinical assistive device, triggering a false cue every 1.7 to 4 minutes during ordinary walking would be clinically unacceptable.
   - **Inter-Subject Kinematic Heterogeneity:** Subtle gait modulations prior to freeze onset vary dramatically across patients. A generic global single-sensor model trained on other participants cannot distinguish patient-specific pre-freeze degradation from normal walking or early freeze.
