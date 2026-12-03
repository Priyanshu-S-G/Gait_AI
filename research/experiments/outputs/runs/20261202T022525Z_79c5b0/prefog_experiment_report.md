# Gait Guard AI — Preliminary Pre-FoG Prediction Experiment Report (Audited & Repaired)

**Date:** 2026-12-02 07:55  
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
- **Dropped Episode Reporting:** All dropped pre-FoG intervals were excluded strictly because a prior freeze episode ended within the pre-onset window ($< 1.0\text{ s}$ or $< 2.0\text{ s}$ ago). None were excluded due to pause boundaries or recording start edges (`overlaps_label_zero_or_start = 0`).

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

> **Temporal Availability Clarification:**  
> A feature window $[w_{\text{start}}, w_{\text{end}})$ cannot produce a prediction until all 64 samples have been observed at the completion boundary $w_{\text{end}}$ (`window_end_time_sec`).  
> Consequently, the immediate $[T_{\text{onset}} - 64, T_{\text{onset}})$ window completes at $T_{\text{onset}}$ ($0.0\text{ s}$ advance lead time). In the 2.0-second horizon, only the earlier $[T_{\text{onset}} - 128, T_{\text{onset}} - 64)$ window provides a positive ($1.0\text{ s}$) advance warning before motor arrest begins.

---

## 3. Leave-One-Subject-Out (LOSO) Window-Level Results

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

## 4. Repaired Event-Level Evaluation (Old vs. Corrected)

### Timing Bug Audit & Correction
- **Original Bug:** `evaluate_events()` previously computed `lead_time = fog_onset_time_sec - window_start_time_sec`. Because a 1.0 s sliding window cannot yield a prediction until sample `window_end_sample` completes (`window_end_time_sec`), using `window_start_time_sec` artificially inflated every lead time by $+1.0\text{ s}$, misclassifying onset-coincident detections ($0.0\text{ s}$ lead) as $1.0\text{ s}$ advance warnings.
- **Corrected Rule:** Lead time is computed from window completion: $\text{lead\_time\_sec} = (\text{fog\_onset\_sample} - \text{window\_end\_sample}) / 64$. Only predictions with $\text{lead\_time\_sec} > 0$ (strictly before onset) count as advance warnings. Active FoG predictions (`actual_class == 2`) and post-onset windows are strictly excluded.

### Old vs. Corrected Aggregate Comparison

| Metric | 1.0s Legacy (`window_start`) | 1.0s Corrected (`window_end > 0`) | 2.0s Legacy (`window_start`) | 2.0s Corrected (`window_end > 0`) |
| :--- | :---: | :---: | :---: | :---: |
| **Evaluated Eligible Episodes** | 236 | 236 | 223 | 223 |
| **Advance-Warned Episodes** | 4 (1.69%) | **0 (0.0%)** | 11 (4.93%) | **5 (2.24%)** |
| **Onset-Coincident Hits (0.0s Lead)** | Counted as 1.0s warning | **4** (Excluded as 0.0s) | Counted as 1.0s warning | **6** (Excluded as 0.0s) |
| **Missed Episodes (No Advance Warning)** | 232 | **236** | 212 | **218** |
| **Valid Lead Time Distribution** | [1.0] x 4 (Mean 1.0 s) | **N/A (0 valid advance warnings)** | Mean 1.45 s (1.0–2.0 s) | **Mean 1.0 s, Median 1.0 s (All 5 hits at 1.0 s)** |
| **Non-FoG Evaluation Time** | 11,433.0 s (3.18 hrs) | 11,433.0 s (3.18 hrs) | 11,210.0 s (3.11 hrs) | 11,210.0 s (3.11 hrs) |
| **Raw False-Positive Windows** | 51 | 51 | 119 | 119 |
| **Grouped False Warning Events (Gap $\le 0.0$ s)** | 48 | **48** | 111 | **111** |
| **False Warning Rate (/ hr)** | 15.11 / hr | **15.11 / hr** | 35.65 / hr | **35.65 / hr** |

### Event Association & False-Warning Grouping Rules
1. **Strict Pre-FoG Association:** Pre-FoG windows (`actual_class == 1`) are tied to a single `fog_episode_id` whose pre-onset zone $[T_{\text{onset}} - H, T_{\text{onset}})$ contains no prior FoG or label-0 pause samples. Because eligible zones are disjoint, no window can be assigned to multiple episodes.
2. **Episode De-Duplication:** Grouping by `fog_episode_id` guarantees each episode is counted at most once, taking the earliest valid window completion strictly prior to onset (`window_end_sample < fog_onset_sample`).
3. **Active-FoG Exclusion:** Active FoG windows (`actual_class == 2`) erroneously predicted as Pre-FoG (4 windows in 1s; 44 windows in 2s) are strictly excluded from advance-warning counts.
4. **False-Warning Grouping:** Pre-FoG predictions occurring during valid Non-FoG walking (`actual_class == 0`) are sorted chronologically per recording and merged into one event if the completion-to-start gap is $\le 0.0\text{ s}$ (default $0.0\text{ s}$, merging only contiguous adjacent windows).

---

## 5. Per-Participant Evaluation Breakdown

### A. 1.0-Second Horizon (Window Completion Lead Time $> 0\text{ s}$)

| Participant | FoG Episodes | Eligible Pre-FoG | Warned (>0s) | Onset-Coinc (0s) | Sens (%) | Non-FoG (hrs) | Raw / Grouped FA | FA / hr | Median Lead | Win Pre-FoG P / R / F1 | Win Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S01** | 23 | 23 | 0 | 0 | 0.0% | 0.49 | 33 / 30 | 61.29 | — | 0.00 / 0.00 / 0.00 | 0.295 |
| **S02** | 24 | 24 | 0 | 1 | 0.0% | 0.33 | 0 / 0 | 0.00 | — | 0.33 / 0.04 / 0.07 | 0.531 |
| **S03** | 49 | 48 | 0 | 2 | 0.0% | 0.46 | 7 / 7 | 15.26 | — | 0.20 / 0.04 / 0.07 | 0.493 |
| **S05** | 66 | 66 | 0 | 0 | 0.0% | 0.42 | 5 / 5 | 11.88 | — | 0.00 / 0.00 / 0.00 | 0.408 |
| **S06** | 10 | 10 | 0 | 0 | 0.0% | 0.51 | 1 / 1 | 1.95 | — | 0.00 / 0.00 / 0.00 | 0.428 |
| **S07** | 24 | 24 | 0 | 1 | 0.0% | 0.41 | 4 / 4 | 9.65 | — | 0.20 / 0.04 / 0.07 | 0.342 |
| **S08** | 14 | 14 | 0 | 0 | 0.0% | 0.15 | 0 / 0 | 0.00 | — | 0.00 / 0.00 / 0.00 | 0.342 |
| **S09** | 27 | 27 | 0 | 0 | 0.0% | 0.40 | 1 / 1 | 2.52 | — | 0.00 / 0.00 / 0.00 | 0.474 |

### B. 2.0-Second Horizon (Window Completion Lead Time $> 0\text{ s}$)

| Participant | FoG Episodes | Eligible Pre-FoG | Warned (>0s) | Onset-Coinc (0s) | Sens (%) | Non-FoG (hrs) | Raw / Grouped FA | FA / hr | Median Lead | Win Pre-FoG P / R / F1 | Win Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S01** | 23 | 23 | 0 | 0 | 0.0% | 0.48 | 35 / 33 | 68.32 | — | 0.00 / 0.00 / 0.00 | 0.272 |
| **S02** | 24 | 22 | 1 | 1 | 4.5% | 0.33 | 5 / 5 | 15.31 | 1.00 s | 0.12 / 0.05 / 0.07 | 0.525 |
| **S03** | 49 | 43 | 1 | 0 | 2.3% | 0.45 | 18 / 17 | 38.06 | 1.00 s | 0.05 / 0.01 / 0.02 | 0.486 |
| **S05** | 66 | 60 | 2 | 0 | 3.3% | 0.40 | 16 / 16 | 39.59 | 1.00 s | 0.10 / 0.02 / 0.03 | 0.428 |
| **S06** | 10 | 10 | 0 | 1 | 0.0% | 0.51 | 24 / 21 | 41.24 | — | 0.03 / 0.05 / 0.04 | 0.436 |
| **S07** | 24 | 24 | 0 | 1 | 0.0% | 0.41 | 8 / 8 | 19.62 | — | 0.08 / 0.02 / 0.03 | 0.332 |
| **S08** | 14 | 14 | 0 | 0 | 0.0% | 0.15 | 3 / 3 | 20.30 | — | 0.00 / 0.00 / 0.00 | 0.351 |
| **S09** | 27 | 27 | 1 | 3 | 3.7% | 0.39 | 10 / 8 | 20.59 | 1.00 s | 0.13 / 0.07 / 0.10 | 0.500 |

---

## 6. Fixed Participant Holdout Split (Train S01–S07, Test S08+S09)

### A. Holdout Protocol Overview
- **Training Set (6 Manifestors):** S01, S02, S03, S05, S06, S07 (10,822 windows in 1.0s; 10,809 windows in 2.0s)
- **Holdout Test Set (2 Manifestors):** S08, S09 (2,464 test windows in 1.0s; 2,464 in 2.0s)
- **Evaluation Purpose:** Validates pipeline performance and generalization on a completely held-out participant cohort without fold-by-fold re-training.

### B. Holdout Confusion Matrices & Window-Level Results

#### 1.0-Second Horizon Holdout
- **Macro F1 Score:** **0.447**
- **Confusion Matrix:**
```text
               Pred Non-FoG   Pred Pre-FoG   Pred FoG
Actual Non-FoG:      1739            1        232
Actual Pre-FoG:        18            1         22
Actual FoG:           261            1        189
```
- **Per-Class Breakdown:**
  - **Non-FoG:** Precision = 86.2%, Recall = 88.2%, F1 = 0.872 (Support: 1,972)
  - **Pre-FoG:** Precision = 33.3%, Recall = 2.4%, F1 = 0.045 (Support: 41)
  - **Active FoG:** Precision = 42.7%, Recall = 41.9%, F1 = 0.423 (Support: 451)

#### 2.0-Second Horizon Holdout
- **Macro F1 Score:** **0.447**
- **Confusion Matrix:**
```text
               Pred Non-FoG   Pred Pre-FoG   Pred FoG
Actual Non-FoG:      1749            9        173
Actual Pre-FoG:        40            4         38
Actual FoG:           279           11        161
```
- **Per-Class Breakdown:**
  - **Non-FoG:** Precision = 84.6%, Recall = 90.6%, F1 = 0.875 (Support: 1,931)
  - **Pre-FoG:** Precision = 16.7%, Recall = 4.9%, F1 = 0.075 (Support: 82)
  - **Active FoG:** Precision = 43.3%, Recall = 35.7%, F1 = 0.391 (Support: 451)

### C. Holdout Event-Level Evaluation (1.0s vs. 2.0s Horizon)

| Metric | 1.0s Holdout Corrected | 2.0s Holdout Corrected |
| :--- | :---: | :---: |
| **Eligible FoG Episodes** | 41 | 41 |
| **Advance-Warned Episodes (>0s lead)** | **0 (0.0%)** | **1 (2.44%)** |
| **Onset-Coincident Hits (0.0s lead)** | 1 | 3 |
| **Missed Episodes (No Advance Warning)** | 41 | 40 |
| **Valid Lead Time Distribution** | N/A (0 valid advance warnings) | Mean 1.0 s, Median 1.0 s |
| **Non-FoG Walking Time** | 1,972.0 s (0.55 hrs) | 1,931.0 s (0.54 hrs) |
| **Raw False-Alarm Windows** | 1 | 9 |
| **Grouped False Warning Events (Gap $\le 0.0$ s)** | **1** | **9** |
| **False Warning Rate (/ hr)** | **1.83 / hr** | **16.78 / hr** |

### D. Participant-Level Breakdown for Holdout Cohort (S08 & S09)

#### 1.0-Second Horizon
| Participant | FoG Episodes | Eligible Pre-FoG | Warned (>0s) | Onset-Coinc (0s) | Sens (%) | Non-FoG (hrs) | Raw / Grouped FA | FA / hr | Median Lead | Win Pre-FoG P / R / F1 | Win Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S08** | 14 | 14 | 0 | 0 | 0.0% | 0.15 | 0 / 0 | 0.00 | — | 0.00 / 0.00 / 0.00 | 0.344 |
| **S09** | 27 | 27 | 0 | 1 | 0.0% | 0.40 | 1 / 1 | 2.52 | — | 0.33 / 0.04 / 0.07 | 0.506 |

#### 2.0-Second Horizon
| Participant | FoG Episodes | Eligible Pre-FoG | Warned (>0s) | Onset-Coinc (0s) | Sens (%) | Non-FoG (hrs) | Raw / Grouped FA | FA / hr | Median Lead | Win Pre-FoG P / R / F1 | Win Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S08** | 14 | 14 | 0 | 0 | 0.0% | 0.15 | 1 / 1 | 6.77 | — | 0.00 / 0.00 / 0.00 | 0.343 |
| **S09** | 27 | 27 | 1 | 3 | 3.7% | 0.39 | 8 / 8 | 20.59 | 1.00 s | 0.17 / 0.07 / 0.10 | 0.502 |

---

## 7. Key Findings, Limitations & Unresolved Methodological Decisions

1. **Consequence of Window Completion Timing:**
   - With a 1.0-second non-overlapping window ending at $T_{\text{onset}}$, **0 / 236 (0.00%)** episodes receive an advance warning under LOSO (4 hits completed exactly at onset with $0.0\text{ s}$ lead time).
   - Under the 2.0-second horizon, **5 / 223 (2.24%)** episodes receive a genuine $1.0\text{ s}$ advance warning (S02: 1, S03: 1, S05: 2, S09: 1), while 6 additional hits complete exactly at onset ($0.0\text{ s}$ lead time).
2. **Marked Inter-Subject Heterogeneity:**
   - **S01** produces **61.29 / hr** false warning events in 1.0s (30 events across 0.49 hrs) and **68.32 / hr** in 2.0s with **0% episode sensitivity**. **S06** reaches **41.24 / hr** in 2.0s with **0% advance sensitivity**. By contrast, **S02** has **0.00 / hr** false warnings in 1.0s (15.31 / hr in 2.0s) and **S08** has **0.00 / hr** in 1.0s (20.30 / hr in 2.0s).
   - This sharp participant divergence directly underscores why participant-independent single-sensor ankle models fail and motivates personalized adaptation.
3. **Unresolved Methodological Decisions:**
   - **Window Stride vs. Window Length:** Non-overlapping 1.0 s windows cannot yield $>0\text{ s}$ advance warning for a 1.0 s pre-FoG horizon. Shorter windows ($0.5\text{ s}$) or overlapping strides (e.g., $0.25\text{ s}$ step) are required to obtain non-zero lead time within a 1 s horizon, though at higher inference cadence.
   - **Pre-FoG Label Ambiguity & Annotation Jitter:** DAPHNET clinical video annotations carry $\pm 100\text{--}200\text{ ms}$ boundary uncertainty; windows immediately adjacent to onset (`1–0s`) exhibit heavy confusion with active FoG ($50.4\%$ in 1s, $51.3\%$ in 2s).
   - **Non-FoG Boundary Exclusion Effect:** Masking out $[T_{\text{onset}} - H, T_{\text{onset}})$ removes those seconds from the Non-FoG evaluation denominator, slightly reducing Non-FoG exposure hours from 3.18 hrs (1s) to 3.11 hrs (2s).
   - **Clinical Validity:** Exploratory retrospective offline results; **not** clinically validated.
