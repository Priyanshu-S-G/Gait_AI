# Gait Guard AI — Experiment 3 Results: Participant-Specific Personalization on DAPHNET

> [!NOTE]
> **Historical Baseline Snapshot (`2026-11-25`):** Preserved historical root report prior to isolated `runs/` manifest tracking. For the latest provenance-tracked run, see `research/experiments/exp3_personalization/runs/20261202T022827Z_e1b7cc/reports/experiment3_results.md`.

## 1. Experiment Overview & Protocol
- **Objective**: Evaluate whether adding limited chronological target-participant calibration data (Budgets B1, B2, B3) improves early FoG prediction over the Global baseline (B0) on the **exact same held-out target-participant test suffix**.
- **Fixed Model & Features**: Left shank accelerometer `[1, 2, 3]`, 64 Hz, 0.5 s window (32 samples), 0.25 s stride (16 samples), 18 statistical features, Random Forest (`n_estimators=100, class_weight='balanced', random_state=42, min_samples_leaf=2`).
- **Purged Chronological Split**: Per participant and horizon, eligible FoG episodes are ordered chronologically; the 50%-usable-episode boundary ends the calibration prefix, followed by a **5.0 s (320-sample) purge gap** before the held-out test suffix.
- **Retrospective Label Caveat**: DAPHNET Pre-FoG labels are retrospectively derived from video-annotated FoG onset, where the official DAPHNET documentation notes *"up to a couple of 100 ms of jitter between the onset of annotations and the effective occurrence of an event"* (`documentation.html`); they are not independently clinically annotated prodromal intervals.

---

## 2. Pooled Results Across Budgets (B0–B3)

Reported pooled figures below are **micro-averaged** (episode-weighted for sensitivity and lead times; non-FoG exposure-weighted for FA/hour). For transparency against participant imbalance, Section 2.1 also reports **macro-averaged** (unweighted 8-participant mean) sensitivity and FA/hour.

| Horizon | Budget | Calibration | Eligible Test Eps | Advance Warned | Micro Sens (%) | Median Lead (s) | Mean Lead (s) | Test Exposure (h) | Grouped FA | Micro FA / hour |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1s** | **B0** | 0 target eps (Global) | 117 | **0** | **0.00%** | N/A | N/A | 1.8279 | 15 | **8.21** |
| **1s** | **B1** | First 3 usable eps | 117 | **2** | **1.71%** | 0.25 | 0.25 | 1.8279 | 16 | **8.75** |
| **1s** | **B2** | First 5 usable eps | 117 | **2** | **1.71%** | 0.25 | 0.25 | 1.8279 | 19 | **10.39** |
| **1s** | **B3** | First 50% usable eps | 117 | **2** | **1.71%** | 0.38 | 0.38 | 1.8279 | 27 | **14.77** |
| **2s** | **B0** | 0 target eps (Global) | 111 | **13** | **11.71%** | 1.00 | 0.88 | 1.7951 | 97 | **54.04** |
| **2s** | **B1** | First 3 usable eps | 111 | **15** | **13.51%** | 1.00 | 0.83 | 1.7951 | 106 | **59.05** |
| **2s** | **B2** | First 5 usable eps | 111 | **17** | **15.32%** | 1.00 | 0.94 | 1.7951 | 101 | **56.27** |
| **2s** | **B3** | First 50% usable eps | 111 | **20** | **18.02%** | 0.88 | 0.84 | 1.7951 | 112 | **62.39** |
| **3s** | **B0** | 0 target eps (Global) | 102 | **38** | **37.25%** | 1.38 | 1.33 | 1.7722 | 319 | **180.01** |
| **3s** | **B1** | First 3 usable eps | 102 | **35** | **34.31%** | 1.25 | 1.19 | 1.7722 | 264 | **148.97** |
| **3s** | **B2** | First 5 usable eps | 102 | **36** | **35.29%** | 1.50 | 1.36 | 1.7722 | 275 | **155.18** |
| **3s** | **B3** | First 50% usable eps | 102 | **41** | **40.20%** | 1.50 | 1.41 | 1.7722 | 277 | **156.31** |

### 2.1 Micro-Averaged vs. Macro-Averaged (Participant-Averaged) Comparison

| Horizon | Budget | Micro Sens (%) | Macro Sens (%) | Micro FA / hour | Macro FA / hour |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1s** | **B0** | 0.00% | 0.00% | 8.21 | 7.92 |
| **1s** | **B1** | 1.71% | 1.79% | 8.75 | 7.89 |
| **1s** | **B2** | 1.71% | 1.79% | 10.39 | 9.17 |
| **1s** | **B3** | 1.71% | 1.43% | 14.77 | 13.61 |
| **2s** | **B0** | 11.71% | 9.87% | 54.04 | 51.84 |
| **2s** | **B1** | 13.51% | 11.84% | 59.05 | 54.64 |
| **2s** | **B2** | 15.32% | 13.93% | 56.27 | 53.65 |
| **2s** | **B3** | 18.02% | 15.92% | 62.39 | 61.45 |
| **3s** | **B0** | 37.25% | 40.59% | 180.01 | 168.06 |
| **3s** | **B1** | 34.31% | 34.97% | 148.97 | 147.87 |
| **3s** | **B2** | 35.29% | 34.03% | 155.18 | 166.30 |
| **3s** | **B3** | 40.20% | 41.37% | 156.31 | 165.09 |

---

## 3. Participant-Level Breakdown (3.0 s Horizon: B0 vs. B1 vs. B2 vs. B3)

| Participant | Budget | Cal Eps (Win) | Test Eps | Warned | Coinc (0s) | Sens (%) | Med Lead (s) | Test Exp (h) | Grouped FA | FA / hour |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S01** | B0 | 0 (0) | 11 | 3 | 0 | 27.3% | 2.00 | 0.2034 | 46 | 226.15 |
| **S01** | B1 | 3 (1630) | 11 | 2 | 0 | 18.2% | 1.75 | 0.2034 | 43 | 211.40 |
| **S01** | B2 | 5 (2267) | 11 | 2 | 0 | 18.2% | 1.75 | 0.2034 | 34 | 167.16 |
| **S01** | B3 | 11 (4220) | 11 | 2 | 0 | 18.2% | 2.12 | 0.2034 | 30 | 147.49 |
| **S02** | B0 | 0 (0) | 10 | 9 | 0 | 90.0% | 0.50 | 0.1824 | 29 | 159.03 |
| **S02** | B1 | 3 (818) | 10 | 7 | 0 | 70.0% | 0.50 | 0.1824 | 34 | 186.44 |
| **S02** | B2 | 5 (904) | 10 | 5 | 0 | 50.0% | 0.50 | 0.1824 | 46 | 252.25 |
| **S02** | B3 | 9 (2371) | 10 | 8 | 1 | 80.0% | 1.12 | 0.1824 | 61 | 334.50 |
| **S03** | B0 | 0 (0) | 18 | 8 | 0 | 44.4% | 1.75 | 0.2456 | 27 | 109.92 |
| **S03** | B1 | 3 (602) | 18 | 7 | 1 | 38.9% | 1.50 | 0.2456 | 29 | 118.07 |
| **S03** | B2 | 5 (885) | 18 | 7 | 1 | 38.9% | 1.50 | 0.2456 | 34 | 138.42 |
| **S03** | B3 | 19 (3559) | 18 | 9 | 0 | 50.0% | 1.75 | 0.2456 | 29 | 118.07 |
| **S05** | B0 | 0 (0) | 26 | 4 | 0 | 15.4% | 2.00 | 0.2188 | 27 | 123.39 |
| **S05** | B1 | 3 (379) | 26 | 6 | 0 | 23.1% | 1.62 | 0.2188 | 28 | 127.96 |
| **S05** | B2 | 5 (1035) | 26 | 6 | 0 | 23.1% | 0.88 | 0.2188 | 32 | 146.24 |
| **S05** | B3 | 27 (3596) | 26 | 5 | 0 | 19.2% | 1.50 | 0.2188 | 41 | 187.37 |
| **S06** | B0 | 0 (0) | 5 | 3 | 0 | 60.0% | 0.75 | 0.4043 | 130 | 321.54 |
| **S06** | B1 | 3 (1438) | 5 | 2 | 0 | 40.0% | 0.88 | 0.4043 | 53 | 131.09 |
| **S06** | B2 | 5 (1902) | 5 | 1 | 0 | 20.0% | 1.75 | 0.4043 | 36 | 89.04 |
| **S06** | B3 | 5 (1902) | 5 | 1 | 0 | 20.0% | 1.75 | 0.4043 | 36 | 89.04 |
| **S07** | B0 | 0 (0) | 11 | 1 | 1 | 9.1% | 1.00 | 0.1572 | 26 | 165.37 |
| **S07** | B1 | 3 (493) | 11 | 2 | 1 | 18.2% | 1.00 | 0.1572 | 25 | 159.01 |
| **S07** | B2 | 5 (1108) | 11 | 4 | 1 | 36.4% | 1.75 | 0.1572 | 24 | 152.65 |
| **S07** | B3 | 11 (3772) | 11 | 4 | 0 | 36.4% | 0.75 | 0.1572 | 18 | 114.49 |
| **S08** | B0 | 0 (0) | 7 | 1 | 0 | 14.3% | 2.50 | 0.0517 | 8 | 154.84 |
| **S08** | B1 | 3 (1071) | 7 | 1 | 0 | 14.3% | 1.00 | 0.0517 | 5 | 96.77 |
| **S08** | B2 | 5 (1348) | 7 | 1 | 0 | 14.3% | 0.75 | 0.0517 | 10 | 193.55 |
| **S08** | B3 | 7 (1826) | 7 | 3 | 0 | 42.9% | 1.50 | 0.0517 | 8 | 154.84 |
| **S09** | B0 | 0 (0) | 14 | 9 | 0 | 64.3% | 0.75 | 0.3088 | 26 | 84.21 |
| **S09** | B1 | 3 (410) | 14 | 8 | 0 | 57.1% | 1.38 | 0.3088 | 47 | 152.23 |
| **S09** | B2 | 5 (753) | 14 | 10 | 0 | 71.4% | 1.62 | 0.3088 | 59 | 191.09 |
| **S09** | B3 | 13 (1720) | 14 | 9 | 0 | 64.3% | 0.75 | 0.3088 | 54 | 174.90 |

---

## 4. Participant-Level Breakdown (2.0 s Horizon: B0 vs. B1 vs. B2 vs. B3)

| Participant | Budget | Cal Eps (Win) | Test Eps | Warned | Coinc (0s) | Sens (%) | Med Lead (s) | Test Exp (h) | Grouped FA | FA / hour |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S01** | B0 | 0 (0) | 12 | 0 | 0 | 0.0% | N/A | 0.2065 | 18 | 87.18 |
| **S01** | B1 | 3 (1630) | 12 | 0 | 0 | 0.0% | N/A | 0.2065 | 16 | 77.50 |
| **S01** | B2 | 5 (2267) | 12 | 0 | 0 | 0.0% | N/A | 0.2065 | 11 | 53.28 |
| **S01** | B3 | 11 (4220) | 12 | 1 | 0 | 8.3% | 0.50 | 0.2065 | 12 | 58.12 |
| **S02** | B0 | 0 (0) | 11 | 0 | 0 | 0.0% | N/A | 0.1788 | 7 | 39.15 |
| **S02** | B1 | 3 (817) | 11 | 1 | 0 | 9.1% | 0.25 | 0.1788 | 11 | 61.51 |
| **S02** | B2 | 5 (903) | 11 | 2 | 0 | 18.2% | 0.25 | 0.1788 | 11 | 61.51 |
| **S02** | B3 | 11 (2518) | 11 | 2 | 0 | 18.2% | 0.62 | 0.1788 | 12 | 67.11 |
| **S03** | B0 | 0 (0) | 22 | 4 | 0 | 18.2% | 0.62 | 0.2526 | 15 | 59.39 |
| **S03** | B1 | 3 (493) | 22 | 4 | 0 | 18.2% | 1.00 | 0.2526 | 13 | 51.47 |
| **S03** | B2 | 5 (764) | 22 | 4 | 0 | 18.2% | 1.25 | 0.2526 | 19 | 75.23 |
| **S03** | B3 | 21 (3526) | 22 | 8 | 0 | 36.4% | 1.00 | 0.2526 | 18 | 71.27 |
| **S05** | B0 | 0 (0) | 29 | 2 | 0 | 6.9% | 1.12 | 0.2263 | 16 | 70.72 |
| **S05** | B1 | 3 (379) | 29 | 3 | 0 | 10.3% | 0.50 | 0.2263 | 14 | 61.88 |
| **S05** | B2 | 5 (1035) | 29 | 2 | 0 | 6.9% | 1.12 | 0.2263 | 20 | 88.40 |
| **S05** | B3 | 30 (3617) | 29 | 1 | 0 | 3.5% | 1.50 | 0.2263 | 32 | 141.44 |
| **S06** | B0 | 0 (0) | 5 | 0 | 0 | 0.0% | N/A | 0.4057 | 22 | 54.23 |
| **S06** | B1 | 3 (1437) | 5 | 0 | 0 | 0.0% | N/A | 0.4057 | 17 | 41.90 |
| **S06** | B2 | 5 (1901) | 5 | 0 | 0 | 0.0% | N/A | 0.4057 | 11 | 27.11 |
| **S06** | B3 | 5 (1901) | 5 | 0 | 0 | 0.0% | N/A | 0.4057 | 11 | 27.11 |
| **S07** | B0 | 0 (0) | 11 | 2 | 0 | 18.2% | 1.25 | 0.1590 | 9 | 56.59 |
| **S07** | B1 | 3 (493) | 11 | 0 | 0 | 0.0% | N/A | 0.1590 | 10 | 62.88 |
| **S07** | B2 | 5 (1108) | 11 | 2 | 1 | 18.2% | 1.00 | 0.1590 | 5 | 31.44 |
| **S07** | B3 | 12 (3811) | 11 | 2 | 1 | 18.2% | 0.75 | 0.1590 | 8 | 50.31 |
| **S08** | B0 | 0 (0) | 7 | 0 | 0 | 0.0% | N/A | 0.0536 | 1 | 18.65 |
| **S08** | B1 | 3 (1071) | 7 | 1 | 0 | 14.3% | 0.25 | 0.0536 | 0 | 0.00 |
| **S08** | B2 | 5 (1348) | 7 | 0 | 0 | 0.0% | N/A | 0.0536 | 1 | 18.65 |
| **S08** | B3 | 7 (1826) | 7 | 0 | 1 | 0.0% | N/A | 0.0536 | 1 | 18.65 |
| **S09** | B0 | 0 (0) | 14 | 5 | 0 | 35.7% | 1.00 | 0.3126 | 9 | 28.79 |
| **S09** | B1 | 3 (410) | 14 | 6 | 0 | 42.9% | 1.00 | 0.3126 | 25 | 79.96 |
| **S09** | B2 | 5 (753) | 14 | 7 | 1 | 50.0% | 1.00 | 0.3126 | 23 | 73.57 |
| **S09** | B3 | 13 (1720) | 14 | 6 | 0 | 42.9% | 0.75 | 0.3126 | 18 | 57.57 |


---

## 5. Scientific Interpretation & Conclusions

### 5.1 Does Personalization Improve Sensitivity?
- **1.0 s Horizon**: Negligible change (**0.00%** at B0 $\rightarrow$ **1.71%** micro [2/117], **1.43%–1.79%** macro across B1–B3). With a theoretical maximum lead time of only 0.50 s, simple unweighted data pooling does not unlock reliable 1 s advance prediction.
- **2.0 s Horizon**: Both micro- and macro-averaged sensitivity increase monotonically with calibration budget (micro: **11.71% $\rightarrow$ 18.02%**; macro: **9.87% $\rightarrow$ 15.92%** from B0 to B3).
- **3.0 s Horizon**: Small calibration budgets reduce sensitivity (micro: **37.25%** B0 $\rightarrow$ **34.31%** B1 $\rightarrow$ **35.29%** B2; macro: **40.59% $\rightarrow$ 34.97% $\rightarrow$ 34.03%**). At B3, micro sensitivity rises slightly to **40.20%** (+2.95 pp), while participant-averaged macro sensitivity barely shifts (**40.59% $\rightarrow$ 41.37%**, +0.78 pp).

### 5.2 Does Personalization Reduce False Warnings/Hour?
Personalization does **not** universally reduce false warnings/hour:
- **1.0 s & 2.0 s Horizons**: Both micro- and macro-averaged false warnings/hour **increase** with personalization (1s micro: **8.21 $\rightarrow$ 14.77 / hr**, macro: **7.92 $\rightarrow$ 13.61 / hr**; 2s micro: **54.04 $\rightarrow$ 62.39 / hr**, macro: **51.84 $\rightarrow$ 61.45 / hr**).
- **3.0 s Horizon**: Exposure-weighted micro FA/hr drops from **180.01 / hr** (B0) to **148.97–156.31 / hr** (B1–B3), but this reduction is heavily driven by `S06` (whose exposure is 22.8% of total test hours and whose FA drops from **321.54 $\rightarrow$ 89.04 / hr**). On an unweighted participant basis (macro average), FA/hr remains essentially unchanged between B0 (**168.06 / hr**) and B3 (**165.09 / hr**), while participants such as `S02` (159.03 $\rightarrow$ 334.50 / hr), `S05` (123.39 $\rightarrow$ 187.37 / hr), and `S09` (84.21 $\rightarrow$ 174.90 / hr) experience substantial false-alarm *increases*.

### 5.3 Participant-Level Consistency & Non-Responders
Gains are **heterogeneous and inconsistent across participants**:
- **Positive Responders**:
  - `S07` at 3.0 s improves from **9.1% $\rightarrow$ 36.4%** sensitivity while cutting FA from 165.4 $\rightarrow$ 114.5 / hr.
  - `S08` at 3.0 s improves from **14.3% $\rightarrow$ 42.9%** at B3 with unchanged FA (154.8 / hr), though at 2.0 s `S08` remains **0.0%** at B0, B2, and B3 (14.3% at B1 only).
  - `S03` at 2.0 s doubles sensitivity from **18.2% $\rightarrow$ 36.4%** at B3.
- **Negative / Mixed Responders**:
  - `S01` and `S06` at 3.0 s lose sensitivity when personalized (`S01`: 27.3% $\rightarrow$ 18.2%; `S06`: 60.0% $\rightarrow$ 20.0%), even as their false alarms drop substantially.
  - `S02` at 3.0 s drops from **90.0% (B0) $\rightarrow$ 50.0% (B2) / 80.0% (B3)** while FA more than doubles (159.0 $\rightarrow$ 334.5 / hr).
  - `S06` at 2.0 s remains a complete **0.0% non-responder** across all budgets B0–B3 (0/5 episodes).

### 5.4 Practicality & Root Causes of Limited Gains
1. **Unweighted Sample Dilution**: Adding 379–4,220 target windows to ~45,000 source windows means the target participant constitutes only **~0.8%–8.5%** of the training data, limiting how strongly unweighted Random Forest splits adapt to individual gait signatures.
2. **Protocol Task Shift**: In DAPHNET, early calibration prefixes predominantly reflect straight-line walking and structured turns, whereas later test segments introduce unconstrained ADL tasks (fetching coffee, opening doors).
3. **Practical Onboarding Cost**: Collecting 50% of a session's FoG episodes (15–31 min, 5–33 episodes) yields only +2.95 pp (micro) / +0.78 pp (macro) sensitivity change at 3.0 s while leaving false alarms at 156–165 / hr.
4. **Retrospective Label Limitation**: DAPHNET Pre-FoG labels are retrospectively defined from video-annotated FoG onset, where the dataset documentation notes *"up to a couple of 100 ms of jitter between the onset of annotations and the effective occurrence of an event"*; they are not independently clinically annotated prodromal states.

### 5.5 Overall Conclusion
Simple unweighted data-pooling personalization on single-sensor ankle accelerometer data yields **modest, inconsistent sensitivity gains** at 2.0 s and 3.0 s and does not resolve the high false-alarm bottleneck. Meaningful clinical personalization will likely require **richer inertial sensing (e.g., gyroscope/turning awareness)**, **target-weighted or fine-tuned adaptation**, and **contextual gating** rather than unweighted pooling of 18 statistical accelerometer features.
