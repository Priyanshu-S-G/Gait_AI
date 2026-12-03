# Gait Guard AI — Experiment 3 Final Audit Report

> [!NOTE]
> **Historical Audit Snapshot (`2026-11-25`):** Path references below (`prototype/experiments/`, `research/experiment3_personalization/`) predate relocation to `research/experiments/exp3_personalization/`. No `research/research/` directory exists; the latest verified run report is at `research/experiments/exp3_personalization/runs/20261202T022827Z_e1b7cc/reports/experiment3_results.md`.

**Audit Date:** 2026-11-25  
**Scope:** Independent verification of Experiment 3 code, split isolation, calibration/test parity, aggregation methodology, dataset jitter citation, and invariance of Experiments 1 and 2. No models were modified or retrained.  

---

## Verdict: **PASS WITH QUALIFICATIONS**

The Experiment 3 pipeline implementation, data splits, leakage safeguards, exported prediction CSVs, and Experiment 1/2 isolation **PASS all technical verification checks** with 100% precision. Two minor **reporting qualifications** were identified in `research/experiment3_personalization/experiment3_results.md`:
1. Reported pooled figures are exclusively **micro-averaged** (episode-weighted / exposure-weighted), without noting how exposure weighting on `S06` masks flat participant-averaged (macro) false-alarm behavior at 3.0 s (`168.06` B0 vs. `165.09` B3 macro FA/hr).
2. The parenthetical annotation jitter figure (`±100–200 ms`) in `experiment3_results.md` slightly over-specifies the exact statement in DAPHNET's `documentation.html`, which states *"up to a couple of 100 ms of jitter"*.

---

## 1. Calibration / Test Split Implementation Verification — **PASS**

Inspected `prototype/experiments/prefog_exp3_personalization.py` (`build_subject_chronology` and `partition_target_windows`) and verified programmatically across all 96 configurations (8 participants × 3 horizons × 4 budgets):

- **Chronological Ordering**: Runs are sorted chronologically (`R01 < R02 < R03`) via `cum_start` coordinates, while window extraction (`exp2.extract_3class_windows`) remains strictly confined within individual files (zero windows cross file boundaries).
- **Five-Second Purge Enforcement**: Verified `PURGE_SAMPLES = 320` (5.0 s at 64 Hz). Across all 96 runs, $\min(\text{test window start}) - \max(\text{cal window end}) \ge 320$ samples.
- **Zero Sample, Window, or Label Support Overlap**: Calibration uses `cum_we <= cal_cutoff`. Test uses `cum_ws >= purge_end_sample`, and for Pre-FoG windows (`actual_class == 1`) additionally requires `(cum_onset - H) >= purge_end_sample`. Thus neither raw samples nor anticipation zones cross the boundary.
- **Zero Target Test Leakage**: Training uses `np.vstack([X_other, X_subj[cal_local_idx]])` (`B0` uses `X_other` only). No global scaling, normalization, threshold selection, or preprocessing touches `X_te`.

---

## 2. Identical Held-Out Test Sets Across B0–B3 — **PASS**

Direct row-by-row comparison across all 12 exported CSVs (`predictions_{1s,2s,3s}_{B0,B1,B2,B3}.csv`) confirms:
- Exact identity of held-out windows (`participant_id`, `recording_file`, `window_start_sample`, `window_end_sample`, `actual_class`, `fog_onset_sample`, `fog_episode_id`) across `B0, B1, B2, B3` within every horizon (`1s`, `2s`, `3s`).
- Exact identity of `eligible_test_episodes` and `nonfog_test_exposure_hours` across `B0–B3` for every `(participant_id, horizon_sec)` pair in `exp3_participant_budget_summary.csv`.

---

## 3. Compact Participant-Level Comparison (B0 vs. B1 / B2 / B3)

From `prototype/experiments/outputs/exp3_personalization/exp3_participant_budget_summary.csv` (`Sens` = Episode Sensitivity %, `FA` = False Warnings / Hour):

### Table 3.1: 1.0 s Horizon (`H = 64` samples)
| Subj | Test Eps | B0 Sens / FA | B1 Sens / FA | B2 Sens / FA | B3 Sens / FA |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **S01** | 12 | 0.0% / 23.83 | 0.0% / 19.06 | 0.0% / 4.77 | 0.0% / 14.30 |
| **S02** | 12 | 0.0% / 0.00 | 0.0% / 0.00 | 0.0% / 0.00 | **8.3%** / 0.00 |
| **S03** | 23 | 0.0% / 11.53 | 0.0% / 15.38 | 0.0% / 11.53 | 0.0% / 38.44 |
| **S05** | 32 | 0.0% / 25.56 | 0.0% / 21.30 | 0.0% / 34.08 | **3.1%** / 42.60 |
| **S06** | 5 | 0.0% / 2.46 | 0.0% / 7.37 | 0.0% / 7.37 | 0.0% / 7.37 |
| **S07** | 12 | 0.0% / 0.00 | 0.0% / 0.00 | 0.0% / 6.17 | 0.0% / 6.17 |
| **S08** | 7 | 0.0% / 0.00 | 0.0% / 0.00 | 0.0% / 0.00 | 0.0% / 0.00 |
| **S09** | 14 | 0.0% / 0.00 | **14.3%** / 0.00 | **14.3%** / 9.48 | 0.0% / 0.00 |

### Table 3.2: 2.0 s Horizon (`H = 128` samples)
| Subj | Test Eps | B0 Sens / FA | B1 Sens / FA | B2 Sens / FA | B3 Sens / FA |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **S01** | 12 | 0.0% / 87.18 | 0.0% / 77.50 | 0.0% / 53.28 | **8.3%** / 58.12 |
| **S02** | 11 | 0.0% / 39.15 | 9.1% / 61.51 | **18.2%** / 61.51 | **18.2%** / 67.11 |
| **S03** | 22 | 18.2% / 59.39 | 18.2% / 51.47 | 18.2% / 75.23 | **36.4%** / 71.27 |
| **S05** | 29 | 6.9% / 70.72 | **10.3%** / 61.88 | 6.9% / 88.40 | 3.5% / 141.44 |
| **S06** | 5 | 0.0% / 54.23 | 0.0% / 41.90 | 0.0% / **27.11** | 0.0% / **27.11** |
| **S07** | 11 | 18.2% / 56.59 | 0.0% / 62.88 | 18.2% / **31.44** | 18.2% / 50.31 |
| **S08** | 7 | 0.0% / 18.65 | **14.3%** / **0.00** | 0.0% / 18.65 | 0.0% / 18.65 |
| **S09** | 14 | 35.7% / 28.79 | 42.9% / 79.96 | **50.0%** / 73.57 | 42.9% / 57.57 |

### Table 3.3: 3.0 s Horizon (`H = 192` samples)
| Subj | Test Eps | B0 Sens / FA | B1 Sens / FA | B2 Sens / FA | B3 Sens / FA |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **S01** | 11 | **27.3%** / 226.15 | 18.2% / 211.40 | 18.2% / 167.16 | 18.2% / **147.49** |
| **S02** | 10 | **90.0%** / 159.03 | 70.0% / 186.44 | 50.0% / 252.25 | 80.0% / 334.50 |
| **S03** | 18 | 44.4% / 109.92 | 38.9% / 118.07 | 38.9% / 138.42 | **50.0%** / 118.07 |
| **S05** | 26 | 15.4% / 123.39 | **23.1%** / 127.96 | **23.1%** / 146.24 | 19.2% / 187.37 |
| **S06** | 5 | **60.0%** / 321.54 | 40.0% / 131.09 | 20.0% / **89.04** | 20.0% / **89.04** |
| **S07** | 11 | 9.1% / 165.37 | 18.2% / 159.01 | **36.4%** / 152.65 | **36.4%** / **114.49** |
| **S08** | 7 | 14.3% / 154.84 | 14.3% / **96.77** | 14.3% / 193.55 | **42.9%** / 154.84 |
| **S09** | 14 | 64.3% / 84.21 | 57.1% / 152.23 | **71.4%** / 191.09 | 64.3% / 174.90 |

---

## 4. Pooled Aggregation Method Check

Reported pooled figures in `metrics_summary.json` and `experiment3_results.md` are computed by concatenating per-participant test predictions (`pd.concat(budget_preds_dfs[b_code])`) and passing them to `exp2.evaluate_events`:
- **Pooled Sensitivity**: **Episode-weighted (micro-averaged)** ($\sum \text{warned} / \sum \text{eligible}$).
- **Pooled FA / Hour**: **Exposure-weighted (micro-averaged)** ($\sum \text{grouped\_fa} / \sum \text{nonfog\_exposure\_hours}$).
- **Pooled Lead Time**: **Warned-episode-weighted** across all advance-warned episodes.

### Micro-Averaged (Reported) vs. Macro-Averaged (Unweighted 8-Participant Mean)

| Horizon | Budget | Micro Sens (%) | Macro Sens (%) | Micro FA/hr | Macro FA/hr |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1s** | B0 | 0.00% | 0.00% | 8.21 | 7.92 |
| **1s** | B1 | 1.71% | 1.79% | 8.75 | 7.89 |
| **1s** | B2 | 1.71% | 1.79% | 10.39 | 9.17 |
| **1s** | B3 | 1.71% | 1.43% | 14.77 | 13.61 |
| **2s** | B0 | 11.71% | 9.87% | 54.04 | 51.84 |
| **2s** | B1 | 13.51% | 11.84% | 59.05 | 54.64 |
| **2s** | B2 | 15.32% | 13.93% | 56.27 | 53.65 |
| **2s** | B3 | 18.02% | 15.92% | 62.39 | 61.45 |
| **3s** | B0 | 37.25% | 40.59% | 180.01 | 168.06 |
| **3s** | B1 | 34.31% | 34.97% | 148.97 | 147.87 |
| **3s** | B2 | 35.29% | 34.03% | 155.18 | 166.30 |
| **3s** | B3 | 40.20% | 41.37% | 156.31 | 165.09 |

**Key Qualification**: Because `S06` accounts for 22.8% of total test non-FoG hours (`0.4043 h` out of `1.7722 h`), its FA drop at 3.0 s (`321.54 -> 89.04`) dominates the pooled micro-average FA/hr (`180.01 -> 156.31`), whereas unweighted participant-averaged macro FA/hr barely shifts (`168.06 -> 165.09`). Similarly, macro-averaged sensitivity at 3.0 s shows virtually no improvement between B0 (`40.59%`) and B3 (`41.37%`).

---

## 5. Calibration Counts & B3 = First 50% Verification — **PASS**

Verified against raw DAPHNET audit episodes:
- Pre-FoG calibration window counts match exact multiples (`cal_episodes × {3, 7, 11}` for 1s, 2s, 3s) for all 96 runs.
- Every `B1` (`3` eps), `B2` (`5` eps), and `B3` calibration set contains strictly the earliest chronological eligible episodes (`valid_eps[:n_cal]`).
- `B3` calibration counts strictly equal `n_valid_episodes // 2` across all manifestors:
  - **1s (`n_valid` $\rightarrow$ `B3`)**: S01 `23→11`, S02 `24→12`, S03 `48→24`, S05 `66→33`, S06 `10→5`, S07 `24→12`, S08 `14→7`, S09 `27→13`.
  - **2s (`n_valid` $\rightarrow$ `B3`)**: S01 `23→11`, S02 `22→11`, S03 `43→21`, S05 `60→30`, S06 `10→5`, S07 `24→12`, S08 `14→7`, S09 `27→13`.
  - **3s (`n_valid` $\rightarrow$ `B3`)**: S01 `22→11`, S02 `19→9`, S03 `38→19`, S05 `54→27`, S06 `10→5`, S07 `22→11`, S08 `14→7`, S09 `27→13`.

---

## 6. Annotation Jitter Claim Verification — **QUALIFICATION**

Inspected `prototype/data/daphnet/dataset_fog_release/doc/documentation.html` lines 121–124 verbatim:
> *"Annotations were done a posteriori by video analysis. However, due to the manual process and at times hard to defined boundaries of freezes, there may be up to a couple of 100 ms of jitter between the onset of annotations and the effective occurrence of an event."*

**Finding**: The exact dataset documentation supports **"up to a couple of 100 ms of jitter"** (approx. up to ~200 ms boundary uncertainty), rather than an explicit numeric `±100–200 ms` range. Any citation of DAPHNET annotation jitter should adhere to *"up to a couple of 100 ms of jitter"* rather than `±100–200 ms`.

---

## 7. Invariance of Experiments 1 and 2 — **PASS**

Verified modification timestamps and file sizes confirm Experiments 1 and 2 were untouched:
- `prototype/experiments/prefog_baseline.py` (`2026-11-24 23:36:15`, 92,371 B)
- `prototype/experiments/outputs/metrics_summary.json` & `prefog_experiment_report.md` (`2026-11-24 23:37:09`)
- `prototype/experiments/prefog_exp2_highres.py` (`2026-11-25 07:49:42`, 65,784 B)
- `prototype/experiments/outputs/exp2_highres/metrics_summary.json` & `exp2_highres_experiment_report.md` (`2026-11-25 07:52:22`)
- `prototype/experiments/outputs/exp2_highres/exp2_audit_report.md` (`2026-11-25 08:04:01`, 24,541 B)
