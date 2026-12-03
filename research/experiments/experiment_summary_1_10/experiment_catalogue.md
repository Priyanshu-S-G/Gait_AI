# Gait Guard AI: Experiment Catalogue (1–10)

## Scope and reading guide

This catalogue consolidates Experiments 1–10 under [`research/experiments/`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/DEPENDENCY_GRAPH.md) *(historically `prototype/experiments/` prior to relocation)*. Results in Sections 1–10 summarize the `2026-11-30` baseline artifacts, whereas post-remediation fresh runs (`Exp 1`–`Exp 10` on Dec 1–2, 2026) with SHA-256 dataset/output manifests are recorded in [`GAIT_GUARD_AI_COMPLETE_EXECUTION_REPORT_20261202T0837.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/GAIT_GUARD_AI_COMPLETE_EXECUTION_REPORT_20261202T0837.md) and `exp10_reproducibility_audit/audit_runs/20261202T030603393655Z_fc3c9f/live_run_evidence_audit.csv`.

Primary historical evidence: `exp10_reproducibility_audit/master_experiment_results.csv`, `reproducibility_matrix.csv`, `experiment10_report.md`, and each experiment’s report/config/result tables. Live-run manifest audit: `exp10_reproducibility_audit/audit_runs/20261202T030603393655Z_fc3c9f/live_run_evidence_audit.csv`.

## Dataset context

| Dataset | Use in this work | Participants | Sensor/data distinction | Important limitation |
|---|---|---:|---|---|
| DAPHNET | Exp1–6 primary benchmark | 8 FoG manifestors; S04/S10 excluded as non-manifestors | Left-shank 3-axis accelerometer, 64 Hz, milli-g | About 3.08–3.20 h valid non-FoG exposure at the principal settings; retrospective annotation-based labels. |
| FoG-STAR | Exp4 comparison; Exp7–9 primary benchmark | 16 FoG manifestors | `ankleL` accelerometer/gyroscope, 60 Hz, g | Only 0.4704 h walking/turning exposure at the later protocol; short task bouts, NaNs, and activity-restricted exposure. |

The compatibility audit reports differences in rate, units, gravity orientation, protocol, and activity semantics; direct pooling is unsupported (`exp4_dataset_window_benchmark/dataset_audit.md`, `experiment4_report.md`).

---

## Experiment 1 — Preliminary Pre-FoG Prediction Baseline

**Question and motivation.** Establish a causal, participant-independent single-sensor baseline and repair an early lead-time accounting error before attempting refinements.

**Data and design.** DAPHNET, 8 manifestors, left-shank 3-axis acceleration at 64 Hz. It uses 1.0 s non-overlapping windows, 18 time-domain features (mean, SD, min, max, RMS, mean absolute difference per axis), a balanced 100-tree Random Forest, and 1 s/2 s pre-FoG horizons. The three classes are non-FoG, Pre-FoG, and active FoG. Validation is 8-fold LOSO plus fixed S08/S09 holdout.

**Implementation/evaluation details.** Prediction becomes available at window completion; only `lead_time > 0` counts as an advance warning. False positive windows are grouped within recordings. The audited report states that an older calculation used window start instead of completion and inflated lead time by one second; reported repaired values use completion time (`outputs/prefog_experiment_report.md`).

**Results.** 236 eligible episodes at 1 s: 0/236 warned, 0.00%, 15.11 FA/h, no median lead. 223 eligible at 2 s: 5/223 warned, 2.24%, 35.65 FA/h, 1.00 s median lead. The fixed holdout had 0/41 warnings at 1 s and 1/41 (2.44%) at 2 s.

**Participant finding.** At 2 s, only S02, S03, S05, and S09 had advance warnings; several participants retained high false-alarm burden with no warning benefit.

**Conclusion → next step.** The 1 s window makes a 1 s horizon incapable of advance warning; 2 s remains weak. This motivates shorter, overlapping windows. **Evidence class:** Reproduced (Exp10).

## Experiment 2 — High-Resolution Temporal Pre-FoG Prediction

**Question and motivation.** Test whether 0.5 s windows with 0.25 s stride unlock usable positive lead time and improve on Exp1.

**Data and design.** DAPHNET, same 8 manifestors and left-shank 3-axis 64 Hz acceleration. A 32-sample window and 16-sample stride produce 18 statistical features; balanced 100-tree RF predicts the same 3 classes at 1/2/3 s horizons. Evaluation is LOSO and the S08/S09 holdout (`prefog_exp2_highres.py`, `exp2_highres/runs/20261202T022625Z_3fd369/`).

**Important implementation details.** Pre-onset zones are reserved from non-FoG sampling; overlapping non-FoG exposure is calculated as a per-recording interval union, avoiding double counting. Event warnings use window completion and are grouped without crossing recordings. Exp10 records that this corrected a historical overlapping-exposure error.

**LOSO results.** 1 s: 0/236, 0.00%, 8.74 FA/h, no lead. 2 s: 24/223, 10.76%, 57.35 FA/h, 0.75 s median lead. 3 s: 73/206, 35.44%, 167.85 FA/h, 1.25 s median lead. The holdout 3 s result was 18/41 (43.90%) at 118.73 FA/h; S08 had 0% at 1–2 s and remained heterogeneous at 3 s.

**Conclusion → next step.** Temporal resolution materially improved advance detection, but increased false alarms sharply. This becomes the DAPHNET baseline for personalization and alarm suppression. **Evidence class:** Reproduced (Exp10).

## Experiment 3 — Participant-Specific Personalization

**Question and motivation.** Assess whether limited chronological target-participant calibration improves the Exp2 high-resolution RF.

**Data and design.** DAPHNET, 8 manifestors, 64 Hz left-shank acceleration; 0.5 s/0.25 s windows, 18 features, 100-tree balanced RF, 1/2/3 s horizons. For each participant, a chronological calibration prefix is separated from an identical held-out suffix by a 5 s (320-sample) purge. B0 uses no target episodes; B1 uses the first 3, B2 the first 5, and B3 the first 50% usable target episodes (`prefog_exp3_personalization.py`; `exp3_personalization/runs/20261202T022827Z_e1b7cc/`).

**Validation caveat.** This is a purged chronological target-suffix evaluation, not a full LOSO result and has fewer evaluated episodes (3 s: 102). It answers adaptation after target data are available, not zero-shot generalization.

**Results.** At 3 s, reported micro sensitivity rises from 37.25% (B0) to 40.20% (B3), macro sensitivity 40.59% to 41.37%, median lead 1.38 to 1.50 s, and micro FA/h 180.01 to 156.31 (macro 168.06 to 165.09). Gains were heterogeneous: calibration improved some participants and worsened others; its unweighted inclusion diluted limited target data.

**Conclusion → next step.** Limited naive personalization is not a reliable remedy despite a small pooled gain. Exp5 instead targets the immediate false-alarm problem with causal operating rules. **Evidence class:** Reproduced (Exp10).

## Experiment 4 — Cross-Dataset and Window-Size Model Benchmark

**Question and motivation.** Select a causal temporal configuration/model family and test whether DAPHNET and FoG-STAR could support shared modelling.

**Data and design.** DAPHNET (8 manifestors, 64 Hz left-shank 3-axis) and FoG-STAR (16 manifestors, 60 Hz `ankleL` 3-axis) were evaluated separately. It sweeps 0.25/0.5/1/2 s windows with 50% overlap, 1/2/3 s horizons, 18 features, and Logistic Regression, RF, Extra Trees, and HistGradientBoosting. Validation is 8-fold LOSO for DAPHNET and 16-fold LOSO for FoG-STAR. A harmonized 60 Hz acceleration-magnitude zero-shot transfer check is separate (`experiment4_config.json`, `benchmark_results.csv`, `cross_dataset_results.csv`).

**Results and participant findings.** At DAPHNET 0.5 s/3 s, RF yields 73/206, 35.44%, 167.85 FA/h, 1.25 s median lead; sensitivity ranges 7.14–66.67% across participants. FoG-STAR 0.5 s/3 s RF yields 23/89, 25.84%, 397.52 FA/h, 1.00 s lead; 8/16 participants have 0% sensitivity. Higher-sensitivity LR/HGB settings create 1,000+ FA/h. Cross-dataset RF transfer produces 722.76 FA/h (DAPHNET→FoG-STAR) and 414.92 FA/h (FoG-STAR→DAPHNET).

**Conclusion → next step.** A 0.5 s/0.25 s DAPHNET RF is the pragmatic baseline, while direct dataset pooling/zero-shot transfer is unsupported. Exp5 investigates suppression before changing sensing. **Evidence class:** Reproduced (Exp10).

## Experiment 5 — False-Alarm Suppression and Practical Prediction Optimization

**Question and motivation.** Reduce the Exp4 DAPHNET RF’s 167.85 FA/h through causal thresholds, temporal confirmation, cooldowns, and leakage-controlled operating-point selection.

**Data and design.** DAPHNET, 8 manifestors, 206 eligible episodes, 3.0801 h exposure; left-shank 3-axis, 64 Hz; 0.5 s/0.25 s, 3 s horizon, 18 features, 100-tree RF. It evaluates threshold sweeps, k-of-n temporal rules, cooldowns, and nested inner-LOSO choices on outer LOSO folds (`experiment5_config.json`, `run_exp5_benchmark.py`).

**Important details.** Confirmation resets over recordings/discontinuities and triggers are emitted causally; the nested selection chooses threshold/rule from outer-training participants rather than the held-out participant. A separate chronological calibration study uses a 5 s purge.

**Results.** Baseline reproduction: 73/206, 35.44%, 167.85 FA/h, 1.25 s median lead. Argmax + 2-of-3: 27/206, 13.11%, 33.12 FA/h, 0.75 s; an 80.3% FA reduction. Nested <50 FA/h: 27/206, 13.11%, 42.86 FA/h. Nested <20: 11/206, 5.34%, 15.26 FA/h, 0.50 s. <10 and <5 FA/h were not achieved out of sample. Under 2-of-3, FA/hr fell for all 8 participants, but S05 and S08 fell to 0% sensitivity.

**Conclusion → next step.** Post-processing provides a clear trade-off but no clinically usable point. Exp6 tests whether richer causal acceleration features improve that frontier. **Evidence class:** Reproduced (Exp10).

## Experiment 6 — Predictive Feature Engineering

**Question and motivation.** Determine whether causal frequency, temporal-dynamics, and cross-axis acceleration features improve early prediction over the 18-feature DAPHNET baseline.

**Data and design.** DAPHNET, 8 manifestors, 206 episodes, 3.0801 h exposure; 64 Hz left-shank 3-axis; 0.5 s/0.25 s and 3 s horizon. Feature sets are 18 baseline, +frequency (42), +temporal (27), +cross-axis (30), and combined 63; models are RF, Extra Trees, and LR, with 1-of-1/2-of-3 and nested operating points (`experiment6_config.json`, `exp6_pipeline.py`).

**Results.** RF combined-63 1-of-1: 49/206, 23.79%, 53.57 FA/h, 1.50 s median lead. It reduces FA/h versus the 18-feature baseline (167.85) but also reduces raw sensitivity (35.44%). At nested <20 FA/h, combined-63 reaches 25/206, 12.14%, 16.23 FA/h, 1.50 s versus baseline 5.34% at 15.26 FA/h. Feature importance ranks frequency and cross-axis measures prominently. Extra Trees is conservative (combined-63 2.91%, 3.90 FA/h); LR is aggressive (89.32%, 884.70 FA/h).

**Conclusion → next step.** Richer acceleration features improve the constrained FA frontier but remain non-clinical, motivating use of gyroscope data and turning context on FoG-STAR. **Evidence class:** Reproduced (Exp10).

## Experiment 7 — Gyroscope Integration and Turning-Aware Prediction

**Question and motivation.** Determine whether 6-axis ankle IMU features and causal turning proxies improve FoG-STAR prediction; DAPHNET lacks gyro channels.

**Data and design.** FoG-STAR, 16 manifestors, 89 eligible episodes, 0.4704 h valid walking/turning exposure; `ankleL` acc+gyro at 60 Hz; 0.5 s/0.25 s and 3 s horizon. Per-sensor 63 features combine basic, frequency, temporal, and cross-axis terms. The 132-feature setting appends six causal gyro turning proxies. RF, Extra Trees, and LR use 16-fold LOSO (`exp7_feature_extraction.py`, `exp7_evaluate.py`, `experiment7_report.md`).

**Results.** RF acceleration-63: 16/89, 17.98%, 214.70 FA/h, 1.875 s lead. Gyro-63: 28/89, 31.46%, 297.61 FA/h, 1.50 s. Acc+gyro+turning-132: 25/89, 28.09%, 240.21 FA/h, 2.50 s. With 2-of-3, the 132 feature setting is 4/89, 4.49%, 46.77 FA/h. LR obtains 79/89 (88.76%) but 1,398.76 FA/h. Turning accounts for 59.5–65.3% of RF raw false-warning windows for gyro/6-axis models.

**Conclusion → next step.** Gyro helps relative to acceleration-only, but turning dominates false alarms and tiny exposure produces unstable FA estimates. Exp8 explicitly models turning context. **Evidence class:** Reproduced (Exp10).

## Experiment 8 — Turning-Aware False-Alarm Suppression

**Question and motivation.** Test whether a learned turning-context classifier and two-stage routing improve Exp7’s 132-feature turning-proxy RF.

**Data and design.** FoG-STAR cached Exp7 features; 16 participants, 89 episodes, 0.4704 h exposure; 60 Hz ankleL 6-axis; 0.5 s/0.25 s, 3 s. Config B appends out-of-fold Stage-1 `P(turning)`; C routes predicted straight/turn windows to separate RFs; D raises the Pre-FoG threshold to 0.35 during predicted turns. Stage-1 is trained on outer-training participants and inner 3-fold GroupKFold produces training probabilities for stacking. Evaluation is 16-fold LOSO with 1,000 participant-cluster bootstrap CIs (`run_exp8_benchmark.py`, `exp8_pipeline.py`, `experiment8_config.json`).

**Reported results.** C two-stage: 32/89, 35.96% [26.4,44.7], 293.36 FA/h [185.8,400.1], 2.50 s in 1-of-1; 8/89, 8.99% [2.9,14.4], 46.77 FA/h [13.2,90.5], 2.25 s in 2-of-3. It reduces raw turning-warning share from 60.65% for Exp7 D to 48.50%, but increases straight raw warnings (61→86). D has higher sensitivity (44.94%) and worse FA/h (395.39).

**Critical discrepancy.** Exp9 re-execution reports C as 33/89, 37.08%, 286.98 FA/h—not the Exp8 32/89, 35.96%, 293.36 FA/h. Exp10 attributes the one-episode/three-event difference to `n_jobs=-1` floating-point tie-breaking near the hard `P(turn) >= 0.5` boundary; neither output was overwritten (`discrepancy_log.md`).

**Conclusion → next step.** The apparent C improvement requires paired statistical testing and is not a clinical solution. **Evidence class:** Reproduced with qualifications (Exp10).

## Experiment 9 — Robustness and Statistical Validation

**Question and motivation.** Determine whether Exp8 C is statistically and practically superior to Exp7 D, and normalize false alarms by activity exposure.

**Data and design.** FoG-STAR, same 16 participants/89 episodes/0.4704 h, ankleL 6-axis, 0.5 s/0.25 s, 3 s. It reproduces paired OOF predictions, compares participant and recording outcomes, computes activity-normalized rates, lead-time distributions, and 1,000 paired participant-cluster bootstrap resamples (`exp9_analysis.py`, `experiment9_config.json`).

**Results.** At 1-of-1, the paired difference is +8.51 percentage points sensitivity, 95% CI [-4.76,+20.00], and +48.27 FA/h, CI [-11.48,+104.65]; therefore the sensitivity improvement is not significant at alpha=.05. At 2-of-3, the sensitivity delta is +4.31 pp [0.00,+8.79] and FA delta +0.37 [-13.96,+19.31]. Exp8 C improves sensitivity in 7/16 participants, worsens it in 3, is unchanged in 6; FA rises in 11/16. Turn FA/activity-hour is 2.7–3.7× straight walking, and C does not lower it.

**Conclusion → next step.** The hierarchical method is not statistically or practically superior to Exp7 D. Exp10 formalizes the evidence boundary. **Evidence class:** Reproduced with qualifications (Exp10).

## Experiment 10 — Reproducibility and Final Evidence Audit

**Question and motivation.** Audit Exp1–9 artifacts, reconcile historical defects, and identify results safe for research reference without training new models.

**Design and outputs.** No model training is performed. The audit creates `master_experiment_results.csv`, `reproducibility_matrix.csv`, the final report, and a discrepancy log (`experiment10_config.json`, `exp10_audit.py`).

**Findings.** Exp1–7 are classified **Reproduced**. Exp8 and Exp9 are **Reproduced with qualifications** due to the Exp8 C nondeterministic reproduction discrepancy. The audit records resolved historical defects: Exp1 lead time was based on start rather than completion; Exp2 overlap inflated exposure; FoG-STAR timestamp documentation conflicts with the observed seconds-scale CSV; FoG-STAR non-FoG exposure is restricted to activities 1/6/7.

**Boundary.** Exp10 explicitly marks clinical validity, real-time closed-loop cueing, embedded ESP32 inference, and physical MPU6050 human-gait acquisition validation as unsupported—not completed evidence.

---

## Shared limitations and interpretation rules

- These are retrospective offline benchmarks with event definitions derived from annotations; they are not clinical validation.
- Causal window completion, episode de-duplication, and grouped false-event accounting are central to comparability; historical outputs before their audited repair should not be reused.
- “FA/hour” denominators differ substantially by dataset and exposure definition. Especially on FoG-STAR’s 0.4704 h, a handful of events materially changes the rate.
- Exp3’s chronological personalization suffix is not comparable to complete LOSO aggregate results.
- Model/feature/configuration exploration can introduce selection effects; Exp5/6 nested operating-point analyses address held-out threshold selection, while Exp8 fixed decision boundaries lack equivalent documented selection provenance.
- No evidence supports an embedded implementation, real-time end-to-end latency, prospective deployment, human MPU6050 validation, or clinical cueing readiness.
