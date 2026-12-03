# Research Progression and Cross-Experiment Synthesis

## Chronological evolution

1. **Exp1** established a DAPHNET ankle/shank accelerometer baseline and corrected the distinction between window start and window completion. The repaired result showed that 1 s non-overlapping windows cannot provide a valid advance warning at a 1 s horizon.
2. **Exp2** increased temporal resolution to 0.5 s windows / 0.25 s stride. It raised DAPHNET 3 s-horizon LOSO sensitivity to 35.44% but also raised false alarms to 167.85/h.
3. **Exp3** introduced limited target-participant adaptation with a purged chronological test suffix. Its pooled B3 improvement was small and participant dependent.
4. **Exp4** benchmarked window size, model family, and dataset compatibility. It retained the 0.5 s DAPHNET RF as a balanced baseline and found DAPHNET/FoG-STAR pooling or zero-shot transfer unsupported.
5. **Exp5** shifted focus from raw classification to causal warning policy. Temporal confirmation reduced false alarms sharply but sacrificed most sensitivity.
6. **Exp6** enriched the DAPHNET acceleration representation from 18 to 63 causal features. It improved the low-false-alarm frontier but did not establish a deployable operating point.
7. **Exp7** moved to FoG-STAR because it contains 6-axis `ankleL` IMU data. Gyroscope features and turning proxies were evaluated under 16-fold LOSO; turning emerged as the dominant error context.
8. **Exp8** introduced learned turning context and hierarchical routing. The initial report suggested a modest two-stage improvement but with higher false alarms and wide uncertainty.
9. **Exp9** tested that claim directly. The paired bootstrap did not show a statistically significant 1-of-1 sensitivity gain; activity-normalized analyses did not confirm turning false-alarm reduction.
10. **Exp10** audited the entire evidence base, reproduced Exp1–7, qualified Exp8/9, and explicitly separated completed offline evidence from unsupported clinical/embedded claims.

## Consolidated interpretation of major results

| Research stage | Dataset-specific reference result | What it established | What it did not establish |
|---|---|---|---|
| Baseline timing (Exp1) | DAPHNET 2 s: 5/223, 2.24%, 35.65 FA/h | Completion-time lead accounting matters; coarse windows fail. | Useful early predictor. |
| Temporal resolution (Exp2/4) | DAPHNET 0.5 s/3 s RF: 73/206, 35.44%, 167.85 FA/h, 1.25 s | Short overlapping windows enable advance warnings. | A clinically acceptable false-alarm rate. |
| Personalization (Exp3) | DAPHNET 3 s B0→B3: 37.25→40.20%, 180.01→156.31 FA/h | Modest pooled improvement is possible after target calibration. | Consistent participant-level benefit or zero-shot performance. |
| Causal decision rules (Exp5) | DAPHNET 2-of-3: 27/206, 13.11%, 33.12 FA/h | Temporal confirmation can reduce alarm burden 80.3%. | A low-alarm, high-sensitivity operating point; <10 FA/h was not reliable. |
| Engineered acceleration features (Exp6) | DAPHNET combined-63 nested <20: 25/206, 12.14%, 16.23 FA/h | Combined features improve sensitivity under a constrained FA target. | Standalone cueing readiness. |
| 6-axis/turning analysis (Exp7) | FoG-STAR gyro-63: 28/89, 31.46%, 297.61 FA/h | Gyro exceeds acc-only sensitivity; turning is a major confounder. | Stable clinical FA estimates from 0.4704 h exposure. |
| Hierarchical routing (Exp8/9) | Original Exp8 C: 32/89, 35.96%, 293.36 FA/h; Exp9 reproduction: 33/89, 37.08%, 286.98 FA/h | A possible sensitivity gain, with strong dependence on routing and implementation details. | Statistically significant or practically superior performance versus Exp7 D. |

## Major findings supported by the artifact record

- **Causal accounting changes conclusions.** Exp10 confirms corrections to Exp1 lead-time measurement and Exp2 overlapping-exposure computation. Event performance must be interpreted using prediction availability at window completion, strictly positive lead time, unique episode association, and non-overlapping exposure.
- **A 0.5 s window and 0.25 s stride are the recurring operational temporal setting.** They permit positive lead time at 1–3 s horizons, unlike a window that is as long as the prediction horizon.
- **The sensitivity–false-alarm trade-off is persistent.** More permissive LR/HGB approaches yield high sensitivity but enormous alarm rates; conservative trees/confirmation reduce alarms but lose episodes.
- **Richer acceleration features help under a false-alarm constraint.** Exp6 combined-63 improved DAPHNET nested <20 FA/h sensitivity from 5.34% to 12.14%, but remains insufficient for standalone cueing.
- **Gyro and turning are relevant on FoG-STAR.** Exp7 gyro-only RF outperformed acceleration-only RF on sensitivity, while 59.5–65.3% of raw false-warning windows in relevant RF configurations occurred during turns.
- **The Exp8 hierarchy is a negative/uncertain result, not a demonstrated advance.** Exp9’s 1-of-1 paired sensitivity interval includes zero and shows increased false alarms for most participants.

## Failed approaches and negative results

- Exp1 1 s windows at a 1 s horizon: 0/236 advance warnings after repair.
- DAPHNET high-sensitivity LR/HGB and FoG-STAR equivalents: false-alarm rates in the hundreds to thousands per hour.
- Exp4 zero-shot transfer between DAPHNET and FoG-STAR: 414.92–722.76 FA/h for RF; direct pooling is unsupported.
- Exp5 aggressive alarm suppression: <10 FA/h and <5 FA/h did not reliably generalize; 2-of-3 suppressed all advance warnings for S05 and S08.
- Exp6 Extra Trees: low alarms but severely low sensitivity; LR: high sensitivity but excessive alarms.
- Exp8 C: activity-normalized Exp9 results do not show reduced turning FA/activity-hour; the apparent sensitivity gain is not significant.

## Evidence classification (from Experiment 10)

> **Post-Remediation Update (Dec 2, 2026):** In [`exp10_audit.py`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp10_reproducibility_audit/exp10_audit.py) (`audit_runs/20261202T030603393655Z_fc3c9f/live_run_evidence_audit.csv`), all 9 upstream experiments have fresh completed isolated runs with valid input/output SHA-256 manifests (`Exp 7` & `Exp 8` predictions also schema-validated and recomputed for `D_AccGyro_Turning_132_RandomForest.csv` and `C_TwoStage_Hierarchical.csv`), while `independent_reproduction_claimed` stays `"No"` to reflect single-environment validation. Additionally, `Exp 4` fresh run (`20261202T023156Z_91d8a2`) updated 9 `LogisticRegression` rows under `max_iter=1000`, and `Exp 8` (`20261201T171820Z_32c43f`) resolved the prior all-zero `prob_prefog` export on Config C (`37.08%`, `291.23 FA/hr`).

| Classification | Experiments | Historical Snapshot Meaning (`2026-11-30`) |
|---|---|---|
| Reproduced | 1–7 | Audit found configuration/output support and classified causal/leakage checks as passing. This does not mean external or clinical validation. |
| Reproduced with qualifications | 8–9 | Exp8 C differs between original and Exp9 reproduction: original 32/89, 35.96%, 293.36 FA/h vs reproduction 33/89, 37.08%, 286.98 FA/h. Exp10 attributes this to multi-threaded RF tie-breaking around `P(turn) = 0.5`. |
| Exploratory | No experiment is assigned this class by Exp10 | The listed evidence classes include it, but the audit matrix does not apply it to Exp1–9. |
| Not reproducible | No experiment is assigned this class by Exp10 | Do not infer stronger reproducibility than the artifact audit’s stated scope. |
| Unsupported | Clinical validity, closed-loop cueing, embedded ESP32 inference, physical MPU6050 human-gait acquisition validation | Explicitly not completed evidence per Exp10. |

## Essential DAPHNET versus FoG-STAR distinctions

| Aspect | DAPHNET | FoG-STAR | Consequence |
|---|---|---|---|
| Rate | 64 Hz | 60 Hz | Sample windows/horizons and feature spectra differ. |
| Sensor | left-shank 3-axis acceleration | `ankleL` 3-axis acceleration; later 6-axis IMU | Exp7–9 gyro findings cannot be transferred to DAPHNET. |
| Units/orientation | milli-g and dataset-specific orientation | g and different gravity orientation | Raw vector channels are not directly compatible. |
| Exposure | ~3.08 h at principal 3 s setting | 0.4704 h valid walking/turning later setting | FA/h uncertainty is far greater on FoG-STAR. |
| Cohort/protocol | 8 included manifestors | 16 included manifestors, many short task bouts | Participant and activity distributions differ. |
| Non-FoG denominator | DAPHNET valid walking label protocol | Later FoG-STAR uses only activity 1/6/7 for non-FoG exposure | FA/h denominators are not harmonized by name alone. |

Therefore, values across the two datasets should be treated as within-dataset benchmarks only. Apparent numerical superiority across datasets is not a valid model comparison.

## Unresolved methodological and technical limitations

- Offline retrospective windows are not a prospective prediction study; label-boundary ambiguity remains.
- Exposure is especially limited for FoG-STAR. Its bootstrap intervals describe resampling variability, not external validation, feature/model selection uncertainty, or clinical transportability.
- Results use participant-held-out splits but no independent external clinical cohort.
- Exp3’s calibration evaluation uses chronologically held-out suffixes and has a different estimand/denominator from Exp2/4/5/6 LOSO.
- Reproducibility metadata in `2026-11-30` baseline artifacts lacked run manifests and extraction-cache chaining (Exp7 still uses an inline config in `exp7_evaluate.py`, whereas fresh `2026-12-01`/`2026-12-02` runs now record `source_fingerprint`, `environment`, dataset hashes, and chained `extraction_provenance.json`/`manifest.json` inside `runs/*/manifest.json`).
- Exp8 has a hard routing threshold and reports an `n_jobs=-1` boundary sensitivity. For future deterministic comparisons, serialized computation or explicit deterministic handling of boundary probabilities is needed.
- No experiment demonstrates embedded inference, sensor acquisition with an MPU6050 on human gait, latency under deployment conditions, cue delivery, safety, usability, or clinical benefit.

## Bottom line

The work establishes a defensible offline research progression: causal event evaluation, improved temporal resolution, alarm-suppression trade-offs, engineered-feature benefits under constrained false alarms, and a useful finding that turning is a difficult confounder in 6-axis FoG-STAR data. It does **not** establish a clinically usable FoG predictor. The strongest next research need is a larger continuous 6-axis cohort with pre-specified operating points, deterministic training, an external test set, and a prospective deployment-oriented protocol.
