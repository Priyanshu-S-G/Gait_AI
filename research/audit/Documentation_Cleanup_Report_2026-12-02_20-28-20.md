# Documentation Cleanup & Living-Doc Reconciliation Report

- **Timestamp:** `2026-12-02 20:28:20 IST`
- **Scope:** Repository-wide Markdown and living-scaffold cleanup across [`AGENT_RULES.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/AGENT_RULES.md), `research/`, `prototype/`, `lit_review/`, and `agent_screening/`
- **Constraints Applied:** Preserved all `runs/`, `audit_runs/`, CSV/JSON data artifacts, `backup_pre_repair/`, `.py` source files, experiment configs, model artifacts, and manifest-hashed run outputs; historical reports preserved with top-of-file snapshot/supersession notices rather than metric rewrites.

---

## 1. Files Deleted (13 Confirmed Obsolete / Exact Duplicate `.md` Files)

| # | Deleted File | Classification & Reason |
| :--- | :--- | :--- |
| 1 | `GAIT_GUARD_AI_REMEDIATION_RECONNAISSANCE.md` | Superseded intermediate remediation reconnaissance report (Nov 30–Dec 1); superseded by [`GAIT_GUARD_AI_FOLLOWUP_REMEDIATION_REPORT_20261201T2255.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/GAIT_GUARD_AI_FOLLOWUP_REMEDIATION_REPORT_20261201T2255.md) and [`GAIT_GUARD_AI_COMPLETE_EXECUTION_REPORT_20261202T0837.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/GAIT_GUARD_AI_COMPLETE_EXECUTION_REPORT_20261202T0837.md). |
| 2 | `GAIT_GUARD_AI_FINAL_VERIFICATION_REPORT.md` | Superseded pre-followup verification report (plus prohibited `FINAL` filename per [`AGENT_RULES.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/AGENT_RULES.md)). |
| 3 | `GAIT_GUARD_AI_INFRASTRUCTURE_REMEDIATION_REPORT.md` | Superseded initial infrastructure repair report prior to follow-up remediation (`2026-12-01`). |
| 4 | `RESEARCH_MIGRATION_INVENTORY.md` | Temporary Step 1–4 migration inventory from moving `prototype/experiments/` to `research/experiments/`; replaced by [`research/experiments/DEPENDENCY_GRAPH.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/DEPENDENCY_GRAPH.md) and [`PROJECT_SCAFFOLD.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/PROJECT_SCAFFOLD.md). |
| 5 | `research/experiments/exp3_personalization/experiment3_feasibility.md` | Completed pre-execution Exp 3 feasibility study. |
| 6 | `research/experiments/exp3_personalization/research_status_and_next_steps.md` | Stale Exp 3–era roadmap superseded by Exp 4–10 and root execution reports. |
| 7 | `agent_screening/outputs/screening_summary.md` | Byte-for-byte duplicate (`sha256[:16] = 81611ee7069a4b4d`) of [`lit_review/screening/title_abstract/ta_screening_summary_pubmed_baseline.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/lit_review/screening/title_abstract/ta_screening_summary_pubmed_baseline.md). |
| 8 | `lit_review/screening/title_abstract/staging/phase_4_reconciliation_summary.md` | Byte-for-byte duplicate (`sha256[:16] = 71317241e4a9bdb0`) of [`lit_review/deduplication/phase_4_reconciliation_summary.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/lit_review/deduplication/phase_4_reconciliation_summary.md). |
| 9 | `agent_screening/outputs/multi_database_migration_plan.md` | Completed legacy literature-review migration plan (`2026-10-19`). |
| 10 | `agent_screening/outputs/phase_1_2_migration_report.md` | Completed legacy Phase 1–2 migration log (`2026-10-19`). |
| 11 | `agent_screening/outputs/phase_3b_query_preparation_log.md` | Completed legacy query-preparation log (`2026-10-19`). |
| 12 | `agent_screening/outputs/phase_3b_ieee_ingestion_report.md` | Completed IEEE Xplore ingestion log (`2026-10-19`); metrics summarized in [`lit_review/deduplication/phase_4_reconciliation_summary.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/lit_review/deduplication/phase_4_reconciliation_summary.md). |
| 13 | `agent_screening/outputs/post_cleanup_validation_report.md` | Completed legacy `agent_screening` cleanup validation report (`2026-10-19`). |

---

## 2. Files Updated (21 Total: 8 Living / Audit Logs, 13 Historical Snapshot Notices)

### 2.1 Living Documentation & Active Logs (8)

| File | Summary of Update |
| :--- | :--- |
| [`PROJECT_SCAFFOLD.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/PROJECT_SCAFFOLD.md) | Updated date to `2026-12-02`; removed stale `research/research/experiment3_personalization/` and deleted `agent_screening/outputs/*.md` refs; documented [`AGENT_RULES.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/AGENT_RULES.md), `prototype/runtime/`, `prototype/hardware/`, `prototype/acquisition/`, `research/experiments/shared/`, `runs/`, [`DEPENDENCY_GRAPH.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/DEPENDENCY_GRAPH.md), and [`GAIT_GUARD_AI_COMPLETE_EXECUTION_REPORT_20261202T0837.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/GAIT_GUARD_AI_COMPLETE_EXECUTION_REPORT_20261202T0837.md). |
| [`PROJECT_SCAFFOLD.json`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/PROJECT_SCAFFOLD.json) | Updated `last_audited` (`"2026-12-02"`), `stage`, `directory_map` (removed stale `research/experiment3_personalization/` and `research/research/experiment3_personalization/`, added `prototype/runtime/` and `prototype/hardware/`), and `architecture_boundaries`. |
| [`prototype/README.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/prototype/README.md) | Updated Section 3 to include DAPHNET Replay & Actuator, [`prototype/runtime/state_store.py`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/prototype/runtime/state_store.py), OpenSim Gait2392 3D GLB synchronization, standalone hardware/acquisition/firmware directories, and relocation pointer to [`DEPENDENCY_GRAPH.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/DEPENDENCY_GRAPH.md). |
| [`lit_review/screening/title_abstract/ta_screening_summary_pubmed_baseline.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/lit_review/screening/title_abstract/ta_screening_summary_pubmed_baseline.md) | Corrected broken header and Section 6 references from empty `agent_screening/inputs/pubmed_unique.csv`, deleted `screening_summary.md`, and shorthand `papers/` / CSV names to canonical `lit_review/` paths (retaining explicit legacy snapshot note). |
| [`lit_review/synthesis/seed_crosswalk/seed_crosswalk_summary.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/lit_review/synthesis/seed_crosswalk/seed_crosswalk_summary.md) | Updated header and PRISMA note from legacy `agent_screening/outputs/seed_crosswalk/` / `screening_decisions.csv` to canonical `lit_review/` paths (noting preserved legacy snapshots). |
| [`research/experiments/experiment_summary_1_10/experiment_catalogue.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/experiment_summary_1_10/experiment_catalogue.md) | Replaced legacy `prototype/experiments/` and `outputs/exp2_highres/` refs with `research/experiments/` and linked post-remediation run outcomes (`2026-12-01`/`2026-12-02`). |
| [`research/experiments/experiment_summary_1_10/research_progression.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/experiment_summary_1_10/research_progression.md) | Removed obsolete claim that `exp8` used an unhashed cache without `extraction_provenance.json`; added post-remediation December 2 execution status summary. |
| [`research/experiments/exp10_reproducibility_audit/discrepancy_log.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp10_reproducibility_audit/discrepancy_log.md) | Preserved original Nov 30 discrepancies and appended Section 3 documenting post-remediation Dec 2 audit deltas (`Exp 4` LR `max_iter=1000` fix, `Exp 8` Config C fix). |

### 2.2 Historical Snapshots Preserved with Top-of-File Snapshot / Supersession Notices (13)

- [`research/audit/replay_mqtt_audit.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/audit/replay_mqtt_audit.md) — Historical Audit Snapshot (`2026-11-30`) linking [`Prototype_Current_State_Audit_2026-12-02_19-06-41.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/audit/Prototype_Current_State_Audit_2026-12-02_19-06-41.md) §9 (Findings 4–5 reconciled; Findings 1–3 and 6–8 remain open).
- [`research/experiments/exp2_highres/exp2_highres_experiment_report.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp2_highres/exp2_highres_experiment_report.md) — **Exp 2 provenance duplication resolution:** added Historical Root Baseline Snapshot (`2026-11-25`) notice here while leaving the byte-identical manifest-tracked run output [`exp2_highres/runs/20261202T022625Z_3fd369/exp2_highres_experiment_report.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp2_highres/runs/20261202T022625Z_3fd369/exp2_highres_experiment_report.md) untouched (`sha256[:16] = fb07bfcd96e8f81f`, tracked in [`manifest.json`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp2_highres/runs/20261202T022625Z_3fd369/manifest.json)).
- [`research/experiments/exp2_highres/exp2_audit_report.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp2_highres/exp2_audit_report.md) — Historical Audit Snapshot (`2026-11-25`).
- [`research/experiments/exp3_personalization/experiment3_final_audit.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp3_personalization/experiment3_final_audit.md), [`experiment3_results.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp3_personalization/experiment3_results.md), and [`final_experimental_results.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp3_personalization/final_experimental_results.md) — Historical Snapshot Notices noting `research/experiments/` relocation and isolated run `20261202T022827Z_e1b7cc`.
- [`research/experiments/exp4_dataset_window_benchmark/experiment4_report.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp4_dataset_window_benchmark/experiment4_report.md) — Historical Baseline Snapshot noting `20261202T023156Z_91d8a2` LR `max_iter=1000` delta (`9` rows shifted up to `1.35 pp`).
- [`research/experiments/exp5_false_alarm_suppression/experiment5_report.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp5_false_alarm_suppression/experiment5_report.md) — Historical Root Baseline Snapshot (`2026-11-30`) pointing to `runs/20261202T025644Z_ac7e07`.
- [`research/experiments/exp6_feature_engineering/experiment6_report.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp6_feature_engineering/experiment6_report.md) — Historical Root Baseline Snapshot (`2026-11-30`) pointing to `runs/20261202T030036Z_d0f2c7`.
- [`research/experiments/exp7_gyro_turning/experiment7_report.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp7_gyro_turning/experiment7_report.md) — Historical Root Baseline Snapshot (`2026-11-30`) pointing to `runs/20261201T171804Z_62901f/reports/experiment7_report.md`.
- [`research/experiments/exp8_turning_aware/experiment8_report.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp8_turning_aware/experiment8_report.md) — Historical Pre-Repair Snapshot (`2026-11-30`) pointing to `runs/20261201T171820Z_32c43f` (Config C `304/304` non-zero `prob_prefog`, `37.08%`, `291.23 FA/hr`).
- [`research/experiments/exp9_robustness_validation/experiment9_report.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp9_robustness_validation/experiment9_report.md) — Historical Pre-Decoupled Snapshot (`2026-11-30`) pointing to `runs/20261201T172357Z_d16ea9` (Δ Sens `+8.51 pp`, Δ FA `+52.55`).
- [`research/experiments/exp10_reproducibility_audit/experiment10_report.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp10_reproducibility_audit/experiment10_report.md) — Historical Pre-Remediation Snapshot (`2026-11-30`).

---

## 3. Files Deliberately Retained Despite Being Cleanup Candidates

| Item | Retention Rationale |
| :--- | :--- |
| All `research/experiments/**/runs/`, `audit_runs/`, `initial_outputs/backup_pre_repair/` | Explicit preservation constraint: experiment run directories, audit runs, historical results, and pre-repair backups excluded from deletion pending separate retention review. |
| [`research/experiments/exp2_highres/runs/20261202T022625Z_3fd369/exp2_highres_experiment_report.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp2_highres/runs/20261202T022625Z_3fd369/exp2_highres_experiment_report.md) | Manifest-hashed output (`sha256[:16] = fb07bfcd96e8f81f`) recorded inside [`manifest.json`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp2_highres/runs/20261202T022625Z_3fd369/manifest.json); kept unmodified to preserve run reproducibility. |
| [`research/experiments/initial_outputs/prefog_experiment_report.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/initial_outputs/prefog_experiment_report.md) | Historical Exp 1 report referenced by `exp10_audit.py`. |
| [`agent_screening/outputs/phase_3a_query_validation.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/agent_screening/outputs/phase_3a_query_validation.md) | Active PRISMA gap record: Scopus and Web of Science database queries remain `PENDING_EXECUTION`. |
| Companion CSV/JSON ledgers in `agent_screening/outputs/` & `lit_review/screening/title_abstract/staging/`, and empty `agent_screening/inputs/` | Non-Markdown historical ledgers and directory layout preserved untouched under non-code/non-data constraints. |
| [`research/dataset_feasibility/sources/FoG-STAR_repo/README.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/dataset_feasibility/sources/FoG-STAR_repo/README.md) | External upstream dataset repository documentation. |

---

## 4. Reference & Dependency Checks and Post-Edit Validation

- **Markdown & Link Integrity:** Scanned all `44` surviving repository `.md` files (excluding `.venv`, `.git`, and `FoG-STAR_repo`) — **`0` broken Markdown links**. Note: before adding this report (`45th` `.md`), `44` reflected the `43` post-deletion files plus the concurrently generated [`Physical_Sensor_Monitor_Host_Implementation_Report_2026-12-02_20-23-36.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/audit/Physical_Sensor_Monitor_Host_Implementation_Report_2026-12-02_20-23-36.md).
- **Deleted-Filename Reference Scan (`.py`, `.json`, `.txt`, `.md`):**
  - Remaining hits for deleted basenames exist **only** in:
    1. [`PROJECT_SCAFFOLD.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/PROJECT_SCAFFOLD.md) (lines 150, 202) — valid pointers to the *canonical surviving* [`lit_review/deduplication/phase_4_reconciliation_summary.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/lit_review/deduplication/phase_4_reconciliation_summary.md).
    2. [`lit_review/scripts/cross_database_dedup.py`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/lit_review/scripts/cross_database_dedup.py) (lines 35, 756, 757, 762) — untouched script output paths writing both `lit_review/deduplication/phase_4_reconciliation_summary.md` and `lit_review/screening/title_abstract/staging/phase_4_reconciliation_summary.md`.
- **Scaffold JSON Validation:** `json.loads` on [`PROJECT_SCAFFOLD.json`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/PROJECT_SCAFFOLD.json) succeeded with all `15` expected top-level keys intact.
- **Protected Artifact Hash Verification (unchanged before vs. after cleanup):**
  - `research/experiments/exp7_gyro_turning/features_exp7.npz`: `a85b503cb7e3c0c2` (`16,285,654 B`)
  - `research/experiments/exp7_gyro_turning/meta_exp7.csv`: `5b3b7d58804ed411` (`677,127 B`)
  - `research/experiments/exp8_turning_aware/exp8_results.csv`: `45174011583ab8fe` (`1,891 B`)
  - `research/experiments/exp10_reproducibility_audit/reproducibility_matrix.csv`: `228b90b7f0a9663b` (`911 B`)
  - `research/experiments/exp2_highres/runs/20261202T022625Z_3fd369/exp2_highres_experiment_report.md`: `fb07bfcd96e8f81f` (`7,579 B`)
  - `research/experiments/exp2_highres/runs/20261202T022625Z_3fd369/manifest.json`: `227997a0493fb716` (`14,135 B`)
- **Automated Test Execution:**
  - `research/experiments` (`.\prototype\.venv\Scripts\python.exe -m unittest discover -t . -s research/experiments -p "test_*.py" -v`): **`41/41` tests passed (`OK`, `36.229s`)**. Verified temporary smoke directories from `test_smoke_pipeline.py` were cleaned up (`exists=False`).
  - `prototype/tests` (`$env:PYTHONPATH="prototype"; .\prototype\.venv\Scripts\python.exe -m unittest discover -t prototype/tests -s prototype/tests -p "test_*.py" -v`): **`47/48` passed, `1` error (`test_cross_session_state_store_and_http_endpoint` raised `PermissionError: [WinError 10013]` on localhost socket connect inside the Windows terminal sandbox)**.

---

## 5. Remaining Documentation Inconsistencies & Open Notes

1. **`cross_database_dedup.py` Duplicate Side Effect:** Re-running [`lit_review/scripts/cross_database_dedup.py`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/lit_review/scripts/cross_database_dedup.py) will regenerate `lit_review/screening/title_abstract/staging/phase_4_reconciliation_summary.md` alongside the canonical `lit_review/deduplication/` copy (Python source left unmodified per constraint).
2. **Historical Path Text Inside Preserved Snapshot Bodies:** Preserved snapshots (e.g., [`exp2_audit_report.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp2_highres/exp2_audit_report.md), [`experiment3_final_audit.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp3_personalization/experiment3_final_audit.md), [`exp2_highres/runs/20261202T022625Z_3fd369/exp2_highres_experiment_report.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp2_highres/runs/20261202T022625Z_3fd369/exp2_highres_experiment_report.md)) intentionally keep their original `prototype/experiments/` and `outputs/exp2_highres/` strings inside historical tables/proving sections, qualified by top-of-file snapshot banners.
3. **Exp 3 Duplicate Historical Filenames:** Both [`experiment3_results.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp3_personalization/experiment3_results.md) and [`final_experimental_results.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp3_personalization/final_experimental_results.md) remain in `exp3_personalization/` as pre-remediation snapshots (now both carrying Snapshot notices pointing to `runs/20261202T022827Z_e1b7cc/reports/experiment3_results.md`).
4. **External Hardware Documentation Naming:** While scaffold documentation now references `prototype/acquisition/` and `prototype/hardware/`, pre-existing hardware docs/files outside our edit scope (e.g., `prototype/physical_monitor_app.py`, `prototype/tests/test_mpu6050_acquisition.py`) were tracked in [`Physical_Sensor_Monitor_Host_Implementation_Report_2026-12-02_20-23-36.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/audit/Physical_Sensor_Monitor_Host_Implementation_Report_2026-12-02_20-23-36.md) concurrently during cleanup.
5. **Empty Staging Directory:** `agent_screening/inputs/` remains an empty directory on disk because non-Markdown filesystem cleanup was excluded from this pass.
