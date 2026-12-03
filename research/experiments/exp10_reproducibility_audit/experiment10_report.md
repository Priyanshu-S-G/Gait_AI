# Experiment 10 — Reproducibility & Final Evidence Audit Report

> [!NOTE]
> **Historical Pre-Remediation Snapshot (`2026-11-30`):** Generated under the former `prototype/experiments/` layout before `exp10_audit.py` added `live_run_evidence_audit.csv` and strict manifest/schema/prediction recomputation under `audit_runs/`. Current live-run audit results (`audit_runs/20261202T030603393655Z_fc3c9f/live_run_evidence_audit.csv`, with `independent_reproduction_claimed="No"`) are summarized in [`GAIT_GUARD_AI_COMPLETE_EXECUTION_REPORT_20261202T0837.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/GAIT_GUARD_AI_COMPLETE_EXECUTION_REPORT_20261202T0837.md).

**Date:** 2026-11-30  
**Scope:** Independent audit of Experiments 1–9 (`prototype/experiments/`). Zero new models trained.

---

## 1. Evidence Classification & Paper-Safe Results

| Experiment | Evidence Class | Safe to Cite in Research Paper? | Key Paper-Safe Findings |
| :--- | :--- | :---: | :--- |
| **Exp 1** | **Reproduced** | **Yes** | `1.0 s` non-overlapping windows yield `0.00%` advance sensitivity at `1.0 s` horizon and `2.24%` (`35.65 FA/hr`) at `2.0 s` horizon. |
| **Exp 2** | **Reproduced** | **Yes** | `0.5 s / 0.25 s` stride unlocks `10.76%` (`2s`, `57.35 FA/hr`) and `35.44%` (`3s`, `167.85 FA/hr`) LOSO sensitivity; `S08=0%` in holdout. |
| **Exp 3** | **Reproduced** | **Yes** | Unweighted chronological calibration (`B0 -> B3`) yields only `+2.95 pp` micro (`+0.78 pp` macro) sensitivity at `3s` with heterogeneous participant outcomes. |
| **Exp 4** | **Reproduced** | **Yes** | DAPHNET and FoG-STAR are incompatible for direct pooling; `0.5 s` is the best balanced window; zero-shot cross-dataset transfer fails (`415–723 FA/hr`). |
| **Exp 5** | **Reproduced** | **Yes** | Nested inner-LOSO `argmax + 2-of-3` cuts DAPHNET FA/hr by `80.3%` (`167.85 -> 33.12`) at `13.11%` sensitivity (`0.75 s` lead); `<10 FA/hr` not reliably achievable. |
| **Exp 6** | **Reproduced** | **Yes** | `Combined_All_63` doubles `<20 FA/hr` sensitivity (`5.34% -> 12.14%`, `1.50 s` lead) and cuts `1-of-1` FA/hr by `68.1%` (`167.85 -> 53.57`), but remains non-clinical. |
| **Exp 7** | **Reproduced** | **Yes** | On FoG-STAR, `B_Gyro_63` (`31.46%`) outperforms `A_Acc_63` (`17.98%`); `D_AccGyro_Turning_132` achieves `28.09%` (`2.50 s` lead, `240.21 FA/hr`). |
| **Exp 8** | **Reproduced with qualifications** | **Yes (with note)** | `Exp8_C` (`35.96%` orig / `37.08%` repro) varies by 1 episode due to `n_jobs=-1` thread tie-breaking at `P(turn)=0.5`; report both or note CI `[27.7, 46.0]%`. |
| **Exp 9** | **Reproduced with qualifications** | **Yes** | Paired bootstrap confirms `Exp8_C - Exp7_D` (`+8.51 pp`, 95% CI `[-4.76, +20.00]`) is **not statistically significant**; turning has `2.7–3.7x` higher FA/activity-hour. |

---

## 2. Unsupported Claims & Future Work (Do NOT Cite as Completed)

- **Unsupported for Paper Claims:** Clinical validity, real-time closed-loop cueing readiness, embedded ESP32 Random Forest inference, and physical MPU6050 human-gait acquisition validation.
- **Recommended Next Steps:** Sequence/temporal deep learning or target-weighted personalization with 6-axis IMU on larger continuous cohorts.
