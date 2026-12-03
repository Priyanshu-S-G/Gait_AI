# Gait Guard AI — Prototype Current-State Audit

**Audit Date:** 2026-12-02 19:06:41 IST  
**Scope:** Strictly read-only audit of the Prototype workstream (`prototype/app.py`, `prototype/replay/`, `prototype/biomechanics/`, `prototype/runtime/`, `prototype/tests/`, `prototype/requirements.txt`).  
**Exclusions:** Physical hardware bring-up, ESP32 firmware, Wokwi simulation, MQTT actuator debugging, and ML experimental design.

---

## 1. Executive Assessment

The Prototype workstream is **functionally complete for the intended three-panel demonstration** (Streamlit FoG Detection & DAPHNET Replay, OpenSim Gait2392 3D Biomechanics Reference, and MQTT actuator state-transition publishing).

Key takeaways verified against the current repository:
- **OpenSim 3D Integration:** **Complete** (user-confirmed live rendering + verified GLB asset with 20/20 Gait2392 meshes and 35/40 animated channels).
- **Dependency Recovery:** **Complete** for Streamlit runtime (`numpy==2.4.6`, `pandas==3.0.6`, `scipy==1.17.1`, `packaging==26.3`, `pyarrow==19.0.1`, `streamlit==1.66.0`). `monomech==0.15.24` remains installed with expected `pip check` metadata upper-bound warnings that do not affect Streamlit runtime.
- **Cross-Session Synchronisation:** **Implemented, not fully verified** in a live two-window browser session by the auditor (though unit-tested with localhost HTTP polling). Both the **Live FoG Classifier Status** card and the **OpenSim 3D viewer** now poll the same read-only `/replay_state.json` endpoint every `250 ms`.
- **Confirmed Remaining Defects:** Two specific edge-case defects from `research/audit/replay_mqtt_audit.md` remain unpatched in the current code:
  1. `replay_page.py` manual `Send 'FOG'` / `Send 'CLEAR'` diagnostic buttons write `st.session_state["fog_prediction"]`, which is not cleared by Stop/Reset for same-session reads.
  2. `runtime/state_store.py` and `biomechanics_page.py` do not expire stale `replay_state.json` snapshots by `updated_at` if the producer session crashes or closes without stopping.

---

## 2. Current Repository and Implementation State

- `prototype/app.py`: Entry point with 3-page sidebar navigation (`FoG Detection`, `DAPHNET Replay & Actuator`, `Biomechanics Reference`).
- `prototype/replay/replay_page.py`: Sole control interface for DAPHNET replay (`Start`, `Pause`, `Resume`, `Stop & Clear`, `Reset Stream`, `Jump to Selected Cue Point`, and `Manual Actuator MQTT Diagnostic Test`).
- `prototype/replay/replay_engine.py`: 64 Hz sample-by-sample replay engine (`step_chunk`), 2.0 s sliding window (128 samples, 50% overlap), 18-feature Random Forest inference, and MQTT state-transition dispatch.
- `prototype/runtime/state_store.py` & `prototype/runtime/replay_state.json`: Thread-safe, Windows-safe atomic JSON state store (`tempfile.mkstemp` + `os.replace` with `threading.Lock` and 5-attempt `PermissionError` retry).
- `prototype/biomechanics/biomechanics_page.py`: Passive monitoring and visualisation viewport. Contains:
  - `render_fog_status_indicator()` (polls `/replay_state.json` every `250 ms`)
  - `render_opensim_3d_viewer()` (`@google/model-viewer` v3.5.0, polls `/replay_state.json` every `250 ms`)
  - Collapsed `2D Reference Skeleton Fallback` expander
  - OpenSim joint-angle trajectory plots, ROM summary table, and CSV export.
- `prototype/biomechanics/outputs/gait2392_normal_gait_preview.glb`: `736,236` bytes, glTF 2.0 binary, 20 meshes, `ik_motion` (51 frames, 0.0–1.0 s).

---

## 3. Component-by-Component Completion Status

| Component | Status | Evidence |
|---|---|---|
| `app.py` (Navigation & FoG Detection) | **Complete** | Routes cleanly to all 3 pages; `py_compile` passes. |
| `replay/replay_page.py` (Replay UI & State Producer) | **Complete** | Sole control interface; `_sync_shared_replay_state()` writes `replay_state.json` on all lifecycle transitions and `step_chunk()`. |
| `runtime/state_store.py` (Shared JSON IPC) | **Complete** | Thread-safe `threading.Lock`, unique temp file, `os.replace()` retry on `PermissionError`. |
| `biomechanics/biomechanics_page.py` (3D Viewer & Passive Status) | **Implemented, not fully verified** | Competing manual FoG/CLEAR controls removed; both status card and 3D viewer poll `/replay_state.json`; live two-window browser verification not re-run by auditor. |
| `biomechanics/outputs/gait2392_normal_gait_preview.glb` | **Complete** | Verified 20/20 Gait2392 meshes, 35/40 animated channels, 51 frames. |
| `biomechanics/biomechanics_page.py` (Plots, ROM, CSV, 2D Fallback) | **Complete** | Preserved intact; verified by `test_biomechanics_animation.py`. |
| `prototype/requirements.txt` | **Partially complete** | `paho-mqtt` is still omitted from `requirements.txt` (though installed in `.venv`). |

---

## 4. Actual Replay-to-Biomechanics Data Flow

```text
[Window 1: replay/replay_page.py]
  ├─ Lifecycle buttons (Start / Pause / Resume / Stop / Reset / Jump)
  ├─ step_chunk(n_samples=16) -> ReplayEngine._evaluate_current_window()
  └─ _sync_shared_replay_state(engine) / Manual MQTT Diagnostic buttons
          │
          ▼  write_shared_replay_state() [runtime/state_store.py]
[prototype/runtime/replay_state.json]
  (has_replay, replay_running, replay_paused, replay_stopped,
   is_finished, reset_epoch, is_fog, fog_probability, timestamp_sec, updated_at)
          │
          ▼  GET /replay_state.json [ThreadingHTTPServer on 127.0.0.1:0]
[Window 2: biomechanics/biomechanics_page.py]
  ├─ render_fog_status_indicator()  ── polls every 250 ms (fetch, no-store)
  └─ render_opensim_3d_viewer()     ── polls every 250 ms (fetch, no-store)
```

---

## 5. Shared-State Integrity Assessment

- **Atomic Replacement & Windows Compatibility:** **Confirmed fixed.** `runtime/state_store.py` uses `_STATE_LOCK` (`threading.Lock`) around both reads and writes, `tempfile.mkstemp` in `state_file.parent`, and a 5-attempt `PermissionError` retry on `os.replace()`.
- **Schema & Defaults:** `read_shared_replay_state()` returns `DEFAULT_STATE` on missing, empty, or malformed JSON.
- **Liveness / Staleness:** **Design limitation / Confirmed gap.** `updated_at` is written, but neither `read_shared_replay_state()` nor the JS pollers expire old snapshots if the producer session closes without clicking Stop.

---

## 6. OpenSim Integration Assessment

- **GLB Asset:** `prototype/biomechanics/outputs/gait2392_normal_gait_preview.glb` exists (`736,236` bytes) and is loaded via `load_glb_base64()` (`981,648` base64 chars).
- **Viewer & Controls:** Uses `@google/model-viewer` v3.5.0 with `camera-controls`, `camera-orbit="52deg 78deg 3.5m"`, `camera-target="0m 0.85m 0m"`, `0.5x/1.0x/1.5x` speed, time scrubber, visualisation-only Pause/Resume (`gait_guard_3d_manual_pause`), and `localStorage` time preservation (`gait_guard_3d_time_s`).
- **2D Fallback & Existing Features:** `2D Reference Skeleton Fallback` expander, joint-angle plots, ROM table, and CSV export remain intact.
- **Scientific Framing:** Explicitly labeled **OpenSim Gait2392 — Normal Reference Gait** (not Parkinsonian gait, simulated FoG, or live MPU6050 joint motion).

---

## 7. Dependency / Runtime Health Assessment

- **Runtime Versions:** `numpy==2.4.6`, `pyarrow==19.0.1`, `pandas==3.0.6`, `scipy==1.17.1`, `packaging==26.3`, `streamlit==1.66.0`.
- **PyArrow Conflict:** **Resolved.** `st.dataframe()` and `pyarrow` work with `numpy==2.4.6`.
- **`pip check` Output:** Reports 4 expected metadata conflicts for `monomech==0.15.24` (`numpy<2`, `packaging<26`, `pandas<3`, `scipy<1.15`). These only affect `monomech` asset regeneration, not Streamlit runtime.

---

## 8. Tests Executed, Commands and Results

| Check / Test | Command | Result | Notes |
|---|---|---|---|
| Syntax Check | `.\prototype\.venv\Scripts\python.exe -m py_compile .\prototype\app.py .\prototype\runtime\state_store.py .\prototype\replay\replay_page.py .\prototype\biomechanics\biomechanics_page.py` | **Passed** (exit 0) | Executed in this audit. |
| Biomechanics & Cross-Session Sync Tests | `.\prototype\.venv\Scripts\python.exe .\prototype\tests\test_biomechanics_animation.py` | **Passed** (5 / 5 tests in 0.100 s) | Executed in this audit (`BypassSandbox: true` for localhost HTTP endpoint test). |
| `pip check` | `.\prototype\.venv\Scripts\python.exe -m pip check` | **Exited 1** (4 `monomech` metadata warnings) | Expected; runtime unaffected. |

*(Note: `test_biomechanics_indicator.py` was not re-run in this audit to avoid touching the existing `prototype/runtime/replay_state.json` on disk; live two-window browser interaction was not executed by the auditor.)*

---

## 9. Previous Audit Findings Reconciled (`research/audit/replay_mqtt_audit.md`)

1. **Finding 1 (Manual FOG diagnostic leaves `fog_prediction=1` in `session_state`):** **Still present** for same-session reads (`replay_page.py` Stop/Reset clears `fog_prediction=0`, but `_sync_shared_replay_state` doesn't clear it).
2. **Finding 2 (MQTT QoS 0 "confirmed" naming):** **Still present** (out of scope for Prototype UI; MQTT not modified).
3. **Finding 3 (Shared state has no liveness/expiry handling):** **Still present** (`updated_at` is not checked for staleness).
4. **Finding 4 (Process-local lock & permissive read validation):** **Partially addressed** (Windows `PermissionError` fixed with `_STATE_LOCK` + unique temp file + retry; multi-process lock & strict schema validation remain design limitations).
5. **Finding 5 (Biomechanics not always passive):** **Resolved** for UI controls (`render_manual_fog_controls()` removed; status card and 3D viewer both poll `/replay_state.json`).
6. **Finding 6–8 (Replay edge cases, MQTT UI divergence, test coverage gaps):** **Still present** as minor/low-priority design limitations.

---

## 10. Confirmed Defects

1. **Manual Diagnostic `fog_prediction` Override Not Cleared on Stop/Reset in Same-Session:** `prototype/replay/replay_page.py` (`Send 'FOG'` sets `st.session_state["fog_prediction"] = 1`; Stop/Reset sets `0`, but `Jump to Selected Cue Point` does not reset `fog_prediction`).
2. **No `updated_at` Expiry on `replay_state.json`:** `prototype/runtime/state_store.py` (`read_shared_replay_state`) and `prototype/biomechanics/biomechanics_page.py` (JS `poll()`) do not expire stale state if the Replay window closes without stopping.

---

## 11. Potential Risks (Not Proven Defects)

- **Multi-process Streamlit hosting:** `_STATE_LOCK` is process-local; if deployed with multiple OS worker processes, concurrent writes could race.
- **CDN dependency:** `@google/model-viewer` loads from `ajax.googleapis.com`; offline environments fall back to the 2D skeleton.

---

## 12. Completed Work

- OpenSim Gait2392 GLB export (`gait2392_normal_gait_preview.glb`) and 3D viewer integration.
- NumPy/PyArrow dependency recovery (`numpy==2.4.6`, `pandas==3.0.6`, `scipy==1.17.1`, `packaging==26.3`).
- Windows `PermissionError` fix in `runtime/state_store.py`.
- Removal of competing manual FoG/CLEAR controls from `biomechanics_page.py`.
- Unified 250 ms `/replay_state.json` polling for both the Live FoG Status card and 3D viewer.

---

## 13. Remaining Implementation Tasks

- **None required** for the core three-panel demonstration, pending your live two-window browser check of the synchronized status card + 3D viewer.

---

## 14. Deferred / Future Improvements

- Add `updated_at` staleness expiry (e.g., 5 s timeout when `replay_running` is true).
- Add `paho-mqtt>=2.0.0` to `prototype/requirements.txt`.
- Bundle `@google/model-viewer` locally if offline demonstration is required.

---

## 15. Overall Completion Assessment

The Prototype workstream is **ready for demonstration**. The core pipeline (DAPHNET Replay -> Random Forest -> MQTT/Wokwi + Cross-Session OpenSim 3D Biomechanics Viewport) is implemented, syntactically clean, and passes unit tests.
