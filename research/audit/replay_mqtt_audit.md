# Replay and MQTT Integrity Audit

> [!NOTE]
> **Historical Audit Snapshot (`2026-11-30`):** Findings 4 (process-local lock / Windows `os.replace` retry) and 5 (removal of competing manual FoG controls from `biomechanics_page.py`) were subsequently addressed and reconciled in [`Prototype_Current_State_Audit_2026-12-02_19-06-41.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/audit/Prototype_Current_State_Audit_2026-12-02_19-06-41.md) (Section 9). Remaining Findings 1–3 and 6–8 remain tracked there as open edge-case defects or coverage gaps.

**Scope:** Read-only inspection of replay engine/page, MQTT manager, classifier pipeline, shared JSON state, biomechanics consumer, and relevant tests. Tests were inspected but not executed. Line numbers refer to the inspected workspace files.

## Executive assessment

The core replay lifecycle attempts to clear the actuator on pause, stop, reset, and end-of-file, and the classifier publishes only on actuator-state changes. However, the implementation treats a successful QoS 0 client-side publish as confirmed actuator delivery, has a confirmed stale-state defect in the replay page’s manual FOG diagnostic path, and has cross-session state that can remain stale when the writer session stops or disappears. The shared JSON write is atomically replaced and protected by a process-local lock, but it is not synchronized across processes and its reader accepts structurally incomplete or invalid payloads. The OpenSim viewer consumes shared replay state in the browser and is a visual reference, though the same-page path may prefer a session-local engine and direct session overrides.

No tests were executed. Conclusions below are source-inspection findings, not test results.

## Findings

### 1. High — Manual FOG diagnostic can leave shared FOG active after stop/reset

- **Reference:** `prototype/replay/replay_page.py`, `_sync_shared_replay_state` lines 31–45; manual actuator diagnostic lines 210–244; lifecycle stop/reset lines 186–203.
- **Evidence:** The manual “Send FOG” branch writes `is_fog=True` directly to the shared JSON at lines 218–226. Stop and reset clear session-state keys and call `_sync_shared_replay_state`, but `_sync_shared_replay_state` derives `is_fog` from the engine’s last prediction only when `is_running` is true (lines 35–44). It does not clear the direct session override keys. `get_fog_prediction_state()` prioritizes `fog_prediction` from session state over both engine and shared state (`biomechanics_page.py` lines 34–45).
- **Expected:** Stop/reset should clear every published view of actuator/classifier state; an old manual FOG command should not survive lifecycle termination.
- **Actual:** The local shared JSON is overwritten to non-FOG on stop/reset, but same-session reads can still show FOG due to retained `fog_prediction=1`; on another session, shared FOG will be cleared only if the stop/reset code runs. A browser endpoint failure can also leave the 3D viewer’s last `remoteIsFog=True` value in memory.
- **Correction:** Centralize state transitions and clear manual override keys on stop/reset/pause. Publish a versioned CLEAR state regardless of whether it came from inference or manual test. Have consumers expire state by `updated_at` and fail visibly to an unknown/stale state.
- **Classification:** Confirmed stale local override path; remote persistence after writer loss is a separate risk (Finding 3).

### 2. High — MQTT “confirmed” state is only local QoS 0 enqueue/write status

- **Reference:** `prototype/replay/mqtt_manager.py`, `publish_command` lines 88–121; `send_clear_on_stop` lines 141–145.
- **Evidence:** Publishing uses `qos=0` (line 101), checks `msg_info.rc`, calls `wait_for_publish(timeout=1.0)`, then unconditionally sets `confirmed_actuator_state=command` and returns success (lines 109–117). The wait result is not checked, and QoS 0 provides no broker or subscriber acknowledgement. `send_clear_on_stop()` suppresses a CLEAR when this local state already says CLEAR.
- **Expected:** UI and safety logic should distinguish queued, broker-acknowledged, and actuator-acknowledged states; failure to verify a CLEAR should not be represented as confirmed safe state.
- **Actual:** A timeout or downstream subscriber/actuator failure can leave the physical/simulated actuator state unknown while `confirmed_actuator_state` says FOG or CLEAR. A subsequent stop may skip CLEAR if local state says CLEAR.
- **Correction:** Rename local state as last requested/published; check wait completion where supported; use QoS 1 plus broker acknowledgement and an actuator acknowledgement/heartbeat if actuator state matters. On disconnect/reconnect, mark state unknown and issue an explicit CLEAR synchronization.
- **Classification:** Confirmed mismatch between “verified/confirmed” naming and QoS 0 behavior; actual downstream delivery failure is not demonstrated by source inspection.

### 3. High — Shared state has no liveness/expiry handling

- **Reference:** `prototype/runtime/state_store.py`, payload and read behavior lines 35–60, 96–113; `prototype/biomechanics/biomechanics_page.py`, polling lines 1305–1320.
- **Evidence:** State includes `updated_at` but consumers do not evaluate its age. Browser polling updates `remoteIsFog` only when a successful response contains `has_replay`; fetch errors are swallowed, and an unsuccessful response leaves the prior in-memory values unchanged. The endpoint returns DEFAULT_STATE on missing/corrupt file, but that state has `has_replay=False`, which the browser ignores after it previously saw a replay.
- **Expected:** When the producer stops, crashes, or becomes unreachable, consumers should mark the state stale/unknown and must not continue showing an active FoG state or replay status indefinitely.
- **Actual:** A cross-session viewer can retain its previous FOG/running display after its last good poll if the replay session closes or endpoint access fails. The stored file also continues to advertise the last state indefinitely.
- **Correction:** Include a session/run identifier and heartbeat; expire snapshots after a short documented timeout; treat missing, malformed, `has_replay=False`, and fetch errors as stale/unknown and clear or visibly invalidate the prior state.
- **Classification:** Confirmed absence of expiry/invalidating behavior; persistence after a specific runtime failure is inferred from the code path.

### 4. Medium — Shared-state locking is process-local; read validation is permissive

- **Reference:** `prototype/runtime/state_store.py`, `_STATE_LOCK` lines 19–19, write lines 62–93, read lines 96–113.
- **Evidence:** The module-level `threading.Lock` protects threads in one Python process only. Atomic `os.replace` prevents readers from observing a partially replaced JSON file during one writer’s replacement, but concurrent processes can race and overwrite one another. Reader merges arbitrary parsed keys into defaults and validates only that the top-level value is a dict; it does not check types, required keys, finiteness/ranges, or consistent status combinations.
- **Expected:** Cross-session shared state should have a clear single-writer contract or interprocess coordination and reject malformed/inconsistent snapshots.
- **Actual:** Multiple app worker processes can race; malformed-but-valid JSON such as strings for booleans or NaN/negative values can be accepted and later coerced by consumers.
- **Correction:** Document/enforce one writer or use an interprocess lock and monotonically increasing sequence; validate schema, types, finite ranges, and state invariants before accepting a snapshot.
- **Classification:** Confirmed design limitation; multi-process deployment impact depends on how Streamlit is hosted.

### 5. Medium — Biomechanics page is not always a passive cross-session consumer

- **Reference:** `prototype/biomechanics/biomechanics_page.py`, `get_fog_prediction_state` lines 26–73; `get_replay_sync_state` lines 896–935; `render_opensim_3d_viewer` polling lines 1305–1320.
- **Evidence:** Prediction state prioritizes direct `st.session_state` overrides and a local `ReplayEngine` before shared JSON. Replay sync likewise prefers a session-local engine. Only when those are absent does it use shared state. In the browser, `remoteIsFog` is polled from JSON, while same-session values are embedded into initial HTML. The viewer uses prerecorded normal-gait GLB motion, with playback paused on FOG or replay pause/stop.
- **Expected:** A consumer described as passive and cross-session synchronized should consistently use the shared producer state, without stale/manual local state taking precedence.
- **Actual:** It is passive with respect to replay inference in the cross-session case, but in the same session local overrides/engine take precedence; the viewer does not show a FoG-specific motion, only pauses a normal reference animation. Polling errors retain last values.
- **Correction:** State the two modes explicitly; make cross-session mode consume only the validated shared snapshot. Label the GLB as a normal reference animation and treat its pause as a visual cue, not FoG simulation.
- **Classification:** Confirmed source precedence and rendering behavior; “passive” is accurate only with qualification.

### 6. Medium — Replay state transitions and inference scheduling have edge cases

- **Reference:** `prototype/replay/replay_engine.py`, reset lines 98–134, start/pause/resume/stop lines 136–166, `step_chunk` lines 168–206, `_evaluate_current_window` lines 208–259; replay-page stepping `replay_page.py` lines 248–259.
- **Evidence:** Pause leaves `is_running=True`, sets paused, and sends CLEAR; resume reissues FOG only if `prev_prediction==1`. Stop sets `prev_prediction=None`, sends CLEAR, and clears last prediction. Reset clears state and sends CLEAR. End-of-file sends CLEAR. The page advances 16 samples per Streamlit rerun, sleeps 0.12 s, and does not continuously step while the replay page is not rendered. `step_samples=int(window_samples*(1-overlap))` can be zero for 100% overlap, and negative/invalid window/overlap inputs are not validated here.
- **Expected:** Lifecycle status and scheduling should remain valid at boundaries; accepted configurations should guarantee positive progress and windows no larger than the recording.
- **Actual:** Default settings progress normally, but pathological parameter values can prevent window-step progress; a start index at final sample yields an empty next chunk and then completion. Leaving the page halts advancement although `is_running` remains true; other pages may report it as running until changed.
- **Correction:** Validate window/overlap/start indices; represent paused-by-navigation or scheduler liveness separately; ensure lifecycle transitions and `is_running` semantics match actual stepping.
- **Classification:** Confirmed source behavior; severity of invalid configurations depends on UI/API constraints.

### 7. Medium — Failed FOG publish does not update `prev_prediction`, but UI state can diverge from actuator state

- **Reference:** `prototype/replay/replay_engine.py`, `_evaluate_current_window` lines 234–259; `prototype/replay/mqtt_manager.py`, `handle_transition` lines 123–139.
- **Evidence:** On failed transition, `_evaluate_current_window` reports failure and does not update `prev_prediction`; the MQTT client retains the old confirmed state. Later windows retry because target differs from local state, which is useful. But classifier prediction remains FOG in `last_window_data` and shared state while MQTT may be disconnected or CLEAR.
- **Expected:** UI should distinguish classifier output from actuator command/state, and safety-critical consumers should not equate predicted FOG with delivered FOG actuation.
- **Actual:** The replay UI tracks both fields, but the shared state store contains classifier `is_fog` only; the OpenSim indicator can show FoG independently of whether the actuator accepted the command.
- **Correction:** Keep prediction and actuator delivery as separate shared fields with explicit delivery status/age; describe the viewer as showing classifier state, not actuator state.
- **Classification:** Confirmed semantic separation gap in shared schema; no evidence that classifier transition itself is incorrect.

### 8. Low — Tests cover happy-path intent but not key failure and concurrency cases

- **Reference:** `prototype/tests/test_replay_mqtt.py` lines 28–179; `prototype/tests/test_biomechanics_indicator.py` lines 54–163; `prototype/tests/test_biomechanics_animation.py` lines 64–193.
- **Evidence:** MQTT tests require the public broker and perform end-to-end QoS 0 subscriber checks. The lifecycle test covers pause and stop but not resume, reset, or natural completion. The real-data test covers a natural FOG and stop. Biomechanics tests exercise local session-state and mocked engine state; animation tests check mocked replay state and shared-file malformed JSON/read-write behavior, but do not test concurrent writers/processes, stale expiry, FOG persistence through stop/reset, endpoint failure after FOG, or HTTP state freshness. No tests were executed during this audit.
- **Expected:** Integrity tests should deterministically cover all lifecycle edges, failed publish/timeout behavior, shared-state freshness and concurrency, and both same-session and separate-session consumer paths.
- **Actual:** Existing tests assert intended behavior in selected paths but leave the identified edge conditions unverified; public-broker dependence also makes outcomes network-dependent.
- **Correction:** Add isolated unit tests with fake MQTT client and temp state file for transition failures, resume/reset/completion, stale timeout, malformed schema, and concurrent access; keep optional broker integration tests clearly separate. Execute tests before claiming pass.
- **Classification:** Confirmed coverage gaps from test inspection; test outcomes unknown because not run.

## Lifecycle summary

| Action | Engine behavior | Shared-state behavior | MQTT behavior |
|---|---|---|---|
| Start | Sets running and clears paused/finished | Replay page syncs on button path | No immediate command; next completed window evaluates |
| Pause | Keeps running, marks paused | Sync marks paused and `is_fog=False` | Sends CLEAR if local confirmed state is FOG |
| Resume | Clears paused if running; reissues FOG if previous prediction was 1 | Sync publishes active state | FOG may be republished |
| Stop | Clears running/paused and last prediction | Button path syncs cleared state | Sends CLEAR if local confirmed state is FOG |
| Reset | Resets sample/window/log buffers and last prediction | UI increments reset epoch and syncs | Sends CLEAR if local confirmed state is FOG |
| Completion | Marks finished/stopped at end and sends CLEAR | The subsequent page render syncs completion | Sends CLEAR if local confirmed state is FOG |

The lifecycle appears internally coherent for ordinary default playback. Remaining integrity risks arise from delivery acknowledgment semantics, stale/manual override precedence, lack of state expiration, and incomplete failure/concurrency tests.

## Test execution status

No tests were run. This report makes no pass/fail claim about runtime behavior. The audit was limited to the listed source and test files; it did not inspect external broker behavior, Wokwi execution, deployment topology, or a live multi-session Streamlit process.
