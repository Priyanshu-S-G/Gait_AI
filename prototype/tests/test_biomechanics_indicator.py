"""
Gait Guard AI — Biomechanics Live FoG Status Indicator Test Suite
Tests:
1. get_fog_prediction_state() default behavior when session state is empty.
2. get_fog_prediction_state() with direct session state keys.
3. get_fog_prediction_state() with an active ReplayEngine in session state.
4. Live indicator state transitions: NORMAL -> FOG ALERT ACTIVE -> NORMAL.
5. render_fog_status_indicator() execution without exceptions in both states.
6. OpenSim data integrity: CSV presence, required columns, and ROM calculation preservation.
"""

import sys
from pathlib import Path
import pandas as pd
import streamlit as st

# Add prototype root to path
_PROTOTYPE_DIR = Path(__file__).resolve().parent.parent
if str(_PROTOTYPE_DIR) not in sys.path:
    sys.path.insert(0, str(_PROTOTYPE_DIR))

from biomechanics.biomechanics_page import (
    get_fog_prediction_state,
    render_fog_status_indicator,
    DATA_FILE
)


class DummyReplayEngine:
    """Mock ReplayEngine to verify session_state interoperability without network/disk dependencies."""
    def __init__(self, prediction=0, fog_prob=0.0, current_time=0.0, win_end=0.0):
        self.prediction = prediction
        self.fog_prob = fog_prob
        self.current_time = current_time
        self.win_end = win_end

    def get_status(self):
        return {
            'is_running': True,
            'is_paused': False,
            'is_finished': False,
            'current_time_sec': self.current_time,
            'last_window': {
                'window_start_sec': max(0.0, self.win_end - 2.0),
                'window_end_sec': self.win_end,
                'prediction': self.prediction,
                'prediction_label': 'FoG Detected' if self.prediction == 1 else 'Non-FoG',
                'fog_probability': self.fog_prob,
                'ground_truth_code': 2 if self.prediction == 1 else 1,
            }
        }


def test_default_state():
    print("\n--- TEST 1: Default State (No Replay / Idle) ---")
    st.session_state.clear()
    state = get_fog_prediction_state()
    assert state['is_fog'] is False, f"Expected is_fog=False, got {state['is_fog']}"
    assert state['prediction'] == 0, f"Expected prediction=0, got {state['prediction']}"
    assert state['confidence'] == 0.0, f"Expected confidence=0.0, got {state['confidence']}"
    assert state['timestamp'] == 0.0, f"Expected timestamp=0.0, got {state['timestamp']}"
    print(f"✅ Default state correctly identified as NORMAL: {state}")


def test_direct_session_state_fog_active():
    print("\n--- TEST 2: Direct Session State (FoG Alert Active) ---")
    st.session_state.clear()
    st.session_state['fog_prediction'] = 1
    st.session_state['fog_confidence'] = 0.885
    st.session_state['replay_timestamp'] = 528.25

    state = get_fog_prediction_state()
    assert state['is_fog'] is True, f"Expected is_fog=True, got {state['is_fog']}"
    assert state['prediction'] == 1, f"Expected prediction=1, got {state['prediction']}"
    assert abs(state['confidence'] - 0.885) < 1e-4, f"Unexpected confidence: {state['confidence']}"
    assert abs(state['timestamp'] - 528.25) < 1e-4, f"Unexpected timestamp: {state['timestamp']}"
    print(f"✅ FoG alert correctly extracted from session state: {state}")


def test_direct_session_state_normal_cleared():
    print("\n--- TEST 3: Direct Session State (FoG Alert Cleared) ---")
    st.session_state['fog_prediction'] = 0
    st.session_state['fog_confidence'] = 0.05
    st.session_state['replay_timestamp'] = 535.0

    state = get_fog_prediction_state()
    assert state['is_fog'] is False, f"Expected is_fog=False, got {state['is_fog']}"
    assert state['prediction'] == 0, f"Expected prediction=0, got {state['prediction']}"
    print(f"✅ Cleared state correctly returned to NORMAL: {state}")


def test_replay_engine_in_session_state():
    print("\n--- TEST 4: ReplayEngine in Session State ---")
    st.session_state.clear()
    mock_engine = DummyReplayEngine(prediction=1, fog_prob=0.92, current_time=377.5, win_end=377.5)
    st.session_state['replay_engine'] = mock_engine

    state = get_fog_prediction_state()
    assert state['is_fog'] is True, f"Expected is_fog=True from ReplayEngine"
    assert state['prediction'] == 1
    assert abs(state['confidence'] - 0.92) < 1e-4
    assert abs(state['timestamp'] - 377.5) < 1e-4
    print(f"✅ ReplayEngine FoG alert state successfully extracted: {state}")

    # Transition engine to normal / cleared
    mock_engine.prediction = 0
    mock_engine.fog_prob = 0.08
    mock_engine.current_time = 385.0
    mock_engine.win_end = 385.0

    state_cleared = get_fog_prediction_state()
    assert state_cleared['is_fog'] is False, "Expected is_fog=False after engine prediction cleared"
    assert state_cleared['prediction'] == 0
    print(f"✅ ReplayEngine state transition to NORMAL verified: {state_cleared}")


def test_render_indicator_smoke():
    print("\n--- TEST 5: Indicator Rendering Smoke Test ---")
    st.session_state.clear()
    # Test rendering under NORMAL
    try:
        render_fog_status_indicator()
        print("✅ Rendered NORMAL state successfully.")
    except Exception as e:
        assert False, f"render_fog_status_indicator failed under NORMAL: {e}"

    # Test rendering under FOG ALERT ACTIVE
    st.session_state['fog_prediction'] = 1
    st.session_state['fog_confidence'] = 0.912
    st.session_state['replay_timestamp'] = 450.0
    try:
        render_fog_status_indicator()
        print("✅ Rendered FOG ALERT ACTIVE state successfully.")
    except Exception as e:
        assert False, f"render_fog_status_indicator failed under FOG ALERT ACTIVE: {e}"


def test_opensim_data_preservation():
    print("\n--- TEST 6: OpenSim Reference Data Preservation ---")
    assert DATA_FILE.exists(), f"OpenSim kinematics data file missing at {DATA_FILE}"
    df = pd.read_csv(DATA_FILE)
    required = {"time", "hip_flexion_r", "knee_angle_r", "ankle_angle_r"}
    assert required.issubset(df.columns), f"Missing required columns in OpenSim CSV: {required - set(df.columns)}"
    assert len(df) == 51, f"OpenSim CSV row count mismatch: expected 51, got {len(df)}"
    assert abs(df["time"].max() - 1.0) < 1e-4, f"Expected 1.0s gait cycle duration, got {df['time'].max()}"

    # Verify ROM calculations run and produce expected physical angles
    joints = ["hip_flexion_r", "knee_angle_r", "ankle_angle_r"]
    for j in joints:
        rom = df[j].max() - df[j].min()
        assert rom > 10.0, f"Unreasonably low ROM for {j}: {rom}"
        assert -120.0 <= df[j].min() <= 120.0, f"Out of physiological range: {df[j].min()}"
        assert -120.0 <= df[j].max() <= 120.0, f"Out of physiological range: {df[j].max()}"
    print(f"✅ OpenSim data intact: {len(df)} frames, 3 joints, valid physiological ROMs.")


if __name__ == "__main__":
    test_default_state()
    test_direct_session_state_fog_active()
    test_direct_session_state_normal_cleared()
    test_replay_engine_in_session_state()
    test_render_indicator_smoke()
    test_opensim_data_preservation()
    print("\n🎉 ALL 6 BIOMECHANICS INDICATOR TESTS PASSED!")
