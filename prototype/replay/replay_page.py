"""
Gait Guard AI — Streamlit DAPHNET Replay & MQTT Actuation Page
Provides an interactive 64 Hz replay interface connecting the Random Forest baseline model
to the Wokwi ESP32 actuator over MQTT.
"""

import time
from pathlib import Path
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .fog_pipeline import (
    DaphnetFogClassifier,
    locate_daphnet_file,
    DAPHNET_SAMPLING_RATE
)
from .mqtt_manager import (
    MqttActuatorClient,
    DEFAULT_BROKER,
    DEFAULT_PORT,
    DEFAULT_TOPIC,
    CMD_FOG,
    CMD_CLEAR
)
from .replay_engine import ReplayEngine
from runtime.state_store import write_shared_replay_state


def _sync_shared_replay_state(engine: ReplayEngine):
    """Publishes current replay playback and FoG state to the shared runtime JSON."""
    status = engine.get_status()
    last_win = status.get("last_window", {})
    is_active = bool(status.get("is_running", False))
    is_fog = bool(last_win.get("prediction", 0) == 1) if is_active else False
    write_shared_replay_state(
        is_running=bool(status.get("is_running", False)),
        is_paused=bool(status.get("is_paused", False)),
        is_finished=bool(status.get("is_finished", False)),
        reset_epoch=int(st.session_state.get("replay_reset_epoch", 0)),
        is_fog=is_fog,
        fog_probability=float(last_win.get("fog_probability", 0.0)) if is_active else 0.0,
        timestamp_sec=float(status.get("current_time_sec", 0.0)),
    )


@st.cache_resource
def get_trained_classifier(train_rec: str = "S01R01.txt") -> DaphnetFogClassifier:
    """Caches the baseline classifier trained on S01R01."""
    clf = DaphnetFogClassifier(train_recording=train_rec, window_sec=2.0, overlap_pct=50.0)
    clf.fit_baseline()
    return clf


@st.cache_resource
def get_mqtt_client(broker: str = DEFAULT_BROKER, port: int = DEFAULT_PORT, topic: str = DEFAULT_TOPIC) -> MqttActuatorClient:
    """Maintains a persistent background MQTT client."""
    client = MqttActuatorClient(broker=broker, port=port, topic=topic)
    client.connect()
    return client


def render_replay_page():
    """Renders the DAPHNET Replay and MQTT Actuator demonstration page."""
    
    # ---------------------------------------------------------
    # SCIENTIFIC & ARCHITECTURAL DISCLAIMER BANNER
    # ---------------------------------------------------------
    st.markdown(
        """
        <div style="background-color: #f0f7ff; border-left: 5px solid #0066cc; padding: 12px 16px; border-radius: 4px; margin-bottom: 16px;">
            <h4 style="margin: 0 0 6px 0; color: #004499;">📡 Recorded DAPHNET Replay — Laptop-side Inference — Simulated ESP32 Actuation</h4>
            <p style="margin: 0; font-size: 0.95em; color: #333333;">
                <b>Demonstration Context:</b> This page simulates real-time edge processing by streaming recorded DAPHNET clinical accelerometer data at 64 Hz, 
                extracting 18 statistical features across 2.0-second sliding windows, running local Random Forest inference, and publishing 
                state-transition commands (<code>FOG</code> / <code>CLEAR</code>) over MQTT to an ESP32 actuator in Wokwi.
                <br>
                <b>Clinical Boundary:</b> This demonstration performs <b>concurrent FoG detection</b> on active freezing episodes. 
                It is <b>NOT</b> pre-onset prediction, not a wearable data acquisition system, and not an approved medical device.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # ---------------------------------------------------------
    # PIPELINE & HARDWARE AUDIT SIDEBAR
    # ---------------------------------------------------------
    with st.sidebar:
        st.subheader("Training / Test Separation")
        st.markdown(
            """
            - **Training Recording:** `S01R01.txt` (1,448 windows, 114 FoG)
            - **Replay/Test Recording:** `S01R02.txt` (449 windows, 34 FoG)
            - **Split Integrity:** Cross-recording split with **zero temporal overlap leakage**.
            - **Sensor Placement:** Ankle (shank) accelerometer (Cols 1–3).
            - **Sampling Rate:** 64 Hz.
            - **Feature Window:** 2.0 s (128 samples), 50% overlap (step = 64 samples).
            """
        )
        
        st.subheader("MQTT & Actuator Settings")
        broker = st.text_input("MQTT Broker", DEFAULT_BROKER)
        port = st.number_input("MQTT Port", min_value=1, max_value=65535, value=DEFAULT_PORT)
        topic = st.text_input("MQTT Topic", DEFAULT_TOPIC)
        
        st.caption(
            "ESP32 Subscriber Config: Wi-Fi: `Wokwi-GUEST` · LED: `GPIO 25` · Buzzer: `GPIO 18` · Payload: Plaintext `FOG` / `CLEAR`"
        )
        st.divider()

    # Initialize classifier and MQTT client
    clf = get_trained_classifier("S01R01.txt")
    mqtt_client = get_mqtt_client(broker, port, topic)
    mqtt_client.ensure_connected()

    # Presets dictionary
    jump_options = {
        "Recommended: 10s before FoG Episode 3 (~528 s / sample 33,800)": 33800,
        "FoG Episode 5 Active Region (~590 s / sample 37,700)": 37700,
        "FoG Episode 1 Boundary (~468 s / sample 30,000)": 30000,
        "Start of Active Walking (~364 s / sample 23,295)": 23295,
        "Start of File (Sample 0, includes setup pause)": 0,
    }
    
    # Initialize ReplayEngine in Streamlit session state
    if "replay_engine" not in st.session_state:
        st.session_state.replay_engine = ReplayEngine(
            classifier=clf,
            mqtt_client=mqtt_client,
            replay_recording="S01R02.txt",
            window_sec=2.0,
            overlap_pct=50.0,
            initial_sample=33800
        )
    
    engine: ReplayEngine = st.session_state.replay_engine

    # Ensure engine points to active MQTT client
    engine.mqtt = mqtt_client

    # ---------------------------------------------------------
    # REPLAY POSITION PRESETS & CONTROLS
    # ---------------------------------------------------------
    st.subheader("1. Replay Stream Controls")
    
    col_jump, col_rate = st.columns([2, 1])
    with col_jump:
        selected_jump = st.selectbox("Cue point preset", list(jump_options.keys()), index=0)
        target_sample = jump_options[selected_jump]
        
    with col_rate:
        st.write("")
        st.write("")
        if st.button("📍 Jump to Selected Cue Point", use_container_width=True):
            engine.reset(target_sample)
            st.session_state["replay_reset_epoch"] = st.session_state.get("replay_reset_epoch", 0) + 1
            _sync_shared_replay_state(engine)
            st.rerun()
            
    # Action buttons: Start, Pause, Resume, Stop, Reset
    b_col1, b_col2, b_col3, b_col4, b_col5 = st.columns(5)
    
    with b_col1:
        if st.button("▶️ Start Replay", disabled=engine.is_running and not engine.is_paused, use_container_width=True):
            if not engine.is_running:
                engine.start()
            elif engine.is_paused:
                engine.resume()
            _sync_shared_replay_state(engine)
            st.rerun()
            
    with b_col2:
        if st.button("⏸️ Pause", disabled=not engine.is_running or engine.is_paused, use_container_width=True):
            engine.pause()
            _sync_shared_replay_state(engine)
            st.rerun()
            
    with b_col3:
        if st.button("⏯️ Resume", disabled=not engine.is_paused, use_container_width=True):
            engine.resume()
            _sync_shared_replay_state(engine)
            st.rerun()
            
    with b_col4:
        if st.button("⏹️ Stop & Clear", disabled=not engine.is_running and not engine.is_paused, use_container_width=True):
            engine.stop()
            st.session_state["fog_prediction"] = 0
            st.session_state["fog_confidence"] = 0.0
            st.session_state["replay_timestamp"] = engine.get_status()['current_time_sec']
            _sync_shared_replay_state(engine)
            st.rerun()
            
    with b_col5:
        if st.button("🔄 Reset Stream", use_container_width=True):
            engine.reset(target_sample)
            st.session_state["replay_reset_epoch"] = st.session_state.get("replay_reset_epoch", 0) + 1
            st.session_state["fog_prediction"] = 0
            st.session_state["fog_confidence"] = 0.0
            st.session_state["replay_timestamp"] = engine.get_status()['current_time_sec']
            _sync_shared_replay_state(engine)
            st.rerun()

    # Manual Actuator Testing Tool for Lab Validation
    with st.expander("🛠️ Manual Actuator MQTT Diagnostic Test", expanded=False):
        st.caption("Publish direct plaintext commands to verify that the Wokwi ESP32 LED and buzzer respond without waiting for replay.")
        d_col1, d_col2, d_col3 = st.columns(3)
        with d_col1:
            if st.button("🚨 Send 'FOG' (Activate LED/Buzzer)", use_container_width=True):
                res = mqtt_client.publish_command(CMD_FOG)
                if res:
                    st.success("Sent 'FOG' successfully!")
                else:
                    st.error(f"Failed: {mqtt_client.last_error}")
                st.session_state["fog_prediction"] = 1
                st.session_state["fog_confidence"] = 1.0
                write_shared_replay_state(
                    is_running=engine.is_running,
                    is_paused=engine.is_paused,
                    is_finished=engine.is_finished,
                    reset_epoch=int(st.session_state.get("replay_reset_epoch", 0)),
                    is_fog=True,
                    fog_probability=1.0,
                    timestamp_sec=float(engine.get_status().get("current_time_sec", 0.0)),
                )
        with d_col2:
            if st.button("🟢 Send 'CLEAR' (Deactivate LED/Buzzer)", use_container_width=True):
                res = mqtt_client.publish_command(CMD_CLEAR)
                if res:
                    st.success("Sent 'CLEAR' successfully!")
                else:
                    st.error(f"Failed: {mqtt_client.last_error}")
                st.session_state["fog_prediction"] = 0
                st.session_state["fog_confidence"] = 0.0
                write_shared_replay_state(
                    is_running=engine.is_running,
                    is_paused=engine.is_paused,
                    is_finished=engine.is_finished,
                    reset_epoch=int(st.session_state.get("replay_reset_epoch", 0)),
                    is_fog=False,
                    fog_probability=0.0,
                    timestamp_sec=float(engine.get_status().get("current_time_sec", 0.0)),
                )
        with d_col3:
            st.write(f"Confirmed State: `{mqtt_client.confirmed_actuator_state}`")

    # ---------------------------------------------------------
    # STREAM PROGRESSION (IF RUNNING)
    # ---------------------------------------------------------
    status = engine.get_status()

    # Step simulation if running
    if engine.is_running and not engine.is_paused and not engine.is_finished:
        status = engine.step_chunk(n_samples=16)
        _sync_shared_replay_state(engine)
        time.sleep(0.12)  # Maintain visual pacing
    else:
        _sync_shared_replay_state(engine)

    # ---------------------------------------------------------
    # REAL-TIME SYSTEM TELEMETRY CARDS
    # ---------------------------------------------------------
    # Expose current prediction state in session state for cross-module observers (e.g., Biomechanics page)
    pred_val = status['last_window']['prediction']
    pred_prob = status['last_window']['fog_probability']
    st.session_state["fog_prediction"] = pred_val
    st.session_state["fog_confidence"] = pred_prob
    st.session_state["replay_timestamp"] = status['current_time_sec']

    st.subheader("2. Real-Time Telemetry & Detection Status")
    
    t_col1, t_col2, t_col3, t_col4 = st.columns(4)
    
    # Model Decision
    with t_col1:
        if pred_val == 1:
            st.markdown(
                """
                <div style="background-color: #ffe6e6; border: 2px solid #cc0000; padding: 10px; border-radius: 6px; text-align: center;">
                    <span style="font-size: 0.85em; color: #666;">MODEL DECISION</span><br>
                    <b style="font-size: 1.3em; color: #cc0000;">🚨 FoG DETECTED</b><br>
                    <span style="font-size: 0.9em;">Confidence: <b>{:.1%}</b></span>
                </div>
                """.format(pred_prob),
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                """
                <div style="background-color: #e6f7e6; border: 2px solid #2e7d32; padding: 10px; border-radius: 6px; text-align: center;">
                    <span style="font-size: 0.85em; color: #666;">MODEL DECISION</span><br>
                    <b style="font-size: 1.3em; color: #2e7d32;">NORMAL GAIT</b><br>
                    <span style="font-size: 0.9em;">Confidence: <b>{:.1%}</b></span>
                </div>
                """.format(1.0 - pred_prob),
                unsafe_allow_html=True
            )

    # Reference Ground Truth
    gt_code = status['last_window']['ground_truth_code']
    gt_str = status['last_window']['ground_truth_label']
    with t_col2:
        if gt_code == 2:
            st.markdown(
                """
                <div style="background-color: #fff3e0; border: 2px solid #e65100; padding: 10px; border-radius: 6px; text-align: center;">
                    <span style="font-size: 0.85em; color: #666;">DAPHNET GROUND TRUTH</span><br>
                    <b style="font-size: 1.3em; color: #e65100;">FREEZING EVENT</b><br>
                    <span style="font-size: 0.85em; color: #555;">Video Annotated Label: <b>2</b></span>
                </div>
                """,
                unsafe_allow_html=True
            )
        elif gt_code == 0:
            st.markdown(
                """
                <div style="background-color: #f5f5f5; border: 2px solid #9e9e9e; padding: 10px; border-radius: 6px; text-align: center;">
                    <span style="font-size: 0.85em; color: #666;">DAPHNET GROUND TRUTH</span><br>
                    <b style="font-size: 1.3em; color: #616161;">EXCLUDED REGION</b><br>
                    <span style="font-size: 0.85em; color: #555;">Setup / Pause Label: <b>0</b></span>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                """
                <div style="background-color: #f0f4f8; border: 2px solid #0077b6; padding: 10px; border-radius: 6px; text-align: center;">
                    <span style="font-size: 0.85em; color: #666;">DAPHNET GROUND TRUTH</span><br>
                    <b style="font-size: 1.3em; color: #0077b6;">NON-FoG WALKING</b><br>
                    <span style="font-size: 0.85em; color: #555;">Active Gait Label: <b>1</b></span>
                </div>
                """,
                unsafe_allow_html=True
            )

    # MQTT Actuator State
    last_cmd = status['mqtt_last_command']
    with t_col3:
        if last_cmd == CMD_FOG:
            st.markdown(
                """
                <div style="background-color: #fce4ec; border: 2px solid #c2185b; padding: 10px; border-radius: 6px; text-align: center;">
                    <span style="font-size: 0.85em; color: #666;">CONFIRMED ACTUATOR</span><br>
                    <b style="font-size: 1.3em; color: #c2185b;">FOG (ALERT ON)</b><br>
                    <span style="font-size: 0.85em; color: #555;">LED (25)=ON · Buzzer (18)=ON</span>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                """
                <div style="background-color: #f1f8e9; border: 2px solid #558b2f; padding: 10px; border-radius: 6px; text-align: center;">
                    <span style="font-size: 0.85em; color: #666;">CONFIRMED ACTUATOR</span><br>
                    <b style="font-size: 1.3em; color: #558b2f;">CLEAR (DEACTIVATED)</b><br>
                    <span style="font-size: 0.85em; color: #555;">LED (25)=OFF · Buzzer (18)=OFF</span>
                </div>
                """,
                unsafe_allow_html=True
            )

    # MQTT Connection & Publishes
    is_conn = status['mqtt_connected']
    pub_cnt = status['mqtt_publish_count']
    with t_col4:
        conn_color = "#2e7d32" if is_conn else "#c62828"
        conn_text = "CONNECTED" if is_conn else "DISCONNECTED"
        st.markdown(
            f"""
            <div style="background-color: #fafafa; border: 2px solid {conn_color}; padding: 10px; border-radius: 6px; text-align: center;">
                <span style="font-size: 0.85em; color: #666;">MQTT BROKER STATUS</span><br>
                <b style="font-size: 1.3em; color: {conn_color};">{conn_text}</b><br>
                <span style="font-size: 0.85em; color: #555;">Published Events: <b>{pub_cnt}</b></span>
            </div>
            """,
            unsafe_allow_html=True
        )

    # ---------------------------------------------------------
    # TIMESTAMPS & STREAM PROGRESS
    # ---------------------------------------------------------
    curr_time_sec = status['current_time_sec']
    progress_pct = status['progress_pct']
    st.progress(progress_pct / 100.0)
    
    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    p_col1.caption(f"⏱️ **Recording Timestamp:** `{curr_time_sec:.2f} s`")
    p_col2.caption(f"📊 **Sample Position:** `{status['current_sample']:,} / {status['total_samples']:,}` ({progress_pct:.1f}%)")
    p_col3.caption(f"⚡ **Playback Engine:** `{'RUNNING' if status['is_running'] else ('PAUSED' if status['is_paused'] else 'STOPPED')}`")
    p_col4.caption(f"📝 **Evaluated Windows:** `{status['session_log_count']:,}`")

    # ---------------------------------------------------------
    # LIVE ACCELEROMETER WAVEFORM PLOT
    # ---------------------------------------------------------
    st.subheader("3. Live Ankle Accelerometer Stream (3 Axes @ 64 Hz)")
    
    h_time = status['history_time']
    h_accel = status['history_accel']
    
    valid_mask = (h_time > 0)
    if np.any(valid_mask):
        plot_time = h_time[valid_mask]
        plot_accel = h_accel[valid_mask]
    else:
        plot_time = np.arange(len(h_time)) / DAPHNET_SAMPLING_RATE
        plot_accel = h_accel

    fig, ax = plt.subplots(figsize=(10, 3.0))
    ax.plot(plot_time, plot_accel[:, 0], label='Ankle Forward (X)', color='#1f77b4', linewidth=1.0)
    ax.plot(plot_time, plot_accel[:, 1], label='Ankle Vertical (Y)', color='#ff7f0e', linewidth=1.0)
    ax.plot(plot_time, plot_accel[:, 2], label='Ankle Lateral (Z)', color='#2ca02c', linewidth=1.0)
    
    # Visual alert state indication on canvas
    if pred_val == 1:
        ax.set_facecolor('#fff5f5')
        ax.set_title("🔴 LIVE STREAM — ACTIVE FREEZING OF GAIT DETECTED BY MODEL", fontsize=10, color='#cc0000', weight='bold')
    else:
        ax.set_facecolor('#fdfdfd')
        ax.set_title("🟢 LIVE STREAM — NORMAL WALKING IN PROGRESS", fontsize=10, color='#2e7d32', weight='bold')

    ax.set_xlabel("Recording Time (seconds)")
    ax.set_ylabel("Acceleration (mg)")
    ax.legend(loc='upper right', ncol=3, fontsize='small')
    ax.grid(alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # ---------------------------------------------------------
    # REPLAY SESSION LOG & AUDIT TRAIL
    # ---------------------------------------------------------
    st.subheader("4. Replay Session Event Log")
    log_df = engine.export_session_log_df()
    
    if not log_df.empty:
        st.dataframe(log_df.tail(8), use_container_width=True)
        csv_data = log_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Full Replay Session Log (CSV)",
            data=csv_data,
            file_name=f"daphnet_replay_log_{int(time.time())}.csv",
            mime="text/csv"
        )
    else:
        st.info("No window evaluations logged yet. Click **▶️ Start Replay** to stream samples and execute inference.")

    # ---------------------------------------------------------
    # AUTO-RERUN LOOP IF REPLAY IS ACTIVE
    # ---------------------------------------------------------
    if engine.is_running and not engine.is_paused and not engine.is_finished:
        st.rerun()
