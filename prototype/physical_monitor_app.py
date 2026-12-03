"""
Gait Guard AI — Physical Sensor Monitor (Independent Streamlit Entry Point)
Launch independently on port 8502:
    streamlit run prototype/physical_monitor_app.py --server.port 8502

Strictly isolated from DAPHNET Replay, shared replay_state.json, MQTT, and ML inference.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

# Ensure prototype root is on sys.path for standalone launch
_PROTOTYPE_DIR = Path(__file__).resolve().parent
if str(_PROTOTYPE_DIR) not in sys.path:
    sys.path.insert(0, str(_PROTOTYPE_DIR))

from acquisition import SerialAcquisitionClient, find_available_ports

st.set_page_config(
    page_title="Gait Guard AI | Physical Sensor Monitor",
    page_icon="📡",
    layout="wide",
)


@st.cache_resource
def get_acquisition_client() -> SerialAcquisitionClient:
    """Singleton SerialAcquisitionClient for the Physical Sensor Monitor process."""
    return SerialAcquisitionClient(baudrate=115200, buffer_size=2000)


def _render_fog_status_banner():
    """Displays explicit non-integrated FoG status without running DAPHNET inference."""
    st.markdown(
        """
        <div style="background-color: #f3f4f6; border: 2px solid #6b7280; border-radius: 8px; padding: 12px 16px; margin-bottom: 14px;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
                <div>
                    <span style="font-size: 0.78em; font-weight: 700; color: #374151; text-transform: uppercase; letter-spacing: 0.5px;">Live Classification Status</span>
                    <h3 style="margin: 2px 0 0 0; color: #1f2937; font-size: 1.25em;">⚪ UNKNOWN — LIVE FoG INFERENCE NOT INTEGRATED</h3>
                </div>
                <div style="font-size: 0.88em; color: #4b5563;">
                    Hardware Acquisition &amp; Recording Only · Independent of DAPHNET Replay
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.title("📡 Gait Guard AI — Physical Sensor Monitor")
    st.caption("ESP32 + MPU6050 64 Hz USB Serial Telemetry · Independent Acquisition & Session Recorder")

    client = get_acquisition_client()

    # ---------------------------------------------------------
    # SIDEBAR: CONNECTION & CALIBRATION
    # ---------------------------------------------------------
    with st.sidebar:
        st.header("1. Serial Connection")
        if st.button("🔄 Refresh Ports", use_container_width=True):
            st.rerun()

        detected = find_available_ports()
        port_labels = [f"{dev} — {desc}" for dev, desc in detected]
        port_options = port_labels + ["Manual entry"]

        selected_opt = st.selectbox("Detected Serial Ports", port_options, index=0)
        if selected_opt == "Manual entry":
            target_port = st.text_input("COM / Device Port", value=client.port or "COM3")
        else:
            target_port = selected_opt.split(" — ", 1)[0]

        baudrate = st.number_input("Baud Rate", min_value=9600, max_value=921600, value=115200, step=9600)

        c_conn, c_disc = st.columns(2)
        status = client.get_status()
        is_connected = status["connected"]
        is_streaming = status["streaming"]

        with c_conn:
            if st.button("🔌 Connect", disabled=is_connected and is_streaming, use_container_width=True):
                if client.connect(port=target_port, baudrate=int(baudrate)):
                    client.start_stream()
                st.rerun()
        with c_disc:
            if st.button("⏏️ Disconnect", disabled=not is_connected and not is_streaming, use_container_width=True):
                client.disconnect()
                st.rerun()

        if is_connected and is_streaming:
            st.success(f"Connected & Streaming: `{status['port']}` @ `{status['baudrate']}` baud")
        elif is_connected:
            st.info(f"Port open (idle): `{status['port']}`")
        else:
            st.warning("Disconnected")

        if status["last_error"]:
            st.error(f"Last Error: {status['last_error']}")

        st.divider()
        st.header("2. Resting Calibration")
        cal_sec = st.slider("Resting window (seconds)", 1.0, 5.0, 2.0, 0.5)
        gravity_axis = st.selectbox("Gravity reference axis (+1000 mg)", ["az", "ay", "ax"], index=0)

        if st.button("⚖️ Capture Resting Calibration", disabled=not is_streaming, use_container_width=True):
            try:
                res = client.calibrate_from_recent(
                    n_samples=int(cal_sec * 64),
                    target_gravity_axis=gravity_axis,
                    target_gravity_mg=1000.0,
                )
                st.success("Calibration captured & enabled.")
                st.session_state["last_cal_result"] = res
            except ValueError as exc:
                st.warning(str(exc))

        cal_info = client.get_calibration_info()
        if cal_info["is_calibrated"]:
            apply_cal = st.checkbox("Apply calibration offsets", value=cal_info["enabled"])
            if apply_cal != cal_info["enabled"]:
                client.set_calibration_enabled(apply_cal)
                st.rerun()

            st.caption(
                f"Accel bias (mg): `{cal_info['accel_bias_mg']}`  \n"
                f"Gyro bias (deg/s): `{cal_info['gyro_bias_dps']}`"
            )
            if "noise_std_mg" in cal_info.get("summary", {}):
                st.caption(f"Noise std (mg): `{cal_info['summary']['noise_std_mg']}`")

        st.info(
            "Gravity convention: Flat-table calibration subtracts bias relative to +1000 mg "
            f"on `{gravity_axis}` and 0 mg on orthogonal axes. It does NOT establish "
            "anatomical alignment for a shank-mounted sensor."
        )

    # ---------------------------------------------------------
    # MAIN PANEL: FoG STATUS & RECORDING CONTROLS
    # ---------------------------------------------------------
    _render_fog_status_banner()

    st.subheader("Session Recording")
    rec_status = client.get_recording_status()

    r_col1, r_col2, r_col3 = st.columns([1.4, 1.6, 1.2])
    with r_col1:
        session_id_input = st.text_input(
            "Session / Trial ID (blank = auto timestamp)",
            value="",
            disabled=rec_status["is_recording"],
        )
    with r_col2:
        notes_input = st.text_input(
            "Optional Metadata (subject / mounting notes)",
            value="",
            disabled=rec_status["is_recording"],
        )
    with r_col3:
        st.write("")
        st.write("")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("⏺️ Start", disabled=rec_status["is_recording"] or not is_streaming, use_container_width=True):
                meta = {"notes": notes_input.strip()} if notes_input.strip() else {}
                client.start_recording(session_id=session_id_input or None, user_metadata=meta)
                st.rerun()
        with b2:
            if st.button("⏹️ Stop", disabled=not rec_status["is_recording"], use_container_width=True):
                client.stop_recording(status="COMPLETED")
                st.rerun()

    # ---------------------------------------------------------
    # LIVE TELEMETRY FRAGMENT
    # ---------------------------------------------------------
    st.subheader("Live 6-Axis Telemetry")
    display_mode = st.radio(
        "Signal display mode",
        ["Raw ($GG units)", "Calibrated (bias-subtracted)"],
        horizontal=True,
    )
    show_calibrated = display_mode.startswith("Calibrated")

    @st.fragment(run_every=0.25)
    def render_live_telemetry():
        stats = client.get_statistics()
        rec = client.get_recording_status()
        records = client.get_recent_records(max_frames=256)

        # Recording live banner
        if rec["is_recording"]:
            st.success(
                f"⏺️ **RECORDING ACTIVE** — Session: `{rec['session_id']}` | "
                f"Samples: **{rec['sample_count']:,}** | Duration: **{rec['duration_s']:.1f} s** | "
                f"File: `{rec['csv_path']}`"
            )
        elif rec.get("csv_path"):
            st.caption(f"Last saved recording: `{rec['csv_path']}` (metadata: `{rec['meta_path']}`)")

        # Acquisition health KPIs
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Effective Rate", f"{stats['effective_sampling_rate_hz']:.2f} Hz")
        m2.metric("Frames Received", f"{stats['total_frames_received']:,}")
        m3.metric("Corrupt Frames", f"{stats['total_corrupt_frames']:,}")
        m4.metric("Sequence Gaps", f"{stats['serial_transport_drops']:,}")
        m5.metric("ESP32 Missed", f"{stats['esp32_scheduler_missed_periods']:,}")
        latest_temp = records[-1]["temp_c"] if records else 0.0
        m6.metric("IMU Temp", f"{latest_temp:.1f} °C")

        if not records:
            st.info("Connect to the ESP32 + MPU6050 serial port in the sidebar to view live 64 Hz telemetry.")
            return

        latest = records[-1]
        prefix = "cal" if show_calibrated else "raw"
        if show_calibrated and not client.get_calibration_info()["enabled"]:
            st.caption("⚠️ Calibration is not currently active; displaying uncalibrated values.")

        v1, v2, v3, v4, v5, v6 = st.columns(6)
        v1.metric("Acc X (mg)", f"{latest[f'ax_mg_{prefix}']:.1f}")
        v2.metric("Acc Y (mg)", f"{latest[f'ay_mg_{prefix}']:.1f}")
        v3.metric("Acc Z (mg)", f"{latest[f'az_mg_{prefix}']:.1f}")
        v4.metric("Gyro X (°/s)", f"{latest[f'gx_dps_{prefix}']:.2f}")
        v5.metric("Gyro Y (°/s)", f"{latest[f'gy_dps_{prefix}']:.2f}")
        v6.metric("Gyro Z (°/s)", f"{latest[f'gz_dps_{prefix}']:.2f}")

        t_arr = np.array([r["device_time_s"] for r in records], dtype=float)
        t_rel = t_arr - t_arr[0]

        fig, (ax_acc, ax_gyro) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
        ax_acc.plot(t_rel, [r[f"ax_mg_{prefix}"] for r in records], label="Acc X", linewidth=1.0)
        ax_acc.plot(t_rel, [r[f"ay_mg_{prefix}"] for r in records], label="Acc Y", linewidth=1.0)
        ax_acc.plot(t_rel, [r[f"az_mg_{prefix}"] for r in records], label="Acc Z", linewidth=1.0)
        ax_acc.set_ylabel("Accel (mg)")
        ax_acc.set_title(f"Recent 4-Second Window ({len(records)} samples) — {display_mode}")
        ax_acc.legend(loc="upper right", ncol=3, fontsize="small")
        ax_acc.grid(alpha=0.25)

        ax_gyro.plot(t_rel, [r[f"gx_dps_{prefix}"] for r in records], label="Gyro X", linewidth=1.0)
        ax_gyro.plot(t_rel, [r[f"gy_dps_{prefix}"] for r in records], label="Gyro Y", linewidth=1.0)
        ax_gyro.plot(t_rel, [r[f"gz_dps_{prefix}"] for r in records], label="Gyro Z", linewidth=1.0)
        ax_gyro.set_ylabel("Gyro (deg/s)")
        ax_gyro.set_xlabel("Window Relative Device Time (s)")
        ax_gyro.legend(loc="upper right", ncol=3, fontsize="small")
        ax_gyro.grid(alpha=0.25)

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    render_live_telemetry()


if __name__ == "__main__":
    main()
