import base64
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components

from runtime.state_store import read_shared_replay_state

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "outputs" / "normal_gait_joint_angles.csv"
GLB_FILE = BASE_DIR / "outputs" / "gait2392_normal_gait_preview.glb"


@st.cache_data
def load_glb_base64(glb_path_str: str) -> str:
    """Loads and base64-encodes the exported OpenSim GLB asset."""
    return base64.b64encode(Path(glb_path_str).read_bytes()).decode("ascii")


def get_fog_prediction_state() -> Dict[str, Any]:
    """
    Retrieves the current FoG classifier prediction, confidence, and timestamp.
    Reuses existing prediction state through Streamlit session state:
      1. Direct session_state keys ('fog_prediction', 'fog_confidence', 'replay_timestamp')
      2. ReplayEngine instance stored in st.session_state['replay_engine']
      3. Fallback default to NORMAL state if no replay has executed
    """
    # 1. Direct session_state keys if explicitly set
    if "fog_prediction" in st.session_state:
        pred_val = int(st.session_state["fog_prediction"])
        conf_val = float(st.session_state.get("fog_confidence", 0.0))
        time_val = float(st.session_state.get("replay_timestamp", 0.0))
        return {
            "prediction": pred_val,
            "is_fog": (pred_val == 1),
            "confidence": conf_val,
            "timestamp": time_val,
            "source": "session_state_direct"
        }

    # 2. ReplayEngine instance in session_state
    if "replay_engine" in st.session_state:
        engine = st.session_state["replay_engine"]
        status = engine.get_status()
        last_win = status.get("last_window", {})
        pred_val = int(last_win.get("prediction", 0))
        conf_val = float(last_win.get("fog_probability", 0.0))
        win_end = float(last_win.get("window_end_sec", 0.0))
        time_val = win_end if win_end > 0 else float(status.get("current_time_sec", 0.0))
        return {
            "prediction": pred_val,
            "is_fog": (pred_val == 1),
            "confidence": conf_val,
            "timestamp": time_val,
            "source": "replay_engine"
        }

    # 3. Shared cross-session state file (if Replay is running in another window)
    shared = read_shared_replay_state()
    if shared.get("has_replay"):
        return {
            "prediction": 1 if shared.get("is_fog") else 0,
            "is_fog": bool(shared.get("is_fog", False)),
            "confidence": float(shared.get("fog_probability", 0.0)),
            "timestamp": float(shared.get("timestamp_sec", 0.0)),
            "source": "shared_state_file",
        }

    # 4. Default state (idle / before replay)
    return {
        "prediction": 0,
        "is_fog": False,
        "confidence": 0.0,
        "timestamp": 0.0,
        "source": "default"
    }


def render_fog_status_indicator():
    """
    Renders a live FoG status indicator reflecting the classifier's current prediction state
    and replay status, polling the same shared state endpoint as the 3D viewer.
    """
    state = get_fog_prediction_state()
    sync = get_replay_sync_state()
    state_url = get_shared_state_endpoint_url()

    is_fog_js = "true" if state["is_fog"] else "false"
    conf_js = float(state["confidence"])
    ts_js = float(state["timestamp"])
    has_replay_js = "true" if sync["has_replay"] else "false"
    running_js = "true" if sync["replay_running"] else "false"
    paused_js = "true" if sync["replay_paused"] else "false"
    stopped_js = "true" if sync["replay_stopped"] else "false"
    state_url_js = json.dumps(state_url)

    st.subheader("Live FoG Classifier Status")
    html_card = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <style>
        body {{
          margin: 0;
          padding: 0;
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          background: transparent;
        }}
        .card {{
          border-radius: 8px;
          padding: 14px 18px;
          border: 2px solid #2e7d32;
          background-color: #e8f5e9;
          box-sizing: border-box;
        }}
        .top {{
          display: flex;
          justify-content: space-between;
          align-items: center;
          margin-bottom: 8px;
        }}
        .eyebrow {{
          font-size: 11px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.5px;
        }}
        .headline {{
          margin: 2px 0 0 0;
          font-size: 20px;
          font-weight: 700;
        }}
        .right {{
          text-align: right;
        }}
        .right-label {{
          font-size: 11px;
          color: #555;
        }}
        .right-val {{
          font-size: 18px;
          font-weight: 700;
        }}
        .bottom {{
          font-size: 13px;
          color: #333;
          border-top: 1px solid #c8e6c9;
          padding-top: 8px;
        }}
      </style>
    </head>
    <body>
      <div id="card" class="card">
        <div class="top">
          <div>
            <div id="eyebrow" class="eyebrow">Live Telemetry Status</div>
            <div id="headline" class="headline">🟢 NORMAL</div>
          </div>
          <div class="right">
            <div id="rightLabel" class="right-label">Model State</div>
            <div id="rightVal" class="right-val">No Freeze Detected</div>
          </div>
        </div>
        <div id="bottom" class="bottom"></div>
      </div>

      <script>
        (function() {{
          const STATE_URL = {state_url_js};
          let isFog = {is_fog_js};
          let conf = {conf_js};
          let ts = {ts_js};
          let hasReplay = {has_replay_js};
          let isRunning = {running_js};
          let isPaused = {paused_js};
          let isStopped = {stopped_js};

          const card = document.getElementById("card");
          const eyebrow = document.getElementById("eyebrow");
          const headline = document.getElementById("headline");
          const rightLabel = document.getElementById("rightLabel");
          const rightVal = document.getElementById("rightVal");
          const bottom = document.getElementById("bottom");

          function render() {{
            if (isFog) {{
              card.style.backgroundColor = "#ffebee";
              card.style.borderColor = "#d32f2f";
              eyebrow.style.color = "#b71c1c";
              headline.style.color = "#d32f2f";
              headline.textContent = "🚨 FOG ALERT ACTIVE";
              rightLabel.textContent = "Model Confidence";
              rightVal.style.color = "#d32f2f";
              rightVal.textContent = (conf * 100).toFixed(1) + "%";
              bottom.style.borderTopColor = "#ffcdd2";
              bottom.innerHTML =
                "⏱️ <b>Prediction Timestamp:</b> <code>" + ts.toFixed(2) + " s</code> &nbsp;|&nbsp; " +
                "🚨 <b>Detection:</b> Freeze Detected &nbsp;|&nbsp; " +
                "⚠️ <i>OpenSim motion below displays normal reference gait only.</i>";
            }} else if (hasReplay && isPaused) {{
              card.style.backgroundColor = "#fff8e1";
              card.style.borderColor = "#f59e0b";
              eyebrow.style.color = "#92400e";
              headline.style.color = "#b45309";
              headline.textContent = "⏸️ PAUSED";
              rightLabel.textContent = "Last Classifier Decision";
              rightVal.style.color = "#b45309";
              rightVal.textContent = "No Freeze Detected";
              bottom.style.borderTopColor = "#fde68a";
              bottom.innerHTML =
                "⏱️ <b>Replay Timestamp:</b> <code>" + ts.toFixed(2) + " s</code> &nbsp;|&nbsp; " +
                "⏸️ <b>Replay:</b> Paused &nbsp;|&nbsp; " +
                "ℹ️ <i>OpenSim reference trajectories reflect unperturbed human locomotion kinematics.</i>";
            }} else if (hasReplay && isStopped) {{
              card.style.backgroundColor = "#f3f4f6";
              card.style.borderColor = "#9ca3af";
              eyebrow.style.color = "#4b5563";
              headline.style.color = "#374151";
              headline.textContent = "⏹️ STOPPED / IDLE";
              rightLabel.textContent = "Model State";
              rightVal.style.color = "#374151";
              rightVal.textContent = "Idle";
              bottom.style.borderTopColor = "#e5e7eb";
              bottom.innerHTML =
                "🛡️ <b>Replay:</b> Stopped / Not started &nbsp;|&nbsp; " +
                "ℹ️ <i>Start replay in the DAPHNET Replay window to stream live classifier state.</i>";
            }} else {{
              card.style.backgroundColor = "#e8f5e9";
              card.style.borderColor = "#2e7d32";
              eyebrow.style.color = "#1b5e20";
              headline.style.color = "#2e7d32";
              headline.textContent = "🟢 NORMAL";
              rightLabel.textContent = "Model State";
              rightVal.style.color = "#2e7d32";
              rightVal.textContent = "No Freeze Detected";
              bottom.style.borderTopColor = "#c8e6c9";
              const tsHtml = ts > 0 ? ("⏱️ <b>Replay Timestamp:</b> <code>" + ts.toFixed(2) + " s</code> &nbsp;|&nbsp; ") : "";
              bottom.innerHTML =
                tsHtml + "🛡️ <b>Detection:</b> Normal unperturbed gait &nbsp;|&nbsp; " +
                "ℹ️ <i>OpenSim reference trajectories reflect unperturbed human locomotion kinematics.</i>";
            }}
          }}

          async function poll() {{
            try {{
              const resp = await fetch(STATE_URL, {{ cache: "no-store" }});
              if (!resp.ok) return;
              const s = await resp.json();
              if (s && s.has_replay) {{
                hasReplay = true;
                isFog = !!s.is_fog;
                conf = parseFloat(s.fog_probability || 0.0);
                ts = parseFloat(s.timestamp_sec || 0.0);
                isRunning = !!s.replay_running;
                isPaused = !!s.replay_paused;
                isStopped = !!s.replay_stopped;
                render();
              }}
            }} catch (e) {{}}
          }}

          render();
          setInterval(poll, 250);
        }})();
      </script>
    </body>
    </html>
    """
    components.html(html_card, height=118)


def _compute_limb_points(
    hip_x: float,
    hip_y: float,
    hip_deg: float,
    knee_deg: float,
    ankle_deg: float,
    l_thigh: float = 0.42,
    l_shank: float = 0.41,
    l_foot: float = 0.16,
    l_heel: float = 0.05,
) -> Dict[str, List[float]]:
    """
    Computes 2D sagittal-plane joint coordinates (in meters, +x forward, +y up)
    from OpenSim Gait2392 lower-limb angles (in degrees).
    """
    theta_thigh = math.radians(hip_deg)
    knee_x = hip_x + l_thigh * math.sin(theta_thigh)
    knee_y = hip_y - l_thigh * math.cos(theta_thigh)

    # OpenSim Gait2392 knee_angle is negative in flexion (shank bends backward)
    theta_shank = theta_thigh + math.radians(knee_deg)
    ankle_x = knee_x + l_shank * math.sin(theta_shank)
    ankle_y = knee_y - l_shank * math.cos(theta_shank)

    # Foot segment: +ankle_angle is dorsiflexion (toe pitches up)
    theta_foot = theta_shank + math.radians(ankle_deg)
    toe_x = ankle_x + l_foot * math.cos(theta_foot)
    toe_y = ankle_y + l_foot * math.sin(theta_foot)
    heel_x = ankle_x - l_heel * math.cos(theta_foot)
    heel_y = ankle_y - l_heel * math.sin(theta_foot)

    return {
        "knee": [round(knee_x, 4), round(knee_y, 4)],
        "ankle": [round(ankle_x, 4), round(ankle_y, 4)],
        "toe": [round(toe_x, 4), round(toe_y, 4)],
        "heel": [round(heel_x, 4), round(heel_y, 4)],
    }


def build_skeleton_frames(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Builds frame-by-frame 2D sagittal-plane skeleton coordinates from the verified
    OpenSim normal_gait right-limb joint angles. The contralateral (left) leg is
    phase-shifted by 50% of the gait cycle for bipedal visual context.
    """
    n = len(df)
    if n == 0:
        return []

    half_cycle = max(1, n // 2)
    frames: List[Dict[str, Any]] = []

    for i in range(n):
        t_val = float(df["time"].iloc[i])
        r_hip = float(df["hip_flexion_r"].iloc[i])
        r_knee = float(df["knee_angle_r"].iloc[i])
        r_ankle = float(df["ankle_angle_r"].iloc[i])

        j = (i + half_cycle) % n
        l_hip = float(df["hip_flexion_r"].iloc[j])
        l_knee = float(df["knee_angle_r"].iloc[j])
        l_ankle = float(df["ankle_angle_r"].iloc[j])

        # Subtle vertical pelvis oscillation (two peaks per gait cycle)
        hip_x = 0.0
        hip_y = 0.90 + 0.015 * math.sin(4.0 * math.pi * i / max(1, n - 1))

        # Torso & head (slight natural forward lean)
        shoulder_x = hip_x + 0.04
        shoulder_y = hip_y + 0.48
        head_x = shoulder_x + 0.02
        head_y = shoulder_y + 0.13

        # Natural arm counter-swing opposite to ipsilateral hip
        r_arm_theta = math.radians(-0.55 * r_hip)
        l_arm_theta = math.radians(-0.55 * l_hip)
        l_arm_len = 0.46
        r_hand = [
            round(shoulder_x + l_arm_len * math.sin(r_arm_theta), 4),
            round(shoulder_y - l_arm_len * math.cos(r_arm_theta), 4),
        ]
        l_hand = [
            round(shoulder_x + l_arm_len * math.sin(l_arm_theta), 4),
            round(shoulder_y - l_arm_len * math.cos(l_arm_theta), 4),
        ]

        r_limb = _compute_limb_points(hip_x, hip_y, r_hip, r_knee, r_ankle)
        l_limb = _compute_limb_points(hip_x, hip_y, l_hip, l_knee, l_ankle)

        # Keep lowest foot contact near ground y=0 for visual grounding
        min_y = min(
            r_limb["heel"][1], r_limb["toe"][1],
            l_limb["heel"][1], l_limb["toe"][1],
        )

        frames.append({
            "idx": i,
            "time_s": round(t_val, 3),
            "hip_deg": round(r_hip, 2),
            "knee_deg": round(r_knee, 2),
            "ankle_deg": round(r_ankle, 2),
            "y_shift": round(-min_y, 4),
            "hip": [round(hip_x, 4), round(hip_y, 4)],
            "shoulder": [round(shoulder_x, 4), round(shoulder_y, 4)],
            "head": [round(head_x, 4), round(head_y, 4)],
            "r_hand": r_hand,
            "l_hand": l_hand,
            "r_leg": r_limb,
            "l_leg": l_limb,
        })

    return frames


def render_normal_gait_skeleton_player(df: pd.DataFrame, is_fog: bool):
    """
    Renders an interactive HTML5 Canvas walking skeleton driven by the verified
    OpenSim normal_gait motion, with genuine frame-based JavaScript playback
    controls and automatic pause/resume coupled to the FoG classifier state.
    """
    frames = build_skeleton_frames(df)
    if not frames:
        st.warning("No motion frames available to animate.")
        return

    frames_json = json.dumps(frames)
    paused_by_fog_js = "true" if is_fog else "false"
    n_frames = len(frames)
    duration_s = float(df["time"].max() - df["time"].min()) if n_frames > 1 else 1.0
    frame_interval_ms = max(10, int(round((duration_s / max(1, n_frames - 1)) * 1000)))

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <style>
        body {{
          margin: 0;
          padding: 0;
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          background: transparent;
          color: #1f2937;
        }}
        .card {{
          border: 1px solid #d1d5db;
          border-radius: 10px;
          background: #ffffff;
          padding: 12px 16px;
          box-sizing: border-box;
        }}
        .header {{
          display: flex;
          justify-content: space-between;
          align-items: center;
          flex-wrap: wrap;
          gap: 8px;
          margin-bottom: 8px;
        }}
        .title {{
          font-size: 14px;
          font-weight: 700;
          color: #111827;
        }}
        .subtitle {{
          font-size: 12px;
          color: #4b5563;
        }}
        .badge {{
          font-size: 12px;
          font-weight: 700;
          padding: 4px 10px;
          border-radius: 999px;
          border: 1px solid;
        }}
        .badge-playing {{
          background: #ecfdf5;
          color: #065f46;
          border-color: #6ee7b7;
        }}
        .badge-paused {{
          background: #fef3c7;
          color: #92400e;
          border-color: #fcd34d;
        }}
        .badge-fog {{
          background: #fef2f2;
          color: #b91c1c;
          border-color: #fca5a5;
        }}
        canvas {{
          width: 100%;
          height: 290px;
          display: block;
          border-radius: 8px;
          border: 1px solid #e5e7eb;
          background: #f8fafc;
        }}
        .controls {{
          display: flex;
          align-items: center;
          flex-wrap: wrap;
          gap: 8px;
          margin-top: 10px;
        }}
        button {{
          background: #f3f4f6;
          border: 1px solid #d1d5db;
          border-radius: 6px;
          padding: 6px 12px;
          font-size: 12px;
          font-weight: 600;
          color: #111827;
          cursor: pointer;
        }}
        button:hover:not(:disabled) {{
          background: #e5e7eb;
        }}
        button:disabled {{
          opacity: 0.45;
          cursor: not-allowed;
        }}
        .btn-primary {{
          background: #1d4ed8;
          color: #ffffff;
          border-color: #1e40af;
        }}
        .btn-primary:hover:not(:disabled) {{
          background: #1e40af;
        }}
        select {{
          border: 1px solid #d1d5db;
          border-radius: 6px;
          padding: 5px 8px;
          font-size: 12px;
          background: #ffffff;
        }}
        .scrubber-wrap {{
          display: flex;
          align-items: center;
          gap: 10px;
          margin-top: 8px;
          font-size: 12px;
          color: #374151;
        }}
        input[type="range"] {{
          flex: 1;
          accent-color: #1d4ed8;
        }}
        .angles-readout {{
          font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
          font-size: 11.5px;
          color: #374151;
          margin-top: 6px;
          display: flex;
          justify-content: space-between;
          flex-wrap: wrap;
          gap: 8px;
        }}
      </style>
    </head>
    <body>
      <div class="card">
        <div class="header">
          <div>
            <div class="title">Normal Reference Gait Skeleton (OpenSim 4.6 &middot; gait2392_simbody &middot; normal_gait)</div>
            <div class="subtitle">Reference kinematics only &mdash; not Parkinsonian gait or FoG motion. Blue = OpenSim right limb; Gray = 50% phase-shifted left limb.</div>
          </div>
          <div id="statusBadge" class="badge badge-playing">WALKING (NORMAL)</div>
        </div>

        <canvas id="gaitCanvas" width="840" height="290"></canvas>

        <div class="controls">
          <button id="playPauseBtn" class="btn-primary">Pause</button>
          <button id="prevBtn" title="Previous frame">&lsaquo; Prev</button>
          <button id="nextBtn" title="Next frame">Next &rsaquo;</button>
          <button id="resetBtn">Reset (Frame 0)</button>
          <label style="font-size:12px; margin-left:auto;">
            Speed:
            <select id="speedSelect">
              <option value="0.5">0.5x</option>
              <option value="1.0" selected>1.0x</option>
              <option value="1.5">1.5x</option>
            </select>
          </label>
        </div>

        <div class="scrubber-wrap">
          <span id="frameLabel">Frame 1 / {n_frames} (0.00 s)</span>
          <input id="frameSlider" type="range" min="0" max="{n_frames - 1}" value="0" />
        </div>

        <div class="angles-readout">
          <span id="angleReadout">Right Limb &mdash; Hip: 0.0&deg; | Knee: 0.0&deg; | Ankle: 0.0&deg;</span>
          <span id="fogNote"></span>
        </div>
      </div>

      <script>
        (function() {{
          const FRAMES = {frames_json};
          const N = FRAMES.length;
          const BASE_INTERVAL_MS = {frame_interval_ms};
          const PAUSED_BY_FOG = {paused_by_fog_js};
          const STORAGE_KEY_FRAME = "gait_guard_normal_gait_frame";
          const STORAGE_KEY_TREADMILL = "gait_guard_normal_gait_treadmill";

          function loadSavedInt(key, fallback) {{
            try {{
              const raw = window.localStorage.getItem(key);
              if (raw !== null) {{
                const parsed = parseInt(raw, 10);
                if (!isNaN(parsed)) return parsed;
              }}
            }} catch (e) {{}}
            return fallback;
          }}

          function saveInt(key, val) {{
            try {{
              window.localStorage.setItem(key, String(val));
            }} catch (e) {{}}
          }}

          let currentFrame = loadSavedInt(STORAGE_KEY_FRAME, 0);
          if (currentFrame < 0 || currentFrame >= N) currentFrame = 0;

          let treadmillOffset = loadSavedInt(STORAGE_KEY_TREADMILL, 0);
          let isPlaying = !PAUSED_BY_FOG;
          let speed = 1.0;
          let lastTick = performance.now();

          const canvas = document.getElementById("gaitCanvas");
          const ctx = canvas.getContext("2d");
          const playPauseBtn = document.getElementById("playPauseBtn");
          const prevBtn = document.getElementById("prevBtn");
          const nextBtn = document.getElementById("nextBtn");
          const resetBtn = document.getElementById("resetBtn");
          const speedSelect = document.getElementById("speedSelect");
          const frameSlider = document.getElementById("frameSlider");
          const frameLabel = document.getElementById("frameLabel");
          const angleReadout = document.getElementById("angleReadout");
          const statusBadge = document.getElementById("statusBadge");
          const fogNote = document.getElementById("fogNote");

          function updateUI() {{
            const f = FRAMES[currentFrame];
            frameSlider.value = currentFrame;
            frameLabel.textContent = "Frame " + (currentFrame + 1) + " / " + N + " (" + f.time_s.toFixed(2) + " s)";
            angleReadout.textContent =
              "Right Limb (OpenSim) — Hip: " + f.hip_deg.toFixed(1) + "° | Knee: " + f.knee_deg.toFixed(1) + "° | Ankle: " + f.ankle_deg.toFixed(1) + "°";

            if (PAUSED_BY_FOG) {{
              playPauseBtn.disabled = true;
              playPauseBtn.textContent = "Paused (FoG)";
              statusBadge.className = "badge badge-fog";
              statusBadge.textContent = "PAUSED — FoG ALERT ACTIVE";
              fogNote.textContent = "Frame preserved; trigger CLEAR to resume from frame " + (currentFrame + 1);
              fogNote.style.color = "#b91c1c";
            }} else if (isPlaying) {{
              playPauseBtn.disabled = false;
              playPauseBtn.textContent = "Pause";
              statusBadge.className = "badge badge-playing";
              statusBadge.textContent = "WALKING (NORMAL REF)";
              fogNote.textContent = "State: NORMAL — Normal reference gait active";
              fogNote.style.color = "#065f46";
            }} else {{
              playPauseBtn.disabled = false;
              playPauseBtn.textContent = "Resume";
              statusBadge.className = "badge badge-paused";
              statusBadge.textContent = "PAUSED (MANUAL)";
              fogNote.textContent = "Paused manually at frame " + (currentFrame + 1);
              fogNote.style.color = "#92400e";
            }}
          }}

          function drawSkeleton() {{
            const W = canvas.width;
            const H = canvas.height;
            ctx.clearRect(0, 0, W, H);

            // Subtle background tint when paused by FoG
            if (PAUSED_BY_FOG) {{
              ctx.fillStyle = "#fff5f5";
              ctx.fillRect(0, 0, W, H);
            }}

            const f = FRAMES[currentFrame];
            const scale = 145; // px per meter
            const originX = W * 0.5;
            const groundY = H - 36;
            const yShift = f.y_shift;

            const toPx = (pt) => [
              originX + pt[0] * scale,
              groundY - (pt[1] + yShift) * scale
            ];

            // Ground line & treadmill markers
            ctx.strokeStyle = "#cbd5e1";
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(20, groundY);
            ctx.lineTo(W - 20, groundY);
            ctx.stroke();

            ctx.strokeStyle = "#94a3b8";
            ctx.lineWidth = 1.5;
            const tickSpacing = 48;
            const shift = treadmillOffset % tickSpacing;
            for (let x = W - 20 - shift; x >= 20; x -= tickSpacing) {{
              ctx.beginPath();
              ctx.moveTo(x, groundY);
              ctx.lineTo(x - 8, groundY + 10);
              ctx.stroke();
            }}

            // Direction arrow
            ctx.fillStyle = "#64748b";
            ctx.font = "11px sans-serif";
            ctx.fillText("Walking Direction →", W - 135, 22);

            const hip = toPx(f.hip);
            const shoulder = toPx(f.shoulder);
            const head = toPx(f.head);

            function drawLeg(leg, color, width) {{
              const knee = toPx(leg.knee);
              const ankle = toPx(leg.ankle);
              const toe = toPx(leg.toe);
              const heel = toPx(leg.heel);

              ctx.strokeStyle = color;
              ctx.lineWidth = width;
              ctx.lineCap = "round";
              ctx.lineJoin = "round";

              ctx.beginPath();
              ctx.moveTo(hip[0], hip[1]);
              ctx.lineTo(knee[0], knee[1]);
              ctx.lineTo(ankle[0], ankle[1]);
              ctx.stroke();

              // Foot triangle/line
              ctx.beginPath();
              ctx.moveTo(heel[0], heel[1]);
              ctx.lineTo(toe[0], toe[1]);
              ctx.lineTo(ankle[0], ankle[1]);
              ctx.stroke();

              // Joint dots
              ctx.fillStyle = color;
              [knee, ankle].forEach((j) => {{
                ctx.beginPath();
                ctx.arc(j[0], j[1], 4.5, 0, Math.PI * 2);
                ctx.fill();
              }});
            }}

            // Left arm (background)
            const lHand = toPx(f.l_hand);
            ctx.strokeStyle = "#94a3b8";
            ctx.lineWidth = 4;
            ctx.lineCap = "round";
            ctx.beginPath();
            ctx.moveTo(shoulder[0], shoulder[1]);
            ctx.lineTo(lHand[0], lHand[1]);
            ctx.stroke();

            // Left leg (background, 50% phase-shifted)
            drawLeg(f.l_leg, "#94a3b8", 5);

            // Torso & head
            ctx.strokeStyle = "#334155";
            ctx.lineWidth = 6;
            ctx.beginPath();
            ctx.moveTo(hip[0], hip[1]);
            ctx.lineTo(shoulder[0], shoulder[1]);
            ctx.stroke();

            ctx.fillStyle = "#334155";
            ctx.beginPath();
            ctx.arc(head[0], head[1], 14, 0, Math.PI * 2);
            ctx.fill();

            // Right leg (foreground, OpenSim normal_gait)
            drawLeg(f.r_leg, "#1d4ed8", 6);

            // Right arm (foreground)
            const rHand = toPx(f.r_hand);
            ctx.strokeStyle = "#475569";
            ctx.lineWidth = 4.5;
            ctx.beginPath();
            ctx.moveTo(shoulder[0], shoulder[1]);
            ctx.lineTo(rHand[0], rHand[1]);
            ctx.stroke();

            // Pelvis joint
            ctx.fillStyle = "#0f172a";
            ctx.beginPath();
            ctx.arc(hip[0], hip[1], 5.5, 0, Math.PI * 2);
            ctx.fill();

            // FoG pause overlay label on canvas
            if (PAUSED_BY_FOG) {{
              ctx.fillStyle = "rgba(185, 28, 28, 0.92)";
              ctx.fillRect(14, 12, 275, 28);
              ctx.fillStyle = "#ffffff";
              ctx.font = "bold 12px sans-serif";
              ctx.fillText("PAUSED — FoG ALERT ACTIVE (Frame " + (currentFrame + 1) + ")", 24, 30);
            }}
          }}

          function tick(now) {{
            const interval = BASE_INTERVAL_MS / speed;
            if (isPlaying && !PAUSED_BY_FOG && (now - lastTick >= interval)) {{
              const steps = Math.max(1, Math.floor((now - lastTick) / interval));
              lastTick = now;
              currentFrame = (currentFrame + steps) % N;
              treadmillOffset = (treadmillOffset + steps * 4) % 100000;
              saveInt(STORAGE_KEY_FRAME, currentFrame);
              saveInt(STORAGE_KEY_TREADMILL, treadmillOffset);
              updateUI();
              drawSkeleton();
            }}
            requestAnimationFrame(tick);
          }}

          playPauseBtn.addEventListener("click", () => {{
            if (PAUSED_BY_FOG) return;
            isPlaying = !isPlaying;
            lastTick = performance.now();
            updateUI();
            drawSkeleton();
          }});

          prevBtn.addEventListener("click", () => {{
            isPlaying = false;
            currentFrame = (currentFrame - 1 + N) % N;
            saveInt(STORAGE_KEY_FRAME, currentFrame);
            updateUI();
            drawSkeleton();
          }});

          nextBtn.addEventListener("click", () => {{
            isPlaying = false;
            currentFrame = (currentFrame + 1) % N;
            saveInt(STORAGE_KEY_FRAME, currentFrame);
            updateUI();
            drawSkeleton();
          }});

          resetBtn.addEventListener("click", () => {{
            currentFrame = 0;
            treadmillOffset = 0;
            saveInt(STORAGE_KEY_FRAME, currentFrame);
            saveInt(STORAGE_KEY_TREADMILL, treadmillOffset);
            updateUI();
            drawSkeleton();
          }});

          speedSelect.addEventListener("change", (e) => {{
            speed = parseFloat(e.target.value) || 1.0;
          }});

          frameSlider.addEventListener("input", (e) => {{
            isPlaying = false;
            currentFrame = parseInt(e.target.value, 10) || 0;
            saveInt(STORAGE_KEY_FRAME, currentFrame);
            updateUI();
            drawSkeleton();
          }});

          updateUI();
          drawSkeleton();
          requestAnimationFrame(tick);
        }})();
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=465)


@st.cache_resource
def get_shared_state_endpoint_url() -> str:
    """
    Starts a lightweight, read-only stdlib HTTP server on 127.0.0.1 (ephemeral port)
    serving prototype/runtime/replay_state.json for cross-session JS polling.
    """
    class _StateHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.split("?", 1)[0] != "/replay_state.json":
                self.send_response(404)
                self.end_headers()
                return
            payload = json.dumps(read_shared_replay_state()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            return  # Silence per-poll console logs

    server = ThreadingHTTPServer(("127.0.0.1", 0), _StateHandler)
    server.daemon_threads = True
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return f"http://127.0.0.1:{port}/replay_state.json"


def get_replay_sync_state() -> Dict[str, Any]:
    """
    Reads ReplayEngine playback state from local st.session_state if present,
    or from the shared runtime JSON state file for cross-session synchronisation.
    """
    reset_epoch = int(st.session_state.get("replay_reset_epoch", 0))
    if "replay_engine" in st.session_state:
        engine = st.session_state["replay_engine"]
        status = engine.get_status()
        is_running = bool(status.get("is_running", False))
        is_paused = bool(status.get("is_paused", False))
        is_finished = bool(status.get("is_finished", False))
        return {
            "has_replay": True,
            "replay_running": is_running and not is_paused and not is_finished,
            "replay_paused": is_running and is_paused,
            "replay_stopped": (not is_running and not is_paused) or is_finished,
            "reset_epoch": reset_epoch,
            "remote_is_fog": bool(status.get("last_window", {}).get("prediction", 0) == 1) and is_running,
        }

    shared = read_shared_replay_state()
    if shared.get("has_replay"):
        return {
            "has_replay": True,
            "replay_running": bool(shared.get("replay_running", False)),
            "replay_paused": bool(shared.get("replay_paused", False)),
            "replay_stopped": bool(shared.get("replay_stopped", True)),
            "reset_epoch": int(shared.get("reset_epoch", 0)),
            "remote_is_fog": bool(shared.get("is_fog", False)),
        }

    return {
        "has_replay": False,
        "replay_running": True,
        "replay_paused": False,
        "replay_stopped": False,
        "reset_epoch": reset_epoch,
        "remote_is_fog": False,
    }


def render_opensim_3d_viewer(
    glb_b64: str,
    is_fog: bool,
    replay_sync: Dict[str, Any] | None = None,
    state_url: str | None = None,
):
    """
    Renders the actual OpenSim Gait2392 3D musculoskeletal model animated with
    normal_gait motion using @google/model-viewer, with genuine pause/resume,
    cross-session JSON polling, and time preservation across Streamlit reruns.
    """
    if replay_sync is None:
        replay_sync = get_replay_sync_state()
    if state_url is None:
        state_url = get_shared_state_endpoint_url()
    local_manual_fog_js = "true" if is_fog else "false"
    has_replay_js = "true" if replay_sync["has_replay"] else "false"
    replay_running_js = "true" if replay_sync["replay_running"] else "false"
    replay_paused_js = "true" if replay_sync["replay_paused"] else "false"
    replay_stopped_js = "true" if replay_sync["replay_stopped"] else "false"
    remote_fog_js = "true" if replay_sync.get("remote_is_fog", False) else "false"
    reset_epoch_js = int(replay_sync["reset_epoch"])
    state_url_js = json.dumps(state_url)
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <script type="module" src="https://ajax.googleapis.com/ajax/libs/model-viewer/3.5.0/model-viewer.min.js"></script>
      <style>
        body {{
          margin: 0;
          padding: 0;
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          background: transparent;
          color: #1f2937;
        }}
        .card {{
          border: 1px solid #d1d5db;
          border-radius: 10px;
          background: #ffffff;
          padding: 12px 16px;
          box-sizing: border-box;
        }}
        .header {{
          display: flex;
          justify-content: space-between;
          align-items: center;
          flex-wrap: wrap;
          gap: 8px;
          margin-bottom: 8px;
        }}
        .title {{
          font-size: 14px;
          font-weight: 700;
          color: #111827;
        }}
        .subtitle {{
          font-size: 12px;
          color: #4b5563;
        }}
        .badge {{
          font-size: 12px;
          font-weight: 700;
          padding: 4px 10px;
          border-radius: 999px;
          border: 1px solid;
        }}
        .badge-playing {{
          background: #ecfdf5;
          color: #065f46;
          border-color: #6ee7b7;
        }}
        .badge-paused {{
          background: #fef3c7;
          color: #92400e;
          border-color: #fcd34d;
        }}
        .badge-fog {{
          background: #fef2f2;
          color: #b91c1c;
          border-color: #fca5a5;
        }}
        model-viewer {{
          width: 100%;
          height: 430px;
          border-radius: 8px;
          border: 1px solid #e5e7eb;
          background: #f1f5f9;
        }}
        .controls {{
          display: flex;
          align-items: center;
          flex-wrap: wrap;
          gap: 8px;
          margin-top: 10px;
        }}
        button {{
          background: #f3f4f6;
          border: 1px solid #d1d5db;
          border-radius: 6px;
          padding: 6px 12px;
          font-size: 12px;
          font-weight: 600;
          color: #111827;
          cursor: pointer;
        }}
        button:hover:not(:disabled) {{
          background: #e5e7eb;
        }}
        button:disabled {{
          opacity: 0.45;
          cursor: not-allowed;
        }}
        .btn-primary {{
          background: #1d4ed8;
          color: #ffffff;
          border-color: #1e40af;
        }}
        .btn-primary:hover:not(:disabled) {{
          background: #1e40af;
        }}
        select {{
          border: 1px solid #d1d5db;
          border-radius: 6px;
          padding: 5px 8px;
          font-size: 12px;
          background: #ffffff;
        }}
        .scrubber-wrap {{
          display: flex;
          align-items: center;
          gap: 10px;
          margin-top: 8px;
          font-size: 12px;
          color: #374151;
        }}
        input[type="range"] {{
          flex: 1;
          accent-color: #1d4ed8;
        }}
        .status-line {{
          font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
          font-size: 11.5px;
          color: #374151;
          margin-top: 6px;
          display: flex;
          justify-content: space-between;
          flex-wrap: wrap;
          gap: 8px;
        }}
        .error-box {{
          display: none;
          margin-top: 8px;
          padding: 10px;
          border-radius: 6px;
          background: #fef2f2;
          border: 1px solid #fca5a5;
          color: #991b1b;
          font-size: 12px;
        }}
      </style>
    </head>
    <body>
      <div class="card">
        <div class="header">
          <div>
            <div class="title">OpenSim Gait2392 &mdash; Normal Reference Gait (3D Musculoskeletal Model)</div>
            <div class="subtitle">Reference normal_gait motion only &mdash; not Parkinsonian gait, simulated FoG, or live MPU6050 joint motion. Drag to orbit, scroll to zoom.</div>
          </div>
          <div id="statusBadge" class="badge badge-playing">LOADING 3D MODEL...</div>
        </div>

        <model-viewer
          id="mv"
          src="data:model/gltf-binary;base64,{glb_b64}"
          animation-name="ik_motion"
          camera-controls
          shadow-intensity="0.4"
          camera-orbit="52deg 78deg 3.5m"
          camera-target="0m 0.85m 0m"
          field-of-view="40deg"
          min-camera-orbit="auto auto 1.2m"
          max-camera-orbit="auto auto 8m"
          alt="OpenSim Gait2392 3D Normal Reference Gait"
        ></model-viewer>

        <div id="errorBox" class="error-box">
          Unable to load 3D model-viewer (check network/WebGL availability). Use the 2D Reference Skeleton Fallback below.
        </div>

        <div class="controls">
          <button id="playPauseBtn" class="btn-primary">Pause</button>
          <button id="resetBtn">Reset (0.00 s)</button>
          <label style="font-size:12px; margin-left:auto;">
            Speed:
            <select id="speedSelect">
              <option value="0.5">0.5x</option>
              <option value="1.0" selected>1.0x</option>
              <option value="1.5">1.5x</option>
            </select>
          </label>
        </div>

        <div class="scrubber-wrap">
          <span id="timeLabel">t = 0.00 s / 1.00 s</span>
          <input id="timeSlider" type="range" min="0" max="1" step="0.02" value="0" />
        </div>

        <div class="status-line">
          <span id="modelNote">Model: gait2392_simbody.osim | Motion: normal.mot (ik_motion)</span>
          <span id="fogNote"></span>
        </div>
      </div>

      <script>
        (function() {{
          const mv = document.getElementById("mv");
          const playPauseBtn = document.getElementById("playPauseBtn");
          const resetBtn = document.getElementById("resetBtn");
          const speedSelect = document.getElementById("speedSelect");
          const timeSlider = document.getElementById("timeSlider");
          const timeLabel = document.getElementById("timeLabel");
          const statusBadge = document.getElementById("statusBadge");
          const fogNote = document.getElementById("fogNote");
          const errorBox = document.getElementById("errorBox");

          const LOCAL_MANUAL_FOG = {local_manual_fog_js};
          const STATE_URL = {state_url_js};
          let hasReplay = {has_replay_js};
          let replayRunning = {replay_running_js};
          let replayPaused = {replay_paused_js};
          let replayStopped = {replay_stopped_js};
          let remoteIsFog = {remote_fog_js};
          let resetEpoch = {reset_epoch_js};
          const STORAGE_KEY_TIME = "gait_guard_3d_time_s";
          const STORAGE_KEY_MANUAL_PAUSE = "gait_guard_3d_manual_pause";
          const STORAGE_KEY_RESET_EPOCH = "gait_guard_3d_reset_epoch";

          function loadSavedTime() {{
            try {{
              const raw = window.localStorage.getItem(STORAGE_KEY_TIME);
              if (raw !== null) {{
                const val = parseFloat(raw);
                if (!isNaN(val) && val >= 0) return val;
              }}
            }} catch (e) {{}}
            return 0.0;
          }}

          function saveTime(val) {{
            try {{
              window.localStorage.setItem(STORAGE_KEY_TIME, String(val));
            }} catch (e) {{}}
          }}

          function loadStr(key, fallback) {{
            try {{
              const raw = window.localStorage.getItem(key);
              if (raw !== null) return raw;
            }} catch (e) {{}}
            return fallback;
          }}

          function saveStr(key, val) {{
            try {{
              window.localStorage.setItem(key, String(val));
            }} catch (e) {{}}
          }}

          let isLoaded = false;
          let duration = 1.0;
          let manualVisualPause = loadStr(STORAGE_KEY_MANUAL_PAUSE, "0") === "1";

          function isFogActive() {{
            return LOCAL_MANUAL_FOG || remoteIsFog;
          }}

          function shouldPlay() {{
            return (!isFogActive()) && replayRunning && (!manualVisualPause);
          }}

          function applyPlaybackState() {{
            if (!isLoaded) return;
            const lastResetEpoch = parseInt(loadStr(STORAGE_KEY_RESET_EPOCH, "-1"), 10);
            if (resetEpoch !== lastResetEpoch) {{
              saveStr(STORAGE_KEY_RESET_EPOCH, resetEpoch);
              saveTime(0.0);
              mv.currentTime = 0.0;
            }}
            if (shouldPlay()) {{
              if (mv.paused) mv.play();
            }} else {{
              if (!mv.paused) {{
                mv.pause();
                saveTime(mv.currentTime || 0);
              }}
            }}
          }}

          function updateUI() {{
            const t = isLoaded ? (mv.currentTime || 0) : loadSavedTime();
            const dur = duration > 0 ? duration : 1.0;
            timeSlider.max = dur.toFixed(2);
            timeSlider.value = Math.min(dur, Math.max(0, t)).toFixed(2);
            timeLabel.textContent = "t = " + t.toFixed(2) + " s / " + dur.toFixed(2) + " s";

            if (isFogActive()) {{
              playPauseBtn.disabled = true;
              playPauseBtn.textContent = "Paused (FoG)";
              statusBadge.className = "badge badge-fog";
              statusBadge.textContent = "PAUSED — FoG ALERT ACTIVE";
              fogNote.textContent = "Time preserved at " + t.toFixed(2) + " s; trigger CLEAR to resume";
              fogNote.style.color = "#b91c1c";
            }} else if (hasReplay && replayPaused) {{
              playPauseBtn.disabled = true;
              playPauseBtn.textContent = "Paused (Replay)";
              statusBadge.className = "badge badge-paused";
              statusBadge.textContent = "PAUSED (REPLAY PAUSED)";
              fogNote.textContent = "Replay paused at " + t.toFixed(2) + " s; resume replay to continue";
              fogNote.style.color = "#92400e";
            }} else if (hasReplay && replayStopped) {{
              playPauseBtn.disabled = true;
              playPauseBtn.textContent = "Idle (Replay Stopped)";
              statusBadge.className = "badge badge-paused";
              statusBadge.textContent = "IDLE (REPLAY STOPPED)";
              fogNote.textContent = "Start replay to animate normal reference gait";
              fogNote.style.color = "#4b5563";
            }} else if (isLoaded && !mv.paused) {{
              playPauseBtn.disabled = false;
              playPauseBtn.textContent = "Pause";
              statusBadge.className = "badge badge-playing";
              statusBadge.textContent = "WALKING (NORMAL REF)";
              fogNote.textContent = "State: NORMAL — Normal reference gait active";
              fogNote.style.color = "#065f46";
            }} else {{
              playPauseBtn.disabled = false;
              playPauseBtn.textContent = "Resume";
              statusBadge.className = "badge badge-paused";
              statusBadge.textContent = isLoaded ? "PAUSED (MANUAL VISUAL)" : "LOADING 3D MODEL...";
              fogNote.textContent = "Visualisation paused at " + t.toFixed(2) + " s (replay/MQTT unaffected)";
              fogNote.style.color = "#92400e";
            }}
          }}

          mv.addEventListener("load", () => {{
            isLoaded = true;
            const anims = mv.availableAnimations || [];
            if (anims.length > 0 && !mv.animationName) {{
              mv.animationName = anims[0];
            }}
            duration = mv.duration || 1.0;

            const savedT = loadSavedTime();
            mv.currentTime = savedT <= duration ? savedT : 0.0;
            mv.timeScale = parseFloat(speedSelect.value) || 1.0;

            applyPlaybackState();
            updateUI();
          }});

          mv.addEventListener("error", () => {{
            errorBox.style.display = "block";
            statusBadge.className = "badge badge-fog";
            statusBadge.textContent = "3D LOAD ERROR";
          }});

          async function pollSharedReplayState() {{
            try {{
              const resp = await fetch(STATE_URL, {{ cache: "no-store" }});
              if (!resp.ok) return;
              const s = await resp.json();
              if (s && s.has_replay) {{
                hasReplay = true;
                replayRunning = !!s.replay_running;
                replayPaused = !!s.replay_paused;
                replayStopped = !!s.replay_stopped;
                remoteIsFog = !!s.is_fog;
                resetEpoch = parseInt(s.reset_epoch || 0, 10);
                applyPlaybackState();
                updateUI();
              }}
            }} catch (e) {{}}
          }}

          setInterval(pollSharedReplayState, 250);

          setInterval(() => {{
            if (!isLoaded) return;
            if (!mv.paused && shouldPlay()) {{
              saveTime(mv.currentTime || 0);
            }}
            updateUI();
          }}, 100);

          playPauseBtn.addEventListener("click", () => {{
            if (!isLoaded || isFogActive() || (hasReplay && !replayRunning)) return;
            if (mv.paused) {{
              manualVisualPause = false;
              saveStr(STORAGE_KEY_MANUAL_PAUSE, "0");
              mv.play();
            }} else {{
              manualVisualPause = true;
              saveStr(STORAGE_KEY_MANUAL_PAUSE, "1");
              mv.pause();
              saveTime(mv.currentTime || 0);
            }}
            updateUI();
          }});

          resetBtn.addEventListener("click", () => {{
            if (!isLoaded) return;
            mv.currentTime = 0.0;
            saveTime(0.0);
            mv.cameraOrbit = "52deg 78deg 3.5m";
            mv.cameraTarget = "0m 0.85m 0m";
            mv.fieldOfView = "40deg";
            updateUI();
          }});

          speedSelect.addEventListener("change", (e) => {{
            if (!isLoaded) return;
            mv.timeScale = parseFloat(e.target.value) || 1.0;
          }});

          timeSlider.addEventListener("input", (e) => {{
            if (!isLoaded) return;
            mv.pause();
            const newT = parseFloat(e.target.value) || 0.0;
            mv.currentTime = newT;
            saveTime(newT);
            updateUI();
          }});

          updateUI();
        }})();
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=610)


def render_biomechanics_page():
    st.header("Biomechanics Reference")
    st.caption("OpenSim 4.6 · Gait2392_Simbody · normal_gait motion · right lower-limb kinematics")

    # Passive Live FoG Status Indicator (controlled by DAPHNET Replay page)
    render_fog_status_indicator()

    if not DATA_FILE.exists():
        st.error(f"Kinematics CSV not found: {DATA_FILE}")
        st.info("Place normal_gait_joint_angles.csv in biomechanics/outputs/ and reload the app.")
        return

    df = pd.read_csv(DATA_FILE)
    required = {"time", "hip_flexion_r", "knee_angle_r", "ankle_angle_r"}
    missing = required - set(df.columns)
    if missing:
        st.error(f"CSV is missing required columns: {', '.join(sorted(missing))}")
        return

    fog_state = get_fog_prediction_state()
    replay_sync = get_replay_sync_state()
    if GLB_FILE.exists():
        st.subheader("OpenSim Gait2392 — Normal Reference Gait (3D)")
        glb_b64 = load_glb_base64(str(GLB_FILE))
        render_opensim_3d_viewer(glb_b64, is_fog=fog_state["is_fog"], replay_sync=replay_sync)
        with st.expander("2D Reference Skeleton Fallback", expanded=False):
            render_normal_gait_skeleton_player(df, is_fog=fog_state["is_fog"])
    else:
        st.warning(f"3D GLB asset not found at {GLB_FILE}; using 2D reference skeleton fallback.")
        st.subheader("Normal Reference Gait Skeleton Animation (2D Fallback)")
        render_normal_gait_skeleton_player(df, is_fog=fog_state["is_fog"])

    st.success("OpenSim motion data loaded · inDegrees=yes · angles are in degrees")
    duration = float(df.time.max() - df.time.min())
    st.caption(f"{len(df)} frames · {duration:.2f} seconds · 3 joint coordinates")

    joints = ["hip_flexion_r", "knee_angle_r", "ankle_angle_r"]
    labels = {
        "hip_flexion_r": "Right hip flexion",
        "knee_angle_r": "Right knee angle",
        "ankle_angle_r": "Right ankle angle",
    }
    summary = []
    for joint in joints:
        summary.append({
            "Joint": labels[joint],
            "Minimum (°)": df[joint].min(),
            "Maximum (°)": df[joint].max(),
            "Range of motion (°)": df[joint].max() - df[joint].min(),
        })
    summary_df = pd.DataFrame(summary)

    st.subheader("Joint-angle trajectories")
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for ax, joint in zip(axes, joints):
        ax.plot(df["time"], df[joint], linewidth=2)
        ax.set_title(labels[joint])
        ax.set_ylabel("Angle (degrees)")
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Time (seconds)")
    fig.suptitle("Normal Gait Kinematics — OpenSim Reference Motion")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("Range-of-motion summary")
    st.dataframe(summary_df.style.format({
        "Minimum (°)": "{:.2f}",
        "Maximum (°)": "{:.2f}",
        "Range of motion (°)": "{:.2f}",
    }), use_container_width=True, hide_index=True)

    st.download_button(
        "Download OpenSim joint-angle data",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="normal_gait_joint_angles.csv",
        mime="text/csv",
    )
    st.warning(
        "Interpretation boundary: this is a normal-gait reference motion. "
        "It is not Parkinsonian gait, a simulated FoG episode, live IMU data, "
        "or evidence of pre-onset prediction. OpenSim kinematics and the DAPHNET "
        "sensor-classification pipeline are separate components in this prototype."
    )
