"""
Unit Tests for Biomechanics Reference Normal Gait Animation & FoG State Coupling
"""

import json
import math
import struct
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import streamlit as st

_PROTOTYPE_DIR = Path(__file__).resolve().parent.parent
if str(_PROTOTYPE_DIR) not in sys.path:
    sys.path.insert(0, str(_PROTOTYPE_DIR))

from biomechanics.biomechanics_page import (
    DATA_FILE,
    GLB_FILE,
    build_skeleton_frames,
    get_fog_prediction_state,
    get_replay_sync_state,
    get_shared_state_endpoint_url,
    load_glb_base64,
)
from runtime.state_store import (
    DEFAULT_STATE,
    STATE_FILE,
    read_shared_replay_state,
    write_shared_replay_state,
)


class TestBiomechanicsAnimation(unittest.TestCase):
    def setUp(self):
        st.session_state.clear()

    def test_build_skeleton_frames_from_verified_csv(self):
        """Verified normal_gait_joint_angles.csv produces 51 valid sagittal skeleton frames."""
        self.assertTrue(DATA_FILE.exists(), f"Missing {DATA_FILE}")
        df = pd.read_csv(DATA_FILE)
        frames = build_skeleton_frames(df)

        self.assertEqual(len(frames), len(df))
        self.assertEqual(frames[0]["idx"], 0)
        self.assertAlmostEqual(frames[0]["time_s"], 0.0, places=3)
        self.assertAlmostEqual(frames[-1]["time_s"], 1.0, places=3)

        # Verify thigh and shank segment lengths are preserved across all frames
        for f in frames:
            hip = f["hip"]
            r_knee = f["r_leg"]["knee"]
            r_ankle = f["r_leg"]["ankle"]
            thigh_len = math.hypot(r_knee[0] - hip[0], r_knee[1] - hip[1])
            shank_len = math.hypot(r_ankle[0] - r_knee[0], r_ankle[1] - r_knee[1])
            self.assertAlmostEqual(thigh_len, 0.42, places=2)
            self.assertAlmostEqual(shank_len, 0.41, places=2)

    def test_fog_state_manual_fallback_and_replay_coupling(self):
        """get_fog_prediction_state reflects default, manual FoG/CLEAR, and replay_engine."""
        # Default -> NORMAL
        with patch("biomechanics.biomechanics_page.read_shared_replay_state", return_value=dict(DEFAULT_STATE)):
            state = get_fog_prediction_state()
            self.assertFalse(state["is_fog"])
            self.assertEqual(state["source"], "default")

        # Manual FoG -> PAUSE
        st.session_state["fog_prediction"] = 1
        st.session_state["fog_confidence"] = 1.0
        state_fog = get_fog_prediction_state()
        self.assertTrue(state_fog["is_fog"])
        self.assertEqual(state_fog["source"], "session_state_direct")

        # Manual CLEAR -> RESUME
        st.session_state["fog_prediction"] = 0
        st.session_state["fog_confidence"] = 0.0
        state_clear = get_fog_prediction_state()
        self.assertFalse(state_clear["is_fog"])

        # Clear manual override -> follows replay_engine
        st.session_state.pop("fog_prediction", None)
        mock_engine = MagicMock()
        mock_engine.get_status.return_value = {
            "last_window": {
                "prediction": 1,
                "fog_probability": 0.87,
                "window_end_sec": 530.5,
            },
            "current_time_sec": 530.5,
        }
        st.session_state["replay_engine"] = mock_engine
        state_replay = get_fog_prediction_state()
        self.assertTrue(state_replay["is_fog"])
        self.assertAlmostEqual(state_replay["confidence"], 0.87, places=2)
        self.assertEqual(state_replay["source"], "replay_engine")

    def test_glb_asset_exists_and_contains_gait2392_animation(self):
        """Exported GLB exists, has valid glTF 2.0 header, 20 meshes, and ik_motion."""
        self.assertTrue(GLB_FILE.exists(), f"Missing GLB asset: {GLB_FILE}")
        data = GLB_FILE.read_bytes()
        magic, version, total_len = struct.unpack("<III", data[:12])
        self.assertEqual(magic, 0x46546C67)
        self.assertEqual(version, 2)
        self.assertEqual(total_len, len(data))

        chunk_len, _ = struct.unpack("<II", data[12:20])
        gltf = json.loads(data[20:20 + chunk_len].decode("utf-8"))
        self.assertEqual(len(gltf.get("meshes", [])), 20)
        anims = gltf.get("animations", [])
        self.assertGreaterEqual(len(anims), 1)
        self.assertEqual(anims[0].get("name"), "ik_motion")

        b64 = load_glb_base64(str(GLB_FILE))
        self.assertGreater(len(b64), 100000)

    def test_replay_sync_state_transitions(self):
        """get_replay_sync_state mirrors ReplayEngine running, paused, stopped, and reset_epoch."""
        # No replay engine & no shared state -> standalone mode auto-plays
        with patch("biomechanics.biomechanics_page.read_shared_replay_state", return_value=dict(DEFAULT_STATE)):
            s_idle = get_replay_sync_state()
            self.assertFalse(s_idle["has_replay"])
            self.assertTrue(s_idle["replay_running"])

        mock_engine = MagicMock()
        st.session_state["replay_engine"] = mock_engine

        # Replay Start
        mock_engine.get_status.return_value = {"is_running": True, "is_paused": False, "is_finished": False}
        s_run = get_replay_sync_state()
        self.assertTrue(s_run["has_replay"])
        self.assertTrue(s_run["replay_running"])
        self.assertFalse(s_run["replay_paused"])
        self.assertFalse(s_run["replay_stopped"])

        # Replay Pause
        mock_engine.get_status.return_value = {"is_running": True, "is_paused": True, "is_finished": False}
        s_pause = get_replay_sync_state()
        self.assertFalse(s_pause["replay_running"])
        self.assertTrue(s_pause["replay_paused"])

        # Replay Resume
        mock_engine.get_status.return_value = {"is_running": True, "is_paused": False, "is_finished": False}
        s_res = get_replay_sync_state()
        self.assertTrue(s_res["replay_running"])
        self.assertFalse(s_res["replay_paused"])

        # Replay Stop / Reset
        mock_engine.get_status.return_value = {"is_running": False, "is_paused": False, "is_finished": False}
        st.session_state["replay_reset_epoch"] = 3
        s_stop = get_replay_sync_state()
        self.assertFalse(s_stop["replay_running"])
        self.assertTrue(s_stop["replay_stopped"])
        self.assertEqual(s_stop["reset_epoch"], 3)

    def test_cross_session_state_store_and_http_endpoint(self):
        """Shared JSON store handles malformed files and serves live state via HTTP endpoint."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_state = Path(tmpdir) / "replay_state.json"
            self.assertEqual(read_shared_replay_state(tmp_state), DEFAULT_STATE)

            tmp_state.write_text("{corrupt-json", encoding="utf-8")
            self.assertEqual(read_shared_replay_state(tmp_state), DEFAULT_STATE)

            written = write_shared_replay_state(
                is_running=True,
                is_paused=False,
                is_finished=False,
                reset_epoch=2,
                is_fog=True,
                fog_probability=0.91,
                timestamp_sec=531.0,
                state_file=tmp_state,
            )
            self.assertTrue(written["replay_running"])
            self.assertTrue(written["is_fog"])
            loaded = read_shared_replay_state(tmp_state)
            self.assertEqual(loaded["reset_epoch"], 2)
            self.assertAlmostEqual(loaded["fog_probability"], 0.91, places=2)

        # Verify HTTP polling endpoint serves JSON with CORS headers
        url = get_shared_state_endpoint_url()
        self.assertTrue(url.startswith("http://127.0.0.1:"))
        with urllib.request.urlopen(url, timeout=3) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get("Access-Control-Allow-Origin"), "*")
            body = json.loads(resp.read().decode("utf-8"))
            self.assertIn("replay_running", body)
            self.assertIn("reset_epoch", body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
