"""
Gait Guard AI — Cross-Session Shared Replay State Store
Provides thread-safe, Windows-safe atomic read/write access to
prototype/runtime/replay_state.json so separate Streamlit browser sessions
(Replay vs Biomechanics 3D viewer) can synchronise playback state.
"""

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict

RUNTIME_DIR = Path(__file__).resolve().parent
STATE_FILE = RUNTIME_DIR / "replay_state.json"

_STATE_LOCK = threading.Lock()

DEFAULT_STATE: Dict[str, Any] = {
    "has_replay": False,
    "replay_running": False,
    "replay_paused": False,
    "replay_stopped": True,
    "is_finished": False,
    "reset_epoch": 0,
    "is_fog": False,
    "fog_probability": 0.0,
    "timestamp_sec": 0.0,
    "updated_at": 0.0,
}


def write_shared_replay_state(
    *,
    is_running: bool,
    is_paused: bool,
    is_finished: bool,
    reset_epoch: int,
    is_fog: bool,
    fog_probability: float = 0.0,
    timestamp_sec: float = 0.0,
    state_file: Path = STATE_FILE,
) -> Dict[str, Any]:
    """
    Thread-safely and atomically writes the current replay playback and FoG state
    to JSON using a unique temp file and Windows-safe retry on os.replace().
    """
    payload: Dict[str, Any] = {
        "has_replay": True,
        "replay_running": bool(is_running and not is_paused and not is_finished),
        "replay_paused": bool(is_running and is_paused),
        "replay_stopped": bool((not is_running and not is_paused) or is_finished),
        "is_finished": bool(is_finished),
        "reset_epoch": int(reset_epoch),
        "is_fog": bool(is_fog),
        "fog_probability": float(fog_probability),
        "timestamp_sec": float(timestamp_sec),
        "updated_at": time.time(),
    }
    state_file.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload)

    with _STATE_LOCK:
        tmp_path: Path | None = None
        try:
            fd, tmp_name = tempfile.mkstemp(
                dir=str(state_file.parent),
                prefix=state_file.stem + "_",
                suffix=".tmp",
            )
            tmp_path = Path(tmp_name)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(serialized)

            for attempt in range(5):
                try:
                    os.replace(tmp_path, state_file)
                    tmp_path = None
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.01)
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    return payload


def read_shared_replay_state(state_file: Path = STATE_FILE) -> Dict[str, Any]:
    """
    Thread-safely reads the shared replay state JSON.
    Returns DEFAULT_STATE if the file is missing, empty, or malformed.
    """
    with _STATE_LOCK:
        if not state_file.exists():
            return dict(DEFAULT_STATE)
        try:
            raw = state_file.read_text(encoding="utf-8")
            data = json.loads(raw)
            if not isinstance(data, dict):
                return dict(DEFAULT_STATE)
            merged = dict(DEFAULT_STATE)
            merged.update(data)
            return merged
        except (OSError, ValueError, TypeError):
            return dict(DEFAULT_STATE)
