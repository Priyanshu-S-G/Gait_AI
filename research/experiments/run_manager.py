"""
Shared Run-Management Utility for Experiments 1-10.
Provides:
  - Repository-root resolution via research.experiments.shared.paths
  - Collision-safe unique run-directory creation under <experiment_dir>/runs/<run_id>/
  - Explicit output-directory validation (no silent fallback to shared directories)
  - Source-code fingerprinting, config snapshot, run_metadata, and SHA-256 manifest lifecycle
"""
import datetime
import hashlib
import json
import platform
import re
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import sklearn

from research.experiments.shared.paths import EXPERIMENTS_ROOT, get_repo_root


def resolve_run_dir(
    experiment_dir: Path,
    run_id: Optional[str] = None,
    *,
    create: bool = False,
) -> Path:
    """
    Returns an isolated run directory <experiment_dir>/runs/<run_id>/.
    Uses UTC timestamp + 6-char UUID4 suffix when run_id is None to guarantee collision safety.
    """
    runs_root = Path(experiment_dir) / "runs"
    if run_id is None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{ts}_{uuid.uuid4().hex[:6]}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", run_id):
        raise ValueError("run_id must contain only letters, digits, dot, underscore, or hyphen")
    path = runs_root / run_id
    if create:
        path.mkdir(parents=True, exist_ok=False)
    return path


def require_run_dir(output_dir: Path, experiment_dir: Path) -> Path:
    """Validates that output_dir is an existing unique run directory under <experiment_dir>/runs/."""
    import os
    raw = Path(output_dir)
    resolved_path = raw.resolve()
    resolved_runs_root = (Path(experiment_dir) / "runs").resolve()
    if not resolved_path.is_dir() or resolved_path.parent != resolved_runs_root:
        raise ValueError(f"An existing unique run directory is required under {resolved_runs_root}: {raw}")
    return Path(os.path.abspath(raw))


def sha256_file(path: Path) -> str:
    """Computes SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_dir(path: Path) -> Dict[str, Any]:
    """Computes deterministic aggregate SHA-256 and per-file inventory for a directory."""
    root = Path(path)
    files = sorted(
        (p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    combined = hashlib.sha256()
    file_entries: Dict[str, Dict[str, Any]] = {}
    total_bytes = 0
    for f in files:
        rel = f.relative_to(root).as_posix()
        sz = f.stat().st_size
        fhash = sha256_file(f)
        total_bytes += sz
        file_entries[rel] = {"size_bytes": sz, "sha256": fhash}
        combined.update(f"{rel}:{fhash}\n".encode("utf-8"))
    return {
        "kind": "directory",
        "path": str(root),
        "exists": True,
        "file_count": len(files),
        "size_bytes": total_bytes,
        "sha256": combined.hexdigest(),
        "files": file_entries,
    }


def compute_source_fingerprint(directories: Optional[List[Path]] = None) -> Dict[str, Any]:
    """
    Computes a deterministic SHA-256 fingerprint across Python source files when
    Git commit history is unavailable for untracked research directories.
    """
    roots = directories or [EXPERIMENTS_ROOT]
    py_files = set()
    for root in roots:
        r = Path(root)
        if r.is_file():
            py_files.add(r.resolve())
        elif r.is_dir():
            for p in r.rglob("*.py"):
                if "__pycache__" not in p.parts:
                    py_files.add(p.resolve())

    sorted_files = sorted(py_files, key=lambda p: str(p))
    combined = hashlib.sha256()
    for p in sorted_files:
        rel = p.name
        try:
            rel = str(p.relative_to(EXPERIMENTS_ROOT)).replace("\\", "/")
        except ValueError:
            pass
        fhash = sha256_file(p)
        combined.update(f"{rel}:{fhash}\n".encode("utf-8"))

    digest = combined.hexdigest()
    return {
        "scheme": "source-sha256",
        "digest": digest,
        "short_id": f"source-sha256:{digest[:16]}",
        "file_count": len(sorted_files),
    }


def _build_environment_metadata() -> Dict[str, str]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }


def start_run(
    experiment_dir: Path,
    *,
    experiment_id: str,
    config: Dict[str, Any],
    entrypoint: Optional[str] = None,
    inputs: Optional[Dict[str, Path]] = None,
    run_id: Optional[str] = None,
) -> Path:
    """
    Creates an isolated run directory and records initial ``status="running"`` metadata
    and ``config_snapshot.json`` so crashed/incomplete runs remain distinguishable.
    """
    run_dir = resolve_run_dir(experiment_dir, run_id=run_id, create=True)
    (run_dir / "config_snapshot.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_run_manifest(
        run_dir,
        experiment_id=experiment_id,
        config=config,
        inputs=inputs,
        outputs=[],
        stages=["initialized"],
        status="running",
        entrypoint=entrypoint,
        source_dirs=[Path(experiment_dir), EXPERIMENTS_ROOT / "shared"],
    )
    return run_dir


def write_run_manifest(
    run_dir: Path,
    *,
    experiment_id: str,
    config: Dict[str, Any],
    inputs: Optional[Dict[str, Path]] = None,
    outputs: Optional[List[Path]] = None,
    stages: Optional[List[str]] = None,
    status: str = "completed",
    entrypoint: Optional[str] = None,
    error: Optional[str] = None,
    source_dirs: Optional[List[Path]] = None,
) -> Path:
    """Writes manifest.json and run_metadata.json inside run_dir with full provenance."""
    run_dir = Path(run_dir)
    input_inventory = {}
    for name, p in (inputs or {}).items():
        p_obj = Path(p)
        if p_obj.is_file():
            input_inventory[name] = {
                "kind": "file",
                "path": str(p_obj),
                "exists": True,
                "size_bytes": p_obj.stat().st_size,
                "sha256": sha256_file(p_obj),
            }
        elif p_obj.is_dir():
            input_inventory[name] = sha256_dir(p_obj)
        else:
            input_inventory[name] = {
                "kind": "missing",
                "path": str(p_obj),
                "exists": False,
                "size_bytes": None,
                "sha256": "unavailable",
            }

    output_inventory = {}
    for p in (outputs or []):
        p_obj = Path(p)
        if p_obj.is_file():
            output_inventory[p_obj.name] = {
                "path": str(p_obj),
                "size_bytes": p_obj.stat().st_size,
                "sha256": sha256_file(p_obj),
            }

    fp = compute_source_fingerprint(source_dirs)
    now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    cmd = " ".join(sys.argv) if sys.argv else "unavailable"

    manifest = {
        "experiment_id": experiment_id,
        "run_id": run_dir.name,
        "created_utc": now_utc,
        "code_revision": fp["short_id"],
        "source_fingerprint": fp,
        "entrypoint": entrypoint or Path(sys.argv[0]).name if sys.argv else "unavailable",
        "command": cmd,
        "status": status,
        "error": error,
        "stages_executed": stages or [],
        "environment": _build_environment_metadata(),
        "effective_config": config,
        "inputs": input_inventory,
        "outputs": output_inventory,
    }
    config_snap = run_dir / "config_snapshot.json"
    if not config_snap.exists():
        config_snap.write_text(json.dumps(config, indent=2), encoding="utf-8")

    meta_path = run_dir / "run_metadata.json"
    meta_path.write_text(json.dumps({
        "experiment_id": experiment_id,
        "run_id": run_dir.name,
        "status": status,
        "updated_utc": now_utc,
        "code_revision": fp["short_id"],
        "entrypoint": manifest["entrypoint"],
        "command": cmd,
        "environment": manifest["environment"],
        "error": error,
    }, indent=2), encoding="utf-8")

    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path
