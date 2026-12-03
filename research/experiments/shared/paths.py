"""
CWD-independent repository root, dataset, and cache path helpers for Experiments 1-10.
"""

from pathlib import Path
from typing import Optional, Tuple


def get_repo_root(start: Optional[Path] = None) -> Path:
    """Locate repository root by walking upward from ``start`` (or this file), ignoring CWD."""
    anchor = (start or Path(__file__)).resolve()
    if anchor.is_file():
        anchor = anchor.parent
    for candidate in (anchor, *anchor.parents):
        if (candidate / "prototype" / "data").is_dir() and (candidate / "research" / "experiments").is_dir():
            return candidate
    raise FileNotFoundError(f"Could not locate repository root from {anchor}")


REPO_ROOT: Path = get_repo_root()
PROTOTYPE_DIR: Path = REPO_ROOT / "prototype"
DATA_ROOT: Path = PROTOTYPE_DIR / "data"
DAPHNET_DIR: Path = DATA_ROOT / "daphnet" / "dataset_fog_release" / "dataset"
FOGSTAR_DIR: Path = DATA_ROOT / "FoG-star"
FOGSTAR_SENSOR_FILE: Path = FOGSTAR_DIR / "sensor_data.csv"
FOGSTAR_CLINICAL_FILE: Path = FOGSTAR_DIR / "clinical_data.csv"
EXPERIMENTS_ROOT: Path = REPO_ROOT / "research" / "experiments"


def get_daphnet_dir(repo_root: Optional[Path] = None) -> Path:
    """Return the first valid DAPHNET directory containing ``S*R*.txt`` files."""
    root = repo_root if repo_root is not None else get_repo_root()
    candidates = [
        root / "prototype" / "data" / "daphnet" / "dataset_fog_release" / "dataset",
        root / "prototype" / "data" / "daphnet" / "dataset",
        root / "prototype" / "data" / "daphnet",
    ]
    resolved = next((p for p in candidates if p.is_dir() and any(p.glob("S*R*.txt"))), None)
    if resolved is None:
        raise FileNotFoundError(
            "Could not locate DAPHNET dataset files (S*R*.txt). Checked:\n"
            + "\n".join(str(p) for p in candidates)
        )
    return resolved


def get_exp7_cache_paths(repo_root: Optional[Path] = None) -> Tuple[Path, Path]:
    """Return ``(features_exp7.npz, meta_exp7.csv)`` under ``research/experiments/exp7_gyro_turning``."""
    exps_root = (repo_root / "research" / "experiments") if repo_root is not None else EXPERIMENTS_ROOT
    exp7_dir = exps_root / "exp7_gyro_turning"
    return exp7_dir / "features_exp7.npz", exp7_dir / "meta_exp7.csv"
