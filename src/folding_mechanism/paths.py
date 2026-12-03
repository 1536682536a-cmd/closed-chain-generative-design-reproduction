"""Path-agnostic repository data, checkpoint, and working-directory resolvers."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
SRC_DIR = PACKAGE_DIR.parent
REPO_ROOT = SRC_DIR.parent

DATA_DIR = Path(os.environ.get("FOLDING_MECH_DATA_DIR", str(REPO_ROOT / "data"))).resolve()
CHECKPOINTS_DIR = Path(
    os.environ.get("FOLDING_MECH_CHECKPOINTS_DIR", str(REPO_ROOT / "checkpoints"))
).resolve()
RESULTS_DIR = Path(os.environ.get("FOLDING_MECH_RESULTS_DIR", str(REPO_ROOT / "results"))).resolve()


def default_work_dir() -> Path:
    """Return an isolated local scratch/cache directory inside the repo workspace."""
    work = Path(os.environ.get("FOLDING_MECH_WORK_DIR", str(REPO_ROOT / "workspace"))).resolve()
    work.mkdir(parents=True, exist_ok=True)
    return work
