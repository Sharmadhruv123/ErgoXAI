"""Backend package for the Explainable AI Ergonomic Risk Analysis System."""

from __future__ import annotations

import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_CACHE_DIR = _PROJECT_ROOT / ".cache"

# Keep Keras and Matplotlib caches inside the workspace so execution is self-contained
os.environ.setdefault("KERAS_HOME", str(_CACHE_DIR / "keras"))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_DIR / "matplotlib"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
