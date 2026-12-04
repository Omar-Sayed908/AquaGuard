"""AquaGuard: AI Lifeguard Copilot core package."""
from __future__ import annotations

import os
from pathlib import Path

# Redirect cache/config directories to avoid sandbox permission errors
_CACHE_ROOT = Path.cwd() / ".cache"
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_CACHE_ROOT / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))

__version__ = "0.1.0"
