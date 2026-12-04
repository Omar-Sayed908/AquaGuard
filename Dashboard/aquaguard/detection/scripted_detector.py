"""Scripted detector for deterministic testing without model weights."""
from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np

from aquaguard.types import Detection


class ScriptedDetector:
    """Returns predetermined detections per frame index, useful for testing and offline replay."""

    def __init__(self, script: Optional[Dict[int, List[Detection]]] = None) -> None:
        self.script: Dict[int, List[Detection]] = script or {}
        self.reset_called: bool = False

    def set_script(self, script: Dict[int, List[Detection]]) -> None:
        self.script = script

    def add_frame_detections(self, frame_index: int, detections: List[Detection]) -> None:
        self.script[frame_index] = detections

    def process(self, frame_bgr: np.ndarray, frame_index: int, time_s: float) -> List[Detection]:
        # Return scripted detections for this frame index if present
        return self.script.get(frame_index, [])

    def reset(self) -> None:
        self.reset_called = True
