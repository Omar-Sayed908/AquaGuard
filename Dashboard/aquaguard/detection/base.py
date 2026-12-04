"""Detector protocol and base interface."""
from __future__ import annotations

from typing import List, Protocol
import numpy as np

from aquaguard.types import Detection


class Detector(Protocol):
    """Protocol for object detectors with multi-object tracking capability."""

    def process(self, frame_bgr: np.ndarray, frame_index: int, time_s: float) -> List[Detection]:
        """Process a single video frame and return list of tracked detections."""
        ...

    def reset(self) -> None:
        """Reset internal tracker state between videos to prevent ID leakage."""
        ...
