"""Ultralytics YOLO11 Detector and Tracker Implementation (Phase P5.1)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np

from aquaguard.config import DetectorConfig
from aquaguard.types import Detection

logger = logging.getLogger("aquaguard.detection.ultralytics")

try:
    from ultralytics import YOLO
    HAS_ULTRALYTICS = True
except ImportError:
    HAS_ULTRALYTICS = False


class UltralyticsDetector:
    """Ultralytics YOLO11 model wrapper with persistent multi-object tracking."""

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self.weights_path = Path(config.weights)

        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Trained model weights not found at: {self.weights_path}. "
                "Per Rule R7, weights must never be downloaded from unapproved sources automatically."
            )

        if not HAS_ULTRALYTICS:
            raise ImportError(
                "Ultralytics is not installed. Please install requirements/core.txt."
            )

        logger.info("Loading YOLO model from %s", self.weights_path)
        self.model = YOLO(str(self.weights_path))

        # Device determination
        self.device = config.device
        if self.device == "auto":
            try:
                import torch
                self.device = 0 if torch.cuda.is_available() else "cpu"
            except ImportError:
                self.device = "cpu"

    def process(self, frame_bgr: np.ndarray, frame_index: int, time_s: float) -> List[Detection]:
        """Run detector and tracker on a single frame."""
        # Ultralytics track call
        results = self.model.track(
            source=frame_bgr,
            persist=True,
            tracker=self.config.tracker,
            conf=self.config.conf,
            imgsz=self.config.imgsz,
            device=self.device,
            verbose=False,
        )

        detections: List[Detection] = []
        if not results or len(results) == 0:
            return detections

        r = results[0]
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            return detections

        # If tracker has not assigned any IDs yet
        if boxes.id is None:
            return detections

        coords = boxes.xyxy.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        track_ids = boxes.id.cpu().numpy().astype(int)

        for i in range(len(boxes)):
            cls_id = int(classes[i])
            # Only allow valid AquaGuard classes (0: normal, 1: drowning)
            if cls_id not in (0, 1):
                continue

            det = Detection(
                frame_index=frame_index,
                time_s=time_s,
                track_id=int(track_ids[i]),
                bbox_xyxy=(float(coords[i][0]), float(coords[i][1]), float(coords[i][2]), float(coords[i][3])),
                cls=cls_id,
                conf=float(confs[i]),
            )
            detections.append(det)

        return detections

    def reset(self) -> None:
        """Reset internal tracker state between videos to prevent ID leakage."""
        if hasattr(self.model, "predictor") and self.model.predictor is not None:
            if hasattr(self.model.predictor, "trackers"):
                self.model.predictor.trackers = None
        logger.info("Ultralytics tracker state reset.")
