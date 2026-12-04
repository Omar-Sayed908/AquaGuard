"""AquaGuard Core Data Types and Schemas."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class TrackState(str, Enum):
    NORMAL = "NORMAL"
    SUSPICIOUS = "SUSPICIOUS"
    ALARM = "ALARM"


class EventType(str, Enum):
    ALARM = "alarm"
    SUSPICIOUS_STARTED = "suspicious_started"
    CLEARED = "cleared"
    TRACK_LOST = "track_lost"


class FusionMode(str, Enum):
    CLASS_ONLY = "class_only"
    MOTION_ONLY = "motion_only"
    CLASS_AND_MOTION = "class_and_motion"
    CLASS_OR_MOTION = "class_or_motion"


class AlarmReason(str, Enum):
    CLASS = "class"
    MOTION = "motion"
    CLASS_AND_MOTION = "class+motion"
    LOST_WHILE_SUSPICIOUS = "lost_while_suspicious"


@dataclass(frozen=True)
class Detection:
    """One detection in one frame."""
    frame_index: int
    time_s: float           # frame_index / fps
    track_id: Optional[int] # None if the tracker has not assigned an ID
    bbox_xyxy: Tuple[float, float, float, float]   # (x1, y1, x2, y2) in original frame pixels
    cls: int                # 0 normal, 1 drowning
    conf: float             # Confidence score in [0.0, 1.0]

    def __post_init__(self) -> None:
        if self.cls not in (0, 1):
            raise ValueError(f"Detection class must be 0 (normal) or 1 (drowning), got {self.cls}")
        if not (0.0 <= self.conf <= 1.0):
            raise ValueError(f"Detection confidence must be in [0.0, 1.0], got {self.conf}")
        x1, y1, x2, y2 = self.bbox_xyxy
        if x2 < x1 or y2 < y1:
            raise ValueError(f"Invalid bounding box coordinates (x1, y1, x2, y2): {self.bbox_xyxy}")


@dataclass(frozen=True)
class TrackObservation:
    """Internal historical observation for a track."""
    frame_index: int
    time_s: float
    bbox_xyxy: Tuple[float, float, float, float]
    cls: int
    conf: float


@dataclass(frozen=True)
class EventRecord:
    """Structured event record matching the events.jsonl specification."""
    type: EventType
    video: str
    frame_index: int
    video_time_s: float
    track_id: int
    canonical_track_id: int
    reason: str
    confidence: Optional[float]
    class_fraction: Optional[float]
    net_travel: Optional[float]
    bbox_xyxy: Tuple[float, float, float, float]
    snapshot: Optional[str] = None
    config_hash: Optional[str] = None
    model_sha256: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type.value if isinstance(self.type, EventType) else str(self.type),
            "video": self.video,
            "frame_index": self.frame_index,
            "video_time_s": round(self.video_time_s, 3),
            "track_id": self.track_id,
            "canonical_track_id": self.canonical_track_id,
            "reason": self.reason,
            "confidence": round(self.confidence, 4) if self.confidence is not None else None,
            "class_fraction": round(self.class_fraction, 4) if self.class_fraction is not None else None,
            "net_travel": round(self.net_travel, 4) if self.net_travel is not None else None,
            "bbox_xyxy": [round(c, 2) for c in self.bbox_xyxy],
            "snapshot": self.snapshot,
            "config_hash": self.config_hash,
            "model_sha256": self.model_sha256,
        }


@dataclass
class FrameResult:
    """Result for a single processed frame yielded by the pipeline runner."""
    frame_index: int
    time_s: float
    detections: List[Detection]
    track_states: Dict[int, TrackState]   # canonical_track_id -> TrackState
    new_events: List[EventRecord]
    annotated_frame: Optional[Any] = None  # numpy.ndarray (BGR) if visualization enabled
