"""Track observation buffer and temporal store."""
from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

from aquaguard.tracking.features import (
    compute_class_metrics,
    compute_net_travel,
    compute_path_length,
    get_centre_and_scale,
)
from aquaguard.types import Detection, TrackObservation


class TrackHistory:
    """Maintains time-ordered observations for a single track."""

    def __init__(self, track_id: int, max_buffer_duration_s: float = 10.0) -> None:
        self.track_id: int = track_id
        self.max_buffer_duration_s: float = max_buffer_duration_s
        self.observations: Deque[TrackObservation] = deque()
        self.first_seen_time_s: Optional[float] = None
        self.last_seen_time_s: Optional[float] = None

    def add_observation(self, detection: Detection) -> None:
        obs = TrackObservation(
            frame_index=detection.frame_index,
            time_s=detection.time_s,
            bbox_xyxy=detection.bbox_xyxy,
            cls=detection.cls,
            conf=detection.conf,
        )
        if self.first_seen_time_s is None:
            self.first_seen_time_s = obs.time_s
        self.last_seen_time_s = obs.time_s
        self.observations.append(obs)

        # Prune old observations beyond max_buffer_duration_s
        cutoff = obs.time_s - self.max_buffer_duration_s
        while self.observations and self.observations[0].time_s < cutoff:
            self.observations.popleft()

    def get_window_observations(self, current_time_s: float, window_s: float) -> List[TrackObservation]:
        """Return slice of observations in [current_time_s - window_s, current_time_s]."""
        cutoff = current_time_s - window_s
        return [obs for obs in self.observations if obs.time_s >= cutoff]

    @property
    def latest(self) -> Optional[TrackObservation]:
        return self.observations[-1] if self.observations else None

    def age_s(self, current_time_s: float) -> float:
        if self.first_seen_time_s is None:
            return 0.0
        return max(0.0, current_time_s - self.first_seen_time_s)


class TrackStore:
    """Manages collection of active and historical tracks."""

    def __init__(self, max_buffer_duration_s: float = 10.0) -> None:
        self.max_buffer_duration_s = max_buffer_duration_s
        self.tracks: Dict[int, TrackHistory] = {}

    def update(self, detections: List[Detection]) -> None:
        """Add detections to corresponding tracks."""
        for det in detections:
            if det.track_id is None:
                continue
            if det.track_id not in self.tracks:
                self.tracks[det.track_id] = TrackHistory(
                    track_id=det.track_id,
                    max_buffer_duration_s=self.max_buffer_duration_s,
                )
            self.tracks[det.track_id].add_observation(det)

    def get_track(self, track_id: int) -> Optional[TrackHistory]:
        return self.tracks.get(track_id)

    def compute_features(
        self,
        track_id: int,
        current_time_s: float,
        motion_window_s: float,
        class_window_s: float,
        class_conf_threshold: float,
        min_window_coverage: float = 0.7,
    ) -> Dict[str, Optional[float]]:
        """Compute all temporal features for a track at current_time_s."""
        track = self.tracks.get(track_id)
        if not track or not track.observations:
            return {
                "age_s": 0.0,
                "net_travel": None,
                "path_length": None,
                "class_fraction": None,
                "mean_drowning_conf": None,
            }

        age = track.age_s(current_time_s)

        motion_obs = track.get_window_observations(current_time_s, motion_window_s)
        net_travel = compute_net_travel(motion_obs, current_time_s, motion_window_s, min_window_coverage)
        path_length = compute_path_length(motion_obs, current_time_s, motion_window_s, min_window_coverage)

        class_obs = track.get_window_observations(current_time_s, class_window_s)
        class_fraction, mean_drowning_conf = compute_class_metrics(
            class_obs, current_time_s, class_window_s, class_conf_threshold, min_window_coverage
        )

        return {
            "age_s": age,
            "net_travel": net_travel,
            "path_length": path_length,
            "class_fraction": class_fraction,
            "mean_drowning_conf": mean_drowning_conf,
        }

    def reset(self) -> None:
        self.tracks.clear()
