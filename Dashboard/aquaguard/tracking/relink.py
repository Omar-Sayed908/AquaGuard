"""Track relinking and canonical ID management (Phase P5.5)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from aquaguard.tracking.features import get_centre_and_scale
from aquaguard.types import Detection, TrackObservation, TrackState


@dataclass
class LostTrackRecord:
    canonical_id: int
    raw_track_id: int
    last_centre: Tuple[float, float]
    last_scale: float
    state: TrackState
    run_start_t: Optional[float]
    last_true_t: Optional[float]
    lost_at_t: float
    last_bbox_xyxy: Tuple[float, float, float, float]
    observations: List[TrackObservation]
    alarm_emitted: bool = False


class RelinkManager:
    """Manages canonical track IDs and spatial-temporal relinking for submerged swimmers."""

    def __init__(
        self,
        enabled: bool = True,
        relink_timeout_s: float = 3.0,
        relink_radius_bodies: float = 1.5,
        lost_while_suspicious_enabled: bool = False,
        lost_timeout_s: float = 2.0,
    ) -> None:
        self.enabled = enabled
        self.relink_timeout_s = relink_timeout_s
        self.relink_radius_bodies = relink_radius_bodies
        self.lost_while_suspicious_enabled = lost_while_suspicious_enabled
        self.lost_timeout_s = lost_timeout_s

        # Map: raw_track_id -> canonical_id
        self.raw_to_canonical: Dict[int, int] = {}
        # Map: canonical_id -> active raw_track_id
        self.canonical_to_raw: Dict[int, int] = {}
        # Lost candidates: canonical_id -> LostTrackRecord
        self.lost_tracks: Dict[int, LostTrackRecord] = {}

    def get_canonical_id(self, raw_track_id: int) -> int:
        return self.raw_to_canonical.get(raw_track_id, raw_track_id)

    def process_new_detections(
        self,
        detections: List[Detection],
        current_time_s: float,
    ) -> Tuple[List[Detection], Dict[int, LostTrackRecord]]:
        """Assign canonical IDs to detections, relinking new tracks where applicable.
        
        Returns:
            Tuple of (remapped_detections, newly_relinked_records_by_canonical_id)
        """
        relinked_records: Dict[int, LostTrackRecord] = {}
        remapped: List[Detection] = []

        for det in detections:
            if det.track_id is None:
                remapped.append(det)
                continue

            raw_id = det.track_id
            if raw_id in self.raw_to_canonical:
                canonical_id = self.raw_to_canonical[raw_id]
                remapped.append(self._remap_detection(det, canonical_id))
                continue

            # First appearance of this raw track ID
            assigned_canonical = raw_id
            if self.enabled and self.lost_tracks:
                det_centre, _ = get_centre_and_scale(det.bbox_xyxy)
                best_match_cid: Optional[int] = None
                best_dist: float = float("inf")

                for cid, lost_rec in list(self.lost_tracks.items()):
                    dt = current_time_s - lost_rec.lost_at_t
                    if dt > self.relink_timeout_s:
                        continue  # Expired for relinking

                    dx = det_centre[0] - lost_rec.last_centre[0]
                    dy = det_centre[1] - lost_rec.last_centre[1]
                    dist = math.hypot(dx, dy)
                    max_allowed_dist = self.relink_radius_bodies * lost_rec.last_scale

                    if dist <= max_allowed_dist and dist < best_dist:
                        best_dist = dist
                        best_match_cid = cid

                if best_match_cid is not None:
                    # Relink confirmed!
                    assigned_canonical = best_match_cid
                    relinked_records[assigned_canonical] = self.lost_tracks.pop(best_match_cid)

            self.raw_to_canonical[raw_id] = assigned_canonical
            self.canonical_to_raw[assigned_canonical] = raw_id
            remapped.append(self._remap_detection(det, assigned_canonical))

        return remapped, relinked_records

    def register_disappeared_track(
        self,
        raw_track_id: int,
        canonical_id: int,
        state: TrackState,
        last_centre: Tuple[float, float],
        last_scale: float,
        run_start_t: Optional[float],
        last_true_t: Optional[float],
        lost_at_t: float,
        last_bbox_xyxy: Tuple[float, float, float, float],
        observations: List[TrackObservation],
    ) -> None:
        """Register a lost track that was in SUSPICIOUS or ALARM state."""
        if state in (TrackState.SUSPICIOUS, TrackState.ALARM):
            self.lost_tracks[canonical_id] = LostTrackRecord(
                canonical_id=canonical_id,
                raw_track_id=raw_track_id,
                last_centre=last_centre,
                last_scale=last_scale,
                state=state,
                run_start_t=run_start_t,
                last_true_t=last_true_t,
                lost_at_t=lost_at_t,
                last_bbox_xyxy=last_bbox_xyxy,
                observations=observations,
                alarm_emitted=(state == TrackState.ALARM),
            )

    def check_lost_alarms(self, current_time_s: float) -> List[LostTrackRecord]:
        """Check for tracks lost while suspicious that have exceeded lost_timeout_s."""
        alarms_to_emit: List[LostTrackRecord] = []
        if not self.lost_while_suspicious_enabled:
            return alarms_to_emit

        for cid, lost_rec in list(self.lost_tracks.items()):
            if not lost_rec.alarm_emitted:
                time_lost = current_time_s - lost_rec.lost_at_t
                if time_lost >= self.lost_timeout_s:
                    lost_rec.alarm_emitted = True
                    alarms_to_emit.append(lost_rec)

        return alarms_to_emit

    def prune_expired(self, current_time_s: float) -> None:
        """Prune lost tracks that can no longer be relinked or alarm."""
        max_retention = max(self.relink_timeout_s, self.lost_timeout_s) + 5.0
        for cid in list(self.lost_tracks.keys()):
            if current_time_s - self.lost_tracks[cid].lost_at_t > max_retention:
                del self.lost_tracks[cid]

    @staticmethod
    def _remap_detection(det: Detection, canonical_id: int) -> Detection:
        return Detection(
            frame_index=det.frame_index,
            time_s=det.time_s,
            track_id=canonical_id,
            bbox_xyxy=det.bbox_xyxy,
            cls=det.cls,
            conf=det.conf,
        )

    def reset(self) -> None:
        self.raw_to_canonical.clear()
        self.canonical_to_raw.clear()
        self.lost_tracks.clear()
