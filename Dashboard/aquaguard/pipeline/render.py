"""Visual rendering utilities for annotated frames and HUD overlay (Phase P5.6)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

from aquaguard.types import Detection, TrackState

# BGR Colors per Section P5.6
COLOR_NORMAL = (0, 200, 0)       # Green
COLOR_SUSPICIOUS = (0, 165, 255)  # Orange
COLOR_ALARM = (0, 0, 255)         # Red
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)


def get_state_color(state: TrackState) -> Tuple[int, int, int]:
    if state == TrackState.ALARM:
        return COLOR_ALARM
    elif state == TrackState.SUSPICIOUS:
        return COLOR_SUSPICIOUS
    return COLOR_NORMAL


def render_annotated_frame(
    frame_bgr: np.ndarray,
    detections: List[Detection],
    track_states: Dict[int, TrackState],
    time_s: float,
    frame_index: int,
) -> np.ndarray:
    """Draw bounding boxes, track IDs, state badges, and a heads-up display (HUD)."""
    if not HAS_CV2:
        return frame_bgr

    annotated = frame_bgr.copy()
    h, w = annotated.shape[:2]

    # Draw detections
    for det in detections:
        cid = det.track_id or 0
        state = track_states.get(cid, TrackState.NORMAL)
        color = get_state_color(state)

        x1, y1, x2, y2 = [int(round(coord)) for coord in det.bbox_xyxy]
        # Draw bounding box
        thickness = 3 if state == TrackState.ALARM else 2
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        # Label badge
        label = f"ID {cid} {state.value}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)

        bg_y1 = max(0, y1 - th - baseline - 4)
        bg_y2 = y1
        cv2.rectangle(annotated, (x1, bg_y1), (x1 + tw + 4, bg_y2), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 2, bg_y2 - baseline),
            font,
            font_scale,
            COLOR_WHITE,
            font_thickness,
            cv2.LINE_AA,
        )

    # Heads-Up Display (HUD) banner at the top
    hud_h = 36
    cv2.rectangle(annotated, (0, 0), (w, hud_h), (20, 20, 20), -1)

    mins = int(time_s) // 60
    secs = int(time_s) % 60
    time_str = f"Time: {mins:02d}:{secs:02d} ({time_s:.2f}s) | Frame: {frame_index}"

    n_normal = sum(1 for s in track_states.values() if s == TrackState.NORMAL)
    n_susp = sum(1 for s in track_states.values() if s == TrackState.SUSPICIOUS)
    n_alarm = sum(1 for s in track_states.values() if s == TrackState.ALARM)
    stats_str = f"Tracks: Normal: {n_normal} | Suspicious: {n_susp} | ALARM: {n_alarm}"

    cv2.putText(annotated, time_str, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_WHITE, 1, cv2.LINE_AA)
    cv2.putText(annotated, stats_str, (w - 380, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1, cv2.LINE_AA)

    return annotated
