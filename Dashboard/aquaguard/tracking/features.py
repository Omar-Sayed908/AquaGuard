"""Feature calculation over temporal windows for a track."""
from __future__ import annotations

import math
import statistics
from typing import List, Optional, Tuple

from aquaguard.types import TrackObservation


def get_centre_and_scale(bbox_xyxy: Tuple[float, float, float, float]) -> Tuple[Tuple[float, float], float]:
    """Calculate centre point and body scale (max of width, height)."""
    x1, y1, x2, y2 = bbox_xyxy
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    centre = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    scale = max(w, h)
    return centre, max(1.0, scale)  # Avoid division by zero


def compute_window_coverage(
    observations: List[TrackObservation],
    current_time_s: float,
    window_s: float,
) -> float:
    """Calculate temporal coverage in [0.0, 1.0] over the requested window.
    
    Coverage is defined as the time span between the earliest and latest observation
    in [current_time_s - window_s, current_time_s] divided by window_s.
    """
    if not observations or window_s <= 0.0:
        return 0.0

    earliest = observations[0].time_s
    latest = observations[-1].time_s
    span = latest - earliest
    return min(1.0, max(0.0, span / window_s))


def compute_net_travel(
    observations: List[TrackObservation],
    current_time_s: float,
    window_s: float,
    min_coverage: float = 0.7,
) -> Optional[float]:
    """Calculate net spatial travel in body lengths over the temporal window."""
    if len(observations) < 2:
        return None

    coverage = compute_window_coverage(observations, current_time_s, window_s)
    if coverage < min_coverage:
        return None

    # First and last centre
    c_first, _ = get_centre_and_scale(observations[0].bbox_xyxy)
    c_last, _ = get_centre_and_scale(observations[-1].bbox_xyxy)

    # Median scale across all observations in window
    scales = [get_centre_and_scale(obs.bbox_xyxy)[1] for obs in observations]
    median_scale = statistics.median(scales)
    if median_scale <= 0.0:
        return None

    dx = c_last[0] - c_first[0]
    dy = c_last[1] - c_first[1]
    dist = math.hypot(dx, dy)

    return dist / median_scale


def compute_path_length(
    observations: List[TrackObservation],
    current_time_s: float,
    window_s: float,
    min_coverage: float = 0.7,
) -> Optional[float]:
    """Calculate cumulative path length in body lengths over the temporal window (diagnostic)."""
    if len(observations) < 2:
        return None

    coverage = compute_window_coverage(observations, current_time_s, window_s)
    if coverage < min_coverage:
        return None

    scales = [get_centre_and_scale(obs.bbox_xyxy)[1] for obs in observations]
    median_scale = statistics.median(scales)
    if median_scale <= 0.0:
        return None

    total_dist = 0.0
    for i in range(1, len(observations)):
        c_prev, _ = get_centre_and_scale(observations[i - 1].bbox_xyxy)
        c_curr, _ = get_centre_and_scale(observations[i].bbox_xyxy)
        total_dist += math.hypot(c_curr[0] - c_prev[0], c_curr[1] - c_prev[1])

    return total_dist / median_scale


def compute_class_metrics(
    observations: List[TrackObservation],
    current_time_s: float,
    window_s: float,
    conf_threshold: float = 0.5,
    min_coverage: float = 0.7,
) -> Tuple[Optional[float], Optional[float]]:
    """Compute (class_fraction, mean_drowning_conf) over the class window.
    
    Returns:
        (class_fraction, mean_drowning_conf) or (None, None) if coverage < min_coverage.
    """
    if not observations:
        return None, None

    coverage = compute_window_coverage(observations, current_time_s, window_s)
    if coverage < min_coverage:
        return None, None

    qualifying_drowning_confs: List[float] = []
    for obs in observations:
        if obs.cls == 1 and obs.conf >= conf_threshold:
            qualifying_drowning_confs.append(obs.conf)

    fraction = len(qualifying_drowning_confs) / float(len(observations))
    mean_conf = (
        statistics.mean(qualifying_drowning_confs)
        if qualifying_drowning_confs
        else None
    )

    return fraction, mean_conf
