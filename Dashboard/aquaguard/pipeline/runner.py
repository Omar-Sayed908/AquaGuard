"""AquaGuard Core Pipeline Runner and Frame Generator (Phase P5.6)."""
from __future__ import annotations

import csv
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np

from aquaguard.config import AppConfig
from aquaguard.detection.base import Detector
from aquaguard.detection.scripted_detector import ScriptedDetector
from aquaguard.pipeline.render import render_annotated_frame
from aquaguard.state.state_machine import TemporalStateMachine
from aquaguard.tracking.relink import RelinkManager
from aquaguard.tracking.track_store import TrackStore
from aquaguard.types import Detection, EventRecord, EventType, FrameResult, TrackState

logger = logging.getLogger("aquaguard.pipeline.runner")


def create_detector(config: AppConfig) -> Detector:
    kind = config.detector.kind
    if kind == "scripted":
        return ScriptedDetector()
    elif kind == "ultralytics":
        from aquaguard.detection.ultralytics_detector import UltralyticsDetector
        return UltralyticsDetector(config.detector)
    else:
        raise ValueError(f"Unsupported detector kind: {kind}")


def run_iter(
    video_path: Path,
    config: AppConfig,
    detector: Optional[Detector] = None,
    on_frame_callback: Optional[Callable[[FrameResult], None]] = None,
    on_event_callback: Optional[Callable[[EventRecord], None]] = None,
) -> Generator[FrameResult, None, None]:
    """Generator yielding FrameResult for each processed frame."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    try:
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        if math.isnan(raw_fps) or raw_fps <= 0.0 or raw_fps > 120.0:
            raise ValueError(f"Invalid video FPS {raw_fps} detected in {video_path.name}. Must be in (0, 120].")
        fps = float(raw_fps)

        if detector is None:
            detector = create_detector(config)
        detector.reset()

        config_hash = config.compute_hash()
        video_name = video_path.name

        track_store = TrackStore()
        relink_cfg = config.state_machine.relink
        lost_cfg = config.state_machine.lost_while_suspicious
        relink_mgr = RelinkManager(
            enabled=relink_cfg.enabled,
            relink_timeout_s=relink_cfg.timeout_s,
            relink_radius_bodies=relink_cfg.radius_bodies,
            lost_while_suspicious_enabled=lost_cfg.enabled,
            lost_timeout_s=lost_cfg.lost_timeout_s,
        )
        state_machine = TemporalStateMachine(config.state_machine, video_name=video_name)

        vid_stride = config.detector.vid_stride
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            current_time_s = frame_idx / fps

            # Stride check
            if frame_idx % vid_stride == 0:
                # 1. Run detection + tracking
                raw_detections = detector.process(frame, frame_idx, current_time_s)

                # 2. Canonical track remapping
                detections, newly_relinked = relink_mgr.process_new_detections(raw_detections, current_time_s)
                for cid, lost_rec in newly_relinked.items():
                    state_machine.inherit_relinked_track(
                        canonical_id=cid,
                        state=lost_rec.state,
                        run_start_t=lost_rec.run_start_t,
                        last_true_t=lost_rec.last_true_t,
                    )

                # 3. Update track observations
                track_store.update(detections)

                # 4. Compute temporal features per active track
                active_features: Dict[int, Dict[str, Optional[float]]] = {}
                active_bboxes: Dict[int, Tuple[float, float, float, float]] = {}

                for det in detections:
                    if det.track_id is not None:
                        cid = det.track_id
                        active_bboxes[cid] = det.bbox_xyxy
                        active_features[cid] = track_store.compute_features(
                            track_id=cid,
                            current_time_s=current_time_s,
                            motion_window_s=config.state_machine.motion_window_s,
                            class_window_s=config.state_machine.class_window_s,
                            class_conf_threshold=config.state_machine.class_conf_threshold,
                            min_window_coverage=config.state_machine.min_window_coverage,
                        )

                # 5. Advance state machine
                track_states, new_events = state_machine.update(
                    current_time_s=current_time_s,
                    frame_index=frame_idx,
                    active_track_features=active_features,
                    active_track_bboxes=active_bboxes,
                    config_hash=config_hash,
                )

                # 6. Check lost while suspicious alarms
                lost_alarms = relink_mgr.check_lost_alarms(current_time_s)
                for lost_rec in lost_alarms:
                    alarm_ev = EventRecord(
                        type=EventType.ALARM,
                        video=video_name,
                        frame_index=frame_idx,
                        video_time_s=current_time_s,
                        track_id=lost_rec.canonical_id,
                        canonical_track_id=lost_rec.canonical_id,
                        reason="lost_while_suspicious",
                        confidence=None,
                        class_fraction=None,
                        net_travel=None,
                        bbox_xyxy=lost_rec.last_bbox_xyxy,
                        config_hash=config_hash,
                    )
                    new_events.append(alarm_ev)

                # 7. Render visualization if enabled
                annotated = None
                if config.output.save_annotated_video:
                    annotated = render_annotated_frame(
                        frame_bgr=frame,
                        detections=detections,
                        track_states=track_states,
                        time_s=current_time_s,
                        frame_index=frame_idx,
                    )

                result = FrameResult(
                    frame_index=frame_idx,
                    time_s=current_time_s,
                    detections=detections,
                    track_states=track_states,
                    new_events=new_events,
                    annotated_frame=annotated,
                )

                if on_frame_callback:
                    on_frame_callback(result)
                if on_event_callback:
                    for ev in new_events:
                        on_event_callback(ev)

                yield result

            frame_idx += 1

    finally:
        cap.release()


def run_pipeline(
    video_path: Path,
    config: AppConfig,
    out_dir: Path,
    detector: Optional[Detector] = None,
    save_diagnostics: bool = False,
    dump_detections: bool = False,
    no_video: bool = False,
    on_event: Optional[Callable[[EventRecord], None]] = None,
) -> Dict[str, Any]:
    """Execute pipeline on a video file, saving events, snapshots, video, and diagnostics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshots_dir = out_dir / "snapshots"
    if config.output.save_snapshots:
        snapshots_dir.mkdir(parents=True, exist_ok=True)

    events_file = out_dir / "events.jsonl"
    diagnostics_file = out_dir / "diagnostics.csv"
    detections_file = out_dir / "detections.jsonl"
    summary_file = out_dir / "summary.json"

    events_f = open(events_file, "w", encoding="utf-8")
    diag_f = open(diagnostics_file, "w", newline="", encoding="utf-8") if save_diagnostics else None
    diag_writer = None
    if diag_f:
        diag_writer = csv.writer(diag_f)
        diag_writer.writerow([
            "frame_index", "video_time_s", "track_id", "state", "cls",
            "conf", "class_fraction", "net_travel", "path_length", "reason"
        ])

    det_f = open(detections_file, "w", encoding="utf-8") if dump_detections else None

    # Video writer initialization
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    video_writer = None
    if config.output.save_annotated_video and not no_video:
        video_out_path = out_dir / "annotated.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(video_out_path), fourcc, fps / config.detector.vid_stride, (width, height))

    start_wall_time = time.time()
    frames_processed = 0
    total_events_emitted = 0
    alarm_count = 0

    try:
        for f_res in run_iter(video_path, config, detector=detector):
            frames_processed += 1

            if video_writer and f_res.annotated_frame is not None:
                video_writer.write(f_res.annotated_frame)

            # Dump raw detections if enabled
            if det_f:
                frame_dets = [
                    {
                        "track_id": d.track_id,
                        "cls": d.cls,
                        "conf": round(d.conf, 4),
                        "bbox_xyxy": [round(c, 2) for c in d.bbox_xyxy],
                    }
                    for d in f_res.detections
                ]
                det_record = {
                    "frame_index": f_res.frame_index,
                    "video_time_s": round(f_res.time_s, 3),
                    "detections": frame_dets,
                }
                det_f.write(json.dumps(det_record) + "\n")

            # Handle events
            for ev in f_res.new_events:
                total_events_emitted += 1
                snapshot_rel_path = None

                if ev.type == EventType.ALARM:
                    alarm_count += 1
                    if config.output.save_snapshots and f_res.annotated_frame is not None:
                        snap_name = f"alarm_{alarm_count:03d}_t{int(ev.video_time_s):04d}s.jpg"
                        snap_path = snapshots_dir / snap_name
                        cv2.imwrite(str(snap_path), f_res.annotated_frame)
                        snapshot_rel_path = f"snapshots/{snap_name}"

                ev_dict = ev.to_dict()
                if snapshot_rel_path:
                    ev_dict["snapshot"] = snapshot_rel_path

                events_f.write(json.dumps(ev_dict) + "\n")
                events_f.flush()

                if on_event:
                    on_event(ev)

            # Diagnostics CSV logging
            if diag_writer:
                for det in f_res.detections:
                    cid = det.track_id or 0
                    st = f_res.track_states.get(cid, TrackState.NORMAL).value
                    diag_writer.writerow([
                        f_res.frame_index,
                        round(f_res.time_s, 3),
                        cid,
                        st,
                        det.cls,
                        round(det.conf, 4),
                        "", "", "", ""
                    ])

    finally:
        events_f.close()
        if diag_f:
            diag_f.close()
        if det_f:
            det_f.close()
        if video_writer:
            video_writer.release()

    total_wall_time = time.time() - start_wall_time
    proc_fps = frames_processed / max(0.001, total_wall_time)
    rtf = proc_fps / fps

    summary = {
        "video_name": video_path.name,
        "fps": fps,
        "frames_processed": frames_processed,
        "wall_time_s": round(total_wall_time, 2),
        "processing_fps": round(proc_fps, 2),
        "real_time_factor": round(rtf, 2),
        "total_events": total_events_emitted,
        "total_alarms": alarm_count,
        "config_hash": config.compute_hash(),
    }

    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
