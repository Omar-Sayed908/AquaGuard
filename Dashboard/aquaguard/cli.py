"""AquaGuard Command Line Interface (CLI) (Phase P5.7)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Optional

import httpx

from aquaguard.alerts.dispatcher import AlertDispatcher
from aquaguard.alerts.telegram import TelegramSender
from aquaguard.config import AppConfig, load_config
from aquaguard.pipeline.runner import run_pipeline
from aquaguard.state.state_machine import TemporalStateMachine
from aquaguard.tracking.relink import RelinkManager
from aquaguard.tracking.track_store import TrackStore
from aquaguard.types import Detection, EventRecord, EventType


def cmd_check_env(args: argparse.Namespace) -> int:
    """Print system environment facts, libraries, CUDA, and weights existence."""
    print("=== AquaGuard Environment Diagnostic ===")
    print(f"OS: {platform.system()} {platform.release()} ({platform.version()})")
    print(f"Architecture: {platform.machine()}")
    print(f"Python: {sys.version}")

    # Check CUDA
    try:
        import torch
        print(f"PyTorch: {torch.__version__} (CUDA available: {torch.cuda.is_available()})")
        if torch.cuda.is_available():
            print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("PyTorch: Not installed")

    # Check Ultralytics & OpenCV
    try:
        import ultralytics
        print(f"Ultralytics: {ultralytics.__version__}")
    except ImportError:
        print("Ultralytics: Not installed")

    try:
        import cv2
        print(f"OpenCV: {cv2.__version__}")
    except ImportError:
        print("OpenCV: Not installed")

    # Check weights file
    try:
        weights_path = Path(load_config(getattr(args, "config", "config.yaml")).detector.weights)
    except Exception:
        weights_path = Path("weights/best.pt")
    if weights_path.exists():
        hasher = hashlib.sha256()
        with open(weights_path, "rb") as f:
            hasher.update(f.read())
        print(f"Model Weights: {weights_path} (EXISTS, SHA-256: {hasher.hexdigest()})")
    else:
        print(f"Model Weights: {weights_path} (MISSING)")

    return 0


def cmd_telegram_test(args: argparse.Namespace) -> int:
    """Send test alert via Telegram Bot API (Phase P8.1)."""
    print("Testing Telegram alerting integration...")
    sender = TelegramSender(dry_run=args.dry_run)
    if not sender.is_configured() and not args.dry_run:
        print("[ERROR] TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is missing in environment/.env")
        return 1

    ok = sender.send_photo(
        photo_path=None,
        caption="🚨 AquaGuard test message: Telegram alert connectivity verified.",
    )
    if ok:
        print("[SUCCESS] Telegram test message delivered successfully.")
        return 0
    else:
        print("[FAILED] Could not deliver Telegram test message.")
        return 1


def cmd_replay(args: argparse.Namespace) -> int:
    """Replay dumped detections through the state machine without re-running YOLO."""
    config: AppConfig = load_config(args.config)
    detections_file = Path(args.detections)
    if not detections_file.exists():
        print(f"[ERROR] Detections file not found: {detections_file}")
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    events_file = out_dir / "events.jsonl"

    print(f"Replaying state machine on {detections_file} using config {args.config}...")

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
    sm = TemporalStateMachine(config.state_machine, video_name=detections_file.stem)
    config_hash = config.compute_hash()

    total_alarms = 0
    with open(detections_file, "r", encoding="utf-8") as in_f, open(events_file, "w", encoding="utf-8") as out_f:
        for line in in_f:
            if not line.strip():
                continue
            rec = json.loads(line)
            frame_idx = rec["frame_index"]
            t = rec["video_time_s"]

            raw_dets = [
                Detection(
                    frame_index=frame_idx,
                    time_s=t,
                    track_id=d["track_id"],
                    bbox_xyxy=tuple(d["bbox_xyxy"]),
                    cls=d["cls"],
                    conf=d["conf"],
                )
                for d in rec["detections"]
            ]

            dets, newly_relinked = relink_mgr.process_new_detections(raw_dets, t)
            for cid, lost_rec in newly_relinked.items():
                sm.inherit_relinked_track(cid, lost_rec.state, lost_rec.run_start_t, lost_rec.last_true_t)

            track_store.update(dets)

            active_features = {}
            active_bboxes = {}
            for det in dets:
                if det.track_id is not None:
                    cid = det.track_id
                    active_bboxes[cid] = det.bbox_xyxy
                    active_features[cid] = track_store.compute_features(
                        cid, t,
                        config.state_machine.motion_window_s,
                        config.state_machine.class_window_s,
                        config.state_machine.class_conf_threshold,
                        config.state_machine.min_window_coverage,
                    )

            states, events = sm.update(t, frame_idx, active_features, active_bboxes, config_hash=config_hash)
            for ev in events:
                if ev.type == EventType.ALARM:
                    total_alarms += 1
                out_f.write(json.dumps(ev.to_dict()) + "\n")

    print(f"Replay complete. Generated {total_alarms} alarms in {events_file}.")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Run full video pipeline."""
    config: AppConfig = load_config(args.config)
    video_path = Path(args.video)
    out_dir = Path(args.out)

    api_session_id: Optional[int] = None
    if args.post_to_api:
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.post(
                    f"{config.api.base_url}/sessions",
                    json={
                        "camera_name": config.api.camera_name,
                        "source_name": video_path.name,
                        "config_hash": config.compute_hash(),
                    },
                )
                if resp.status_code == 201:
                    api_session_id = resp.json()["id"]
                    print(f"Created API session ID: {api_session_id}")
        except Exception as e:
            print(f"[WARN] Failed to connect to API at {config.api.base_url}: {e}")

    dispatcher = None
    if args.telegram:
        dispatcher = AlertDispatcher(config.alerts.telegram, camera_name=config.api.camera_name)

    def event_hook(ev: EventRecord) -> None:
        if ev.type == EventType.ALARM:
            if dispatcher:
                snap_path = out_dir / ev.snapshot if ev.snapshot else None
                dispatcher.dispatch_alarm(ev, snap_path)

            if api_session_id is not None:
                try:
                    with httpx.Client(timeout=3.0) as client:
                        client.post(
                            f"{config.api.base_url}/incidents",
                            json={
                                "session_id": api_session_id,
                                "track_id": ev.canonical_track_id,
                                "reason": ev.reason,
                                "confidence": ev.confidence,
                                "video_time_s": ev.video_time_s,
                                "snapshot_path": ev.snapshot,
                                "bbox": {"xyxy": ev.bbox_xyxy},
                            },
                        )
                except Exception:
                    pass

    print(f"Starting pipeline on video: {video_path}...")
    summary = run_pipeline(
        video_path=video_path,
        config=config,
        out_dir=out_dir,
        save_diagnostics=args.diagnostics,
        dump_detections=args.dump_detections,
        no_video=args.no_video,
        on_event=event_hook,
    )

    if dispatcher:
        dispatcher.stop()

    print(f"Pipeline finished:\n{json.dumps(summary, indent=2)}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m aquaguard.cli", description="AquaGuard CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # check-env
    subparsers.add_parser("check-env", help="Check local environment and weights")

    # telegram-test
    tg_parser = subparsers.add_parser("telegram-test", help="Test Telegram alerting")
    tg_parser.add_argument("--dry-run", action="store_true", help="Log to file instead of sending HTTP")

    # run
    run_parser = subparsers.add_parser("run", help="Run detection and state-machine pipeline on video")
    run_parser.add_argument("--video", type=Path, required=True, help="Input video path")
    run_parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"), help="Config YAML path")
    run_parser.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory")
    run_parser.add_argument("--diagnostics", action="store_true", help="Save diagnostics CSV")
    run_parser.add_argument("--dump-detections", action="store_true", help="Dump per-frame detections to JSONL")
    run_parser.add_argument("--no-video", action="store_true", help="Skip rendering output video")
    run_parser.add_argument("--post-to-api", action="store_true", help="Log incidents to FastAPI backend")
    run_parser.add_argument("--telegram", action="store_true", help="Send alarm alerts to Telegram")

    # replay
    replay_parser = subparsers.add_parser("replay", help="Replay state machine over dumped detections")
    replay_parser.add_argument("--detections", type=Path, required=True, help="Detections JSONL path")
    replay_parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"), help="Config YAML path")
    replay_parser.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory")

    args = parser.parse_args()

    if args.command == "check-env":
        sys.exit(cmd_check_env(args))
    elif args.command == "telegram-test":
        sys.exit(cmd_telegram_test(args))
    elif args.command == "replay":
        sys.exit(cmd_replay(args))
    elif args.command == "run":
        sys.exit(cmd_run(args))


if __name__ == "__main__":
    main()
