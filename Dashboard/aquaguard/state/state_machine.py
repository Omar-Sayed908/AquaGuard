"""Rule-based temporal state machine for AquaGuard (Phase P5.4)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from aquaguard.config import StateMachineConfig
from aquaguard.types import EventRecord, EventType, TrackObservation, TrackState


@dataclass
class TrackStateContext:
    canonical_id: int
    state: TrackState = TrackState.NORMAL
    run_start_t: Optional[float] = None
    last_true_t: Optional[float] = None
    last_alarm_emitted_t: Optional[float] = None
    last_seen_t: float = 0.0
    last_bbox_xyxy: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


class TemporalStateMachine:
    """Pure-logic temporal state machine tracking person distress across frames."""

    def __init__(self, config: StateMachineConfig, video_name: str = "video") -> None:
        self.config = config
        self.video_name = video_name
        self.tracks: Dict[int, TrackStateContext] = {}

    def get_track_state(self, canonical_id: int) -> TrackState:
        ctx = self.tracks.get(canonical_id)
        return ctx.state if ctx else TrackState.NORMAL

    def inherit_relinked_track(
        self,
        canonical_id: int,
        state: TrackState,
        run_start_t: Optional[float],
        last_true_t: Optional[float],
    ) -> None:
        """Inherit temporal run context when a submerged track relinks."""
        ctx = self.tracks.setdefault(canonical_id, TrackStateContext(canonical_id=canonical_id))
        ctx.state = state
        ctx.run_start_t = run_start_t
        ctx.last_true_t = last_true_t

    def evaluate_evidence(
        self,
        age_s: float,
        net_travel: Optional[float],
        class_fraction: Optional[float],
    ) -> Tuple[bool, str]:
        """Compute e_t (boolean) and the specific reason based on fusion_mode."""
        # Minimum track age requirement: young tracks are always NORMAL
        if age_s < self.config.min_track_age_s:
            return False, "age_too_young"

        class_ev = (
            class_fraction is not None
            and class_fraction >= self.config.class_fraction_min
        )

        motion_ev = (
            net_travel is not None
            and net_travel <= self.config.motion_net_travel_max
            and age_s >= self.config.motion_window_s
        )

        mode = self.config.fusion_mode
        if mode == "class_only":
            is_true = class_ev
            reason = "class" if is_true else "none"
        elif mode == "motion_only":
            is_true = motion_ev
            reason = "motion" if is_true else "none"
        elif mode == "class_and_motion":
            is_true = class_ev and motion_ev
            reason = "class+motion" if is_true else "none"
        elif mode == "class_or_motion":
            is_true = class_ev or motion_ev
            if class_ev and motion_ev:
                reason = "class+motion"
            elif class_ev:
                reason = "class"
            elif motion_ev:
                reason = "motion"
            else:
                reason = "none"
        else:
            raise ValueError(f"Unknown fusion_mode: {mode}")

        return is_true, reason

    def update(
        self,
        current_time_s: float,
        frame_index: int,
        active_track_features: Dict[int, Dict[str, Optional[float]]],
        active_track_bboxes: Dict[int, Tuple[float, float, float, float]],
        config_hash: Optional[str] = None,
        model_sha256: Optional[str] = None,
    ) -> Tuple[Dict[int, TrackState], List[EventRecord]]:
        """Advance the state machine for the current frame.
        
        Returns:
            Tuple of (track_states_map, list_of_new_events)
        """
        events: List[EventRecord] = []
        states: Dict[int, TrackState] = {}

        # 1. Update tracks present in the current frame
        for cid, feats in active_track_features.items():
            bbox = active_track_bboxes.get(cid, (0.0, 0.0, 0.0, 0.0))
            ctx = self.tracks.setdefault(cid, TrackStateContext(canonical_id=cid))
            ctx.last_seen_t = current_time_s
            ctx.last_bbox_xyxy = bbox

            age_s = feats.get("age_s") or 0.0
            net_travel = feats.get("net_travel")
            class_fraction = feats.get("class_fraction")
            mean_conf = feats.get("mean_drowning_conf")

            e_t, reason = self.evaluate_evidence(age_s, net_travel, class_fraction)

            if e_t:
                # Evidence is TRUE in this frame
                if ctx.run_start_t is None or (
                    ctx.last_true_t is not None
                    and (current_time_s - ctx.last_true_t) > self.config.gap_tolerance_s
                ):
                    ctx.run_start_t = current_time_s

                ctx.last_true_t = current_time_s

                if ctx.state == TrackState.NORMAL:
                    ctx.state = TrackState.SUSPICIOUS
                    events.append(
                        EventRecord(
                            type=EventType.SUSPICIOUS_STARTED,
                            video=self.video_name,
                            frame_index=frame_index,
                            video_time_s=current_time_s,
                            track_id=cid,
                            canonical_track_id=cid,
                            reason=reason,
                            confidence=mean_conf,
                            class_fraction=class_fraction,
                            net_travel=net_travel,
                            bbox_xyxy=bbox,
                            config_hash=config_hash,
                            model_sha256=model_sha256,
                        )
                    )

                # Check if SUSPICIOUS has persisted for at least alarm_hold_s
                if (
                    ctx.state == TrackState.SUSPICIOUS
                    and ctx.run_start_t is not None
                    and (ctx.last_true_t - ctx.run_start_t) >= self.config.alarm_hold_s
                ):
                    ctx.state = TrackState.ALARM

                    # Check cooldown
                    can_emit_alarm = True
                    if ctx.last_alarm_emitted_t is not None:
                        if (current_time_s - ctx.last_alarm_emitted_t) < self.config.cooldown_s:
                            can_emit_alarm = False

                    if can_emit_alarm:
                        ctx.last_alarm_emitted_t = current_time_s
                        events.append(
                            EventRecord(
                                type=EventType.ALARM,
                                video=self.video_name,
                                frame_index=frame_index,
                                video_time_s=current_time_s,
                                track_id=cid,
                                canonical_track_id=cid,
                                reason=reason,
                                confidence=mean_conf,
                                class_fraction=class_fraction,
                                net_travel=net_travel,
                                bbox_xyxy=bbox,
                                config_hash=config_hash,
                                model_sha256=model_sha256,
                            )
                        )

            else:
                # Evidence is FALSE in this frame
                if (
                    ctx.last_true_t is not None
                    and (current_time_s - ctx.last_true_t) > self.config.clear_hold_s
                ):
                    old_state = ctx.state
                    ctx.state = TrackState.NORMAL
                    ctx.run_start_t = None
                    ctx.last_true_t = None

                    if old_state in (TrackState.SUSPICIOUS, TrackState.ALARM):
                        events.append(
                            EventRecord(
                                type=EventType.CLEARED,
                                video=self.video_name,
                                frame_index=frame_index,
                                video_time_s=current_time_s,
                                track_id=cid,
                                canonical_track_id=cid,
                                reason="evidence_cleared",
                                confidence=mean_conf,
                                class_fraction=class_fraction,
                                net_travel=net_travel,
                                bbox_xyxy=bbox,
                                config_hash=config_hash,
                                model_sha256=model_sha256,
                            )
                        )

            states[cid] = ctx.state

        return states, events

    def reset(self) -> None:
        self.tracks.clear()
