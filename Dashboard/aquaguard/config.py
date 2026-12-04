"""AquaGuard Configuration Loader, Validator, and Hasher."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class RelinkConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    timeout_s: float = Field(default=3.0, gt=0.0)
    radius_bodies: float = Field(default=1.5, gt=0.0)


class LostWhileSuspiciousConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    lost_timeout_s: float = Field(default=2.0, gt=0.0)


class DetectorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["ultralytics", "scripted"] = "ultralytics"
    weights: str = "weights/best.pt"
    imgsz: int = Field(default=640, gt=0)
    conf: float = Field(default=0.25, ge=0.0, le=1.0)
    device: str = "auto"
    tracker: str = "bytetrack.yaml"
    vid_stride: int = Field(default=1, ge=1)


class StateMachineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fusion_mode: Literal["class_only", "motion_only", "class_and_motion", "class_or_motion"] = "class_only"
    class_conf_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    class_window_s: float = Field(default=2.0, gt=0.0)
    class_fraction_min: float = Field(default=0.6, ge=0.0, le=1.0)
    motion_window_s: float = Field(default=3.0, gt=0.0)
    motion_net_travel_max: float = Field(default=0.5, ge=0.0)
    min_window_coverage: float = Field(default=0.7, gt=0.0, le=1.0)
    min_track_age_s: float = Field(default=1.0, ge=0.0)
    alarm_hold_s: float = Field(default=3.0, gt=0.0)
    gap_tolerance_s: float = Field(default=0.5, ge=0.0)
    clear_hold_s: float = Field(default=2.0, gt=0.0)
    cooldown_s: float = Field(default=30.0, ge=0.0)
    relink: RelinkConfig = Field(default_factory=RelinkConfig)
    lost_while_suspicious: LostWhileSuspiciousConfig = Field(default_factory=LostWhileSuspiciousConfig)


class OutputConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dir: str = "outputs"
    save_annotated_video: bool = True
    save_snapshots: bool = True
    display_every_n: int = Field(default=3, ge=1)


class ApiConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_url: str = "http://127.0.0.1:8000"
    camera_name: str = "demo-camera"


class TelegramAlertsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    dry_run: bool = False
    timeout_s: float = Field(default=10.0, gt=0.0)
    retries: int = Field(default=2, ge=0)
    queue_size: int = Field(default=20, ge=1)


class AlertsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    telegram: TelegramAlertsConfig = Field(default_factory=TelegramAlertsConfig)


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    state_machine: StateMachineConfig = Field(default_factory=StateMachineConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    alerts: AlertsConfig = Field(default_factory=AlertsConfig)

    def compute_hash(self) -> str:
        """Produce a stable SHA-256 hash of the canonical configuration."""
        canonical_json = json.dumps(self.model_dump(), sort_keys=True, indent=None)
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()[:16]


def load_config(path: Union[str, Path]) -> AppConfig:
    """Load, validate, and return AppConfig from a YAML file."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw_dict = yaml.safe_load(f)

    if not isinstance(raw_dict, dict):
        raise ValueError(f"Configuration file {config_path} must define a YAML dictionary mapping")

    return AppConfig.model_validate(raw_dict)
