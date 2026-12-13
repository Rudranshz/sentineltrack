"""Configuration loading for SentinelTrack (YAML defaults + environment overrides)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class AppConfig(BaseModel):
    """Application runtime, storage, and SMTP configuration."""

    host: str = "127.0.0.1"
    port: int = 8001
    data_dir: Path = Path("data")
    log_dir: Path = Path("logs")
    db_path: Path = Path("data/sentineltrack.db")
    vault_dir: Path = Path("data/vault")
    baselines_dir: Path = Path("data/baselines")
    evidence_dir: Path = Path("data/evidence")
    mock_smtp_dir: Path = Path("logs/mock_smtp")
    webhook_log_dir: Path = Path("logs/webhooks")
    mailhog_enabled: bool = False
    smtp_host: str = "127.0.0.1"
    smtp_port: int = 1025
    smtp_from: str = "sentineltrack@localhost"
    alert_recipients: list[str] = Field(default_factory=lambda: ["security-team@localhost"])
    webhook_urls: list[str] = Field(default_factory=list)
    demo_autostart: bool = False
    demo_video_path: Path = Path("demo/sample_office_clip.mp4")
    dashboard_dir: Path = Path("dashboard")


class PipelineConfig(BaseModel):
    """Inference, buffering, and evaluation execution settings."""

    target_fps_cpu: int = 12
    target_fps_gpu: int = 30
    ring_buffer_seconds: int = 12
    evidence_pre_seconds: float = 10.0
    evidence_post_seconds: float = 10.0
    async_embedding_queue_size: int = 16
    sync_embeddings: bool = False
    accelerated: bool = False
    detector_model: str = "yolo11n"
    pose_model: str = "yolo11n-pose"
    image_embedder_backend: str = "mobileclip_s0"
    models_dir: Path = Path("models")
    require_real_models: bool = True
    detector_input_size: int = 480
    pose_input_size: int = 320
    detector_conf_threshold: float = 0.35
    detector_low_conf_threshold: float = 0.15
    pose_conf_threshold: float = 0.35
    pose_proximity_ratio: float = 1.5
    onnx_intra_threads: int = 4
    embedder_intra_threads: int = 1
    embedding_dim: int = 512


class ThresholdsConfig(BaseModel):
    """Tracking, Re-ID, and alert timing thresholds."""

    missing_timeout_s: float = 30.0
    out_of_place_warning_s: float = 300.0
    loitering_s: float = 20.0
    incident_cooldown_s: float = 120.0
    face_match_threshold: float = 0.48
    face_margin_delta: float = 0.06
    body_reid_threshold: float = 0.72
    body_decay_tau_s: float = 1800.0
    body_confidence_floor: float = 0.45
    asset_match_threshold: float = 0.62
    zone_occupancy_threshold: float = 0.82


class RetentionConfig(BaseModel):
    """Privacy data retention windows."""

    ephemeral_session_hours: int = 4
    routine_events_days: int = 30
    evidence_days: int = 90
    sweep_interval_s: float = 300.0


class ThreatWeightsConfig(BaseModel):
    """Explainable 0-100 threat score weights and policy rules."""

    weights: dict[str, int] = Field(
        default_factory=lambda: {
            "CONCEALMENT": 35,
            "EXIT_TRAJECTORY": 25,
            "UNKNOWN_PERSON": 25,
            "NOT_AUTHORISED": 20,
            "ROLE_OR_TIME_RULE": 15,
            "LOITERING_HEAD_SCAN": 10,
            "HIGH_VALUE_ASSET": 10,
        }
    )
    missing_floor: int = 75
    severity_thresholds: dict[str, int] = Field(
        default_factory=lambda: {"warning_min": 40, "critical_min": 71}
    )
    after_hours: dict[str, int] = Field(default_factory=lambda: {"start_hour": 21, "end_hour": 6})
    restricted_roles_for_high_value: list[str] = Field(
        default_factory=lambda: ["visitor", "contractor"]
    )


class ExitPolygonConfig(BaseModel):
    """Named exit or restricted zone polygon on a camera frame."""

    name: str
    points: list[list[int]]


class AdjacentCameraConfig(BaseModel):
    """Directed edge in the camera topology map for cross-camera handoff."""

    target_camera_id: str
    min_transit_s: float = 1.0
    max_transit_s: float = 15.0


class CameraConfig(BaseModel):
    """Single camera stream and spatial metadata configuration."""

    id: str
    name: str
    source: str
    fps: int = 12
    floorplan_size: list[int] = Field(default_factory=lambda: [1280, 720])
    exit_polygons: list[ExitPolygonConfig] = Field(default_factory=list)
    restricted_zones: list[ExitPolygonConfig] = Field(default_factory=list)
    adjacent_cameras: list[AdjacentCameraConfig] = Field(default_factory=list)


class SentinelSettings(BaseModel):
    """Root application settings bundle."""

    app: AppConfig = Field(default_factory=AppConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)
    retention: RetentionConfig = Field(default_factory=RetentionConfig)
    threat: ThreatWeightsConfig = Field(default_factory=ThreatWeightsConfig)
    cameras: list[CameraConfig] = Field(default_factory=list)
    vault_key_b64: str | None = None

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for path in (
            self.app.data_dir,
            self.app.log_dir,
            self.app.db_path.parent,
            self.app.vault_dir,
            self.app.baselines_dir,
            self.app.evidence_dir,
            self.app.mock_smtp_dir,
            self.app.webhook_log_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    return loaded if isinstance(loaded, dict) else {}


def _parse_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return None


def load_settings(
    config_dir: Path | str | None = None,
    *,
    data_dir_override: Path | str | None = None,
    models_dir_override: Path | str | None = None,
    require_real_models: bool | None = None,
    sync_embeddings: bool | None = None,
    accelerated: bool | None = None,
) -> SentinelSettings:
    """Load YAML configs and apply environment variable overrides."""
    resolved_cfg_dir = Path(
        config_dir if config_dir is not None else (os.getenv("SENTINEL_CONFIG_DIR") or "configs")
    )
    sys_raw = _read_yaml(resolved_cfg_dir / "system.yaml")
    threat_raw = _read_yaml(resolved_cfg_dir / "threat_weights.yaml")
    cam_raw = _read_yaml(resolved_cfg_dir / "cameras.yaml")

    app_cfg = AppConfig(**sys_raw.get("app", {}))
    pipeline_cfg = PipelineConfig(**sys_raw.get("pipeline", {}))
    thresholds_cfg = ThresholdsConfig(**sys_raw.get("thresholds", {}))
    retention_cfg = RetentionConfig(**sys_raw.get("retention", {}))
    threat_cfg = ThreatWeightsConfig(**threat_raw)
    cameras_cfg = [CameraConfig(**c) for c in cam_raw.get("cameras", [])]

    # Environment overrides
    if host := os.getenv("SENTINEL_HOST"):
        app_cfg.host = host
    if port := os.getenv("SENTINEL_PORT"):
        app_cfg.port = int(port)
    if env_data_dir := (data_dir_override or os.getenv("SENTINEL_DATA_DIR")):
        base_data = Path(env_data_dir)
        app_cfg.data_dir = base_data
        app_cfg.db_path = base_data / "sentineltrack.db"
        app_cfg.vault_dir = base_data / "vault"
        app_cfg.baselines_dir = base_data / "baselines"
        app_cfg.evidence_dir = base_data / "evidence"
    if env_log_dir := os.getenv("SENTINEL_LOG_DIR"):
        base_log = Path(env_log_dir)
        app_cfg.log_dir = base_log
        app_cfg.mock_smtp_dir = base_log / "mock_smtp"
        app_cfg.webhook_log_dir = base_log / "webhooks"
    if env_db := os.getenv("SENTINEL_DB_PATH"):
        app_cfg.db_path = Path(env_db)
    if (mailhog := _parse_bool(os.getenv("MAILHOG_ENABLED"))) is not None:
        app_cfg.mailhog_enabled = mailhog
    if smtp_host := (os.getenv("SENTINEL_SMTP_HOST") or os.getenv("SMTP_HOST")):
        app_cfg.smtp_host = smtp_host
    if smtp_port := (os.getenv("SENTINEL_SMTP_PORT") or os.getenv("SMTP_PORT")):
        app_cfg.smtp_port = int(smtp_port)
    if (
        demo := _parse_bool(
            os.getenv("DEMO_AUTOSTART") or os.getenv("SENTINEL_DEMO_AUTOSTART")
        )
    ) is not None:
        app_cfg.demo_autostart = demo
    if env_demo_vid := os.getenv("SENTINEL_DEMO_VIDEO"):
        app_cfg.demo_video_path = Path(env_demo_vid)
    if env_dash := os.getenv("SENTINEL_DASHBOARD_DIR"):
        app_cfg.dashboard_dir = Path(env_dash)

    if env_models := (models_dir_override or os.getenv("SENTINEL_MODELS_DIR")):
        pipeline_cfg.models_dir = Path(env_models)
    if require_real_models is not None:
        pipeline_cfg.require_real_models = require_real_models
    elif (env_real := _parse_bool(os.getenv("SENTINEL_REQUIRE_REAL_MODELS"))) is not None:
        pipeline_cfg.require_real_models = env_real

    if sync_embeddings is not None:
        pipeline_cfg.sync_embeddings = sync_embeddings
    elif (env_sync := _parse_bool(os.getenv("SENTINEL_SYNC_EMBEDDINGS"))) is not None:
        pipeline_cfg.sync_embeddings = env_sync

    if accelerated is not None:
        pipeline_cfg.accelerated = accelerated
    elif (env_accel := _parse_bool(os.getenv("SENTINEL_ACCELERATED"))) is not None:
        pipeline_cfg.accelerated = env_accel

    return SentinelSettings(
        app=app_cfg,
        pipeline=pipeline_cfg,
        thresholds=thresholds_cfg,
        retention=retention_cfg,
        threat=threat_cfg,
        cameras=cameras_cfg,
        vault_key_b64=os.getenv("SENTINEL_VAULT_KEY") or None,
    )
