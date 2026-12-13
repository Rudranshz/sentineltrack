"""Pydantic schemas for SentinelTrack Phase 1 REST API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AssetRegisterResponse(BaseModel):
    id: str
    name: str
    category: str
    value: float
    high_value: bool
    owner_id: str | None
    home_camera_id: str
    home_polygon: list[list[float]]
    current_state: str
    photo_count: int
    baseline_snapshot_saved: bool
    embedder_backend: str


class AssetSummary(BaseModel):
    id: str
    name: str
    category: str
    value: float
    high_value: bool
    owner_id: str | None
    home_camera_id: str
    home_polygon: list[list[float]]
    current_state: str
    last_camera_id: str | None
    last_position: Any = None
    last_seen_at: str | None
    has_visual_signature: bool
    has_home_crop_embedding: bool


class PersonEnrollResponse(BaseModel):
    person_id: str
    name: str
    role: str
    department: str
    consent_given: bool
    consent_version: str
    embedding_count: int
    embedding_dim: int
    has_vault_photo: bool
    face_scores: list[float]
    face_embedder_backend: str


class PersonSummary(BaseModel):
    id: str
    org_employee_id: str | None
    name: str
    role: str
    department: str
    consent_given: bool
    consent_version: str
    consented_at: str
    has_vault_photo: bool
    embedding_count: int


class PersonDeleteResponse(BaseModel):
    person_id: str
    deleted_at: str
    vault_photo_shredded: bool
    memory_evictions: dict[str, int]


class CheckoutCreateRequest(BaseModel):
    asset_id: str = Field(..., min_length=1)
    borrower_id: str = Field(..., min_length=1)
    due_at: str = Field(..., min_length=1)
    approved_by: str = Field(..., min_length=1)
    start_at: str | None = None


class CheckoutResponse(BaseModel):
    id: str
    asset_id: str
    borrower_id: str
    start_at: str
    due_at: str
    returned_at: str | None
    approved_by: str


class AuditLogEntry(BaseModel):
    id: str
    action: str
    actor: str
    target_type: str
    target_id: str
    metadata: dict[str, Any]
    created_at: str


class HolderInfo(BaseModel):
    person_id: str | None = None
    label: str | None = None
    confidence: float | None = None


class ThreatReasonSchema(BaseModel):
    signal: str
    points: int
    label: str


class ThreatSummarySchema(BaseModel):
    threat_score: int
    severity: str
    is_verified_checkout: bool
    reasons: list[ThreatReasonSchema]
    assessed_at: str


class AssetLocationResponse(BaseModel):
    asset_id: str
    name: str
    category: str
    high_value: bool
    current_state: str
    home_camera_id: str
    home_polygon: list[list[float]]
    last_camera_id: str | None
    last_position: Any = None
    last_seen_at: str | None
    current_holder: HolderInfo | None = None
    latest_threat: ThreatSummarySchema | None = None


class AssetHistoryEvent(BaseModel):
    id: str
    event_type: str
    camera_id: str
    position_bbox: list[float] | None = None
    person_id: str | None = None
    person_label: str | None = None
    identity_confidence: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    occurred_at: str


class AssetHistoryResponse(BaseModel):
    asset_id: str
    name: str
    initial_position: dict[str, Any]
    current_position: dict[str, Any]
    handover_chain: list[dict[str, Any]]
    trail: list[AssetHistoryEvent]


class EvidenceFileSchema(BaseModel):
    id: str
    incident_id: str
    file_type: str
    file_path: str
    sha256_hash: str
    expires_at: str


class IncidentSummarySchema(BaseModel):
    id: str
    episode_key: str
    asset_id: str
    camera_id: str
    primary_person_id: str | None = None
    primary_person_label: str | None = None
    severity: str
    threat_score: int
    top_reasons: list[ThreatReasonSchema]
    handover_chain: list[dict[str, Any]]
    review_status: str
    reviewed_by: str | None = None
    reviewed_at: str | None = None
    alert_latency_ms: float | None = None
    evidence_dir: str | None = None
    report_pdf_path: str | None = None
    created_at: str
    updated_at: str | None = None


class IncidentListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[IncidentSummarySchema]


class IncidentDetailResponse(IncidentSummarySchema):
    identity_card: dict[str, Any] | None = None
    evidence_files: list[EvidenceFileSchema] = Field(default_factory=list)
    report_html_url: str
    report_pdf_url: str
    clip_url: str | None = None
    artifacts: list[dict[str, str]] = Field(default_factory=list)


class IncidentReviewRequest(BaseModel):
    review_status: str = Field(..., pattern="^(TRUE_ALARM|FALSE_ALARM|PENDING)$")
    reviewed_by: str = Field(default="analyst", min_length=1)


class EvidenceVerifyItem(BaseModel):
    file_type: str
    file_path: str
    expected_sha256: str
    actual_sha256: str | None
    status: str  # VALID | TAMPERED | MISSING


class IncidentVerifyResponse(BaseModel):
    incident_id: str
    verified: bool
    checked_count: int
    valid_count: int
    tampered_files: list[str]
    missing_files: list[str]
    manifest_valid: bool
    details: list[EvidenceVerifyItem]


class CameraSummarySchema(BaseModel):
    id: str
    name: str
    fps: int
    floorplan_size: list[int]
    exit_polygons: list[dict[str, Any]] = Field(default_factory=list)
    buffered_frames: int = 0


class RetentionSweepResponse(BaseModel):
    swept_at: str
    ephemeral_body_purged: int
    ephemeral_unknown_tracks_purged: int
    routine_events_purged: int
    evidence_files_purged: int
    evidence_dirs_cleaned: int


class PrivacyStatusResponse(BaseModel):
    consent_required: bool
    external_lookup_enabled: bool
    vault_encryption: str
    retention_policy: dict[str, Any]
    counts: dict[str, int]
    retention_worker: dict[str, Any]


class AlertFeedSchema(BaseModel):
    incident_id: str | None
    asset_id: str
    camera_id: str
    severity: str
    threat_score: int
    sound_alarm: bool
    reasons: list[dict[str, Any]]
    occurred_at: str
    email_target: str | None = None
    alert_latency_ms: float | None = None
