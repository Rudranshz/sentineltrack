"""Pydantic ground-truth schema for SentinelTrack evaluation clips and face fairness slices."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ScenarioType = Literal[
    "normal",
    "bag_concealment",
    "carry_out_handover",
    "loitering",
    "checkout_valid",
    "checkout_wrong_borrower",
]


class AssetBoxGT(BaseModel):
    asset_id: str
    category: str
    bbox_xyxy: tuple[float, float, float, float]


class PersonBoxGT(BaseModel):
    gt_track_id: int
    person_key: str | None = None
    bbox_xyxy: tuple[float, float, float, float]
    left_wrist: tuple[float, float] | None = None
    right_wrist: tuple[float, float] | None = None
    face_box_xyxy: tuple[float, float, float, float] | None = None
    face_visible: bool = True
    slice_tags: list[str] = Field(default_factory=list)


class BagBoxGT(BaseModel):
    gt_track_id: int
    category: str = "backpack"
    bbox_xyxy: tuple[float, float, float, float]


class FrameGT(BaseModel):
    frame_idx: int
    asset_boxes: list[AssetBoxGT] = Field(default_factory=list)
    person_boxes: list[PersonBoxGT] = Field(default_factory=list)
    bag_boxes: list[BagBoxGT] = Field(default_factory=list)
    observed_asset_boxes: list[AssetBoxGT] | None = None
    observed_person_boxes: list[PersonBoxGT] | None = None
    observed_bag_boxes: list[BagBoxGT] | None = None
    # When false on synthetic fixture frames, simulates missed pose estimation or low light
    pose_available: bool = True


class HoiEventGT(BaseModel):
    event_type: Literal[
        "PICKED_UP",
        "PUT_DOWN",
        "PLACED_IN_BAG",
        "HANDED_OVER",
        "CARRIED_OUT_OF_ZONE",
    ]
    asset_id: str
    ts_s: float
    actor_person_key: str | None = None


class EnrolledPersonGT(BaseModel):
    person_key: str
    name: str
    role: str = "employee"
    department: str = "Engineering"
    photo_paths: list[str] = Field(default_factory=list)
    authorized_asset_ids: list[str] = Field(default_factory=list)
    subgroup: str = "light_tone"


class AssetGT(BaseModel):
    asset_id: str
    name: str
    category: str = "laptop"
    value: float = 1500.0
    high_value: bool = True
    owner_key: str | None = None
    home_camera_id: str = "cam-01"
    home_polygon: list[list[float]]
    photo_path: str
    baseline_frame_path: str | None = None


class CheckoutGT(BaseModel):
    asset_id: str
    borrower_key: str
    start_offset_s: float = -60.0
    due_offset_s: float = 3600.0


class FaceSliceSampleGT(BaseModel):
    sample_id: str
    image_path: str
    person_key: str | None = None  # None = impostor / unregistered
    is_impostor: bool = False
    is_lookalike_pair: bool = False
    lighting: str = "normal"  # normal | dim | backlit
    angle_occlusion: str = "frontal"  # frontal | profile | glasses | mask
    subgroup: str = "unspecified"  # demographic / skin-tone / eyewear subgroup label


class EvalClipGT(BaseModel):
    clip_id: str
    scenario: ScenarioType
    camera_id: str = "cam-01"
    video_path: str
    fps: float = 12.0
    num_frames: int
    duration_s: float
    is_theft_episode: bool
    expected_min_severity: Literal["INFO", "WARNING", "CRITICAL"]
    source_type: Literal["webcam_real", "synthetic_fixture"] = "webcam_real"
    synthetic_fixture: bool = False
    active_checkout: CheckoutGT | None = None
    frames: list[FrameGT] = Field(default_factory=list)
    hoi_events: list[HoiEventGT] = Field(default_factory=list)


class EvalDatasetManifest(BaseModel):
    version: str = "1.0"
    description: str = "SentinelTrack labeled evaluation & stratified face fairness manifest"
    enrolled_persons: list[EnrolledPersonGT] = Field(default_factory=list)
    assets: list[AssetGT] = Field(default_factory=list)
    clips: list[EvalClipGT] = Field(default_factory=list)
    face_slices: list[FaceSliceSampleGT] = Field(default_factory=list)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> EvalDatasetManifest:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
