"""Real-time per-camera tracking pipeline orchestrating Stages 2, 3, 4 & 5."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np

from sentineltrack.clock import Clock
from sentineltrack.config import CameraConfig, SentinelSettings
from sentineltrack.storage.repositories import AssetRepository
from sentineltrack.tracking.asset_tracker import AssetStateManager, AssetTransition
from sentineltrack.tracking.bytetrack import ByteTracker, Track, bbox_iou_matrix
from sentineltrack.tracking.person_id import PersonIdentityManager, PersonIdentityState
from sentineltrack.vision.detector import ObjectDetector
from sentineltrack.vision.pose import PersonPose, PoseEstimator, should_run_pose

if TYPE_CHECKING:
    from sentineltrack.alerts.incident_manager import IncidentManager
    from sentineltrack.correlation.episodes import TrailAndEpisodeCoordinator
    from sentineltrack.correlation.threat_scorer import ThreatAssessment
    from sentineltrack.evidence.builder import EvidencePackBuilder
    from sentineltrack.ingest.ring_buffer import FrameRingBuffer, RingBufferFrame
    from sentineltrack.interaction.hoi import HOIDetector, HOIEvent
    from sentineltrack.interaction.loitering import LoiteringAndYawTracker


@dataclass(frozen=True)
class FrameTelemetry:
    """Per-frame tracking, HOI, threat-scoring, and stage latency telemetry."""

    camera_id: str
    frame_idx: int
    ts: float
    person_tracks: list[Track]
    object_tracks: list[Track]
    identities: dict[int, PersonIdentityState]
    poses_by_track: dict[int, PersonPose]
    transitions: list[AssetTransition]
    pose_ran: bool
    detect_ms: float
    pose_ms: float
    track_ms: float
    total_ms: float
    hoi_events: list[HOIEvent] = field(default_factory=list)
    assessments: dict[str, ThreatAssessment] = field(default_factory=dict)


class CameraTrackingPipeline:
    """Runs YOLO11n + ByteTrack + Pose + async Re-ID + AssetFSM + HOI + Threat Scorer."""

    def __init__(
        self,
        *,
        camera_id: str,
        detector: ObjectDetector,
        pose_estimator: PoseEstimator,
        person_id_manager: PersonIdentityManager,
        asset_manager: AssetStateManager,
        settings: SentinelSettings,
        clock: Clock,
        hoi_detector: HOIDetector | None = None,
        loiter_tracker: LoiteringAndYawTracker | None = None,
        episode_coordinator: TrailAndEpisodeCoordinator | None = None,
        asset_repo: AssetRepository | None = None,
        incident_manager: IncidentManager | None = None,
        evidence_builder: EvidencePackBuilder | None = None,
        ring_buffer: FrameRingBuffer | None = None,
    ) -> None:
        self.camera_id = camera_id
        self.detector = detector
        self.pose_estimator = pose_estimator
        self.person_id_manager = person_id_manager
        self.asset_manager = asset_manager
        self.settings = settings
        self.clock = clock
        self.hoi_detector = hoi_detector
        self.loiter_tracker = loiter_tracker
        self.episode_coordinator = episode_coordinator
        self.asset_repo = asset_repo
        self.incident_manager = incident_manager
        self.evidence_builder = evidence_builder
        self.ring_buffer = ring_buffer

        self.camera_cfg: CameraConfig | None = next(
            (c for c in settings.cameras if c.id == camera_id), None
        )

        self.person_tracker = ByteTracker(
            high_conf_thresh=settings.pipeline.detector_conf_threshold,
            low_conf_thresh=settings.pipeline.detector_low_conf_threshold,
            class_aware=True,
        )
        self.object_tracker = ByteTracker(
            high_conf_thresh=settings.pipeline.detector_conf_threshold,
            low_conf_thresh=settings.pipeline.detector_low_conf_threshold,
            class_aware=True,
        )

    def _match_poses_to_persons(
        self,
        person_tracks: list[Track],
        poses: list[PersonPose],
    ) -> dict[int, PersonPose]:
        if not person_tracks or not poses:
            return {}
        t_boxes = np.array([t.bbox_xyxy for t in person_tracks], dtype=np.float32)
        p_boxes = np.array([p.bbox_xyxy for p in poses], dtype=np.float32)
        ious = bbox_iou_matrix(t_boxes, p_boxes)
        matched: dict[int, PersonPose] = {}
        for ti, trk in enumerate(person_tracks):
            best_pi = int(np.argmax(ious[ti]))
            if float(ious[ti, best_pi]) >= 0.25:
                matched[trk.track_id] = poses[best_pi]
        return matched

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_idx: int,
        ts: float | None = None,
    ) -> FrameTelemetry:
        """Execute Stages 2..5 (Detect, Track, ID, HOI, Threat Score) on one frame."""
        t_start = time.perf_counter()
        active_ts = self.clock.now_ts() if ts is None else ts

        t_det0 = time.perf_counter()
        detections = self.detector.detect(frame_bgr)
        detect_ms = (time.perf_counter() - t_det0) * 1000.0

        t_trk0 = time.perf_counter()
        person_dets = [d for d in detections if d.class_name == "person"]
        object_dets = [d for d in detections if d.class_name != "person"]
        person_tracks = self.person_tracker.update(person_dets, frame_idx)
        object_tracks = self.object_tracker.update(object_dets, frame_idx)

        asset_boxes = [t.bbox_xyxy for t in object_tracks]
        for asset in self.asset_manager.get_states().values():
            if asset.home_camera_id == self.camera_id:
                asset_boxes.append(asset.home_bbox)

        pose_ran = should_run_pose(
            frame_idx=frame_idx,
            person_boxes=[t.bbox_xyxy for t in person_tracks],
            asset_and_zone_boxes=asset_boxes,
            proximity_ratio=self.settings.pipeline.pose_proximity_ratio,
        )
        track_ms = (time.perf_counter() - t_trk0) * 1000.0

        pose_ms = 0.0
        poses_by_track: dict[int, PersonPose] = {}
        if pose_ran:
            t_pose0 = time.perf_counter()
            poses = self.pose_estimator.estimate(frame_bgr)
            poses_by_track = self._match_poses_to_persons(person_tracks, poses)
            pose_ms = (time.perf_counter() - t_pose0) * 1000.0

        t_post0 = time.perf_counter()
        identities = self.person_id_manager.process_tracks(
            frame_bgr, person_tracks, frame_idx=frame_idx, ts=active_ts
        )
        transitions = self.asset_manager.update(
            camera_id=self.camera_id,
            frame_bgr=frame_bgr,
            object_tracks=object_tracks,
            person_tracks=person_tracks,
            poses_by_track=poses_by_track,
            identities=identities,
            frame_idx=frame_idx,
            ts=active_ts,
        )

        hoi_events: list[HOIEvent] = []
        assessments: dict[str, ThreatAssessment] = {}
        assets_map = self.asset_manager.get_states()
        at_iso = self.clock.iso_now()

        if self.hoi_detector is not None:
            exit_polys = self.camera_cfg.exit_polygons if self.camera_cfg else []
            restricted_polys = self.camera_cfg.restricted_zones if self.camera_cfg else []
            hoi_events = self.hoi_detector.update(
                camera_id=self.camera_id,
                assets=assets_map,
                person_tracks=person_tracks,
                object_tracks=object_tracks,
                poses_by_track=poses_by_track,
                identities=identities,
                exit_polygons=exit_polys,
                restricted_zones=restricted_polys,
                ts=active_ts,
                occurred_at=at_iso,
            )

        loiter_signals = {}
        if self.loiter_tracker is not None:
            auth_lookup: dict[tuple[int, str], bool] = {}
            if self.asset_repo is not None:
                for p_trk in person_tracks:
                    ident = identities.get(p_trk.track_id)
                    pid = ident.person_id if ident else None
                    for aid in assets_map:
                        auth_lookup[(p_trk.track_id, aid)] = self.asset_repo.is_authorized(
                            pid, aid, at_iso=at_iso
                        ).authorized
            loiter_signals = self.loiter_tracker.update(
                person_tracks=person_tracks,
                poses_by_track=poses_by_track,
                identities=identities,
                assets=assets_map,
                authorized_lookup=auth_lookup,
                ts=active_ts,
            )

        if self.episode_coordinator is not None:
            corr = self.episode_coordinator.process_step(
                camera_cfg=self.camera_cfg,
                camera_id=self.camera_id,
                assets=assets_map,
                transitions=transitions,
                hoi_events=hoi_events,
                loiter_signals=loiter_signals,
                person_tracks=person_tracks,
                identities=identities,
                ts=active_ts,
            )
            assessments = corr.assessments

        track_ms += (time.perf_counter() - t_post0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        latest_entry: RingBufferFrame | None = None
        if self.ring_buffer is not None:
            cur_latest = self.ring_buffer.latest()
            if cur_latest is not None and cur_latest.frame_idx == frame_idx:
                latest_entry = cur_latest
            else:
                latest_entry = self.ring_buffer.push(
                    frame_bgr, frame_idx=frame_idx, ts=active_ts
                )

        telemetry = FrameTelemetry(
            camera_id=self.camera_id,
            frame_idx=frame_idx,
            ts=active_ts,
            person_tracks=person_tracks,
            object_tracks=object_tracks,
            identities=identities,
            poses_by_track=poses_by_track,
            transitions=transitions,
            pose_ran=pose_ran,
            detect_ms=detect_ms,
            pose_ms=pose_ms,
            track_ms=track_ms,
            total_ms=total_ms,
            hoi_events=hoi_events,
            assessments=assessments,
        )

        if self.ring_buffer is not None:
            annotated = self.draw_overlays(frame_bgr, telemetry)
            self.ring_buffer.set_latest_annotated(
                annotated, frame_idx=frame_idx, ts=active_ts
            )

        if self.incident_manager is not None and self.episode_coordinator is not None:
            for aid, assessment in assessments.items():
                ep = self.episode_coordinator.get_episode(aid)
                if ep is not None:
                    self.incident_manager.handle_assessment(
                        assessment=assessment,
                        episode=ep,
                        camera_id=self.camera_id,
                        ts=active_ts,
                        trigger_frame_bgr=frame_bgr,
                        telemetry=telemetry,
                    )

        if self.evidence_builder is not None:
            self.evidence_builder.on_frame_step(
                camera_id=self.camera_id,
                entry=latest_entry,
                telemetry=telemetry,
                ts=active_ts,
            )

        return telemetry

    def draw_overlays(
        self,
        frame_bgr: np.ndarray,
        telemetry: FrameTelemetry,
    ) -> np.ndarray:
        """Render track boxes, person IDs, confidence scores, asset states, and threat scores."""
        canvas = frame_bgr.copy()
        for trk in telemetry.person_tracks:
            x1, y1, x2, y2 = [int(v) for v in trk.bbox_xyxy]
            ident = telemetry.identities.get(trk.track_id)
            label = (
                f"P{trk.track_id}: {ident.label} ({ident.confidence:.2f})"
                if ident is not None
                else f"P{trk.track_id}"
            )
            color = (0, 200, 80) if (ident and ident.person_id) else (0, 165, 255)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                canvas, label, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
            )

        for aid, asset in self.asset_manager.get_states().items():
            if asset.home_camera_id != self.camera_id and asset.last_camera_id != self.camera_id:
                continue
            hx1, hy1, hx2, hy2 = [int(v) for v in asset.home_bbox]
            cv2.rectangle(canvas, (hx1, hy1), (hx2, hy2), (180, 180, 180), 1)
            box = asset.last_bbox or asset.home_bbox
            x1, y1, x2, y2 = [int(v) for v in box]
            assess = telemetry.assessments.get(aid)
            score_suffix = (
                f" T:{assess.threat_score} {assess.severity}"
                if assess is not None and assess.threat_score > 0
                else ""
            )
            state_color = (0, 0, 230) if asset.state in {"missing", "concealed"} else (255, 190, 0)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), state_color, 2)
            cv2.putText(
                canvas,
                f"{aid} [{asset.state}]{score_suffix}",
                (x1, min(canvas.shape[0] - 8, y2 + 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                state_color,
                2,
            )
        return canvas
