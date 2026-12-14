"""FastAPI application factory and native CLI entrypoint for SentinelTrack."""

from __future__ import annotations

import argparse
import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from sentineltrack import __version__
from sentineltrack.alerts.incident_manager import IncidentManager
from sentineltrack.alerts.mock_smtp import MockSmtpDispatcher
from sentineltrack.alerts.webhook import WebhookDispatcher
from sentineltrack.api.routes import router as api_router
from sentineltrack.clock import Clock, create_clock
from sentineltrack.config import CameraConfig, SentinelSettings, load_settings
from sentineltrack.correlation.episodes import TrailAndEpisodeCoordinator
from sentineltrack.correlation.query import StructuredQueryService
from sentineltrack.correlation.threat_scorer import ExplainableThreatScorer
from sentineltrack.demo import seed_demo_environment
from sentineltrack.evidence.builder import EvidencePackBuilder
from sentineltrack.ingest.camera import CameraIngestWorker, OpenCVCameraSource
from sentineltrack.ingest.ring_buffer import FrameRingBuffer, RingBufferFrame
from sentineltrack.interaction.hoi import HOIDetector
from sentineltrack.interaction.loitering import LoiteringAndYawTracker
from sentineltrack.privacy.retention import RetentionPurgeWorker
from sentineltrack.privacy.service import PrivacyService
from sentineltrack.privacy.vault import PhotoVault
from sentineltrack.storage.db import DatabaseManager
from sentineltrack.storage.repositories import (
    AssetRepository,
    AuditRepository,
    EventRepository,
    IncidentRepository,
    PersonRepository,
)
from sentineltrack.storage.vector_index import (
    ErasureCoordinator,
    SessionBodyGallery,
    VectorIndex,
)
from sentineltrack.tracking.asset_tracker import AssetStateManager
from sentineltrack.tracking.person_id import PersonIdentityManager
from sentineltrack.tracking.pipeline import CameraTrackingPipeline
from sentineltrack.vision.async_worker import EmbeddingExecutor
from sentineltrack.vision.detector import ObjectDetector, create_object_detector
from sentineltrack.vision.embedders import (
    create_body_embedder,
    create_face_embedder,
    create_image_embedder,
)
from sentineltrack.vision.interfaces import (
    BodyReIDEmbedder,
    FaceEmbedder,
    ImageEmbedder,
)
from sentineltrack.vision.pose import PoseEstimator, create_pose_estimator

logger = logging.getLogger(__name__)


@dataclass
class AppRuntime:
    """Shared in-process services for the single-process SentinelTrack runtime."""

    settings: SentinelSettings
    clock: Clock
    db: DatabaseManager
    face_index: VectorIndex
    asset_index: VectorIndex
    body_gallery: SessionBodyGallery
    erasure_coordinator: ErasureCoordinator
    person_repo: PersonRepository
    asset_repo: AssetRepository
    event_repo: EventRepository
    incident_repo: IncidentRepository
    audit_repo: AuditRepository
    vault: PhotoVault
    privacy_service: PrivacyService
    smtp_dispatcher: MockSmtpDispatcher
    webhook_dispatcher: WebhookDispatcher
    evidence_builder: EvidencePackBuilder
    incident_manager: IncidentManager
    image_embedder: ImageEmbedder
    face_embedder: FaceEmbedder
    body_embedder: BodyReIDEmbedder
    detector: ObjectDetector
    pose_estimator: PoseEstimator
    embedding_executor: EmbeddingExecutor
    person_id_manager: PersonIdentityManager
    asset_manager: AssetStateManager
    hoi_detector: HOIDetector
    loiter_tracker: LoiteringAndYawTracker
    threat_scorer: ExplainableThreatScorer
    episode_coordinator: TrailAndEpisodeCoordinator
    query_service: StructuredQueryService
    retention_worker: RetentionPurgeWorker
    ring_buffers: dict[str, FrameRingBuffer]
    camera_workers: dict[str, CameraIngestWorker] = field(default_factory=dict)
    shutdown_event: threading.Event = field(default_factory=threading.Event)

    def get_or_create_ring_buffer(self, camera_id: str) -> FrameRingBuffer:
        """Return existing camera ring buffer or create a new one using configured window."""
        if camera_id not in self.ring_buffers:
            self.ring_buffers[camera_id] = FrameRingBuffer(
                camera_id,
                window_seconds=float(self.settings.pipeline.ring_buffer_seconds),
            )
        return self.ring_buffers[camera_id]

    def hydrate_asset_index(self) -> int:
        """Load persisted asset visual signatures into the live NumPy asset index."""
        self.asset_index.clear()
        loaded = 0
        for asset_id, vector in self.asset_repo.load_asset_signatures():
            self.asset_index.upsert(owner_id=asset_id, vector=vector, record_id=asset_id)
            loaded += 1
        return loaded

    def build_camera_pipeline(self, camera_id: str) -> CameraTrackingPipeline:
        """Create a per-camera real-time tracking pipeline backed by shared stores."""
        return CameraTrackingPipeline(
            camera_id=camera_id,
            detector=self.detector,
            pose_estimator=self.pose_estimator,
            person_id_manager=self.person_id_manager,
            asset_manager=self.asset_manager,
            settings=self.settings,
            clock=self.clock,
            hoi_detector=self.hoi_detector,
            loiter_tracker=self.loiter_tracker,
            episode_coordinator=self.episode_coordinator,
            asset_repo=self.asset_repo,
            incident_manager=self.incident_manager,
            evidence_builder=self.evidence_builder,
            ring_buffer=self.get_or_create_ring_buffer(camera_id),
        )

    def active_model_backends(self) -> dict[str, dict[str, str]]:
        """Return active backend names and ONNX model paths for startup logging & /health."""
        return {
            "detector": {
                "backend": self.detector.backend_name,
                "path": self.detector.model_path,
            },
            "pose": {
                "backend": self.pose_estimator.backend_name,
                "path": self.pose_estimator.model_path,
            },
            "image": {
                "backend": self.image_embedder.backend_name,
                "path": getattr(self.image_embedder, "model_path", "unknown"),
            },
            "face": {
                "backend": getattr(self.face_embedder, "backend_name", "custom"),
                "path": getattr(self.face_embedder, "model_path", "unknown"),
            },
            "body": {
                "backend": getattr(self.body_embedder, "backend_name", "custom"),
                "path": getattr(self.body_embedder, "model_path", "unknown"),
            },
        }


def build_runtime(
    settings: SentinelSettings | None = None,
    clock: Clock | None = None,
    *,
    image_embedder: ImageEmbedder | None = None,
    face_embedder: FaceEmbedder | None = None,
    body_embedder: BodyReIDEmbedder | None = None,
    detector: ObjectDetector | None = None,
    pose_estimator: PoseEstimator | None = None,
) -> AppRuntime:
    """Instantiate and wire SQLite WAL, ONNX models, trackers, ring buffers, and privacy."""
    cfg = settings or load_settings()
    cfg.ensure_directories()
    active_clock = clock or create_clock(accelerated=cfg.pipeline.accelerated)

    db = DatabaseManager(cfg.app.db_path)
    db.initialize_schema()

    dim = cfg.pipeline.embedding_dim
    face_index = VectorIndex(dim=dim)
    asset_index = VectorIndex(dim=dim)
    body_gallery = SessionBodyGallery(dim=dim)

    erasure_coordinator = ErasureCoordinator()
    erasure_coordinator.register_vector_index("face_index", face_index)
    erasure_coordinator.register_body_gallery("session_body_gallery", body_gallery)

    person_repo = PersonRepository(db, dim=dim)
    asset_repo = AssetRepository(db, dim=dim)
    event_repo = EventRepository(db)
    incident_repo = IncidentRepository(db)
    audit_repo = AuditRepository(db)
    vault = PhotoVault(cfg.app.vault_dir, key_b64=cfg.vault_key_b64)
    privacy_service = PrivacyService(
        person_repo=person_repo,
        audit_repo=audit_repo,
        vault=vault,
        erasure_coordinator=erasure_coordinator,
        face_index=face_index,
        clock=active_clock,
    )
    privacy_service.hydrate_face_index()

    p_cfg = cfg.pipeline
    img_emb = image_embedder or create_image_embedder(
        models_dir=p_cfg.models_dir,
        preferred_backend=p_cfg.image_embedder_backend,
        dim=dim,
        require_real_models=p_cfg.require_real_models,
        intra_threads=p_cfg.embedder_intra_threads,
    )
    face_emb = face_embedder or create_face_embedder(
        models_dir=p_cfg.models_dir,
        dim=dim,
        require_real_models=p_cfg.require_real_models,
        intra_threads=p_cfg.embedder_intra_threads,
    )
    body_emb = body_embedder or create_body_embedder(
        models_dir=p_cfg.models_dir,
        dim=dim,
        require_real_models=p_cfg.require_real_models,
        intra_threads=p_cfg.embedder_intra_threads,
    )
    det = detector or create_object_detector(
        models_dir=p_cfg.models_dir,
        model_name=p_cfg.detector_model,
        input_size=p_cfg.detector_input_size,
        low_conf_threshold=p_cfg.detector_low_conf_threshold,
        require_real_models=p_cfg.require_real_models,
        intra_threads=p_cfg.onnx_intra_threads,
    )
    pose = pose_estimator or create_pose_estimator(
        models_dir=p_cfg.models_dir,
        model_name=p_cfg.pose_model,
        input_size=p_cfg.pose_input_size,
        conf_threshold=p_cfg.pose_conf_threshold,
        require_real_models=p_cfg.require_real_models,
        intra_threads=p_cfg.onnx_intra_threads,
    )

    embedding_executor = EmbeddingExecutor(
        sync=p_cfg.sync_embeddings,
        max_queue_size=p_cfg.async_embedding_queue_size,
    )
    if not p_cfg.sync_embeddings:
        embedding_executor.start()

    def _resolve_person_name(pid: str) -> str:
        row = person_repo.get_person(pid)
        return str(row["name"]) if row else pid

    person_id_manager = PersonIdentityManager(
        face_index=face_index,
        body_gallery=body_gallery,
        face_embedder=face_emb,
        body_embedder=body_emb,
        executor=embedding_executor,
        thresholds=cfg.thresholds,
        retention=cfg.retention,
        name_resolver=_resolve_person_name,
    )
    erasure_coordinator.register_hook("person_id_manager", person_id_manager.evict_person)

    asset_manager = AssetStateManager(
        asset_repo=asset_repo,
        asset_index=asset_index,
        image_embedder=img_emb,
        executor=embedding_executor,
        thresholds=cfg.thresholds,
        clock=active_clock,
        dim=dim,
    )
    asset_manager.sync_from_repository()

    hoi_detector = HOIDetector()
    loiter_tracker = LoiteringAndYawTracker(
        thresholds=cfg.thresholds,
        proximity_ratio=p_cfg.pose_proximity_ratio,
    )
    threat_scorer = ExplainableThreatScorer(
        asset_repo=asset_repo,
        threat_cfg=cfg.threat,
        thresholds=cfg.thresholds,
    )
    episode_coordinator = TrailAndEpisodeCoordinator(
        asset_repo=asset_repo,
        person_repo=person_repo,
        event_repo=event_repo,
        scorer=threat_scorer,
        clock=active_clock,
    )
    query_service = StructuredQueryService(
        asset_repo=asset_repo,
        event_repo=event_repo,
        clock=active_clock,
    )

    ring_buffers = {
        cam.id: FrameRingBuffer(
            cam.id,
            window_seconds=float(p_cfg.ring_buffer_seconds),
        )
        for cam in cfg.cameras
    }

    smtp_dispatcher = MockSmtpDispatcher(cfg.app)
    webhook_dispatcher = WebhookDispatcher(cfg.app)
    if not p_cfg.sync_embeddings:
        webhook_dispatcher.start()

    evidence_builder = EvidencePackBuilder(
        settings=cfg,
        clock=active_clock,
        incident_repo=incident_repo,
        person_repo=person_repo,
        audit_repo=audit_repo,
        privacy_service=privacy_service,
        ring_buffers=ring_buffers,
        sync_build=p_cfg.sync_embeddings,
    )
    incident_manager = IncidentManager(
        settings=cfg,
        clock=active_clock,
        incident_repo=incident_repo,
        asset_repo=asset_repo,
        person_repo=person_repo,
        audit_repo=audit_repo,
        smtp_dispatcher=smtp_dispatcher,
        webhook_dispatcher=webhook_dispatcher,
        evidence_builder=evidence_builder,
        ring_buffers=ring_buffers,
    )
    retention_worker = RetentionPurgeWorker(
        settings=cfg,
        clock=active_clock,
        db=db,
        face_index=face_index,
        body_gallery=body_gallery,
        person_id_manager=person_id_manager,
        audit_repo=audit_repo,
    )

    runtime = AppRuntime(
        settings=cfg,
        clock=active_clock,
        db=db,
        face_index=face_index,
        asset_index=asset_index,
        body_gallery=body_gallery,
        erasure_coordinator=erasure_coordinator,
        person_repo=person_repo,
        asset_repo=asset_repo,
        event_repo=event_repo,
        incident_repo=incident_repo,
        audit_repo=audit_repo,
        vault=vault,
        privacy_service=privacy_service,
        smtp_dispatcher=smtp_dispatcher,
        webhook_dispatcher=webhook_dispatcher,
        evidence_builder=evidence_builder,
        incident_manager=incident_manager,
        image_embedder=img_emb,
        face_embedder=face_emb,
        body_embedder=body_emb,
        detector=det,
        pose_estimator=pose,
        embedding_executor=embedding_executor,
        person_id_manager=person_id_manager,
        asset_manager=asset_manager,
        hoi_detector=hoi_detector,
        loiter_tracker=loiter_tracker,
        threat_scorer=threat_scorer,
        episode_coordinator=episode_coordinator,
        query_service=query_service,
        retention_worker=retention_worker,
        ring_buffers=ring_buffers,
    )
    runtime.hydrate_asset_index()

    for component, info in runtime.active_model_backends().items():
        logger.info(
            "Startup model [%s]: backend=%s path=%s",
            component,
            info["backend"],
            info["path"],
        )

    return runtime


def _start_camera_source(runtime: AppRuntime, source: str) -> CameraIngestWorker:
    """Start background CameraIngestWorker for a webcam index, video file, or RTSP stream."""
    cam_cfg = (
        runtime.settings.cameras[0]
        if runtime.settings.cameras
        else CameraConfig(
            id="cam-01",
            name="Primary Camera",
            source=source,
            fps=int(runtime.settings.pipeline.target_fps_cpu),
        )
    )
    cam_id = cam_cfg.id
    ring_buf = runtime.get_or_create_ring_buffer(cam_id)
    pipeline = runtime.build_camera_pipeline(cam_id)
    src = OpenCVCameraSource(
        source,
        fallback_fps=float(cam_cfg.fps),
        loop=False,
    )

    def _on_frame(frame_bgr: np.ndarray, entry: RingBufferFrame) -> None:
        pipeline.process_frame(frame_bgr, frame_idx=entry.frame_idx, ts=entry.pts_ts)

    worker = CameraIngestWorker(
        camera_id=cam_id,
        source=src,
        ring_buffer=ring_buf,
        clock=runtime.clock,
        target_fps=float(cam_cfg.fps),
        accelerated=runtime.settings.pipeline.accelerated,
        on_frame=_on_frame,
    )
    runtime.camera_workers[cam_id] = worker
    worker.start()
    return worker


def create_app(
    settings: SentinelSettings | None = None,
    clock: Clock | None = None,
    *,
    image_embedder: ImageEmbedder | None = None,
    face_embedder: FaceEmbedder | None = None,
    body_embedder: BodyReIDEmbedder | None = None,
    detector: ObjectDetector | None = None,
    pose_estimator: PoseEstimator | None = None,
    source_override: str | None = None,
) -> FastAPI:
    """Create the FastAPI application with initialized runtime state and REST routes."""
    runtime = build_runtime(
        settings=settings,
        clock=clock,
        image_embedder=image_embedder,
        face_embedder=face_embedder,
        body_embedder=body_embedder,
        detector=detector,
        pose_estimator=pose_estimator,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.runtime = runtime
        app.state.shutdown_event = runtime.shutdown_event
        runtime.retention_worker.start()
        if runtime.settings.app.demo_autostart:
            seed_demo_environment(runtime, start_worker=True)
        elif source_override is not None:
            _start_camera_source(runtime, source_override)
        try:
            yield
        finally:
            runtime.shutdown_event.set()
            for buf in list(runtime.ring_buffers.values()):
                buf.wake_waiters()
            for worker in list(runtime.camera_workers.values()):
                worker.stop()
            runtime.retention_worker.stop()
            runtime.evidence_builder.shutdown()
            runtime.webhook_dispatcher.stop()
            runtime.embedding_executor.stop()
            runtime.db.close()

    app = FastAPI(
        title="SentinelTrack",
        version=__version__,
        description="Smart Asset Tracking & Detection",
        lifespan=lifespan,
    )
    app.state.runtime = runtime
    app.state.shutdown_event = runtime.shutdown_event
    app.include_router(api_router)

    dash_dir = Path(runtime.settings.app.dashboard_dir)
    if not dash_dir.exists():
        candidate = Path(__file__).resolve().parents[2] / "dashboard"
        if candidate.exists():
            dash_dir = candidate
    if dash_dir.exists() and (dash_dir / "index.html").exists():

        @app.get("/", include_in_schema=False)
        def serve_dashboard_index() -> FileResponse:
            return FileResponse(dash_dir / "index.html", media_type="text/html")

        app.mount("/static", StaticFiles(directory=str(dash_dir)), name="dashboard_static")

    @app.get("/health")
    def health() -> dict[str, Any]:
        rt: AppRuntime = app.state.runtime
        emb_stats = rt.embedding_executor.stats()
        backends = rt.active_model_backends()
        return {
            "status": "ok",
            "version": __version__,
            "clock_mode": rt.clock.mode,
            "db": rt.db.pragma_status(),
            "mailhog_enabled": rt.settings.app.mailhog_enabled,
            "require_real_models": rt.settings.pipeline.require_real_models,
            "sync_embeddings": rt.settings.pipeline.sync_embeddings,
            "accelerated": rt.settings.pipeline.accelerated,
            "embedding_dim": rt.settings.pipeline.embedding_dim,
            "models": backends,
            "embedders": {
                "image": backends["image"]["backend"],
                "face": backends["face"]["backend"],
                "body": backends["body"]["backend"],
            },
            "embedding_stats": {
                "submitted": emb_stats.submitted,
                "completed": emb_stats.completed,
                "dropped": emb_stats.dropped,
                "errors": emb_stats.errors,
            },
            "indexed_face_vectors": rt.face_index.count(),
            "indexed_asset_vectors": rt.asset_index.count(),
            "cameras": list(rt.ring_buffers.keys()),
        }

    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for native .venv execution."""
    parser = argparse.ArgumentParser(description="Run SentinelTrack server")
    parser.add_argument("--config-dir", default=None, help="Path to YAML configs directory")
    parser.add_argument("--data-dir", default=None, help="Override data directory")
    parser.add_argument("--models-dir", default=None, help="Override ONNX models directory")
    parser.add_argument("--host", default=None, help="Bind host override")
    parser.add_argument("--port", type=int, default=None, help="Bind port override")
    parser.add_argument(
        "--sync-embeddings",
        action="store_true",
        default=None,
        help="Run embeddings synchronously (deterministic evaluation)",
    )
    parser.add_argument(
        "--accelerated",
        action="store_true",
        default=None,
        help="Use VideoPTSClock without sleep pacing",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        default=False,
        help="Seed sample asset/person and stream bundled demo video",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Camera source override: webcam index (e.g. '0'), video path, or RTSP URL",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint (`python -m sentineltrack.main`)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    settings = load_settings(
        config_dir=args.config_dir,
        data_dir_override=args.data_dir,
        models_dir_override=args.models_dir,
        sync_embeddings=args.sync_embeddings,
        accelerated=args.accelerated,
    )
    if args.demo:
        settings.app.demo_autostart = True
    elif args.source is not None:
        settings.app.demo_autostart = False
    app = create_app(
        settings=settings,
        source_override=str(args.source) if args.source is not None else None,
    )
    uvicorn.run(
        app,
        host=args.host or settings.app.host,
        port=args.port or settings.app.port,
    )


if __name__ == "__main__":
    main()
