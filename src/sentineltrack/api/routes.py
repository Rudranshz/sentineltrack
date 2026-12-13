"""Phase 1 REST routes: Asset Registry, Person Enrollment/Erasure, Checkouts, and Audit Logs."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import anyio
import cv2
import numpy as np
from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, StreamingResponse

from sentineltrack.api.schemas import (
    AlertFeedSchema,
    AssetHistoryEvent,
    AssetHistoryResponse,
    AssetLocationResponse,
    AssetRegisterResponse,
    AssetSummary,
    AuditLogEntry,
    CameraSummarySchema,
    CheckoutCreateRequest,
    CheckoutResponse,
    EvidenceFileSchema,
    EvidenceVerifyItem,
    HolderInfo,
    IncidentDetailResponse,
    IncidentListResponse,
    IncidentReviewRequest,
    IncidentSummarySchema,
    IncidentVerifyResponse,
    PersonDeleteResponse,
    PersonEnrollResponse,
    PersonSummary,
    PrivacyStatusResponse,
    RetentionSweepResponse,
    ThreatReasonSchema,
    ThreatSummarySchema,
)
from sentineltrack.evidence.builder import sha256_file
from sentineltrack.storage.repositories import ConsentRequiredError, RecordNotFoundError
from sentineltrack.vision.interfaces import normalize_embedding

if TYPE_CHECKING:
    from sentineltrack.main import AppRuntime

router = APIRouter()


def _get_runtime(request: Request) -> AppRuntime:
    return request.app.state.runtime  # type: ignore[no-any-return]


def _decode_bgr(raw_bytes: bytes, label: str) -> np.ndarray:
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded file '{label}' is empty",
        )
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded file '{label}' is not a valid image",
        )
    return img


def _parse_home_polygon(raw_json: str) -> list[list[float]]:
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid home_polygon_json: {exc}",
        ) from exc

    # Accept [x1, y1, x2, y2] bbox shorthand and convert to 4-point polygon
    if (
        isinstance(parsed, list)
        and len(parsed) == 4
        and all(isinstance(v, (int, float)) for v in parsed)
    ):
        x1, y1, x2, y2 = [float(v) for v in parsed]
        if x2 <= x1 or y2 <= y1:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Bounding box must satisfy x2 > x1 and y2 > y1",
            )
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    if (
        isinstance(parsed, list)
        and len(parsed) >= 3
        and all(
            isinstance(pt, list)
            and len(pt) == 2
            and all(isinstance(v, (int, float)) for v in pt)
            for pt in parsed
        )
    ):
        return [[float(pt[0]), float(pt[1])] for pt in parsed]

    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail="home_polygon_json must be [x1,y1,x2,y2] or list of >=3 [x,y] points",
    )


def _parse_optional_asset_ids(raw_value: str | None) -> list[str]:
    if not raw_value or not raw_value.strip():
        return []
    stripped = raw_value.strip()
    if stripped.startswith("["):
        try:
            items = json.loads(stripped)
            if isinstance(items, list):
                return [str(item).strip() for item in items if str(item).strip()]
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Invalid authorized_asset_ids_json: {exc}",
            ) from exc
    return [part.strip() for part in stripped.split(",") if part.strip()]


def _crop_polygon_region(frame_bgr: np.ndarray, polygon: list[list[float]]) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    xs = [pt[0] for pt in polygon]
    ys = [pt[1] for pt in polygon]
    x1 = max(0, min(w - 1, int(min(xs))))
    y1 = max(0, min(h - 1, int(min(ys))))
    x2 = max(x1 + 1, min(w, int(max(xs))))
    y2 = max(y1 + 1, min(h, int(max(ys))))
    crop = frame_bgr[y1:y2, x1:x2]
    return crop if crop.size > 0 else frame_bgr


@router.post(
    "/assets",
    response_model=AssetRegisterResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_asset(
    request: Request,
    id: Annotated[str, Form(...)],
    name: Annotated[str, Form(...)],
    category: Annotated[str, Form(...)],
    home_camera_id: Annotated[str, Form(...)],
    home_polygon_json: Annotated[str, Form(...)],
    photos: Annotated[list[UploadFile], File(...)],
    value: Annotated[float, Form()] = 0.0,
    high_value: Annotated[bool, Form()] = False,
    owner_id: Annotated[str | None, Form()] = None,
    baseline_frame: Annotated[UploadFile | None, File()] = None,
) -> AssetRegisterResponse:
    """Register an asset with visual signature embedding and home-zone baseline snapshot."""
    rt = _get_runtime(request)
    if not photos:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one asset photo is required",
        )
    if owner_id:
        owner = rt.person_repo.get_person(owner_id)
        if owner is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Owner person '{owner_id}' not found",
            )

    polygon = _parse_home_polygon(home_polygon_json)
    photo_vectors: list[np.ndarray] = []
    first_photo_bgr: np.ndarray | None = None
    for idx, upload in enumerate(photos):
        raw = await upload.read()
        img = _decode_bgr(raw, upload.filename or f"photo_{idx}")
        if first_photo_bgr is None:
            first_photo_bgr = img
        photo_vectors.append(rt.image_embedder.embed_image(img))

    dim = rt.settings.pipeline.embedding_dim
    visual_signature = normalize_embedding(np.mean(np.stack(photo_vectors, axis=0), axis=0), dim=dim)

    baseline_saved = False
    if baseline_frame is not None:
        base_raw = await baseline_frame.read()
        base_img = _decode_bgr(base_raw, baseline_frame.filename or "baseline_frame")
        zone_crop = _crop_polygon_region(base_img, polygon)
        home_crop_embedding = rt.image_embedder.embed_image(zone_crop)
        baseline_path = Path(rt.settings.app.baselines_dir) / f"{id}.png"
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(baseline_path), zone_crop)
        baseline_saved = True
    else:
        assert first_photo_bgr is not None
        home_crop_embedding = rt.image_embedder.embed_image(first_photo_bgr)

    now_iso = rt.clock.iso_now()
    rt.asset_repo.register_asset(
        asset_id=id,
        name=name,
        category=category,
        value=value,
        high_value=high_value,
        owner_id=owner_id or None,
        home_camera_id=home_camera_id,
        home_polygon=polygon,
        home_crop_embedding=home_crop_embedding,
        visual_signature=visual_signature,
        last_seen_at=now_iso,
    )
    rt.asset_index.remove_owner(id)
    rt.asset_index.upsert(owner_id=id, vector=visual_signature, record_id=id)
    rt.asset_manager.sync_from_repository()

    rt.audit_repo.log(
        action="ASSET_REGISTERED",
        actor="api",
        target_type="asset",
        target_id=id,
        created_at=now_iso,
        metadata={
            "category": category,
            "high_value": high_value,
            "home_camera_id": home_camera_id,
            "photo_count": len(photo_vectors),
            "baseline_snapshot_saved": baseline_saved,
        },
    )
    return AssetRegisterResponse(
        id=id,
        name=name,
        category=category,
        value=value,
        high_value=high_value,
        owner_id=owner_id or None,
        home_camera_id=home_camera_id,
        home_polygon=polygon,
        current_state="in_place",
        photo_count=len(photo_vectors),
        baseline_snapshot_saved=baseline_saved,
        embedder_backend=rt.image_embedder.backend_name,
    )


@router.get("/assets", response_model=list[AssetSummary])
def list_assets(request: Request) -> list[AssetSummary]:
    """List all registered assets without raw embedding BLOBs."""
    rt = _get_runtime(request)
    return [AssetSummary(**item) for item in rt.asset_repo.list_assets()]


@router.post(
    "/persons/enroll",
    response_model=PersonEnrollResponse,
    status_code=status.HTTP_201_CREATED,
)
async def enroll_person(
    request: Request,
    name: Annotated[str, Form(...)],
    consent_given: Annotated[bool, Form(...)],
    photos: Annotated[list[UploadFile], File(...)],
    role: Annotated[str, Form()] = "employee",
    department: Annotated[str, Form()] = "",
    consent_version: Annotated[str, Form()] = "v1",
    org_employee_id: Annotated[str | None, Form()] = None,
    authorized_asset_ids_json: Annotated[str | None, Form()] = None,
) -> PersonEnrollResponse:
    """Enroll a consented person with 512-d face embeddings and AES-vaulted thumbnail."""
    rt = _get_runtime(request)
    if not consent_given:
        try:
            rt.privacy_service.enroll_person(
                name=name,
                consent_given=False,
                org_employee_id=org_employee_id,
                actor="api",
            )
        except ConsentRequiredError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    if not photos:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one face photo is required",
        )

    asset_ids = _parse_optional_asset_ids(authorized_asset_ids_json)
    for aid in asset_ids:
        if rt.asset_repo.get_asset(aid) is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Authorized asset '{aid}' not found",
            )

    face_embeddings: list[np.ndarray] = []
    face_scores: list[float] = []
    first_valid_raw: bytes | None = None
    for idx, upload in enumerate(photos):
        raw = await upload.read()
        img = _decode_bgr(raw, upload.filename or f"photo_{idx}")
        extracted = rt.face_embedder.embed_face(img)
        if extracted is not None:
            vec, score = extracted
            face_embeddings.append(vec)
            face_scores.append(float(score))
            if first_valid_raw is None:
                first_valid_raw = raw

    if not face_embeddings or first_valid_raw is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="No valid face detected in uploaded photo(s)",
        )

    person_id = rt.privacy_service.enroll_person(
        name=name,
        role=role,
        department=department,
        consent_given=True,
        consent_version=consent_version,
        org_employee_id=org_employee_id or None,
        face_embeddings=face_embeddings,
        ref_photo_bytes=first_valid_raw,
        actor="api",
    )

    now_iso = rt.clock.iso_now()
    for aid in asset_ids:
        rt.asset_repo.grant_authorization(aid, person_id, granted_at=now_iso)

    return PersonEnrollResponse(
        person_id=person_id,
        name=name,
        role=role,
        department=department,
        consent_given=True,
        consent_version=consent_version,
        embedding_count=len(face_embeddings),
        embedding_dim=rt.settings.pipeline.embedding_dim,
        has_vault_photo=True,
        face_scores=face_scores,
        face_embedder_backend=getattr(rt.face_embedder, "backend_name", "face_embedder"),
    )


@router.get("/persons", response_model=list[PersonSummary])
def list_persons(request: Request) -> list[PersonSummary]:
    """List enrolled active persons without exposing biometric embeddings or raw photos."""
    rt = _get_runtime(request)
    return [PersonSummary(**item) for item in rt.person_repo.list_persons()]


@router.delete("/persons/{person_id}", response_model=PersonDeleteResponse)
def delete_person(request: Request, person_id: str) -> PersonDeleteResponse:
    """Atomically erase person biometrics from SQLite, AES vault, and all live RAM caches."""
    rt = _get_runtime(request)
    try:
        summary = rt.privacy_service.delete_person(person_id, actor="api")
    except RecordNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return PersonDeleteResponse(**summary)


@router.post(
    "/checkouts",
    response_model=CheckoutResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_checkout(request: Request, payload: CheckoutCreateRequest) -> CheckoutResponse:
    """Approve an asset check-out for a specific enrolled borrower."""
    rt = _get_runtime(request)
    if rt.asset_repo.get_asset(payload.asset_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Asset '{payload.asset_id}' not found",
        )
    if rt.person_repo.get_person(payload.borrower_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Borrower person '{payload.borrower_id}' not found",
        )

    now_iso = rt.clock.iso_now()
    start_at = payload.start_at or now_iso
    cid = rt.asset_repo.create_checkout(
        asset_id=payload.asset_id,
        borrower_id=payload.borrower_id,
        start_at=start_at,
        due_at=payload.due_at,
        approved_by=payload.approved_by,
    )
    rt.audit_repo.log(
        action="CHECKOUT_CREATED",
        actor=payload.approved_by,
        target_type="checkout",
        target_id=cid,
        created_at=now_iso,
        metadata={"asset_id": payload.asset_id, "borrower_id": payload.borrower_id},
    )
    row = rt.asset_repo.get_checkout(cid)
    assert row is not None
    return CheckoutResponse(**row)


@router.post("/checkouts/{checkout_id}/return", response_model=CheckoutResponse)
def return_checkout(request: Request, checkout_id: str) -> CheckoutResponse:
    """Mark an active checkout as returned."""
    rt = _get_runtime(request)
    now_iso = rt.clock.iso_now()
    try:
        rt.asset_repo.return_checkout(checkout_id, returned_at=now_iso)
    except RecordNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    rt.audit_repo.log(
        action="CHECKOUT_RETURNED",
        actor="api",
        target_type="checkout",
        target_id=checkout_id,
        created_at=now_iso,
    )
    row = rt.asset_repo.get_checkout(checkout_id)
    assert row is not None
    return CheckoutResponse(**row)


@router.get("/checkouts")
def list_checkouts(
    request: Request,
    active_only: bool = False,
) -> list[dict[str, Any]]:
    """List asset check-outs (optionally filtering to active unreturned ones)."""
    rt = _get_runtime(request)
    return rt.asset_repo.list_checkouts(active_only=active_only)


@router.get("/audit-logs", response_model=list[AuditLogEntry])
def list_audit_logs(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    action: str | None = None,
    target_id: str | None = None,
) -> list[AuditLogEntry]:
    """Query immutable append-only audit logs."""
    rt = _get_runtime(request)
    rows = rt.audit_repo.list_logs(limit=limit, action=action, target_id=target_id)
    return [AuditLogEntry(**row) for row in rows]


@router.get("/cameras", response_model=list[CameraSummarySchema])
def list_cameras(request: Request) -> list[CameraSummarySchema]:
    """List configured cameras, floorplan geometry, and buffered frame counts."""
    rt = _get_runtime(request)
    cfg_by_id = {c.id: c for c in rt.settings.cameras}
    result: list[CameraSummarySchema] = []
    for cam_id, buf in rt.ring_buffers.items():
        cfg = cfg_by_id.get(cam_id)
        result.append(
            CameraSummarySchema(
                id=cam_id,
                name=cfg.name if cfg else cam_id,
                fps=cfg.fps if cfg else rt.settings.pipeline.target_fps_cpu,
                floorplan_size=list(cfg.floorplan_size) if cfg else [1280, 720],
                exit_polygons=(
                    [{"name": ep.name, "points": ep.points} for ep in cfg.exit_polygons]
                    if cfg
                    else []
                ),
                buffered_frames=buf.count(),
            )
        )
    return result


@router.get("/cameras/{camera_id}/latest.jpg")
def latest_camera_frame(
    request: Request,
    camera_id: str,
    annotated: bool = False,
) -> Response:
    """Return latest JPEG frame (or annotated overlay frame) from ring buffer."""
    rt = _get_runtime(request)
    buf = rt.ring_buffers.get(camera_id)
    if buf is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Camera '{camera_id}' not configured",
        )
    latest = buf.latest_stream_frame()[1] if annotated else buf.latest()
    if latest is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No frames buffered yet for camera '{camera_id}'",
        )
    return Response(content=latest.jpeg_bytes, media_type="image/jpeg")


def _placeholder_camera_jpeg(camera_id: str) -> bytes:
    canvas = np.full((360, 640, 3), 24, dtype=np.uint8)
    cv2.putText(
        canvas,
        f"SentinelTrack [{camera_id}] - Awaiting Video Feed",
        (36, 175),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (160, 210, 255),
        2,
    )
    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok else b""


@router.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    """Suppress noisy 404 favicon requests from browsers."""
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/cameras/{camera_id}/stream")
async def stream_camera_mjpeg(
    request: Request,
    camera_id: str,
    max_frames: Annotated[int | None, Query(ge=1, le=500)] = None,
) -> StreamingResponse:
    """Stream live annotated frames as multipart MJPEG over HTTP."""
    rt = _get_runtime(request)
    buf = rt.ring_buffers.get(camera_id)
    if buf is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Camera '{camera_id}' not configured",
        )
    shutdown_ev = getattr(request.app.state, "shutdown_event", None) or rt.shutdown_event

    async def _mjpeg_generator() -> AsyncIterator[bytes]:
        sent = 0
        last_seq = -1

        def _next_frame(prev_seq: int) -> tuple[int, Any]:
            if prev_seq < 0:
                return buf.latest_stream_frame()
            return buf.wait_for_stream_frame(
                prev_seq, timeout_s=0.35, stop_event=shutdown_ev
            )

        try:
            while not shutdown_ev.is_set():
                if await request.is_disconnected():
                    break
                seq, entry = await anyio.to_thread.run_sync(_next_frame, last_seq)
                if shutdown_ev.is_set():
                    break
                last_seq = seq
                jpg = entry.jpeg_bytes if entry is not None else _placeholder_camera_jpeg(camera_id)
                if jpg:
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                    )
                    yield header + jpg + b"\r\n"
                    sent += 1
                    if max_frames is not None and sent >= max_frames:
                        break
                await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            # Clean shutdown on Ctrl+C / server teardown without emitting tracebacks
            return

    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.get("/assets/{asset_id}/location", response_model=AssetLocationResponse)
def get_asset_location(request: Request, asset_id: str) -> AssetLocationResponse:
    """Return current asset state, camera/position, handler, and latest threat score."""
    rt = _get_runtime(request)
    asset = rt.asset_repo.get_asset(asset_id)
    if asset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Asset '{asset_id}' not found",
        )

    live_state = rt.asset_manager.get_states().get(asset_id)
    ep = rt.episode_coordinator.get_episode(asset_id)

    holder: HolderInfo | None = None
    if live_state is not None and (
        live_state.last_holder_person_id is not None or live_state.last_holder_label is not None
    ):
        conf = None
        if live_state.last_holder_track_id is not None:
            idn = rt.person_id_manager.get_identity(live_state.last_holder_track_id)
            if idn is not None:
                conf = idn.confidence
        holder = HolderInfo(
            person_id=live_state.last_holder_person_id,
            label=live_state.last_holder_label,
            confidence=conf,
        )
    else:
        latest_ev = rt.event_repo.latest_holder_event(asset_id)
        if latest_ev is not None:
            holder = HolderInfo(
                person_id=latest_ev.get("person_id"),
                label=latest_ev.get("person_label"),
                confidence=latest_ev.get("identity_confidence"),
            )

    threat_summary: ThreatSummarySchema | None = None
    if ep is not None and ep.latest_assessment is not None:
        a = ep.latest_assessment
        threat_summary = ThreatSummarySchema(
            threat_score=a.threat_score,
            severity=a.severity,
            is_verified_checkout=a.is_verified_checkout,
            reasons=[ThreatReasonSchema(**r.to_dict()) for r in a.reasons],
            assessed_at=a.assessed_at_iso,
        )

    return AssetLocationResponse(
        asset_id=asset["id"],
        name=asset["name"],
        category=asset["category"],
        high_value=asset["high_value"],
        current_state=live_state.state if live_state else asset["current_state"],
        home_camera_id=asset["home_camera_id"],
        home_polygon=asset["home_polygon"],
        last_camera_id=(live_state.last_camera_id if live_state else asset["last_camera_id"]),
        last_position=(
            list(live_state.last_bbox)
            if (live_state and live_state.last_bbox)
            else asset["last_position"]
        ),
        last_seen_at=asset["last_seen_at"],
        current_holder=holder,
        latest_threat=threat_summary,
    )


@router.get("/assets/{asset_id}/history", response_model=AssetHistoryResponse)
def get_asset_history(
    request: Request,
    asset_id: str,
    limit: Annotated[int, Query(ge=1, le=1000)] = 200,
) -> AssetHistoryResponse:
    """Return initial position, current/last-known position, handover chain, and trail."""
    rt = _get_runtime(request)
    asset = rt.asset_repo.get_asset(asset_id)
    if asset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Asset '{asset_id}' not found",
        )

    rows = rt.event_repo.get_asset_history(asset_id, limit=limit)
    trail = [
        AssetHistoryEvent(
            id=r["id"],
            event_type=r["event_type"],
            camera_id=r["camera_id"],
            position_bbox=r["position_bbox"],
            person_id=r["person_id"],
            person_label=r["person_label"],
            identity_confidence=r["identity_confidence"],
            metadata=r["metadata"],
            occurred_at=r["occurred_at"],
        )
        for r in rows
    ]

    ep = rt.episode_coordinator.get_episode(asset_id)
    chain: list[dict[str, Any]] = []
    if ep is not None and ep.handover_chain:
        chain = [hl.to_dict() for hl in ep.handover_chain]
    else:
        for r in rows:
            if r["event_type"] == "HANDED_OVER":
                chain.append(
                    {
                        "from_person_id": r["metadata"].get("from_person_id"),
                        "from_label": r["metadata"].get("from_label"),
                        "to_person_id": r["metadata"].get("to_person_id"),
                        "to_label": r["metadata"].get("to_label"),
                        "camera_id": r["camera_id"],
                        "occurred_at": r["occurred_at"],
                    }
                )

    return AssetHistoryResponse(
        asset_id=asset["id"],
        name=asset["name"],
        initial_position={
            "camera_id": asset["home_camera_id"],
            "polygon": asset["home_polygon"],
        },
        current_position={
            "state": asset["current_state"],
            "camera_id": asset["last_camera_id"],
            "position": asset["last_position"],
            "last_seen_at": asset["last_seen_at"],
        },
        handover_chain=chain,
        trail=trail,
    )


@router.get("/query")
def query_assets(
    request: Request,
    q: Annotated[str, Query(min_length=1)],
    asset_id: str | None = None,
) -> dict[str, Any]:
    """Answer structured M6 queries (location, who touched today/yesterday, missing/moved)."""
    rt = _get_runtime(request)
    return rt.query_service.answer(q, asset_id=asset_id)


@router.get("/alerts", response_model=list[AlertFeedSchema])
def list_alerts(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[AlertFeedSchema]:
    """Return recent live alert feed entries merged with persisted SQLite incidents."""
    rt = _get_runtime(request)
    items: list[AlertFeedSchema] = []
    seen_incident_ids: set[str] = set()
    for a in rt.incident_manager.recent_alerts(limit=limit):
        if a.incident_id:
            seen_incident_ids.add(a.incident_id)
        items.append(
            AlertFeedSchema(
                incident_id=a.incident_id,
                asset_id=a.asset_id,
                camera_id=a.camera_id,
                severity=a.severity,
                threat_score=a.threat_score,
                sound_alarm=a.sound_alarm,
                reasons=a.reasons,
                occurred_at=a.occurred_at,
                email_target=a.email_target,
                alert_latency_ms=a.alert_latency_ms,
            )
        )

    _, persisted_rows = rt.incident_repo.list_incidents(limit=limit)
    email_targets = (
        ",".join(rt.settings.app.alert_recipients)
        if rt.settings.app.alert_recipients
        else None
    )
    for inc in persisted_rows:
        iid = str(inc["id"])
        if iid in seen_incident_ids:
            continue
        seen_incident_ids.add(iid)
        items.append(
            AlertFeedSchema(
                incident_id=iid,
                asset_id=str(inc["asset_id"]),
                camera_id=str(inc["camera_id"]),
                severity=str(inc["severity"]),
                threat_score=int(inc["threat_score"]),
                sound_alarm=str(inc["severity"]) == "CRITICAL",
                reasons=list(inc.get("top_reasons", [])),
                occurred_at=str(inc["created_at"]),
                email_target=email_targets if str(inc["severity"]) == "CRITICAL" else None,
                alert_latency_ms=inc.get("alert_latency_ms"),
            )
        )
    items.sort(key=lambda item: item.occurred_at, reverse=True)
    return items[:limit]


def _normalize_stored_path(raw_path: str) -> str:
    """Normalize Windows backslash paths to POSIX forward slashes."""
    return raw_path.replace("\\", "/")


def _extract_rel_under_incident(
    norm_path: str, incident_id: str, ev_dir: Path | None
) -> str | None:
    marker = f"/{incident_id}/"
    if marker in norm_path:
        return norm_path.split(marker, maxsplit=1)[1].lstrip("/")
    if ev_dir is not None:
        ev_norm = _normalize_stored_path(str(ev_dir)).rstrip("/")
        if norm_path.startswith(f"{ev_norm}/"):
            return norm_path[len(ev_norm) + 1 :]
        try:
            return Path(norm_path).relative_to(Path(ev_norm)).as_posix()
        except ValueError:
            pass
    return None


def _resolve_ev_dir_from_incident(
    rt: AppRuntime, inc: dict[str, Any], incident_id: str
) -> Path | None:
    raw_dir = inc.get("evidence_dir")
    if not raw_dir:
        return None
    candidate = Path(_normalize_stored_path(str(raw_dir)))
    if candidate.exists():
        return candidate
    fallback = Path(rt.settings.app.evidence_dir) / incident_id
    if fallback.exists():
        return fallback
    return candidate


def _resolve_evidence_file_path(
    raw_path: str, *, incident_id: str, ev_dir: Path | None
) -> tuple[str, Path]:
    norm_fp = _normalize_stored_path(raw_path)
    candidate = Path(norm_fp)
    if candidate.exists() or ev_dir is None:
        return norm_fp, candidate
    rel = _extract_rel_under_incident(norm_fp, incident_id, ev_dir)
    if rel:
        alt = ev_dir / rel
        if alt.exists():
            return norm_fp, alt
    return norm_fp, candidate


@router.get("/incidents", response_model=IncidentListResponse)
def list_incidents(
    request: Request,
    severity: str | None = None,
    asset_id: str | None = None,
    review_status: str | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> IncidentListResponse:
    """List paginated Warning/Critical incidents with optional filters."""
    rt = _get_runtime(request)
    total, rows = rt.incident_repo.list_incidents(
        severity=severity,
        asset_id=asset_id,
        review_status=review_status,
        limit=limit,
        offset=offset,
    )
    return IncidentListResponse(
        total=total,
        limit=limit,
        offset=offset,
        items=[IncidentSummarySchema(**r) for r in rows],
    )


@router.get("/incidents/{incident_id}", response_model=IncidentDetailResponse)
def get_incident_detail(request: Request, incident_id: str) -> IncidentDetailResponse:
    """Return full incident detail, registry-only identity card, and SHA-256 manifest."""
    rt = _get_runtime(request)
    inc = rt.incident_repo.get_incident(incident_id)
    if inc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Incident '{incident_id}' not found",
        )

    ev_dir_path = _resolve_ev_dir_from_incident(rt, inc, incident_id)
    identity_card: dict[str, Any] | None = None
    if ev_dir_path is not None:
        card_path = ev_dir_path / "identity_card.json"
        if card_path.exists():
            identity_card = json.loads(card_path.read_text(encoding="utf-8"))

    if identity_card is None:
        pid = inc.get("primary_person_id")
        if pid is not None:
            person = rt.person_repo.get_person(pid)
            if person is not None:
                identity_card = {
                    "person_id": pid,
                    "display_name": person["name"],
                    "role": person["role"],
                    "department": person["department"],
                    "authorized_assets": rt.incident_repo.get_authorized_assets_for_person(pid),
                    "past_incidents": rt.incident_repo.past_incidents_for_person(
                        pid, exclude_incident_id=incident_id
                    ),
                    "source": "internal_registry_only",
                }
        if identity_card is None:
            lbl = inc.get("primary_person_label") or "Unknown #1"
            identity_card = {
                "person_id": None,
                "display_name": f"{lbl} — Unregistered (No External Lookup)",
                "role": "Unregistered",
                "department": "N/A",
                "authorized_assets": [],
                "past_incidents": [],
                "source": "internal_registry_only",
            }

    artifacts: list[dict[str, str]] = []
    ev_files = [EvidenceFileSchema(**f) for f in inc.pop("evidence_files", [])]
    if ev_dir_path is not None:
        for ev_f in ev_files:
            norm_fp = _normalize_stored_path(ev_f.file_path)
            rel = _extract_rel_under_incident(norm_fp, incident_id, ev_dir_path)
            if not rel:
                rel = Path(norm_fp).name
            artifacts.append(
                {
                    "file_type": ev_f.file_type,
                    "rel_path": rel,
                    "url": f"/incidents/{incident_id}/artifacts/{rel}",
                }
            )
    return IncidentDetailResponse(
        **inc,
        identity_card=identity_card,
        evidence_files=ev_files,
        report_html_url=f"/incidents/{incident_id}/report?format=html",
        report_pdf_url=f"/incidents/{incident_id}/report?format=pdf",
        clip_url=f"/incidents/{incident_id}/clip" if ev_dir_path is not None else None,
        artifacts=artifacts,
    )


@router.get("/incidents/{incident_id}/verify", response_model=IncidentVerifyResponse)
def verify_incident_evidence(request: Request, incident_id: str) -> IncidentVerifyResponse:
    """Re-hash every evidence artifact on disk and verify against DB and manifest.sha256."""
    rt = _get_runtime(request)
    inc = rt.incident_repo.get_incident(incident_id)
    if inc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Incident '{incident_id}' not found",
        )

    db_files = inc.get("evidence_files", [])
    ev_dir = _resolve_ev_dir_from_incident(rt, inc, incident_id)
    tampered: list[str] = []
    missing: list[str] = []
    details: list[EvidenceVerifyItem] = []
    valid_count = 0

    for row in db_files:
        norm_fp, fpath = _resolve_evidence_file_path(
            str(row["file_path"]), incident_id=incident_id, ev_dir=ev_dir
        )
        expected = row["sha256_hash"]
        if not fpath.exists():
            missing.append(norm_fp)
            details.append(
                EvidenceVerifyItem(
                    file_type=row["file_type"],
                    file_path=norm_fp,
                    expected_sha256=expected,
                    actual_sha256=None,
                    status="MISSING",
                )
            )
            continue
        actual = sha256_file(fpath)
        if actual == expected:
            valid_count += 1
            item_status = "VALID"
        else:
            tampered.append(norm_fp)
            item_status = "TAMPERED"
        details.append(
            EvidenceVerifyItem(
                file_type=row["file_type"],
                file_path=norm_fp,
                expected_sha256=expected,
                actual_sha256=actual,
                status=item_status,
            )
        )

    manifest_valid = False
    if ev_dir is not None:
        manifest_path = ev_dir / "manifest.sha256"
        if manifest_path.exists():
            manifest_valid = True
            for line in manifest_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                parts = line.split("  ", maxsplit=1)
                if len(parts) != 2:
                    manifest_valid = False
                    break
                expected_hash, rel = parts
                target = ev_dir / _normalize_stored_path(rel)
                if not target.exists() or sha256_file(target) != expected_hash:
                    manifest_valid = False
                    break

    verified = bool(db_files) and not tampered and not missing and manifest_valid
    return IncidentVerifyResponse(
        incident_id=incident_id,
        verified=verified,
        checked_count=len(db_files),
        valid_count=valid_count,
        tampered_files=tampered,
        missing_files=missing,
        manifest_valid=manifest_valid,
        details=details,
    )


@router.get("/incidents/{incident_id}/report")
def download_incident_report(
    request: Request,
    incident_id: str,
    format: Literal["pdf", "html"] = "pdf",
) -> Response:
    """Download the 1-page PDF or HTML report for incident_id and audit-log access."""
    rt = _get_runtime(request)
    inc = rt.incident_repo.get_incident(incident_id)
    if inc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Incident '{incident_id}' not found",
        )
    ev_dir = _resolve_ev_dir_from_incident(rt, inc, incident_id)
    if ev_dir is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evidence pack not yet finalized for incident '{incident_id}'",
        )
    target = ev_dir / ("report.pdf" if format == "pdf" else "report.html")
    if not target.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report file '{target.name}' not found",
        )

    rt.audit_repo.log(
        action="INCIDENT_REPORT_ACCESSED",
        actor="api",
        target_type="incident",
        target_id=incident_id,
        created_at=rt.clock.iso_now(),
        metadata={"format": format},
    )
    media = "application/pdf" if format == "pdf" else "text/html"
    return FileResponse(path=target, media_type=media, filename=f"{incident_id}_report.{format}")


def _resolve_incident_ev_dir(rt: AppRuntime, incident_id: str) -> Path:
    inc = rt.incident_repo.get_incident(incident_id)
    if inc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Incident '{incident_id}' not found",
        )
    ev_dir = _resolve_ev_dir_from_incident(rt, inc, incident_id)
    if ev_dir is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evidence pack not available for incident '{incident_id}'",
        )
    return ev_dir


@router.get("/incidents/{incident_id}/clip")
def download_incident_clip(request: Request, incident_id: str) -> FileResponse:
    """Download the annotated clip.mp4 evidence video directly."""
    rt = _get_runtime(request)
    ev_dir = _resolve_incident_ev_dir(rt, incident_id)
    clip_path = ev_dir / "clip.mp4"
    if not clip_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Clip 'clip.mp4' not found for incident '{incident_id}'",
        )
    return FileResponse(
        path=clip_path,
        media_type="video/mp4",
        filename=f"{incident_id}_clip.mp4",
    )


@router.get("/incidents/{incident_id}/artifacts/{artifact_path:path}")
def download_incident_artifact(
    request: Request, incident_id: str, artifact_path: str
) -> FileResponse:
    """Safely serve keyframes, face/body crops, JSON metadata, or manifest from evidence_dir."""
    rt = _get_runtime(request)
    ev_dir = _resolve_incident_ev_dir(rt, incident_id).resolve()
    norm_artifact = _normalize_stored_path(artifact_path).lstrip("/")
    target = (ev_dir / norm_artifact).resolve()
    if not target.is_relative_to(ev_dir) or target == ev_dir:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid artifact path",
        )
    if not target.exists() or not target.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Artifact '{artifact_path}' not found",
        )
    suffix = target.suffix.lower()
    media_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".mp4": "video/mp4",
        ".pdf": "application/pdf",
        ".html": "text/html",
        ".json": "application/json",
        ".sha256": "text/plain",
    }
    return FileResponse(
        path=target,
        media_type=media_map.get(suffix, "application/octet-stream"),
    )


@router.get("/privacy/status", response_model=PrivacyStatusResponse)
def get_privacy_status(request: Request) -> PrivacyStatusResponse:
    """Return privacy compliance settings, live counts, and retention sweeper status."""
    rt = _get_runtime(request)
    return PrivacyStatusResponse(**rt.retention_worker.get_privacy_status())


@router.post("/privacy/retention/run", response_model=RetentionSweepResponse)
def run_retention_sweep(request: Request) -> RetentionSweepResponse:
    """Manually trigger an immediate Clock-aware retention purge sweep."""
    rt = _get_runtime(request)
    res = rt.retention_worker.run_sweep(actor="api")
    return RetentionSweepResponse(**res.to_dict())


@router.patch("/incidents/{incident_id}/review", response_model=IncidentSummarySchema)
def review_incident(
    request: Request,
    incident_id: str,
    payload: IncidentReviewRequest,
) -> IncidentSummarySchema:
    """Mark an incident TRUE_ALARM, FALSE_ALARM, or PENDING with immutable audit logging."""
    rt = _get_runtime(request)
    now_iso = rt.clock.iso_now()
    try:
        updated = rt.incident_repo.review_incident(
            incident_id,
            review_status=payload.review_status,
            reviewed_by=payload.reviewed_by,
            reviewed_at=now_iso,
        )
    except RecordNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    rt.audit_repo.log(
        action="INCIDENT_REVIEWED",
        actor=payload.reviewed_by,
        target_type="incident",
        target_id=incident_id,
        created_at=now_iso,
        metadata={"review_status": updated["review_status"]},
    )
    updated.pop("evidence_files", None)
    return IncidentSummarySchema(**updated)
