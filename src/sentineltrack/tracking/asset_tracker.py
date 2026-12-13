"""Home-zone occupancy verification (embedding + EMA) and asset lifecycle state machine."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np

from sentineltrack.clock import Clock
from sentineltrack.config import ThresholdsConfig
from sentineltrack.storage.repositories import AssetRepository, blob_to_vector
from sentineltrack.storage.vector_index import VectorIndex
from sentineltrack.tracking.bytetrack import Track, bbox_iou_matrix
from sentineltrack.tracking.person_id import PersonIdentityState
from sentineltrack.vision.async_worker import EmbeddingExecutor
from sentineltrack.vision.detector import BAG_CLASSES
from sentineltrack.vision.interfaces import ImageEmbedder
from sentineltrack.vision.pose import PersonPose

COMPATIBLE_CATEGORY_MAP: dict[str, frozenset[str]] = {
    "laptop": frozenset({"laptop"}),
    "phone": frozenset({"cell phone"}),
    "cell phone": frozenset({"cell phone"}),
    "monitor": frozenset({"tv"}),
    "tv": frozenset({"tv"}),
    "keyboard": frozenset({"keyboard"}),
    "mouse": frozenset({"mouse"}),
    "bag": BAG_CLASSES,
    "backpack": BAG_CLASSES,
    "handbag": BAG_CLASSES,
    "suitcase": BAG_CLASSES,
    "book": frozenset({"book"}),
}


def polygon_to_bbox(polygon: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [float(p[0]) for p in polygon]
    ys = [float(p[1]) for p in polygon]
    return (min(xs), min(ys), max(xs), max(ys))


def bbox_intersection_over_area(
    box_inner: tuple[float, float, float, float],
    box_outer: tuple[float, float, float, float],
) -> float:
    """Return fraction of box_inner's area overlapping box_outer."""
    ix1 = max(box_inner[0], box_outer[0])
    iy1 = max(box_inner[1], box_outer[1])
    ix2 = min(box_inner[2], box_outer[2])
    iy2 = min(box_inner[3], box_outer[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    inner_area = max(1e-6, (box_inner[2] - box_inner[0]) * (box_inner[3] - box_inner[1]))
    return float(inter / inner_area)


def _crop_bbox(frame: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray | None:
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, int(bbox[0])))
    y1 = max(0, min(h - 1, int(bbox[1])))
    x2 = max(x1 + 1, min(w, int(bbox[2])))
    y2 = max(y1 + 1, min(h, int(bbox[3])))
    crop = frame[y1:y2, x1:x2]
    return crop if crop.size > 0 and min(crop.shape[:2]) >= 8 else None


@dataclass
class AssetRuntimeState:
    """Mutable per-asset state tracked across frames."""

    asset_id: str
    name: str
    category: str
    high_value: bool
    home_camera_id: str
    home_polygon: list[list[float]]
    home_bbox: tuple[float, float, float, float]
    home_crop_embedding: np.ndarray | None
    visual_signature: np.ndarray | None
    state: str = "in_place"  # in_place | in_hand | moved | concealed | out_of_view | checked_out | missing
    track_id: int | None = None
    last_bbox: tuple[float, float, float, float] | None = None
    last_camera_id: str = ""
    last_seen_ts: float = 0.0
    unseen_since_ts: float | None = None
    home_empty_since_ts: float | None = None
    home_occupied: bool = True
    last_holder_person_id: str | None = None
    last_holder_label: str | None = None
    last_holder_track_id: int | None = None
    concealed_in_bag_track_id: int | None = None
    ema_bg_gray: np.ndarray | None = None
    zone_empty_streak: int = 0
    last_zone_check_frame: int = -100
    last_zone_cos: float = 1.0
    last_ema_fg_ratio: float = 0.0


@dataclass
class TrackEmbeddingCacheEntry:
    embedding: np.ndarray | None = None
    last_frame_idx: int = -100


@dataclass(frozen=True)
class AssetTransition:
    """State change emitted during a frame update."""

    asset_id: str
    prev_state: str
    new_state: str
    ts: float
    camera_id: str
    holder_person_id: str | None
    holder_label: str | None


class AssetStateManager:
    """Tracks registered assets, disambiguates identical items, and drives M2 state machine."""

    def __init__(
        self,
        *,
        asset_repo: AssetRepository,
        asset_index: VectorIndex,
        image_embedder: ImageEmbedder,
        executor: EmbeddingExecutor,
        thresholds: ThresholdsConfig,
        clock: Clock,
        dim: int = 512,
    ) -> None:
        self.asset_repo = asset_repo
        self.asset_index = asset_index
        self.image_embedder = image_embedder
        self.executor = executor
        self.thresholds = thresholds
        self.clock = clock
        self.dim = dim

        self._lock = threading.RLock()
        self._assets: dict[str, AssetRuntimeState] = {}
        self._track_embs: dict[int, TrackEmbeddingCacheEntry] = {}

    def sync_from_repository(self) -> int:
        """Load registered assets from SQLite into live AssetRuntimeState map."""
        rows = self.asset_repo.list_assets()
        now_ts = self.clock.now_ts()
        loaded = 0
        with self._lock:
            for item in rows:
                aid = item["id"]
                if aid in self._assets:
                    continue
                raw_row = self.asset_repo.get_asset(aid)
                home_emb = (
                    blob_to_vector(raw_row["home_crop_embedding"], self.dim)
                    if raw_row and raw_row.get("home_crop_embedding") is not None
                    else None
                )
                vis_sig = (
                    blob_to_vector(raw_row["visual_signature"], self.dim)
                    if raw_row and raw_row.get("visual_signature") is not None
                    else None
                )
                poly = item["home_polygon"]
                self._assets[aid] = AssetRuntimeState(
                    asset_id=aid,
                    name=item["name"],
                    category=item["category"].lower(),
                    high_value=bool(item["high_value"]),
                    home_camera_id=item["home_camera_id"],
                    home_polygon=poly,
                    home_bbox=polygon_to_bbox(poly),
                    home_crop_embedding=home_emb,
                    visual_signature=vis_sig,
                    state=item["current_state"],
                    last_camera_id=item["last_camera_id"] or item["home_camera_id"],
                    last_seen_ts=now_ts,
                )
                loaded += 1
        return loaded

    def get_states(self) -> dict[str, AssetRuntimeState]:
        with self._lock:
            return {k: v for k, v in self._assets.items()}

    def _is_person_occluding_zone(
        self,
        home_bbox: tuple[float, float, float, float],
        person_tracks: list[Track],
    ) -> bool:
        for p in person_tracks:
            if bbox_intersection_over_area(home_bbox, p.bbox_xyxy) >= 0.15:
                return True
        return False

    def _evaluate_home_zone(
        self,
        asset: AssetRuntimeState,
        frame_bgr: np.ndarray,
        *,
        person_tracks: list[Track],
        coco_present_at_home: bool,
        frame_idx: int,
        ts: float,
    ) -> bool:
        """Check home zone occupancy via embedding cosine + EMA foreground mask with occlusion guard."""
        if self._is_person_occluding_zone(asset.home_bbox, person_tracks):
            return asset.home_occupied

        crop = _crop_bbox(frame_bgr, asset.home_bbox)
        if crop is None:
            return asset.home_occupied

        gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (64, 64)).astype(np.float32)
        if asset.ema_bg_gray is None:
            asset.ema_bg_gray = gray.copy()

        diff = np.abs(gray - asset.ema_bg_gray)
        fg_ratio = float(np.mean(diff > 22.0))
        asset.last_ema_fg_ratio = fg_ratio

        zone_cadence = 3 if fg_ratio >= 0.08 else 30
        if (frame_idx - asset.last_zone_check_frame) >= zone_cadence or coco_present_at_home:
            asset.last_zone_check_frame = frame_idx
            crop_copy = crop.copy()

            def _zone_job(a: AssetRuntimeState = asset, img: np.ndarray = crop_copy) -> None:
                if a.home_crop_embedding is None:
                    return
                live_emb = self.image_embedder.embed_image(img)
                a.last_zone_cos = float(np.dot(live_emb, a.home_crop_embedding))

            self.executor.submit(_zone_job)

        cos_ok = (
            asset.last_zone_cos >= self.thresholds.zone_occupancy_threshold
            if asset.home_crop_embedding is not None
            else True
        )
        occupied_now = coco_present_at_home or (cos_ok and fg_ratio < 0.35)

        if occupied_now:
            asset.zone_empty_streak = 0
            asset.home_empty_since_ts = None
            asset.home_occupied = True
            # Slowly adapt EMA background only while home zone is stable and unobstructed
            asset.ema_bg_gray = (0.98 * asset.ema_bg_gray) + (0.02 * gray)
        else:
            asset.zone_empty_streak += 1
            if asset.zone_empty_streak >= 3:
                asset.home_occupied = False
                if asset.home_empty_since_ts is None:
                    asset.home_empty_since_ts = ts
        return asset.home_occupied

    def _category_compatible(self, asset_cat: str, det_class: str) -> bool:
        allowed = COMPATIBLE_CATEGORY_MAP.get(asset_cat)
        if allowed is None:
            return True
        return det_class in allowed

    def _find_holding_person(
        self,
        asset_bbox: tuple[float, float, float, float],
        person_tracks: list[Track],
        poses_by_track: dict[int, PersonPose],
        identities: dict[int, PersonIdentityState],
    ) -> tuple[int | None, str | None, str | None]:
        """Determine if a person's wrist (or expanded hand zone) is holding asset_bbox."""
        acx = 0.5 * (asset_bbox[0] + asset_bbox[2])
        acy = 0.5 * (asset_bbox[1] + asset_bbox[3])

        for p_trk in person_tracks:
            p_h = max(1.0, p_trk.bbox_xyxy[3] - p_trk.bbox_xyxy[1])
            pose = poses_by_track.get(p_trk.track_id)
            if pose is not None:
                wrists = pose.wrists(min_conf=0.20)
                for wx, wy in wrists:
                    dist = float(np.hypot(wx - acx, wy - acy))
                    inside = (
                        asset_bbox[0] - 12 <= wx <= asset_bbox[2] + 12
                        and asset_bbox[1] - 12 <= wy <= asset_bbox[3] + 12
                    )
                    if inside or (dist / p_h) <= 0.18:
                        ident = identities.get(p_trk.track_id)
                        return (
                            p_trk.track_id,
                            ident.person_id if ident else None,
                            ident.label if ident else None,
                        )
        return None, None, None

    def _check_concealed(
        self,
        asset: AssetRuntimeState,
        bag_tracks: list[Track],
        person_tracks: list[Track],
        identities: dict[int, PersonIdentityState],
    ) -> bool:
        if asset.last_bbox is None:
            return False
        if asset.state not in {"in_hand", "moved", "concealed"}:
            return False

        # If already concealed inside a tracked bag or carried by a tracked person, follow them!
        if asset.state == "concealed":
            if asset.concealed_in_bag_track_id is not None:
                for bag in bag_tracks:
                    if bag.track_id == asset.concealed_in_bag_track_id:
                        asset.last_bbox = bag.bbox_xyxy
                        if asset.last_holder_track_id is not None and asset.last_holder_track_id in identities:
                            idn = identities[asset.last_holder_track_id]
                            asset.last_holder_person_id = idn.person_id
                            asset.last_holder_label = idn.label
                        return True
            if asset.last_holder_track_id is not None:
                for p in person_tracks:
                    if p.track_id == asset.last_holder_track_id:
                        asset.last_bbox = p.bbox_xyxy
                        ident = identities.get(p.track_id)
                        if ident is not None:
                            asset.last_holder_person_id = ident.person_id
                            asset.last_holder_label = ident.label
                        return True

        for bag in bag_tracks:
            if bbox_intersection_over_area(asset.last_bbox, bag.bbox_xyxy) >= 0.55:
                asset.concealed_in_bag_track_id = bag.track_id
                asset.last_bbox = bag.bbox_xyxy
                return True
        for p in person_tracks:
            if bbox_intersection_over_area(asset.last_bbox, p.bbox_xyxy) >= 0.55:
                asset.concealed_in_bag_track_id = None
                ident = identities.get(p.track_id)
                asset.last_holder_track_id = p.track_id
                if ident is not None:
                    asset.last_holder_person_id = ident.person_id
                    asset.last_holder_label = ident.label
                return True

        asset.concealed_in_bag_track_id = None
        return False

    def update(
        self,
        *,
        camera_id: str,
        frame_bgr: np.ndarray,
        object_tracks: list[Track],
        person_tracks: list[Track],
        poses_by_track: dict[int, PersonPose],
        identities: dict[int, PersonIdentityState],
        frame_idx: int,
        ts: float,
    ) -> list[AssetTransition]:
        """Update all registered assets for camera_id and return any state transitions."""
        transitions: list[AssetTransition] = []
        bag_tracks = [t for t in object_tracks if t.class_name in BAG_CLASSES]
        asset_tracks = [t for t in object_tracks if t.class_name != "person"]

        # Schedule visual embeddings for new or refreshed object tracks
        for trk in asset_tracks:
            entry = self._track_embs.setdefault(trk.track_id, TrackEmbeddingCacheEntry())
            if entry.embedding is None or (frame_idx - entry.last_frame_idx) >= 20:
                entry.last_frame_idx = frame_idx
                crop = _crop_bbox(frame_bgr, trk.bbox_xyxy)
                if crop is not None:
                    crop_copy = crop.copy()

                    def _emb_job(
                        e: TrackEmbeddingCacheEntry = entry, img: np.ndarray = crop_copy
                    ) -> None:
                        e.embedding = self.image_embedder.embed_image(img)

                    self.executor.submit(_emb_job)

        with self._lock:
            matched_asset_to_track: dict[str, Track] = {}
            used_track_ids: set[int] = set()

            # 1. Existing track_id continuation
            for aid, asset in self._assets.items():
                if asset.track_id is not None:
                    for trk in asset_tracks:
                        if trk.track_id == asset.track_id and trk.track_id not in used_track_ids:
                            matched_asset_to_track[aid] = trk
                            used_track_ids.add(trk.track_id)
                            break

            # 2. Home-zone spatial anchor on home camera
            for aid, asset in self._assets.items():
                if aid in matched_asset_to_track or asset.home_camera_id != camera_id:
                    continue
                for trk in asset_tracks:
                    if trk.track_id in used_track_ids:
                        continue
                    if not self._category_compatible(asset.category, trk.class_name):
                        continue
                    iou = float(
                        bbox_iou_matrix(
                            np.array([asset.home_bbox], dtype=np.float32),
                            np.array([trk.bbox_xyxy], dtype=np.float32),
                        )[0, 0]
                    )
                    if iou >= 0.35:
                        matched_asset_to_track[aid] = trk
                        used_track_ids.add(trk.track_id)
                        break

            # 3. Displaced identical-asset visual signature matching
            for aid, asset in self._assets.items():
                if aid in matched_asset_to_track or asset.visual_signature is None:
                    continue
                best_trk: Track | None = None
                best_score = 0.0
                for trk in asset_tracks:
                    if trk.track_id in used_track_ids:
                        continue
                    if not self._category_compatible(asset.category, trk.class_name):
                        continue
                    t_emb = self._track_embs.get(trk.track_id)
                    if t_emb is None or t_emb.embedding is None:
                        continue
                    vis_sim = float(np.dot(t_emb.embedding, asset.visual_signature))
                    if asset.last_bbox is not None:
                        c1 = (
                            0.5 * (asset.last_bbox[0] + asset.last_bbox[2]),
                            0.5 * (asset.last_bbox[1] + asset.last_bbox[3]),
                        )
                        c2 = (
                            0.5 * (trk.bbox_xyxy[0] + trk.bbox_xyxy[2]),
                            0.5 * (trk.bbox_xyxy[1] + trk.bbox_xyxy[3]),
                        )
                        dist = float(np.hypot(c1[0] - c2[0], c1[1] - c2[1]))
                        spatial = float(np.exp(-dist / 320.0))
                    else:
                        spatial = 0.5
                    score = 0.75 * vis_sim + 0.25 * spatial
                    if score >= self.thresholds.asset_match_threshold and score > best_score:
                        best_score = score
                        best_trk = trk
                if best_trk is not None:
                    matched_asset_to_track[aid] = best_trk
                    used_track_ids.add(best_trk.track_id)

            # 4. Update state machine for each registered asset
            now_iso = self.clock.iso_now()
            for aid, asset in self._assets.items():
                prev_state = asset.state
                matched_trk: Track | None = matched_asset_to_track.get(aid)
                at_home = False
                if matched_trk is not None and asset.home_camera_id == camera_id:
                    at_home = (
                        float(
                            bbox_iou_matrix(
                                np.array([asset.home_bbox], dtype=np.float32),
                                np.array([matched_trk.bbox_xyxy], dtype=np.float32),
                            )[0, 0]
                        )
                        >= 0.35
                    )

                home_occupied = asset.home_occupied
                if asset.home_camera_id == camera_id:
                    home_occupied = self._evaluate_home_zone(
                        asset,
                        frame_bgr,
                        person_tracks=person_tracks,
                        coco_present_at_home=at_home,
                        frame_idx=frame_idx,
                        ts=ts,
                    )

                if matched_trk is not None:
                    asset.track_id = matched_trk.track_id
                    asset.concealed_in_bag_track_id = None
                    asset.last_bbox = matched_trk.bbox_xyxy
                    asset.last_camera_id = camera_id
                    asset.last_seen_ts = ts
                    asset.unseen_since_ts = None

                    h_tid, h_pid, h_label = self._find_holding_person(
                        matched_trk.bbox_xyxy, person_tracks, poses_by_track, identities
                    )
                    if h_tid is not None:
                        asset.last_holder_track_id = h_tid
                        if h_pid is not None or h_label is not None:
                            asset.last_holder_person_id = h_pid
                            asset.last_holder_label = h_label
                        asset.state = "in_hand"
                    elif at_home:
                        asset.state = "in_place"
                    else:
                        asset.state = "moved"

                elif self._check_concealed(asset, bag_tracks, person_tracks, identities):
                    asset.track_id = None
                    if asset.unseen_since_ts is None:
                        asset.unseen_since_ts = ts
                    asset.state = "concealed"

                elif (
                    asset.home_camera_id == camera_id
                    and home_occupied
                    and asset.state not in {"in_hand", "concealed"}
                ):
                    asset.last_seen_ts = ts
                    asset.unseen_since_ts = None
                    asset.state = "in_place"
                    asset.track_id = None

                else:
                    # Asset currently not matched on this frame
                    asset.track_id = None
                    if asset.unseen_since_ts is None:
                        asset.unseen_since_ts = ts

                    active_co = self.asset_repo.get_active_checkout(aid, at_iso=now_iso)
                    borrower_verified = (
                        active_co is not None
                        and asset.last_holder_person_id is not None
                        and asset.last_holder_person_id == active_co["borrower_id"]
                    )
                    if borrower_verified:
                        asset.state = "checked_out"
                    else:
                        elapsed_unseen = ts - asset.unseen_since_ts
                        if (
                            not asset.home_occupied
                            and elapsed_unseen > self.thresholds.missing_timeout_s
                        ):
                            asset.state = "missing"
                        elif asset.state in {"in_place", "in_hand", "moved", "concealed", "checked_out"}:
                            asset.state = "out_of_view"

                if asset.state != prev_state:
                    transitions.append(
                        AssetTransition(
                            asset_id=aid,
                            prev_state=prev_state,
                            new_state=asset.state,
                            ts=ts,
                            camera_id=camera_id,
                            holder_person_id=asset.last_holder_person_id,
                            holder_label=asset.last_holder_label,
                        )
                    )
        return transitions
