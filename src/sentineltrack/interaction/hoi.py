"""Height-normalized wrist/bag Person-Object Interaction (HOI) detector and handover chains."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from sentineltrack.config import ExitPolygonConfig
from sentineltrack.tracking.asset_tracker import (
    AssetRuntimeState,
    bbox_intersection_over_area,
)
from sentineltrack.tracking.bytetrack import Track
from sentineltrack.tracking.person_id import PersonIdentityState
from sentineltrack.vision.detector import BAG_CLASSES
from sentineltrack.vision.pose import PersonPose


@dataclass(frozen=True)
class HandoverLink:
    """Single link in an ordered person-to-person asset handover chain."""

    from_person_id: str | None
    from_label: str
    to_person_id: str | None
    to_label: str
    camera_id: str
    ts: float
    occurred_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_person_id": self.from_person_id,
            "from_label": self.from_label,
            "to_person_id": self.to_person_id,
            "to_label": self.to_label,
            "camera_id": self.camera_id,
            "ts": self.ts,
            "occurred_at": self.occurred_at,
        }


@dataclass(frozen=True)
class HOIEvent:
    """Discrete person-object interaction event emitted by HOIDetector."""

    event_type: str  # PICKED_UP | PUT_DOWN | PLACED_IN_BAG | HANDED_OVER | CARRIED_OUT_OF_ZONE
    asset_id: str
    camera_id: str
    ts: float
    occurred_at: str
    person_track_id: int | None
    person_id: str | None
    person_label: str | None
    identity_confidence: float | None
    position_bbox: tuple[float, float, float, float] | None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _AssetHOIState:
    active_holder_track_id: int | None = None
    active_holder_person_id: str | None = None
    active_holder_label: str | None = None
    active_holder_conf: float = 0.0
    couple_candidate_track_id: int | None = None
    couple_start_ts: float | None = None
    detach_start_ts: float | None = None
    last_release_ts: float | None = None
    last_released_track_id: int | None = None
    last_released_person_id: str | None = None
    last_released_label: str | None = None
    last_bbox: tuple[float, float, float, float] | None = None
    last_bbox_ts: float | None = None
    bag_overlap_start_ts: float | None = None
    bag_class_name: str | None = None
    placed_in_bag_emitted: bool = False
    carried_out_emitted: bool = False
    handover_chain: list[HandoverLink] = field(default_factory=list)


def _point_in_polygons(
    pt_xy: tuple[float, float],
    polygons: list[ExitPolygonConfig],
) -> str | None:
    for poly in polygons:
        if len(poly.points) < 3:
            continue
        contour = np.array(poly.points, dtype=np.float32).reshape((-1, 1, 2))
        if cv2.pointPolygonTest(contour, pt_xy, False) >= 0:
            return poly.name
    return None


def _bbox_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    return (0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3]))


def _bbox_diag(bbox: tuple[float, float, float, float]) -> float:
    return float(np.hypot(max(1.0, bbox[2] - bbox[0]), max(1.0, bbox[3] - bbox[1])))


class HOIDetector:
    """Clock-gated person-object interaction detector using wrist proximity and bag IoA."""

    def __init__(
        self,
        *,
        pick_up_wrist_ratio: float = 0.18,
        put_down_wrist_ratio: float = 0.25,
        bag_ioa_threshold: float = 0.55,
        pick_up_dwell_s: float = 0.18,
        put_down_dwell_s: float = 0.35,
        conceal_dwell_s: float = 0.18,
        handover_window_s: float = 2.5,
        max_put_down_speed_px_s: float = 45.0,
    ) -> None:
        self.pick_up_wrist_ratio = float(pick_up_wrist_ratio)
        self.put_down_wrist_ratio = float(put_down_wrist_ratio)
        self.bag_ioa_threshold = float(bag_ioa_threshold)
        self.pick_up_dwell_s = float(pick_up_dwell_s)
        self.put_down_dwell_s = float(put_down_dwell_s)
        self.conceal_dwell_s = float(conceal_dwell_s)
        self.handover_window_s = float(handover_window_s)
        self.max_put_down_speed_px_s = float(max_put_down_speed_px_s)
        self._states: dict[str, _AssetHOIState] = {}

    def get_handover_chain(self, asset_id: str) -> list[HandoverLink]:
        st = self._states.get(asset_id)
        return list(st.handover_chain) if st is not None else []

    def reset_episode(self, asset_id: str) -> None:
        self._states.pop(asset_id, None)

    def _wrist_coupling_for_person(
        self,
        asset_bbox: tuple[float, float, float, float],
        person_trk: Track,
        pose: PersonPose | None,
    ) -> tuple[bool, bool]:
        """Return (is_coupled, is_detached) normalized by person height H_p."""
        if pose is None:
            return False, False
        wrists = pose.wrists(min_conf=0.20)
        if not wrists:
            return False, False
        p_h = max(1.0, person_trk.bbox_xyxy[3] - person_trk.bbox_xyxy[1])
        acx, acy = _bbox_center(asset_bbox)
        min_ratio = min(float(np.hypot(wx - acx, wy - acy)) / p_h for wx, wy in wrists)
        inside_expanded = any(
            (asset_bbox[0] - 12.0 <= wx <= asset_bbox[2] + 12.0)
            and (asset_bbox[1] - 12.0 <= wy <= asset_bbox[3] + 12.0)
            for wx, wy in wrists
        )
        coupled = inside_expanded or min_ratio <= self.pick_up_wrist_ratio
        detached = (not inside_expanded) and (min_ratio > self.put_down_wrist_ratio)
        return coupled, detached

    def update(
        self,
        *,
        camera_id: str,
        assets: dict[str, AssetRuntimeState],
        person_tracks: list[Track],
        object_tracks: list[Track],
        poses_by_track: dict[int, PersonPose],
        identities: dict[int, PersonIdentityState],
        exit_polygons: list[ExitPolygonConfig],
        restricted_zones: list[ExitPolygonConfig],
        ts: float,
        occurred_at: str,
    ) -> list[HOIEvent]:
        """Evaluate all tracked assets and emit discrete HOI events."""
        events: list[HOIEvent] = []
        person_by_tid = {t.track_id: t for t in person_tracks}
        bag_tracks = [t for t in object_tracks if t.class_name in BAG_CLASSES]
        zones = [*exit_polygons, *restricted_zones]

        for aid, asset in assets.items():
            st = self._states.setdefault(aid, _AssetHOIState())

            # Clear episode-scoped flags when asset securely returns to home place
            if asset.state == "in_place" and st.active_holder_track_id is None:
                st.placed_in_bag_emitted = False
                st.carried_out_emitted = False
                st.handover_chain.clear()

            # Sync identity updates onto active holder track if face/body resolved asynchronously
            if st.active_holder_track_id is not None:
                cur_ident = identities.get(st.active_holder_track_id)
                if cur_ident is not None:
                    st.active_holder_person_id = cur_ident.person_id
                    st.active_holder_label = cur_ident.label
                    st.active_holder_conf = cur_ident.confidence

            # 1. Check wrist coupling / detachment when asset box is visible
            asset_bbox = asset.last_bbox if asset.track_id is not None else None
            if asset_bbox is not None:
                speed_px_s = 0.0
                if st.last_bbox is not None and st.last_bbox_ts is not None:
                    dt = ts - st.last_bbox_ts
                    if dt > 1e-4:
                        c0 = _bbox_center(st.last_bbox)
                        c1 = _bbox_center(asset_bbox)
                        speed_px_s = float(np.hypot(c1[0] - c0[0], c1[1] - c0[1])) / dt
                st.last_bbox = asset_bbox
                st.last_bbox_ts = ts

                home_c = _bbox_center(asset.home_bbox)
                cur_c = _bbox_center(asset_bbox)
                disp = float(np.hypot(cur_c[0] - home_c[0], cur_c[1] - home_c[1]))
                displaced_from_home = disp > (0.08 * _bbox_diag(asset.home_bbox))

                coupled_persons: list[tuple[Track, PersonIdentityState | None]] = []
                for p_trk in person_tracks:
                    coupled, _ = self._wrist_coupling_for_person(
                        asset_bbox, p_trk, poses_by_track.get(p_trk.track_id)
                    )
                    if coupled:
                        coupled_persons.append((p_trk, identities.get(p_trk.track_id)))

                # Case A: Direct handover from active holder to another coupled person
                if st.active_holder_track_id is not None:
                    holder_trk = person_by_tid.get(st.active_holder_track_id)
                    holder_detached = False
                    if holder_trk is not None:
                        _, holder_detached = self._wrist_coupling_for_person(
                            asset_bbox, holder_trk, poses_by_track.get(holder_trk.track_id)
                        )
                    other_coupled = [
                        (p, idn) for p, idn in coupled_persons if p.track_id != st.active_holder_track_id
                    ]
                    if other_coupled and (holder_detached or holder_trk is None):
                        new_p, new_idn = other_coupled[0]
                        new_pid = new_idn.person_id if new_idn else None
                        new_lbl = new_idn.label if new_idn else f"Track #{new_p.track_id}"
                        new_conf = new_idn.confidence if new_idn else 0.0
                        link = HandoverLink(
                            from_person_id=st.active_holder_person_id,
                            from_label=st.active_holder_label or f"Track #{st.active_holder_track_id}",
                            to_person_id=new_pid,
                            to_label=new_lbl,
                            camera_id=camera_id,
                            ts=ts,
                            occurred_at=occurred_at,
                        )
                        st.handover_chain.append(link)
                        events.append(
                            HOIEvent(
                                event_type="HANDED_OVER",
                                asset_id=aid,
                                camera_id=camera_id,
                                ts=ts,
                                occurred_at=occurred_at,
                                person_track_id=new_p.track_id,
                                person_id=new_pid,
                                person_label=new_lbl,
                                identity_confidence=new_conf,
                                position_bbox=asset_bbox,
                                metadata={
                                    "from_track_id": st.active_holder_track_id,
                                    "from_person_id": link.from_person_id,
                                    "from_label": link.from_label,
                                    "to_track_id": new_p.track_id,
                                    "to_person_id": link.to_person_id,
                                    "to_label": link.to_label,
                                    "handover_chain": [hl.to_dict() for hl in st.handover_chain],
                                },
                            )
                        )
                        st.active_holder_track_id = new_p.track_id
                        st.active_holder_person_id = new_pid
                        st.active_holder_label = new_lbl
                        st.active_holder_conf = new_conf
                        st.detach_start_ts = None
                        st.couple_candidate_track_id = None
                        st.couple_start_ts = None

                # Case B: Initial PICKED_UP (or delayed HANDED_OVER within handover_window_s)
                if st.active_holder_track_id is None and coupled_persons and (
                    displaced_from_home or asset.state == "in_hand"
                ):
                    cand_p, cand_idn = coupled_persons[0]
                    if st.couple_candidate_track_id != cand_p.track_id:
                        st.couple_candidate_track_id = cand_p.track_id
                        st.couple_start_ts = ts
                    assert st.couple_start_ts is not None
                    if (ts - st.couple_start_ts) >= self.pick_up_dwell_s:
                        cand_pid = cand_idn.person_id if cand_idn else None
                        cand_lbl = cand_idn.label if cand_idn else f"Track #{cand_p.track_id}"
                        cand_conf = cand_idn.confidence if cand_idn else 0.0
                        st.active_holder_track_id = cand_p.track_id
                        st.active_holder_person_id = cand_pid
                        st.active_holder_label = cand_lbl
                        st.active_holder_conf = cand_conf
                        st.detach_start_ts = None
                        st.placed_in_bag_emitted = False

                        events.append(
                            HOIEvent(
                                event_type="PICKED_UP",
                                asset_id=aid,
                                camera_id=camera_id,
                                ts=ts,
                                occurred_at=occurred_at,
                                person_track_id=cand_p.track_id,
                                person_id=cand_pid,
                                person_label=cand_lbl,
                                identity_confidence=cand_conf,
                                position_bbox=asset_bbox,
                            )
                        )

                        # Delayed handover if released recently by a different person
                        if (
                            st.last_release_ts is not None
                            and (ts - st.last_release_ts) <= self.handover_window_s
                            and st.last_released_track_id != cand_p.track_id
                        ):
                            link = HandoverLink(
                                from_person_id=st.last_released_person_id,
                                from_label=st.last_released_label or "Unknown",
                                to_person_id=cand_pid,
                                to_label=cand_lbl,
                                camera_id=camera_id,
                                ts=ts,
                                occurred_at=occurred_at,
                            )
                            st.handover_chain.append(link)
                            events.append(
                                HOIEvent(
                                    event_type="HANDED_OVER",
                                    asset_id=aid,
                                    camera_id=camera_id,
                                    ts=ts,
                                    occurred_at=occurred_at,
                                    person_track_id=cand_p.track_id,
                                    person_id=cand_pid,
                                    person_label=cand_lbl,
                                    identity_confidence=cand_conf,
                                    position_bbox=asset_bbox,
                                    metadata={
                                        "from_track_id": st.last_released_track_id,
                                        "from_person_id": link.from_person_id,
                                        "from_label": link.from_label,
                                        "to_track_id": cand_p.track_id,
                                        "to_person_id": link.to_person_id,
                                        "to_label": link.to_label,
                                        "handover_chain": [hl.to_dict() for hl in st.handover_chain],
                                    },
                                )
                            )
                elif not coupled_persons:
                    st.couple_candidate_track_id = None
                    st.couple_start_ts = None

                # Case C: PUT_DOWN when holder detaches and asset comes to rest
                if st.active_holder_track_id is not None:
                    holder_trk = person_by_tid.get(st.active_holder_track_id)
                    detached_now = False
                    if holder_trk is not None:
                        _, detached_now = self._wrist_coupling_for_person(
                            asset_bbox, holder_trk, poses_by_track.get(holder_trk.track_id)
                        )
                    elif not coupled_persons:
                        detached_now = True

                    if detached_now and speed_px_s <= self.max_put_down_speed_px_s:
                        if st.detach_start_ts is None:
                            st.detach_start_ts = ts
                        if (ts - st.detach_start_ts) >= self.put_down_dwell_s:
                            events.append(
                                HOIEvent(
                                    event_type="PUT_DOWN",
                                    asset_id=aid,
                                    camera_id=camera_id,
                                    ts=ts,
                                    occurred_at=occurred_at,
                                    person_track_id=st.active_holder_track_id,
                                    person_id=st.active_holder_person_id,
                                    person_label=st.active_holder_label,
                                    identity_confidence=st.active_holder_conf,
                                    position_bbox=asset_bbox,
                                )
                            )
                            st.last_release_ts = ts
                            st.last_released_track_id = st.active_holder_track_id
                            st.last_released_person_id = st.active_holder_person_id
                            st.last_released_label = st.active_holder_label
                            st.active_holder_track_id = None
                            st.active_holder_person_id = None
                            st.active_holder_label = None
                            st.detach_start_ts = None
                    else:
                        st.detach_start_ts = None

            # 2. PLACED_IN_BAG when asset is concealed or overlaps carried bag (>= 0.55 IoA)
            if (
                not st.placed_in_bag_emitted
                and asset.last_bbox is not None
                and asset.track_id is None
                and asset.state in {"concealed", "in_hand", "moved"}
            ):
                matched_bag: Track | None = None
                for bag in bag_tracks:
                    if bbox_intersection_over_area(asset.last_bbox, bag.bbox_xyxy) >= self.bag_ioa_threshold:
                        matched_bag = bag
                        break
                if matched_bag is not None:
                    if st.bag_overlap_start_ts is None:
                        st.bag_overlap_start_ts = ts
                        st.bag_class_name = matched_bag.class_name
                    if (ts - st.bag_overlap_start_ts) >= self.conceal_dwell_s:
                        st.placed_in_bag_emitted = True
                        pid = st.active_holder_person_id or asset.last_holder_person_id
                        lbl = st.active_holder_label or asset.last_holder_label
                        tid = st.active_holder_track_id or asset.last_holder_track_id
                        events.append(
                            HOIEvent(
                                event_type="PLACED_IN_BAG",
                                asset_id=aid,
                                camera_id=camera_id,
                                ts=ts,
                                occurred_at=occurred_at,
                                person_track_id=tid,
                                person_id=pid,
                                person_label=lbl,
                                identity_confidence=st.active_holder_conf,
                                position_bbox=matched_bag.bbox_xyxy,
                                metadata={"bag_class": matched_bag.class_name},
                            )
                        )
                else:
                    st.bag_overlap_start_ts = None
            elif asset.track_id is not None:
                st.bag_overlap_start_ts = None

            # 3. CARRIED_OUT_OF_ZONE (carrier enters exit/restricted zone or leaves FOV while carrying)
            carrier_tid = st.active_holder_track_id or asset.last_holder_track_id
            carrier_trk = person_by_tid.get(carrier_tid) if carrier_tid is not None else None
            carrying_state = asset.state in {"in_hand", "concealed"} or st.active_holder_track_id is not None

            if not st.carried_out_emitted and carrying_state:
                entered_zone: str | None = None
                pos_bbox = asset.last_bbox
                if carrier_trk is not None and zones:
                    cx, cy = _bbox_center(carrier_trk.bbox_xyxy)
                    foot_xy = (cx, carrier_trk.bbox_xyxy[3])
                    entered_zone = _point_in_polygons(foot_xy, zones) or _point_in_polygons(
                        (cx, cy), zones
                    )
                    pos_bbox = carrier_trk.bbox_xyxy
                elif asset.state == "out_of_view" and carrier_trk is None:
                    entered_zone = "camera_fov_exit"

                if entered_zone is not None:
                    st.carried_out_emitted = True
                    pid = st.active_holder_person_id or asset.last_holder_person_id
                    lbl = st.active_holder_label or asset.last_holder_label
                    events.append(
                        HOIEvent(
                            event_type="CARRIED_OUT_OF_ZONE",
                            asset_id=aid,
                            camera_id=camera_id,
                            ts=ts,
                            occurred_at=occurred_at,
                            person_track_id=carrier_tid,
                            person_id=pid,
                            person_label=lbl,
                            identity_confidence=st.active_holder_conf,
                            position_bbox=pos_bbox,
                            metadata={"zone": entered_zone},
                        )
                    )

        return events
