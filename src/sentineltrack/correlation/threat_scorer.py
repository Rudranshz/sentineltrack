"""Explainable 0-100 threat scorer with unified auth, borrower override, and missing floor."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np

from sentineltrack.config import ExitPolygonConfig, ThreatWeightsConfig, ThresholdsConfig
from sentineltrack.storage.repositories import AssetRepository, AuthorizationResult


@dataclass(frozen=True)
class ThreatReason:
    """Single explainable scoring factor attached to a threat assessment."""

    signal: str
    points: int
    label: str

    def to_dict(self) -> dict[str, Any]:
        return {"signal": self.signal, "points": self.points, "label": self.label}


@dataclass(frozen=True)
class ThreatContext:
    """All vision, HOI, identity, and Clock signals needed to score an episode."""

    asset_id: str
    asset_high_value: bool
    asset_state: str
    person_id: str | None
    person_label: str
    person_role: str | None
    ts: float
    local_dt: datetime
    at_iso: str
    concealed: bool = False
    moving_to_exit: bool = False
    loitering_head_scan: bool = False
    is_missing: bool = False
    is_handling_or_loitering: bool = False
    out_of_place_duration_s: float = 0.0


@dataclass(frozen=True)
class ThreatAssessment:
    """Explainable threat score [0, 100], severity, and top reasons."""

    asset_id: str
    person_id: str | None
    person_label: str
    threat_score: int
    severity: str  # INFO | WARNING | CRITICAL
    reasons: list[ThreatReason]
    authorization: AuthorizationResult
    is_verified_checkout: bool
    assessed_at_iso: str


def compute_moving_to_exit(
    *,
    person_bbox: tuple[float, float, float, float] | None,
    velocity_xy: tuple[float, float] | None,
    exit_polygons: list[ExitPolygonConfig],
    carried_out_of_zone: bool = False,
    min_speed_px: float = 2.0,
    cos_threshold: float = 0.6,
) -> bool:
    """Detect whether carrier is moving toward an exit polygon or crossed an exit zone."""
    if carried_out_of_zone:
        return True
    if person_bbox is None or velocity_xy is None or not exit_polygons:
        return False
    vx, vy = float(velocity_xy[0]), float(velocity_xy[1])
    speed = float(np.hypot(vx, vy))
    if speed < min_speed_px:
        return False

    pcx = 0.5 * (person_bbox[0] + person_bbox[2])
    pcy = 0.5 * (person_bbox[1] + person_bbox[3])
    for poly in exit_polygons:
        if not poly.points:
            continue
        pts = np.array(poly.points, dtype=np.float32)
        ecx = float(np.mean(pts[:, 0]))
        ecy = float(np.mean(pts[:, 1]))
        dx, dy = ecx - pcx, ecy - pcy
        dist = float(np.hypot(dx, dy))
        if dist < 1e-3:
            return True
        cos_sim = (vx * dx + vy * dy) / (speed * dist)
        if cos_sim > cos_threshold:
            return True
    return False


class ExplainableThreatScorer:
    """Calibrated additive threat scorer with verified check-out override and missing floor 75."""

    def __init__(
        self,
        *,
        asset_repo: AssetRepository,
        threat_cfg: ThreatWeightsConfig,
        thresholds: ThresholdsConfig,
    ) -> None:
        self.asset_repo = asset_repo
        self.threat_cfg = threat_cfg
        self.thresholds = thresholds

    def _is_after_hours(self, dt: datetime) -> bool:
        start_h = int(self.threat_cfg.after_hours.get("start_hour", 21))
        end_h = int(self.threat_cfg.after_hours.get("end_hour", 6))
        hour = dt.hour
        if start_h > end_h:
            return hour >= start_h or hour < end_h
        return start_h <= hour < end_h

    def score(self, ctx: ThreatContext) -> ThreatAssessment:
        """Compute explainable threat score [0, 100] and severity for an episode snapshot."""
        auth = self.asset_repo.is_authorized(ctx.person_id, ctx.asset_id, at_iso=ctx.at_iso)

        # 1. Borrower-verified check-out override (0 only when borrower == active checkout borrower)
        if auth.is_verified_checkout_borrower:
            return ThreatAssessment(
                asset_id=ctx.asset_id,
                person_id=ctx.person_id,
                person_label=ctx.person_label,
                threat_score=0,
                severity="INFO",
                reasons=[
                    ThreatReason(
                        signal="VERIFIED_CHECKOUT",
                        points=0,
                        label="verified borrower check-out (0)",
                    )
                ],
                authorization=auth,
                is_verified_checkout=True,
                assessed_at_iso=ctx.at_iso,
            )

        w = self.threat_cfg.weights
        reasons: list[ThreatReason] = []

        # 2. Concealment (+35)
        if ctx.concealed:
            pts = int(w.get("CONCEALMENT", 35))
            reasons.append(
                ThreatReason(
                    signal="CONCEALMENT",
                    points=pts,
                    label=f"concealed in bag (+{pts})",
                )
            )

        # 3. Exit trajectory / carried out of zone (+25)
        if ctx.moving_to_exit:
            pts = int(w.get("EXIT_TRAJECTORY", 25))
            reasons.append(
                ThreatReason(
                    signal="EXIT_TRAJECTORY",
                    points=pts,
                    label=f"moving to exit (+{pts})",
                )
            )

        # 4. Mutually exclusive identity penalty: UNKNOWN_PERSON (+25) vs NOT_AUTHORISED (+20)
        if ctx.is_handling_or_loitering:
            if ctx.person_id is None:
                pts = int(w.get("UNKNOWN_PERSON", 25))
                reasons.append(
                    ThreatReason(
                        signal="UNKNOWN_PERSON",
                        points=pts,
                        label=f"unidentified person {ctx.person_label} (+{pts})",
                    )
                )
            elif not auth.authorized:
                pts = int(w.get("NOT_AUTHORISED", 20))
                reasons.append(
                    ThreatReason(
                        signal="NOT_AUTHORISED",
                        points=pts,
                        label=f"not authorised (+{pts})",
                    )
                )

        # 5. Time-of-day or restricted role rule (+15)
        after_hours = self._is_after_hours(ctx.local_dt)
        restricted_roles = {r.lower() for r in self.threat_cfg.restricted_roles_for_high_value}
        restricted_role_hit = (
            ctx.person_role is not None
            and ctx.person_role.lower() in restricted_roles
            and ctx.asset_high_value
        )
        if (not auth.authorized and ctx.is_handling_or_loitering) and (
            after_hours or restricted_role_hit
        ):
            pts = int(w.get("ROLE_OR_TIME_RULE", 15))
            if after_hours:
                lbl = f"after-hours access {ctx.local_dt.strftime('%H:%M')} (+{pts})"
            else:
                lbl = f"restricted role '{ctx.person_role}' on high-value asset (+{pts})"
            reasons.append(ThreatReason(signal="ROLE_OR_TIME_RULE", points=pts, label=lbl))

        # 6. Loitering & repeated looking around (+10)
        if ctx.loitering_head_scan and not auth.authorized:
            pts = int(w.get("LOITERING_HEAD_SCAN", 10))
            reasons.append(
                ThreatReason(
                    signal="LOITERING_HEAD_SCAN",
                    points=pts,
                    label=f"loitering & looking around (+{pts})",
                )
            )

        # 7. High-value asset multiplier on unauthorized/unknown loitering OR movement (+10)
        if ctx.asset_high_value and not auth.authorized and ctx.is_handling_or_loitering:
            pts = int(w.get("HIGH_VALUE_ASSET", 10))
            reasons.append(
                ThreatReason(
                    signal="HIGH_VALUE_ASSET",
                    points=pts,
                    label=f"high-value asset (+{pts})",
                )
            )

        raw_sum = sum(r.points for r in reasons)
        missing_floor = int(self.threat_cfg.missing_floor)
        if ctx.is_missing:
            score = min(100, max(raw_sum, missing_floor))
            if raw_sum < missing_floor:
                reasons.append(
                    ThreatReason(
                        signal="ASSET_MISSING_TIMEOUT",
                        points=missing_floor,
                        label=(
                            f"asset missing >{int(self.thresholds.missing_timeout_s)}s "
                            f"(floor {missing_floor})"
                        ),
                    )
                )
            else:
                reasons.append(
                    ThreatReason(
                        signal="ASSET_MISSING_TIMEOUT",
                        points=0,
                        label=f"asset missing >{int(self.thresholds.missing_timeout_s)}s",
                    )
                )
        else:
            score = max(0, min(100, raw_sum))

        reasons.sort(key=lambda r: r.points, reverse=True)

        critical_min = int(self.threat_cfg.severity_thresholds.get("critical_min", 71))
        warning_min = int(self.threat_cfg.severity_thresholds.get("warning_min", 40))

        if ctx.is_missing or score >= critical_min:
            severity = "CRITICAL"
        elif score >= warning_min or (
            ctx.out_of_place_duration_s > self.thresholds.out_of_place_warning_s
            and not auth.authorized
        ):
            severity = "WARNING"
        else:
            severity = "INFO"

        return ThreatAssessment(
            asset_id=ctx.asset_id,
            person_id=ctx.person_id,
            person_label=ctx.person_label,
            threat_score=score,
            severity=severity,
            reasons=reasons,
            authorization=auth,
            is_verified_checkout=False,
            assessed_at_iso=ctx.at_iso,
        )
