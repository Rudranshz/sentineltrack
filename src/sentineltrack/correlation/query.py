"""Deterministic structured query parser for M6 asset location and touch-history queries."""

from __future__ import annotations

import re
from datetime import timedelta
from typing import Any

from sentineltrack.clock import Clock
from sentineltrack.storage.repositories import AssetRepository, EventRepository

STATE_KEYWORDS: tuple[str, ...] = (
    "missing",
    "moved",
    "concealed",
    "in_hand",
    "out_of_view",
    "checked_out",
    "in_place",
)


class StructuredQueryService:
    """Answers M6 natural-language asset location, touch-history, and status queries."""

    def __init__(
        self,
        *,
        asset_repo: AssetRepository,
        event_repo: EventRepository,
        clock: Clock,
    ) -> None:
        self.asset_repo = asset_repo
        self.event_repo = event_repo
        self.clock = clock
        self._last_queried_asset_id: str | None = None

    def _resolve_asset(
        self,
        q_lower: str,
        assets: list[dict[str, Any]],
        explicit_asset_id: str | None = None,
    ) -> dict[str, Any] | None:
        if explicit_asset_id:
            for a in assets:
                if a["id"].lower() == explicit_asset_id.lower():
                    return a
        # 1. Exact ID match (longest ID first to avoid prefix collision)
        for a in sorted(assets, key=lambda x: len(x["id"]), reverse=True):
            if re.search(rf"\b{re.escape(a['id'].lower())}\b", q_lower):
                return a
        # 2. Exact name match
        for a in sorted(assets, key=lambda x: len(x["name"]), reverse=True):
            if a["name"].lower() in q_lower:
                return a
        # 3. Category match if unique or first matching category
        for a in assets:
            if re.search(rf"\b{re.escape(a['category'].lower())}\b", q_lower):
                return a
        # 4. Pronoun "it" referring to last queried asset or single registered asset
        if re.search(r"\bit\b", q_lower):
            if self._last_queried_asset_id:
                for a in assets:
                    if a["id"] == self._last_queried_asset_id:
                        return a
            if len(assets) == 1:
                return assets[0]
        return None

    def _time_window(self, q_lower: str) -> tuple[str | None, str | None, str]:
        now_dt = self.clock.now_dt()
        today_start = now_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        if "today" in q_lower:
            tomorrow_start = today_start + timedelta(days=1)
            return today_start.isoformat(), tomorrow_start.isoformat(), "today"
        if "yesterday" in q_lower:
            yest_start = today_start - timedelta(days=1)
            return yest_start.isoformat(), today_start.isoformat(), "yesterday"
        return None, None, "all_time"

    def answer(self, q: str, *, asset_id: str | None = None) -> dict[str, Any]:
        """Parse query string and return deterministic structured answer."""
        cleaned = q.strip()
        q_lower = cleaned.lower()
        assets = self.asset_repo.list_assets()

        # 1. Who touched ...?
        if any(kw in q_lower for kw in ("who touched", "who handled", "touched", "handover")):
            target = self._resolve_asset(q_lower, assets, explicit_asset_id=asset_id)
            if target is None:
                return {
                    "query": cleaned,
                    "intent": "who_touched",
                    "found": False,
                    "answer": "Could not identify which asset the query refers to.",
                    "events": [],
                    "actors": [],
                }
            self._last_queried_asset_id = target["id"]
            since_iso, until_iso, window_label = self._time_window(q_lower)
            touches = self.event_repo.who_touched(
                target["id"], since_iso=since_iso, until_iso=until_iso
            )
            actors: list[str] = []
            for ev in touches:
                lbl = ev.get("person_label") or "Unknown"
                if lbl not in actors:
                    actors.append(lbl)
            if actors:
                answer = (
                    f"{target['id']} was touched {window_label} by: {', '.join(actors)} "
                    f"({len(touches)} interaction event(s))."
                )
            else:
                answer = f"No recorded touches for {target['id']} ({window_label})."
            return {
                "query": cleaned,
                "intent": "who_touched",
                "found": True,
                "asset_id": target["id"],
                "time_window": window_label,
                "actors": actors,
                "events": touches,
                "answer": answer,
            }

        # 2. Missing / moved / state filter queries
        matched_states = [s for s in STATE_KEYWORDS if s in q_lower or s.replace("_", " ") in q_lower]
        if matched_states and any(
            kw in q_lower for kw in ("which", "list", "show", "any", "assets", "what")
        ):
            filtered = [a for a in assets if a["current_state"] in matched_states]
            ids = [a["id"] for a in filtered]
            answer = (
                f"Assets in state(s) {', '.join(matched_states)}: {', '.join(ids)}."
                if ids
                else f"No assets currently in state(s) {', '.join(matched_states)}."
            )
            return {
                "query": cleaned,
                "intent": "asset_status_list",
                "found": True,
                "matched_states": matched_states,
                "assets": filtered,
                "answer": answer,
            }

        # 3. Where is / status of asset query
        if any(kw in q_lower for kw in ("where", "locate", "location", "status", "find")):
            target = self._resolve_asset(q_lower, assets, explicit_asset_id=asset_id)
            if target is None:
                return {
                    "query": cleaned,
                    "intent": "asset_location",
                    "found": False,
                    "answer": "Asset not found in registry.",
                }
            self._last_queried_asset_id = target["id"]
            holder_ev = self.event_repo.latest_holder_event(target["id"])
            holder_lbl = holder_ev.get("person_label") if holder_ev else None
            cam = target.get("last_camera_id") or target.get("home_camera_id")
            state = target.get("current_state", "unknown")
            holder_part = f", last handled by {holder_lbl}" if holder_lbl else ""
            answer = (
                f"Asset {target['id']} ({target['name']}) is currently '{state}' "
                f"at camera '{cam}'{holder_part}."
            )
            return {
                "query": cleaned,
                "intent": "asset_location",
                "found": True,
                "asset": target,
                "holder_label": holder_lbl,
                "answer": answer,
            }

        return {
            "query": cleaned,
            "intent": "unknown",
            "found": False,
            "answer": (
                "Unsupported query. Try 'Where is asset <ID> now?', "
                "'Who touched <asset> today?', or 'Which assets are missing?'."
            ),
        }
