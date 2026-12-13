"""Threat scoring, authorization evaluation, and episode trail coordination."""

from sentineltrack.correlation.episodes import (
    AssetEpisodeState,
    CorrelationStepResult,
    TrailAndEpisodeCoordinator,
)
from sentineltrack.correlation.query import StructuredQueryService
from sentineltrack.correlation.threat_scorer import (
    ExplainableThreatScorer,
    ThreatAssessment,
    ThreatContext,
    ThreatReason,
    compute_moving_to_exit,
)

__all__ = [
    "AssetEpisodeState",
    "CorrelationStepResult",
    "ExplainableThreatScorer",
    "StructuredQueryService",
    "ThreatAssessment",
    "ThreatContext",
    "ThreatReason",
    "TrailAndEpisodeCoordinator",
    "compute_moving_to_exit",
]
