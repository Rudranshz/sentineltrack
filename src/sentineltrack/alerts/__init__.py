"""Alert dispatching, episode incident deduplication, webhooks, and mock SMTP."""

from sentineltrack.alerts.incident_manager import AlertFeedEntry, IncidentManager
from sentineltrack.alerts.mock_smtp import AlertEmail, MockSmtpDispatcher
from sentineltrack.alerts.webhook import WebhookDispatcher, WebhookEvent

__all__ = [
    "AlertEmail",
    "AlertFeedEntry",
    "IncidentManager",
    "MockSmtpDispatcher",
    "WebhookDispatcher",
    "WebhookEvent",
]
