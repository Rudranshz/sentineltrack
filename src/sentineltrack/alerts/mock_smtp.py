"""Local mock SMTP spooler (native .venv) and MailHog SMTP client."""

from __future__ import annotations

import json
import smtplib
import uuid
from dataclasses import asdict, dataclass, field
from email.message import EmailMessage
from pathlib import Path

from sentineltrack.config import AppConfig


@dataclass(frozen=True)
class AlertEmail:
    """Structured incident alert email payload."""

    subject: str
    body_text: str
    body_html: str | None = None
    recipients: list[str] = field(default_factory=list)
    incident_id: str = ""
    severity: str = "CRITICAL"
    attachments: list[Path] = field(default_factory=list)


class MockSmtpDispatcher:
    """Dispatches alerts to MailHog when enabled or writes a local .eml/.json spool."""

    def __init__(self, app_cfg: AppConfig) -> None:
        self.app_cfg = app_cfg
        self.spool_dir = Path(app_cfg.mock_smtp_dir)
        self.spool_dir.mkdir(parents=True, exist_ok=True)

    def send(self, email_payload: AlertEmail, *, sent_at_iso: str) -> str:
        """Send via MailHog SMTP or write locally to logs/mock_smtp when MAILHOG_ENABLED=false."""
        recipients = email_payload.recipients or self.app_cfg.alert_recipients
        msg = EmailMessage()
        msg["Subject"] = email_payload.subject
        msg["From"] = self.app_cfg.smtp_from
        msg["To"] = ", ".join(recipients)
        msg.set_content(email_payload.body_text)
        if email_payload.body_html:
            msg.add_alternative(email_payload.body_html, subtype="html")

        for att_path in email_payload.attachments:
            if att_path.exists():
                msg.add_attachment(
                    att_path.read_bytes(),
                    maintype="application",
                    subtype="octet-stream",
                    filename=att_path.name,
                )

        if self.app_cfg.mailhog_enabled:
            with smtplib.SMTP(self.app_cfg.smtp_host, self.app_cfg.smtp_port, timeout=5) as smtp:
                smtp.send_message(msg)
            return f"mailhog://{self.app_cfg.smtp_host}:{self.app_cfg.smtp_port}"

        msg_id = f"{sent_at_iso.replace(':', '-')}_{uuid.uuid4().hex[:8]}"
        eml_path = self.spool_dir / f"{msg_id}.eml"
        meta_path = self.spool_dir / f"{msg_id}.json"
        eml_path.write_bytes(msg.as_bytes())
        meta = asdict(email_payload)
        meta["recipients"] = recipients
        meta["attachments"] = [str(p) for p in email_payload.attachments]
        meta["sent_at"] = sent_at_iso
        meta["eml_path"] = str(eml_path)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return str(eml_path)
