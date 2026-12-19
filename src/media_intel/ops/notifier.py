import os
import smtplib
from dataclasses import dataclass
from email.message import EmailMessage
from typing import Any

import httpx
import structlog

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class NotifierConfig:
    webhook_url: str | None = None
    slack_webhook_url: str | None = None
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_from: str | None = None
    smtp_to: list[str] | None = None
    timeout_sec: float = 10.0

    @classmethod
    def from_env(cls) -> "NotifierConfig":
        raw_to = os.getenv("ALERT_SMTP_TO", "").strip()
        recipients = [addr.strip() for addr in raw_to.split(",") if addr.strip()] or None
        raw_port = os.getenv("ALERT_SMTP_PORT", "587").strip()
        return cls(
            webhook_url=os.getenv("ALERT_WEBHOOK_URL") or None,
            slack_webhook_url=os.getenv("ALERT_SLACK_WEBHOOK_URL") or None,
            smtp_host=os.getenv("ALERT_SMTP_HOST") or None,
            smtp_port=int(raw_port) if raw_port.isdigit() else 587,
            smtp_from=os.getenv("ALERT_SMTP_FROM") or None,
            smtp_to=recipients,
        )


@dataclass(frozen=True)
class DeliveryResult:
    channel: str
    delivered: bool
    status_code: int | None = None
    detail: str = ""


def format_alert_summary(alert: dict[str, Any]) -> str:
    name = alert.get("canonical_name", "Unknown Entity")
    qid = alert.get("wikidata_qid", "")
    alert_type = alert.get("alert_type", "alert")
    z_score = alert.get("z_score", 0.0)
    domains = alert.get("unique_domains", 0)
    current_val = alert.get("current_value", 0.0)
    baseline = alert.get("baseline_mean", 0.0)
    return (
        f"[Sentinel {alert_type}] {name} ({qid}) — "
        f"z={z_score}, current={current_val} vs baseline={baseline}, domains={domains}"
    )


def format_daily_digest(date_label: str, reports: list[dict[str, Any]]) -> str:
    lines = [f"Media Intel Daily InBrief Digest — {date_label}", "=" * 52]
    if not reports:
        lines.append("No briefs generated for this window.")
        return "\n".join(lines)

    for rep in reports:
        query = rep.get("query", "Untitled")
        score = rep.get("grounding_score", 0.0)
        lines.append(f"\nTopic: {query} (grounding={score:.0%})")
        for claim in rep.get("claims", []):
            status = str(claim.get("status", "unverified")).upper()
            cites = "".join(f"[{n}]" for n in claim.get("citations", []))
            lines.append(f"  - [{status}] {claim.get('text', '')} {cites}".rstrip())
    return "\n".join(lines)


class AlertNotifier:
    """Dispatches Sentinel alerts and daily digests over webhooks and optional SMTP."""

    def __init__(
        self,
        config: NotifierConfig | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config or NotifierConfig.from_env()
        self._client = client

    async def send_alert(self, alert: dict[str, Any]) -> list[DeliveryResult]:
        results: list[DeliveryResult] = []
        summary = format_alert_summary(alert)

        if self.config.webhook_url:
            results.append(
                await self._post_json(
                    channel="webhook",
                    url=self.config.webhook_url,
                    payload={"text": summary, "alert": alert},
                )
            )

        if self.config.slack_webhook_url:
            results.append(
                await self._post_json(
                    channel="slack",
                    url=self.config.slack_webhook_url,
                    payload={"text": f"*{summary}*"},
                )
            )

        if self.config.smtp_host and self.config.smtp_from and self.config.smtp_to:
            results.append(
                self._send_email(
                    subject=f"Sentinel Alert: {alert.get('canonical_name', 'Entity')}",
                    body=summary,
                )
            )

        if not results:
            logger.info("alert_dispatch_skipped_no_channels", summary=summary)
            results.append(
                DeliveryResult(channel="noop", delivered=False, detail="no_channels_configured")
            )

        return results

    async def send_digest(
        self, date_label: str, reports: list[dict[str, Any]]
    ) -> list[DeliveryResult]:
        digest_text = format_daily_digest(date_label, reports)
        results: list[DeliveryResult] = []

        if self.config.webhook_url:
            results.append(
                await self._post_json(
                    channel="webhook_digest",
                    url=self.config.webhook_url,
                    payload={"date": date_label, "digest": digest_text, "reports": reports},
                )
            )

        if self.config.slack_webhook_url:
            results.append(
                await self._post_json(
                    channel="slack_digest",
                    url=self.config.slack_webhook_url,
                    payload={"text": f"```{digest_text[:3500]}```"},
                )
            )

        if self.config.smtp_host and self.config.smtp_from and self.config.smtp_to:
            results.append(
                self._send_email(
                    subject=f"Media Intel Daily Digest — {date_label}",
                    body=digest_text,
                )
            )

        if not results:
            results.append(
                DeliveryResult(channel="noop", delivered=False, detail="no_channels_configured")
            )
        return results

    async def _post_json(
        self,
        channel: str,
        url: str,
        payload: dict[str, Any],
    ) -> DeliveryResult:
        try:
            if self._client is not None:
                resp = await self._client.post(url, json=payload)
            else:
                async with httpx.AsyncClient(timeout=self.config.timeout_sec) as client:
                    resp = await client.post(url, json=payload)
            delivered = 200 <= resp.status_code < 300
            return DeliveryResult(
                channel=channel,
                delivered=delivered,
                status_code=resp.status_code,
                detail="ok" if delivered else resp.text[:200],
            )
        except httpx.HTTPError as exc:
            logger.warning("alert_webhook_failed", channel=channel, error=str(exc))
            return DeliveryResult(channel=channel, delivered=False, detail=str(exc))

    def _send_email(self, subject: str, body: str) -> DeliveryResult:
        assert self.config.smtp_host is not None
        assert self.config.smtp_from is not None
        assert self.config.smtp_to is not None

        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = self.config.smtp_from
        msg["To"] = ", ".join(self.config.smtp_to)
        msg.set_content(body)

        try:
            with smtplib.SMTP(self.config.smtp_host, self.config.smtp_port, timeout=10) as smtp:
                smtp.send_message(msg)
            return DeliveryResult(channel="smtp", delivered=True, detail="sent")
        except OSError as exc:
            logger.warning("alert_smtp_failed", error=str(exc))
            return DeliveryResult(channel="smtp", delivered=False, detail=str(exc))
