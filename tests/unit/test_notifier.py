from typing import Any

import httpx

from media_intel.ops.notifier import (
    AlertNotifier,
    NotifierConfig,
    format_alert_summary,
    format_daily_digest,
)


async def test_notifier_dispatches_webhook_and_slack_with_mock_transport() -> None:
    seen: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        seen.append((str(request.url), json.loads(request.content.decode("utf-8"))))
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handler)
    cfg = NotifierConfig(
        webhook_url="https://hooks.example.test/sentinel",
        slack_webhook_url="https://hooks.slack.example.test/services/T/B/X",
    )
    async with httpx.AsyncClient(transport=transport) as client:
        notifier = AlertNotifier(config=cfg, client=client)
        alert = {
            "canonical_name": "Boeing",
            "wikidata_qid": "Q66",
            "alert_type": "combined_crisis",
            "z_score": 4.2,
            "baseline_mean": 0.4,
            "current_value": 5.0,
            "unique_domains": 4,
        }
        results = await notifier.send_alert(alert)

    assert len(results) == 2
    assert all(r.delivered for r in results)
    assert len(seen) == 2
    assert "Boeing" in format_alert_summary(alert)


async def test_notifier_noop_and_digest_formatting() -> None:
    notifier = AlertNotifier(config=NotifierConfig())
    results = await notifier.send_alert({"canonical_name": "Airbus", "alert_type": "volume_spike"})
    assert len(results) == 1
    assert results[0].channel == "noop"
    assert results[0].delivered is False

    digest = format_daily_digest(
        "2026-12-19",
        [
            {
                "query": "Aviation safety",
                "grounding_score": 1.0,
                "claims": [{"status": "supported", "text": "Airbus rose", "citations": [1]}],
            }
        ],
    )
    assert "2026-12-19" in digest
    assert "[SUPPORTED] Airbus rose [1]" in digest
