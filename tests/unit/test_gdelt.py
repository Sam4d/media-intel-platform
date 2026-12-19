import json
from pathlib import Path

import httpx

from media_intel.ingestion.feed_registry import GDELTQueryConfig
from media_intel.ingestion.gdelt import GDELTPoller
from media_intel.ingestion.vault import RawVault


def _sample_query(source_id: str, query: str) -> GDELTQueryConfig:
    return GDELTQueryConfig(
        source_id=source_id,
        query=query,
        language="en",
        poll_interval_sec=900,
        default_tz="UTC",
        max_records=10,
        timespan="30min",
    )


async def test_gdelt_fetches_and_archives_json(tmp_path: Path) -> None:
    payload = {
        "articles": [
            {
                "url": "https://example.com/climate-summit",
                "title": "Global Climate Summit Opens",
                "seendate": "20261219T120000Z",
                "domain": "example.com",
                "language": "English",
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["format"] == "json"
        assert request.url.params["mode"] == "ArtList"
        return httpx.Response(200, text=json.dumps(payload))

    poller = GDELTPoller(
        vault=RawVault(tmp_path),
        user_agent="TestBot/1.0",
        backoff_base_sec=0.01,
        pace_delay_sec=0.0,
    )
    cfg = _sample_query("gdelt_world_en", "climate sourcelang:eng")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await poller.poll_query(client, cfg)

    assert result.status == "fetched"
    assert result.event is not None
    assert result.event.source_type == "gdelt"
    assert result.event.raw_payload_path.endswith(".json")
    saved = json.loads(Path(result.event.raw_payload_path).read_text(encoding="utf-8"))
    assert len(saved["articles"]) == 1


async def test_gdelt_retries_429_and_rejects_plain_text(tmp_path: Path) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        query = request.url.params.get("query", "")
        if "retry" in query:
            attempts += 1
            if attempts < 2:
                return httpx.Response(429, text="Rate limited")
            return httpx.Response(200, text=json.dumps({"articles": []}))
        return httpx.Response(200, text="Please limit requests to one every 5 seconds.")

    poller = GDELTPoller(
        vault=RawVault(tmp_path),
        user_agent="TestBot/1.0",
        max_retries=2,
        backoff_base_sec=0.01,
        pace_delay_sec=0.0,
    )
    queries = [
        _sample_query("gdelt_retry", "retry"),
        _sample_query("gdelt_bad", "bad"),
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        results = {r.source_id: r for r in await poller.poll_all(queries, client=client)}

    assert attempts == 2
    assert results["gdelt_retry"].status == "fetched"
    assert results["gdelt_bad"].status == "failed"
