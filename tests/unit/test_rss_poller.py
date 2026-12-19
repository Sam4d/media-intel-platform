from pathlib import Path

import httpx

from media_intel.ingestion.feed_registry import RSSFeedConfig
from media_intel.ingestion.rss_poller import RSSPoller
from media_intel.ingestion.vault import RawVault


class FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.store[key] = value
        return True


def _sample_feed(source_id: str, url: str) -> RSSFeedConfig:
    return RSSFeedConfig(
        source_id=source_id,
        url=url,
        language="en",
        poll_interval_sec=300,
        default_tz="UTC",
    )


async def test_rss_etag_304_caching(tmp_path: Path) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if request.headers.get("If-None-Match") == '"abc-123"':
            return httpx.Response(304)
        return httpx.Response(
            200,
            headers={"ETag": '"abc-123"', "Last-Modified": "Sat, 19 Dec 2026 12:00:00 GMT"},
            text="<rss><channel><item><title>Hello</title></item></channel></rss>",
        )

    poller = RSSPoller(
        redis_client=FakeRedis(),  # type: ignore[arg-type]
        vault=RawVault(tmp_path),
        user_agent="TestBot/1.0",
        backoff_base_sec=0.01,
    )
    feed = _sample_feed("bbc_world", "https://example.test/rss.xml")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        first = await poller.poll_feed(client, feed)
        second = await poller.poll_feed(client, feed)

    assert calls == 2
    assert first.status == "fetched" and first.event is not None
    assert Path(first.event.raw_payload_path).exists()
    assert second.status == "not_modified" and second.event is None


async def test_rss_retries_and_isolates_failures(tmp_path: Path) -> None:
    flaky_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal flaky_attempts
        if "flaky" in str(request.url):
            flaky_attempts += 1
            if flaky_attempts < 3:
                return httpx.Response(503)
            return httpx.Response(200, text="<rss><item>Recovered</item></rss>")
        if "dead" in str(request.url):
            raise httpx.ConnectTimeout("timed out")
        return httpx.Response(200, text="<rss><item>Healthy</item></rss>")

    poller = RSSPoller(
        redis_client=FakeRedis(),  # type: ignore[arg-type]
        vault=RawVault(tmp_path),
        user_agent="TestBot/1.0",
        max_retries=3,
        backoff_base_sec=0.01,
    )
    feeds = [
        _sample_feed("flaky_feed", "https://example.test/flaky"),
        _sample_feed("dead_feed", "https://example.test/dead"),
        _sample_feed("good_feed", "https://example.test/good"),
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        results = {r.source_id: r for r in await poller.poll_all(feeds, client=client)}

    assert flaky_attempts == 3
    assert results["flaky_feed"].status == "fetched"
    assert results["dead_feed"].status == "failed"
    assert results["good_feed"].status == "fetched"
