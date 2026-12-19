import asyncio
from dataclasses import dataclass
from typing import Literal

import httpx
import redis.asyncio as aioredis
import structlog

from media_intel.ingestion.feed_registry import RSSFeedConfig
from media_intel.ingestion.vault import RawVault
from media_intel.schemas import RawArticleEvent

logger = structlog.get_logger(__name__)

CACHE_TTL_SECONDS = 7 * 24 * 3600


@dataclass(slots=True)
class PollResult:
    source_id: str
    status: Literal["fetched", "not_modified", "failed"]
    event: RawArticleEvent | None = None
    http_status: int | None = None
    error: str | None = None


class RSSPoller:
    def __init__(
        self,
        redis_client: aioredis.Redis,
        vault: RawVault,
        user_agent: str,
        timeout_sec: float = 10.0,
        max_retries: int = 3,
        backoff_base_sec: float = 0.5,
        concurrency: int = 20,
    ) -> None:
        self.redis = redis_client
        self.vault = vault
        self.user_agent = user_agent
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.backoff_base_sec = backoff_base_sec
        self.concurrency = concurrency

    def _etag_key(self, source_id: str) -> str:
        return f"rss:etag:{source_id}"

    def _last_mod_key(self, source_id: str) -> str:
        return f"rss:last_modified:{source_id}"

    async def _build_cache_headers(self, source_id: str) -> dict[str, str]:
        headers = {"User-Agent": self.user_agent}
        etag = await self.redis.get(self._etag_key(source_id))
        last_mod = await self.redis.get(self._last_mod_key(source_id))
        if etag:
            headers["If-None-Match"] = etag.decode() if isinstance(etag, bytes) else str(etag)
        if last_mod:
            val = last_mod.decode() if isinstance(last_mod, bytes) else str(last_mod)
            headers["If-Modified-Since"] = val
        return headers

    async def _save_cache_headers(self, source_id: str, response: httpx.Response) -> None:
        if etag := response.headers.get("etag"):
            await self.redis.set(self._etag_key(source_id), etag, ex=CACHE_TTL_SECONDS)
        if last_mod := response.headers.get("last-modified"):
            await self.redis.set(self._last_mod_key(source_id), last_mod, ex=CACHE_TTL_SECONDS)

    async def poll_feed(self, client: httpx.AsyncClient, feed: RSSFeedConfig) -> PollResult:
        headers = await self._build_cache_headers(feed.source_id)
        last_error: str | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = await client.get(feed.url, headers=headers)

                if resp.status_code == 304:
                    logger.info("rss_not_modified", source_id=feed.source_id)
                    return PollResult(
                        source_id=feed.source_id, status="not_modified", http_status=304
                    )

                if resp.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        f"Server error {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )

                resp.raise_for_status()
                await self._save_cache_headers(feed.source_id, resp)
                saved_path, fetched_at = self.vault.save(
                    source_id=feed.source_id, payload=resp.content, ext="xml"
                )
                event = RawArticleEvent(
                    source_id=feed.source_id,
                    raw_payload_path=saved_path,
                    source_type="rss",
                    fetched_at=fetched_at,
                )
                logger.info(
                    "rss_fetched",
                    source_id=feed.source_id,
                    bytes=len(resp.content),
                    path=saved_path,
                )
                return PollResult(
                    source_id=feed.source_id,
                    status="fetched",
                    event=event,
                    http_status=resp.status_code,
                )
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500:
                    break
                if attempt < self.max_retries:
                    await asyncio.sleep(self.backoff_base_sec * (2 ** (attempt - 1)))

        logger.warning(
            "rss_poll_failed",
            source_id=feed.source_id,
            url=feed.url,
            error=last_error,
        )
        return PollResult(source_id=feed.source_id, status="failed", error=last_error)

    async def poll_all(
        self,
        feeds: list[RSSFeedConfig],
        client: httpx.AsyncClient | None = None,
    ) -> list[PollResult]:
        sem = asyncio.Semaphore(self.concurrency)

        async def _guarded(http_client: httpx.AsyncClient, feed: RSSFeedConfig) -> PollResult:
            async with sem:
                return await self.poll_feed(http_client, feed)

        if client is not None:
            return list(await asyncio.gather(*(_guarded(client, f) for f in feeds)))

        async with httpx.AsyncClient(
            timeout=self.timeout_sec,
            follow_redirects=True,
        ) as owned_client:
            return list(await asyncio.gather(*(_guarded(owned_client, f) for f in feeds)))
