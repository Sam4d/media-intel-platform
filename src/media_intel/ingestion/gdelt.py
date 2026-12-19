import asyncio
import json

import httpx
import structlog

from media_intel.ingestion.feed_registry import GDELTQueryConfig
from media_intel.ingestion.rss_poller import PollResult
from media_intel.ingestion.vault import RawVault
from media_intel.schemas import RawArticleEvent

logger = structlog.get_logger(__name__)

GDELT_DOC_API_URL = "https://api.gdeltproject.org/api/v2/doc/doc"


class GDELTPoller:
    def __init__(
        self,
        vault: RawVault,
        user_agent: str,
        timeout_sec: float = 10.0,
        max_retries: int = 2,
        backoff_base_sec: float = 5.0,
        pace_delay_sec: float = 6.0,
    ) -> None:
        self.vault = vault
        self.user_agent = user_agent
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.backoff_base_sec = backoff_base_sec
        self.pace_delay_sec = pace_delay_sec

    async def poll_query(
        self, client: httpx.AsyncClient, cfg: GDELTQueryConfig
    ) -> PollResult:
        params = {
            "query": cfg.query,
            "mode": "ArtList",
            "maxrecords": str(cfg.max_records),
            "timespan": cfg.timespan,
            "format": "json",
        }
        headers = {"User-Agent": self.user_agent}
        last_error: str | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = await client.get(GDELT_DOC_API_URL, params=params, headers=headers)
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        f"Transient GDELT status {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()

                # Verify valid JSON (GDELT occasionally returns plain-text notices with HTTP 200)
                parsed = json.loads(resp.text)
                if not isinstance(parsed, dict):
                    raise ValueError("Unexpected non-object JSON payload from GDELT")

                saved_path, fetched_at = self.vault.save(
                    source_id=cfg.source_id, payload=resp.text, ext="json"
                )
                event = RawArticleEvent(
                    source_id=cfg.source_id,
                    raw_payload_path=saved_path,
                    source_type="gdelt",
                    fetched_at=fetched_at,
                )
                articles_count = len(parsed.get("articles", []))
                logger.info(
                    "gdelt_fetched",
                    source_id=cfg.source_id,
                    articles=articles_count,
                    path=saved_path,
                )
                return PollResult(
                    source_id=cfg.source_id,
                    status="fetched",
                    event=event,
                    http_status=resp.status_code,
                )
            except (
                httpx.TimeoutException,
                httpx.TransportError,
                httpx.HTTPStatusError,
                json.JSONDecodeError,
                ValueError,
            ) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code < 500
                    and exc.response.status_code != 429
                ):
                    break
                if attempt < self.max_retries:
                    await asyncio.sleep(self.backoff_base_sec * (2 ** (attempt - 1)))

        logger.warning("gdelt_poll_failed", source_id=cfg.source_id, error=last_error)
        return PollResult(source_id=cfg.source_id, status="failed", error=last_error)

    async def poll_all(
        self,
        queries: list[GDELTQueryConfig],
        client: httpx.AsyncClient | None = None,
    ) -> list[PollResult]:
        async def _run(http_client: httpx.AsyncClient) -> list[PollResult]:
            results: list[PollResult] = []
            for idx, cfg in enumerate(queries):
                if idx > 0 and self.pace_delay_sec > 0:
                    await asyncio.sleep(self.pace_delay_sec)
                results.append(await self.poll_query(http_client, cfg))
            return results

        if client is not None:
            return await _run(client)

        async with httpx.AsyncClient(
            timeout=self.timeout_sec, follow_redirects=True
        ) as owned_client:
            return await _run(owned_client)
