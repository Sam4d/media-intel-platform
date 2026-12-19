import argparse
import asyncio
import time
from dataclasses import dataclass

import redis.asyncio as aioredis
import structlog
from faststream.redis import RedisBroker

from media_intel.config import settings
from media_intel.ingestion.feed_registry import FeedRegistry, load_feed_registry
from media_intel.ingestion.gdelt import GDELTPoller
from media_intel.ingestion.rss_poller import PollResult, RSSPoller
from media_intel.ingestion.vault import RawVault
from media_intel.streams import STREAM_RAW_ARTICLES

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class CycleSummary:
    fetched: int
    not_modified: int
    failed: int
    published: int
    elapsed_sec: float
    failed_sources: list[str]


async def publish_results(
    results: list[PollResult],
    broker: RedisBroker,
    elapsed_sec: float,
    stream: str = STREAM_RAW_ARTICLES,
) -> CycleSummary:
    fetched = 0
    not_modified = 0
    failed = 0
    published = 0
    failed_sources: list[str] = []

    for res in results:
        if res.status == "fetched" and res.event is not None:
            fetched += 1
            await broker.publish(res.event, stream=stream)
            published += 1
        elif res.status == "not_modified":
            not_modified += 1
        else:
            failed += 1
            failed_sources.append(res.source_id)

    return CycleSummary(
        fetched=fetched,
        not_modified=not_modified,
        failed=failed,
        published=published,
        elapsed_sec=round(elapsed_sec, 2),
        failed_sources=failed_sources,
    )


async def run_rss_cycle(
    registry: FeedRegistry,
    poller: RSSPoller,
    broker: RedisBroker,
) -> CycleSummary:
    start = time.perf_counter()
    results = await poller.poll_all(registry.rss_feeds)
    elapsed = time.perf_counter() - start
    return await publish_results(results, broker, elapsed)


async def run_gdelt_cycle(
    registry: FeedRegistry,
    poller: GDELTPoller,
    broker: RedisBroker,
) -> CycleSummary:
    start = time.perf_counter()
    results = await poller.poll_all(registry.gdelt_queries)
    elapsed = time.perf_counter() - start
    return await publish_results(results, broker, elapsed)


async def run_collector(once: bool = True, include_gdelt: bool = True) -> None:
    registry = load_feed_registry("configs/feeds.yaml")
    vault = RawVault(settings.raw_vault_dir)
    redis_client = aioredis.from_url(settings.redis_url)
    rss_poller = RSSPoller(
        redis_client=redis_client,
        vault=vault,
        user_agent=registry.user_agent,
    )
    gdelt_poller = GDELTPoller(vault=vault, user_agent=registry.user_agent)

    try:
        async with RedisBroker(settings.redis_url) as broker:
            last_gdelt_run = 0.0
            while True:
                rss_summary = await run_rss_cycle(registry, rss_poller, broker)
                logger.info(
                    "rss_cycle_complete",
                    fetched=rss_summary.fetched,
                    not_modified=rss_summary.not_modified,
                    failed=rss_summary.failed,
                    published=rss_summary.published,
                    elapsed_sec=rss_summary.elapsed_sec,
                    failed_sources=rss_summary.failed_sources,
                )

                now = time.monotonic()
                if include_gdelt and (once or now - last_gdelt_run >= 900):
                    gdelt_summary = await run_gdelt_cycle(registry, gdelt_poller, broker)
                    last_gdelt_run = now
                    logger.info(
                        "gdelt_cycle_complete",
                        fetched=gdelt_summary.fetched,
                        failed=gdelt_summary.failed,
                        published=gdelt_summary.published,
                        elapsed_sec=gdelt_summary.elapsed_sec,
                        failed_sources=gdelt_summary.failed_sources,
                    )

                if once:
                    break
                await asyncio.sleep(300)
    finally:
        await redis_client.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Async RSS & GDELT Collector")
    parser.add_argument("--once", action="store_true", help="Run a single poll cycle and exit")
    parser.add_argument("--skip-gdelt", action="store_true", help="Skip GDELT queries")
    args = parser.parse_args()
    asyncio.run(run_collector(once=args.once, include_gdelt=not args.skip_gdelt))


if __name__ == "__main__":
    main()
