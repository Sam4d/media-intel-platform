import redis.asyncio as aioredis

from media_intel.config import settings
from media_intel.ingestion.dedup import (
    RedisSimHashWindow,
    compute_simhash,
    compute_url_hash,
    extract_domain,
    hamming_distance,
    normalize_url,
)


def test_url_normalization_and_hash_stability() -> None:
    u1 = "HTTPS://WWW.Example.COM/news/world/story/?utm_source=rss&utm_medium=feed&id=42#top"
    u2 = "https://www.example.com/news/world/story?id=42&fbclid=xyz123"
    assert normalize_url(u1) == "https://www.example.com/news/world/story?id=42"
    assert compute_url_hash(u1) == compute_url_hash(u2)
    assert extract_domain(u1) == "example.com"


def test_short_alert_guard_bypasses_simhash() -> None:
    short_alert = "Breaking: Central bank raises interest rates by 25 basis points today."
    assert len(short_alert.split()) < 25
    assert compute_simhash(short_alert) is None


def test_simhash_detects_syndicated_near_duplicate() -> None:
    base = (
        "European energy ministers met in Brussels on Saturday to finalize an agreement "
        "on cross-border electricity grid expansion and renewable storage capacity across "
        "member states ahead of next winter. Officials said the framework will reduce price "
        "volatility and accelerate permitting for offshore wind interconnects across the "
        "North Sea and Baltic corridors. Grid operators welcomed the timeline, noting that "
        "shared battery reserves and harmonized balancing markets should lower peak demand "
        "costs for industrial users and households alike. Finance ministries are expected "
        "to review the joint funding mechanism during next month summit in Luxembourg."
    )
    syndicated = base.replace("Officials said", "Officials noted")
    unrelated = (
        "Astronomers using a deep-space radio array in Chile announced the discovery of a "
        "fast-spinning pulsar orbiting a white dwarf star near the edge of the Milky Way. "
        "The team published detailed timing measurements showing subtle gravitational waves "
        "over thirty-six months of continuous observation at multiple radio frequencies. "
        "Researchers explained that the binary system offers a rare natural laboratory for "
        "testing general relativity under extreme magnetic fields and dense matter conditions."
    )

    h1 = compute_simhash(base)
    h2 = compute_simhash(syndicated)
    h3 = compute_simhash(unrelated)

    assert h1 is not None and h2 is not None and h3 is not None
    assert -(1 << 63) <= h1 < (1 << 63)
    assert hamming_distance(h1, h2) <= 6
    assert hamming_distance(h1, h3) > 12


async def test_redis_48h_simhash_window() -> None:
    redis_client = aioredis.from_url(settings.redis_url)
    test_key = "dedup:test:simhash:48h"
    await redis_client.delete(test_key)
    window = RedisSimHashWindow(redis_client, key=test_key)

    text_a = (
        "Global shipping companies announced revised transit schedules through major "
        "maritime corridors on Friday following updated weather advisories and port "
        "congestion reports across Northern Europe and East Asia logistics hubs. "
        "Container terminals in Rotterdam and Singapore confirmed extended berth hours "
        "to clear backlogged vessels before the holiday peak."
    )
    text_b = text_a.replace("logistics hubs", "freight hubs")

    try:
        h_a = compute_simhash(text_a)
        h_b = compute_simhash(text_b)
        assert await window.check_and_add(h_a, now_ts=1000.0) is False
        assert await window.check_and_add(h_b, now_ts=1010.0) is True
        # After 49 hours, the old fingerprint expires and is no longer a duplicate
        assert await window.check_and_add(h_b, now_ts=1000.0 + 49 * 3600) is False
    finally:
        await redis_client.delete(test_key)
        await redis_client.aclose()
