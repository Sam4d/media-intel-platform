import hashlib
import re
import time
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import redis.asyncio as aioredis

TRACKING_PARAMS = {
    "fbclid",
    "gclid",
    "dclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "ref_src",
    "ref_url",
    "igshid",
    "yclid",
    "cmpid",
    "ocid",
    "at_medium",
    "at_campaign",
}

WORD_RE = re.compile(r"\w+", re.UNICODE)
MASK_64 = (1 << 64) - 1
SIGN_BIT_64 = 1 << 63
MIN_SIMHASH_WORDS = 25
DEFAULT_HAMMING_THRESHOLD = 6
WINDOW_48H_SECONDS = 48 * 3600


def normalize_url(url: str) -> str:
    raw = url.strip()
    parts = urlsplit(raw)
    scheme = (parts.scheme or "https").lower()
    netloc = parts.netloc.lower()
    if (scheme == "http" and netloc.endswith(":80")) or (
        scheme == "https" and netloc.endswith(":443")
    ):
        netloc = netloc.rsplit(":", 1)[0]

    path = re.sub(r"/{2,}", "/", parts.path).rstrip("/")
    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if not k.lower().startswith("utm_") and k.lower() not in TRACKING_PARAMS
    ]
    filtered_query.sort()
    query = urlencode(filtered_query, doseq=True)
    return urlunsplit((scheme, netloc, path, query, ""))


def compute_url_hash(url: str) -> str:
    canonical = normalize_url(url)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def extract_domain(url: str) -> str:
    host = urlsplit(url.strip()).netloc.lower().split(":", 1)[0]
    return host.removeprefix("www.") or "unknown"


def compute_simhash(text: str, min_words: int = MIN_SIMHASH_WORDS) -> int | None:
    tokens = WORD_RE.findall(text.lower())
    if len(tokens) < min_words:
        return None

    features = tokens

    weights = [0] * 64
    for feat in features:
        digest = int.from_bytes(
            hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest(), "big"
        )
        for bit in range(64):
            if digest & (1 << bit):
                weights[bit] += 1
            else:
                weights[bit] -= 1

    fingerprint = 0
    for bit, weight in enumerate(weights):
        if weight >= 0:
            fingerprint |= 1 << bit

    # Convert to signed 64-bit integer so PostgreSQL BIGINT never overflows
    if fingerprint >= SIGN_BIT_64:
        fingerprint -= 1 << 64
    return fingerprint


def hamming_distance(a: int, b: int) -> int:
    return ((a ^ b) & MASK_64).bit_count()


class RedisSimHashWindow:
    """Rolling 48-hour SimHash near-duplicate index stored in a Redis Sorted Set."""

    def __init__(
        self,
        redis_client: aioredis.Redis,
        key: str = "dedup:simhash:48h",
        window_seconds: int = WINDOW_48H_SECONDS,
        threshold: int = DEFAULT_HAMMING_THRESHOLD,
    ) -> None:
        self.redis = redis_client
        self.key = key
        self.window_seconds = window_seconds
        self.threshold = threshold

    async def check_and_add(self, simhash: int | None, now_ts: float | None = None) -> bool:
        """Returns True if a near-duplicate already exists in the 48h window."""
        if simhash is None:
            return False

        now = now_ts if now_ts is not None else time.time()
        cutoff = now - self.window_seconds

        await self.redis.zremrangebyscore(self.key, "-inf", cutoff)
        existing = await self.redis.zrangebyscore(self.key, cutoff, "+inf")

        for raw_member in existing:
            member_str = raw_member.decode() if isinstance(raw_member, bytes) else str(raw_member)
            if hamming_distance(simhash, int(member_str)) <= self.threshold:
                return True

        await self.redis.zadd(self.key, {str(simhash): now})
        await self.redis.expire(self.key, self.window_seconds + 3600)
        return False
