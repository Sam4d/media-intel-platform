import html
import json
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

import feedparser
import trafilatura

from media_intel.ingestion.dedup import (
    compute_simhash,
    compute_url_hash,
    extract_domain,
    normalize_url,
)
from media_intel.ingestion.feed_registry import FeedRegistry
from media_intel.ingestion.vault import RawVault
from media_intel.schemas import CleanArticleEvent, RawArticleEvent

TAG_RE = re.compile(r"<[^>]+>")
SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
WHITESPACE_RE = re.compile(r"\s+")

GDELT_LANG_MAP = {
    "english": "en",
    "french": "fr",
    "spanish": "es",
    "german": "de",
    "arabic": "ar",
}


class PayloadParseError(ValueError):
    """Raised when a raw vault payload is malformed and cannot be parsed."""


def extract_clean_text(raw_content: str) -> str:
    if not raw_content or not raw_content.strip():
        return ""

    text = raw_content.strip()
    if "<" in text and ">" in text:
        wrapped = text if "<html" in text.lower() else f"<html><body>{text}</body></html>"
        extracted = trafilatura.extract(
            wrapped,
            include_comments=False,
            include_tables=False,
            favor_recall=True,
        )
        if extracted and extracted.strip():
            return WHITESPACE_RE.sub(" ", extracted).strip()

        stripped = SCRIPT_STYLE_RE.sub(" ", text)
        stripped = TAG_RE.sub(" ", stripped)
        return WHITESPACE_RE.sub(" ", html.unescape(stripped)).strip()

    return WHITESPACE_RE.sub(" ", html.unescape(text)).strip()


def normalize_timestamp(
    raw_date: str | None,
    default_tz: str,
    fallback: datetime,
) -> datetime:
    if not raw_date or not raw_date.strip():
        return fallback.astimezone(UTC)

    cleaned = raw_date.strip()
    dt: datetime | None = None

    # 1. GDELT compact format (e.g. 20261219T120000Z)
    if re.fullmatch(r"\d{8}T\d{6}Z", cleaned):
        dt = datetime.strptime(cleaned, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)

    # 2. ISO-8601 (Atom / modern RSS)
    if dt is None:
        try:
            dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        except ValueError:
            dt = None

    # 3. RFC 2822 (classic RSS pubDate)
    if dt is None:
        try:
            dt = parsedate_to_datetime(cleaned)
        except (TypeError, ValueError):
            dt = None

    # 4. Naive SQL-like date string fallback
    if dt is None:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(cleaned, fmt)
                break
            except ValueError:
                continue

    if dt is None:
        return fallback.astimezone(UTC)

    if dt.tzinfo is None or dt.utcoffset() is None:
        dt = dt.replace(tzinfo=ZoneInfo(default_tz))

    return dt.astimezone(UTC)


class ArticleCleaner:
    def __init__(self, vault: RawVault, registry: FeedRegistry) -> None:
        self.vault = vault
        self.sources = registry.get_source_map()

    def _source_meta(self, source_id: str) -> tuple[str, str]:
        cfg = self.sources.get(source_id)
        if cfg is None:
            return ("en", "UTC")
        return (cfg.language, cfg.default_tz)

    def clean_event(self, event: RawArticleEvent) -> list[CleanArticleEvent]:
        raw_payload = self.vault.read(event.raw_payload_path)
        if not raw_payload.strip():
            raise PayloadParseError(f"Empty payload at {event.raw_payload_path}")

        if event.source_type == "gdelt":
            return self._clean_gdelt(event, raw_payload)
        return self._clean_rss(event, raw_payload)

    def _clean_rss(self, event: RawArticleEvent, raw_xml: str) -> list[CleanArticleEvent]:
        parsed = feedparser.parse(raw_xml)
        if parsed.bozo and not parsed.entries:
            raise PayloadParseError(f"Malformed RSS/XML: {parsed.bozo_exception}")

        language, default_tz = self._source_meta(event.source_id)
        cleaned: list[CleanArticleEvent] = []

        for entry in parsed.entries:
            raw_url = str(entry.get("link") or "").strip()
            raw_title = str(entry.get("title") or "").strip()
            if not raw_url or not raw_title:
                continue

            title = extract_clean_text(raw_title)
            if not title:
                continue

            raw_body = ""
            content_list = entry.get("content")
            if isinstance(content_list, list) and content_list:
                raw_body = str(content_list[0].get("value") or "")
            if not raw_body:
                raw_body = str(entry.get("summary") or entry.get("description") or "")

            body = extract_clean_text(raw_body) or title
            raw_date = entry.get("published") or entry.get("updated")
            published_at = normalize_timestamp(
                str(raw_date) if raw_date else None,
                default_tz=default_tz,
                fallback=event.fetched_at,
            )

            canonical_url = normalize_url(raw_url)
            cleaned.append(
                CleanArticleEvent(
                    url=canonical_url,
                    url_hash=compute_url_hash(canonical_url),
                    simhash=compute_simhash(body),
                    source_id=event.source_id,
                    source_domain=extract_domain(canonical_url),
                    title=title,
                    body=body,
                    language=language,
                    published_at=published_at,
                    fetched_at=event.fetched_at,
                    raw_payload_path=event.raw_payload_path,
                )
            )
        return cleaned

    def _clean_gdelt(self, event: RawArticleEvent, raw_json: str) -> list[CleanArticleEvent]:
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise PayloadParseError(f"Malformed GDELT JSON: {exc}") from exc

        if not isinstance(data, dict) or not isinstance(data.get("articles", []), list):
            raise PayloadParseError("Unexpected GDELT JSON structure")

        default_lang, default_tz = self._source_meta(event.source_id)
        cleaned: list[CleanArticleEvent] = []

        for item in data.get("articles", []):
            raw_url = str(item.get("url") or "").strip()
            raw_title = str(item.get("title") or "").strip()
            if not raw_url or not raw_title:
                continue

            title = extract_clean_text(raw_title)
            if not title:
                continue

            raw_lang = str(item.get("language") or "").strip().lower()
            lang = GDELT_LANG_MAP.get(raw_lang, default_lang)
            published_at = normalize_timestamp(
                item.get("seendate"),
                default_tz=default_tz,
                fallback=event.fetched_at,
            )
            canonical_url = normalize_url(raw_url)
            cleaned.append(
                CleanArticleEvent(
                    url=canonical_url,
                    url_hash=compute_url_hash(canonical_url),
                    simhash=compute_simhash(title),
                    source_id=event.source_id,
                    source_domain=extract_domain(canonical_url),
                    title=title,
                    body=title,
                    language=lang,
                    published_at=published_at,
                    fetched_at=event.fetched_at,
                    raw_payload_path=event.raw_payload_path,
                )
            )
        return cleaned
