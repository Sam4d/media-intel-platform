from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from media_intel.schemas import CleanArticleEvent, RawArticleEvent


def test_raw_article_event_converts_to_utc() -> None:
    paris_tz = timezone(timedelta(hours=2))
    event = RawArticleEvent(
        source_id="le_monde",
        raw_payload_path="data/raw_vault/2026/12/19/le_monde/sample.xml",
        fetched_at=datetime(2026, 12, 19, 14, 0, tzinfo=paris_tz),
    )
    assert event.fetched_at == datetime(2026, 12, 19, 12, 0, tzinfo=UTC)


def test_clean_article_event_preserves_utf8_and_utc() -> None:
    event = CleanArticleEvent(
        url="https://example.fr/article",
        url_hash="a" * 64,
        simhash=123456789,
        source_id="le_monde",
        source_domain="example.fr",
        title="Économie : café à Paris",
        body="Les marchés français réagissent aux nouvelles mesures économiques.",
        language="fr",
        published_at=datetime(2026, 12, 19, 10, 30, tzinfo=UTC),
        fetched_at=datetime(2026, 12, 19, 10, 35, tzinfo=UTC),
    )
    dumped = event.model_dump_json()
    restored = CleanArticleEvent.model_validate_json(dumped)
    assert restored.schema_version == "1.0"
    assert restored.title == "Économie : café à Paris"
    assert restored.published_at.tzinfo == UTC


def test_naive_timestamp_is_rejected() -> None:
    with pytest.raises(ValidationError):
        RawArticleEvent(
            source_id="bbc_world",
            raw_payload_path="data/raw_vault/2026/12/19/bbc_world/sample.xml",
            fetched_at=datetime(2026, 12, 19, 12, 0),
        )


def test_invalid_url_hash_is_rejected() -> None:
    with pytest.raises(ValidationError):
        CleanArticleEvent(
            url="https://example.com/news",
            url_hash="not-a-sha256-hash",
            source_id="bbc_world",
            source_domain="example.com",
            title="Headline",
            body="Full body text.",
            language="en",
            published_at=datetime(2026, 12, 19, 12, 0, tzinfo=UTC),
            fetched_at=datetime(2026, 12, 19, 12, 5, tzinfo=UTC),
        )
