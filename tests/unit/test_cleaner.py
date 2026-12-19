import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from media_intel.ingestion.cleaner import ArticleCleaner, PayloadParseError, normalize_timestamp
from media_intel.ingestion.feed_registry import load_feed_registry
from media_intel.ingestion.vault import RawVault
from media_intel.schemas import RawArticleEvent


def test_naive_timestamp_uses_feed_default_tz() -> None:
    fallback = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)
    # Winter in Paris is UTC+1 -> 14:30 local becomes 13:30 UTC
    parsed = normalize_timestamp("2026-12-19 14:30:00", "Europe/Paris", fallback)
    assert parsed == datetime(2026, 12, 19, 13, 30, tzinfo=UTC)


def test_cleaner_extracts_utf8_strips_html_and_normalizes_utc(tmp_path: Path) -> None:
    vault = RawVault(tmp_path)
    registry = load_feed_registry("configs/feeds.yaml")
    cleaner = ArticleCleaner(vault=vault, registry=registry)

    sample_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Le Monde</title>
      <item>
        <title>Économie : café à Paris, ça bouge</title>
        <link>https://www.lemonde.fr/economie/article/2026/12/19/cafe/?utm_source=rss</link>
        <pubDate>Sat, 19 Dec 2026 15:00:00</pubDate>
        <description><![CDATA[
          <nav>Menu | Connexion | Abonnement</nav>
          <article>
            <p>Les marchés français réagissent aux décisions budgétaires annoncées à Paris.</p>
            <p>Les analystes estiment que l'investissement énergétique devrait accélérer dès janvier
            malgré les incertitudes européennes sur les taux d'intérêt et l'inflation.</p>
          </article>
          <footer>Tous droits réservés</footer>
        ]]></description>
      </item>
    </channel></rss>
    """

    saved_path, fetched_at = vault.save("lemonde_une", sample_rss, ext="xml")
    raw_event = RawArticleEvent(
        source_id="lemonde_une",
        raw_payload_path=saved_path,
        source_type="rss",
        fetched_at=fetched_at,
    )

    articles = cleaner.clean_event(raw_event)
    assert len(articles) == 1
    art = articles[0]
    assert art.title == "Économie : café à Paris, ça bouge"
    assert "français" in art.body and "énergétique" in art.body
    assert "utm_source" not in art.url
    assert art.source_domain == "lemonde.fr"
    assert art.language == "fr"
    assert art.published_at == datetime(2026, 12, 19, 14, 0, tzinfo=UTC)
    assert art.simhash is not None


def test_cleaner_parses_gdelt_json(tmp_path: Path) -> None:
    vault = RawVault(tmp_path)
    registry = load_feed_registry("configs/feeds.yaml")
    cleaner = ArticleCleaner(vault=vault, registry=registry)

    payload = {
        "articles": [
            {
                "url": "https://example.org/news/grid-deal",
                "title": "Grid expansion agreement signed in Brussels",
                "seendate": "20261219T111500Z",
                "language": "English",
            }
        ]
    }
    saved_path, fetched_at = vault.save("gdelt_world_en", json.dumps(payload), ext="json")
    raw_event = RawArticleEvent(
        source_id="gdelt_world_en",
        raw_payload_path=saved_path,
        source_type="gdelt",
        fetched_at=fetched_at,
    )

    articles = cleaner.clean_event(raw_event)
    assert len(articles) == 1
    assert articles[0].published_at == datetime(2026, 12, 19, 11, 15, tzinfo=UTC)
    assert articles[0].language == "en"


def test_cleaner_raises_on_malformed_poison_payload(tmp_path: Path) -> None:
    vault = RawVault(tmp_path)
    registry = load_feed_registry("configs/feeds.yaml")
    cleaner = ArticleCleaner(vault=vault, registry=registry)

    saved_path, fetched_at = vault.save("bbc_world", "<<<NOT VALID XML AT ALL>>>", ext="xml")
    raw_event = RawArticleEvent(
        source_id="bbc_world",
        raw_payload_path=saved_path,
        source_type="rss",
        fetched_at=fetched_at,
    )

    with pytest.raises(PayloadParseError):
        cleaner.clean_event(raw_event)
