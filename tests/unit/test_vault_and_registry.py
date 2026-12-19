from datetime import UTC, datetime
from pathlib import Path

from media_intel.ingestion.feed_registry import load_feed_registry
from media_intel.ingestion.vault import RawVault


def test_load_feed_registry() -> None:
    registry = load_feed_registry("configs/feeds.yaml")
    assert len(registry.rss_feeds) >= 30
    assert len(registry.gdelt_queries) >= 1
    sources = registry.get_source_map()
    assert sources["lemonde_une"].default_tz == "Europe/Paris"


def test_raw_vault_date_partition_and_utf8(tmp_path: Path) -> None:
    vault = RawVault(base_dir=tmp_path)
    ts = datetime(2026, 12, 19, 13, 45, 0, tzinfo=UTC)
    sample_xml = "<rss><item><title>Économie : café à Paris — ça marche</title></item></rss>"

    saved_path, saved_ts = vault.save("lemonde_une", sample_xml, ext="xml", fetched_at=ts)

    assert saved_ts == ts
    assert "2026/12/19/lemonde_une/" in saved_path
    assert saved_path.endswith(".xml")
    assert vault.read(saved_path) == sample_xml
