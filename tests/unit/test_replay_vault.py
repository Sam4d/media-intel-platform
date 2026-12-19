from pathlib import Path

from scripts.replay_vault import discover_vault_events, normalize_date_prefix


def test_normalize_date_prefix_accepts_dashes_and_slashes() -> None:
    assert normalize_date_prefix("2026-12-19") == "2026/12/19"
    assert normalize_date_prefix("2026/12/19/") == "2026/12/19"
    assert normalize_date_prefix(None) is None


def test_discover_vault_events_filters_by_date_and_source(tmp_path: Path) -> None:
    bbc_dir = tmp_path / "2026" / "12" / "19" / "bbc_world"
    lm_dir = tmp_path / "2026" / "12" / "19" / "lemonde_une"
    old_dir = tmp_path / "2026" / "12" / "18" / "bbc_world"
    for d in (bbc_dir, lm_dir, old_dir):
        d.mkdir(parents=True)

    (bbc_dir / "20261219T120000Z_aaa.xml").write_text("<rss/>", encoding="utf-8")
    (lm_dir / "20261219T120000Z_bbb.xml").write_text("<rss/>", encoding="utf-8")
    (old_dir / "20261218T120000Z_ccc.xml").write_text("<rss/>", encoding="utf-8")

    day_events = discover_vault_events(tmp_path, date_prefix="2026-12-19")
    assert len(day_events) == 2

    filtered = discover_vault_events(tmp_path, date_prefix="2026-12-19", source_id="bbc_world")
    assert len(filtered) == 1
    assert filtered[0].source_id == "bbc_world"
