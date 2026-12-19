import argparse
import asyncio
import itertools
import time
from datetime import UTC, datetime
from pathlib import Path

from faststream.redis import RedisBroker

from media_intel.config import settings
from media_intel.schemas import RawArticleEvent
from media_intel.streams import STREAM_RAW_ARTICLES


def normalize_date_prefix(date_prefix: str | None) -> str | None:
    if not date_prefix:
        return None
    return date_prefix.strip().replace("-", "/").strip("/")


def parse_fetched_at(path: Path) -> datetime:
    prefix = path.stem.split("_", 1)[0]
    try:
        return datetime.strptime(prefix, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
    except ValueError:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)


def discover_vault_events(
    vault_dir: Path,
    date_prefix: str | None = None,
    source_id: str | None = None,
) -> list[RawArticleEvent]:
    normalized_date = normalize_date_prefix(date_prefix)
    root = vault_dir / normalized_date if normalized_date else vault_dir
    if not root.exists():
        return []

    events: list[RawArticleEvent] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".xml", ".json"}:
            continue
        file_source = path.parent.name
        if source_id and file_source != source_id:
            continue
        source_type = "gdelt" if path.suffix.lower() == ".json" else "rss"
        events.append(
            RawArticleEvent(
                source_id=file_source,
                raw_payload_path=path.as_posix(),
                source_type=source_type,
                fetched_at=parse_fetched_at(path),
            )
        )
    return events


async def replay(
    vault_dir: Path,
    date_prefix: str | None,
    source_id: str | None,
    stream: str,
    burst: int | None = None,
) -> int:
    events = discover_vault_events(vault_dir, date_prefix=date_prefix, source_id=source_id)
    if burst is not None:
        if not events:
            print("No archived files found for burst replay.")
            return 0
        events = list(itertools.islice(itertools.cycle(events), burst))

    t0 = time.perf_counter()
    async with RedisBroker(settings.redis_url) as broker:
        for event in events:
            await broker.publish(event, stream=stream)
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"Replayed {len(events)} raw vault files to {stream} in {elapsed}s")
    return len(events)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay archived raw vault payloads to Redis")
    parser.add_argument(
        "--date",
        default=None,
        help="Date partition (YYYY-MM-DD or YYYY/MM/DD). Omit to replay all.",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Optional source_id filter (e.g. bbc_world, lemonde_une).",
    )
    parser.add_argument(
        "--burst",
        type=int,
        default=None,
        help="Optional exact number of events to publish (cycles archived files for load drills).",
    )
    parser.add_argument("--vault-dir", default=settings.raw_vault_dir)
    parser.add_argument("--stream", default=STREAM_RAW_ARTICLES)
    args = parser.parse_args()
    asyncio.run(replay(Path(args.vault_dir), args.date, args.source, args.stream, args.burst))


if __name__ == "__main__":
    main()
