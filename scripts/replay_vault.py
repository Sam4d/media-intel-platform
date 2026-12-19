import argparse
import asyncio
import time
from datetime import UTC, datetime
from pathlib import Path

from faststream.redis import RedisBroker

from media_intel.config import settings
from media_intel.schemas import RawArticleEvent
from media_intel.streams import STREAM_RAW_ARTICLES


def parse_fetched_at(path: Path) -> datetime:
    prefix = path.stem.split("_", 1)[0]
    try:
        return datetime.strptime(prefix, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
    except ValueError:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)


def discover_vault_events(
    vault_dir: Path,
    date_prefix: str | None = None,
) -> list[RawArticleEvent]:
    root = vault_dir / date_prefix if date_prefix else vault_dir
    if not root.exists():
        return []

    events: list[RawArticleEvent] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".xml", ".json"}:
            continue
        source_type = "gdelt" if path.suffix.lower() == ".json" else "rss"
        events.append(
            RawArticleEvent(
                source_id=path.parent.name,
                raw_payload_path=path.as_posix(),
                source_type=source_type,
                fetched_at=parse_fetched_at(path),
            )
        )
    return events


async def replay(
    vault_dir: Path,
    date_prefix: str | None,
    stream: str,
) -> int:
    events = discover_vault_events(vault_dir, date_prefix=date_prefix)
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
        help="Date partition to replay (e.g. 2026/12/19). Omit to replay all.",
    )
    parser.add_argument("--vault-dir", default=settings.raw_vault_dir)
    parser.add_argument("--stream", default=STREAM_RAW_ARTICLES)
    args = parser.parse_args()
    asyncio.run(replay(Path(args.vault_dir), args.date, args.stream))


if __name__ == "__main__":
    main()
