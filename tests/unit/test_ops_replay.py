from typing import Any

from media_intel.ops.replay import inspect_dlq, replay_dlq


class _FakeRedis:
    def __init__(self) -> None:
        self.streams: dict[str, list[tuple[str, dict[str, str]]]] = {
            "stream:dlq": [
                ("1700000000000-0", {"__data__": '{"url_hash":"abc"}'}),
            ]
        }

    async def xrange(
        self, stream: str, min: str = "-", max: str = "+", count: int = 25
    ) -> list[tuple[str, dict[str, str]]]:
        return self.streams.get(stream, [])[:count]

    async def xadd(self, stream: str, payload: dict[str, Any]) -> str:
        self.streams.setdefault(stream, []).append(("1700000000001-0", payload))
        return "1700000000001-0"

    async def xdel(self, stream: str, entry_id: str) -> int:
        entries = self.streams.get(stream, [])
        self.streams[stream] = [e for e in entries if e[0] != entry_id]
        return 1


async def test_inspect_and_replay_dlq_dry_run_and_commit() -> None:
    fake = _FakeRedis()
    inspected = await inspect_dlq(fake, stream="stream:dlq")  # type: ignore[arg-type]
    assert len(inspected) == 1

    dry = await replay_dlq(fake, dry_run=True)  # type: ignore[arg-type]
    assert dry.replayed == 1
    assert "stream:clean_articles" not in fake.streams

    live = await replay_dlq(fake, delete_replayed=True)  # type: ignore[arg-type]
    assert live.replayed == 1
    assert len(fake.streams["stream:clean_articles"]) == 1
    assert len(fake.streams["stream:dlq"]) == 0
