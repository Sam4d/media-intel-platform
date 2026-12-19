from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


class RawVault:
    """Archives raw RSS XML and GDELT JSON payloads in date-partitioned folders."""

    def __init__(self, base_dir: str | Path = "./data/raw_vault") -> None:
        self.base_dir = Path(base_dir)

    def save(
        self,
        source_id: str,
        payload: str | bytes,
        ext: str = "xml",
        fetched_at: datetime | None = None,
    ) -> tuple[str, datetime]:
        ts = (fetched_at or datetime.now(UTC)).astimezone(UTC)
        ext_clean = ext.lstrip(".").lower()
        rel_dir = Path(f"{ts:%Y}") / f"{ts:%m}" / f"{ts:%d}" / source_id
        target_dir = self.base_dir / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        filename = f"{ts:%Y%m%dT%H%M%SZ}_{uuid4().hex[:12]}.{ext_clean}"
        full_path = target_dir / filename

        text = payload.decode("utf-8", errors="replace") if isinstance(payload, bytes) else payload
        full_path.write_text(text, encoding="utf-8")

        return full_path.as_posix(), ts

    def read(self, path: str | Path) -> str:
        return Path(path).read_text(encoding="utf-8")
