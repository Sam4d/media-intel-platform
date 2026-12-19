from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timestamp must include a timezone offset (UTC required).")
    return value.astimezone(UTC)


class RawArticleEvent(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    source_id: str = Field(min_length=1, max_length=128)
    raw_payload_path: str = Field(min_length=1)
    source_type: Literal["rss", "gdelt"] = "rss"
    fetched_at: datetime

    @field_validator("fetched_at")
    @classmethod
    def validate_fetched_at_utc(cls, value: datetime) -> datetime:
        return _ensure_utc(value)


class CleanArticleEvent(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    url: str = Field(min_length=1)
    url_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    simhash: int | None = None
    source_id: str = Field(min_length=1, max_length=128)
    source_domain: str = Field(min_length=1, max_length=255)
    title: str = Field(min_length=1)
    body: str = Field(min_length=1)
    language: str = Field(min_length=2, max_length=16)
    published_at: datetime
    fetched_at: datetime
    raw_payload_path: str | None = None

    @field_validator("published_at", "fetched_at")
    @classmethod
    def validate_timestamps_utc(cls, value: datetime) -> datetime:
        return _ensure_utc(value)
