from pathlib import Path
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, Field, field_validator


class RSSFeedConfig(BaseModel):
    source_id: str = Field(min_length=1, max_length=128)
    url: str
    language: str = Field(min_length=2, max_length=16)
    poll_interval_sec: int = Field(default=300, ge=30)
    default_tz: str

    @field_validator("default_tz")
    @classmethod
    def validate_tz(cls, v: str) -> str:
        ZoneInfo(v)
        return v


class GDELTQueryConfig(BaseModel):
    source_id: str = Field(min_length=1, max_length=128)
    query: str
    language: str = Field(min_length=2, max_length=16)
    poll_interval_sec: int = Field(default=900, ge=60)
    default_tz: str = "UTC"
    max_records: int = Field(default=50, ge=1, le=250)
    timespan: str = "30min"

    @field_validator("default_tz")
    @classmethod
    def validate_tz(cls, v: str) -> str:
        ZoneInfo(v)
        return v


class FeedRegistry(BaseModel):
    user_agent: str
    rss_feeds: list[RSSFeedConfig]
    gdelt_queries: list[GDELTQueryConfig] = Field(default_factory=list)

    def get_source_map(self) -> dict[str, RSSFeedConfig | GDELTQueryConfig]:
        return {f.source_id: f for f in [*self.rss_feeds, *self.gdelt_queries]}


def load_feed_registry(path: str | Path = "configs/feeds.yaml") -> FeedRegistry:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return FeedRegistry.model_validate(raw)
