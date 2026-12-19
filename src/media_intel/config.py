from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = (
        "postgresql+asyncpg://aisense:aisense_dev_password@127.0.0.1:5432/aisense"
    )
    redis_url: str = "redis://127.0.0.1:6379/0"
    raw_vault_dir: str = "./data/raw_vault"


settings = Settings()
