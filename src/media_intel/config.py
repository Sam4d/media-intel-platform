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

    # Project 2 ONNX Runtime CPU settings (i3-8100 4-core)
    models_dir: str = "./models"
    ort_providers: str = "CPUExecutionProvider"
    ort_intra_op_threads: int = 4
    ort_inter_op_threads: int = 1

    # Phase 5 Local LLM (Ollama Qwen2.5-3B-Instruct, auto-unloads after 5m idle)
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_keep_alive: str = "5m"


settings = Settings()
