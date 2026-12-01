"""Configuration for the orchestrator service."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed settings for the orchestrator service."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_base_url: str = "http://llm_server:8080"
    llm_api_key: str = "not-needed"
    llm_request_timeout_seconds: float = Field(default=120.0, gt=0)
    llm_max_tokens: int = Field(default=384, gt=0)
    llm_temperature: float = Field(default=0.25, ge=0, le=2)
    synopsis_cache_dir: str = "/tmp/fastembed_cache"
    embedding_model_name: str = "intfloat/multilingual-e5-small"
    qdrant_url: str = "http://qdrant:6333"
    retrieval_top_k: int = Field(default=5, gt=0)
    redis_url: str = "redis://redis:6379"
    chat_max_message_chars: int = Field(default=1000, gt=0)
    chat_rate_limit: int = Field(default=5, gt=0)
    chat_rate_window_seconds: int = Field(default=60, gt=0)
    session_ttl_seconds: int = Field(default=86400, gt=0)
    history_turn_limit: int = Field(default=5, gt=0)
    feedback_limit: int = Field(default=10, gt=0)


settings = Settings()
