"""Configuration for the orchestrator service."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed orchestrator settings for the infrastructure phase."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
