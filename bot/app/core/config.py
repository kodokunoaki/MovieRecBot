"""Configuration for the Telegram bot service."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed bot settings."""

    telegram_bot_token: str = "placeholder-token"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
