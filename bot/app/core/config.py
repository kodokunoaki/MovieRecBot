"""Configuration for the Telegram bot service."""

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed bot settings."""

    telegram_bot_token: str = Field(min_length=1)
    orchestrator_url: str = "http://orchestrator:8000"
    orchestrator_request_timeout_seconds: float = Field(default=120.0, gt=0)

    @field_validator("telegram_bot_token")
    @classmethod
    def validate_telegram_bot_token(cls, token: str) -> str:
        """Reject example values so the bot cannot poll with a fake token."""
        if token == "placeholder-token" or token.startswith("replace-with-"):
            raise ValueError("TELEGRAM_BOT_TOKEN must be a real bot token")
        return token

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
