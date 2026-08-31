"""Configuration for the offline ingestion service."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_DUMP_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "TMDB_movie_dataset_v11.csv"
)


class Settings(BaseSettings):
    """Environment-backed settings for ingestion."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    tmdb_dump_path: Path = DEFAULT_DUMP_PATH
    embedding_model_name: str = "intfloat/multilingual-e5-small"
    qdrant_url: str = "http://qdrant:6333"
    movie_ingestion_limit: int = Field(default=50000, gt=0)
    ingestion_batch_size: int = Field(default=64, gt=0)


settings = Settings()
