from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """All configuration for the project, loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["openai", "anthropic", "groq"] = "groq"
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    groq_api_key: str = ""
    generation_model: str = "openai/gpt-oss-120b"
    judge_model: str = "openai/gpt-oss-20b"

    database_url: str
    edgar_user_agent: str


@lru_cache
def get_settings() -> AppSettings:
    """Load settings once and reuse them everywhere."""
    return AppSettings()  # pyright: ignore[reportCallIssue]  (values come from .env at runtime)
