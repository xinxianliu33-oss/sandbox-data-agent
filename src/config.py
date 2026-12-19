from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class Settings(BaseSettings):
    openai_api_key: str
    openai_base_url: str | None = None
    model_name: str
    sandbox_timeout: int = 30
    max_retries: int = 3
    embedding_api_key: str | None = None
    embedding_base_url: str | None = None
    embedding_model: str | None = None

    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator(
        "openai_base_url",
        "embedding_api_key",
        "embedding_base_url",
        "embedding_model",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: str | None) -> str | None:
        if isinstance(value, str) and not value.strip():
            return None
        return value


settings = Settings()
