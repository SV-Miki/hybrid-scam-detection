"""Настройки инфраструктуры HTTP API."""

from pathlib import Path

from pydantic import AnyHttpUrl, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from hybrid_scam_detection.llm.config import LLMConfig
from hybrid_scam_detection.ml.artifacts import WORD_MODEL_PATH

DEFAULT_MAX_TEXT_CHARS = 20_000


class APISettings(BaseSettings):
    """Читает настройки из SCAM_* и локального .env."""

    model_config = SettingsConfigDict(
        env_prefix="SCAM_", env_file=".env", extra="ignore", hide_input_in_errors=True
    )

    ml_model_path: Path = WORD_MODEL_PATH
    ml_metadata_path: Path | None = None
    ollama_base_url: AnyHttpUrl = AnyHttpUrl(LLMConfig.base_url)
    max_text_chars: int = Field(default=DEFAULT_MAX_TEXT_CHARS, gt=0)
    db_host: str = "127.0.0.1"
    db_port: int = Field(default=55432, ge=1, le=65535)
    db_name: str = "scam_detection"
    db_user: str = "scam_app"
    db_password: SecretStr = SecretStr("scam-local-demo")
