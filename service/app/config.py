"""Настройки сервиса из переменных окружения (шаблон — .env.example в корне репозитория)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

SERVICE_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./forecast.db"
    # Секрет для подписи токенов обязателен и задаётся только через окружение.
    jwt_secret: SecretStr = Field(min_length=32)
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = 60
    # Учётная запись администратора создаётся при старте, если задана.
    admin_username: str | None = None
    admin_password: SecretStr | None = None
    model_path: Path = SERVICE_DIR / "model" / "vol_model.json"


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
