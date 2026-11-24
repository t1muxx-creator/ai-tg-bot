"""Загрузка и валидация переменных окружения."""

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

DEFAULT_MODEL = "openrouter/free"
WEBHOOK_PATH = "/webhook"


class ConfigError(RuntimeError):
    """Ошибка конфигурации .env."""


@dataclass(frozen=True, slots=True)
class Settings:
    bot_token: str
    openrouter_api_key: str
    openrouter_model: str
    database_url: str
    webhook_url: str
    port: int
    daily_limit: int

    @property
    def use_webhook(self) -> bool:
        return bool(self.webhook_url)

    @property
    def webhook_full_url(self) -> str:
        return f"{self.webhook_url}{WEBHOOK_PATH}"


def _get_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} должен быть целым числом, получено: {raw!r}") from None
    if value < minimum:
        raise ConfigError(f"{name} должен быть >= {minimum}, получено: {value}")
    return value


def _load_settings() -> Settings:
    load_dotenv()

    required = ("BOT_TOKEN", "OPENROUTER_API_KEY", "DATABASE_URL")
    missing = [name for name in required if not os.getenv(name, "").strip()]
    if missing:
        raise ConfigError(f"Не заданы обязательные переменные в .env: {', '.join(missing)}")

    database_url = os.environ["DATABASE_URL"].strip()
    if not database_url.startswith(("postgresql://", "postgres://")):
        raise ConfigError("DATABASE_URL должен начинаться с postgresql:// или postgres://")

    webhook_url = os.getenv("WEBHOOK_URL", "").strip().rstrip("/")
    if webhook_url.endswith(WEBHOOK_PATH):
        webhook_url = webhook_url.removesuffix(WEBHOOK_PATH).rstrip("/")
    if webhook_url and not webhook_url.startswith("https://"):
        raise ConfigError("WEBHOOK_URL должен начинаться с https://")

    return Settings(
        bot_token=os.environ["BOT_TOKEN"].strip(),
        openrouter_api_key=os.environ["OPENROUTER_API_KEY"].strip(),
        openrouter_model=os.getenv("OPENROUTER_MODEL", "").strip() or DEFAULT_MODEL,
        database_url=database_url,
        webhook_url=webhook_url,
        port=_get_int("PORT", 8080),
        daily_limit=_get_int("DAILY_LIMIT", 50),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return _load_settings()