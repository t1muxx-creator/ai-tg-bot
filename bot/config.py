"""Загрузка и валидация переменных окружения, список моделей."""

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

DEFAULT_MODEL = "openrouter/free"
WEBHOOK_PATH = "/webhook"

# Модели, которые принимают изображения (image_url).
VISION_PRIMARY_MODEL = "nvidia/nemotron-3.5-super-vl:free"
VISION_FALLBACK_MODEL = "google/gemma-4-31b-it:free"
VISION_MODELS: frozenset[str] = frozenset(
    {
        "nvidia/nemotron-3.5-super-vl:free",
        "google/gemma-4-31b-it:free",
        "google/gemma-4-26b-a4b-it:free",
    }
)


class ConfigError(RuntimeError):
    """Ошибка конфигурации .env."""


@dataclass(frozen=True, slots=True)
class ModelOption:
    id: str
    title: str
    note: str


MODEL_OPTIONS = (
    ModelOption("openrouter/free", "Авто-выбор", "любая свободная"),
    ModelOption("nvidia/nemotron-3.5-lightning:free", "Nemotron 3.5 Lightning", "быстрая для чата"),
    ModelOption("nvidia/nemotron-3-ultra-550b-a55b:free", "Nemotron 3 Ultra", "логика и код"),
    ModelOption("nvidia/nemotron-3.5-super-vl:free", "Nemotron 3.5 Super VL", "универсальная"),
    ModelOption("baidu/ernie-5.5-flash-preview:free", "ERNIE 5.5 Flash", "быстрая 280B"),
    ModelOption("particle-ai/particle-1:free", "Particle-1", "код"),
    ModelOption("google/gemma-4-31b-it:free", "Gemma 4 31B", "умная"),
    ModelOption("google/gemma-4-26b-a4b-it:free", "Gemma 4 26B", "быстрая"),
)

_MODELS_BY_ID: dict[str, ModelOption] = {m.id: m for m in MODEL_OPTIONS}


def get_model_option(model_id: str) -> ModelOption | None:
    return _MODELS_BY_ID.get(model_id)


def model_supports_vision(model_id: str) -> bool:
    return model_id in VISION_MODELS


@dataclass(frozen=True, slots=True)
class Settings:
    bot_token: str
    openrouter_api_key: str
    openrouter_model: str
    database_url: str
    webhook_url: str
    port: int
    daily_limit: int
    groq_api_key: str = ""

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
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return _load_settings()


def resolve_model(selected: str | None) -> str:
    """Модель пользователя, если она есть в списке; иначе модель по умолчанию из .env."""
    if selected and selected in _MODELS_BY_ID:
        return selected
    return get_settings().openrouter_model