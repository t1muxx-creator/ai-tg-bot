"""Запросы в OpenRouter (таймаут 20 с, 1 повтор) и цикл обработки tool_calls."""

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

from openai import APIConnectionError, APIStatusError, AsyncOpenAI

from bot.config import get_settings
from bot.database import db
from bot.services.tools import TOOLS_SCHEMA, execute_tool

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
REQUEST_TIMEOUT = 20
RETRY_DELAY = 1.5
MAX_TOOL_ROUNDS = 5
MAX_TOKENS = 1024

EMPTY_REPLY = "Не удалось сформировать ответ. Попробуйте переформулировать запрос."
TOOLS_DONE_REPLY = "Готово."

_client: AsyncOpenAI | None = None


class AIUnavailableError(RuntimeError):
    """ИИ-сервис недоступен после повторной попытки."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        settings = get_settings()
        _client = AsyncOpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=settings.openrouter_api_key,
            timeout=REQUEST_TIMEOUT,
            max_retries=0,  # повторы делаем сами
        )
    return _client


async def close_ai() -> None:
    global _client
    if _client is not None:
        await _client.close()
        _client = None


def _build_system_prompt(facts: dict[str, str], user_name: str) -> str:
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC, %A")
    facts_block = (
        "\n".join(f"- {k}: {v}" for k, v in facts.items()) if facts else "пока ничего не известно"
    )
    return (
        "Ты — дружелюбный и полезный ассистент в Telegram с долговременной памятью. "
        "Отвечай на языке пользователя, кратко и по делу, обычным текстом без Markdown-разметки.\n\n"
        f"Текущее время: {now}.\n"
        f"Имя в Telegram: {user_name}.\n"
        f"Известные факты о пользователе:\n{facts_block}\n\n"
        "Правила работы с инструментами:\n"
        "- Если пользователь сообщает устойчивый факт о себе (имя, город, профессия, "
        "предпочтения) — сохрани его через save_user_fact.\n"
        "- Для напоминаний вызывай create_reminder. Если время относительное "
        "(«через 30 минут») — используй delay_minutes. Если указано точное время, "
        "переведи его в UTC с учётом часового пояса пользователя из фактов; если пояс "
        "неизвестен — уточни его у пользователя, а не угадывай.\n"
        "- Чтобы показать задачи — list_tasks, чтобы отменить или закрыть — complete_task "
        "(id бери из list_tasks).\n"
        "- После выполнения инструмента коротко подтверди результат пользователю."
    )


async def _request(messages: list[dict[str, Any]], use_tools: bool) -> Any:
    """Один запрос к модели: таймаут 20 с, 1 повтор при сбое. Возвращает message."""
    settings = get_settings()
    kwargs: dict[str, Any] = {
        "model": settings.openrouter_model,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": MAX_TOKENS,
    }
    if use_tools:
        kwargs["tools"] = TOOLS_SCHEMA
        kwargs["tool_choice"] = "auto"

    last_exc: Exception | None = None
    last_status: int | None = None

    for attempt in (1, 2):
        try:
            async with asyncio.timeout(REQUEST_TIMEOUT):
                response = await _get_client().chat.completions.create(**kwargs)
            if response.choices:
                return response.choices[0].message
            last_exc = RuntimeError("Пустой ответ от модели (нет choices)")
            last_status = None
        except (TimeoutError, APIConnectionError) as exc:
            last_exc, last_status = exc, None
        except APIStatusError as exc:
            last_exc, last_status = exc, exc.status_code
            if exc.status_code != 429 and exc.status_code < 500:
                break  # ошибки 4xx повтором не лечатся

        if attempt == 1 and (last_status is None or last_status == 429 or last_status >= 500):
            logger.warning("Сбой запроса к OpenRouter (%r), повторяю", last_exc)
            await asyncio.sleep(RETRY_DELAY)
        else:
            break

    logger.error("OpenRouter недоступен: %r", last_exc)
    raise AIUnavailableError(str(last_exc), status_code=last_status) from last_exc


def _assistant_tool_message(message: Any) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": message.content or "",
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments or "{}",
                },
            }
            for call in message.tool_calls
        ],
    }


async def generate_reply(user_id: int, chat_id: int, user_text: str, user_name: str) -> str:
    """Формирует ответ ИИ с учётом памяти и выполняет вызовы инструментов."""
    facts, history = await asyncio.gather(
        db.get_facts(user_id),
        db.get_recent_messages(user_id),
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _build_system_prompt(facts, user_name)},
        *history,
        {"role": "user", "content": user_text},
    ]

    use_tools = True
    tools_used = False
    text = ""
    finished = False

    for _ in range(MAX_TOOL_ROUNDS):
        try:
            message = await _request(messages, use_tools)
        except AIUnavailableError as exc:
            if use_tools and exc.status_code in (400, 404):
                logger.warning("Модель не поддерживает tools, продолжаю без них")
                use_tools = False
                continue
            raise

        tool_calls = message.tool_calls if use_tools else None
        if not tool_calls:
            text = (message.content or "").strip()
            finished = True
            break

        tools_used = True
        messages.append(_assistant_tool_message(message))
        for call in tool_calls:
            result = await execute_tool(call.function.name, call.function.arguments, user_id, chat_id)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    if not finished:
        # Лимит раундов исчерпан — просим итоговый ответ без инструментов.
        message = await _request(messages, False)
        text = (message.content or "").strip()

    if not text:
        text = TOOLS_DONE_REPLY if tools_used else EMPTY_REPLY
    else:
        await db.add_message(user_id, "user", user_text)
        await db.add_message(user_id, "assistant", text)
        return text

    if tools_used:
        await db.add_message(user_id, "user", user_text)
        await db.add_message(user_id, "assistant", text)
    return text