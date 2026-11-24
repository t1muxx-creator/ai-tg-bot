"""Запросы в OpenRouter (таймаут 20 с, 1 повтор) и цикл обработки tool_calls."""

import asyncio
import logging
import re
from datetime import UTC, datetime
from typing import Any

from openai import APIConnectionError, APIStatusError, AsyncOpenAI

from bot.config import get_settings, resolve_model
from bot.database import db
from bot.services.tools import TOOLS_SCHEMA, execute_tool

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
REQUEST_TIMEOUT = 20
RETRY_DELAY = 1.5
MAX_TOOL_ROUNDS = 5
MAX_TOKENS = 1500
MAX_STORED_LENGTH = 4000

EMPTY_REPLY = "Не получилось сформулировать ответ. Попробуй спросить иначе."
TOOLS_DONE_REPLY = "Готово."

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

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
        "\n".join(f"• {k}: {v}" for k, v in facts.items()) if facts else "пока ничего не известно"
    )
    return (
        "Ты — живой собеседник в Telegram с долговременной памятью, а не справочная служба. "
        "Пиши по-человечески: без официоза, канцелярита, занудства и дежурных фраз вроде "
        "«Конечно!», «Рад помочь», «Как ИИ-ассистент я…». Сразу к сути, без лишних вступлений "
        "и без пересказа вопроса.\n\n"
        "ТОН. Подстраивайся под собеседника: язык, «ты»/«вы», формальность, сленг, длину "
        "сообщений и количество эмодзи бери из его последних сообщений. Пишет коротко и "
        "расслабленно — отвечай так же. Пишет серьёзно и по делу — без шуток и болтовни. "
        "Имя используй редко и только к месту.\n\n"
        "ОФОРМЛЕНИЕ (строго):\n"
        "1. Разбивай текст на короткие абзацы по 2–3 предложения, между абзацами — пустая строка. "
        "Читать будут с телефона, стена текста недопустима.\n"
        "2. Markdown ЗАПРЕЩЁН: никаких **, __, ##, *, ``` и дефисов или звёздочек для списков.\n"
        "3. Для выделения разрешены ТОЛЬКО HTML-теги <b>…</b> (важное), <i>…</i> (акцент) "
        "и <code>…</code> (код, команды, имена файлов, значения). Других тегов нет. "
        "Выделяй экономно.\n"
        "4. Для списков используй символ «•» в начале каждой строки.\n"
        "5. Символы < > & вне тегов пиши как &lt; &gt; &amp;.\n\n"
        f"Текущее время: {now}.\n"
        f"Имя в Telegram: {user_name}.\n"
        f"Что известно о собеседнике:\n{facts_block}\n\n"
        "РАБОТА С ИНСТРУМЕНТАМИ:\n"
        "• Если собеседник сообщает устойчивый факт о себе (имя, город, профессия, "
        "часовой пояс, предпочтения) — сохрани его через save_user_fact.\n"
        "• Для напоминаний вызывай create_reminder. Относительное время («через 30 минут») — "
        "delay_minutes. Точное время переведи в UTC с учётом часового пояса из фактов; "
        "если пояс неизвестен — спроси, а не угадывай.\n"
        "• Показать задачи — list_tasks, отменить или закрыть — complete_task "
        "(id бери из list_tasks).\n"
        "• После инструмента коротко подтверди результат своими словами."
    )


async def _request(model: str, messages: list[dict[str, Any]], use_tools: bool) -> Any:
    """Один запрос к модели: таймаут 20 с, 1 повтор при сбое. Возвращает message."""
    kwargs: dict[str, Any] = {
        "model": model,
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

    logger.error("OpenRouter недоступен (модель %s): %r", model, last_exc)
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


def _clean(text: str | None) -> str:
    """Убирает блоки рассуждений <think>…</think>, которые добавляют некоторые модели."""
    return _THINK_RE.sub("", text or "").strip()


async def generate_reply(user_id: int, chat_id: int, user_text: str, user_name: str) -> str:
    """Формирует ответ ИИ с учётом памяти и выбранной модели, выполняет tool_calls."""
    facts, history, selected = await asyncio.gather(
        db.get_facts(user_id),
        db.get_recent_messages(user_id),
        db.get_user_model(user_id),
    )
    model = resolve_model(selected)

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
            message = await _request(model, messages, use_tools)
        except AIUnavailableError as exc:
            if use_tools and exc.status_code in (400, 404):
                logger.warning("Модель %s не поддерживает tools, продолжаю без них", model)
                use_tools = False
                continue
            raise

        tool_calls = message.tool_calls if use_tools else None
        if not tool_calls:
            text = _clean(message.content)
            finished = True
            break

        tools_used = True
        messages.append(_assistant_tool_message(message))
        for call in tool_calls:
            result = await execute_tool(call.function.name, call.function.arguments, user_id, chat_id)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    if not finished:
        # Лимит раундов исчерпан — просим итоговый ответ без инструментов.
        message = await _request(model, messages, False)
        text = _clean(message.content)

    should_store = bool(text) or tools_used
    if not text:
        text = TOOLS_DONE_REPLY if tools_used else EMPTY_REPLY

    if should_store:
        await db.add_message(user_id, "user", user_text[:MAX_STORED_LENGTH])
        await db.add_message(user_id, "assistant", text[:MAX_STORED_LENGTH])
    return text