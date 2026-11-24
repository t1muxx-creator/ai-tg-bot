"""Инструменты для OpenRouter (tool calling): JSON-схемы и Python-функции."""

import json
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from bot.database import db

logger = logging.getLogger(__name__)

MAX_PENDING_TASKS = 50
MAX_DELAY_MINUTES = 60 * 24 * 365
FACT_KEY_MAX = 64
FACT_VALUE_MAX = 500
TASK_TEXT_MAX = 500

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "save_user_fact",
            "description": (
                "Сохранить в долговременную память устойчивый факт о пользователе "
                "(имя, город, профессия, предпочтения, семья и т.п.). "
                "Повторный вызов с тем же ключом обновляет значение."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "Короткое название факта, например: имя, город, хобби.",
                    },
                    "value": {
                        "type": "string",
                        "description": "Значение факта.",
                    },
                },
                "required": ["key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_reminder",
            "description": (
                "Создать напоминание. Укажи ровно один способ времени: "
                "delay_minutes (через сколько минут) ИЛИ remind_at "
                "(точное время в ISO 8601, по умолчанию UTC, например 2026-12-01T09:00:00+00:00)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Текст напоминания.",
                    },
                    "delay_minutes": {
                        "type": "integer",
                        "description": "Через сколько минут напомнить (от 1).",
                    },
                    "remind_at": {
                        "type": "string",
                        "description": "Точное время напоминания в формате ISO 8601.",
                    },
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_tasks",
            "description": "Показать все активные напоминания/задачи пользователя.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "complete_task",
            "description": "Отметить задачу выполненной / отменить напоминание по её id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {
                        "type": "integer",
                        "description": "ID задачи из list_tasks.",
                    },
                },
                "required": ["task_id"],
            },
        },
    },
]


# --------------------------------------------------------------- функции

async def save_user_fact(user_id: int, chat_id: int, args: dict[str, Any]) -> dict[str, Any]:
    key = str(args.get("key", "")).strip().lower()[:FACT_KEY_MAX]
    value = str(args.get("value", "")).strip()[:FACT_VALUE_MAX]
    if not key or not value:
        return {"ok": False, "error": "key и value обязательны"}
    await db.save_fact(user_id, key, value)
    return {"ok": True, "saved": {key: value}}


async def create_reminder(user_id: int, chat_id: int, args: dict[str, Any]) -> dict[str, Any]:
    # Импорт внутри функции: scheduler.py тоже может зависеть от db/tools.
    from bot.services import scheduler

    text = str(args.get("text", "")).strip()[:TASK_TEXT_MAX]
    if not text:
        return {"ok": False, "error": "text обязателен"}

    now = datetime.now(UTC)
    delay = args.get("delay_minutes")
    raw_at = args.get("remind_at")

    if delay is not None and str(delay).strip() != "":
        try:
            minutes = int(delay)
        except (TypeError, ValueError):
            return {"ok": False, "error": "delay_minutes должен быть целым числом"}
        if not 1 <= minutes <= MAX_DELAY_MINUTES:
            return {"ok": False, "error": f"delay_minutes должен быть от 1 до {MAX_DELAY_MINUTES}"}
        remind_at = now + timedelta(minutes=minutes)
    elif raw_at:
        try:
            remind_at = datetime.fromisoformat(str(raw_at).strip())
        except ValueError:
            return {"ok": False, "error": "remind_at должен быть в формате ISO 8601"}
        if remind_at.tzinfo is None:
            remind_at = remind_at.replace(tzinfo=UTC)
        remind_at = remind_at.astimezone(UTC)
        if remind_at <= now:
            return {"ok": False, "error": "remind_at уже в прошлом"}
    else:
        return {"ok": False, "error": "Укажите delay_minutes или remind_at"}

    if await db.count_pending_tasks(user_id) >= MAX_PENDING_TASKS:
        return {"ok": False, "error": f"Превышен лимит активных задач ({MAX_PENDING_TASKS})"}

    task_id = await db.create_task(user_id, chat_id, text, remind_at)
    try:
        scheduler.schedule_reminder(task_id, chat_id, text, remind_at)
    except Exception:
        logger.exception("Не удалось запланировать задачу %s", task_id)
        await db.complete_task(task_id, user_id)
        return {"ok": False, "error": "Не удалось запланировать напоминание"}

    return {
        "ok": True,
        "task_id": task_id,
        "text": text,
        "remind_at_utc": remind_at.isoformat(),
    }


async def list_tasks(user_id: int, chat_id: int, args: dict[str, Any]) -> dict[str, Any]:
    tasks = await db.get_pending_tasks(user_id)
    return {
        "ok": True,
        "count": len(tasks),
        "tasks": [
            {
                "id": t["id"],
                "text": t["text"],
                "remind_at_utc": t["remind_at"].astimezone(UTC).isoformat(),
            }
            for t in tasks
        ],
    }


async def complete_task(user_id: int, chat_id: int, args: dict[str, Any]) -> dict[str, Any]:
    from bot.services import scheduler

    try:
        task_id = int(args.get("task_id"))
    except (TypeError, ValueError):
        return {"ok": False, "error": "task_id должен быть целым числом"}

    if not await db.complete_task(task_id, user_id):
        return {"ok": False, "error": f"Активная задача #{task_id} не найдена"}

    try:
        scheduler.cancel_reminder(task_id)
    except Exception:
        logger.exception("Не удалось снять задание планировщика для задачи %s", task_id)
    return {"ok": True, "task_id": task_id, "status": "done"}


ToolHandler = Callable[[int, int, dict[str, Any]], Awaitable[dict[str, Any]]]

TOOL_HANDLERS: dict[str, ToolHandler] = {
    "save_user_fact": save_user_fact,
    "create_reminder": create_reminder,
    "list_tasks": list_tasks,
    "complete_task": complete_task,
}


async def execute_tool(name: str, arguments: str | dict[str, Any] | None, user_id: int, chat_id: int) -> str:
    """Выполняет инструмент и возвращает JSON-строку для сообщения role='tool'."""
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        return json.dumps({"ok": False, "error": f"Неизвестный инструмент: {name}"}, ensure_ascii=False)

    if isinstance(arguments, dict):
        args = arguments
    else:
        try:
            args = json.loads(arguments) if arguments and arguments.strip() else {}
        except json.JSONDecodeError:
            return json.dumps({"ok": False, "error": "Некорректный JSON в аргументах"}, ensure_ascii=False)
        if not isinstance(args, dict):
            return json.dumps({"ok": False, "error": "Аргументы должны быть объектом"}, ensure_ascii=False)

    try:
        result = await handler(user_id, chat_id, args)
    except Exception:
        logger.exception("Ошибка выполнения инструмента %s", name)
        result = {"ok": False, "error": "Внутренняя ошибка инструмента"}
    return json.dumps(result, ensure_ascii=False)