"""Планировщик напоминаний (APScheduler) с восстановлением задач из БД."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta

from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError
from apscheduler.jobstores.base import JobLookupError
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.date import DateTrigger

from bot.database import db

logger = logging.getLogger(__name__)

_scheduler: AsyncIOScheduler | None = None
_bot: Bot | None = None

OVERDUE_DELAY_SECONDS = 5
MISFIRE_GRACE_SECONDS = 24 * 60 * 60


def _job_id(task_id: int) -> str:
    return f"task_{task_id}"


def init_scheduler(bot: Bot) -> None:
    """Создаёт планировщик. Вызывать внутри работающего event loop."""
    global _scheduler, _bot
    if _scheduler is not None:
        return
    _bot = bot
    _scheduler = AsyncIOScheduler(
        timezone=UTC,
        event_loop=asyncio.get_running_loop(),
        job_defaults={
            "coalesce": True,
            "max_instances": 1,
            "misfire_grace_time": MISFIRE_GRACE_SECONDS,
        },
    )


def _require() -> AsyncIOScheduler:
    if _scheduler is None:
        raise RuntimeError("Планировщик не инициализирован: вызовите init_scheduler()")
    return _scheduler


def start_scheduler() -> None:
    scheduler = _require()
    if not scheduler.running:
        scheduler.start()
        logger.info("Планировщик запущен")


def shutdown_scheduler() -> None:
    global _scheduler
    if _scheduler is not None and _scheduler.running:
        _scheduler.shutdown(wait=False)
    _scheduler = None


async def _send_reminder(task_id: int, chat_id: int, text: str) -> None:
    if _bot is None:
        logger.error("Бот не задан в планировщике, задача %s пропущена", task_id)
        return

    try:
        await _bot.send_message(chat_id, f"⏰ Напоминание:\n{text}")
    except (TelegramForbiddenError, TelegramBadRequest) as exc:
        # Чат недоступен (бот заблокирован/чат удалён) — повторять бессмысленно.
        logger.warning("Напоминание %s не доставлено (%s), закрываю задачу", task_id, exc)
    except Exception:
        # Сетевая/временная ошибка: задача остаётся pending и восстановится при рестарте.
        logger.exception("Ошибка отправки напоминания %s", task_id)
        return

    try:
        await db.mark_task_done(task_id)
    except Exception:
        logger.exception("Не удалось закрыть задачу %s в БД", task_id)


def schedule_reminder(task_id: int, chat_id: int, text: str, remind_at: datetime) -> None:
    """Планирует отправку напоминания. Просроченные задачи выполняются через несколько секунд."""
    scheduler = _require()

    if remind_at.tzinfo is None:
        remind_at = remind_at.replace(tzinfo=UTC)
    run_date = remind_at.astimezone(UTC)

    earliest = datetime.now(UTC) + timedelta(seconds=OVERDUE_DELAY_SECONDS)
    if run_date < earliest:
        run_date = earliest

    scheduler.add_job(
        _send_reminder,
        trigger=DateTrigger(run_date=run_date, timezone=UTC),
        args=(task_id, chat_id, text),
        id=_job_id(task_id),
        replace_existing=True,
    )


def cancel_reminder(task_id: int) -> None:
    """Снимает задание; если его нет — молча ничего не делает."""
    scheduler = _require()
    try:
        scheduler.remove_job(_job_id(task_id))
    except JobLookupError:
        pass


async def restore_tasks() -> int:
    """Загружает активные задачи из БД и планирует их заново после перезапуска."""
    tasks = await db.get_all_pending_tasks()
    restored = 0
    for task in tasks:
        try:
            schedule_reminder(task["id"], task["chat_id"], task["text"], task["remind_at"])
            restored += 1
        except Exception:
            logger.exception("Не удалось восстановить задачу %s", task["id"])
    logger.info("Восстановлено задач: %d из %d", restored, len(tasks))
    return restored