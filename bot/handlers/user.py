"""Команды и обработка текстовых сообщений."""

import asyncio
import logging
import weakref
from datetime import UTC

from aiogram import F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import Message
from aiogram.utils.chat_action import ChatActionSender

from bot.config import get_settings
from bot.database import db
from bot.services.ai import AIUnavailableError, generate_reply

logger = logging.getLogger(__name__)

router = Router(name="user")

TELEGRAM_LIMIT = 4096
MAX_INPUT_LENGTH = 4000

_locks: weakref.WeakValueDictionary[int, asyncio.Lock] = weakref.WeakValueDictionary()


def _get_lock(user_id: int) -> asyncio.Lock:
    lock = _locks.get(user_id)
    if lock is None:
        lock = asyncio.Lock()
        _locks[user_id] = lock
    return lock


def _split_text(text: str, size: int = TELEGRAM_LIMIT) -> list[str]:
    chunks: list[str] = []
    while len(text) > size:
        cut = text.rfind("\n", 0, size)
        if cut < size // 2:
            cut = text.rfind(" ", 0, size)
        if cut < size // 2:
            cut = size
        chunks.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    if text:
        chunks.append(text)
    return chunks


async def _answer(message: Message, text: str) -> None:
    for chunk in _split_text(text):
        await message.answer(chunk)


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    name = message.from_user.first_name if message.from_user else "друг"
    await message.answer(
        f"Привет, {name}! Я бот с долговременной памятью.\n\n"
        "Я запоминаю факты о вас, умею ставить напоминания и управлять задачами — "
        "просто напишите, что нужно, например: «напомни через 30 минут выключить духовку».\n\n"
        "Команды:\n"
        "/memory — что я о вас помню\n"
        "/tasks — активные напоминания\n"
        "/reset — очистить историю диалога (факты и задачи сохранятся)"
    )


@router.message(Command("reset"))
async def cmd_reset(message: Message) -> None:
    if message.from_user is None:
        return
    deleted = await db.clear_messages(message.from_user.id)
    await message.answer(f"История диалога очищена (удалено сообщений: {deleted}). Факты о вас сохранены.")


@router.message(Command("memory"))
async def cmd_memory(message: Message) -> None:
    if message.from_user is None:
        return
    facts = await db.get_facts(message.from_user.id)
    if not facts:
        await message.answer("Пока я ничего о вас не запомнил. Расскажите о себе!")
        return
    lines = "\n".join(f"• {key}: {value}" for key, value in facts.items())
    await _answer(message, f"Что я о вас помню:\n{lines}")


@router.message(Command("tasks"))
async def cmd_tasks(message: Message) -> None:
    if message.from_user is None:
        return
    tasks = await db.get_pending_tasks(message.from_user.id)
    if not tasks:
        await message.answer("Активных напоминаний нет.")
        return
    lines = "\n".join(
        f"#{t['id']} — {t['remind_at'].astimezone(UTC):%d.%m.%Y %H:%M} UTC — {t['text']}"
        for t in tasks
    )
    await _answer(
        message,
        f"Активные напоминания:\n{lines}\n\nЧтобы отменить, напишите: «отмени напоминание #id».",
    )


@router.message(F.text)
async def handle_text(message: Message) -> None:
    if message.from_user is None or not message.text:
        return

    settings = get_settings()
    user_id = message.from_user.id
    chat_id = message.chat.id
    user_text = message.text.strip()[:MAX_INPUT_LENGTH]
    if not user_text:
        return

    async with _get_lock(user_id):
        try:
            if not await db.check_and_increment_limit(user_id, settings.daily_limit):
                await message.answer(
                    f"Дневной лимит ({settings.daily_limit} сообщений) исчерпан. "
                    "Попробуйте завтра (сброс в 00:00 UTC)."
                )
                return

            async with ChatActionSender.typing(bot=message.bot, chat_id=chat_id):
                reply = await generate_reply(
                    user_id=user_id,
                    chat_id=chat_id,
                    user_text=user_text,
                    user_name=message.from_user.first_name,
                )
            await _answer(message, reply)

        except AIUnavailableError:
            await message.answer("ИИ-сервис сейчас недоступен. Попробуйте через минуту.")
        except Exception:
            logger.exception("Ошибка обработки сообщения пользователя %s", user_id)
            await message.answer("Произошла внутренняя ошибка. Попробуйте позже.")