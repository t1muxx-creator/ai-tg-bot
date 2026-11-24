"""Команды, выбор модели, нижняя клавиатура и обработка текста."""

import asyncio
import html
import logging
import re
import weakref
from collections.abc import Callable
from datetime import UTC

from aiogram import Bot, F, Router
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandStart
from aiogram.types import (
    BotCommand,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
)
from aiogram.utils.chat_action import ChatActionSender

from bot.config import DEFAULT_MODEL, MODEL_OPTIONS, get_model_option, get_settings, resolve_model
from bot.database import db
from bot.services.ai import AIUnavailableError, generate_reply

logger = logging.getLogger(__name__)

router = Router(name="user")

CHUNK_SIZE = 3000  # с запасом: HTML-экранирование увеличивает длину
MAX_INPUT_LENGTH = 4000

BTN_MODEL = "⚙️ Модель"
BTN_MEMORY = "🧠 Память"
BTN_TASKS = "📋 Задачи"

MAIN_KEYBOARD = ReplyKeyboardMarkup(
    keyboard=[[KeyboardButton(text=BTN_MODEL), KeyboardButton(text=BTN_MEMORY), KeyboardButton(text=BTN_TASKS)]],
    resize_keyboard=True,
)

BOT_COMMANDS = [
    BotCommand(command="start", description="Приветствие"),
    BotCommand(command="model", description="Выбрать модель ИИ"),
    BotCommand(command="memory", description="Что я о тебе помню"),
    BotCommand(command="tasks", description="Активные напоминания"),
    BotCommand(command="reset", description="Очистить историю диалога"),
]

_locks: weakref.WeakValueDictionary[int, asyncio.Lock] = weakref.WeakValueDictionary()


def _get_lock(user_id: int) -> asyncio.Lock:
    lock = _locks.get(user_id)
    if lock is None:
        lock = asyncio.Lock()
        _locks[user_id] = lock
    return lock


# ---------------------------------------------------- HTML-форматирование

_ALLOWED_TAG = re.compile(r"</?(?:b|i|code)\s*>", re.IGNORECASE)
_FENCE = re.compile(r"```[^\n`]*\n?(.*?)```", re.DOTALL)
_INLINE_CODE = re.compile(r"`([^`\n]+)`")
_BOLD = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
_ITALIC = re.compile(r"(?<![\w*])\*(?![\s*])([^*\n]+?)(?<![\s*])\*(?![\w*])")
_HEADING = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)
_BULLET = re.compile(r"^([ \t]*)[-*•][ \t]+", re.MULTILINE)
_PLACEHOLDER = re.compile(r"\x00(\d+)\x00")
_ANY_TAG = re.compile(r"<[^>]+>")
_EXTRA_NEWLINES = re.compile(r"\n{3,}")


def _sanitize_tags(text: str) -> str:
    """Оставляет только <b>, <i>, <code> (с балансировкой), остальное экранирует."""
    out: list[str] = []
    stack: list[str] = []
    pos = 0
    for match in _ALLOWED_TAG.finditer(text):
        out.append(html.escape(text[pos:match.start()], quote=False))
        raw = re.sub(r"\s+", "", match.group(0).lower())
        name = raw.strip("</>")
        if raw.startswith("</"):
            if stack and stack[-1] == name:
                stack.pop()
                out.append(f"</{name}>")
        else:
            stack.append(name)
            out.append(f"<{name}>")
        pos = match.end()
    out.append(html.escape(text[pos:], quote=False))
    while stack:
        out.append(f"</{stack.pop()}>")
    return "".join(out)


def to_telegram_html(text: str) -> str:
    """Приводит ответ модели к безопасному Telegram-HTML.

    Страхует от Markdown, который модель могла выдать вопреки промпту, и от битых тегов.
    """
    text = text.replace("\x00", "")
    store: list[str] = []

    def protect(match: re.Match[str]) -> str:
        code = html.escape(match.group(1).strip("\n"), quote=False)
        store.append(f"<code>{code}</code>")
        return f"\x00{len(store) - 1}\x00"

    text = _FENCE.sub(protect, text)
    text = _INLINE_CODE.sub(protect, text)

    text = _HEADING.sub(r"<b>\1</b>", text)
    text = _BOLD.sub(r"<b>\1</b>", text)
    text = _ITALIC.sub(r"<i>\1</i>", text)
    text = _BULLET.sub(r"\1• ", text)

    text = _sanitize_tags(html.unescape(text))
    text = _PLACEHOLDER.sub(lambda m: store[int(m.group(1))], text)
    return _EXTRA_NEWLINES.sub("\n\n", text).strip()


def _to_plain(rendered: str) -> str:
    return html.unescape(_ANY_TAG.sub("", rendered))


def _split_text(text: str, size: int = CHUNK_SIZE) -> list[str]:
    chunks: list[str] = []
    while len(text) > size:
        cut = text.rfind("\n\n", 0, size)
        if cut < size // 2:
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


async def _answer(
    message: Message,
    text: str,
    reply_markup: ReplyKeyboardMarkup | None = None,
) -> None:
    """Отправка в HTML; при ошибке разбора — откат на обычный текст.
    reply_markup прикрепляется к последней части ответа."""
    chunks = [c for c in (to_telegram_html(part) for part in _split_text(text)) if c]
    for index, rendered in enumerate(chunks):
        markup = reply_markup if index == len(chunks) - 1 else None
        try:
            await message.answer(rendered, parse_mode=ParseMode.HTML, reply_markup=markup)
        except TelegramBadRequest as exc:
            if "parse entities" not in str(exc).lower():
                raise
            logger.warning("Кривой HTML, отправляю обычным текстом: %s", exc)
            await message.answer(_to_plain(rendered), parse_mode=None, reply_markup=markup)


# ------------------------------------------------------------ пользователи

async def _register_user(user_id: int) -> bool:
    """Создаёт запись пользователя при первом контакте. True — пользователь новый."""
    if await db.get_user_model(user_id) is not None:
        return False
    await db.set_user_model(user_id, DEFAULT_MODEL)
    return True


# ---------------------------------------------------------------- startup

@router.startup()
async def register_bot_commands(bot: Bot) -> None:
    """Команды для системной кнопки Menu в Telegram."""
    try:
        await bot.set_my_commands(BOT_COMMANDS)
    except Exception:
        logger.exception("Не удалось зарегистрировать команды бота")


# --------------------------------------------------------------- команды

@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    if message.from_user is None:
        return
    await _register_user(message.from_user.id)
    name = message.from_user.first_name or "друг"
    await _answer(
        message,
        f"Привет, {name}! Я помню, что ты рассказываешь, и ставлю напоминания.\n\n"
        "Пиши как есть, например: «напомни через 30 минут выключить духовку».\n\n"
        "Модель ИИ можно сменить кнопкой <b>⚙️ Модель</b> внизу или командой /model.",
        reply_markup=MAIN_KEYBOARD,
    )


@router.message(Command("reset"))
async def cmd_reset(message: Message) -> None:
    if message.from_user is None:
        return
    deleted = await db.clear_messages(message.from_user.id)
    await _answer(message, f"История диалога очищена (удалено сообщений: {deleted}). Факты о тебе на месте.")


@router.message(Command("memory"))
@router.message(F.text == BTN_MEMORY)
async def cmd_memory(message: Message) -> None:
    if message.from_user is None:
        return
    facts = await db.get_facts(message.from_user.id)
    if not facts:
        await _answer(message, "Пока я о тебе ничего не запомнил. Расскажи о себе!")
        return
    lines = "\n".join(f"• {key}: {value}" for key, value in facts.items())
    await _answer(message, f"<b>Что я о тебе помню</b>\n\n{lines}")


@router.message(Command("tasks"))
@router.message(F.text == BTN_TASKS)
async def cmd_tasks(message: Message) -> None:
    if message.from_user is None:
        return
    tasks = await db.get_pending_tasks(message.from_user.id)
    if not tasks:
        await _answer(message, "Активных напоминаний нет.")
        return
    lines = "\n".join(
        f"#{t['id']} — {t['remind_at'].astimezone(UTC):%d.%m.%Y %H:%M} UTC — {t['text']}"
        for t in tasks
    )
    await _answer(
        message,
        f"<b>Активные напоминания</b>\n\n{lines}\n\nЧтобы отменить, напиши: «отмени напоминание #id».",
    )


# ---------------------------------------------------------- выбор модели

async def _model_view(user_id: int) -> tuple[str, InlineKeyboardMarkup]:
    current = resolve_model(await db.get_user_model(user_id))

    lines = ["<b>Выбери модель</b>", ""]
    rows: list[list[InlineKeyboardButton]] = []
    for index, option in enumerate(MODEL_OPTIONS):
        mark = "✅ " if option.id == current else ""
        lines.append(f"{mark}<b>{html.escape(option.title)}</b> — {html.escape(option.note)}")
        rows.append(
            [InlineKeyboardButton(text=f"{mark}{option.title}", callback_data=f"model:{index}")]
        )

    if get_model_option(current) is None:
        lines += ["", f"Сейчас используется: <code>{html.escape(current)}</code>"]
    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=rows)


@router.message(Command("model"))
@router.message(F.text == BTN_MODEL)
async def cmd_model(message: Message) -> None:
    if message.from_user is None:
        return
    text, keyboard = await _model_view(message.from_user.id)
    await message.answer(text, reply_markup=keyboard, parse_mode=ParseMode.HTML)


@router.callback_query(F.data.startswith("model:"))
async def cb_model(callback: CallbackQuery) -> None:
    try:
        option = MODEL_OPTIONS[int((callback.data or "").split(":", 1)[1])]
    except (ValueError, IndexError):
        await callback.answer("Неизвестная модель.", show_alert=True)
        return

    await db.set_user_model(callback.from_user.id, option.id)
    text, keyboard = await _model_view(callback.from_user.id)

    if isinstance(callback.message, Message):
        try:
            await callback.message.edit_text(text, reply_markup=keyboard, parse_mode=ParseMode.HTML)
        except TelegramBadRequest as exc:
            if "not modified" not in str(exc).lower():
                raise
    await callback.answer(f"Выбрано: {option.title}")


# ----------------------------------------------------------------- текст

@router.message(F.text)
async def handle_text(message: Message) -> None:
    user = message.from_user
    if user is None or not message.text:
        return

    user_text = message.text.strip()[:MAX_INPUT_LENGTH]
    if not user_text:
        return

    settings = get_settings()
    async with _get_lock(user.id):
        markup: ReplyKeyboardMarkup | None = None
        try:
            # Первое сообщение пользователя: регистрируем и показываем нижнюю клавиатуру.
            if await _register_user(user.id):
                markup = MAIN_KEYBOARD

            if not await db.check_and_increment_limit(user.id, settings.daily_limit):
                await _answer(
                    message,
                    f"Дневной лимит ({settings.daily_limit} сообщений) закончился. "
                    "Приходи завтра, сброс в 00:00 UTC.",
                    reply_markup=markup,
                )
                return

            async with ChatActionSender.typing(bot=message.bot, chat_id=message.chat.id):
                reply = await generate_reply(
                    user_id=user.id,
                    chat_id=message.chat.id,
                    user_text=user_text,
                    user_name=user.first_name,
                )
            await _answer(message, reply, reply_markup=markup)

        except AIUnavailableError:
            await _answer(
                message,
                "ИИ сейчас недоступен. Попробуй через минуту или выбери другую модель в /model.",
                reply_markup=markup,
            )
        except Exception:
            logger.exception("Ошибка обработки сообщения пользователя %s", user.id)
            await _answer(
                message,
                "Что-то пошло не так на моей стороне. Попробуй ещё раз позже.",
                reply_markup=markup,
            )