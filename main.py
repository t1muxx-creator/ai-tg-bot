"""Точка входа: polling (локально) или webhook + /health (Render)."""

import asyncio
import hashlib
import logging
import signal

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application
from aiohttp import web

from bot.config import WEBHOOK_PATH, ConfigError, get_settings
from bot.database import db
from bot.handlers import user as user_handlers
from bot.services import scheduler
from bot.services.ai import close_ai

logger = logging.getLogger(__name__)


def _webhook_secret(bot_token: str) -> str:
    """Секрет для заголовка X-Telegram-Bot-Api-Secret-Token (только [A-Za-z0-9_-], до 256 символов)."""
    return hashlib.sha256(f"webhook:{bot_token}".encode()).hexdigest()


async def on_startup(bot: Bot, dispatcher: Dispatcher) -> None:
    settings = get_settings()

    await db.init_db()
    scheduler.init_scheduler(bot)
    scheduler.start_scheduler()
    await scheduler.restore_tasks()

    if settings.use_webhook:
        await bot.set_webhook(
            url=settings.webhook_full_url,
            secret_token=_webhook_secret(settings.bot_token),
            allowed_updates=dispatcher.resolve_used_update_types(),
            drop_pending_updates=True,
        )
        logger.info("Webhook установлен: %s", settings.webhook_full_url)
    else:
        await bot.delete_webhook(drop_pending_updates=True)
        logger.info("Режим polling")


async def on_shutdown() -> None:
    scheduler.shutdown_scheduler()
    await close_ai()
    await db.close_db()
    logger.info("Ресурсы освобождены")


async def health(_: web.Request) -> web.Response:
    return web.Response(text="OK", status=200)


def _build_dispatcher() -> Dispatcher:
    dp = Dispatcher()
    dp.include_router(user_handlers.router)
    dp.startup.register(on_startup)
    dp.shutdown.register(on_shutdown)
    return dp


async def run_polling(bot: Bot, dp: Dispatcher) -> None:
    await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())


async def run_webhook(bot: Bot, dp: Dispatcher) -> None:
    settings = get_settings()

    app = web.Application()
    app.router.add_get("/health", health)
    SimpleRequestHandler(
        dispatcher=dp,
        bot=bot,
        secret_token=_webhook_secret(settings.bot_token),
    ).register(app, path=WEBHOOK_PATH)
    setup_application(app, dp, bot=bot)  # вызывает dp.startup / dp.shutdown вместе с приложением

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host="0.0.0.0", port=settings.port)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:  # Windows
            pass

    try:
        await site.start()
        logger.info("HTTP-сервер запущен на порту %d", settings.port)
        await stop_event.wait()
    finally:
        await runner.cleanup()
        await bot.session.close()


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    logging.getLogger("apscheduler").setLevel(logging.WARNING)

    try:
        settings = get_settings()
    except ConfigError as exc:
        raise SystemExit(f"Ошибка конфигурации: {exc}") from None

    bot = Bot(
        token=settings.bot_token,
        default=DefaultBotProperties(link_preview_is_disabled=True),
    )
    dp = _build_dispatcher()

    if settings.use_webhook:
        await run_webhook(bot, dp)
    else:
        await run_polling(bot, dp)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        pass