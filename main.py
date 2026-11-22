import asyncio
import logging
from aiogram import Bot, Dispatcher, F, types
from aiogram.enums import ChatAction
from aiogram.filters import CommandStart
from bot.config import BOT_TOKEN
from bot.services.ai import generate_answer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()


@dp.message(CommandStart())
async def cmd_start(message: types.Message) -> None:
    await message.answer(
        "Готов к работе. Напиши свой вопрос или задачу — отвечу коротко и по делу."
    )


@dp.message(F.text)
async def handle_text(message: types.Message) -> None:
    await bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)
    reply_text = await generate_answer(message.text)

    # Telegram запрещает сообщения длиннее 4096 символов — режем на безопасные части
    for i in range(0, len(reply_text), 4000):
        await message.answer(reply_text[i : i + 4000])


@dp.message()
async def handle_non_text(message: types.Message) -> None:
    await message.answer("Пока я принимаю только текстовые сообщения.")


async def main() -> None:
    await bot.delete_webhook(drop_pending_updates=True)
    logging.info("Бот запущен. Нажми Ctrl + C для остановки.")
    await dp.start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logging.info("Бот остановлен вручную.")