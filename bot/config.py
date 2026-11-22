import os
from dotenv import load_dotenv

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not BOT_TOKEN:
    raise ValueError("Ошибка: не найден BOT_TOKEN в файле .env")

if not GEMINI_API_KEY:
    raise ValueError("Ошибка: не найден GEMINI_API_KEY в файле .env")