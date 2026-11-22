import asyncio
import logging
from google import genai
from google.genai import types
from bot.config import GEMINI_API_KEY

client = genai.Client(api_key=GEMINI_API_KEY)

PRIMARY_MODEL = "gemini-3.8-flash"
_cached_fallbacks: list[str] = []

SYSTEM_PROMPT = (
    "Ты — профессиональный ИИ-ассистент. Отвечай чётко, структурно и строго по делу. "
    "Не используй канцелярит, воду, лишние вступления и дежурные фразы вроде 'Конечно, я с радостью помогу'. "
    "Если данных для точного ответа не хватает или ты не уверен в факте — скажи об этом прямо, не выдумывай."
)


async def _get_fallback_models() -> list[str]:
    global _cached_fallbacks
    if _cached_fallbacks:
        return _cached_fallbacks

    models: list[str] = []
    try:
        pager = await client.aio.models.list()
        async for m in pager:
            name = (m.name or "").replace("models/", "")
            actions = getattr(m, "supported_actions", None) or []
            if actions and "generateContent" not in actions:
                continue
            if (
                "gemini" in name
                and name != PRIMARY_MODEL
                and not any(x in name for x in ("embedding", "imagen", "veo", "tts", "image", "robotics"))
            ):
                models.append(name)
    except Exception as e:
        logging.warning(f"Не удалось получить список резервных моделей: {e}")

    models.sort(key=lambda x: ("lite" not in x, "flash" not in x, x))
    _cached_fallbacks = models[:4]
    return _cached_fallbacks


async def _call_model(model_name: str, user_text: str) -> str:
    response = await asyncio.wait_for(
        client.aio.models.generate_content(
            model=model_name,
            contents=user_text,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.3,
            ),
        ),
        timeout=20.0,
    )
    return response.text or ""


async def generate_answer(user_text: str) -> str:
    # 1. Две попытки на основной модели с паузой 1.5 сек при перегрузке (503)
    for attempt in range(2):
        try:
            text = await _call_model(PRIMARY_MODEL, user_text)
            if text:
                logging.info(f"Ответ получен от {PRIMARY_MODEL}")
                return text
        except Exception as e:
            logging.warning(f"{PRIMARY_MODEL} (попытка {attempt + 1}) недоступна: {e}")
            if attempt == 0:
                await asyncio.sleep(1.5)

    # 2. Автопереключение на резервные доступные модели Gemini
    for fallback_model in await _get_fallback_models():
        try:
            text = await _call_model(fallback_model, user_text)
            if text:
                logging.info(f"Сработал резерв — ответ получен от {fallback_model}")
                return text
        except Exception as e:
            logging.warning(f"Резервная модель {fallback_model} не ответила: {e}")

    return "Все модели Gemini сейчас перегружены на стороне Google. Повтори запрос через 10–15 секунд."