"""PostgreSQL (Neon) через asyncpg: пул, схема, сообщения, факты, задачи, лимиты, модели."""

import asyncio
import logging
import ssl
from datetime import datetime
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import asyncpg

from bot.config import DEFAULT_MODEL, get_settings

logger = logging.getLogger(__name__)

HISTORY_LIMIT = 16
MESSAGES_KEEP = 200

_pool: asyncpg.Pool | None = None

_RETRYABLE = (
    asyncpg.PostgresConnectionError,
    asyncpg.InterfaceError,
    ConnectionError,
    TimeoutError,
)

SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS users (
    user_id        BIGINT PRIMARY KEY,
    selected_model TEXT        NOT NULL DEFAULT '{DEFAULT_MODEL}',
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
ALTER TABLE users
    ADD COLUMN IF NOT EXISTS selected_model TEXT NOT NULL DEFAULT '{DEFAULT_MODEL}';
ALTER TABLE users
    ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT now();
ALTER TABLE users
    ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT now();
CREATE UNIQUE INDEX IF NOT EXISTS idx_users_user_id ON users (user_id);

CREATE TABLE IF NOT EXISTS messages (
    id         BIGSERIAL PRIMARY KEY,
    user_id    BIGINT      NOT NULL,
    role       TEXT        NOT NULL,
    content    TEXT        NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_messages_user_id_id ON messages (user_id, id DESC);

CREATE TABLE IF NOT EXISTS user_facts (
    id         BIGSERIAL PRIMARY KEY,
    user_id    BIGINT      NOT NULL,
    fact_key   TEXT        NOT NULL,
    fact_value TEXT        NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, fact_key)
);

CREATE TABLE IF NOT EXISTS tasks (
    id         BIGSERIAL PRIMARY KEY,
    user_id    BIGINT      NOT NULL,
    chat_id    BIGINT      NOT NULL,
    text       TEXT        NOT NULL,
    remind_at  TIMESTAMPTZ NOT NULL,
    status     TEXT        NOT NULL DEFAULT 'pending',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_tasks_user_status ON tasks (user_id, status);
CREATE INDEX IF NOT EXISTS idx_tasks_status_remind ON tasks (status, remind_at);

CREATE TABLE IF NOT EXISTS daily_usage (
    user_id BIGINT NOT NULL,
    day     DATE   NOT NULL,
    count   INT    NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, day)
);
"""


def _prepare_dsn(url: str) -> str:
    """Убирает sslmode/channel_binding из DSN: SSL задаётся явно, а asyncpg
    не понимает channel_binding и трактует его как параметр сервера."""
    parts = urlsplit(url)
    query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in {"sslmode", "channel_binding"}
    ]
    return urlunsplit(parts._replace(query=urlencode(query)))


async def init_db() -> None:
    """Создаёт пул (с ретраями на пробуждение Neon), таблицы и чистит старые записи."""
    global _pool
    if _pool is not None:
        return

    settings = get_settings()
    dsn = _prepare_dsn(settings.database_url)
    ssl_ctx = ssl.create_default_context()

    attempts = 5
    for attempt in range(1, attempts + 1):
        try:
            _pool = await asyncpg.create_pool(
                dsn=dsn,
                ssl=ssl_ctx,
                min_size=1,
                max_size=5,
                max_inactive_connection_lifetime=30,
                timeout=30,
                command_timeout=30,
            )
            break
        except (OSError, TimeoutError, asyncpg.PostgresError, asyncpg.InterfaceError) as exc:
            if attempt == attempts:
                logger.error("Не удалось подключиться к БД: %s", exc)
                raise
            delay = 2 * attempt
            logger.warning(
                "БД недоступна (%s), попытка %d/%d, повтор через %d с",
                exc, attempt, attempts, delay,
            )
            await asyncio.sleep(delay)

    await _run("execute", SCHEMA_SQL)

    try:
        removed = await cleanup_old_usage()
        if removed:
            logger.info("Очищено старых записей daily_usage: %d", removed)
    except Exception:
        logger.exception("Не удалось очистить daily_usage")

    logger.info("База данных готова")


async def close_db() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


async def _run(method: str, query: str, *args: Any) -> Any:
    """Выполняет запрос с одним повтором при обрыве соединения."""
    if _pool is None:
        raise RuntimeError("База данных не инициализирована: вызовите init_db()")

    for attempt in (1, 2):
        try:
            async with _pool.acquire() as conn:
                return await getattr(conn, method)(query, *args)
        except _RETRYABLE as exc:
            if attempt == 2:
                raise
            logger.warning("Соединение с БД потеряно (%s), повторяю запрос", exc)
            await asyncio.sleep(1)


# ---------------------------------------------------------------- пользователи

async def get_user_model(user_id: int) -> str | None:
    """Выбранная пользователем модель или None, если выбор ещё не сделан."""
    value = await _run(
        "fetchval",
        "SELECT selected_model FROM users WHERE user_id = $1",
        user_id,
    )
    return str(value) if value else None


async def set_user_model(user_id: int, model: str) -> None:
    await _run(
        "execute",
        """
        INSERT INTO users (user_id, selected_model)
        VALUES ($1, $2)
        ON CONFLICT (user_id)
        DO UPDATE SET selected_model = EXCLUDED.selected_model, updated_at = now()
        """,
        user_id,
        model,
    )


# ---------------------------------------------------------------- лимиты

async def cleanup_old_usage(days: int = 30) -> int:
    """Удаляет строки daily_usage старше `days` дней. Возвращает число удалённых."""
    status: str = await _run(
        "execute",
        "DELETE FROM daily_usage WHERE day < (now() AT TIME ZONE 'UTC')::date - $1::int",
        days,
    )
    return int(status.split()[-1])


async def check_and_increment_limit(user_id: int, limit: int) -> bool:
    """Атомарно увеличивает дневной счётчик (UTC).
    True — запрос разрешён, False — лимит исчерпан."""
    row = await _run(
        "fetchrow",
        """
        INSERT INTO daily_usage (user_id, day, count)
        VALUES ($1, (now() AT TIME ZONE 'UTC')::date, 1)
        ON CONFLICT (user_id, day)
        DO UPDATE SET count = daily_usage.count + 1
        WHERE daily_usage.count < $2
        RETURNING count
        """,
        user_id,
        limit,
    )
    return row is not None


async def get_daily_usage(user_id: int) -> int:
    value = await _run(
        "fetchval",
        "SELECT count FROM daily_usage "
        "WHERE user_id = $1 AND day = (now() AT TIME ZONE 'UTC')::date",
        user_id,
    )
    return int(value or 0)


# -------------------------------------------------------------- сообщения

async def add_message(user_id: int, role: str, content: str) -> None:
    await _run(
        "execute",
        "INSERT INTO messages (user_id, role, content) VALUES ($1, $2, $3)",
        user_id,
        role,
        content,
    )
    if role == "assistant":
        await _run(
            "execute",
            """
            DELETE FROM messages
            WHERE user_id = $1
              AND id NOT IN (
                  SELECT id FROM messages WHERE user_id = $1
                  ORDER BY id DESC LIMIT $2
              )
            """,
            user_id,
            MESSAGES_KEEP,
        )


async def get_recent_messages(user_id: int, limit: int = HISTORY_LIMIT) -> list[dict[str, str]]:
    """Последние сообщения в хронологическом порядке (старые → новые)."""
    rows = await _run(
        "fetch",
        """
        SELECT role, content FROM (
            SELECT id, role, content FROM messages
            WHERE user_id = $1
            ORDER BY id DESC
            LIMIT $2
        ) AS recent
        ORDER BY id ASC
        """,
        user_id,
        limit,
    )
    return [{"role": r["role"], "content": r["content"]} for r in rows]


async def clear_messages(user_id: int) -> int:
    """Удаляет историю диалога. Возвращает число удалённых сообщений."""
    status: str = await _run("execute", "DELETE FROM messages WHERE user_id = $1", user_id)
    return int(status.split()[-1])


# ------------------------------------------------------------------ факты

async def save_fact(user_id: int, key: str, value: str) -> None:
    await _run(
        "execute",
        """
        INSERT INTO user_facts (user_id, fact_key, fact_value)
        VALUES ($1, $2, $3)
        ON CONFLICT (user_id, fact_key)
        DO UPDATE SET fact_value = EXCLUDED.fact_value, updated_at = now()
        """,
        user_id,
        key,
        value,
    )


async def get_facts(user_id: int) -> dict[str, str]:
    rows = await _run(
        "fetch",
        "SELECT fact_key, fact_value FROM user_facts WHERE user_id = $1 ORDER BY fact_key",
        user_id,
    )
    return {r["fact_key"]: r["fact_value"] for r in rows}


async def delete_fact(user_id: int, key: str) -> bool:
    status: str = await _run(
        "execute",
        "DELETE FROM user_facts WHERE user_id = $1 AND fact_key = $2",
        user_id,
        key,
    )
    return status.endswith(" 1")


# ----------------------------------------------------------------- задачи

async def create_task(user_id: int, chat_id: int, text: str, remind_at: datetime) -> int:
    """remind_at — aware datetime. Возвращает id задачи."""
    task_id = await _run(
        "fetchval",
        "INSERT INTO tasks (user_id, chat_id, text, remind_at) "
        "VALUES ($1, $2, $3, $4) RETURNING id",
        user_id,
        chat_id,
        text,
        remind_at,
    )
    return int(task_id)


async def get_pending_tasks(user_id: int) -> list[dict[str, Any]]:
    rows = await _run(
        "fetch",
        "SELECT id, user_id, chat_id, text, remind_at FROM tasks "
        "WHERE user_id = $1 AND status = 'pending' ORDER BY remind_at ASC",
        user_id,
    )
    return [dict(r) for r in rows]


async def get_all_pending_tasks() -> list[dict[str, Any]]:
    """Все активные задачи всех пользователей — для восстановления планировщика."""
    rows = await _run(
        "fetch",
        "SELECT id, user_id, chat_id, text, remind_at FROM tasks "
        "WHERE status = 'pending' ORDER BY remind_at ASC",
    )
    return [dict(r) for r in rows]


async def count_pending_tasks(user_id: int) -> int:
    value = await _run(
        "fetchval",
        "SELECT count(*) FROM tasks WHERE user_id = $1 AND status = 'pending'",
        user_id,
    )
    return int(value or 0)


async def complete_task(task_id: int, user_id: int) -> bool:
    """Помечает задачу пользователя выполненной. False — не найдена/уже закрыта."""
    status: str = await _run(
        "execute",
        "UPDATE tasks SET status = 'done' "
        "WHERE id = $1 AND user_id = $2 AND status = 'pending'",
        task_id,
        user_id,
    )
    return status.endswith(" 1")


async def mark_task_done(task_id: int) -> bool:
    """Закрывает задачу без проверки владельца (вызывается планировщиком после отправки)."""
    status: str = await _run(
        "execute",
        "UPDATE tasks SET status = 'done' WHERE id = $1 AND status = 'pending'",
        task_id,
    )
    return status.endswith(" 1")