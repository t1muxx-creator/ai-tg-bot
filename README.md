# Telegram AI Assistant

A modular Telegram bot with long-term memory, reminders and multimodal input
(photos, documents, voice messages, video notes). Built with aiogram 3,
OpenRouter free models and PostgreSQL.

## Features

- **Long-term memory**: the model stores facts about the user via tool calling
  and uses them in later conversations
- **Reminders** in natural language ("remind me in 30 minutes"), stored in
  PostgreSQL and restored after a restart
- **Multimodal input**: photos (vision models), PDF / DOCX / text files,
  voice messages and video notes (Groq Whisper)
- **Model picker** (`/model`) with automatic fallback when a model is unavailable
- Daily usage limit and flood protection
- Polling for local development, webhook + `/health` for cloud hosting
- Attachments are processed in memory only, nothing is written to disk

## Tech stack

Python 3.11+ (developed on 3.14), aiogram 3, OpenAI SDK (OpenRouter),
asyncpg (Neon PostgreSQL), APScheduler, aiohttp.

## Project structure

```
main.py                  # entry point: polling or webhook
bot/
  config.py              # .env loading, model list
  database/db.py         # PostgreSQL: messages, facts, tasks, limits
  handlers/user.py       # commands and message handling
  services/ai.py         # OpenRouter requests, tool-call loop, fallbacks
  services/tools.py      # tool schemas and implementations
  services/scheduler.py  # reminders (APScheduler)
```

## Quick start

```bash
git clone https://github.com/<your-name>/<repo>.git
cd <repo>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then fill in your keys
python main.py
```

## Configuration

| Variable | Required | Description |
|---|---|---|
| `BOT_TOKEN` | yes | Token from @BotFather |
| `OPENROUTER_API_KEY` | yes | OpenRouter API key |
| `DATABASE_URL` | yes | PostgreSQL connection string (Neon) |
| `OPENROUTER_MODEL` | no | Default model, `openrouter/free` by default |
| `GROQ_API_KEY` | no | Enables voice messages and video notes |
| `WEBHOOK_URL` | no | Public HTTPS URL; empty means polling |
| `PORT` | no | HTTP port in webhook mode, default 8080 |
| `DAILY_LIMIT` | no | Messages per user per day, default 50 |

## Deployment (Render + Neon)

1. Create a free Neon project and copy the connection string.
2. Create a Render Web Service from this repository, start command `python main.py`.
3. Set the environment variables, with `WEBHOOK_URL=https://<service>.onrender.com`.
4. Set the health check path to `/health`.

## Commands

`/start`, `/model`, `/memory`, `/tasks`, `/stats`, `/reset`

## Limitations

- Free OpenRouter models are rate-limited and their IDs change over time:
  edit `MODEL_OPTIONS` in `bot/config.py`
- Video notes are handled via audio transcription plus one preview frame
- Render's free tier sleeps after inactivity: ping `/health` with an uptime
  monitor so reminders fire on time
- Reminder times are stored in UTC; the model converts using the user's
  saved timezone

## License

MIT
