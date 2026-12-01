# Telegram bot

Send `/start`, then a text request such as `Хочу комедию до полутора часов`.
The bot sends ordinary messages to `POST /chat` and formats replies as escaped
Telegram HTML. Cards show the known catalog runtime and rating below the title.
A message over the length limit prompts the viewer to shorten it. When the
viewer sends messages too quickly, the bot reports how many seconds to wait.
A clarification appears as a single question. Tapping 👍 or 👎 sends the card's
movie ID, title and the reacting user's ID to `POST /feedback`. A toast
confirms the reaction.

## Run

Follow the [project setup](../README.md) to start the backend. The bot uses
long polling and needs a valid `TELEGRAM_BOT_TOKEN`. Use one polling process
per token. With the backend in Docker, start local polling from the repository root.

```bash
PYTHONPATH=bot:. ORCHESTRATOR_URL=http://127.0.0.1:8000 \
  uv run --env-file .env python -m app.main
```
