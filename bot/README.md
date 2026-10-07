# Telegram bot

The bot uses aiogram long polling. Non-command text goes to the orchestrator's
`POST /chat`; replies render as escaped HTML with an intro and numbered movie
cards. Connection failures receive a friendly retry message.

Each card gets a row of titled 👍/👎 buttons. The short callback payload is
`fb:<tmdb_id>:like` or `fb:<tmdb_id>:dislike`; the title comes from the original
button label, so no additional bot-side cache or title data in the callback is
needed. The handler sends the callback user's ID and validated reaction to
`POST /feedback`, then answers with a Russian confirmation toast. It does not
edit the original message or keyboard. Malformed or inaccessible callbacks and
HTTP failures receive a short error toast.

Feedback lasts only for the Redis session and supplies soft stylistic context
for relevant follow-ups. Previously shown movies are already excluded through
seen-movie tracking, independently of feedback.

Set `TELEGRAM_BOT_TOKEN`, `ORCHESTRATOR_URL` (default
`http://orchestrator:8000`), and `ORCHESTRATOR_REQUEST_TIMEOUT_SECONDS` (default
120) as documented in root `.env.example` and `compose.yml`. Run locally from
`bot/` using `uv run python -m app.main`, or start the Compose bot service.
Offline handler, keyboard, formatting, and HTTP contract tests live in
`tests/unit/bot/`. The integration dispatcher uses synthetic Telegram updates
with a recording session and the live orchestrator; a human Telegram tap is
still needed to verify actual UI toast rendering.
