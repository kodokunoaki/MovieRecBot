# How MovieRec recommends films in Telegram

“Хочу фильм жанра научной фантастики, про космос.” A user asks for science fiction set in space, then adds “А покороче, максимум 100 минут?” MovieRec keeps the topic, applies the new runtime limit and searches the local catalog for another film. Each card includes a short plot description and buttons to rate the recommendation with 👍 or 👎.

![Telegram chat showing Space Oddity (94 min) and Conquest of Space (81 min) after the user asks for science fiction under a 100-minute limit.](../screenshots/dialog-showcase.png)

## From request to movie card

![E5 embeds TMDB movie descriptions for the Qdrant index. During a chat, MovieRec uses session history to interpret the request, searches the index and returns movie cards or a clarifying question.](movie-rec-flow.svg)

[Editable recommendation flow](movie-rec-flow.excalidraw)

1. **Index the catalog.** The importer selects up to 50,000 popular, released films with an overview from the TMDB snapshot. It combines each film’s title, genres, overview and keywords into one document. Once these documents are indexed in Qdrant, the bot can search them from the first message.
2. **Interpret the request in context.** The bot sends the message to `POST /chat`. The orchestrator checks message length and rate limits before calling Qwen. For a follow-up such as “А покороче?”, Qwen also receives recent turns on the current topic from Redis. Pydantic validates the extracted search criteria. If validation still fails after one retry, the bot asks for clarification.
3. **Match the plot and enforce the limits.** For “про космос”, the retriever looks for descriptions with a similar meaning. For “максимум 100 минут”, Qdrant filters by runtime and excludes films already shown. When the search runs out of matches, the user chooses which constraint to change.
4. **Build the card from the catalog.** For a Russian plot request, Qwen selects a candidate and quotes the overview that supports its choice. When catalog filters cover the whole request, the orchestrator takes the top-ranked films directly. OPUS-MT translates an English plot sentence into Russian. The year, runtime and rating come from the film’s record. A tap on 👍 or 👎 sends the reaction to `POST /feedback` for use in later follow-ups.

## MovieRec services

![The Telegram bot calls the orchestrator, which uses llama.cpp, Qdrant and Redis. The importer writes the TMDB catalog to Qdrant.](services.svg)

Arrows point from the component that initiates each call. The bot polls the Telegram Bot API for updates and calls the orchestrator’s `POST /chat` and `POST /feedback` endpoints. The importer and orchestrator each run the same E5 embedding model in their own process. [Editable service diagram](services.excalidraw)

## Technology stack

- **Python 3.12+ and uv** run the services with one dependency lockfile.
- **aiogram and HTTPX** handle Telegram messages and button taps and send HTTP requests to the orchestrator.
- **FastAPI and Pydantic** expose the chat and feedback endpoints, define shared message schemas and validate extracted criteria.
- **Qwen2.5-3B-Instruct and llama.cpp** interpret requests and select films by plot locally. The Q4_K_M model runs with partial GPU offload.
- **FastEmbed and multilingual-e5-small** encode queries and movie descriptions as 384-dimensional vectors.
- **Qdrant** combines vector similarity search with catalog filters.
- **OPUS-MT and CTranslate2** translate plot sentences into Russian on the CPU.
- **Redis** stores conversation history, reactions, IDs of films already shown and per-user request counts.
- **Docker Compose** runs the bot, API, model server and data stores together.
- **pytest and GitHub Actions** test recommendation and chat behavior and run unit tests and linters on repository changes.

## How MovieRec uses language models

- **Embeddings and indexing.** FastEmbed runs E5 on each movie document. The importer writes its vector and metadata to the Qdrant `movies` collection under the movie ID. At query time the same model encodes the search text. Qdrant ranks eligible films by cosine similarity. [Catalog import](../../ingestion/app/embed_and_upsert.py) · [Collection and search](../../shared/app/qdrant_store.py)
- **Few-shot prompting.** The intent prompt pairs user messages with the expected JSON. For example, “комедию до полутора часов” sets the genre to `Comedy` and `max_runtime` to 90. “Хороший фильм” leaves the minimum rating unset. Film selection and synopsis shortening have their own prompts. [Prompt templates](../../shared/app/prompts)
- **Structured output.** The orchestrator sends a JSON Schema to llama.cpp, then validates the response against the Pydantic `Intent` model. A validation error triggers one retry with a corrective instruction. If that fails, the user gets a clarifying question. [Model client](../../orchestrator/app/llm_client.py) · [Intent extraction](../../orchestrator/app/core/intent_extractor.py)
- **Conversation context.** For “Ещё что-нибудь похожее”, the orchestrator includes turns from the current topic and recent reactions. A like can influence the mood of the next recommendations. [Context selection](../../orchestrator/app/core/intent_extractor.py)
- **Query rewriting.** For a plot request, Qwen writes a short search phrase in English, the language of the catalog. The retriever searches with both the original message and this phrase, merges the rankings and prioritizes films matching several plot details. [Retrieval](../../orchestrator/app/core/retriever.py)
- **Retrieval-augmented generation (RAG).** Qwen receives a numbered list of films from Qdrant and returns a candidate number and a quote. The orchestrator checks that the quote occurs in that film’s overview. An empty selection prompts the bot to ask which part of the request matters most. [Selection and evidence checks](../../orchestrator/app/core/recommender.py)
- **Evaluation.** Automated checks compare the constraints and card facts with the catalog on a fixed set of conversations. A person then compares two versions blind, voting separately on film selection and Russian wording. The separate votes show when descriptions improve even if the film choices remain similar. [Evaluation method](../../tests/eval/README.md)

## Limitations and next steps

| Current limitation | Next step |
| --- | --- |
| The catalog uses the July 15, 2026 snapshot. Selecting by popularity narrows coverage of lesser-known films. The snapshot and derived data stay local for personal, non-commercial use. | Compare coverage of niche requests across two snapshots and version the index. Review the data terms before a public launch. |
| In the 30-message evaluation, the candidate version’s 95th-percentile response time was 19 seconds. The reference machine has an NVIDIA GPU, 16 GB of RAM and 2 GB of VRAM. | Measure intent extraction, retrieval and description generation separately, then test whether caching translated sentences reduces latency. |
| By default, sessions expire after 24 hours of inactivity. The orchestrator uses up to five recent turns and ten reactions. | Let returning users opt in to saving preferences and delete them later. |
| The 30 messages cover only a few typical conversations. They give limited evidence about recommendation quality across users. | Run blind comparisons with more participants, rarer plot requests and longer follow-up conversations. |

[Architecture and data source](../../ARCHITECTURE.md) · [Local setup](../../README.md)
