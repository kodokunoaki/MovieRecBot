"""The production client asks llama.cpp for bounded JSON completions."""

import asyncio
import json
from functools import partial

import httpx
import pytest
from tests.service_imports import activate_service_app

activate_service_app("orchestrator")

from app.core.config import settings  # noqa: E402
from app.llm_client import LlamaCppClient  # noqa: E402
from app.core.recommender import Recommender  # noqa: E402
from shared.app.schemas import MovieCandidate  # noqa: E402


def test_completion_sends_json_mode_and_the_configured_token_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "llm_temperature", 0.35)
    schema = {"type": "object", "properties": {"name": {"type": "string"}}}

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["response_format"] == {"type": "json_object", "schema": schema}
        assert body["max_tokens"] == 128
        assert body["temperature"] == 0.35
        assert body["messages"][-1] == {"role": "user", "content": "Запрос"}
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    monkeypatch.setattr(
        "app.llm_client.httpx.AsyncClient",
        partial(httpx.AsyncClient, transport=httpx.MockTransport(handle)),
    )
    client = LlamaCppClient("http://test", "placeholder", 5, max_tokens=128)
    assert (
        asyncio.run(client.complete("Запрос", "Return JSON", response_schema=schema))
        == "{}"
    )


def test_generated_format_error_uses_the_existing_corrective_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = iter(
        [
            httpx.Response(
                500,
                json={
                    "error": {
                        "message": "The model produced output that does not match the expected peg-native format"
                    }
                },
            ),
            httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "recommendations": [
                                            {
                                                "index": 1,
                                                "evidence": "An old house",
                                                "reason": "Старый дом переходит к семье.",
                                            }
                                        ]
                                    }
                                )
                            }
                        }
                    ]
                },
            ),
            httpx.Response(500, json={"error": {"message": "backend unavailable"}}),
        ]
    )
    monkeypatch.setattr(
        "app.llm_client.httpx.AsyncClient",
        partial(
            httpx.AsyncClient, transport=httpx.MockTransport(lambda _: next(responses))
        ),
    )
    llm = LlamaCppClient("http://test", "placeholder", 5)
    movie = MovieCandidate(
        tmdb_id=25,
        title="Home",
        year=None,
        overview="An old house is inherited by a family.",
    )
    selection = asyncio.run(Recommender(llm).recommend("Про семью", [movie]))
    assert [item.tmdb_id for item in selection.recommendations] == [25]
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(llm.complete("Запрос", response_schema={"type": "object"}))
