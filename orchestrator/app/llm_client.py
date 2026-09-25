"""Client for the OpenAI-compatible llama.cpp server."""

from typing import Protocol

import httpx


class LLMClientProtocol(Protocol):
    """Minimal interface used by code that needs text completion."""

    async def complete(self, message: str, system_message: str | None = None) -> str:
        """Return the LLM's reply to a user message and optional system prompt."""


class LlamaCppClient:
    """Call llama.cpp's OpenAI-compatible chat-completions endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        request_timeout_seconds: float,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._request_timeout_seconds = request_timeout_seconds

    async def complete(self, message: str, system_message: str | None = None) -> str:
        """Send a user message and optional system prompt to llama.cpp."""
        messages: list[dict[str, str]] = []
        if system_message is not None:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": message})
        async with httpx.AsyncClient(
            base_url=self._base_url,
            headers=self._headers,
            timeout=self._request_timeout_seconds,
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={"messages": messages},
            )
        response.raise_for_status()
        return _reply_from_response(response.json())


def _reply_from_response(response_data: object) -> str:
    """Extract the text content from an OpenAI-compatible response body."""
    if not isinstance(response_data, dict):
        raise ValueError("LLM response must be a JSON object")

    choices = response_data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("LLM response did not include a completion choice")

    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        raise ValueError("LLM response choice must be a JSON object")

    message = first_choice.get("message")
    if not isinstance(message, dict):
        raise ValueError("LLM response did not include a message")

    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("LLM response message did not include text content")
    return content
