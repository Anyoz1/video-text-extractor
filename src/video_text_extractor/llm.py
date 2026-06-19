from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx

from .utils import VideoTextExtractorError


class LLMContextLengthError(VideoTextExtractorError):
    """The server rejected a request because it exceeded model context."""


@dataclass(frozen=True, slots=True)
class LLMJSONResponse:
    data: dict[str, Any] | None
    cleaned_response: str
    raw_response: str = ""


def clean_model_response(content: str) -> str:
    if "</think>" in content:
        content = content.rsplit("</think>", maxsplit=1)[1]
    elif "Thinking Process:" in content:
        content = content.split("Thinking Process:", maxsplit=1)[1]
    return content.strip()


def find_first_json_object(content: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for index, character in enumerate(content):
        if character != "{":
            continue
        try:
            value, _end = decoder.raw_decode(content[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 3)


class FarabiChatClient:
    def __init__(self, base_url: str, api_key: str, timeout: float = 600.0) -> None:
        base = base_url.rstrip("/")
        self._url = f"{base}/chat/completions"
        self._models_url = f"{base}/models"
        self._api_key = api_key
        self._timeout = timeout

    def complete_json(
        self,
        *,
        model: str,
        system_prompt: str,
        user_payload: dict[str, Any],
        max_tokens: int,
        max_input_tokens: int,
    ) -> LLMJSONResponse:
        user_content = json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))
        estimated_input = estimate_tokens(system_prompt + user_content)
        if estimated_input > max_input_tokens:
            raise LLMContextLengthError(
                f"Estimated LLM input is {estimated_input} tokens; limit is {max_input_tokens}."
            )
        request_payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": user_content,
                },
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        try:
            response = httpx.post(
                self._url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json=request_payload,
                timeout=self._timeout,
            )
            response.raise_for_status()
            payload = response.json()
            content = payload["choices"][0]["message"]["content"]
        except httpx.HTTPStatusError as exc:
            status = f"{exc.response.status_code} {exc.response.reason_phrase}"
            body = exc.response.text.replace(self._api_key, "[REDACTED]")
            message = f"Farabi chat completion failed: {status}\nResponse body:\n{body}"
            context_markers = ("context length", "maximum input length", "input_tokens")
            if any(marker in body.lower() for marker in context_markers):
                raise LLMContextLengthError(message) from exc
            raise VideoTextExtractorError(message) from exc
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise VideoTextExtractorError(f"Farabi chat completion failed: {exc}") from exc
        if not isinstance(content, str):
            raise VideoTextExtractorError("Farabi chat completion returned non-text content.")
        cleaned = clean_model_response(content)
        return LLMJSONResponse(find_first_json_object(cleaned), cleaned, content)

    def check_models(self) -> int:
        try:
            response = httpx.get(
                self._models_url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=self._timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPStatusError as exc:
            status = f"{exc.response.status_code} {exc.response.reason_phrase}"
            body = exc.response.text.replace(self._api_key, "[REDACTED]")
            raise VideoTextExtractorError(
                f"Farabi models check failed: {status}\nResponse body:\n{body}"
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise VideoTextExtractorError(f"Farabi models check failed: {exc}") from exc
        models = payload.get("data", []) if isinstance(payload, dict) else []
        return len(models) if isinstance(models, list) else 0
