from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from .utils import VideoTextExtractorError


@dataclass(frozen=True, slots=True)
class GeminiResponse:
    raw_response: str
    structured_mode: bool


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        timeout: float = 600.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout
        self._url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )

    def _payload(self, prompt: str, max_output_tokens: int, structured: bool) -> dict[str, Any]:
        generation_config: dict[str, Any] = {
            "temperature": 0,
            "maxOutputTokens": max_output_tokens,
        }
        if structured:
            generation_config["responseMimeType"] = "application/json"
        return {
            "contents": [
                {"role": "user", "parts": [{"text": prompt}]}
            ],
            "generationConfig": generation_config,
        }

    def _post(self, payload: dict[str, Any]) -> httpx.Response:
        try:
            return httpx.post(
                self._url,
                params={"key": self._api_key},
                json=payload,
                timeout=self._timeout,
            )
        except httpx.HTTPError as exc:
            message = str(exc).replace(self._api_key, "[REDACTED]")
            raise VideoTextExtractorError(f"Gemini request failed: {message}") from exc

    def generate_content(self, prompt: str, max_output_tokens: int) -> GeminiResponse:
        response = self._post(self._payload(prompt, max_output_tokens, True))
        structured = True
        if response.status_code in {400, 415, 422}:
            response = self._post(self._payload(prompt, max_output_tokens, False))
            structured = False
        if not response.is_success:
            body = response.text.replace(self._api_key, "[REDACTED]")
            raise VideoTextExtractorError(
                f"Gemini request failed: {response.status_code} {response.reason_phrase}\n"
                f"Response body:\n{body}"
            )
        try:
            payload = response.json()
            text = payload["candidates"][0]["content"]["parts"][0]["text"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise VideoTextExtractorError(
                "Gemini response has an unexpected format."
            ) from exc
        if not isinstance(text, str):
            raise VideoTextExtractorError("Gemini returned non-text content.")
        return GeminiResponse(text, structured)
