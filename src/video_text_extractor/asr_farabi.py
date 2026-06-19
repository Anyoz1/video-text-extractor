from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from .schema import ASRResult, ASRSegment
from .utils import VideoTextExtractorError
from .video import get_duration


class FarabiSpeechRecognizer:
    """OpenAI-compatible audio transcription client for Farabi."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 600.0,
    ) -> None:
        self._url = f"{base_url.rstrip('/')}/audio/transcriptions"
        self._api_key = api_key
        self._model = model
        self._timeout = timeout

    def _request(
        self, audio_path: Path, language: str | None, response_format: str
    ) -> httpx.Response:
        data = {"model": self._model, "response_format": response_format}
        if language is not None:
            data["language"] = language
        headers = {"Authorization": f"Bearer {self._api_key}"}
        with audio_path.open("rb") as audio:
            return httpx.post(
                self._url,
                headers=headers,
                data=data,
                files={"file": (audio_path.name, audio, "audio/wav")},
                timeout=self._timeout,
            )

    def transcribe(
        self, audio_path: Path, video_id: str, language: str | None
    ) -> ASRResult:
        print(f"Running Farabi ASR model: {self._model}", flush=True)
        try:
            response = self._request(audio_path, language, "verbose_json")
            if response.status_code in {400, 415, 422}:
                response = self._request(audio_path, language, "json")
            response.raise_for_status()
            payload: Any = response.json()
        except (httpx.HTTPError, OSError, ValueError) as exc:
            raise VideoTextExtractorError(
                f"Farabi ASR request failed for {audio_path}: {exc}"
            ) from exc

        if not isinstance(payload, dict):
            raise VideoTextExtractorError("Farabi ASR returned a non-object JSON response.")

        text = str(payload.get("text") or "").strip()
        segments: list[ASRSegment] = []
        raw_segments = payload.get("segments")
        if isinstance(raw_segments, list):
            for raw in raw_segments:
                if not isinstance(raw, dict):
                    continue
                segment_text = str(raw.get("text") or "").strip()
                if not segment_text:
                    continue
                try:
                    start = round(float(raw.get("start", 0.0)), 3)
                    end = round(float(raw.get("end", start)), 3)
                except (TypeError, ValueError):
                    continue
                segments.append({"start": start, "end": end, "text": segment_text})

        if not segments and text:
            segments = [
                {
                    "start": 0.0,
                    "end": get_duration(audio_path),
                    "text": text,
                }
            ]
        if not text:
            text = " ".join(segment["text"] for segment in segments)

        response_language = payload.get("language")
        return {
            "video_id": video_id,
            "language": str(response_language) if response_language else language,
            "segments": segments,
            "full_text": text,
        }
