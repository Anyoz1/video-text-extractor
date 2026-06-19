from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from .schema import ASRResult, ASRSegment
from .utils import VideoTextExtractorError, write_json


class ASRRecognizer(Protocol):
    def transcribe(
        self, audio_path: Path, video_id: str, language: str | None
    ) -> ASRResult: ...


class SpeechRecognizer:
    def __init__(self, model_name: str, device: str) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise VideoTextExtractorError(
                "faster-whisper is unavailable. Run 'uv sync' to install dependencies."
            ) from exc
        print(
            f"Loading faster-whisper model: {model_name}, device={device}",
            flush=True,
        )
        try:
            self._model: Any = WhisperModel(
                model_name, device=device, compute_type="auto"
            )
        except Exception as exc:
            raise VideoTextExtractorError(
                f"Could not load ASR model '{model_name}' on device '{device}': {exc}"
            ) from exc

    def transcribe(
        self, audio_path: Path, video_id: str, language: str | None
    ) -> ASRResult:
        try:
            raw_segments, info = self._model.transcribe(
                str(audio_path), language=language, vad_filter=True
            )
            segments: list[ASRSegment] = []
            for segment in raw_segments:
                text = segment.text.strip()
                if text:
                    segments.append(
                        {
                            "start": round(float(segment.start), 3),
                            "end": round(float(segment.end), 3),
                            "text": text,
                        }
                    )
        except Exception as exc:
            raise VideoTextExtractorError(
                f"Speech recognition failed for {audio_path}: {exc}"
            ) from exc

        return {
            "video_id": video_id,
            "language": getattr(info, "language", language),
            "segments": segments,
            "full_text": " ".join(item["text"] for item in segments),
        }


def save_asr_result(path: Path, result: ASRResult) -> None:
    write_json(path, result)
