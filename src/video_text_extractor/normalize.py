from __future__ import annotations

from pathlib import Path
from typing import Any

from .llm import FarabiChatClient
from .schema import ASRResult, MergedResult, NormalizedResult, OCRResult
from .utils import write_json

_SYSTEM_PROMPT = """You are a text correction engine for ASR/OCR output from fraud-prevention videos. Return only valid JSON. Do not include thinking, reasoning, markdown, explanations. Do not invent facts.
Do not translate. Preserve Russian and Kazakh exactly as their original languages. Correct only obvious ASR/OCR errors using timestamp context. Never remove phone numbers, links, Telegram usernames, amounts, bank names, or fraud indicators. If uncertain, keep the raw text. Return keys normalized_audio_text, normalized_frame_text, normalized_all_text, corrections, warnings. corrections must contain objects with raw, fixed, reason."""

CHUNK_SECONDS = 300.0
LONG_TEXT_CHARS = 12_000


def _event_start(event: dict[str, Any]) -> float:
    return float(event.get("start", event.get("timestamp", 0.0)))


def build_timeline_chunks(merged: MergedResult) -> list[dict[str, Any]]:
    timeline = list(merged["timeline"])
    if not timeline:
        return [{"start": 0.0, "end": merged["duration"], "timeline": []}]
    if merged["duration"] <= CHUNK_SECONDS and len(merged["all_text"]) <= LONG_TEXT_CHARS:
        return [{"start": 0.0, "end": merged["duration"], "timeline": timeline}]
    buckets: dict[int, list[dict[str, Any]]] = {}
    for event in timeline:
        index = int(_event_start(event) // CHUNK_SECONDS)
        buckets.setdefault(index, []).append(event)
    return [
        {
            "start": index * CHUNK_SECONDS,
            "end": min((index + 1) * CHUNK_SECONDS, merged["duration"]),
            "timeline": events,
        }
        for index, events in sorted(buckets.items())
    ]


def _overlaps(start: float, end: float, chunk: dict[str, Any]) -> bool:
    return end >= float(chunk["start"]) and start < float(chunk["end"])


def _as_string(value: Any, fallback: str) -> str:
    return value if isinstance(value, str) else fallback


def _string_list(value: Any) -> list[str]:
    return [str(item) for item in value] if isinstance(value, list) else []


def _corrections(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    corrections: list[dict[str, str]] = []
    for item in value:
        if isinstance(item, dict):
            corrections.append(
                {
                    "raw": str(item.get("raw", "")),
                    "fixed": str(item.get("fixed", "")),
                    "reason": str(item.get("reason", "obvious ASR/OCR typo")),
                }
            )
    return corrections


def normalize_merged_result(
    merged: MergedResult,
    asr_result: ASRResult | None,
    ocr_result: OCRResult | None,
    raw_merged_path: Path,
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: int,
    max_input_tokens: int = 4500,
) -> NormalizedResult:
    client = FarabiChatClient(base_url, api_key)
    normalized_audio: list[str] = []
    normalized_frames: list[str] = []
    normalized_all: list[str] = []
    corrections: list[dict[str, str]] = []
    warnings: list[str] = []
    normalized_chunks: list[dict[str, object]] = []

    audio_segments = asr_result["segments"] if asr_result else []
    ocr_segments = ocr_result.get("text_segments", []) if ocr_result else []
    chunks = build_timeline_chunks(merged)
    for number, chunk in enumerate(chunks, start=1):
        chunk_audio = [
            segment
            for segment in audio_segments
            if _overlaps(segment["start"], segment["end"], chunk)
        ]
        chunk_ocr = [
            segment
            for segment in ocr_segments
            if _overlaps(segment["start"], segment["end"], chunk)
        ]
        raw_audio = " ".join(segment["text"] for segment in chunk_audio)
        raw_frames = "\n".join(segment["text"] for segment in chunk_ocr)
        raw_all = "\n".join(
            str(event.get("text", "")) for event in chunk["timeline"] if event.get("text")
        )
        response = client.complete_json(
            model=model,
            system_prompt=_SYSTEM_PROMPT,
            user_payload={
                "task": "Normalize this timestamped ASR/OCR chunk and return only JSON.",
                "video_id": merged["video_id"],
                "chunk": {"start": chunk["start"], "end": chunk["end"]},
                "audio_segments": chunk_audio,
                "ocr_text_segments": chunk_ocr,
                "merged_timeline": chunk["timeline"],
            },
            max_tokens=max_tokens,
            max_input_tokens=max_input_tokens,
        )
        if response.data is None:
            normalized_audio.append(raw_audio)
            normalized_frames.append(raw_frames)
            normalized_all.append(raw_all)
            warnings.append(
                f"Chunk {number}: no valid JSON; raw response: {response.cleaned_response}"
            )
            normalized_chunks.append(
                {
                    "start": chunk["start"],
                    "end": chunk["end"],
                    "normalized_audio_text": raw_audio,
                    "normalized_frame_text": raw_frames,
                    "normalized_all_text": raw_all,
                }
            )
            continue
        data = response.data
        chunk_audio_text = _as_string(data.get("normalized_audio_text"), raw_audio)
        chunk_frame_text = _as_string(data.get("normalized_frame_text"), raw_frames)
        chunk_all_text = _as_string(data.get("normalized_all_text"), raw_all)
        normalized_audio.append(chunk_audio_text)
        normalized_frames.append(chunk_frame_text)
        normalized_all.append(chunk_all_text)
        normalized_chunks.append(
            {
                "start": chunk["start"],
                "end": chunk["end"],
                "normalized_audio_text": chunk_audio_text,
                "normalized_frame_text": chunk_frame_text,
                "normalized_all_text": chunk_all_text,
            }
        )
        corrections.extend(_corrections(data.get("corrections")))
        warnings.extend(_string_list(data.get("warnings")))

    result_warnings = [warning for warning in warnings if warning]
    return {
        "video_id": merged["video_id"],
        "source_video": merged["source_video"],
        "raw_merged_path": str(raw_merged_path),
        "normalized_audio_text": "\n".join(text for text in normalized_audio if text),
        "normalized_frame_text": "\n".join(text for text in normalized_frames if text),
        "normalized_all_text": "\n".join(text for text in normalized_all if text),
        "corrections": corrections,
        "warnings": result_warnings,
        "notes": result_warnings,
        "chunks": normalized_chunks,
    }


def failed_normalized_result(
    merged: MergedResult, raw_merged_path: Path, warning: str
) -> NormalizedResult:
    return {
        "video_id": merged["video_id"],
        "source_video": merged["source_video"],
        "raw_merged_path": str(raw_merged_path),
        "status": "failed_llm",
        "normalized_audio_text": merged["audio_text"],
        "normalized_frame_text": merged["frame_text"],
        "normalized_all_text": merged["all_text"],
        "corrections": [],
        "warnings": [warning],
        "notes": [warning],
    }


def save_normalized_result(path: Path, result: NormalizedResult) -> None:
    write_json(path, result)
