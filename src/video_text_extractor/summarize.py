from __future__ import annotations

from pathlib import Path
from typing import Any

from .llm import FarabiChatClient
from .normalize import build_timeline_chunks
from .schema import MergedResult, NormalizedResult, SummaryResult
from .utils import write_json

_SYSTEM_PROMPT = """You create evidence-based fraud-prevention summaries from ASR/OCR text. Return only valid JSON. Do not include thinking, reasoning, markdown, or explanations. Base every statement only on supplied evidence. Do not invent a scam type. If evidence is weak, use the exact phrase "insufficient evidence". Preserve important Russian and Kazakh phrases. Return keys short_summary, detailed_summary, languages_detected, possible_scam_type, key_claims, entities, risk_signals, evidence_timeline. entities must contain phones, urls, telegram, banks, amounts, names. evidence_timeline items must contain start, end, source, text, why_important."""

_ENTITY_KEYS = ("phones", "urls", "telegram", "banks", "amounts", "names")


def _string_list(value: Any) -> list[str]:
    return [str(item) for item in value] if isinstance(value, list) else []


def _fallback_summary(video_id: str) -> SummaryResult:
    return {
        "video_id": video_id,
        "short_summary": "insufficient evidence",
        "detailed_summary": "insufficient evidence",
        "languages_detected": [],
        "possible_scam_type": "insufficient evidence",
        "key_claims": [],
        "entities": {key: [] for key in _ENTITY_KEYS},
        "risk_signals": [],
        "evidence_timeline": [],
    }


def failed_summary(video_id: str, warning: str) -> SummaryResult:
    result = _fallback_summary(video_id)
    result["status"] = "failed_llm"
    result["warnings"] = [warning]
    result["short_summary"] = ""
    return result


def _coerce_summary(video_id: str, value: dict[str, Any] | None) -> SummaryResult:
    fallback = _fallback_summary(video_id)
    if value is None:
        return fallback
    entities_value = value.get("entities")
    entities = entities_value if isinstance(entities_value, dict) else {}
    evidence = value.get("evidence_timeline")
    evidence_timeline: list[dict[str, object]] = []
    if isinstance(evidence, list):
        for item in evidence:
            if not isinstance(item, dict):
                continue
            try:
                start = float(item.get("start", 0.0))
                end = float(item.get("end", start))
            except (TypeError, ValueError):
                continue
            source = str(item.get("source", ""))
            if source not in {"audio", "ocr"}:
                continue
            evidence_timeline.append(
                {
                    "start": start,
                    "end": end,
                    "source": source,
                    "text": str(item.get("text", "")),
                    "why_important": str(item.get("why_important", "")),
                }
            )
    return {
        "video_id": video_id,
        "short_summary": str(value.get("short_summary") or "insufficient evidence"),
        "detailed_summary": str(value.get("detailed_summary") or "insufficient evidence"),
        "languages_detected": _string_list(value.get("languages_detected")),
        "possible_scam_type": str(
            value.get("possible_scam_type") or "insufficient evidence"
        ),
        "key_claims": _string_list(value.get("key_claims")),
        "entities": {key: _string_list(entities.get(key)) for key in _ENTITY_KEYS},
        "risk_signals": _string_list(value.get("risk_signals")),
        "evidence_timeline": evidence_timeline,
    }


def summarize_video(
    merged: MergedResult,
    normalized: NormalizedResult | None,
    base_url: str,
    api_key: str,
    model: str,
    fast_model: str,
    max_tokens: int,
    max_input_tokens: int = 4500,
) -> SummaryResult:
    client = FarabiChatClient(base_url, api_key)
    chunks = build_timeline_chunks(merged)
    is_chunked = len(chunks) > 1
    source_text: dict[str, Any] = normalized if normalized is not None else merged

    if not is_chunked:
        response = client.complete_json(
            model=model,
            system_prompt=_SYSTEM_PROMPT,
            user_payload={
                "task": "Create the final summary JSON from this video evidence.",
                "video_id": merged["video_id"],
                "text_source": "normalized" if normalized else "merged",
                "text": source_text,
                "timeline": merged["timeline"],
            },
            max_tokens=max_tokens,
            max_input_tokens=max_input_tokens,
        )
        if response.data is None:
            return failed_summary(
                merged["video_id"],
                f"No valid JSON in LLM response: {response.cleaned_response}",
            )
        return _coerce_summary(merged["video_id"], response.data)

    normalized_chunks = normalized.get("chunks", []) if normalized else []
    chunk_summaries: list[SummaryResult] = []
    for index, chunk in enumerate(chunks):
        normalized_chunk = (
            normalized_chunks[index] if index < len(normalized_chunks) else None
        )
        if normalized_chunk is None and normalized is not None:
            normalized_chunk = normalized
        response = client.complete_json(
            model=fast_model,
            system_prompt=_SYSTEM_PROMPT,
            user_payload={
                "task": "Summarize only this time chunk as JSON for a later final summary.",
                "video_id": merged["video_id"],
                "chunk": {"start": chunk["start"], "end": chunk["end"]},
                "normalized_text": normalized_chunk,
                "timeline": chunk["timeline"],
            },
            max_tokens=max_tokens,
            max_input_tokens=max_input_tokens,
        )
        chunk_summaries.append(_coerce_summary(merged["video_id"], response.data))

    final_response = client.complete_json(
        model=model,
        system_prompt=_SYSTEM_PROMPT,
        user_payload={
            "task": "Combine these chunk summaries into one final summary JSON. Use no facts outside them.",
            "video_id": merged["video_id"],
            "chunk_summaries": chunk_summaries,
        },
        max_tokens=max_tokens,
        max_input_tokens=max_input_tokens,
    )
    if final_response.data is None:
        return failed_summary(
            merged["video_id"],
            f"No valid JSON in LLM response: {final_response.cleaned_response}",
        )
    return _coerce_summary(merged["video_id"], final_response.data)


def save_summary(path: Path, result: SummaryResult) -> None:
    write_json(path, result)
