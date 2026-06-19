from __future__ import annotations

import json
import re
from typing import Any, Literal

ExpectedType = Literal["normalize", "summary", "chunk_normalize", "chunk_summary"]

_ENTITY_KEYS = ("phones", "urls", "telegram", "banks", "amounts", "promo_codes")
_BANK_PATTERN = re.compile(
    r"\b(?:Kaspi|Halyk|Forte|Jusan|Freedom|Bereke|Home\s+Credit|ЦентрКредит|БЦК)\b",
    re.IGNORECASE,
)
_PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?7|8)[\s()\-]*\d{3}[\s()\-]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)")
_URL_PATTERN = re.compile(r"(?:https?://|www\.)[^\s<>\]\[()]+|\b[a-z0-9.-]+\.(?:kz|ru|com|net|org)(?:/[^\s<>]*)?", re.IGNORECASE)
_TELEGRAM_PATTERN = re.compile(r"(?:https?://)?t\.me/[A-Za-z0-9_]+|(?<!\w)@[A-Za-z0-9_]{5,}", re.IGNORECASE)
_AMOUNT_PATTERN = re.compile(r"(?<!\w)\d[\d\s.,]*\s?(?:₸|тенге|тг|₽|руб(?:лей|ля|ль)?|\$|USD|KZT|RUB)(?!\w)", re.IGNORECASE)
_PROMO_PATTERN = re.compile(r"(?:промокод|promo\s*code|promo|code)\s*[:#-]?\s*([A-ZА-Я0-9_-]{3,})", re.IGNORECASE)
_REASONING_MARKERS = (
    "thinking process:",
    "analyze the request",
    "determine normalization strategy",
    "evaluate the input",
    "final decision",
    "reasoning",
)


def clean_llm_text(raw_response: str) -> str:
    text = raw_response
    if "</think>" in text:
        text = text.rsplit("</think>", maxsplit=1)[1]
    elif "Thinking Process:" in text:
        text = text.split("Thinking Process:", maxsplit=1)[1]
    text = re.sub(r"```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = text.replace("```", "")
    return text.strip()


def is_reasoning_output(raw_response: str) -> bool:
    return any(marker in raw_response.casefold() for marker in _REASONING_MARKERS)


def clean_for_repair(raw_response: str) -> str:
    cleaned = clean_llm_text(raw_response)
    if is_reasoning_output(raw_response) and _first_json(cleaned) is None:
        return ""
    return cleaned


def _first_json(text: str) -> dict[str, Any] | list[Any] | None:
    try:
        value = json.loads(text)
        if isinstance(value, (dict, list)):
            return value
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for opener in ("{", "["):
        for index, character in enumerate(text):
            if character != opener:
                continue
            try:
                value, _end = decoder.raw_decode(text[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, (dict, list)):
                return value
    return None


def _unique(matches: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in matches:
        cleaned = value.strip().rstrip(".,;:")
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def extract_entities(*texts: str) -> dict[str, list[str]]:
    text = "\n".join(value for value in texts if value)
    return {
        "phones": _unique(_PHONE_PATTERN.findall(text)),
        "urls": _unique(_URL_PATTERN.findall(text)),
        "telegram": _unique(_TELEGRAM_PATTERN.findall(text)),
        "banks": _unique(_BANK_PATTERN.findall(text)),
        "amounts": _unique(_AMOUNT_PATTERN.findall(text)),
        "promo_codes": _unique(_PROMO_PATTERN.findall(text)),
    }


def _raw_context_text(context: dict[str, Any]) -> str:
    values = [
        str(context.get("raw_all_text", "")),
        str(context.get("raw_text", "")),
    ]
    timeline = context.get("timeline")
    if isinstance(timeline, list):
        values.extend(
            str(item.get("text", item.get("raw_text", "")))
            for item in timeline
            if isinstance(item, dict)
        )
    return "\n".join(value for value in values if value)


def _summary_fallback(cleaned: str, context: dict[str, Any]) -> dict[str, Any]:
    raw_text = _raw_context_text(context)
    return {
        "status": "partial_llm_text",
        "llm_output_mode": "plain_text_fallback",
        "short_summary": cleaned[:500],
        "detailed_summary": cleaned,
        "languages_detected": [],
        "possible_scam_type": "unknown",
        "key_claims": [],
        "entities": extract_entities(cleaned, raw_text),
        "risk_signals": [],
        "evidence_timeline": [],
        "warnings": [
            "LLM did not return valid JSON; stored cleaned text as detailed_summary"
        ],
    }


def _normalize_fallback(cleaned: str, context: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "partial_llm_text",
        "llm_output_mode": "plain_text_fallback",
        "normalized_audio_text": "",
        "normalized_frame_text": "",
        "normalized_all_text": cleaned,
        "corrections": [],
        "warnings": [
            "LLM did not return valid JSON; stored cleaned text as normalized_all_text"
        ],
    }
    raw_all_text = _raw_context_text(context)
    if raw_all_text:
        result["raw_all_text"] = raw_all_text
    return result


def _chunk_normalize_fallback(cleaned: str, context: dict[str, Any]) -> dict[str, Any]:
    timeline = context.get("timeline")
    raw_timeline = timeline if isinstance(timeline, list) else []
    return {
        "chunk_id": context.get("chunk_id", 0),
        "start": context.get("start", 0.0),
        "end": context.get("end", 0.0),
        "status": "partial_llm_text",
        "llm_output_mode": "plain_text_fallback",
        "normalized_timeline": [
            {
                "type": item.get("type", ""),
                "start": item.get("start", 0.0),
                "end": item.get("end", item.get("start", 0.0)),
                "raw_text": item.get("text", ""),
                "normalized_text": item.get("text", ""),
            }
            for item in raw_timeline
            if isinstance(item, dict)
        ],
        "normalized_all_text": cleaned,
        "entities": extract_entities(cleaned, _raw_context_text(context)),
        "warnings": [
            "LLM did not return valid JSON; stored cleaned text as normalized_all_text"
        ],
    }


def _reasoning_fallback(
    expected_type: ExpectedType, context: dict[str, Any]
) -> dict[str, Any]:
    from .deterministic import (
        build_deterministic_normalized,
        build_deterministic_summary,
        correct_deterministic_asr,
        extract_readable_ocr_text,
    )

    if expected_type == "normalize":
        return build_deterministic_normalized(context)
    if expected_type == "summary":
        return build_deterministic_summary(context)
    timeline = context.get("timeline")
    raw_timeline = timeline if isinstance(timeline, list) else []
    if expected_type == "chunk_normalize":
        normalized_timeline: list[dict[str, Any]] = []
        for item in raw_timeline:
            if not isinstance(item, dict):
                continue
            event_type = str(item.get("type", ""))
            raw_text = str(item.get("text", ""))
            text = (
                extract_readable_ocr_text(raw_text)
                if event_type == "ocr"
                else correct_deterministic_asr(raw_text)
            )
            if not text:
                continue
            normalized_timeline.append(
                {
                    "type": event_type,
                    "start": item.get("start", 0.0),
                    "end": item.get("end", item.get("start", 0.0)),
                    "raw_text": raw_text,
                    "normalized_text": text,
                }
            )
        return {
            "chunk_id": context.get("chunk_id", 0),
            "start": context.get("start", 0.0),
            "end": context.get("end", 0.0),
            "status": "partial_llm_text",
            "llm_output_mode": "reasoning_discarded_fallback",
            "normalized_timeline": normalized_timeline,
            "normalized_all_text": "\n".join(
                str(item["normalized_text"]) for item in normalized_timeline
            ),
            "warnings": [
                "LLM returned reasoning instead of JSON; deterministic fallback used"
            ],
        }
    pseudo_merged = {
        "audio_text": " ".join(
            str(item.get("text", ""))
            for item in raw_timeline
            if isinstance(item, dict) and item.get("type") == "audio"
        ),
        "all_text": _raw_context_text(context),
        "timeline": raw_timeline,
    }
    result = build_deterministic_summary(pseudo_merged)
    result.update(
        {
            "chunk_id": context.get("chunk_id", 0),
            "start": context.get("start", 0.0),
            "end": context.get("end", 0.0),
            "llm_output_mode": "reasoning_discarded_fallback",
        }
    )
    return result


def parse_llm_output(
    raw_response: str,
    expected_type: ExpectedType,
    fallback_context: dict[str, Any],
) -> dict[str, Any]:
    cleaned = clean_llm_text(raw_response)
    parsed = _first_json(cleaned)
    if parsed is not None:
        if isinstance(parsed, list):
            key = "normalized_timeline" if expected_type in {"normalize", "chunk_normalize"} else "evidence_timeline"
            result: dict[str, Any] = {key: parsed}
        else:
            result = parsed
        result["llm_output_mode"] = "json"
        result.setdefault("status", "ok")
        return result
    if is_reasoning_output(raw_response):
        return _reasoning_fallback(expected_type, fallback_context)
    if expected_type == "normalize":
        return _normalize_fallback(cleaned, fallback_context)
    if expected_type == "chunk_normalize":
        return _chunk_normalize_fallback(cleaned, fallback_context)
    result = _summary_fallback(cleaned, fallback_context)
    if expected_type == "chunk_summary":
        result.update(
            {
                "chunk_id": fallback_context.get("chunk_id", 0),
                "start": fallback_context.get("start", 0.0),
                "end": fallback_context.get("end", 0.0),
            }
        )
    return result
