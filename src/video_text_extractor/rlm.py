from __future__ import annotations

import json
import sys
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from .config import ProcessingConfig
from .deterministic import (
    build_deterministic_normalized,
    build_deterministic_summary,
    extract_readable_ocr_text,
)
from .llm import FarabiChatClient, LLMContextLengthError, estimate_tokens
from .llm_gemini import GeminiClient
from .llm_parser import extract_entities, parse_llm_output
from .schema import MergedResult
from .utils import VideoTextExtractorError, remove_tree, write_json, write_text

_NORMALIZE_SYSTEM = """You are a rough ASR/OCR correction assistant.
You may respond in plain text. Analyze the ASR/OCR timeline and produce a useful corrected draft.
Do not worry about JSON. Do not translate Russian/Kazakh. Preserve URLs, phones,
Telegram usernames, amounts, bank names, promo codes. Mark uncertain OCR text as uncertain.
Focus on useful facts and corrected transcript."""

_CHUNK_SUMMARY_SYSTEM = """You are a rough anti-fraud analysis assistant.
You may respond in plain text and do not need JSON. Extract useful claims, entities,
risk signals and timestamped evidence. Use only supplied ASR/readable OCR evidence.
Do not translate Russian/Kazakh and do not invent facts."""

_REDUCE_SYSTEM = """Produce rough notes that combine these anti-fraud chunk summaries.
Plain text is allowed. Preserve entities and timestamped evidence. Do not invent facts."""

_FINAL_SYSTEM = """Produce a rough final anti-fraud analysis draft from these chunk notes.
Plain text is allowed. Use only supplied evidence and do not invent a scam type."""

_ENTITY_KEYS = ("phones", "urls", "telegram", "banks", "amounts", "promo_codes")

_GEMINI_FINALIZER_PROMPT = """You are the final JSON normalizer and summarizer for
ASR/OCR output from anti-fraud videos.

Input may contain raw ASR text, readable OCR snippets, a rough Qwen/Farabi draft
with reasoning, and deterministic fallback entities and risk signals.
Ignore meta-reasoning. Use the Qwen draft only as rough notes. Use only evidence
from ASR/OCR and readable OCR snippets. Do not invent facts. Do not translate
Russian/Kazakh. Preserve URLs, phones, Telegram usernames, amounts, banks and
promo codes. Return only valid JSON."""


def _json_tokens(system_prompt: str, payload: dict[str, Any]) -> int:
    compact = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return estimate_tokens(system_prompt + compact)


def _gemini_finalizer(
    client: GeminiClient | None,
    *,
    expected_type: str,
    stage: str,
    chunk_number: int,
    video_id: str,
    evidence: dict[str, Any],
    farabi_raw: str,
    deterministic: dict[str, Any],
    raw_dir: Path,
    max_output_tokens: int,
) -> dict[str, Any]:
    if client is None:
        return deterministic
    if expected_type == "chunk_normalize":
        output_schema = {
            "chunk_id": chunk_number,
            "start": evidence.get("start", 0.0),
            "end": evidence.get("end", 0.0),
            "normalized_timeline": [
                {
                    "type": "audio|ocr",
                    "start": 0.0,
                    "end": 1.0,
                    "raw_text": "...",
                    "normalized_text": "...",
                }
            ],
            "important_phrases": [],
            "warnings": [],
        }
    elif expected_type == "summary":
        output_schema = {
            "video_id": video_id,
            "status": "ok",
            "short_summary": "...",
            "detailed_summary": "...",
            "languages_detected": ["ru", "kk"],
            "possible_scam_type": "...",
            "key_claims": [],
            "entities": _empty_entities(),
            "risk_signals": [],
            "evidence_timeline": [],
            "warnings": [],
        }
    else:
        output_schema = {
            "chunk_id": chunk_number,
            "start": evidence.get("start", 0.0),
            "end": evidence.get("end", 0.0),
            "short_summary": "...",
            "key_claims": [],
            "entities": _empty_entities(),
            "risk_signals": [],
            "evidence_timeline": [],
            "warnings": [],
        }
    timeline = evidence.get("timeline", evidence.get("compact_timeline", []))
    if not isinstance(timeline, list):
        timeline = []
    readable_ocr = [
        item for item in timeline
        if isinstance(item, dict) and item.get("type") == "ocr"
    ]
    evidence_text = "\n".join(
        str(item.get("text", item.get("normalized_text", "")))
        for item in timeline
        if isinstance(item, dict)
    )
    deterministic_entities = deterministic.get("entities")
    if not isinstance(deterministic_entities, dict):
        deterministic_entities = extract_entities(evidence_text)
    deterministic_summary = str(
        deterministic.get("detailed_summary")
        or deterministic.get("short_summary")
        or deterministic.get("normalized_all_text")
        or ""
    )
    prompt_payload = {
        "video_id": video_id,
        "stage": stage,
        "compact_timeline": timeline,
        "readable_ocr_snippets": readable_ocr,
        "chunk_summaries": evidence.get("summaries", []),
        "qwen_draft": farabi_raw[:6000],
        "deterministic_entities": deterministic_entities,
        "deterministic_risk_signals": deterministic.get("risk_signals", []),
        "deterministic_summary": deterministic_summary,
        "required_output_shape": output_schema,
    }
    prompt = _GEMINI_FINALIZER_PROMPT + "\n\n" + json.dumps(
        prompt_payload, ensure_ascii=False, separators=(",", ":")
    )
    try:
        response = client.generate_content(prompt, max_output_tokens)
        write_text(
            raw_dir / f"gemini_{stage}_chunk_{chunk_number:03d}.txt",
            response.raw_response,
        )
        parsed = parse_llm_output(
            response.raw_response,
            expected_type,  # type: ignore[arg-type]
            evidence,
        )
        if parsed.get("llm_output_mode") != "json":
            deterministic.setdefault("warnings", []).append(
                "Gemini finalizer did not return valid JSON; deterministic fallback used"
            )
            return deterministic
        parsed["status"] = "ok"
        parsed["llm_output_mode"] = "gemini_finalizer"
        parsed.setdefault("warnings", [])
        print("Gemini finalizer: ok", flush=True)
        return parsed
    except VideoTextExtractorError as exc:
        message = str(exc)
        if "429" in message or "quota" in message.casefold():
            print(
                "Gemini finalizer: quota exceeded, deterministic fallback used",
                flush=True,
            )
            deterministic.setdefault("warnings", []).append(
                "Gemini quota exceeded; deterministic fallback used"
            )
        else:
            print(message, file=sys.stderr, flush=True)
            deterministic.setdefault("warnings", []).append(
                f"Gemini finalizer failed; deterministic fallback used: {message}"
            )
        return deterministic


def _start(item: dict[str, Any]) -> float:
    return float(item.get("start", item.get("timestamp", 0.0)))


def _end(item: dict[str, Any]) -> float:
    return float(item.get("end", _start(item)))


def _float(value: Any, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def compact_timeline(merged: MergedResult) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    ocr_total = 0
    ocr_skipped = 0
    for event in merged["timeline"]:
        text = " ".join(str(event.get("text", "")).split())[:1000]
        event_type = str(event.get("type", ""))
        if event_type == "ocr":
            ocr_total += 1
            text = extract_readable_ocr_text(str(event.get("text", "")))
            if not text:
                ocr_skipped += 1
                continue
        if not text or event_type not in {"audio", "ocr"}:
            continue
        item = {
            "type": event_type,
            "start": round(_start(event), 3),
            "end": round(_end(event), 3),
            "text": text,
        }
        if compact and compact[-1]["type"] == event_type:
            similarity = SequenceMatcher(
                None, compact[-1]["text"].lower(), text.lower()
            ).ratio()
            if similarity >= 0.92:
                compact[-1]["end"] = item["end"]
                if len(text) > len(compact[-1]["text"]):
                    compact[-1]["text"] = text
                continue
        compact.append(item)
    print(f"OCR readable snippets: {ocr_total - ocr_skipped}/{ocr_total}", flush=True)
    print(f"OCR garbage skipped: {ocr_skipped}", flush=True)
    return compact


def split_timeline(
    video_id: str,
    timeline: list[dict[str, Any]],
    max_input_tokens: int,
    max_output_tokens: int,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    for item in timeline:
        candidate = current + [item]
        payload = {
            "video_id": video_id,
            "chunk_id": len(chunks),
            "start": candidate[0]["start"],
            "end": candidate[-1]["end"],
            "timeline": candidate,
        }
        predicted_output = {
            "chunk_id": len(chunks),
            "start": candidate[0]["start"],
            "end": candidate[-1]["end"],
            "normalized_timeline": [
                {
                    "type": value["type"],
                    "start": value["start"],
                    "end": value["end"],
                    "raw_text": value["text"],
                    "normalized_text": value["text"],
                }
                for value in candidate
            ],
            "warnings": [],
        }
        exceeds_input = _json_tokens(_NORMALIZE_SYSTEM, payload) > max_input_tokens
        exceeds_output = estimate_tokens(
            json.dumps(predicted_output, ensure_ascii=False, separators=(",", ":"))
        ) > int(max_output_tokens * 0.75)
        if current and (exceeds_input or exceeds_output):
            chunks.append(
                {
                    "video_id": video_id,
                    "chunk_id": len(chunks),
                    "start": current[0]["start"],
                    "end": current[-1]["end"],
                    "timeline": current,
                }
            )
            current = [item]
        else:
            current = candidate
    if current or not chunks:
        chunks.append(
            {
                "video_id": video_id,
                "chunk_id": len(chunks),
                "start": current[0]["start"] if current else 0.0,
                "end": current[-1]["end"] if current else 0.0,
                "timeline": current,
            }
        )
    for chunk in chunks:
        if _json_tokens(_NORMALIZE_SYSTEM, chunk) > max_input_tokens:
            raise LLMContextLengthError(
                "A single compact timeline item exceeds the configured input budget."
            )
    return chunks


def _raw_normalized_chunk(chunk: dict[str, Any], warning: str) -> dict[str, Any]:
    return {
        "chunk_id": chunk["chunk_id"],
        "start": chunk["start"],
        "end": chunk["end"],
        "status": "failed_llm",
        "normalized_timeline": [
            {
                "type": item["type"],
                "start": item["start"],
                "end": item["end"],
                "raw_text": item["text"],
                "normalized_text": item["text"],
            }
            for item in chunk["timeline"]
        ],
        "warnings": [warning],
    }


def _coerce_normalized_chunk(
    chunk: dict[str, Any], data: dict[str, Any] | None, raw_response: str
) -> dict[str, Any]:
    if data is None:
        return _raw_normalized_chunk(
            chunk, f"No valid JSON in LLM response: {raw_response}"
        )
    returned = data.get("normalized_timeline")
    if not isinstance(returned, list):
        return _raw_normalized_chunk(chunk, "LLM response has no normalized_timeline.")
    timeline: list[dict[str, Any]] = []
    for index, raw_item in enumerate(returned):
        if not isinstance(raw_item, dict):
            continue
        source = chunk["timeline"][index] if index < len(chunk["timeline"]) else {}
        event_type = str(raw_item.get("type", source.get("type", "")))
        if event_type not in {"audio", "ocr"}:
            continue
        raw_text = str(raw_item.get("raw_text", source.get("text", "")))
        normalized_text = str(raw_item.get("normalized_text", raw_text))
        timeline.append(
            {
                "type": event_type,
                "start": _float(raw_item.get("start"), _float(source.get("start"), 0.0)),
                "end": _float(raw_item.get("end"), _float(source.get("end"), 0.0)),
                "raw_text": raw_text,
                "normalized_text": normalized_text,
            }
        )
    warnings = data.get("warnings", [])
    result = {
        "chunk_id": chunk["chunk_id"],
        "start": chunk["start"],
        "end": chunk["end"],
        "status": str(data.get("status", "ok" if timeline else "failed_llm")),
        "llm_output_mode": str(data.get("llm_output_mode", "json")),
        "normalized_timeline": timeline,
        "warnings": [str(value) for value in warnings] if isinstance(warnings, list) else [],
    }
    if "normalized_all_text" in data:
        result["normalized_all_text"] = str(data["normalized_all_text"])
    if isinstance(data.get("entities"), dict):
        result["entities"] = data["entities"]
    result["important_phrases"] = _string_list(data.get("important_phrases"))
    return result


def _empty_entities() -> dict[str, list[str]]:
    return {key: [] for key in _ENTITY_KEYS}


def _fallback_chunk_summary(chunk: dict[str, Any], warning: str) -> dict[str, Any]:
    return {
        "chunk_id": chunk["chunk_id"],
        "start": chunk["start"],
        "end": chunk["end"],
        "status": "failed_llm",
        "short_summary": "",
        "key_claims": [],
        "entities": _empty_entities(),
        "risk_signals": [],
        "evidence_timeline": [],
        "warnings": [warning],
    }


def _string_list(value: Any, limit: int = 50) -> list[str]:
    return [str(item)[:1000] for item in value[:limit]] if isinstance(value, list) else []


def _coerce_chunk_summary(
    chunk: dict[str, Any], data: dict[str, Any] | None, raw_response: str
) -> dict[str, Any]:
    if data is None:
        return _fallback_chunk_summary(
            chunk, f"No valid JSON in LLM response: {raw_response}"
        )
    entities = data.get("entities") if isinstance(data.get("entities"), dict) else {}
    evidence = data.get("evidence_timeline")
    return {
        "chunk_id": chunk["chunk_id"],
        "start": chunk["start"],
        "end": chunk["end"],
        "status": str(data.get("status", "ok")),
        "llm_output_mode": str(data.get("llm_output_mode", "json")),
        "short_summary": str(data.get("short_summary", ""))[:3000],
        "detailed_summary": str(data.get("detailed_summary", ""))[:6000],
        "key_claims": _string_list(data.get("key_claims")),
        "entities": {key: _string_list(entities.get(key)) for key in _ENTITY_KEYS},
        "risk_signals": _string_list(data.get("risk_signals")),
        "evidence_timeline": evidence[:50] if isinstance(evidence, list) else [],
        "warnings": _string_list(data.get("warnings")),
    }


def _rough_draft_payload(chunk: dict[str, Any], task: str) -> dict[str, Any]:
    timeline = chunk.get("timeline")
    items = timeline if isinstance(timeline, list) else []
    audio = [item for item in items if isinstance(item, dict) and item.get("type") == "audio"]
    ocr = [item for item in items if isinstance(item, dict) and item.get("type") == "ocr"]
    text = "\n".join(str(item.get("text", "")) for item in items if isinstance(item, dict))
    pseudo_merged = {
        "audio_text": "\n".join(str(item.get("text", "")) for item in audio),
        "all_text": text,
        "timeline": items,
    }
    deterministic = build_deterministic_summary(pseudo_merged)
    return {
        "task": task,
        "video_id": chunk.get("video_id", ""),
        "chunk_id": chunk.get("chunk_id", 0),
        "start": chunk.get("start", 0.0),
        "end": chunk.get("end", 0.0),
        "audio_segments": audio,
        "readable_ocr_snippets": ocr,
        "extracted_entities": deterministic.get("entities", {}),
        "risk_signals": deterministic.get("risk_signals", []),
    }


def _normalization_payload(chunk: dict[str, Any]) -> dict[str, Any]:
    return _rough_draft_payload(
        chunk,
        "Produce a useful corrected transcript draft and note uncertain OCR text.",
    )


def _summary_payload(chunk: dict[str, Any]) -> dict[str, Any]:
    return _rough_draft_payload(
        chunk,
        "Produce rough anti-fraud summary notes with claims, entities, risks and timestamped evidence.",
    )


def _summary_source_chunks(
    video_id: str,
    source_chunks: list[dict[str, Any]],
    max_input_tokens: int,
    max_output_tokens: int,
) -> list[dict[str, Any]]:
    timeline: list[dict[str, Any]] = []
    for chunk in source_chunks:
        normalized = chunk.get("normalized_timeline")
        if isinstance(normalized, list):
            timeline.extend(
                {
                    "type": item.get("type", ""),
                    "start": item.get("start", 0.0),
                    "end": item.get("end", item.get("start", 0.0)),
                    "text": item.get("normalized_text", item.get("raw_text", "")),
                }
                for item in normalized
                if isinstance(item, dict)
            )
        else:
            raw_timeline = chunk.get("timeline")
            if isinstance(raw_timeline, list):
                timeline.extend(item for item in raw_timeline if isinstance(item, dict))
    return split_timeline(
        video_id, timeline, max_input_tokens, max_output_tokens
    )


def _deterministic_normalized_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    return parse_llm_output(
        "Reasoning: use deterministic corrected timeline",
        "chunk_normalize",
        chunk,
    )


def _deterministic_summary_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    return parse_llm_output(
        "Reasoning: use deterministic evidence summary",
        "chunk_summary",
        chunk,
    )


def _map_normalize(
    client: FarabiChatClient | None,
    chunks: list[dict[str, Any]],
    chunk_dir: Path,
    model: str,
    max_tokens: int,
    max_input_tokens: int,
    raw_dir: Path,
    gemini: GeminiClient | None,
    gemini_max_output_tokens: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for chunk in chunks:
        number = int(chunk["chunk_id"])
        input_path = chunk_dir / f"chunk_{number:03d}.input.json"
        output_path = chunk_dir / f"chunk_{number:03d}.normalized.json"
        write_json(input_path, chunk)
        if client is None:
            parsed = _gemini_finalizer(
                gemini,
                expected_type="chunk_normalize",
                stage="normalize",
                chunk_number=number,
                video_id=str(chunk["video_id"]),
                evidence=chunk,
                farabi_raw="",
                deterministic=_deterministic_normalized_chunk(chunk),
                raw_dir=raw_dir,
                max_output_tokens=gemini_max_output_tokens,
            )
            result = _coerce_normalized_chunk(chunk, parsed, "")
            write_json(output_path, result)
            results.append(result)
            continue
        try:
            response = client.complete_json(
                model=model,
                system_prompt=_NORMALIZE_SYSTEM,
                user_payload=_normalization_payload(chunk),
                max_tokens=max_tokens,
                max_input_tokens=max_input_tokens,
            )
            write_text(
                raw_dir / f"farabi_normalize_chunk_{number:03d}.txt", response.raw_response
            )
            print("Qwen draft received; sending to Gemini finalizer", flush=True)
            parsed = _gemini_finalizer(
                gemini,
                expected_type="chunk_normalize",
                stage="normalize",
                chunk_number=number,
                video_id=str(chunk["video_id"]),
                evidence=chunk,
                farabi_raw=response.raw_response,
                deterministic=_deterministic_normalized_chunk(chunk),
                raw_dir=raw_dir,
                max_output_tokens=gemini_max_output_tokens,
            )
            result = _coerce_normalized_chunk(
                chunk, parsed, response.cleaned_response
            )
        except LLMContextLengthError:
            raise
        except VideoTextExtractorError as exc:
            print(str(exc), file=sys.stderr, flush=True)
            result = _raw_normalized_chunk(chunk, str(exc))
            result = _gemini_finalizer(
                gemini,
                expected_type="chunk_normalize",
                stage="normalize",
                chunk_number=number,
                video_id=str(chunk["video_id"]),
                evidence=chunk,
                farabi_raw="",
                deterministic=_deterministic_normalized_chunk(chunk),
                raw_dir=raw_dir,
                max_output_tokens=gemini_max_output_tokens,
            )
        write_json(output_path, result)
        results.append(result)
    return results


def _map_summaries(
    client: FarabiChatClient | None,
    source_chunks: list[dict[str, Any]],
    report_dir: Path,
    model: str,
    max_tokens: int,
    max_input_tokens: int,
    raw_dir: Path,
    gemini: GeminiClient | None,
    gemini_max_output_tokens: int,
    video_id: str,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for chunk in source_chunks:
        number = int(chunk["chunk_id"])
        if client is None:
            parsed = _gemini_finalizer(
                gemini,
                expected_type="chunk_summary",
                stage="summary",
                chunk_number=number,
                video_id=video_id,
                evidence=chunk,
                farabi_raw="",
                deterministic=_deterministic_summary_chunk(chunk),
                raw_dir=raw_dir,
                max_output_tokens=gemini_max_output_tokens,
            )
            result = _coerce_chunk_summary(chunk, parsed, "")
            write_json(report_dir / f"chunk_{number:03d}.summary.json", result)
            results.append(result)
            continue
        try:
            response = client.complete_json(
                model=model,
                system_prompt=_CHUNK_SUMMARY_SYSTEM,
                user_payload=_summary_payload(chunk),
                max_tokens=max_tokens,
                max_input_tokens=max_input_tokens,
            )
            write_text(
                raw_dir / f"farabi_summary_chunk_{number:03d}.txt", response.raw_response
            )
            print("Qwen draft received; sending to Gemini finalizer", flush=True)
            parsed = _gemini_finalizer(
                gemini,
                expected_type="chunk_summary",
                stage="summary",
                chunk_number=number,
                video_id=video_id,
                evidence=chunk,
                farabi_raw=response.raw_response,
                deterministic=_deterministic_summary_chunk(chunk),
                raw_dir=raw_dir,
                max_output_tokens=gemini_max_output_tokens,
            )
            result = _coerce_chunk_summary(
                chunk, parsed, response.cleaned_response
            )
        except LLMContextLengthError:
            raise
        except VideoTextExtractorError as exc:
            print(str(exc), file=sys.stderr, flush=True)
            result = _fallback_chunk_summary(chunk, str(exc))
            result = _gemini_finalizer(
                gemini,
                expected_type="chunk_summary",
                stage="summary",
                chunk_number=number,
                video_id=video_id,
                evidence=chunk,
                farabi_raw="",
                deterministic=_deterministic_summary_chunk(chunk),
                raw_dir=raw_dir,
                max_output_tokens=gemini_max_output_tokens,
            )
        write_json(report_dir / f"chunk_{number:03d}.summary.json", result)
        results.append(result)
    return results


def _compact_for_reduce(summary: dict[str, Any]) -> dict[str, Any]:
    entities_value = summary.get("entities")
    entities = entities_value if isinstance(entities_value, dict) else {}
    raw_evidence = summary.get("evidence_timeline")
    evidence: list[dict[str, Any]] = []
    if isinstance(raw_evidence, list):
        for item in raw_evidence[:5]:
            if isinstance(item, dict):
                evidence.append(
                    {
                        "start": item.get("start", 0.0),
                        "end": item.get("end", item.get("start", 0.0)),
                        "source": item.get("source", ""),
                        "text": str(item.get("text", ""))[:300],
                        "why_important": str(item.get("why_important", ""))[:200],
                    }
                )
    return {
        "start": summary.get("start", 0.0),
        "end": summary.get("end", 0.0),
        "short_summary": str(summary.get("short_summary", ""))[:800],
        "key_claims": _string_list(summary.get("key_claims"), 10),
        "entities": {key: _string_list(entities.get(key), 5) for key in _ENTITY_KEYS},
        "risk_signals": _string_list(summary.get("risk_signals"), 10),
        "evidence_timeline": evidence,
    }


def _split_summary_groups(
    summaries: list[dict[str, Any]], max_input_tokens: int
) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for summary in summaries:
        candidate = current + [_compact_for_reduce(summary)]
        payload = {"task": "Reduce these summaries.", "summaries": candidate}
        if current and _json_tokens(_REDUCE_SYSTEM, payload) > max_input_tokens:
            groups.append(current)
            current = [_compact_for_reduce(summary)]
        else:
            current = candidate
    if current:
        groups.append(current)
    if len(groups) == len(summaries) and len(summaries) > 1:
        compact = [_compact_for_reduce(summary) for summary in summaries]
        groups = [compact[index : index + 2] for index in range(0, len(compact), 2)]
    return groups


def _recursive_reduce(
    client: FarabiChatClient | None,
    video_id: str,
    summaries: list[dict[str, Any]],
    model: str,
    fast_model: str,
    max_tokens: int,
    max_input_tokens: int,
    raw_dir: Path,
    fallback_context: dict[str, Any],
    gemini: GeminiClient | None,
    gemini_max_output_tokens: int,
) -> dict[str, Any]:
    current = summaries
    for _level in range(10):
        final_payload = {
            "task": "Create final summary with status, short_summary, detailed_summary, languages_detected, possible_scam_type, key_claims, entities, risk_signals, evidence_timeline, chunk_count, warnings.",
            "video_id": video_id,
            "chunk_count": len(summaries),
            "summaries": [_compact_for_reduce(item) for item in current],
        }
        if _json_tokens(_FINAL_SYSTEM, final_payload) <= max_input_tokens:
            if client is None:
                deterministic = build_deterministic_summary(fallback_context)
                parsed = _gemini_finalizer(
                    gemini,
                    expected_type="summary",
                    stage="final_summary",
                    chunk_number=0,
                    video_id=video_id,
                    evidence=final_payload,
                    farabi_raw="",
                    deterministic=deterministic,
                    raw_dir=raw_dir,
                    max_output_tokens=gemini_max_output_tokens,
                )
                return _coerce_final_summary(video_id, len(summaries), parsed)
            response = client.complete_json(
                model=model,
                system_prompt=_FINAL_SYSTEM,
                user_payload=final_payload,
                max_tokens=max_tokens,
                max_input_tokens=max_input_tokens,
            )
            write_text(raw_dir / "farabi_final_summary.txt", response.raw_response)
            print("Qwen draft received; sending to Gemini finalizer", flush=True)
            parsed = _gemini_finalizer(
                gemini,
                expected_type="summary",
                stage="final_summary",
                chunk_number=0,
                video_id=video_id,
                evidence=final_payload,
                farabi_raw=response.raw_response,
                deterministic=build_deterministic_summary(fallback_context),
                raw_dir=raw_dir,
                max_output_tokens=gemini_max_output_tokens,
            )
            return _coerce_final_summary(video_id, len(summaries), parsed)

        groups = _split_summary_groups(current, max_input_tokens)
        reduced: list[dict[str, Any]] = []
        for group_number, group in enumerate(groups):
            payload = {"task": "Reduce these summaries into one compact summary.", "summaries": group}
            if client is None:
                deterministic = parse_llm_output(
                    "Reasoning: deterministic draft source",
                    "chunk_summary",
                    {"chunk_id": group_number, "raw_text": str(group)},
                )
                reduced.append(
                    _gemini_finalizer(
                        gemini,
                        expected_type="chunk_summary",
                        stage=f"reduce_{_level:02d}",
                        chunk_number=group_number,
                        video_id=video_id,
                        evidence={"summaries": group},
                        farabi_raw="",
                        deterministic=deterministic,
                        raw_dir=raw_dir,
                        max_output_tokens=gemini_max_output_tokens,
                    )
                )
                continue
            response = client.complete_json(
                model=fast_model,
                system_prompt=_REDUCE_SYSTEM,
                user_payload=payload,
                max_tokens=max_tokens,
                max_input_tokens=max_input_tokens,
            )
            write_text(
                raw_dir / f"farabi_reduce_level_{_level:02d}_group_{group_number:03d}.txt",
                response.raw_response,
            )
            print("Qwen draft received; sending to Gemini finalizer", flush=True)
            group_context = {
                "chunk_id": group_number,
                "start": group[0].get("start", 0.0) if group else 0.0,
                "end": group[-1].get("end", 0.0) if group else 0.0,
                "timeline": [],
                "raw_text": str(group),
            }
            reduced.append(_gemini_finalizer(
                gemini,
                expected_type="chunk_summary",
                stage=f"reduce_{_level:02d}",
                chunk_number=group_number,
                video_id=video_id,
                evidence={"summaries": group},
                farabi_raw=response.raw_response,
                deterministic=_deterministic_summary_chunk(group_context),
                raw_dir=raw_dir,
                max_output_tokens=gemini_max_output_tokens,
            ))
        current = reduced
    return _failed_final_summary(video_id, len(summaries), "Recursive reduce exceeded 10 levels.")


def _failed_final_summary(video_id: str, chunk_count: int, warning: str) -> dict[str, Any]:
    return {
        "video_id": video_id,
        "status": "failed_llm",
        "short_summary": "",
        "detailed_summary": "",
        "languages_detected": [],
        "possible_scam_type": "insufficient evidence",
        "key_claims": [],
        "entities": _empty_entities(),
        "risk_signals": [],
        "evidence_timeline": [],
        "chunk_count": chunk_count,
        "warnings": [warning],
    }


def _coerce_final_summary(
    video_id: str, chunk_count: int, data: dict[str, Any]
) -> dict[str, Any]:
    entities = data.get("entities") if isinstance(data.get("entities"), dict) else {}
    evidence = data.get("evidence_timeline")
    warnings = _string_list(data.get("warnings"))
    return {
        "video_id": video_id,
        "status": str(data.get("status", "ok")),
        "llm_output_mode": str(data.get("llm_output_mode", "json")),
        "short_summary": str(data.get("short_summary", "")),
        "detailed_summary": str(data.get("detailed_summary", "")),
        "languages_detected": _string_list(data.get("languages_detected")),
        "possible_scam_type": str(data.get("possible_scam_type", "insufficient evidence")),
        "key_claims": _string_list(data.get("key_claims")),
        "entities": {key: _string_list(entities.get(key)) for key in _ENTITY_KEYS},
        "risk_signals": _string_list(data.get("risk_signals")),
        "evidence_timeline": evidence if isinstance(evidence, list) else [],
        "chunk_count": chunk_count,
        "warnings": warnings,
    }


def _combine_normalized(
    video_id: str,
    normalized_chunks: list[dict[str, Any]],
    paths: list[Path],
    raw_all_text: str,
) -> dict[str, Any]:
    audio: list[str] = []
    frames: list[str] = []
    all_text: list[str] = []
    warnings: list[str] = []
    important_phrases: list[str] = []
    failures = 0
    partials = 0
    chunks: list[dict[str, Any]] = []
    for result, path in zip(normalized_chunks, paths, strict=True):
        if result.get("status") == "failed_llm":
            failures += 1
        elif result.get("status") == "partial_llm_text":
            partials += 1
        warnings.extend(_string_list(result.get("warnings")))
        important_phrases.extend(_string_list(result.get("important_phrases")))
        chunks.append(
            {
                "chunk_id": result["chunk_id"],
                "start": result["start"],
                "end": result["end"],
                "path": str(path),
            }
        )
        plain_text = str(result.get("normalized_all_text", ""))
        if plain_text:
            all_text.append(plain_text)
        for item in result.get("normalized_timeline", []):
            text = str(item.get("normalized_text", ""))
            if not text:
                continue
            if not plain_text:
                all_text.append(text)
            (audio if item.get("type") == "audio" else frames).append(text)
    if failures == len(normalized_chunks):
        status = "failed_llm"
    elif failures or partials:
        status = "partial_llm_text"
    else:
        status = "ok"
    modes = {str(item.get("llm_output_mode", "json")) for item in normalized_chunks}
    gemini_used = "gemini_finalizer" in modes
    if gemini_used:
        output_mode = "gemini_finalizer"
    elif status == "ok":
        output_mode = "json"
    elif "reasoning_discarded_fallback" in modes:
        output_mode = "deterministic_fallback"
    else:
        output_mode = "plain_text_fallback"
    if gemini_used and status != "ok":
        status = "partial_gemini"
    return {
        "video_id": video_id,
        "status": status,
        "llm_output_mode": output_mode,
        "normalized_audio_text": "\n".join(audio),
        "normalized_frame_text": "\n".join(frames),
        "normalized_all_text": "\n".join(all_text),
        "important_phrases": list(dict.fromkeys(important_phrases)),
        "raw_all_text": raw_all_text,
        "chunks": chunks,
        "warnings": warnings,
    }


def run_recursive_postprocessing(
    merged: MergedResult,
    merged_path: Path,
    output_dir: Path,
    config: ProcessingConfig,
) -> None:
    if (
        config.postprocess_mode == "farabi-gemini"
        and (config.farabi_base_url is None or config.farabi_api_key is None)
    ):
        raise VideoTextExtractorError("Farabi credentials are not configured.")
    client = (
        FarabiChatClient(config.farabi_base_url, config.farabi_api_key)
        if config.postprocess_mode == "farabi-gemini"
        and config.farabi_base_url
        and config.farabi_api_key
        else None
    )
    gemini = (
        GeminiClient(config.gemini_api_key, config.gemini_model)
        if config.postprocess_mode in {"farabi-gemini", "gemini-only"}
        and config.gemini_api_key
        else None
    )
    video_id = merged["video_id"]
    compact = compact_timeline(merged)
    input_budget = config.effective_max_input_tokens
    max_tokens = config.llm_max_tokens
    chunk_dir = merged_path.parent / f"{video_id}.chunks"
    report_dir = output_dir / "reports" / f"{video_id}.chunks"
    raw_dir = output_dir / "llm_raw" / video_id
    normalized_chunks: list[dict[str, Any]] | None = None
    chunks: list[dict[str, Any]] = []

    if config.postprocess_mode == "deterministic":
        remove_tree(chunk_dir)
        chunk_dir.mkdir(parents=True, exist_ok=True)
        chunks = split_timeline(video_id, compact, input_budget, max_tokens)
        for chunk in chunks:
            write_json(
                chunk_dir / f"chunk_{int(chunk['chunk_id']):03d}.input.json", chunk
            )
        if config.normalize_text:
            normalized = build_deterministic_normalized(merged)
            normalized["chunks"] = [
                {
                    "chunk_id": chunk["chunk_id"],
                    "start": chunk["start"],
                    "end": chunk["end"],
                    "path": str(
                        chunk_dir
                        / f"chunk_{int(chunk['chunk_id']):03d}.input.json"
                    ),
                }
                for chunk in chunks
            ]
            normalized_path = merged_path.with_name(f"{video_id}.normalized.json")
            write_json(normalized_path, normalized)
            print(f"Created: {normalized_path}", flush=True)
        if config.summarize:
            summary = build_deterministic_summary(merged)
            summary["chunk_count"] = len(chunks)
            summary_path = output_dir / "reports" / f"{video_id}.summary.json"
            write_json(summary_path, summary)
            print(f"Created: {summary_path}", flush=True)
        return

    remove_tree(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    for attempt in range(3):
        remove_tree(chunk_dir)
        chunk_dir.mkdir(parents=True, exist_ok=True)
        try:
            chunks = split_timeline(video_id, compact, input_budget, max_tokens)
            print(f"Compact timeline items: {len(compact)}", flush=True)
            print(f"LLM chunks: {len(chunks)}, input budget: {input_budget}", flush=True)
            for chunk in chunks:
                write_json(
                    chunk_dir / f"chunk_{int(chunk['chunk_id']):03d}.input.json",
                    chunk,
                )
            if config.normalize_text:
                normalized_chunks = _map_normalize(
                    client,
                    chunks,
                    chunk_dir,
                    config.llm_model,
                    max_tokens,
                    input_budget,
                    raw_dir,
                    gemini,
                    config.gemini_max_output_tokens,
                )
            break
        except LLMContextLengthError as exc:
            print("LLM context too long, splitting into smaller chunks...", flush=True)
            print(str(exc), file=sys.stderr, flush=True)
            max_tokens = min(max_tokens, 700)
            input_budget = max(300, input_budget // 2)
    else:
        normalized_chunks = [
            _raw_normalized_chunk(chunk, "LLM context remained too long after retries.")
            for chunk in chunks
        ]

    if config.normalize_text:
        assert normalized_chunks is not None
        paths = [chunk_dir / f"chunk_{int(item['chunk_id']):03d}.normalized.json" for item in normalized_chunks]
        for path, item in zip(paths, normalized_chunks, strict=True):
            if not path.exists():
                write_json(path, item)
        final_normalized = _combine_normalized(
            video_id, normalized_chunks, paths, merged["all_text"]
        )
        normalized_path = merged_path.with_name(f"{video_id}.normalized.json")
        write_json(normalized_path, final_normalized)
        print(f"Created: {normalized_path}", flush=True)

    if config.summarize:
        base_source_chunks = normalized_chunks if normalized_chunks is not None else chunks
        summary_budget = input_budget
        summary_tokens = max_tokens
        final_summary: dict[str, Any] | None = None
        for _attempt in range(3):
            remove_tree(report_dir)
            report_dir.mkdir(parents=True, exist_ok=True)
            try:
                source_chunks = _summary_source_chunks(
                    video_id, base_source_chunks, summary_budget, summary_tokens
                )
                mapped = _map_summaries(
                    client,
                    source_chunks,
                    report_dir,
                    config.llm_model_fast,
                    summary_tokens,
                    summary_budget,
                    raw_dir,
                    gemini,
                    config.gemini_max_output_tokens,
                    video_id,
                )
                final_summary = _recursive_reduce(
                    client,
                    video_id,
                    mapped,
                    config.llm_model,
                    config.llm_model_fast,
                    summary_tokens,
                    summary_budget,
                    raw_dir,
                    merged,
                    gemini,
                    config.gemini_max_output_tokens,
                )
                non_ok_maps = sum(item.get("status") != "ok" for item in mapped)
                if non_ok_maps and final_summary.get("status") == "ok":
                    final_summary["status"] = "partial_llm_text"
                    fallback_texts = [
                        str(item.get("detailed_summary") or item.get("short_summary") or "")
                        for item in mapped
                    ]
                    combined_fallback = "\n".join(
                        text for text in fallback_texts if text
                    )
                    if not final_summary.get("short_summary"):
                        final_summary["short_summary"] = combined_fallback[:500]
                    if not final_summary.get("detailed_summary"):
                        final_summary["detailed_summary"] = combined_fallback
                    if final_summary.get("llm_output_mode") != "gemini_finalizer":
                        final_summary["llm_output_mode"] = "plain_text_fallback"
                    final_summary.setdefault("warnings", []).append(
                        f"{non_ok_maps} chunk summaries used fallback output."
                    )
                gemini_maps = any(
                    item.get("llm_output_mode") == "gemini_finalizer"
                    for item in mapped
                )
                if gemini_maps:
                    final_summary["llm_output_mode"] = "gemini_finalizer"
                    if non_ok_maps or final_summary.get("status") != "ok":
                        final_summary["status"] = "partial_gemini"
                deterministic_entities = extract_entities(
                    merged["all_text"],
                    str(final_summary.get("short_summary", "")),
                    str(final_summary.get("detailed_summary", "")),
                )
                entities = final_summary.setdefault("entities", _empty_entities())
                for key in _ENTITY_KEYS:
                    existing = entities.get(key, [])
                    entities[key] = list(
                        dict.fromkeys([*existing, *deterministic_entities[key]])
                    )
                break
            except LLMContextLengthError as exc:
                print("LLM context too long, splitting into smaller chunks...", flush=True)
                print(str(exc), file=sys.stderr, flush=True)
                summary_tokens = min(summary_tokens, 700)
                summary_budget = max(300, summary_budget // 2)
            except VideoTextExtractorError as exc:
                print(str(exc), file=sys.stderr, flush=True)
                final_summary = _failed_final_summary(video_id, len(chunks), str(exc))
                break
        if final_summary is None:
            final_summary = _failed_final_summary(
                video_id, len(chunks), "LLM context remained too long after retries."
            )
        summary_path = output_dir / "reports" / f"{video_id}.summary.json"
        write_json(summary_path, final_summary)
        print(f"Created: {summary_path}", flush=True)
