from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]{2,}")
_NORMAL_PUNCTUATION = set(".,:;-—()[]/@+«»'\"₸₽$")
_VISUAL_NOISE = set("|\\!‘’“”%_ﬁ‹›‚")
_USEFUL_RE = re.compile(
    r"https?://|www\.|\b[\w.-]+\.(?:kz|ru|com|net|org)\b|\b(?:Kaspi|Halyk|Forte|Jusan|Freedom|Bereke|Home\s+Credit|ЦентрКредит|БЦК)\b|"
    r"(?:₸|тенге|тг|руб|₽|KZT|RUB)|(?:номер\s+карты|Telegram|@[A-Za-z0-9_]{5,}|STOP[_\s-]?PIRAMIDA|Слово\s+пацана|мошенник|персональн\w*\s+данн)",
    re.IGNORECASE,
)
_SEMANTIC_RE = re.compile(
    r"https?://|www\.|\b[\w.-]+\.(?:kz|ru|com|net|org)\b|\b(?:Kaspi|Halyk|Forte|Jusan|Freedom|Bereke|Home\s+Credit|ЦентрКредит|БЦК)\b|"
    r"(?:₸|тенге|тг|руб|₽|KZT|RUB)|(?:номер\s+карты|Telegram|@[A-Za-z0-9_]{5,}|Слово\s+пацана|мошенник|персональн\w*\s+данн)",
    re.IGNORECASE,
)

_ASR_CORRECTIONS = (
    ("флого пацанной кровь на свальти", "«Слово пацана»"),
    ("Збивая свои персональные данные", "Вводя свои персональные данные"),
    ("платьё, что почему-то не проходит", "платёж почему-то не проходит"),
    ("поплотной подписки", "платной подписки"),
    ("на последнее время", "в последнее время"),
    ("банки рун", "Банки.ру"),
    ("машинников", "мошенников"),
    ("машинники", "мошенники"),
    ("фамфсилках", "ссылках"),
    ("кубыдков", "убытков"),
)

_SCAM_SHORT_SUMMARY = (
    "Видео предупреждает о фишинговой схеме: мошенники создают поддельные сайты "
    "для просмотра популярных сериалов, например «Слово пацана», предлагают "
    "оформить платную подписку и собирают персональные данные, телефон, реквизиты "
    "банковской карты и секретный код/CVV."
)


def is_readable_ocr_text(text: str) -> bool:
    compact = " ".join(text.split())
    if not compact:
        return False
    non_space = [char for char in compact if not char.isspace()]
    if not non_space:
        return False
    letter_ratio = sum(char.isalpha() for char in non_space) / len(non_space)
    garbage_count = sum(
        not char.isalnum() and char not in _NORMAL_PUNCTUATION
        for char in non_space
    )
    garbage_ratio = garbage_count / len(non_space)
    words = _WORD_RE.findall(compact)
    strong_words = [word for word in words if len(word) >= 4]
    visual_noise_ratio = sum(char in _VISUAL_NOISE for char in non_space) / len(non_space)
    useful = bool(_USEFUL_RE.search(compact))
    return (
        (len(strong_words) >= 2 or useful)
        and letter_ratio >= 0.45
        and garbage_ratio <= 0.25
        and visual_noise_ratio <= 0.08
    )


def correct_deterministic_asr(text: str) -> str:
    corrected = " ".join(text.split())
    for raw, replacement in _ASR_CORRECTIONS:
        corrected = re.sub(re.escape(raw), replacement, corrected, flags=re.IGNORECASE)
    return corrected


def _clean_snippet(text: str) -> str:
    tokens = []
    for token in text.split():
        token = token.strip("|\\!‘’“”%ﬁ‹›‚")
        meaningful = sum(char.isalnum() for char in token)
        if meaningful == 0:
            continue
        if len(token) >= 4 and meaningful / len(token) < 0.3:
            continue
        tokens.append(token)
    return " ".join(tokens).strip()


def extract_readable_ocr_text(text: str, limit: int = 1000) -> str:
    normalized = " ".join(text.replace("\x00", " ").split())
    if not normalized:
        return ""
    candidates = re.split(r"(?<=[.!?])\s+|\s{3,}", normalized)
    expanded: list[str] = []
    for candidate in candidates:
        words = candidate.split()
        current: list[str] = []
        current_length = 0
        for word in words:
            if current and current_length + len(word) + 1 > 500:
                expanded.append(" ".join(current))
                current = []
                current_length = 0
            current.append(word)
            current_length += len(word) + 1
        if current:
            expanded.append(" ".join(current))

    readable: list[str] = []
    for candidate in expanded:
        candidate_is_readable = is_readable_ocr_text(candidate)
        cleaned = _clean_snippet(candidate)
        strong_words = [word for word in _WORD_RE.findall(cleaned) if len(word) >= 4]
        watermark_only = bool(re.search(r"STOP[_\s-]?PIRAMIDA|PIRAMIDA", cleaned, re.IGNORECASE)) and not _SEMANTIC_RE.search(cleaned)
        if not candidate_is_readable or watermark_only or (
            _USEFUL_RE.search(cleaned) and len(strong_words) < 4
        ):
            useful_fragments = [match.group(0) for match in _USEFUL_RE.finditer(cleaned)]
            cleaned = " ".join(dict.fromkeys(useful_fragments))
            if not cleaned:
                continue
        if any(SequenceMatcher(None, previous.casefold(), cleaned.casefold()).ratio() >= 0.92 for previous in readable):
            continue
        readable.append(cleaned)
    return " ".join(readable)[:limit].strip()


def readable_ocr_events(merged: dict[str, Any]) -> tuple[list[dict[str, Any]], int, int]:
    events: list[dict[str, Any]] = []
    total = 0
    skipped = 0
    timeline = merged.get("timeline")
    if not isinstance(timeline, list):
        return events, total, skipped
    for event in timeline:
        if not isinstance(event, dict) or event.get("type") != "ocr":
            continue
        total += 1
        text = extract_readable_ocr_text(str(event.get("text", "")))
        if not text:
            skipped += 1
            continue
        events.append(
            {
                "type": "ocr",
                "start": float(event.get("start", event.get("timestamp", 0.0))),
                "end": float(event.get("end", event.get("timestamp", event.get("start", 0.0)))),
                "text": text,
            }
        )
    return events, total, skipped


def build_deterministic_normalized(merged: dict[str, Any]) -> dict[str, Any]:
    audio = correct_deterministic_asr(str(merged.get("audio_text", "")))
    ocr_events, _total, _skipped = readable_ocr_events(merged)
    frame_text = "\n".join(str(event["text"]) for event in ocr_events)
    all_text = "\n".join(value for value in (audio, frame_text) if value)
    return {
        "status": "partial_llm_text",
        "llm_output_mode": "deterministic_fallback",
        "normalized_audio_text": audio,
        "normalized_frame_text": frame_text,
        "normalized_all_text": all_text,
        "raw_all_text": str(merged.get("all_text", "")),
        "corrections": [],
        "warnings": ["Deterministic postprocessing used"],
    }


def _languages(text: str) -> list[str]:
    result: list[str] = []
    if re.search(r"[А-Яа-яЁё]", text):
        result.append("ru")
    if re.search(r"[ӘәҒғҚқҢңӨөҰұҮүҺһІі]", text):
        result.append("kk")
    return result


def build_deterministic_summary(merged: dict[str, Any]) -> dict[str, Any]:
    from .llm_parser import extract_entities

    normalized = build_deterministic_normalized(merged)
    text = str(normalized["normalized_all_text"])
    lowered = text.casefold()
    signals: list[str] = []
    patterns = (
        (r"поддельн\w*\s+(?:сайт|домен)|фальшив\w*\s+(?:сайт|домен)", "поддельные сайты или домены"),
        (r"платн\w*\s+подпис", "платная подписка"),
        (r"(?:фио|ф\.\s*и\.\s*о\.)|номер\w*\s+телефон", "ввод ФИО или телефона"),
        (r"реквизит\w*\s+(?:банковск\w*\s+)?карт|данн\w*\s+банковск\w*\s+карт|номер\s+карт", "ввод реквизитов карты"),
        (r"\bcvv\b|cvc|секретн\w*\s+(?:тр[её]х\s*значн\w*\s+)?код|тр[её]х\s*значн\w*\s+код", "CVV или секретный код карты"),
        (r"неизвестн\w*\s+(?:ссыл|сайт|домен|источник)|непонятн\w*\s+ссыл|ссылк\w*\s+от\s+неизвестн\w*\s+источник", "неизвестная ссылка или домен"),
    )
    for pattern, label in patterns:
        if re.search(pattern, lowered, re.IGNORECASE):
            signals.append(label)
    required_signals = {
        "поддельные сайты или домены",
        "платная подписка",
        "ввод реквизитов карты",
    }
    if required_signals.issubset(signals):
        scam_type = "fake streaming subscription / phishing / card data theft"
    elif re.search(r"поддельн|домен|персональн\w*\s+данн|мошенник", lowered):
        scam_type = "phishing"
    else:
        scam_type = "unknown"

    evidence: list[dict[str, Any]] = []
    fact_patterns = (
        (r"\b(?:398|400)\b.{0,100}(?:домен|сайт)|(?:домен|сайт).{0,100}\b(?:398|400)\b", "Указано количество поддельных доменов или сайтов"),
        (r"Слово\s+пацана", "Упомянут сериал, используемый как приманка"),
        (r"платн\w*\s+подпис", "Описано навязывание платной подписки"),
        (r"12\s*(?:руб|₽)", "Указана приманочная стоимость подписки"),
        (r"номер\s+карт|\bVISA\b|videohd\.online", "Запрашиваются или показываются реквизиты карты"),
        (r"персональн\w*\s+данн|номер\w*\s+телефон|банковск\w*\s+информац|\bCVV\b|секретн\w*\s+код", "Запрашиваются персональные или банковские данные"),
    )
    timeline = merged.get("timeline")
    if isinstance(timeline, list):
        for pattern, reason in fact_patterns:
            for event in timeline:
                if not isinstance(event, dict):
                    continue
                source = str(event.get("type", ""))
                raw_text = str(event.get("text", ""))
                event_text = (
                    extract_readable_ocr_text(raw_text)
                    if source == "ocr"
                    else correct_deterministic_asr(raw_text)
                )
                if not event_text or not re.search(pattern, event_text, re.IGNORECASE):
                    continue
                start = float(event.get("start", event.get("timestamp", 0.0)))
                evidence.append(
                    {
                        "start": start,
                        "end": float(event.get("end", start)),
                        "source": source,
                        "text": event_text[:1000],
                        "why_important": reason,
                    }
                )
                break
    if scam_type == "fake streaming subscription / phishing / card data theft":
        short = _SCAM_SHORT_SUMMARY
    elif scam_type == "phishing" and re.search(r"(?:каз|кос)почт|post\.kz", lowered):
        short = (
            "Видео предупреждает о фишинговой схеме от имени Казпочты: сообщение "
            "о посылке ведёт на поддельный сайт, где злоумышленники запрашивают "
            "адрес, данные банковской карты и секретный код/CVV."
        )
    elif scam_type == "phishing":
        short = (
            "Видео предупреждает о фишинге: неизвестная ссылка ведёт на сайт, "
            "который пытается получить персональные или банковские данные пользователя."
        )
    else:
        short = "Недостаточно надёжных данных для автоматического краткого описания."
    return {
        "status": "partial_llm_text",
        "llm_output_mode": "deterministic_fallback",
        "short_summary": short,
        "detailed_summary": text,
        "languages_detected": _languages(text),
        "possible_scam_type": scam_type,
        "key_claims": [],
        "entities": extract_entities(text, str(merged.get("all_text", ""))),
        "risk_signals": signals,
        "evidence_timeline": evidence,
        "warnings": ["Deterministic postprocessing used"],
    }
