from __future__ import annotations

from typing import NotRequired, TypedDict


class ASRSegment(TypedDict):
    start: float
    end: float
    text: str


class ASRResult(TypedDict):
    video_id: str
    language: str | None
    segments: list[ASRSegment]
    full_text: str


class OCRItem(TypedDict):
    text: str
    confidence: float


class OCRFrame(TypedDict):
    frame: str
    timestamp: float
    text: str
    items: list[OCRItem]
    skipped: NotRequired[bool]
    duplicate_of: NotRequired[str]


class OCRTextSegment(TypedDict):
    start: float
    end: float
    text: str
    confidence: float
    source_frames: list[str]


class OCRResult(TypedDict):
    video_id: str
    frames: list[OCRFrame]
    full_text: str
    text_segments: NotRequired[list[OCRTextSegment]]


class TimelineAudio(TypedDict):
    type: str
    start: float
    end: float
    text: str


class TimelineOCR(TypedDict):
    type: str
    timestamp: float
    text: str


class TimelineOCRSegment(TypedDict):
    type: str
    start: float
    end: float
    text: str


class MergedResult(TypedDict):
    video_id: str
    source_video: str
    duration: float
    audio_text: str
    frame_text: str
    timeline: list[TimelineAudio | TimelineOCR | TimelineOCRSegment]
    all_text: str


class NormalizedResult(TypedDict):
    video_id: str
    source_video: str
    normalized_audio_text: str
    normalized_frame_text: str
    normalized_all_text: str
    corrections: list[dict[str, str]]
    warnings: list[str]
    status: NotRequired[str]
    raw_merged_path: NotRequired[str]
    notes: NotRequired[list[str]]
    chunks: NotRequired[list[dict[str, object]]]


class SummaryResult(TypedDict):
    video_id: str
    short_summary: str
    detailed_summary: str
    languages_detected: list[str]
    possible_scam_type: str
    key_claims: list[str]
    entities: dict[str, list[str]]
    risk_signals: list[str]
    evidence_timeline: list[dict[str, object]]
    status: NotRequired[str]
    warnings: NotRequired[list[str]]
