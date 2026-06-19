from __future__ import annotations

from pathlib import Path

from .schema import (
    ASRResult,
    MergedResult,
    OCRResult,
    TimelineAudio,
    TimelineOCR,
    TimelineOCRSegment,
)
from .utils import write_json


def merge_results(
    video_id: str,
    source_video: Path,
    duration: float,
    asr_result: ASRResult | None,
    ocr_result: OCRResult | None,
) -> MergedResult:
    audio_text = asr_result["full_text"] if asr_result else ""
    frame_text = ocr_result["full_text"] if ocr_result else ""
    timeline: list[TimelineAudio | TimelineOCR | TimelineOCRSegment] = []
    if asr_result:
        timeline.extend(
            {
                "type": "audio",
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"],
            }
            for segment in asr_result["segments"]
        )
    if ocr_result:
        text_segments = ocr_result.get("text_segments")
        if text_segments is not None:
            timeline.extend(
                {
                    "type": "ocr",
                    "start": segment["start"],
                    "end": segment["end"],
                    "text": segment["text"],
                }
                for segment in text_segments
            )
        else:
            timeline.extend(
                {
                    "type": "ocr",
                    "timestamp": frame["timestamp"],
                    "text": frame["text"],
                }
                for frame in ocr_result["frames"]
                if frame["text"]
            )
    timeline.sort(
        key=lambda event: event["start"] if "start" in event else event["timestamp"]
    )
    all_text = "\n".join(text for text in (audio_text, frame_text) if text)
    return {
        "video_id": video_id,
        "source_video": str(source_video),
        "duration": duration,
        "audio_text": audio_text,
        "frame_text": frame_text,
        "timeline": timeline,
        "all_text": all_text,
    }


def save_merged_result(path: Path, result: MergedResult) -> None:
    write_json(path, result)
