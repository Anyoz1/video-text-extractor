from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Protocol

from .frames import timestamp_from_frame
from .ocr_preprocess import TemporalFrameGroup
from .schema import OCRFrame, OCRItem, OCRResult, OCRTextSegment
from .utils import VideoTextExtractorError, write_json


class OCRRecognizer(Protocol):
    def recognize(self, frame_paths: list[Path], video_id: str) -> OCRResult: ...


class TextRecognizer:
    def __init__(self, languages: tuple[str, ...], device: str) -> None:
        try:
            import easyocr
        except ImportError as exc:
            raise VideoTextExtractorError(
                "EasyOCR is unavailable. Run 'uv sync' to install dependencies."
            ) from exc
        supported = set(getattr(easyocr.config, "all_lang_list", ()))
        unsupported = [language for language in languages if language not in supported]
        if unsupported:
            raise VideoTextExtractorError(
                f"EasyOCR does not support language: {unsupported[0]} in this installation. "
                "Use: --ocr-backend tesseract --ocr-lang kaz,rus,eng"
            )
        gpu: bool | str = device != "cpu"
        if device == "cuda":
            gpu = "cuda"
        try:
            self._reader: Any = easyocr.Reader(list(languages), gpu=gpu)
        except Exception as exc:
            raise VideoTextExtractorError(
                f"Could not initialize OCR for {','.join(languages)} on {device}: {exc}"
            ) from exc

    def recognize(self, frame_paths: list[Path], video_id: str) -> OCRResult:
        from tqdm import tqdm

        frames: list[OCRFrame] = []
        for frame_path in tqdm(frame_paths, desc="OCR frames", unit="frame"):
            try:
                detections = self._reader.readtext(str(frame_path), detail=1)
            except Exception as exc:
                raise VideoTextExtractorError(
                    f"OCR failed for frame {frame_path}: {exc}"
                ) from exc
            items: list[OCRItem] = [
                {"text": str(text).strip(), "confidence": round(float(confidence), 4)}
                for _box, text, confidence in detections
                if str(text).strip()
            ]
            frames.append(
                {
                    "frame": frame_path.name,
                    "timestamp": timestamp_from_frame(frame_path),
                    "text": " ".join(item["text"] for item in items),
                    "items": items,
                }
            )
        return {
            "video_id": video_id,
            "frames": frames,
            "full_text": "\n".join(frame["text"] for frame in frames if frame["text"]),
        }


def _frame_confidence(frame: OCRFrame) -> float:
    items = frame["items"]
    if not items:
        return 0.0
    return round(sum(item["confidence"] for item in items) / len(items), 4)


def _text_similarity(left: str, right: str) -> float:
    normalized_left = " ".join(left.lower().split())
    normalized_right = " ".join(right.lower().split())
    return SequenceMatcher(None, normalized_left, normalized_right).ratio()


def add_temporal_ocr_data(
    result: OCRResult,
    groups: list[TemporalFrameGroup],
    group_similar_text: bool,
    similarity_threshold: float,
) -> OCRResult:
    recognized_by_name = {frame["frame"]: frame for frame in result["frames"]}
    compatible_frames: list[OCRFrame] = []
    raw_segments: list[OCRTextSegment] = []

    for group in groups:
        recognized = recognized_by_name.get(group.representative.name)
        if recognized is None:
            continue
        compatible_frames.append({**recognized, "skipped": False})
        for duplicate in group.source_frames[1:]:
            compatible_frames.append(
                {
                    "frame": duplicate.name,
                    "timestamp": timestamp_from_frame(duplicate),
                    "text": "",
                    "items": [],
                    "skipped": True,
                    "duplicate_of": group.representative.name,
                }
            )
        if recognized["text"]:
            raw_segments.append(
                {
                    "start": timestamp_from_frame(group.source_frames[0]),
                    "end": timestamp_from_frame(group.source_frames[-1]),
                    "text": recognized["text"],
                    "confidence": _frame_confidence(recognized),
                    "source_frames": [path.name for path in group.source_frames],
                }
            )

    compatible_frames.sort(key=lambda frame: frame["timestamp"])
    segments: list[OCRTextSegment] = []
    confidence_counts: list[int] = []
    for candidate in raw_segments:
        if (
            group_similar_text
            and segments
            and _text_similarity(segments[-1]["text"], candidate["text"])
            >= similarity_threshold
        ):
            current = segments[-1]
            count = confidence_counts[-1]
            current["end"] = candidate["end"]
            current["source_frames"].extend(candidate["source_frames"])
            current["confidence"] = round(
                (current["confidence"] * count + candidate["confidence"])
                / (count + 1),
                4,
            )
            if candidate["confidence"] > current["confidence"]:
                current["text"] = candidate["text"]
            confidence_counts[-1] = count + 1
        else:
            segments.append(candidate.copy())
            confidence_counts.append(1)

    return {
        "video_id": result["video_id"],
        "frames": compatible_frames,
        "full_text": "\n".join(segment["text"] for segment in segments),
        "text_segments": segments,
    }


def save_ocr_result(path: Path, result: OCRResult) -> None:
    write_json(path, result)
