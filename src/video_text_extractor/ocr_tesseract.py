from __future__ import annotations

import subprocess
from pathlib import Path

from .frames import timestamp_from_frame
from .schema import OCRFrame, OCRItem, OCRResult
from .utils import VideoTextExtractorError, require_executable

_LANGUAGE_MAP = {
    "kk": "kaz",
    "kz": "kaz",
    "kaz": "kaz",
    "ru": "rus",
    "rus": "rus",
    "en": "eng",
    "eng": "eng",
}


class TesseractTextRecognizer:
    def __init__(self, languages: tuple[str, ...], psm: int) -> None:
        self._executable = require_executable(
            "tesseract",
            "Install Tesseract OCR and the required language data packages.",
        )
        self._languages = tuple(_LANGUAGE_MAP.get(lang.lower(), lang) for lang in languages)
        self._psm = psm
        self._validate_languages()

    def _validate_languages(self) -> None:
        try:
            completed = subprocess.run(
                [self._executable, "--list-langs"],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            raise VideoTextExtractorError(
                f"Could not list Tesseract languages: {exc.stderr.strip()}"
            ) from exc
        available = {
            line.strip()
            for line in completed.stdout.splitlines()
            if line.strip() and not line.startswith("List of available languages")
        }
        missing = [language for language in self._languages if language not in available]
        if missing:
            language = missing[0]
            raise VideoTextExtractorError(
                f"Missing Tesseract language data: {language}.\n"
                f"On Arch install:\nsudo pacman -S tesseract-data-{language}"
            )

    def _recognize_frame(self, frame_path: Path) -> tuple[str, list[OCRItem]]:
        command = [
            self._executable,
            str(frame_path),
            "stdout",
            "-l",
            "+".join(self._languages),
            "--psm",
            str(self._psm),
            "tsv",
        ]
        try:
            completed = subprocess.run(
                command, check=True, capture_output=True, text=True
            )
        except subprocess.CalledProcessError as exc:
            raise VideoTextExtractorError(
                f"Tesseract OCR failed for {frame_path}: {exc.stderr.strip()}"
            ) from exc

        items: list[OCRItem] = []
        for line in completed.stdout.splitlines()[1:]:
            columns = line.split("\t", maxsplit=11)
            if len(columns) != 12:
                continue
            text = columns[11].strip()
            try:
                confidence = float(columns[10])
            except ValueError:
                continue
            if text and confidence >= 0:
                items.append(
                    {"text": text, "confidence": round(confidence / 100.0, 4)}
                )
        return " ".join(item["text"] for item in items), items

    def recognize(self, frame_paths: list[Path], video_id: str) -> OCRResult:
        from tqdm import tqdm

        frames: list[OCRFrame] = []
        for frame_path in tqdm(frame_paths, desc="OCR frames", unit="frame"):
            text, items = self._recognize_frame(frame_path)
            frames.append(
                {
                    "frame": frame_path.name,
                    "timestamp": timestamp_from_frame(frame_path),
                    "text": text,
                    "items": items,
                }
            )
        return {
            "video_id": video_id,
            "frames": frames,
            "full_text": "\n".join(frame["text"] for frame in frames if frame["text"]),
        }
