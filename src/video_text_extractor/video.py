from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .utils import VideoTextExtractorError, require_executable

VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".avi", ".webm"})
_INSTALL_HINT = "Install the system ffmpeg package and run the command again."


def validate_video(path: Path) -> Path:
    if not path.exists():
        raise VideoTextExtractorError(f"Input video does not exist: {path}")
    if not path.is_file():
        raise VideoTextExtractorError(f"Input is not a file: {path}")
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        supported = ", ".join(sorted(VIDEO_EXTENSIONS))
        raise VideoTextExtractorError(
            f"Unsupported video format '{path.suffix}'. Supported: {supported}"
        )
    return path


def ensure_ffmpeg() -> str:
    return require_executable("ffmpeg", _INSTALL_HINT)


def get_duration(path: Path) -> float:
    ffprobe = require_executable(
        "ffprobe", "Install the system ffmpeg package, which includes ffprobe."
    )
    command = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        payload = json.loads(completed.stdout)
        return round(float(payload["format"]["duration"]), 3)
    except (subprocess.CalledProcessError, KeyError, ValueError, json.JSONDecodeError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise VideoTextExtractorError(
            f"Could not determine video duration for {path}: {detail.strip()}"
        ) from exc


def discover_videos(folder: Path) -> list[Path]:
    if not folder.exists() or not folder.is_dir():
        raise VideoTextExtractorError(f"Input folder does not exist: {folder}")
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )

