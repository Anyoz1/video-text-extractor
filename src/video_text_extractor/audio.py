from __future__ import annotations

import subprocess
from pathlib import Path

from .utils import VideoTextExtractorError
from .video import ensure_ffmpeg


def extract_audio(video_path: Path, output_path: Path) -> Path:
    ffmpeg = ensure_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        raise VideoTextExtractorError(
            f"Audio extraction failed for {video_path}: {exc.stderr.strip()}"
        ) from exc
    return output_path

