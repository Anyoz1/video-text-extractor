from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .utils import VideoTextExtractorError, remove_tree
from .video import ensure_ffmpeg

_FRAME_NUMBER = re.compile(r"raw_(\d{6})\.jpg$")


def extract_frames(video_path: Path, output_dir: Path, interval: float) -> list[Path]:
    ffmpeg = ensure_ffmpeg()
    remove_tree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_pattern = output_dir / "raw_%06d.jpg"
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        f"fps=1/{interval}",
        "-q:v",
        "2",
        str(raw_pattern),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        raise VideoTextExtractorError(
            f"Frame extraction failed for {video_path}: {exc.stderr.strip()}"
        ) from exc

    frames: list[Path] = []
    for raw_path in sorted(output_dir.glob("raw_*.jpg")):
        match = _FRAME_NUMBER.search(raw_path.name)
        if match is None:
            continue
        number = int(match.group(1))
        timestamp = (number - 1) * interval
        final_path = output_dir / f"frame_{number:06d}_{timestamp:.2f}.jpg"
        raw_path.replace(final_path)
        frames.append(final_path)
    return frames


def timestamp_from_frame(path: Path) -> float:
    try:
        return float(path.stem.rsplit("_", maxsplit=1)[1])
    except (IndexError, ValueError) as exc:
        raise VideoTextExtractorError(f"Invalid generated frame name: {path.name}") from exc

