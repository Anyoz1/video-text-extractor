from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageStat

from .utils import VideoTextExtractorError


@dataclass(slots=True)
class TemporalFrameGroup:
    representative: Path
    source_frames: list[Path]


def individual_frame_groups(frame_paths: list[Path]) -> list[TemporalFrameGroup]:
    return [TemporalFrameGroup(path, [path]) for path in frame_paths]


def group_similar_frames(
    frame_paths: list[Path], threshold: float
) -> list[TemporalFrameGroup]:
    groups: list[TemporalFrameGroup] = []
    previous_candidate: Image.Image | None = None
    for frame_path in frame_paths:
        try:
            with Image.open(frame_path) as image:
                sample = image.convert("L").resize((64, 64))
        except OSError as exc:
            raise VideoTextExtractorError(
                f"Could not read frame for deduplication: {frame_path}: {exc}"
            ) from exc
        if previous_candidate is not None:
            difference = ImageStat.Stat(
                ImageChops.difference(previous_candidate, sample)
            ).mean[0]
            if difference / 255.0 < threshold:
                print(f"Skipped duplicate frame: {frame_path.name}", flush=True)
                groups[-1].source_frames.append(frame_path)
                continue
        groups.append(TemporalFrameGroup(frame_path, [frame_path]))
        previous_candidate = sample
    return groups


def preprocess_frames(frame_paths: list[Path], mode: str) -> list[Path]:
    if mode == "none" or not frame_paths:
        return frame_paths
    output_dir = frame_paths[0].parent / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    processed: list[Path] = []
    for frame_path in frame_paths:
        try:
            with Image.open(frame_path) as source:
                image = source.convert("L")
                scale = 2 if mode == "basic" else 3
                image = image.resize(
                    (image.width * scale, image.height * scale),
                    Image.Resampling.LANCZOS,
                )
                if mode == "basic":
                    image = ImageEnhance.Contrast(image).enhance(1.5)
                    image = image.filter(ImageFilter.SHARPEN)
                else:
                    image = image.filter(ImageFilter.MedianFilter(size=3))
                    image = ImageEnhance.Contrast(image).enhance(2.0)
                    image = image.point(lambda value: 255 if value >= 150 else 0)
                output_path = output_dir / frame_path.name
                image.save(output_path, format="JPEG", quality=95)
                processed.append(output_path)
        except OSError as exc:
            raise VideoTextExtractorError(
                f"Could not preprocess frame {frame_path}: {exc}"
            ) from exc
    return processed
