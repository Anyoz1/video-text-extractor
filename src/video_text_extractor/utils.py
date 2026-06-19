from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any


class VideoTextExtractorError(RuntimeError):
    """Expected, user-facing processing error."""


def require_executable(name: str, install_hint: str) -> str:
    executable = shutil.which(name)
    if executable is None:
        raise VideoTextExtractorError(
            f"Required executable '{name}' was not found in PATH. {install_hint}"
        )
    return executable


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary.replace(path)


def read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise VideoTextExtractorError(f"Could not read JSON file {path}: {exc}") from exc


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def remove_tree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
