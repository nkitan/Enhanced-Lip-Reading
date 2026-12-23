from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path

from .config import safe_resolve_child

SUPPORTED_VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm"})
DEFAULT_VIDEO_ROOTS = ("word_videos", "media/uploaded_word_videos")


def is_supported_video(path: Path | str) -> bool:
    """Return True if path has a supported video container extension."""
    return Path(path).suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS


def normalize_transcript(text: str) -> str:
    """Normalize whitespace, casing, and punctuation for evaluation and display."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = normalized.replace("\u2019", "'").replace("\u2018", "'")
    cleaned = re.sub(r"[^\w\s'-]", " ", normalized)
    return re.sub(r"\s+", " ", cleaned).strip()


def resolve_video_path(
    relative_path: str,
    base_dir: Path | None = None,
    allowed_roots: Sequence[str] = DEFAULT_VIDEO_ROOTS,
) -> Path:
    """Resolve an uploaded/recorded video path confined to known video roots."""
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError("relative_path must be a non-empty string")
    candidate = Path(relative_path)
    if candidate.is_absolute():
        raise ValueError(f"video path must be relative: {relative_path}")
    base = (base_dir if base_dir is not None else Path.cwd()).resolve()
    for root_rel in allowed_roots:
        root_path = Path(root_rel)
        try:
            sub_path = candidate.relative_to(root_path)
        except ValueError:
            continue
        return safe_resolve_child(base / root_path, str(sub_path))
    joined = ", ".join(sorted(allowed_roots))
    raise ValueError(f"video path must be under one of: {joined}")
