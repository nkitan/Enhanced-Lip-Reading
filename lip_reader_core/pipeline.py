from __future__ import annotations

import re
from pathlib import Path

SUPPORTED_VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm"})


def is_supported_video(path: Path) -> bool:
    """Return True if path has a supported video container extension."""
    return path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS


def normalize_transcript(text: str) -> str:
    """Normalize whitespace, casing, and punctuation for evaluation and display."""
    cleaned = re.sub(r"[^\w\s'-]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()
