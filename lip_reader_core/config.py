from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class InferenceConfig:
    """Immutable configuration for lip-reading inference."""

    model_dir: Path
    landmarks_path: Path
    device: str = "cpu"
    top_k: int = 5
    max_video_mb: int = 100

    def __post_init__(self) -> None:
        if self.top_k < 1 or self.top_k > 50:
            raise ValueError("top_k must be between 1 and 50")
        if self.max_video_mb < 1 or self.max_video_mb > 1024:
            raise ValueError("max_video_mb must be between 1 and 1024")
        if self.device not in {"cpu", "cuda", "mps"}:
            raise ValueError(f"unsupported device: {self.device}")


def safe_resolve_child(base_dir: Path, relative_path: str) -> Path:
    """Resolve a relative path inside base_dir, rejecting traversal attempts."""
    if not relative_path or relative_path.strip() == "":
        raise ValueError("relative_path must not be empty")
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / relative_path).resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"path escapes base directory: {relative_path}") from exc
    return candidate
