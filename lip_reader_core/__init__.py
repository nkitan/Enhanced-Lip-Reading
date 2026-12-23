from __future__ import annotations

from .config import InferenceConfig, safe_resolve_child
from .decoding import collapse_repeats, smooth_predictions, top_k_confidence
from .metrics import (
    character_error_rate,
    corpus_word_error_rate,
    levenshtein_distance,
    word_error_rate,
)
from .models import (
    DEFAULT_VSR_MODEL_KEY,
    SOTA_VSR_MODELS,
    VsrModelSpec,
    list_vsr_models,
    resolve_vsr_model,
)
from .pipeline import (
    DEFAULT_VIDEO_ROOTS,
    SUPPORTED_VIDEO_EXTENSIONS,
    is_supported_video,
    normalize_transcript,
    resolve_video_path,
)

__all__ = [
    "DEFAULT_VSR_MODEL_KEY",
    "DEFAULT_VIDEO_ROOTS",
    "InferenceConfig",
    "SOTA_VSR_MODELS",
    "SUPPORTED_VIDEO_EXTENSIONS",
    "VsrModelSpec",
    "character_error_rate",
    "collapse_repeats",
    "corpus_word_error_rate",
    "is_supported_video",
    "levenshtein_distance",
    "list_vsr_models",
    "normalize_transcript",
    "resolve_video_path",
    "resolve_vsr_model",
    "safe_resolve_child",
    "smooth_predictions",
    "top_k_confidence",
    "word_error_rate",
]
