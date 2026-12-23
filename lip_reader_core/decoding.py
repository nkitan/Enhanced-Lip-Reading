from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence


def smooth_predictions(
    predictions: Sequence[str],
    window: int = 5,
    min_votes: int = 2,
) -> list[str]:
    """Apply majority-vote temporal smoothing to reduce frame-level flicker."""
    if window < 1:
        raise ValueError("window must be >= 1")
    if min_votes < 1:
        raise ValueError("min_votes must be >= 1")
    if min_votes > window:
        raise ValueError("min_votes must be <= window")
    if any(not isinstance(prediction, str) for prediction in predictions):
        raise ValueError("predictions must contain only strings")
    if not predictions:
        return []

    smoothed: list[str] = []
    for idx in range(len(predictions)):
        start = max(0, idx - window + 1)
        span = predictions[start : idx + 1]
        counts = Counter(p for p in span if p.strip())
        if not counts:
            smoothed.append("")
            continue
        label, votes = counts.most_common(1)[0]
        if votes >= min_votes or len(span) < min_votes:
            smoothed.append(label)
        elif smoothed:
            smoothed.append(smoothed[-1])
        else:
            smoothed.append(label)
    return smoothed


def collapse_repeats(tokens: Sequence[str], blank: str = "<blank>") -> list[str]:
    """Standard CTC greedy collapse: merge adjacent duplicates and drop blanks."""
    if not isinstance(blank, str) or blank == "":
        raise ValueError("blank token must be a non-empty string")
    out: list[str] = []
    prev: str | None = None
    for tok in tokens:
        if tok == blank:
            prev = None
            continue
        if tok != prev:
            out.append(tok)
            prev = tok
    return out


def top_k_confidence(
    labels: Sequence[str],
    scores: Sequence[float],
    k: int = 5,
) -> list[tuple[str, float]]:
    """Return top-k (label, probability) pairs sorted by descending score."""
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have equal length")
    if k < 1:
        raise ValueError("k must be >= 1")
    if any(not math.isfinite(score) for score in scores):
        raise ValueError("scores must be finite numbers")
    paired = sorted(zip(labels, scores, strict=True), key=lambda item: item[1], reverse=True)
    return [(label, float(score)) for label, score in paired[:k]]
