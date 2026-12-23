from __future__ import annotations

from collections.abc import Sequence


def levenshtein_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Compute edit distance between two sequences using O(min(m, n)) memory."""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    previous = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start=1):
        current = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + cost,
                )
            )
        previous = current
    return previous[-1]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER) between reference and hypothesis text."""
    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return levenshtein_distance(ref_words, hyp_words) / len(ref_words)


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (CER) ignoring leading/trailing whitespace."""
    ref_chars = list(reference.strip().lower())
    hyp_chars = list(hypothesis.strip().lower())
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return levenshtein_distance(ref_chars, hyp_chars) / len(ref_chars)


def corpus_word_error_rate(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> float:
    """Compute micro-averaged WER across aligned reference/hypothesis pairs."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have equal length")
    total_edits = 0
    total_words = 0
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        ref_words = reference.lower().split()
        hyp_words = hypothesis.lower().split()
        total_words += len(ref_words)
        total_edits += levenshtein_distance(ref_words, hyp_words)
    if total_words == 0:
        return 0.0 if total_edits == 0 else 1.0
    return total_edits / total_words
