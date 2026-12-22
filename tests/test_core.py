from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from lip_reader_core import (
    InferenceConfig,
    character_error_rate,
    collapse_repeats,
    is_supported_video,
    levenshtein_distance,
    normalize_transcript,
    resolve_vsr_model,
    safe_resolve_child,
    smooth_predictions,
    top_k_confidence,
    word_error_rate,
)


class LipReaderCoreTests(unittest.TestCase):
    def test_inference_config_validation(self) -> None:
        cfg = InferenceConfig(
            model_dir=Path("lip_reader_ai/models"),
            landmarks_path=Path("lip_reader_ai/shape_predictor_68_face_landmarks.dat"),
        )
        self.assertEqual(cfg.device, "cpu")
        with self.assertRaises(ValueError):
            InferenceConfig(Path("m"), Path("l"), device="tpu")
        with self.assertRaises(ValueError):
            InferenceConfig(Path("m"), Path("l"), top_k=0)

    def test_safe_resolve_child_blocks_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ok = safe_resolve_child(base, "clips/sample.mp4")
            self.assertTrue(str(ok).startswith(str(base.resolve())))
            with self.assertRaises(ValueError):
                safe_resolve_child(base, "../etc/passwd")

    def test_metrics_wer_and_cer(self) -> None:
        self.assertEqual(levenshtein_distance(["a", "b"], ["a", "c"]), 1)
        self.assertEqual(word_error_rate("hello world", "hello world"), 0.0)
        self.assertAlmostEqual(word_error_rate("hello world", "hello there"), 0.5)
        self.assertEqual(character_error_rate("cat", "cat"), 0.0)
        self.assertAlmostEqual(character_error_rate("cat", "car"), 1 / 3)

    def test_video_and_transcript_helpers(self) -> None:
        self.assertTrue(is_supported_video(Path("clip.MP4")))
        self.assertFalse(is_supported_video(Path("script.py")))
        self.assertEqual(normalize_transcript("  Hello,   WORLD!! "), "hello world")

    def test_sota_vsr_model_registry(self) -> None:
        spec = resolve_vsr_model()
        self.assertEqual(spec.key, "auto-avsr")
        vallr = resolve_vsr_model("vallr")
        self.assertEqual(vallr.family, "VALLR")
        with self.assertRaises(ValueError):
            resolve_vsr_model("nonexistent-model")

    def test_decoding_and_temporal_smoothing(self) -> None:
        self.assertEqual(
            collapse_repeats(["h", "h", "<blank>", "h", "i", "i"]),
            ["h", "h", "i"],
        )
        smoothed = smooth_predictions(["hello", "hello", "help", "hello", "hello"], window=3, min_votes=2)
        self.assertEqual(smoothed[-1], "hello")
        top = top_k_confidence(["a", "b", "c"], [0.2, 0.7, 0.1], k=2)
        self.assertEqual(top, [("b", 0.7), ("a", 0.2)])


if __name__ == "__main__":
    unittest.main()
