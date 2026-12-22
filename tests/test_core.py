from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from lip_reader_core import (
    InferenceConfig,
    character_error_rate,
    is_supported_video,
    levenshtein_distance,
    normalize_transcript,
    safe_resolve_child,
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


if __name__ == "__main__":
    unittest.main()
