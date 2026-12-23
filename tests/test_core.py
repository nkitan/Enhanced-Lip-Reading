from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from lip_reader_core import (
    DEFAULT_VSR_MODEL_KEY,
    InferenceConfig,
    character_error_rate,
    collapse_repeats,
    corpus_word_error_rate,
    is_supported_video,
    levenshtein_distance,
    list_vsr_models,
    normalize_transcript,
    resolve_video_path,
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
        with self.assertRaises(ValueError):
            InferenceConfig(Path("m"), Path("l"), top_k=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            InferenceConfig(Path("m"), Path("l"), max_video_mb=0)
        with self.assertRaises(ValueError):
            InferenceConfig(Path("m"), Path("l"), max_video_mb=1025)

    def test_safe_resolve_child_blocks_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ok = safe_resolve_child(base, "clips/sample.mp4")
            self.assertTrue(str(ok).startswith(str(base.resolve())))
            with self.assertRaises(ValueError):
                safe_resolve_child(base, "../etc/passwd")
            with self.assertRaises(ValueError):
                safe_resolve_child(base, "/etc/passwd")
            with self.assertRaises(ValueError):
                safe_resolve_child(base, "nested/../../outside.txt")
            with self.assertRaises(ValueError):
                safe_resolve_child(base, "")
            with self.assertRaises(ValueError):
                safe_resolve_child(base, "bad\x00name")

    def test_safe_resolve_child_blocks_symlink_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            base.mkdir()
            outside = root / "outside.txt"
            outside.write_text("secret")
            link = base / "escape.txt"
            try:
                link.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("symlinks not supported on this platform")
            with self.assertRaises(ValueError):
                safe_resolve_child(base, "escape.txt")

    def test_metrics_wer_and_cer(self) -> None:
        self.assertEqual(levenshtein_distance(["a", "b"], ["a", "c"]), 1)
        self.assertEqual(word_error_rate("hello world", "hello world"), 0.0)
        self.assertAlmostEqual(word_error_rate("hello world", "hello there"), 0.5)
        self.assertEqual(word_error_rate("", ""), 0.0)
        self.assertEqual(word_error_rate("", "extra"), 1.0)
        self.assertEqual(character_error_rate("cat", "cat"), 0.0)
        self.assertAlmostEqual(character_error_rate("cat", "car"), 1 / 3)
        self.assertEqual(character_error_rate("", ""), 0.0)
        self.assertEqual(character_error_rate("", "x"), 1.0)

    def test_corpus_word_error_rate(self) -> None:
        self.assertEqual(corpus_word_error_rate(["a b", "c d"], ["a b", "c x"]), 0.25)
        self.assertEqual(corpus_word_error_rate([], []), 0.0)
        with self.assertRaises(ValueError):
            corpus_word_error_rate(["a"], [])

    def test_video_and_transcript_helpers(self) -> None:
        self.assertTrue(is_supported_video(Path("clip.MP4")))
        self.assertTrue(is_supported_video("clip.webm"))
        self.assertFalse(is_supported_video(Path("script.py")))
        self.assertFalse(is_supported_video(Path("README")))
        self.assertEqual(normalize_transcript("  Hello,   WORLD!! "), "hello world")
        self.assertEqual(normalize_transcript("Don\u2019t  stop"), "don't stop")
        self.assertEqual(normalize_transcript("ＦＵＬＬ width"), "full width")
        with self.assertRaises(TypeError):
            normalize_transcript(None)  # type: ignore[arg-type]

    def test_resolve_video_path_confinement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            upload = base / "media" / "uploaded_word_videos"
            upload.mkdir(parents=True)
            clip = upload / "clip.mp4"
            clip.write_bytes(b"x")
            resolved = resolve_video_path("media/uploaded_word_videos/clip.mp4", base_dir=base)
            self.assertEqual(resolved, clip.resolve())
            for bad in (
                "../etc/passwd",
                "word_videos/../../etc/passwd",
                "configs/lrw_snv1x_tcn1x.json",
                "/etc/passwd",
                "",
            ):
                with self.assertRaises(ValueError):
                    resolve_video_path(bad, base_dir=base)
            # Prefix must be a full path component, not just a string prefix.
            with self.assertRaises(ValueError):
                resolve_video_path("word_videos_evil/clip.mp4", base_dir=base)

    def test_sota_vsr_model_registry(self) -> None:
        spec = resolve_vsr_model()
        self.assertEqual(spec.key, DEFAULT_VSR_MODEL_KEY)
        self.assertEqual(resolve_vsr_model("   ").key, DEFAULT_VSR_MODEL_KEY)
        vallr = resolve_vsr_model("vallr")
        self.assertEqual(vallr.family, "VALLR")
        with self.assertRaises(ValueError):
            resolve_vsr_model("nonexistent-model")
        with self.assertRaises(ValueError):
            resolve_vsr_model(123)  # type: ignore[arg-type]
        recommended = list_vsr_models(recommended_only=True)
        self.assertTrue(recommended)
        self.assertTrue(all(model.recommended for model in recommended))
        keys = [model.key for model in list_vsr_models()]
        self.assertEqual(keys, sorted(keys))

    def test_decoding_and_temporal_smoothing(self) -> None:
        self.assertEqual(
            collapse_repeats(["h", "h", "<blank>", "h", "i", "i"]),
            ["h", "h", "i"],
        )
        with self.assertRaises(ValueError):
            collapse_repeats(["a"], blank="")
        smoothed = smooth_predictions(
            ["hello", "hello", "help", "hello", "hello"], window=3, min_votes=2
        )
        self.assertEqual(smoothed[-1], "hello")
        self.assertEqual(smooth_predictions([], window=3), [])
        self.assertEqual(smooth_predictions(["", "  "], window=2), ["", ""])
        with self.assertRaises(ValueError):
            smooth_predictions(["a"], window=2, min_votes=3)
        with self.assertRaises(ValueError):
            smooth_predictions([1], window=2)  # type: ignore[list-item]
        top = top_k_confidence(["a", "b", "c"], [0.2, 0.7, 0.1], k=2)
        self.assertEqual(top, [("b", 0.7), ("a", 0.2)])
        self.assertEqual(top_k_confidence(["a"], [-1.0], k=5), [("a", -1.0)])
        with self.assertRaises(ValueError):
            top_k_confidence(["a"], [float("nan")])
        with self.assertRaises(ValueError):
            top_k_confidence(["a", "b"], [1.0])
        with self.assertRaises(ValueError):
            top_k_confidence(["a"], [1.0], k=0)


if __name__ == "__main__":
    unittest.main()
