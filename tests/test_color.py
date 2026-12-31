"""Sprawdzenie obu wersji klasyfikatora RGB i powtarzalności treningu."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnxruntime as ort
from safetensors.numpy import load_file

from aim_lang.core.runtime import infer, infer_onnx


MODELS = Path(__file__).resolve().parents[1] / "examples" / "models"
ORIGINALS = np.array([
    [0, 0, 0], [255, 255, 255], [255, 0, 0],
    [0, 255, 0], [0, 0, 255], [255, 255, 0],
])


def logits(weights, colors):
    features = colors.astype(np.float32) @ weights["layers.0.weight"].T
    activation = np.maximum(0, features + weights["layers.0.bias"])
    return activation @ weights["layers.1.weight"].T + weights["layers.1.bias"]


def held_out():
    # Jeden kanał oddalony od wzorca o ponad 100 wyklucza próbki treningowe i walidacyjne.
    rng = np.random.default_rng(6004)
    labels = np.repeat(np.arange(6), 64)
    noise = rng.integers(0, 81, size=(len(labels), 3))
    noise[np.arange(len(labels)), np.arange(len(labels)) % 3] = rng.integers(101, 111, len(labels))
    return np.abs(ORIGINALS[labels] - noise), labels


class ColorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = load_file(str(MODELS / "color.safetensors"))

    def test_primary_colors_and_tensor_shapes(self):
        self.assertEqual({name: w.shape for name, w in self.weights.items()}, {
            "layers.0.weight": (12, 3), "layers.0.bias": (12,),
            "layers.1.weight": (6, 12), "layers.1.bias": (6,),
        })
        for w in self.weights.values():
            self.assertEqual(w.dtype, np.float32)
            self.assertTrue(np.isfinite(w).all())
        np.testing.assert_array_equal(logits(self.weights, ORIGINALS).argmax(1), np.arange(6))

    def test_unseen_noisy_colors(self):
        rgb, expected = held_out()
        predictions = logits(self.weights, rgb).argmax(1)
        self.assertGreaterEqual(np.mean(predictions == expected), 0.99)

    def test_compiled_program_matches_classifier_on_held_out_colors(self):
        rgb, _ = held_out()
        names = ["czarny", "biały", "czerwony", "zielony", "niebieski", "żółty"]
        labels = logits(self.weights, rgb).argmax(1)
        expected = "".join(names[label] + "\n" for label in labels).encode()
        data = rgb.astype(np.uint8).tobytes()
        weights = load_file(str(MODELS.parent / "color.safetensors"))
        self.assertEqual(infer(weights, data), expected)
        self.assertEqual(infer_onnx(MODELS.parent / "color.onnx", data), expected)

    def test_hybrid_predictions_and_abstentions_on_held_out_colors(self):
        rgb, labels = held_out()
        linear = load_file(str(MODELS / "color_alt.safetensors"))
        raw = rgb.astype(np.float32) @ linear["layers.0.weight"].T + linear["layers.0.bias"]

        def distribution(scores):
            exp = np.exp(scores.astype(np.float64) - scores.max(axis=1, keepdims=True))
            return exp / exp.sum(axis=1, keepdims=True)

        mean = (distribution(raw) + distribution(logits(self.weights, rgb))) / 2
        scores = np.floor(100 * mean.max(axis=1) + 0.5).astype(int)
        for threshold, count in [(70, 349), (80, 197), (90, 115)]:
            mask = scores >= threshold
            self.assertEqual(mask.sum(), count)
            np.testing.assert_array_equal(mean.argmax(axis=1)[mask], labels[mask])
        names = ["czarny", "biały", "czerwony", "zielony", "niebieski", "żółty"]
        expected = "".join(
            f"{names[i] if score >= 80 else 'nie wiem'} {score}%\n"
            for i, score in zip(labels, scores, strict=True)
        ).encode()
        data = rgb.astype(np.uint8).tobytes()
        weights = load_file(str(MODELS.parent / "hybrid.safetensors"))
        self.assertEqual(infer(weights, data), expected)
        self.assertEqual(infer_onnx(MODELS.parent / "hybrid.onnx", data), expected)

    def test_onnx_matches_safetensors(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(MODELS / "color.onnx"), options,
                                       providers=["CPUExecutionProvider"])
        rgb = np.vstack((ORIGINALS, held_out()[0])).astype(np.float32)
        actual = []
        for row in rgb:
            scores, = session.run(["output"], {"input": row[None, :]})
            self.assertEqual(scores.shape, (1, 6))
            actual.append(scores[0])
        np.testing.assert_allclose(actual, logits(self.weights, rgb), rtol=1e-5, atol=3e-6)

    def test_retrain_in_temporary_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = shutil.copy(MODELS / "train_color.py", tmp)
            subprocess.run(
                [sys.executable, script, "--output-dir", "result"],
                cwd=tmp, capture_output=True, check=True, timeout=30,
            )
            result = Path(tmp) / "result"
            self.assertTrue((result / "color.onnx").is_file())
            rebuilt = load_file(str(result / "color.safetensors"))
            self.assertEqual(rebuilt.keys(), self.weights.keys())
            for name in self.weights:
                np.testing.assert_allclose(rebuilt[name], self.weights[name], rtol=1e-5, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
