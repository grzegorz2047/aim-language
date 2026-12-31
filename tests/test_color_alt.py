"""Sprawdzenie drugiego klasyfikatora RGB i trybu treningu --alt."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from safetensors.numpy import load_file

from aim_lang.core.models import load_model


MODELS = Path(__file__).resolve().parents[1] / "examples" / "models"
ALT = "color_alt.safetensors"


class AlternateColorTests(unittest.TestCase):
    def test_linear_model_on_clean_and_unseen_samples(self):
        (w, bias), = load_model(MODELS / ALT)
        self.assertEqual(w.shape, (6, 3))
        self.assertEqual(bias.shape, (6,))
        colors = np.array([
            [0, 0, 0], [255, 255, 255], [255, 0, 0],
            [0, 255, 0], [0, 0, 255], [255, 255, 0],
        ])
        clean = colors.astype(np.float32) @ w.T + bias
        np.testing.assert_array_equal(clean.argmax(1), np.arange(6))

        # W treningu i walidacji żaden kanał nie odbiegał od wzorca o ponad 100.
        rng = np.random.default_rng(6004)
        labels = np.repeat(np.arange(6), 64)
        channel = np.arange(len(labels)) % 3
        noise = rng.integers(0, 81, size=(len(labels), 3))
        noise[np.arange(len(labels)), channel] = rng.integers(101, 111, len(labels))
        rgb = np.abs(colors[labels] - noise).astype(np.float32)
        self.assertGreaterEqual(np.mean((rgb @ w.T + bias).argmax(1) == labels), 0.99)

    def test_alt_training_preserves_existing_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = shutil.copy(MODELS / "train_color.py", tmp)
            directory = Path(tmp) / "result"
            directory.mkdir()
            # Inna zawartość pozwala wykryć nawet ponowny zapis tych samych modeli.
            previous = {"color.onnx": b"original onnx", "color.safetensors": b"original weights"}
            for name, data in previous.items():
                (directory / name).write_bytes(data)
            subprocess.run(
                [sys.executable, script, "--alt", "--output-dir", "result"],
                cwd=tmp, capture_output=True, check=True, timeout=30,
            )
            self.assertEqual({p.name for p in directory.iterdir()}, set(previous) | {ALT})
            for name, data in previous.items():
                self.assertEqual((directory / name).read_bytes(), data)
            rebuilt = load_file(str(directory / ALT))
            stored = load_file(str(MODELS / ALT))
            self.assertEqual(rebuilt.keys(), stored.keys())
            for name in stored:
                np.testing.assert_allclose(rebuilt[name], stored[name], rtol=1e-5, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
