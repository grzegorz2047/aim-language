"""Sprawdzenie specjalizacji Lab 07 bez uruchamiania pomiaru czasu."""
import json
import unittest

import numpy as np
import onnx
import onnxruntime as ort
from safetensors.numpy import load, save

from examples.lab7 import ogonek
from examples.lab7.compact import HERE, checked, compact, pack


def session(blob, scores=False):
    model = onnx.load_model_from_string(blob)
    if scores:
        model.graph.output.append(onnx.helper.make_tensor_value_info(
            "scores", onnx.TensorProto.FLOAT, ["B", 3]))
    onnx.checker.check_model(model, full_check=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])


class CompactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = (HERE / "weights.safetensors").read_bytes()
        cls.source = session((HERE / "marks.onnx").read_bytes())
        cls.published = session((HERE / "compact.onnx").read_bytes())
        cls.variants = [session(compact(cls.weights, paired=paired), scores=True)
                        for paired in (False, True)]

    def compare(self, windows):
        # Odniesienie całkowitoliczbowe sprawdza każdą sumę, także dla klas przegranych.
        params = {name: x.astype(np.int32) for name, x in load(self.weights).items()}
        for start in range(0, len(windows), 256):
            x = checked(windows[start:start+256])
            one_hot = np.eye(27, dtype=np.uint8)[x].reshape(-1, 243)
            expected = self.source.run(None, {"input": one_hot})
            z = one_hot.astype(np.int32) @ params["layers.0.weight"].T + params["layers.0.bias"]
            scores = np.maximum(0, z) @ params["layers.1.weight"].T + params["layers.1.bias"]
            np.testing.assert_array_equal(expected[0][:, 0], np.argmax(scores, axis=1))
            for model in [self.published, *self.variants]:
                result = model.run(None, {"input": x})
                for actual, ref in zip(result, expected):
                    np.testing.assert_array_equal(actual, ref, strict=True)
                if len(result) == 4:
                    np.testing.assert_array_equal(result[3], scores)

    def test_all_pairs_and_last_column(self):
        pairs = np.indices((27, 27), dtype=np.uint8).reshape(2, -1).T
        x = np.full((4, 27**2, 9), 26, np.uint8)
        for i in range(4):
            x[i, :, 2*i:2*i+2] = pairs
        last = np.zeros((27, 9), np.uint8)
        last[:, 8] = np.arange(27)
        self.compare(np.vstack([x.reshape(-1, 9), last]))

    def test_random_and_real_text(self):
        self.compare(np.random.default_rng(707).integers(27, size=(2048, 9), dtype=np.uint8))
        for text in ("Z", "Zazolc gesla jazn.", (HERE / "audit.txt").read_text("utf-8")):
            indices, positions = ogonek.encode_indices(text)
            rows, original_positions = ogonek.encode(text)
            self.assertEqual(positions, original_positions)
            np.testing.assert_array_equal(pack(rows), indices, strict=True)
            self.compare(indices)

    def test_tied_classes_and_largest_allowed_scores(self):
        params = load(self.weights)
        for k, v in params.items():
            if k.startswith("layers."):
                v.fill(8192 if k == "layers.1.bias" else 127)
        x = np.full((1, 9), 26, np.uint8)
        for paired in (False, True):
            model = session(compact(save(params), paired=paired), scores=True)
            out, length, status, scores = model.run(None, {"input": x})
            np.testing.assert_array_equal(scores, [[10330752]*3])
            self.assertEqual((out.item(), length.item(), status.item()), (0, 1, 0))

    def test_invalid_inputs_before_inference(self):
        for x in (np.zeros((1, 9), np.int32), np.zeros((0, 9), np.uint8),
                  np.zeros((1, 8), np.uint8), np.full((1, 9), 27, np.uint8)):
            with self.assertRaises(ValueError):
                checked(x)
        for pair in ((0, 0), (1, 1), (2, 0), (255, 2)):
            rows = np.zeros((2, 243), np.uint8)
            rows[:, ::27] = 1
            rows[1, 216:218] = pair
            with self.assertRaises(ValueError):
                pack(rows)

    def test_invalid_weights_and_mislabeled_columns(self):
        for value in (np.nan, 0.125, -128):
            params = load(self.weights)
            params["layers.0.weight"][0, 1] = value
            with self.assertRaises(ValueError):
                compact(save(params))
        params = load(self.weights)
        contract = json.loads(params["aim.contract"].tobytes())
        contract["classifier"]["features"].reverse()
        params["aim.contract"] = np.frombuffer(json.dumps(contract).encode(), dtype=np.uint8)
        with self.assertRaises(ValueError):
            compact(save(params))


if __name__ == "__main__":
    unittest.main()
