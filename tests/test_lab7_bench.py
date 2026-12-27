"""Testy Lab 07. Niezależne wyniki, kompaktowe rekordy, remis i granice arytmetyki."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from safetensors.numpy import load, save

from examples.lab7 import bench as b


def expand(symbols):
    return np.eye(27, dtype=np.uint8)[symbols].reshape(-1, 243)


def answer(row, layers):
    """Prosta wersja licząca na liczbach Pythona bez tablic par i bez NumPy dot."""
    w, bias, head, offset = layers
    active = [i for i, x in enumerate(row) if x == 1]
    h = [max(0, int(c) + sum(int(line[j]) for j in active)) for line, c in zip(w, bias)]
    score = [int(c) + sum(int(a)*x for a, x in zip(line, h)) for line, c in zip(head, offset)]
    return score.index(max(score))


def extremes():
    # Każdy neuron osiąga 1270. Dwie wygrywające klasy remisują, potem wszystkie.
    w = np.full((64, 243), 127, np.int16)
    bias = np.full(64, 127, np.int16)
    head = np.full((3, 64), 127, np.int16)
    head[0] = -127
    offset = np.array([-8192, 8192, 8192], np.int16)
    yield (w, bias, head, offset), 1
    yield (-w, -bias, head, offset*0), 0
    yield (w, bias, -head, -offset), 0
    yield (w, bias, head, np.array([-8192, 8191, 8192], np.int16)), 2


class BenchmarkInputs(unittest.TestCase):
    def test_contract_guards_and_weights(self):
        symbols = np.full((2, 9), 26, np.uint8)
        x = expand(symbols)
        np.testing.assert_array_equal(b.encode_indices(x), symbols)
        for pos, byte in ((26, 0), (0, 1), (242, 255)):
            bad = x.copy()
            bad[0, pos] = byte
            with self.assertRaises(ValueError):
                b.validate(bad)
        for bad in (x[:, :9], x.astype(np.int8), x[:, :-1].copy(), symbols + 1):
            with self.assertRaises(ValueError):
                b.validate(bad)
        for name, value in (("0.weight", 127.5), ("1.weight", -128), ("0.bias", np.nan),
                            ("1.bias", 8193), ("0.bias", .5)):
            tensors = load((b.HERE / "weights.safetensors").read_bytes())
            tensors["layers." + name].flat[0] = value
            with self.assertRaises(ValueError):
                b.weights(save(tensors))

    def test_integer_graph_matches_marks_and_python(self):
        layers = b.weights((b.HERE / "weights.safetensors").read_bytes())
        session = b.ort_session(b.integer_graph(layers))
        original = b.FrameProgram.open(b.HERE / "marks.onnx")
        safe = b.FrameProgram.open(b.HERE / "marks.safetensors")
        for rows in b.datasets().values():
            x = np.ascontiguousarray(rows[::5][:41])
            target = np.array([answer(row, layers) for row in x], np.uint8)
            np.testing.assert_array_equal(b.oracle(x, layers), target)
            b.check("integer", session.run(None, {"input": x}), target)
            b.check("marks", original.run(x), target)
            b.check("safe", safe.run(x), target)
        for layers, label in extremes():
            graph = b.ort_session(b.integer_graph(layers))
            b.check("integer", graph.run(None, {"input": x}), np.full(len(x), label, np.uint8))

    def test_distributed_measurement_covers_both_abis_and_raw_timings(self):
        report = json.loads((b.HERE / "results.json").read_text("utf-8"))
        self.assertEqual(report["weights_sha256"], sha256((b.HERE / "weights.safetensors").read_bytes()).hexdigest())
        self.assertEqual(report["c_sha256"], sha256((b.HERE / "reference.c").read_text("utf-8").encode()).hexdigest())
        for model, path in (("marks", "marks.onnx"), ("indexed", "compact.onnx")):
            self.assertEqual(report["graphs"][model]["sha256"], sha256((b.HERE / path).read_bytes()).hexdigest())
        layers = b.weights((b.HERE / "weights.safetensors").read_bytes())
        for name, rows in b.datasets().items():
            stats = report["results"][name]
            self.assertEqual(stats["input_sha256"], sha256(rows).hexdigest())
            self.assertEqual(stats["output_sha256"], sha256(b.oracle(rows, layers)).hexdigest())
            for width in (9, 243):
                for entry in stats[str(width)]:
                    self.assertEqual(entry["trials"], b.TRIALS[entry["batch"]])
                    for values in entry["methods"].values():
                        self.assertEqual(len(values["times_ns"]), entry["trials"])
                        self.assertEqual(b.summary(values["times_ns"]), values)


@unittest.skipUnless(shutil.which("gcc"), "Do testów C potrzeba GCC.")
class NativeLab7(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.libraries = [b.compile_c(Path(tmp.name), portable) for portable in (False, True)]

    def native(self, library, layers):
        model = b.Native(library, layers)
        if os.name == "nt":
            import _ctypes
            self.addCleanup(_ctypes.FreeLibrary, model.lib._handle)
        return model

    def exercise(self, source, layers, expected):
        for library in self.libraries:
            model = self.native(library, layers)
            for x in (source, b.encode_indices(source)):
                out = b.outputs(len(x))
                for method in b.NATIVE[x.shape[1]]:
                    for batches in (1, len(x)):
                        for array in out:
                            array.fill(255)
                        model.bind(method, x, out, batches)()
                        b.check(method, out, expected)

    def test_guards_before_native_calls(self):
        layers = b.weights((b.HERE / "weights.safetensors").read_bytes())
        model = self.native(self.libraries[0], layers)
        rows = np.zeros((1, 9), np.uint8)
        with self.assertRaises(ValueError):
            model.bind("sparse", rows, b.outputs(1))
        with self.assertRaises(ValueError):
            model.bind("compact", rows, b.outputs(2))
        with self.assertRaises(ValueError):
            model.bind("compact", rows + 27, b.outputs(1))
        with self.assertRaises(ValueError):
            model.bind("dense", np.zeros((1, 243), np.uint8), b.outputs(1))

    def test_all_pairs_tail_and_uneven_batches(self):
        layers = b.weights((b.HERE / "weights.safetensors").read_bytes())
        ids = np.arange(27**2)
        symbols = np.column_stack([ids // 27, ids % 27]*4 + [ids % 27]).astype(np.uint8)
        x = np.vstack([expand(symbols), b.datasets()["audit"], b.datasets()["random"][:1025]])
        self.exercise(x, layers, b.oracle(x, layers))
        self.exercise(x[-1:], layers, np.array([answer(x[-1], layers)], np.uint8))

    def test_exact_ties_limits_and_negative_relu(self):
        x = expand(np.array([[0]*9, [26]*9, list(range(9))], np.uint8))
        for layers, expected in extremes():
            self.assertEqual([answer(row, layers) for row in x], [expected]*len(x))
            self.exercise(x, layers, np.full(len(x), expected, np.uint8))
