"""Import, diagnostyka i zgodność klasyfikatorów w gotowym programie AIM."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnxruntime as ort
from safetensors.numpy import load, save

from aim_lang.core.compiler import CompileError, compile_source
from aim_lang.core.models import load_model
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.runtime import infer


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
RGB = 'model rgb from "examples/models/color.safetensors"\n'


def session(blob):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(blob, options, providers=["CPUExecutionProvider"])


class ModelTests(unittest.TestCase):
    def test_import_the_same_network_from_both_formats(self):
        source = (EXAMPLES / "color.aim").read_text(encoding="utf-8")
        original = load((EXAMPLES / "color.safetensors").read_bytes())
        for suffix in ("safetensors", "onnx"):
            code = source.replace("color.safetensors", "color." + suffix)
            weights = compile_source(code, base_dir=EXAMPLES)
            self.assertEqual(weights.keys(), original.keys())
            for key, tensor in weights.items():
                np.testing.assert_array_equal(tensor, original[key])
            compiled = load(save(weights))
            model = session(export_onnx(compiled))
            samples = [9, 13, 24, 233, 245, 226, 230, 32, 55,
                       36, 210, 48, 42, 71, 238, 240, 211, 45]
            colors = "czarny\nbiały\nczerwony\nzielony\nniebieski\nżółty\n"
            for data, expected in (([], ""), (samples, colors), ([127], "Brakuje składowych RGB\n"),
                                   (samples + [10, 23], colors + "Brakuje składowych RGB\n")):
                with self.subTest(suffix=suffix, data=data):
                    self.assertEqual(infer(compiled, bytes(data)), expected.encode())
                    out, status = model.run(None, {"input": np.array(data, np.uint8)})
                    self.assertEqual((out.tobytes(), status.item()), (expected.encode(), 0))

    def test_weight_sharing_and_editing_after_compilation(self):
        source = RGB + 'print rgb(255,0,0) print rgb(0,255,0) print rgb(0,0,255)'
        weights = compile_source(source, base_dir=ROOT)
        self.assertEqual(sum(v.size for k, v in weights.items() if ".layers." in k), 126)
        self.assertEqual(weights["model.0.steps"].size, 3)
        self.assertEqual(infer(weights), b"234")
        weights["model.0.layers.1.bias"][5] = 1000
        self.assertEqual(infer(weights), b"555")
        out, = session(export_onnx(weights)).run(None, {"input": np.array([], np.uint8)})
        self.assertEqual(out.tobytes(), b"555")

    def test_legacy_identifiers_and_unused_declarations(self):
        source = 'fn model(from: u8) -> u8 { return from } let model = 2 print model(model)'
        bare = compile_source(source)
        imported = compile_source(RGB + source, base_dir=ROOT)
        self.assertEqual(infer(imported), b"2")
        self.assertEqual(export_onnx(bare), export_onnx(imported))
        self.assertEqual(infer(compile_source("let model=1 let from=2 print model print from")), b"12")
        loop = "let from=2 for model in input { print model print from }"
        self.assertEqual(infer(compile_source(loop), b"abc"), b"a2b2c2")
        self.assertEqual(infer(compile_source("let model=1 let from=2 print model while from < 1 {}")), b"1")

    def test_inspect_both_formats_classifier_and_program(self):
        for path in ["models/color.onnx", "models/color.safetensors", "color.onnx", "hello.safetensors"]:
            with self.subTest(path=path):
                result = subprocess.run(
                    [sys.executable, ROOT / "aim.py", "inspect", EXAMPLES / path],
                    capture_output=True, timeout=30, encoding="utf-8",
                    env={**os.environ, "PYTHONIOENCODING": "cp1250"}
                )
                if path.startswith("models/"):
                    self.assertEqual(result.returncode, 0)
                    for text in ("3 → 12 → 6", "Klasy: 6", "126"):
                        self.assertIn(text, result.stdout)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("Program AIM", result.stdout)
                    self.assertIn("Niezerowe wagi", result.stdout)

    def test_invalid_safetensors(self):
        w = np.ones((3, 2), dtype=np.float32)
        b = np.ones(3, dtype=np.float32)
        malformed = [
            {"weight": w}, {"weight": w, "bias": b, "extra": w},
            {"weight": w[:, 0].copy(), "bias": b}, {"weight": w, "bias": b[:2]},
            {"weight": w[:1], "bias": b[:1]}, {"weight": w.astype(np.float64), "bias": b},
            {"weight": w, "bias": b.astype(np.int32)}, {"weight": w, "bias": b * np.inf},
            {"weight": w * np.nan, "bias": b}, {"weight": w * np.float32(1e38), "bias": b},
            {"weight": np.ones((3, 257), np.float32), "bias": b},
            {"layers.1.weight": w, "layers.1.bias": b},
            {"layers.0.weight": w, "layers.0.bias": b, "layers.1.weight": w, "layers.1.bias": b},
            {f"layers.{i}.{k}": a for i in range(9)
             for k, a in (("weight", np.eye(3, dtype=np.float32)), ("bias", b))},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "bad.safetensors")
            for i, blob in enumerate([b"invalid", b" " * (8 * 1024**2 + 1), *map(save, malformed)]):
                with self.subTest(case=i):
                    path.write_bytes(blob)
                    with self.assertRaisesRegex(CompileError, "^2:.*bad.safetensors"):
                        compile_source('\nmodel m from "bad.safetensors"', base_dir=tmp)
            with self.assertRaisesRegex(ValueError, "rozszerzenie"):
                load_model(path.with_suffix(".bin"))

    def test_bad_routing_rejected_before_execution(self):
        weights = compile_source(RGB + "print rgb(0,0,0)", base_dir=ROOT)
        for field, invalid in (
            ("steps", np.array([-1], dtype=np.int64)), ("steps", np.array([0, 0], np.int64)),
            ("inputs", np.zeros((1, 3, 7), np.int64)), ("inputs", np.full((1, 3, 8), 5000, np.int64)),
            ("layers.0.weight", np.zeros((1, 12, 3), np.float32)),
        ):
            bad = {**weights, "model.0." + field: invalid}
            with self.subTest(field=field):
                for action in (infer, export_onnx):
                    with self.assertRaises(ValueError):
                        action(bad)

    def test_maximum_class_index_and_first_tie(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = np.zeros((256, 1), np.float32)
            w[255] = 1
            Path(tmp, "many.safetensors").write_bytes(save({"weight": w, "bias": np.zeros(256, np.float32)}))
            weights = compile_source('model m from "many.safetensors" print m(0) print m(1)',
                                     base_dir=tmp)
            self.assertEqual(infer(weights), b"0255")
            out, = session(export_onnx(weights)).run(None, {"input": np.array([], np.uint8)})
            self.assertEqual(out.tobytes(), b"0255")

    def test_ensemble_shares_layers_with_individual_calls(self):
        code = """
            ensemble both = [a, b]
            model a from "examples/models/color.onnx"
            model b from "examples/models/color_alt.safetensors"
            let (id, p) = both(128, 128, 128)
            print id print p print a(128,128,128)
            let (other, q) = b(128,128,128)
            print other print q print both(230,32,55)
        """
        weights = compile_source(code, base_dir=ROOT)
        self.assertEqual(sum(v.size for k, v in weights.items() if ".layers." in k), 150)
        self.assertEqual(infer(weights), b"43341242")
        out, = session(export_onnx(weights)).run(None, {"input": np.array([], np.uint8)})
        self.assertEqual(out.tobytes(), b"43341242")

    def test_invalid_ensemble_references_and_scale(self):
        weights = compile_source(RGB + """
            model b from "examples/models/color_alt.safetensors"
            ensemble team = [rgb, b]
            let (id, pct) = team(0,0,0)
        """, base_dir=ROOT)
        np.testing.assert_array_equal(weights["model.0.members"], [1, 2])
        for field, corrupt in (
            ("members", np.array([1, 1], np.int64)), ("members", np.array([0, 1], np.int64)),
            ("members", np.array([1, 3], np.int64)), ("members", np.array([1, 2], np.float32)),
            ("members", np.array([1], np.int64)), ("members", np.array([[1, 2]], np.int64)),
            ("percent", np.array(50.0)), ("percent", np.array([100.0])),
            ("percent", np.array(100, np.int64)), ("percent", np.array(np.nan)),
        ):
            bad = {**weights, "model.0." + field: corrupt}
            with self.subTest(field=field, values=corrupt):
                for action in (infer, export_onnx):
                    with self.assertRaises(ValueError):
                        action(bad)
