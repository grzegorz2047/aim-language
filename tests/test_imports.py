"""Compile tiny external classifiers and exercise both exported formats."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnxruntime as ort
from safetensors.numpy import save

from aim_lang.core.compiler import CompileError, compile_source
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.runtime import infer


CLI = Path(__file__).resolve().parents[1] / "aim.py"
COMPARE = 'model gt from "models/compare.safetensors"\n'


class ImportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.app = self.root / "app"
        self.models = self.app / "models"
        self.models.mkdir(parents=True)

    def classifier(self, name, *layers):
        tensors = {}
        for i, (weight, bias) in enumerate(layers):
            prefix = "" if len(layers) == 1 else f"layers.{i}."
            tensors[prefix + "weight"] = np.asarray(weight, dtype=np.float32)
            tensors[prefix + "bias"] = np.asarray(bias, dtype=np.float32)
        path = self.models / f"{name}.safetensors"
        path.write_bytes(save(tensors))
        return path

    def comparator(self):
        # Scores [0, a-b] make ties return 0.
        return self.classifier("compare", ([[0, 0], [1, -1]], [0, 0]))

    def check(self, weights, data, expected):
        self.assertEqual(infer(weights, data), expected)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        model = ort.InferenceSession(
            export_onnx(weights), options, providers=["CPUExecutionProvider"]
        )
        output, = model.run(["output"], {"input": np.frombuffer(data, np.uint8)})
        self.assertEqual(output.tobytes(), expected)

    def test_cli_build_relative_to_source_and_run_each_artifact_alone(self):
        original = self.classifier("color", (np.eye(3), [0, 0, 0]))
        source = self.app / "program.aim"
        source.write_text("""
            model color from "models/color.safetensors"
            fn main() {
                print color(0, 255, 255)
                for b in input { print color(b, 127, 128) }
            }
        """, encoding="utf-8")
        subprocess.check_output(
            [sys.executable, CLI, "build", "app/program.aim"], cwd=self.root, timeout=30
        )
        source.unlink()
        original.unlink()
        for ext in (".safetensors", ".onnx"):
            with self.subTest(ext=ext):
                artifact = self.root / ("standalone" + ext)
                source.with_suffix(ext).rename(artifact)
                result = subprocess.check_output(
                    [sys.executable, CLI, "run", artifact, "--stdin"],
                    input=bytes([0, 127, 128, 255]), cwd=self.root, timeout=30
                )
                self.assertEqual(result, b"12200")
                artifact.unlink()

    def test_cli_does_not_replace_an_import_with_the_compiled_program(self):
        original = self.comparator()
        before = original.read_bytes()
        source = original.with_suffix(".aim")
        source.write_text('model gt from "compare.safetensors" print gt(2, 1)', encoding="utf-8")
        result = subprocess.run(
            [sys.executable, CLI, "build", source], cwd=self.root, capture_output=True, timeout=30
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(b"Traceback", result.stderr)
        self.assertEqual(original.read_bytes(), before)
        self.assertFalse(source.with_suffix(".onnx").exists())

    def test_mlp_relu_between_layers_and_unclipped_final_scores(self):
        # Scores [-1, |x-128|/8 - 3]. At distances 17..23 both are negative.
        self.classifier("edge",
                        ([[1], [-1]], [-128, 128]),
                        ([[0, 0], [0.125, 0.125]], [-1, -3]))
        weights = compile_source("""
            model edge from "models/edge.safetensors"
            for b in input {
                if edge(b) == 1 { print "1" } else { print "0" }
            }
        """, base_dir=self.app)
        data = bytes(range(256))
        expected = b"".join(b"1" if abs(x - 128) > 16 else b"0" for x in data)
        self.check(weights, data, expected)

    def test_multiple_models_nested_calls_and_repeated_condition(self):
        self.comparator()
        self.classifier("flip", ([[1], [-1]], [0, 1]))
        weights = compile_source(COMPARE + """
            model flip from "models/flip.safetensors"
            fn keep(x: u3) -> bool { return flip(gt(x, 2)) == 1 }
            let i: u3 = 0
            while keep(i) limit 3 { print i i = wrap(i + 1) }
            print gt(gt(2, 1), gt(1, 2))
        """, base_dir=self.app)
        self.check(weights, b"", b"0121")

    def test_recompile_reads_changed_weights_without_affecting_old_build(self):
        path = self.comparator()
        source = COMPARE + "let x: u7 = 3 print gt(x + 1, 3)"
        before = compile_source(source, base_dir=self.app)
        self.classifier("compare", ([[0, 0], [-1, 1]], [0, 0]))
        after = compile_source(source, base_dir=self.app)
        path.unlink()
        self.check(before, b"", b"1")
        self.check(after, b"", b"0")

    def test_invalid_declarations_and_arguments(self):
        self.comparator()
        for source in (
            'model m from "models/missing.safetensors" print m(1)',
            'model gt "models/compare.safetensors"',
            "model gt from 123",
            "fn f() { " + COMPARE + " }",
            COMPARE + COMPARE,
            COMPARE + "fn gt() {}",
            "fn gt() {} " + COMPARE,
            COMPARE + "print gt(1)",
            COMPARE + "print gt(1, 2, 3)",
            COMPARE + "print gt(true, 0)",
            COMPARE + "print gt(0, -1)",
            COMPARE + "print gt(256, 1)",
            COMPARE + "let x: u9 = 1 print gt(x, 1)",
            COMPARE + "for b in input { print gt(b + 1, 0) }",
            COMPARE + "if gt(1, 0) {}",
            COMPARE + "gt(1, 0)",
        ):
            with self.subTest(source=source), self.assertRaises(CompileError):
                compile_source(source, base_dir=self.app)
