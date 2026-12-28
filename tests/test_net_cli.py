"""Scenariusze od ONNX do samodzielnych produktów i lokalizacji błędu."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from onnx import TensorProto, helper, numpy_helper

import aim
from aim_net_cli import _write_new


class Output(io.StringIO):
    def reconfigure(self, **kwargs):
        pass


class NetCommands(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root / "kolory.aim"
        self.model = self.root / "źródło.onnx"
        self.model.write_bytes((Path(__file__).resolve().parents[1] / "examples/models/color.onnx").read_bytes())

    def cli(self, *args, code=0):
        out, err = Output(), Output()
        argv = ["aim", *map(str, args)]
        with patch.object(sys, "argv", argv), redirect_stdout(out), redirect_stderr(err):
            with self.assertRaises(SystemExit) as result:
                aim.main()
        self.assertEqual(result.exception.code, code, (argv, out.getvalue(), err.getvalue()))
        return json.loads(out.getvalue()) if "--json" in args else out.getvalue() + err.getvalue()

    def convert(self, *args, code=0):
        return self.cli("convert", self.model, "-o", self.file, "--json", *args, code=code)

    def test_strict_roundtrip_and_first_edit(self):
        data = self.root / "test.npy"
        np.save(data, np.array([[[255, 0, 0]], [[0, 0, 255]]], np.float32))
        report = self.convert("--strict", "--cases", data)
        self.assertEqual(report, json.loads(self.file.with_suffix(".report.json").read_bytes()))
        self.assertEqual(report["native_ops"], 3)
        self.assertEqual(report["structure"]["layers"], [True] * 3)
        self.assertEqual(report["verification"]["user_cases"], 2)
        self.assertEqual(report["verification"]["generated_cases"], 0)
        self.assertTrue(report["verification"]["exact"])
        self.assertNotIn("warning", report)
        self.assertIn("OK", self.cli("check", self.file))
        text = self.file.read_text("utf-8")
        self.file.write_text(text.replace("relu(", "identity("), "utf-8")
        proof = self.cli("verify", self.file, "--against", self.model, "--json", code=1)
        self.assertEqual(proof["verification"]["first_mismatch"]["layer"], 1)
        self.assertEqual(proof["structure"]["first_mismatch"]["reason"], "operator")
        self.assertFalse(proof["ok"])
        self.file.write_text(text.replace("let active = relu(hidden)", "")
                            .replace("gemm(active,", "gemm(hidden,"), "utf-8")
        proof = self.cli("verify", self.file, "--against", self.model, "--json", code=1)
        self.assertFalse(proof["verification"]["layers_compared"])
        self.assertFalse(proof["verification"]["final"]["exact"])
        self.assertNotIn("output", self.cli("run", self.file, "--tensor", "[1,2,3]", "--json", code=1))
        self.cli("run", self.file, "--tensor", "[[true,2,3]]", "--json", code=1)

    def test_handwritten_cast_and_matrix_product(self):
        example = Path(__file__).resolve().parents[1] / "examples/net/energia.aim"
        source = self.root / "energia.aim"
        source.write_bytes(example.read_bytes())
        self.cli("build", source)
        model = source.with_suffix(".onnx")
        report = self.cli("convert", model, "--strict", "--json")
        self.assertTrue(report["structure"]["exact"])
        decompiled = self.root / "energia-net.aim"
        self.assertIn("f32(pomiar)", decompiled.read_text("utf-8"))
        output = self.cli("run", decompiled, "--tensor", "[[3,4,0]]", "--json")
        self.assertEqual(output["output"], [[25.0]])
        for invalid in ("[[3,4,0.5]]", "[[3,4,256]]", "[[3,4,-1]]"):
            self.cli("run", decompiled, "--tensor", invalid, "--json", code=1)

    def test_hybrid_detached_from_source_and_dependencies(self):
        def tensor(name):
            return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 1, 1, 2])

        nodes = [helper.make_node("Conv", ["x", "k"], ["z"]),
                 helper.make_node("Relu", ["z"], ["out"])]
        kernel = numpy_helper.from_array(np.array([[[[-2]]]], np.float32), "k")
        graph = helper.make_graph(nodes, "tiny", [tensor("x")], [tensor("out")], [kernel])
        self.model.write_bytes(helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8).SerializeToString())
        self.assertFalse(self.convert("--strict", code=2)["ok"])
        self.assertEqual(list(self.root.iterdir()), [self.model])
        report = self.convert()
        self.assertEqual(report["mode"], "hybrid")
        self.assertIn("warning", report)
        self.assertEqual(report["native_weights_bytes"], 0)
        self.model.unlink()
        part = self.root / report["fragments"][0]["file"]
        saved = part.read_bytes()
        part.write_bytes(saved + b"!")
        self.assertIn("SHA-256", self.cli("build", self.file, code=1))
        part.write_bytes(saved)
        self.cli("build", self.file)
        part.unlink()
        self.file.unlink()
        self.file.with_suffix(".weights.safetensors").unlink()
        for ext in (".safetensors", ".onnx"):
            artifact = self.file.with_suffix(ext)
            self.assertEqual(self.cli("inspect", artifact, "--json")["kind"], "net")
            output = self.cli("run", artifact, "--tensor", "[[[[-2,5]]]]", "--json")
            self.assertEqual(output["output"], [[[[4, 0]]]])
            artifact.unlink()

    def test_no_overwrites_or_partial_files(self):
        conflict = self.file.with_suffix(".report.json")
        conflict.write_bytes(b"old")
        self.assertFalse(self.convert(code=2)["ok"])
        self.assertEqual(conflict.read_bytes(), b"old")
        self.assertEqual(set(self.root.iterdir()), {self.model, conflict})
        # Drugi zapis zawodzi po otwarciu pierwszego.
        with self.assertRaises(OSError):
            _write_new({self.file: b"first", self.root / "missing" / "test": b"second"})
        self.assertFalse(self.file.exists())
        conflict.unlink()
        self.convert()
        self.file.with_suffix(".onnx").write_bytes(b"untouched")
        self.cli("build", self.file, code=1)
        self.assertEqual(self.file.with_suffix(".onnx").read_bytes(), b"untouched")
        self.assertFalse(self.file.with_suffix(".safetensors").exists())

    def test_refuse_constant_and_bad_cases(self):
        sample = self.root / "cases.npy"
        for x in (np.ones((2, 1, 3), np.float64), np.ones((1, 3), np.float32),
                  np.array([object()]), np.empty((0, 1, 3), np.float32)):
            np.save(sample, x)
            self.assertFalse(self.convert("--cases", sample, code=2)["ok"])
        self.assertFalse(self.file.exists())
        nodes = [helper.make_node("Sub", ["x", "x"], ["y"])]
        x, y = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1]) for name in "xy"]
        graph = helper.make_graph(nodes, "const", [x], [y])
        self.model.write_bytes(helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8).SerializeToString())
        self.assertTrue(self.convert(code=2)["verification"]["constant_reference"])
        self.assertEqual(set(self.root.iterdir()), {self.model, sample})

    def test_explicit_domain_and_cases_in_log_domain(self):
        x, y = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1]) for name in "xy"]
        log = helper.make_node("Log", ["x"], ["y"], domain="ai.onnx")
        graph = helper.make_graph([log], "log", [x], [y])
        self.model.write_bytes(helper.make_model(
            graph, opset_imports=[helper.make_opsetid("ai.onnx", 17)], ir_version=8).SerializeToString())
        data = self.root / "dodatnie.npy"
        np.save(data, np.array([[0.5], [1.0], [2.0]], np.float32))
        bad = self.convert("--cases", data, "--with-probes", code=2)
        self.assertIn("NaN", bad["error"])
        good = self.convert("--cases", data)
        self.assertTrue(good["structure"]["exact"])
        self.assertEqual(good["verification"]["cases"], 3)
