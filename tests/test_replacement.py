"""AIM 1.8 — wymiana pojedynczej sieci w programie bez kompilatora i źródeł."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from safetensors import safe_open
from safetensors.numpy import load, save

from aim_lang.core.compiler import compile_source
from aim_lang.core.contracts import Contract
from aim_lang.core.evaluation import evaluate
from aim_lang.core.models import export_classifier
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.replacement import replace
from aim_lang.core.runtime import infer, infer_onnx


ROOT = Path(__file__).resolve().parents[1]
LABELS = Contract(("x", "y"), ("pierwsza", "druga"))
BIAS = np.zeros(2, dtype=np.float32)
OLD = ((np.eye(2, dtype=np.float32), BIAS),)
NEW = ((np.array([[0, 1], [1, 0]], dtype=np.float32), BIAS),)
NEUTRAL = ((np.zeros((2, 2), dtype=np.float32), BIAS),)
PROGRAM = '''
model gate from "old.onnx"
model other from "neutral.safetensors"
ensemble mix = [gate, other]
print "A"
print gate(255,0)
print mix(255,0)
print gate(255,0)
'''


class ReplacementTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.classifier("old", OLD)
        self.classifier("neutral", NEUTRAL)
        self.fresh = self.classifier("fresh", NEW)
        self.program = self.build("main", PROGRAM)
        self.data = self.root / "test.csv"
        self.data.write_text("x,y,label\n255,0,1\n0,255,0\n", encoding="utf-8")

    def classifier(self, stem, layers, contract=LABELS):
        paths = []
        for ext, blob in zip(("safetensors", "onnx"), export_classifier(layers, contract), strict=True):
            path = self.root / (stem + "." + ext)
            path.write_bytes(blob)
            paths.append(path)
        return paths

    def build(self, stem, source, *, optimized=False):
        weights = compile_source(source, base_dir=self.root, optimize=optimized)
        safe, graph = self.root / (stem + ".safetensors"), self.root / (stem + ".onnx")
        safe.write_bytes(save(weights, metadata={"project": "Próba"}))
        graph.write_bytes(export_onnx(weights))
        return safe, graph

    def run_artifact(self, path):
        if path.suffix == ".onnx":
            return infer_onnx(path.read_bytes(), b"")
        return infer(load(path.read_bytes()), b"")

    def cli(self, *args, fail=False):
        result = subprocess.run([sys.executable, ROOT / "aim.py", *args], cwd=self.root,
                                capture_output=True, timeout=30, encoding="utf-8")
        self.assertEqual(result.returncode, 1 if fail else 0, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        return result.stderr if fail else result.stdout

    def test_change_both_direct_calls_and_shared_ensemble_member(self):
        optimized = self.build("small", PROGRAM, optimized=True)
        for stem in ("old", "neutral"):
            for ext in (".safetensors", ".onnx"):
                (self.root / (stem + ext)).unlink()
        for original in (*self.program, *optimized):
            before = original.read_bytes()
            for candidate in self.fresh:
                with self.subTest(original=original.name, new=candidate.name):
                    copy = self.root / (candidate.name + "." + original.name)
                    self.assertEqual(replace(original, "gate", candidate, output=copy), copy)
                    self.assertEqual(original.read_bytes(), before)
                    self.assertEqual(self.run_artifact(original), b"A000")
                    self.assertEqual(self.run_artifact(copy), b"A111")
                    self.assertEqual(evaluate(original, self.data, name="gate")["correct"], 0)
                    self.assertEqual(evaluate(copy, self.data, name="gate")["correct"], 2)
                    self.assertEqual(evaluate(copy, self.data, name="other"),
                                     evaluate(original, self.data, name="other"))
                    self.unchanged_control(original, copy, "model.0.layers.")

    def unchanged_control(self, original, copy, prefix):
        if original.suffix == ".onnx":
            before, after = [onnx.load_model_from_string(p.read_bytes()) for p in (original, copy)]
            for model in (before, after):
                for tensor in model.graph.initializer:
                    if tensor.name.startswith(prefix):
                        tensor.ClearField("raw_data")
            self.assertEqual(before.SerializeToString(), after.SerializeToString())
        else:
            before, after = [load(p.read_bytes()) for p in (original, copy)]
            self.assertEqual(before.keys(), after.keys())
            for key, tensor in before.items():
                if not key.startswith(prefix):
                    np.testing.assert_array_equal(tensor, after[key], strict=True)
            with safe_open(str(copy), framework="numpy") as file:
                self.assertEqual(file.metadata(), {"project": "Próba"})

    def test_replace_member_that_is_never_called_alone(self):
        variants = self.build("indirect", PROGRAM.replace("print gate(255,0)", ""))
        for original, candidate in zip(variants, reversed(self.fresh), strict=True):
            changed = replace(original, "gate", candidate)
            self.assertEqual(self.run_artifact(original), b"A0")
            self.assertEqual(self.run_artifact(changed), b"A1")
            self.unchanged_control(original, changed, "model.1.layers.")

    def test_wrong_schema_architecture_and_float_dtype(self):
        wrong = [
            (NEW, None, "opisu"),
            (NEW, Contract(("y", "x"), LABELS.classes), "cech"),
            (NEW, Contract(LABELS.features, ("druga", "pierwsza")), "klas"),
            (OLD + NEW, LABELS, "architektura"),
        ]
        for layers, schema, error in wrong:
            for candidate in self.classifier("bad", layers, schema):
                for original in self.program:
                    with self.subTest(error=error, original=original.suffix, new=candidate.suffix):
                        with self.assertRaisesRegex(ValueError, error):
                            replace(original, "gate", candidate)
        raw = load(self.fresh[0].read_bytes())
        raw["layers.0.weight"] = raw["layers.0.weight"].astype(np.float64)
        self.fresh[0].write_bytes(save(raw))
        with self.assertRaisesRegex(ValueError, "float32"):
            replace(self.program[0], "gate", self.fresh[0])
        self.assertFalse(list(self.root.glob("*.updated.*")))

    def test_wrong_target_name_unlabelled_program_and_external_data(self):
        self.classifier("legacy", OLD, None)
        old = self.build("legacy-app", 'model m from "legacy.onnx" print m(1,2)')
        for artifact in old:
            with self.assertRaisesRegex(ValueError, "classes"):
                replace(artifact, "m", self.fresh[1])
        for artifact in self.program:
            with self.assertRaisesRegex(ValueError, "gate, other"):
                replace(artifact, "mix", self.fresh[1])
        for single in self.fresh:
            with self.assertRaisesRegex(ValueError, "gotowy program"):
                replace(single, "gate", self.fresh[1])
        proto = onnx.load_model_from_string(self.program[1].read_bytes())
        tensor = next(t for t in proto.graph.initializer if t.name == "model.0.layers.0.weight")
        onnx.external_data_helper.set_external_data(tensor, "other.bin")
        tensor.ClearField("raw_data")
        self.program[1].write_bytes(proto.SerializeToString())
        with patch("onnx.numpy_helper.to_array", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "wewnątrz"):
                replace(self.program[1], "gate", self.fresh[1])

    def test_onnx_preserves_extra_state_ports_and_metadata(self):
        # Symuluj dodatkowe porty wejściowe i wyjściowe bez zależności od konkretnego
        # eksportera. Wymiana nie może przebudowywać grafu według założonej sygnatury.
        from onnx import TensorProto as T, helper as h
        import onnxruntime as ort

        proto = onnx.load_model_from_string(self.program[1].read_bytes())
        graph = proto.graph
        state = next(onnx.numpy_helper.to_array(t) for t in graph.initializer if t.name == "h0")
        loop = next(n for n in graph.node if n.op_type == "Loop")
        loop.input[1] = "final"
        loop.input[2] = "state"
        graph.input.extend([h.make_tensor_value_info("state", T.FLOAT, [len(state)]),
                            h.make_tensor_value_info("final", T.BOOL, [])])
        for original, name, dtype, shape in (
            ("zero", "status", T.INT64, []),
            (loop.output[0], "state_out", T.FLOAT, [len(state)]),
            ("final", "halted", T.BOOL, []),
        ):
            graph.node.append(h.make_node("Identity", [original], [name]))
            graph.output.append(h.make_tensor_value_info(name, dtype, shape))
        proto.metadata_props.add(key="custom", value="abc")
        self.program[1].write_bytes(proto.SerializeToString())
        changed = replace(self.program[1], "gate", self.fresh[0])
        self.unchanged_control(self.program[1], changed, "model.0.layers.")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.log_severity_level = 3
        session = ort.InferenceSession(changed.read_bytes(), options, providers=["CPUExecutionProvider"])
        output, status, last, halted = session.run(
            None, {"input": np.array([], np.uint8), "state": state, "final": np.array(True)}
        )
        self.assertEqual((output.tobytes(), status.item(), last.shape, halted.item()),
                         (b"A111", 0, state.shape, True))

    def test_no_overwrites_or_partial_results(self):
        destination = self.root / "copy.onnx"
        destination.write_bytes(b"exists")
        before = {p: p.read_bytes() for p in self.root.iterdir()}
        for output in (destination, self.program[1], self.fresh[1], self.root / "bad.safetensors"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                replace(self.program[1], "gate", self.fresh[1], output=output)
        self.cli("replace", "main.onnx", "gate", "fresh.onnx", "-o", "main.onnx", fail=True)
        with patch("aim_lang.core.replacement._publish", side_effect=OSError("test")):
            with self.assertRaisesRegex(OSError, "test"):
                replace(self.program[1], "gate", self.fresh[1])
        self.assertEqual({p: p.read_bytes() for p in self.root.iterdir()}, before)

    def test_documented_upgrade_in_both_formats(self):
        examples = ROOT / "examples"
        (self.root / "data").mkdir()
        (self.root / "quality").mkdir()
        for path in ("quality/replace.aim", "quality/evaluate.aim", "data/colors.csv", "data/colors_test.csv"):
            (self.root / path).write_bytes((examples / path).read_bytes())
        self.cli("build", "quality/replace.aim")
        self.cli("train", "quality/evaluate.aim")
        for path in ("quality/replace.aim", "quality/evaluate.aim", "data/colors.csv"):
            (self.root / path).unlink()
        self.cli("replace", "quality/replace.onnx", "rgb", "quality/evaluate.rgb.safetensors")
        self.cli("replace", "quality/replace.safetensors", "rgb", "quality/evaluate.rgb.onnx", "-o", "v2.safetensors")
        data = self.root / "data/colors_test.csv"
        for original, updated in (("quality/replace.onnx", "quality/replace.updated.onnx"),
                                  ("quality/replace.safetensors", "v2.safetensors")):
            report = evaluate(self.root / original, data)
            better = evaluate(self.root / updated, data)
            self.assertGreater(better["correct"], report["correct"])
            self.assertEqual(better["correct"], 18)
            result = self.cli("run", updated, "--bytes", "230", "32", "55", "42", "71", "238")
            self.assertEqual(result, "klasa 2\nklasa 4\n")
