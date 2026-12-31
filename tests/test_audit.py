"""AIM 2.4 — warstwy wskazanej sieci są jedynym dozwolonym miejscem zmiany."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx
from safetensors.numpy import load, save

from aim_lang.core.audit import audit
from aim_lang.core.compiler import compile_source
from aim_lang.core.contracts import Contract
from aim_lang.core.models import export_classifier
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.replacement import replace
from aim_lang.core.runtime import infer_onnx


CLI = Path(__file__).resolve().parents[1] / "aim.py"
LABELS = Contract(("x", "y"), ("tło", "znak"))
SOURCE = '''
model gate from "old.onnx"
model other from "old.onnx"
ensemble mix = [gate, other]
print gate(2,0)
print mix(2,0)
'''


def layer(matrix, bias=(0, 0)):
    return ((np.array(matrix, np.float32), np.array(bias, np.float32)),)


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        old = layer([[1, 0], [0, 1]])
        other = layer([[0, 1], [1, 0]], (0, 1))
        (self.root / "old.onnx").write_bytes(export_classifier(old, LABELS)[1])
        self.new = self.root / "new.safetensors"
        self.new.write_bytes(export_classifier(other, LABELS)[0])
        self.safe, self.graph = self.build("base")

    def build(self, stem, *, sparse=False, stream=False):
        weights = compile_source(SOURCE, base_dir=self.root, optimize=sparse,
                                 layout="sparse" if sparse else "dense")
        safe, graph = self.root / f"{stem}.safetensors", self.root / f"{stem}.onnx"
        safe.write_bytes(save(weights, metadata={"tag": "original"}))
        graph.write_bytes(export_onnx(weights, stream=stream))
        return safe, graph

    def test_allowed_changes_dense_sparse_and_streaming(self):
        programs = [self.safe, self.graph, *self.build("stream", sparse=True, stream=True)]
        for original in programs:
            with self.subTest(path=original.name):
                updated = replace(original, "gate", self.new)
                report = audit(original, updated, name="gate")
                self.assertTrue(report["ok"], report)
                self.assertEqual(report["changed_tensors"], ["model.0.layers.0.bias",
                                                             "model.0.layers.0.weight"])
                self.assertEqual(report["allowed_tensors"], report["changed_tensors"])
                self.assertEqual(report["changed_values"], 5)
                self.assertGreater(report["checked_tensors"], 2)
                self.assertFalse(audit(original, updated, name="other")["ok"])
                self.assertFalse(audit(original, updated, name="mix")["ok"])
                same = audit(original, original, name="gate")
                self.assertTrue(same["ok"], same)
                self.assertEqual(same["changed_tensors"], [])
                self.assertEqual(same["changed_values"], 0)
                if original.suffix == ".onnx":
                    self.assertEqual(infer_onnx(original, b""), b"00")
                    self.assertEqual(infer_onnx(updated, b""), b"11")

    def test_safe_checks_exact_bytes_types_metadata_shapes_and_other_networks(self):
        edited = self.root / "changed.safetensors"
        target = "model.0.layers.0.weight"
        for field in ("metadata", "dtype", "shape", "extra", "removed", "W", "h0",
                      "model.1.members", "model.2.layers.0.bias", "aim.contract", "NaN"):
            with self.subTest(field=field):
                tensors = load(self.safe.read_bytes())
                metadata = {"tag": "original"}
                if field == "metadata":
                    metadata["tag"] = "other"
                elif field == "dtype":
                    tensors[target] = tensors[target].astype(np.float64)
                elif field == "shape":
                    tensors[target] = tensors[target].reshape(-1)
                elif field == "extra":
                    tensors["other"] = np.zeros(2, np.uint8)
                elif field == "removed":
                    del tensors["V"]
                elif field == "aim.contract":
                    tensors[field] = np.append(tensors[field], np.uint8(32))
                elif field == "NaN":
                    tensors[target][0, 0] = np.nan
                elif field == "model.1.members":
                    tensors[field] = tensors[field][::-1].copy()
                else:
                    # +0.0 i -0.0 są równe liczbowo, ale mają inne bajty.
                    index = np.flatnonzero(tensors[field] == 0)[0]
                    tensors[field].flat[index] = -0.0
                edited.write_bytes(save(tensors, metadata=metadata))
                report = audit(self.safe, edited, name="gate")
                self.assertFalse(report["ok"], report)
                self.assertTrue(report["error"])

    def test_architecture_change_in_valid_same_depth_models(self):
        programs = []
        for width in (3, 4):
            layers = ((np.zeros((width, 2), np.float32), np.zeros(width, np.float32)),
                      (np.zeros((2, width), np.float32), np.zeros(2, np.float32)))
            (self.root / "old.onnx").write_bytes(export_classifier(layers, LABELS)[1])
            programs.append(self.build(f"width-{width}"))
        for before, after in zip(*programs, strict=True):
            result = audit(before, after, name="gate")
            self.assertFalse(result["ok"])
            self.assertIn("kształt", result["error"])

    def test_replace_preserves_initializer_descriptions(self):
        graph = onnx.load(self.graph)
        key = "model.0.layers.0.weight"
        target = next(t for t in graph.graph.initializer if t.name == key)
        target.doc_string = "Wspólny detektor pola"
        target.metadata_props.add(key="unit", value="pixel")
        annotated = self.root / "annotated.onnx"
        annotated.write_bytes(graph.SerializeToString())
        after = replace(annotated, "gate", self.new)
        report = audit(annotated, after, name="gate", require_change=True)
        self.assertTrue(report["ok"], report)
        changed = next(t for t in onnx.load(after).graph.initializer if t.name == key)
        self.assertEqual(changed.doc_string, target.doc_string)
        self.assertEqual(changed.metadata_props, target.metadata_props)
        self.assertEqual(infer_onnx(after, b""), b"11")

    def test_empty_metadata_and_required_update(self):
        left = self.root / "none.safetensors"
        right = self.root / "empty.safetensors"
        tensors = load(self.safe.read_bytes())
        left.write_bytes(save(tensors))
        right.write_bytes(save(tensors, metadata={}))
        self.assertTrue(audit(left, right, name="gate")["ok"])
        self.assertFalse(audit(left, right, name="gate", require_change=True)["ok"])
        p = subprocess.run([sys.executable, CLI, "audit", self.graph, self.graph, "--model",
                            "gate", "--require-change", "--json"], capture_output=True, timeout=30)
        self.assertEqual(p.returncode, 1)
        self.assertIn("Nie zmieniono", json.loads(p.stdout)["error"])

    def test_metadata_in_layer_itself_and_onnx_model(self):
        edited = self.root / "changed.onnx"
        for field in ("producer", "contract", "target-doc", "tensor", "port", "shape", "type"):
            with self.subTest(field=field):
                graph = onnx.load_model_from_string(self.graph.read_bytes())
                entries = {item.name: item for item in graph.graph.initializer}
                target = entries["model.0.layers.0.weight"]
                if field == "producer":
                    graph.producer_name = "unexpected"
                elif field == "contract":
                    prop = next(p for p in graph.metadata_props if p.key == "aim.contract")
                    prop.value += " "
                elif field == "target-doc":
                    target.doc_string = "changed"
                elif field == "tensor":
                    other = entries["model.2.layers.0.bias"]
                    other.raw_data = np.array([-0.0, 0.0], np.float32).tobytes()
                elif field == "port":
                    graph.graph.input[0].doc_string = "changed"
                elif field == "shape":
                    target.dims[:] = [4, 1]
                elif field == "type":
                    target.data_type = onnx.TensorProto.INT32
                edited.write_bytes(graph.SerializeToString())
                report = audit(self.graph, edited, name="gate")
                self.assertFalse(report["ok"], report)

    def test_nested_prediction_operator_change_in_valid_onnx_is_detected(self):
        model = onnx.load_model_from_string(self.graph.read_bytes())
        loop = next(n for n in model.graph.node if n.op_type == "Loop")
        body = next(a.g for a in loop.attribute if a.name == "body")
        branch = next(n for n in body.node if n.op_type == "If")
        graph = next(a.g for a in branch.attribute if a.name == "then_branch")
        add = next(n for n in graph.node if n.op_type == "Add")
        add.op_type = "Sub"
        onnx.checker.check_model(model, full_check=True)
        changed = self.root / "changed.onnx"
        changed.write_bytes(model.SerializeToString())
        result = audit(self.graph, changed, name="gate")
        self.assertFalse(result["ok"])
        self.assertIn("podgraf", result["error"])

    def test_cli_json_success_error_and_no_writes(self):
        updated = replace(self.graph, "gate", self.new)
        originals = {p: p.read_bytes() for p in self.root.iterdir()}
        for name, success in (("gate", True), ("other", False)):
            result = subprocess.run(
                [sys.executable, CLI, "audit", self.graph, updated, "--model", name, "--json"],
                cwd=self.root, capture_output=True, timeout=30
            )
            self.assertEqual(result.returncode, 0 if success else 1, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["ok"], success)
            self.assertEqual(report["model"], name)
            self.assertEqual("error" in report, not success)
            self.assertEqual(result.stderr, b"")
        self.assertEqual({p: p.read_bytes() for p in self.root.iterdir()}, originals)

    def test_incomplete_files_unknown_models_and_cross_format(self):
        for suffix, before in (("onnx", self.graph), ("safetensors", self.safe)):
            bad = self.root / ("bad." + suffix)
            for path in (bad, self.new, self.root / "old.onnx", before):
                if path == bad:
                    bad.write_bytes(b"not a program")
                name = "unknown" if path == before else "gate"
                self.assertFalse(audit(before, path, name=name)["ok"])
        self.assertFalse(audit(self.graph, self.safe, name="gate")["ok"])
