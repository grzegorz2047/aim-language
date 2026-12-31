from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from safetensors.numpy import load, save

from aim_lang.core.audit import audit
from aim_lang.core.compiler import CompileError, compile_source
from aim_lang.core.contracts import Contract
from aim_lang.core.models import export_classifier
from aim_lang.core.profiling import inspect_file
from aim_lang.core.replacement import replace
from aim_lang.core.runtime import infer, infer_onnx
from aim_lang.core.sparse import output_pair


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "adaptive"


class ImmutableTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.make_model("base", 1, 0)
        self.make_model("head", 1, 1)
        self.make_model("body", 2, 1)
        self.head = self.root / "head.onnx"
        self.body = self.root / "body.onnx"

    def make_model(self, name, scale, change):
        schema = Contract(("value",), ("low", "high"))
        layers = ((np.array([[scale]], np.float32), np.zeros(1, np.float32)),
                  (np.array([[1-change], [change]], np.float32), np.zeros(2, np.float32)))
        (self.root / (name + ".onnx")).write_bytes(export_classifier(layers, schema)[1])

    def build(self, policy):
        source = policy + ' model gate from "base.onnx" print gate(2)'
        w = compile_source(source, base_dir=self.root, layout="sparse", optimize=True)
        for ext, raw in zip(("onnx", "safetensors"), reversed(output_pair(w, stream=True)), strict=True):
            path = self.root / ("app." + ext)
            path.write_bytes(raw)
            self.assertEqual(inspect_file(path)["format_version"], "3")
            yield path

    def test_immutable_rejects_replacement_and_directly_changed_layer(self):
        for path in self.build("immutable"):
            with self.assertRaisesRegex(ValueError, "immutable"):
                replace(path, "gate", self.head)
            same = audit(path, path, name="gate")
            self.assertTrue(same["ok"])
            self.assertEqual(same["allowed_tensors"], [])
            for i in [0, 1]:
                self.assertFalse(audit(path, self.edit(path, i), name="gate")["ok"])

    def edit(self, path, index):
        key = f"model.0.layers.{index}.weight"
        changed = self.root / ("edit" + path.suffix)
        if path.suffix == ".onnx":
            m = onnx.load(path)
            t = next(v for v in m.graph.initializer if v.name == key)
            t.raw_data = (onnx.numpy_helper.to_array(t) + np.float32(1)).tobytes()
            changed.write_bytes(m.SerializeToString())
        else:
            data = load(path.read_bytes())
            data[key] += 1
            changed.write_bytes(save(data, metadata={"aim.format": "3"}))
        return changed

    def test_adaptive_only_accepts_new_head(self):
        for path in self.build("adaptive"):
            with self.assertRaisesRegex(ValueError, "ostatnią"):
                replace(path, "gate", self.body)
            self.assertFalse(audit(path, self.edit(path, 0), name="gate")["ok"])
            updated = replace(path, "gate", self.head)
            r = audit(path, updated, name="gate", require_change=True)
            self.assertTrue(r["ok"], r)
            self.assertEqual(r["allowed_tensors"], ["model.0.layers.1.bias", "model.0.layers.1.weight"])
            self.assertEqual(r["changed_values"], 2)

    def test_direct_and_transitive_access(self):
        for body in [
            'immutable model g from "base.onnx" learn g(1) = 1',
            'model g from "base.onnx" immutable fn show(){ print g(0) } show()',
            'adaptive model g from "base.onnx" fn modify(){ learn g(1) = 0 } '
            'immutable fn wrapper(){ modify() }',
            'immutable model g from "base.onnx" model h from "base.onnx" '
            'ensemble team = [g,h] immutable fn show(){ print team(0) }',
        ]:
            with self.subTest(body=body), self.assertRaisesRegex(CompileError, "immutable|adaptive"):
                compile_source(body, base_dir=self.root)

    def test_imported_guard_and_identifiers(self):
        mod = self.root/"guard.aim"
        mod.write_text('immutable model g from "base.onnx" immutable fn f(x:u8) -> u1 { return g(x) }', "utf8")
        w = compile_source('import "guard.aim" let immutable=1 print immutable print f(2)',
                           base_dir=self.root)
        self.assertEqual(infer(w), b"10")

    def test_reference_does_not_change_with_local_adaptation(self):
        w = compile_source((EXAMPLES / "policy.aim").read_text("utf8"), base_dir=EXAMPLES)
        data = bytes([100, 100, 251])
        expected = b"001\n011\nINVALID\n"
        self.assertEqual(infer(w, data), expected)
        self.assertEqual(infer_onnx(output_pair(w)[1], data), expected)
