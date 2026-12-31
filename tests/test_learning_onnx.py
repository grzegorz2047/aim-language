"""Sprawdź samodzielny graf ONNX bez pośrednictwa Stream.feed."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
import onnxruntime as ort

from aim_lang.core.compiler import compile_source
from aim_lang.core.contracts import Contract
from aim_lang.core.models import export_classifier
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.replacement import replace
from aim_lang.core.runtime import infer, prepare_cell


def session(graph):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])


def feed(runtime, data=(), state=None, final=False):
    if state is None:
        state = np.empty(0, np.float32)
    return runtime.run(["output", "status", "state_out", "halted"], {
        "input": np.asarray(data, np.uint8), "state": state, "final": np.array(final),
    })


DYNAMIC = """
adaptive model m from "m.onnx"
for y in input {
    print m(2, 0)
    learn m(2, 0) = y
    print m(2, 0)
}
"""


class LearningONNXTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model("m", (np.eye(2), np.zeros(2)))

    def model(self, name, *layers):
        schema = Contract(("x", "y"), tuple(map(str, range(len(layers[-1][1])))))
        layers = tuple((np.asarray(w, np.float32), np.asarray(b, np.float32)) for w, b in layers)
        (self.root / (name + ".onnx")).write_bytes(export_classifier(layers, schema)[1])

    def build(self, source, sparse=False):
        return compile_source(source, base_dir=self.root, optimize=sparse,
                              layout="sparse" if sparse else "dense")

    def test_corrected_rows_and_independent_streams(self):
        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                weights = self.build(DYNAMIC, sparse)
                graph = export_onnx(weights, stream=True)
                runtime = session(graph)
                self.assertEqual(runtime.get_modelmeta().custom_metadata_map["aim.format"], "3")
                proto = onnx.load_model_from_string(graph)
                self.assertIn("model.0.teach", {t.name for t in proto.graph.initializer})
                _, _, initial, _ = feed(runtime)
                np.testing.assert_array_equal(initial, prepare_cell(weights)[0])
                out, status, state, done = feed(runtime, [1])
                self.assertEqual((out.tobytes(), status.item(), done.item()), (b"01", 0, False))
                # Pierwsza pomyłka przy x=[2,0] daje tau=(1+2)/(2*(1+4))=0,3.
                expected = np.array([0.4, 0, 0.6, 1, -0.3, 0.3], np.float32)
                np.testing.assert_array_equal(state[-6:], expected)
                _, _, empty, _ = feed(runtime, state=state)
                np.testing.assert_array_equal(empty, state)
                out, _, correct, done = feed(runtime, [1], empty, True)
                self.assertEqual((out.tobytes(), done.item()), (b"11", True))
                np.testing.assert_array_equal(correct[-6:], expected)
                self.assertEqual(feed(runtime, [0])[0].tobytes(), b"00")
                self.assertEqual(feed(runtime, [0], state)[0].tobytes(), b"10")

    def test_ordinary_model_resets_at_each_run_and_confidence_tracks_changes(self):
        weights = self.build("""
            adaptive model m from "m.onnx"
            let (id, score) = m(2, 0)
            print id print "/" print score print " "
            learn m(2, 0) = 1
            (id, score) = m(2, 0)
            print id print "/" print score
        """)
        (self.root / "m.onnx").unlink()
        runtime = session(export_onnx(weights))
        for _ in range(2):
            out, = runtime.run(["output"], {"input": np.empty(0, np.uint8)})
            self.assertEqual(out.tobytes(), b"0/88 1/73")

    def test_multiple_heads_ensemble_and_hidden_relu(self):
        self.model("deep", ([[1, 0], [0, -1], [0, 1]], [0, 0, 0]),
                   (np.zeros((2, 3)), [0, 0]))
        weights = self.build("""
            adaptive model first from "deep.onnx"
            model frozen from "deep.onnx"
            adaptive model second from "m.onnx"
            ensemble pair = [first, frozen]
            print pair(2, 1)
            learn first(2, 1) = 1
            print pair(2, 1)
            print frozen(2, 1)
            print second(2, 0)
            learn second(2, 0) = 1
            print second(2, 0)
            print first(2, 1)
        """, True)
        runtime = session(export_onnx(weights, stream=True))
        out, status, state, done = feed(runtime, final=True)
        self.assertEqual((out.tobytes(), status.item(), done.item()), (b"010011", 0, True))
        self.assertEqual(out.tobytes(), infer(weights))
        self.assertEqual(state.size, weights["h0"].size + 8 + 6)
        np.testing.assert_array_equal(state[-14:-6],
                                      np.array([-2, 0, -1, 2, 0, 1, -1, 1], np.float32) / 12)
        np.testing.assert_array_equal(state[-6:], np.array([0.4, 0, 0.6, 1, -0.3, 0.3], np.float32))

    def test_only_two_rows_change_in_multiclass_model(self):
        self.model("m", ([[1, 0], [0, 1], [-0., -0.]], [0, 0, -0.]))
        weights = self.build(DYNAMIC)
        runtime = session(export_onnx(weights, stream=True))
        _, _, initial, _ = feed(runtime)
        out, _, updated, _ = feed(runtime, [1])
        self.assertEqual(out.tobytes(), b"01")
        for place in (-5, -4, -1):
            self.assertEqual(initial[place].tobytes(), updated[place].tobytes())
        labels = [2, 1, 0, 2, 2, 0, 0, 1, 2]
        out, _, _, _ = feed(runtime, labels, final=True)
        self.assertEqual(out.tobytes(), infer(weights, bytes(labels)))

    def test_failed_chunk_rolls_back_control_and_learned_weights(self):
        weights = self.build(DYNAMIC)
        runtime = session(export_onnx(weights, stream=True))
        _, _, learned, _ = feed(runtime, [1])
        for prior in (None, learned):
            expected = prepare_cell(weights)[0] if prior is None else prior.copy()
            out, status, state, halted = feed(runtime, [int(prior is None), 2], prior)
            self.assertEqual((out.size, status.item(), halted.item()), (0, 4, True))
            np.testing.assert_array_equal(state, expected)

    def test_reset_after_replacing_initial_weights(self):
        weights = self.build(DYNAMIC)
        self.model("new", ([[0, 1], [1, 0]], [0, 0]))
        program = self.root / "program.onnx"
        program.write_bytes(export_onnx(weights, stream=True))
        updated = replace(program, "m", self.root / "new.onnx")
        runtime = session(updated.read_bytes())
        out, _, _, _ = feed(runtime, [0])
        self.assertEqual(out.tobytes(), b"10")
        self.assertEqual(feed(runtime, [1])[0].tobytes(), b"11")

    def test_large_error_has_bounded_update(self):
        self.model("m", (np.zeros((2, 2)), [100, 0]))
        w = self.build('adaptive model m from "m.onnx" for b in input { learn m(0,0) = b }')
        session_ort = session(export_onnx(w, stream=True))
        _, _, state, _ = feed(session_ort, [1])
        np.testing.assert_array_equal(state[-2:], [92, 8])
        from aim_lang.core.streaming import Stream
        s = Stream(w)
        s.feed(bytes([1]))
        np.testing.assert_array_equal(state, s._state)

    def test_numeric_failure_rejects_bad_external_state_before_softmax(self):
        from aim_lang.core.runtime import run_chunk, steps_per_token
        for expression in ("m", "pair"):
            src = '''
                adaptive model m from "m.onnx" model safe from "m.onnx"
                ensemble pair = [m, safe]
                let id: u8 = 0 let p: u8 = 0
                for b in input { (id,p) = EXPR(2,0) print p learn m(2,0) = b }
            '''.replace("EXPR", expression)
            w = self.build(src)
            cell = prepare_cell(w)
            state = cell[0].copy()
            state[[-6,-4]] = np.finfo(np.float32).max
            with self.assertRaisesRegex(ValueError, "float32"):
                run_chunk(cell, state, bytes([1]), True, steps_per_token(w), True)
            graph = session(export_onnx(w, stream=True))
            out, status, after, halted = feed(graph, [1], state, final=True)
            self.assertEqual((out.size, status.item(), halted.item()), (0, 5, True))
            np.testing.assert_array_equal(state, after)


if __name__ == "__main__":
    unittest.main()
