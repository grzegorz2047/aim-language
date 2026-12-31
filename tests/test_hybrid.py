"""Behavior of confidence scores and ensembles after removing the input models."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnxruntime as ort
from safetensors.numpy import load, save

from aim_lang.core.compiler import CompileError, compile_source
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.runtime import infer


class HybridTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.declarations = ""

    def model(self, name, bias, weight=None):
        if weight is None:
            weight = np.zeros((len(bias), 1))
        path = self.base / f"{name}.safetensors"
        path.write_bytes(save({
            "weight": np.asarray(weight, dtype=np.float32),
            "bias": np.asarray(bias, dtype=np.float32),
        }))
        self.declarations += f'model {name} from "{path.name}"\n'

    def check(self, source, expected, data=b""):
        weights = compile_source(self.declarations + source, base_dir=self.base)
        tensors = save(weights)
        graph = export_onnx(weights)
        for path in self.base.glob("*.safetensors"):
            path.unlink()
        self.assertEqual(infer(load(tensors), data), expected)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        model = ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])
        output, = model.run(["output"], {"input": np.frombuffer(data, np.uint8)})
        self.assertEqual(output.tobytes(), expected)

    def test_extreme_logits_and_repeated_assignment(self):
        self.model("a", [-100000, -102000], [[0], [2000]])
        self.check("""
            let label: u8 = 0
            let pct: u8 = 0
            for b in input {
                (label, pct) = a(b)
                print label print "/" print pct print ","
            }
        """, b"0/100,0/50,1/100,1/100,0/50,", bytes([0, 1, 2, 255, 1]))

    def test_half_percent_rounds_up_and_first_class_wins_tie(self):
        self.model("equal", [10000] * 8)
        self.check("""
            let (id, pct) = equal(42)
            print id print "/" print pct
        """, b"0/13")

    def test_uniform_256_classes_may_round_to_zero(self):
        self.model("flat", [1] * 256)
        self.check("""
            let (id, score) = flat(0)
            print id print "/" print score
        """, b"0/0")

    def test_legacy_identifiers_and_class_only_output(self):
        self.model("a", [0, 1])
        self.check("""
            fn ensemble(x: u8) -> u8 { return x }
            let ensemble = 2
            let confidence = 3
            print ensemble print ensemble(confidence) print a(1)
        """, b"231")

    def test_fallback_threshold_and_conditional_update(self):
        self.model("gate", [0, -2], [[0], [1]])
        self.model("backup", [0, 2])
        self.check("""
            let (id, score) = gate(0)
            for b in input {
                if b != 255 { (id, score) = gate(b) }
                if score < 73 { id = backup(b) }
                print id print "/" print score print ","
            }
        """, b"0/88,0/73,1/50,1/50,1/73,1/88,", bytes([255, 1, 2, 255, 3, 4]))

    def test_ordinary_and_pair_calls_in_either_order_in_function(self):
        self.model("a", [0, -2], [[0], [1]])
        self.model("b", [0, 1], [[0], [-1]])
        self.check("""
            fn sample(x: u8) {
                print a(x) print ":"
                let (i, p) = b(x)
                let (j, q) = a(x)
                print i print "/" print p print ","
                print j print "/" print q
                print ":" print b(x) print ";"
            }
            for byte in input { sample(byte) }
        """, b"0:1/73,0/88:1;1:0/88,1/73:0;", bytes([0, 3]))

    def test_previous_score_can_feed_the_next_prediction(self):
        self.model("a", [0, -2], [[0], [1]])
        self.check("""
            let (label, score) = a(1)
            while score < 100 limit 1 { (label, score) = a(score) }
            print label print "/" print score
        """, b"1/100")

    def test_average_probabilities_resists_outlier_logits(self):
        self.model("left", [2, 0])
        self.model("right", [2, 0])
        self.model("outlier", [0, 100])
        # Mean logits would pick class 1. Mean probability of class 0 is 58.72%.
        self.check("""
            ensemble mix = [left, right, outlier]
            let (id, pct) = mix(5)
            print id print "/" print pct print "/" print mix(7)
        """, b"0/59/0")

    def test_consensus_class_need_not_win_any_individual_vote(self):
        self.model("a", [0, -100, -0.5])
        self.model("b", [-100, 0, -0.5])
        self.check("""
            ensemble mix = [a, b]
            print a(0) print b(0)
            let (id, pct) = mix(0)
            print "/" print id print "/" print pct
        """, b"01/2/38")

    def test_label_only_ensemble_still_averages_probabilities(self):
        self.model("a", [0, -0.5], [[1], [0]])
        self.model("b", [0, -0.5], [[1], [0]])
        self.model("c", [0, 100])
        self.check("""
            ensemble mix = [a, b, c]
            for byte in input { print mix(byte) }
        """, b"1001", bytes([0, 1, 255, 0]))

    def test_round_only_after_averaging_and_break_ties_by_index(self):
        self.model("a", [1.25, 0])
        self.model("b", [1, 0])
        self.model("c", [0, 1])
        # 77.73% and 73.11% average to 75.42%. Averaging 78 and 73 gives 75.5%.
        self.check("""
            ensemble mix = [a, b]
            ensemble tied = [c, b]
            let (id, pct) = mix(7)
            print pct
            (id, pct) = tied(7)
            print "/" print id print "/" print pct
        """, b"75/0/50")

    def test_nested_argument_is_evaluated_once_for_all_members(self):
        self.model("a", [0, -2], [[0], [1]])
        self.model("b", [0, -1], [[0], [1]])
        self.check("""
            ensemble mix = [a, b]
            fn mark(x: u8) -> u8 { print "*" return x }
            print mix(4)
            let (label, score) = mix(a(mark(3)))
            print label print "/" print score
        """, b"1*0/62")

    def test_invalid_ensemble_declarations_and_calls(self):
        self.model("a", [0, 1])
        self.model("b", [1, 0])
        self.model("more_outputs", [1, 2, 3])
        self.model("more_inputs", [0, 1], [[1, 0], [0, 1]])
        for source in (
            "ensemble m = []", "ensemble m = [a]", "ensemble m = [a, a]",
            "ensemble m = [a, missing]", "ensemble m = [a, more_outputs]",
            "ensemble m = [a, more_inputs]", "ensemble m = [a b]",
            "ensemble m = [a, b] ensemble n = [m, a]",
            "ensemble m = [a, b] ensemble m = [b, a]",
            "ensemble a = [a, b]", "ensemble m = [a, b] fn m() {}",
            "fn f() { ensemble m = [a, b] }",
            "ensemble m = [a, b] print m()",
            "ensemble m = [a, b] let (i, p) = m(true)",
            "ensemble m = [a, b] let (i, p) = m(256)",
        ):
            with self.subTest(source=source), self.assertRaises(CompileError):
                compile_source(self.declarations + source, base_dir=self.base)

    def test_invalid_pair_binding_and_assignment(self):
        self.model("a", [0, 1, 2])
        for source in (
            "let (i) = a(1)", "let (i, p, q) = a(1)", "let (i, i) = a(1)",
            "let (i, p) = 42", "let (i, p) = a(1, 2)",
            "fn f() -> u8 { return 1 } let (i, p) = f()",
            "let i = 0 let (i, p) = a(1)", "if true { let (i, p) = a(1) }",
            "(i, p) = a(1)", "let i: u8 = 0 (i, i) = a(1)",
            "let i = false let p: u8 = 0 (i, p) = a(1)",
            "let i: u8 = 0 let p = true (i, p) = a(1)",
            "let i: u1 = 0 let p: u8 = 0 (i, p) = a(1)",
            "let i: u8 = 0 let p: u6 = 0 (i, p) = a(1)",
        ):
            with self.subTest(source=source), self.assertRaises(CompileError):
                compile_source(self.declarations + source, base_dir=self.base)
