"""AIM 5.3, 5.5 i 5.7. Własne tabele, odczyt, kontrola i eksport do ONNX."""

from dataclasses import replace
from itertools import product
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from safetensors.numpy import load

from aim_lang.core.models import export_classifier
from aim_lang.core.network import CompileError
from aim_lang.recognition.program import (PORTS, STATUS, Reader, _encode, check_recognition, compile_recognition,
                         inspect_recognition, recognition_dependencies, run_recognition)
from aim_lang.recognition.report import dataset
from aim_lang.recognition.runtime import (AMBIGUOUS, BAD_INPUT, CORRECTED, LOW_SCORE, MATCH, MAX_BATCH,
                                 MAX_SCORE, NO_MATCH, NUMERIC_ERROR, Spec, decide, patterns,
                                 prior, quantize, rank)


HERE = Path(__file__).resolve().parents[1] / "examples/recognition"


def source(name="review"):
    return (HERE / f"{name}.aim").read_text("utf-8")


def simple(fields=2, top=8, limit=8):
    return Spec("test", "reader", fields, top, 256, limit, 10, 0, 0,
                (tuple(range(10)),) * fields)


def linear(scores):
    """Sieć wybiera dziesięć pierwszych pikseli albo podaną stałą."""
    w, b = np.zeros((10, 64), np.float32), np.zeros(10, np.float32)
    if scores is None:
        w[:, :10] = np.eye(10)
    else:
        b[:] = scores
    return ((w, b),)


class Verify(unittest.TestCase):
    def compare(self, a, b, x):
        left = a.run(x)
        right = b.run(x)
        for key, first, second in zip(PORTS, left, right, strict=True):
            self.assertEqual(first.dtype, second.dtype)
            np.testing.assert_array_equal(first, second, key)
        return left

    def execute(self, spec, layers, rows):
        a = Reader.from_bytes(_encode(spec, layers, ".safetensors"), ".safetensors")
        b = Reader.from_bytes(_encode(spec, layers, ".onnx"), ".onnx")
        return self.compare(a, b, rows)


class Ranking53(Verify):
    def test_exact_costs_and_tiebreak_against_one_million(self):
        spec = simple(6)
        self.assertEqual(len(patterns(6, 8, 8)), 138)
        tail = np.indices((10,) * 4, dtype=np.int64).reshape(4, -1).T
        for q in (np.zeros((6, 10), np.int64),
                  np.random.default_rng(42).integers(-2, 4, size=(6, 10), dtype=np.int64)):
            order = np.argsort(-q, axis=1, kind="stable")
            scores = np.take_along_axis(q, order, 1)
            loss = scores[:, :1] - scores
            # Klucz niezależny od listy patterns. Pełen milion w porcjach po 10 000.
            best = []
            for i, j in product(range(10), repeat=2):
                block = np.column_stack((np.full(len(tail), i), np.full(len(tail), j), tail))
                cost = loss[np.arange(6), block].sum(1)
                indices = np.lexsort((*block.T[::-1], block.sum(1), cost))[:8]
                best.extend((int(cost[k]), int(block[k].sum()), tuple(block[k])) for k in indices)
            expected = sorted(best)[:8]
            digits, costs = rank(spec, q[None])[2:4]
            np.testing.assert_array_equal(costs[0], [k[0] for k in expected])
            np.testing.assert_array_equal(digits[0], order[np.arange(6), [p[2] for p in expected]])
            self.assertEqual(len(np.unique(digits[0], axis=0)), 8)

    def test_scale_round_half_even_and_invalid_scores(self):
        spec = simple()
        raw = np.array([-.5, .5, 1.5, 2.5, -1.5, -2.5, 2.499, 2.501, .499, .501], np.float32) / 256
        outputs = self.execute(spec, linear(raw), np.ones((1, spec.width), np.uint8))
        np.testing.assert_array_equal(outputs[-1][0, 0], [3, 2, 2, 2, 1, 0, 0, 0])
        np.testing.assert_array_equal(outputs[-2][0, 0], [7, 2, 3, 6, 9, 0, 1, 8])
        x = np.zeros((4, 2, 10), np.float32)
        x[:, 0, 0] = [np.nan, np.inf, -np.inf, MAX_SCORE]
        q, bad = quantize(spec, x)
        self.assertTrue(bad.all())
        self.assertFalse(q.any())
        outputs = self.execute(spec, linear([MAX_SCORE]*10), np.ones((1, spec.width), np.uint8))
        self.assertEqual(outputs[2][0], NUMERIC_ERROR)
        for tensor in outputs[:2] + outputs[3:8] + outputs[9:]:
            self.assertFalse(tensor.any())
        for value in (np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "NaN"):
                Reader.from_bytes(_encode(spec, linear([value]*10), ".safetensors"), ".safetensors")

    def test_reject_invalid_declarations_and_model_dependent_rule(self):
        raw = source()
        for old, new in (("fields 6", "fields 0"), ("fields 6", "fields 9"), ("reader, 8", "reader, 0"),
                         ("reader, 8", "reader, 11"), ("reader, 8", "reader, 1"), ("limit 8", "limit 9"),
                         ("limit 8", "limit 0"), ("scale 256", "scale 0"), ("scale 256", "scale 1025"),
                         ("threshold 940000", "threshold 1000001"), ("10 == 0", "0 == 0"),
                         ("10 == 0", "10 == 10"), ("twice, identity", "reader(1), identity"),
                         ("check sum", "check reader"), ("table twice", "table reader"),
                         ("twice, identity", "identity"), ("1,3,5,7,9]", "1,3,5,7,9,0]")):
            with self.subTest(new=new), self.assertRaises((CompileError, ValueError)):
                check_recognition(raw.replace(old, new), HERE)
        with self.assertRaises((CompileError, ValueError)):
            check_recognition(raw + " print 7", HERE)


class Choices55(Verify):
    def test_default_and_review_separate_outputs(self):
        for name, expected in (("number", [MATCH, NO_MATCH, NO_MATCH, LOW_SCORE, BAD_INPUT]),
                               ("review", [MATCH, CORRECTED, NO_MATCH, LOW_SCORE, BAD_INPUT])):
            safe, graph = compile_recognition(source(name), HERE)
            a, b = Reader.from_bytes(safe, ".safetensors"), Reader.from_bytes(graph, ".onnx")
            x = dataset(HERE / "demo.csv", a.spec).rows
            out, size, status, original, suggestion, quality, count, valid, margin, *_ = self.compare(a, b, x)
            np.testing.assert_array_equal(expected, status)
            self.assertEqual(bytes(out[0]), b"202622")
            self.assertEqual(bytes(original[1]), b"292622")
            self.assertEqual(bytes(suggestion[1]), b"202622" if name == "review" else bytes(6))
            self.assertFalse(out[1:].any() or size[1:].any())
            self.assertEqual(count[0], 1 if name == "number" else 8)
            self.assertEqual(count[-1], 0)
            self.assertTrue(np.all(quality <= 1_000_000))
            self.assertTrue((margin[valid < 2] == -1).all())

    def test_custom_check_table_prior_and_rule_enforcement(self):
        raw = """recognize part {
            fields 2 model m from "custom.safetensors"
            top(m, 3) scale 16 propose limit 4
            table triple = [0,3,6,9,12,15,18,21,24,27]
            check sum(triple, identity) % 7 == 4 threshold 0
        }"""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "custom.safetensors"
            path.write_bytes(export_classifier(linear(None))[0])
            self.assertEqual(recognition_dependencies(raw, temp), {path.resolve()})
            safe, graph = compile_recognition(raw, temp)
            a, b = Reader.from_bytes(safe, ".safetensors"), Reader.from_bytes(graph, ".onnx")
            self.assertEqual(prior(a.spec), sum((i*3+j)%7 == 4 for i, j in product(range(10), repeat=2)))
            x = np.random.default_rng(1).integers(0, 17, (128, 128), dtype=np.uint8)
            out, _, status, _, proposal, *_ = self.compare(a, b, x)
            for code, values in ((MATCH, out), (CORRECTED, proposal)):
                digits = values[status == code].astype(int) - 48
                self.assertGreater(len(digits), 0)
                self.assertTrue(((3*digits[:, 0] + digits[:, 1]) % 7 == 4).all())
            with self.assertRaises((CompileError, ValueError)):
                check_recognition(raw.replace("7 == 4", "1000 == 999"), temp)

    def test_ninth_candidate_cannot_be_chosen(self):
        spec = replace(simple(1), remainder=8)
        out = self.execute(spec, linear(np.arange(10, 0, -1)), np.ones((1, 64), np.uint8))
        self.assertEqual((out[2][0], out[6][0], out[7][0]), (NO_MATCH, 8, 0))
        self.assertFalse(out[0].any() or out[4].any())

    def test_ties_and_first_valid_only(self):
        spec = simple()
        rows = np.ones((2, spec.width), np.uint8)
        same = self.execute(spec, linear([0] * 10), rows)
        self.assertTrue((same[2] == AMBIGUOUS).all())
        self.assertFalse(same[0].any() or same[4].any())
        spec = replace(spec, remainder=1)
        pair = self.execute(spec, linear([4, 3] + [-4] * 8), rows)
        self.assertTrue((pair[8] == 0).all())
        self.assertTrue((pair[2] == AMBIGUOUS).all())
        # Jedyny zgodny numer o znikomej masie wymaga odmowy nawet dla progu 0.
        tiny = self.execute(replace(simple(1), remainder=1), linear([60, 10]+[0]*8), rows[:, :64])
        self.assertTrue((tiny[2] == LOW_SCORE).all())
        self.assertFalse(tiny[5].any())


class Export57(Verify):
    def test_empty_batch_validates_and_skips_native_session(self):
        spec, layers = simple(3), linear(None)
        reader = Reader(spec, layers, session=object())  # No native run() on an empty batch.
        rows = np.empty((0, spec.width), np.uint8)
        empty = self.compare(Reader(spec, layers), reader, rows)
        full = Reader(spec, layers).run(np.ones((1, spec.width), np.uint8))
        for port, sample in zip(empty, full, strict=True):
            self.assertEqual(port.shape, sample[:0].shape)
            self.assertEqual(port.dtype, sample.dtype)
        for bad in (rows[:, 1:], rows.astype(np.int8), rows.ravel(), []):
            with self.assertRaises(ValueError):
                reader.run(bad)

    def test_empty_batch_maximum_dimensions_order_and_offline(self):
        raw = source().replace("fields 6", "fields 8").replace("sum(", "sum(identity, identity, ")
        safe, graph = compile_recognition(raw, HERE)
        ai = inspect_recognition(graph, ".onnx")
        self.assertEqual(ai["output"], 8)
        self.assertEqual(tuple(ai["ports"]), PORTS)
        self.assertEqual(tuple(ai["statuses"]), STATUS)
        model = onnx.load_model_from_string(graph)
        self.assertFalse(any(n.domain for n in model.graph.node))
        self.assertFalse(any(t.external_data for t in model.graph.initializer))
        self.assertTrue(set(load(safe)).issubset({t.name for t in model.graph.initializer}))
        a, b = Reader.from_bytes(safe, ".safetensors"), Reader.from_bytes(graph, ".onnx")
        x = np.random.default_rng(35).integers(0, 17, (MAX_BATCH, 512), np.uint8)
        x[0, :64] = 0
        x[1, 0] = 17
        for port in self.compare(a, b, x[:0]):
            self.assertEqual(len(port), 0)
        first = self.compare(a, b, x)
        second = run_recognition(safe, x[:23][::-1])
        for p, q in zip(first, second, strict=True):
            np.testing.assert_array_equal(p[:23][::-1], q)
        self.assertTrue((first[2][:2] == BAD_INPUT).all())
        for bad in (x[:, :511], x[0], x.astype(np.int8), np.tile(x[:1], (MAX_BATCH+1, 1))):
            for reader in a, b:
                with self.assertRaises(ValueError):
                    reader.run(bad)

    def test_twenty_random_networks_never_override_check(self):
        spec = simple()
        rng = np.random.default_rng(6)
        x = rng.integers(0, 17, (32, spec.width), dtype=np.uint8)
        answered = 0
        for _ in range(20):
            layers = ((rng.normal(size=(10, 64)).astype("f4"), rng.normal(size=10).astype("f4")),)
            out, _, status, _, suggestion, *_ = self.execute(spec, layers, x)
            for code, values in ((MATCH, out), (CORRECTED, suggestion)):
                digits = values[status == code].astype(int) - 48
                answered += len(digits)
                self.assertTrue((digits.sum(1) % 10 == 0).all())
        self.assertGreater(answered, 0)


if __name__ == "__main__":
    unittest.main()
