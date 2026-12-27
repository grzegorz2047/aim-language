"""Próby offline na rysunkach AIM Lab 02. Na podstawie testów prototypu Claude’a."""

import io
import itertools
import json
import unittest
from unittest.mock import patch

import numpy as np
import onnx

from examples.roadmap import propose as P


NAMES = ["output", "length", "reason", "confidence"]


class Prototype(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layers = P.weights()
        cls.report = json.loads(P.REPORT.read_text("utf-8"))
        cls.threshold = cls.report["threshold_median"]
        cls.raw = P.MODEL.read_bytes()
        cls.graph = P.session(cls.raw)
        cls.demo = P.demo_rows()
        # Własne obrazy o zmiennym natężeniu, bez UCI i bez twierdzeń o jakości.
        rng = np.random.default_rng(42)
        forms = cls.demo[:4].reshape(-1, P.PIXELS)
        cls.x = forms[rng.integers(0, len(forms), (269, 6))].reshape(269, -1)
        ids = np.arange(len(cls.x))
        cls.x[ids, rng.integers(0, 384, len(ids))] = 8
        cls.x[:len(cls.demo)] = cls.demo

    def same(self, a, b):
        for name, x, y in zip(NAMES, a, b, strict=True):
            self.assertEqual(x.dtype, y.dtype)
            if name == "confidence":
                np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-12)
            else:
                np.testing.assert_array_equal(x, y, name)

    def test_artifact_and_report(self):
        self.assertEqual(P.export(self.layers, 8, self.threshold), self.raw)
        model = onnx.load_model_from_string(self.raw)
        self.assertFalse(any(n.domain for n in model.graph.node))
        self.assertFalse(any(t.external_data for t in model.graph.initializer))
        self.assertEqual((self.report["splits"], self.report["numbers_per_split"]), (20, 6000))
        self.assertEqual(self.report["methods"]["8 propozycji + reguła"]["correct"][0], 82.9)
        self.assertAlmostEqual(self.report["equal_budget"]["roznica"]["correct"][0], 8.6166666667)
        self.assertEqual(self.report["random_confident"]["accepted_wrong"],
                         self.report["random_confident"]["accepted"])

    def test_demo_and_no_overwrite(self):
        with patch.object(P, "digits", side_effect=AssertionError):
            data = P.demo_rows()
            out, size, reason, _ = self.graph.run(NAMES, {"input": data})
            top = P.logits(self.layers, data).reshape(-1, 6, 10).argmax(2)
            np.testing.assert_array_equal(top[1], [2, 9, 2, 6, 2, 2])
            self.assertEqual(np.count_nonzero(data[1] != data[0]), 1)
            self.assertEqual([bytes(o[:n]) for o, n in zip(out, size)],
                             [b"202622", b"202622", b"", b"", b""])
            np.testing.assert_array_equal(reason, [P.OK, P.OK, P.NO_VALID, P.UNSURE, P.BAD_INPUT])
            with patch("sys.stdout", new=io.StringIO()) as stream:
                P.demo()
                self.assertIn("292622", stream.getvalue())
        # Odmowa przed rozpoczęciem kosztownego pomiaru lub eksportu.
        for command, path in (("build", P.MODEL), ("measure", P.REPORT)):
            with patch("sys.argv", ["propose", command, "-o", str(path)]), \
                 patch("sys.stderr", new=io.StringIO()), patch.object(P, "weights", side_effect=AssertionError):
                with self.assertRaises(SystemExit) as exc:
                    P.main()
                self.assertNotEqual(exc.exception.code, 0)

    def test_top_proposals_are_exact(self):
        """Porównaj z pełnym milionem kosztów, przechowując do 10 tys. naraz."""
        self.assertEqual(P.patterns(8).shape, (138, 6))
        rng = np.random.default_rng(2)
        samples = [P.logits(self.layers, self.demo[1]), rng.normal(0, .3, (6, 10)).astype("f4")]
        for one in samples:
            loss = one.max(1, keepdims=True).astype(float) - one
            costs = np.empty(0)
            tail = np.zeros(10000)
            for i in range(4):
                tail += loss[i+2, (np.arange(10000) // 10**i) % 10]
            for a, b in itertools.product(range(10), repeat=2):
                block = loss[0, a] + loss[1, b] + tail
                costs = np.partition(np.r_[costs, block], 7)[:8]
            numbers, actual, _ = P._rank(one[None], 8, 8)
            self.assertEqual(len(np.unique(numbers[0], axis=0)), 8)
            np.testing.assert_allclose(actual[0], np.sort(costs), atol=1e-9)

    def test_rule_rejects_every_single_wrong_digit(self):
        rng = np.random.default_rng(1)
        n, _ = P.sample(rng, np.arange(10), np.arange(10), 200)
        for field, shift in itertools.product(range(6), range(1, 10)):
            m = n.copy()
            m[:, field] = (m[:, field] + shift) % 10
            self.assertFalse(P.check(m).any())

    def test_formats_and_batches_agree(self):
        whole = P.run(self.layers, self.x, 8, self.threshold)
        self.same(whole, self.graph.run(NAMES, {"input": self.x}))
        for size in (1, 7, 33):
            parts = [self.graph.run(NAMES, {"input": self.x[i:i+size]})
                     for i in range(0, len(self.x), size)]
            self.same([np.concatenate(p) for p in zip(*parts)], whole)
        empty = self.graph.run(NAMES, {"input": self.x[:0]})
        self.assertEqual([v.shape for v in empty], [(0, 6), (0,), (0,), (0,)])
        self.same(P.run(self.layers, self.x[:0], 8, self.threshold), empty)
        for batch in (self.x[:, :64], self.x.astype(np.int8), self.x[0]):
            with self.assertRaises(ValueError):
                P.run(self.layers, batch)

    def test_any_network_can_only_answer_within_the_rule(self):
        answered = 0
        baseline = P.export(self.layers)
        for seed, scale in itertools.product(range(4), (1e-3, 1, 30)):
            rng = np.random.default_rng(seed)
            layers = [(rng.normal(0, scale, w.shape).astype("f4"),
                       rng.normal(0, scale, b.shape).astype("f4")) for w, b in self.layers]
            raw = P.export(layers)
            self.assertTrue(P.audit(baseline, raw))
            out, size, reason, _ = P.session(raw).run(NAMES, {"input": self.x})
            taken = reason == P.OK
            answered += taken.sum()
            self.assertTrue(P.check(out[taken].astype(int) - 48).all())
            self.assertFalse(out[~taken].any() or size[~taken].any())
            if scale == 1e-3:
                self.assertFalse((P.run(layers, self.x[:32], 8, .9)[2] == P.OK).any())
        # Pojedyncza sieć może odmówić zawsze. Sprawdź, czy cały test obejmuje też przyjęcia.
        self.assertGreater(answered, 0)

    def test_out_of_distribution_images_and_tiny_masses(self):
        # Pierwsza wersja bez dolnej granicy masy dawała na tym szumie
        # trzy różne decyzje wskutek zaokrąglenia przy odejmowaniu od 1.
        noise = np.random.default_rng(42).integers(0, 17, (269, 384), dtype=np.uint8)
        numpy = P.run(self.layers, noise, 8, self.threshold)
        onnx = self.graph.run(NAMES, {"input": noise})
        self.same(numpy, onnx)
        for out, size, reason, score in (numpy, onnx):
            self.assertTrue(np.isfinite(score).all())
            good = reason == P.OK
            self.assertTrue(P.check(out[good].astype(int) - 48).all())
            self.assertFalse(out[~good].any() or size[~good].any())
        z = P.logits(self.layers, noise).reshape(-1, 6, 10)
        candidates, _, mass = P._rank(z, 8, 8)
        valid = P.check(candidates)
        first = mass[np.arange(len(z)), valid.argmax(axis=1)]
        tiny = valid.any(axis=1) & (first < P.MIN_MASS)
        self.assertTrue(tiny.any())
        self.assertTrue(tiny[[21, 226, 241]].all())
        # Nawet z wyłączonym progiem oceny nie akceptuj znikomej masy.
        subset = noise[tiny]
        result = P.run(self.layers, subset, 8, 0)
        self.same(result, P.session(P.export(self.layers)).run(NAMES, {"input": subset}))
        self.assertTrue((result[2] == P.UNSURE).all())
        self.assertFalse(result[0].any() or result[1].any() or result[3].any())

    def test_all_ties_and_constant_refusal(self):
        zero = [(w * 0, b * 0) for w, b in self.layers]
        x = self.demo[:4]
        for threshold in (0., .9):
            result = P.run(zero, x, 8, threshold)
            self.same(result, P.session(P.export(zero, 8, threshold)).run(NAMES, {"input": x}))
            if not threshold:
                self.assertEqual(bytes(result[0][0]), b"000000")
            else:
                self.assertTrue((result[2] == P.UNSURE).all())
                self.assertFalse(result[0].any() or result[1].any())

    def test_bad_input_stops_only_its_row(self):
        x = self.demo.copy()
        x[1, 100] = 17
        x[3, 64:128] = 0
        out, size, reason, _ = self.graph.run(NAMES, {"input": x})
        self.assertTrue((reason[[1, 3]] == P.BAD_INPUT).all())
        self.assertFalse(out[[1, 3]].any() or size[[1, 3]].any())
        clean = self.graph.run(NAMES, {"input": self.demo})
        np.testing.assert_array_equal(out[[0, 2, 4]], clean[0][[0, 2, 4]])
        self.same(P.run(self.layers, x, 8, self.threshold), self.graph.run(NAMES, {"input": x}))

    def test_audit_sees_changed_rule_and_threshold(self):
        self.assertFalse(P.audit(self.raw, P.export(self.layers, 8, .5)))
        self.assertFalse(P.audit(self.raw, P.export(self.layers, 4, self.threshold)))
        with patch.object(P, "LUHN", np.zeros_like(P.LUHN)):
            self.assertFalse(P.audit(self.raw, P.export(self.layers, 8, self.threshold)))
        with patch.object(P, "MIN_MASS", 1e-12):
            self.assertFalse(P.audit(self.raw, P.export(self.layers, 8, self.threshold)))
        for k, t in ((0, .9), (9, .9), (4, np.nan), (3, 2)):
            with self.assertRaises(ValueError):
                P.export(self.layers, k, t)

    def test_threshold_accepts_whole_group_of_equal_scores(self):
        score = np.array([.9, .8, .8, .7])
        self.assertEqual(P.threshold_for(score, np.array([True, True, False, True]), 0.0), .9)
        self.assertEqual(P.threshold_for(score, np.array([False, True, True, True]), 0.0), float("inf"))
        self.assertEqual(P.threshold_for(score, np.array([True] * 4), 0.0), .7)

    def test_measurement_without_external_data(self):
        labels = np.tile(np.arange(10), 12)
        images = np.tile(self.demo[0, :64], (len(labels), 1))
        with patch.object(P, "digits", return_value=(images, labels)):
            zero = [(w * 0, b * 0) for w, b in self.layers]
            report = P.measure(zero, count=18, splits=1, limit=1)
            self.assertEqual(report["images"], 120)
            matched = P.equal_budget(self.layers, count=18, splits=1)
            self.assertIn("roznica", matched)


if __name__ == "__main__":
    unittest.main()
