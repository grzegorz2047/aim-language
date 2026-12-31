"""Kontrole na niezależnych, syntetycznych macierzach SwiGLU."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from tools.qwen4 import align as alignment
from tools.qwen4.align import align


def weights(seed=25, hidden=17, width=19, out=15):
    rng = np.random.default_rng(seed)
    return {k: rng.normal(size=shape).astype("f4")
            for k, shape in (("gate", (hidden, width)), ("up", (hidden, width)),
                             ("down", (out, hidden)))}


def transform(source, order, signs):
    return dict(gate=source["gate"][order], up=source["up"][order] * signs[:, None],
                down=source["down"][:, order] * signs[None, :])


class Alignment(unittest.TestCase):
    def test_identity_readonly_and_mixed_shapes(self):
        source = weights()
        for a in source.values():
            a.setflags(write=False)
        p, s, report = align(source, source)
        self.assertEqual((p.dtype, s.dtype), (np.int32, np.int8))
        np.testing.assert_array_equal(p, np.arange(17))
        np.testing.assert_array_equal(s, np.ones(17))
        self.assertEqual([report[k] for k in ("hidden", "width", "out")], [17, 19, 15])
        self.assertEqual(report["permuted"], 0)
        self.assertEqual(report["negative_signs"], 0)
        self.assertEqual(report["strong_test"], 17)
        self.assertEqual(report["exact"], dict(gate=17, up=17, down=17, all=17))
        self.assertEqual(report["exact_baseline"], report["exact"])
        for split in ("train", "test", "baseline", "baseline_train"):
            for key in ("gate", "up", "down", "mean"):
                self.assertAlmostEqual(report[split][key], 1.)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_known_permutation_and_common_sign_including_signed_zero(self):
        source = weights()
        source["up"][:, 1] = -0.
        source["down"][0, :] = 0.
        rng = np.random.default_rng(42)
        order = rng.permutation(17)
        signs = rng.choice([-1, 1], 17).astype("i1")
        target = transform(source, order, signs)
        before = [a.tobytes() for w in (source, target) for a in w.values()]
        p, s, report = align(source, target)
        np.testing.assert_array_equal(p, order)
        np.testing.assert_array_equal(s, signs)
        self.assertEqual(report["negative_signs"], int((signs < 0).sum()))
        self.assertEqual(report["permuted"], int((order != np.arange(17)).sum()))
        self.assertEqual(report["exact"]["all"], 17)
        self.assertEqual(report["exact_baseline"]["all"], int(((order == np.arange(17)) & (signs == 1)).sum()))
        self.assertAlmostEqual(report["test"]["mean"], 1.)
        self.assertLess(report["baseline"]["mean"], report["test"]["mean"])
        self.assertEqual(before, [a.tobytes() for w in (source, target) for a in w.values()])
        target["up"][4, 1] *= -1
        _, _, report = align(source, target)
        self.assertEqual(report["exact"], dict(gate=17, up=16, down=17, all=16))
        self.assertAlmostEqual(report["test"]["mean"], 1.)

    def test_one_damaged_output_column(self):
        source = weights()
        target = {k: a.copy() for k, a in source.items()}
        target["down"][1::2, 6] *= -1
        p, s, report = align(source, target)
        np.testing.assert_array_equal(p, np.arange(17))
        np.testing.assert_array_equal(s, np.ones(17))
        self.assertEqual(report["exact"], dict(gate=17, up=17, down=16, all=16))
        self.assertAlmostEqual(report["test"]["down"], 15 / 17)
        self.assertAlmostEqual(report["test"]["mean"], (2 + 15 / 17) / 3)
        self.assertEqual(report["strong_test"], 16)

    def test_unseen_coordinates_do_not_affect_ranking_signs_or_top(self):
        source = weights()
        target = transform(source, np.roll(np.arange(17), 3), np.full(17, -1, "i1"))
        p, s, initial = align(source, target)
        i = initial["top"]["target"]
        for k, a in target.items():
            x = a.T if k == "down" else a
            x[i, 1::2] *= -1e15
        p2, s2, report = align(source, target)
        np.testing.assert_array_equal(p2, p)
        np.testing.assert_array_equal(s2, s)
        self.assertEqual(initial["train"], report["train"])
        self.assertEqual(initial["baseline_train"], report["baseline_train"])
        top = report["top"]
        self.assertEqual((top["target"], top["base"], top["sign"]), (i, int(p[i]), -1))
        self.assertAlmostEqual(top["train"], 1.)
        self.assertAlmostEqual(top["test"], -1.)
        for k in source:
            self.assertAlmostEqual(top["test_roles"][k], -1.)
        self.assertEqual(report["strong_test"], 16)

    def test_gate_cannot_flip_and_up_down_must_share_sign(self):
        source = {k: np.ones((2, 1) if k == "down" else (1, 2), "f4")
                  for k in ("gate", "up", "down")}
        target = dict(gate=-source["gate"], up=-source["up"], down=source["down"])
        _, signs, report = align(source, target)
        self.assertEqual(signs.tolist(), [1])
        self.assertEqual(report["top"]["test_roles"], dict(gate=-1., up=-1., down=1.))
        self.assertAlmostEqual(report["train"]["mean"], -1 / 3)
        self.assertEqual(report["exact"]["all"], 0)

    def test_global_best_pair_precedes_target_order_even_with_small_tiles(self):
        x = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], "f4")
        y = np.array([[4, 4, 3, 3], [1, 1, 0, 0]], "f4")
        source = dict(gate=x, up=x, down=x.T)
        target = dict(gate=y, up=y, down=y.T)
        for tile in (2, 10):
            with self.subTest(tile=tile), patch.object(alignment, "_TILE", tile):
                p, s, report = align(source, target)
                self.assertEqual(p.tolist(), [1, 0])
                self.assertEqual(s.tolist(), [1, 1])
                self.assertEqual(report["top"]["target"], 1)
                self.assertAlmostEqual(report["test"]["mean"], .8)

    def test_random_weights_have_no_exact_copies(self):
        a = weights(41, 32, 64, 66)
        b = weights(42, 32, 64, 66)
        p, s, report = align(a, b)
        self.assertEqual(sorted(p.tolist()), list(range(32)))
        self.assertTrue(np.all(abs(s) == 1))
        self.assertGreater(report["train"]["mean"], report["test"]["mean"])
        self.assertLess(abs(report["test"]["mean"]), .1)
        self.assertEqual(report["exact"], dict(gate=0, up=0, down=0, all=0))
        self.assertEqual(report["strong_test"], 0)

    def test_zeros_ties_and_extreme_finite_inputs(self):
        for value in (0., np.finfo("f4").max, np.finfo("f4").smallest_subnormal):
            x = np.full((5, 6), value, "f4")
            source = dict(gate=x, up=x, down=x.T)
            with self.subTest(value=value), np.errstate(all="raise"):
                p, s, report = align(source, source)
                self.assertEqual(p.tolist(), list(range(5)))
                self.assertEqual(s.tolist(), [1] * 5)
                self.assertEqual(report["top"]["target"], 0)
                self.assertEqual(report["exact"]["all"], 5)
                self.assertAlmostEqual(report["test"]["mean"], float(bool(value)))

    def test_invalid_shapes_types_and_nonfinite_coordinates(self):
        x = weights()
        for bad in (None, {}, dict(x, extra=1), weights(hidden=18), weights(width=1),
                    weights(out=1), weights(hidden=0), dict(x, gate=x["gate"].astype("f8")),
                    dict(x, up=x["up"][:, 0]), dict(x, down=x["down"].T),
                    dict(x, gate=x["up"][:-1]), dict(x, up=[[1, 2]])):
            with self.assertRaises(ValueError):
                align(x, bad)
        for value in (np.nan, np.inf, -np.inf):
            bad = weights()
            bad["down"][1, 0] = value
            with self.assertRaises(ValueError):
                align(bad, x)
