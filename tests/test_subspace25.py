"""Kontrole podprzestrzeni na syntetycznych wektorach o znanym rozkładzie."""

import json
import unittest

import numpy as np

from tools.qwen4.subspace import analyze, prepare


def interleave(train, test):
    a = np.empty((len(train) + len(test), train.shape[1]), "f4")
    a[::2], a[1::2] = train, test
    return a


class Subspace(unittest.TestCase):
    def test_shared_space_with_different_vectors_and_row_counts(self):
        rng = np.random.default_rng(42)
        directions = rng.normal(size=(3, 64))
        base = (rng.normal(size=(19, 3)) @ directions).astype("f4")
        target = (rng.normal(size=(26, 3)) @ directions).astype("f4")
        for a in (base, target):
            a.setflags(write=False)
        stats, arrays = prepare(base, target)
        self.assertEqual(stats, analyze(base, target))
        self.assertEqual(json.loads(json.dumps(stats, allow_nan=False)), stats)
        self.assertEqual((stats["base_rank"], stats["target_rank"], stats["rank"]), (3, 3, 3))
        self.assertEqual((stats["base_train_rows"], stats["target_train_rows"],
                          stats["test_rows"]), (10, 13, 13))
        self.assertEqual(stats["random_energy"], 3 / 64)
        self.assertLess(stats["shuffled_energy"], .25)
        self.assertLess(stats["shuffled_overlap"], .25)
        for key in ("base_energy", "target_energy", "overlap"):
            self.assertAlmostEqual(stats[key], 1., places=6)
        for name, a in arrays.items():
            self.assertEqual(a.dtype, np.float32)
            self.assertTrue(a.flags.c_contiguous)
            self.assertFalse(np.shares_memory(a, base) or np.shares_memory(a, target))
            if name != "test":
                self.assertEqual(a.shape, (3, 64))
                np.testing.assert_allclose(a @ a.T, np.eye(3), atol=1e-6)
        np.testing.assert_array_equal(arrays["test"], target[1::2])

    def test_orthogonal_spaces_and_energy_is_weighted_by_squared_norm(self):
        x, y = np.eye(8, dtype="f4")[:2]
        base = interleave(np.stack((x, -x)), np.stack((y,)))
        target = interleave(np.stack((y, y)), np.stack((3*x + 4*y, 5*x + 12*y)))
        stats = analyze(base, target)
        self.assertEqual(stats["rank"], 1)
        self.assertEqual(stats["overlap"], 0.)
        self.assertAlmostEqual(stats["base_energy"], 34 / 194)
        self.assertAlmostEqual(stats["target_energy"], 160 / 194)
        target[1::2] = y
        stats = analyze(base, target)
        self.assertEqual((stats["base_energy"], stats["target_energy"]), (0., 1.))

    def test_test_rows_cannot_influence_fits_rank_or_shuffle(self):
        unit = np.eye(11, dtype="f4")
        base = interleave(unit[:3], unit[3:6])
        target = interleave(unit[:2], unit[:2])
        first, a = prepare(base, target, seed=18)
        self.assertEqual((first["base_rank"], first["target_rank"], first["rank"]), (3, 2, 2))
        base[1::2] = unit[8:11] * 1e20
        target[1::2] = unit[6:8] * 1e20
        second, b = prepare(base, target, seed=18)
        self.assertEqual((first["target_energy"], second["target_energy"]), (1., 0.))
        for key in ("base", "target", "shuffled"):
            np.testing.assert_array_equal(a[key], b[key])
        for key in ("rank", "overlap", "shuffled_overlap", "random_energy"):
            self.assertEqual(first[key], second[key])
        order = np.random.default_rng(18).permutation(11)
        np.testing.assert_array_equal(a["shuffled"], a["base"][:, order])

    def test_report_can_be_recomputed_from_the_exported_arrays(self):
        rng = np.random.default_rng(17)
        base = rng.normal(size=(33, 40)).astype("f4").T
        target = rng.normal(size=(25, 33)).astype("f4")
        report, arrays = prepare(base, target, rank=6, seed=98)
        self.assertEqual(report["rank"], 6)
        test = arrays["test"].astype("f8")
        own = arrays["target"].astype("f8")
        for key in ("base", "target", "shuffled"):
            basis = arrays[key].astype("f8")
            score = np.linalg.norm(test @ basis.T) ** 2 / np.linalg.norm(test) ** 2
            self.assertAlmostEqual(report[key + "_energy"], score, places=12)
        for key, name in (("base", "overlap"), ("shuffled", "shuffled_overlap")):
            gram = own @ arrays[key].astype("f8").T
            self.assertAlmostEqual(report[name], np.linalg.norm(gram) ** 2 / 6, places=12)
        self.assertFalse(report["tied_cutoff"])

    def test_tied_cutoff_and_extreme_finite_values(self):
        eye = np.eye(8, dtype="f4")
        x = interleave(eye[:3], eye[:3])
        self.assertTrue(analyze(x, x, rank=2)["tied_cutoff"])
        for value in (np.finfo("f4").max, np.finfo("f4").smallest_subnormal):
            with self.subTest(value=value), np.errstate(all="raise"):
                y = eye[:1] * value
                result = analyze(y, np.vstack((y, y)))
                self.assertEqual((result["rank"], result["base_energy"]), (1, 1.))

    def test_empty_zero_nonfinite_wrong_dtype_and_dimension_errors(self):
        x = np.eye(8, dtype="f4")
        for bad in (None, [[]], x[0], x.astype("f8"), x[:0], x[:, :7], np.zeros_like(x),
                    np.full_like(x, np.nan), np.full_like(x, np.inf),
                    np.broadcast_to(x[0], (1 << 20, 8))):
            with self.assertRaises(ValueError):
                analyze(bad, x)
        for bad in (x[:1], np.eye(9, dtype="f4"), interleave(x[:3], np.zeros_like(x[:3])),
                    interleave(np.zeros_like(x[:3]), x[:3])):
            with self.assertRaises(ValueError):
                analyze(x, bad)
        for args in (dict(rank=True), dict(rank=1.5), dict(rank=0), dict(rank=-1),
                     dict(seed=False), dict(seed=2.), dict(seed=-1)):
            with self.assertRaises(ValueError):
                analyze(x, x, **args)
