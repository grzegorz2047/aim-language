"""Numerical controls for pack, group, GLS and exact binomial limits."""

import math
import statistics
import unittest

import numpy as np

from tools.qwen4.smol_bounds import binomial_upper, mean_bounds


def _survival(t, df):
    # t = sqrt(df) tan(theta) reduces the density to a constant times
    # cos(theta)**(df-1). Integrate by parts for both odd and even df.
    def integral(theta):
        s, c = math.sin(theta), math.cos(theta)
        value, start = (theta, 2) if df % 2 else (s, 3)
        for n in range(start, df, 2):
            value = ((n-1)*value + s*c**(n-1)) / n
        return value

    return .5 * (1 - integral(math.atan(t/math.sqrt(df))) / integral(math.pi/2))


class MeanTests(unittest.TestCase):
    def test_constants_and_unit_scaling(self):
        names = {"mean", "lower", "upper", "pack_lower", "pack_upper", "group_lower",
                 "group_upper", "gls_lower", "gls_upper"}
        for value in (0., -3.2, 1.e-290, 1.e290):
            got = mean_bounds(value for _ in range(330))
            self.assertEqual(got, dict.fromkeys(names, value))
        data = np.linspace(-1., 2., 330)
        original = mean_bounds(data)
        for scale in (1.e-200, 1.e200):
            scaled = mean_bounds(data * scale)
            for name in names:
                self.assertAlmostEqual(scaled[name]/scale, original[name], places=13)

    def test_direct_t_and_whitened_least_squares(self):
        values = np.random.default_rng(1524).normal(size=330)
        values[0] += 10  # The first triplet has extra weight in the GLS fit.
        packs = values.reshape(55, 6).mean(1)
        groups = values.reshape(11, 30).mean(1)
        # Independent dense reference using the full triplet covariance.
        indices = np.arange(330)
        cov = .5**np.abs(indices[:, None] - indices)
        y, x = np.linalg.solve(np.linalg.cholesky(cov), np.column_stack((values, np.ones(330)))).T
        estimate = float((x @ y)/(x @ x))
        self.assertNotAlmostEqual(estimate, values.mean())
        gls_se = np.linalg.norm(y - estimate*x) / (math.sqrt(329)*np.linalg.norm(x))
        for alpha in (.025, .05):
            result = mean_bounds(values, alpha)
            self.assertAlmostEqual(result["mean"], statistics.fmean(values), places=14)
            for name, center, se, df in (
                ("pack", values.mean(), statistics.stdev(packs)/math.sqrt(55), 54),
                ("group", values.mean(), statistics.stdev(groups)/math.sqrt(11), 10),
                ("gls", estimate, gls_se, 329),
            ):
                for side, sign in (("lower", -1), ("upper", 1)):
                    t = sign * (result[name+"_"+side] - center)/se
                    self.assertAlmostEqual(_survival(t, df), alpha, places=13)
            self.assertEqual(result["lower"], min(result[k + "_lower"] for k in ("pack", "group", "gls")))
            self.assertEqual(result["upper"], max(result[k + "_upper"] for k in ("pack", "group", "gls")))

    def test_order_is_preserved_within_and_between_packs(self):
        # Five contiguous positive packs have a wider group spread than a
        # single positive pack in each of five consecutive groups.
        clustered = np.r_[np.ones(30), np.zeros(300)]
        dispersed = np.zeros((11, 5, 6))
        dispersed[:5, 0] = 1
        a = mean_bounds(clustered)
        b = mean_bounds(dispersed.ravel())
        self.assertEqual(a["mean"], b["mean"])
        self.assertAlmostEqual(a["pack_upper"], b["pack_upper"])
        self.assertGreater(a["group_upper"], b["group_upper"])
        self.assertNotAlmostEqual(a["gls_upper"], b["gls_upper"])
        v = np.arange(330).reshape(55, 6)
        a = mean_bounds(v.ravel())
        b = mean_bounds(v[:, ::-1].ravel())
        for key in ("mean", "pack_upper", "group_upper"):
            self.assertEqual(a[key], b[key])
        self.assertNotAlmostEqual(a["gls_upper"], b["gls_upper"])

    def test_equal_pack_means_cannot_hide_alternating_triplet_costs(self):
        bounds = mean_bounds([.097, -.103] * 165)
        for key in ("mean", "pack_upper", "group_upper"):
            self.assertAlmostEqual(bounds[key], -.003)
        self.assertGreater(bounds["gls_upper"], math.log(1.01))
        self.assertEqual(bounds["upper"], bounds["gls_upper"])
        self.assertEqual(bounds["lower"], bounds["gls_lower"])

    def test_rejects_bad_design_values_and_alpha(self):
        for data in (None, [], [1]*329, [1]*331, np.ones((330, 1)),
                     *([1]*329+[bad] for bad in (math.inf, -math.inf, math.nan, "2", True, None))):
            with self.assertRaises(ValueError):
                mean_bounds(data)
        for a in (None, False, 0., .01, .1, math.nan, ".025"):
            with self.assertRaises(ValueError):
                mean_bounds([1]*330, a)
            with self.assertRaises(ValueError):
                binomial_upper(0, 55, a)


class BinomialTests(unittest.TestCase):
    def test_all_counts_at_both_design_sizes(self):
        for alpha in (.025, .05):
            for n in (1, 2, 6, 55, 330):
                last = 0.0
                choose = [math.comb(n, i) for i in range(n)]
                for k in range(n):
                    p = binomial_upper(k, n, alpha)
                    self.assertGreater(p, last)
                    self.assertLess(p, 1)
                    # Check the result using the exact coefficient expansion.
                    cdf = math.fsum(choose[j] * p**j * (1-p)**(n-j) for j in range(k+1))
                    self.assertAlmostEqual(cdf, alpha, places=12)
                    last = p
                self.assertEqual(binomial_upper(n, n, alpha), 1.0)

    def test_zero_and_one_event_at_large_n(self):
        for alpha in (.025, .05):
            n = 10**12
            p = binomial_upper(0, n, alpha)
            self.assertGreater(p, 0.)
            self.assertAlmostEqual(math.exp(n * math.log1p(-p)), alpha, places=14)
            q = binomial_upper(1, n, alpha)
            self.assertGreater(q, p)
            self.assertAlmostEqual(math.exp((n-1)*math.log1p(-q))*(1-q+n*q), alpha, places=14)
        self.assertAlmostEqual(binomial_upper(0, 330, .05), .00903689616010681)
        self.assertAlmostEqual(binomial_upper(0, 55, .05), .05301105495125377)
        self.assertEqual(binomial_upper(np.int64(6), np.int64(10)), binomial_upper(6, 10))

    def test_rejects_noncounts_or_impossible_counts(self):
        for k, n in ((0, 0), (0, -1), (-1, 55), (56, 55), (True, 1), (0, True),
                     (0., 2), (1, 2.), (None, 55), (1, "55")):
            with self.assertRaises(ValueError):
                binomial_upper(k, n)
