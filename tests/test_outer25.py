import unittest

import numpy as np

from aim_lang.net.outer import factor, restore


class OuterProductTests(unittest.TestCase):
    def roundtrip(self, matrix):
        source = matrix.tobytes()
        matrix.setflags(write=False)
        parts = factor(matrix)
        self.assertIsNotNone(parts)
        self.assertIn(len(parts), (2, 4))
        for i, vector in enumerate(parts):
            self.assertEqual(vector.dtype, np.uint32 if i == 2 else np.float32)
            self.assertEqual(vector.ndim, 1)
            self.assertTrue(vector.flags.c_contiguous)
            self.assertFalse(np.shares_memory(vector, matrix))
        result = restore(matrix.shape, parts)
        self.assertTrue(result.flags.c_contiguous)
        self.assertEqual(result.shape, matrix.shape)
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(result.tobytes(), source)
        self.assertEqual(matrix.tobytes(), source)
        return parts

    def test_exact_and_perturbed_pivots(self):
        v = np.arange(1, 65, dtype=np.float32)
        clean = np.multiply.outer(v, v)
        self.assertEqual(len(self.roundtrip(clean)), 2)
        matrix = clean.copy()
        matrix[0, 0] = -83
        parts = self.roundtrip(matrix)
        self.assertEqual(parts[2].tolist(), [0])
        self.assertEqual(parts[3].tolist(), [-83.0])
        matrix = matrix.copy()
        matrix[63, 63] = np.finfo(np.float32).max
        matrix[2, 19] = -0.0
        with np.errstate(all="raise"):
            parts = self.roundtrip(matrix)
        self.assertEqual(parts[2].tolist(), [0, 147, 4095])
        self.assertTrue(np.signbit(parts[3][1]))

    def test_signed_zeros_and_subnormal_exceptions(self):
        matrix = np.full((32, 32), -0.0, np.float32)
        matrix[0, 0] = 0.0
        matrix[0, 7] = np.finfo(np.float32).smallest_subnormal
        parts = self.roundtrip(matrix)
        self.assertEqual(parts[2].tolist(), [0, 7])
        self.assertFalse(np.signbit(parts[3][0]))
        # Niezerowe wektory ze znakami zmieniają znak zer w kolejnych kolumnach.
        left = np.array([1., -1., 0., -0., 4., -8., 2., -2.], np.float32)
        right = np.arange(-8, 8, dtype=np.float32)
        self.roundtrip(np.multiply.outer(left, right))

    def test_indices_across_wide_and_tall_tiles(self):
        for shape in ((8, 65541), (65541, 8)):
            with self.subTest(shape=shape):
                matrix = np.full(shape, 2.0, np.float32)
                chosen = [65535, 65536, 65537, matrix.size - 2]
                matrix.ravel()[chosen] = [-12.5, 0.0, -0.0, 7.0]
                parts = self.roundtrip(matrix)
                self.assertEqual(parts[2].tolist(), chosen)

    def test_falls_back_instead_of_casting_or_fitting_noise(self):
        rng = np.random.default_rng(16)
        for value in (rng.normal(size=(64, 64)).astype(np.float32),
                      np.ones((8, 8), np.float64), np.ones((8, 8), np.int32),
                      np.ones((8, 8), np.float32).T, np.empty((0, 9), np.float32),
                      np.ones((1, 64), np.float32), np.ones((8, 8, 8), np.float32),
                      np.full((8, 8), np.nan, np.float32), np.full((8, 8), np.inf, np.float32),
                      [[1, 2], [3, 4]]):
            self.assertIsNone(factor(value))

    def test_restore_shape_arity_and_types(self):
        x = np.arange(8, dtype=np.float32)
        for shape in ((7, 8), (8, 8, 1), [8, 8], (0, 1), (True, 8), (8, 8.0), (1, 2**40)):
            with self.assertRaises(ValueError):
                restore(shape, (x, x))
        for parts in ((), [x, x], (x,), (x, x, x), (x, x, x, x, x), (x.tolist(), x),
                      (x[::-1], x), (x, x.astype(np.float64)), (x[:, None], x),
                      (x, x.astype(np.int32)), (x, np.full(8, np.inf, np.float32)),
                      (np.full(8, np.nan, np.float32), x), (x, np.full(8, np.finfo("f4").max, "f4"))):
            with self.assertRaises(ValueError):
                restore((8, 8), parts)

    def test_restore_rejects_malformed_overrides(self):
        x = np.arange(8, dtype=np.float32)
        idx = np.array([0, 1], np.uint32)
        vals = np.array([3, -1], np.float32)
        for bad_idx, bad_vals in (
                (idx[:0], vals[:0]), (idx, vals[:1]), (idx.astype("i4"), vals),
                (idx, vals.astype("f8")), (idx[None, :], vals), (idx, vals[None, :]),
                (idx, np.array([0, np.nan], np.float32)), (idx, np.array([np.inf, 0], np.float32)),
                (np.array([0, 0], np.uint32), vals), (np.array([4, 3], np.uint32), vals),
                (np.array([0, 64], np.uint32), vals), (np.array([0, 2**32-1], np.uint32), vals),
                (np.arange(5, dtype=np.uint32), np.zeros(5, np.float32))):
            with self.assertRaises(ValueError):
                restore((8, 8), (x, x, bad_idx, bad_vals))

    def test_restore_override_limit_is_inclusive(self):
        v = np.ones(8, np.float32)
        indices = np.array([0, 3, 41, 63], np.uint32)
        values = np.array([0., -0., 7., -3.], np.float32)
        result = restore((8, 8), (v, v, indices, values))
        self.assertEqual(result.ravel()[indices].tobytes(), values.tobytes())
        self.assertEqual(np.count_nonzero(result != 1), 4)
