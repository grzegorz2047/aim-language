"""Synthetic controls for exact FP16 storage and inverse power-of-two scales."""

import unittest

import numpy as np

from tools.qwen4.half_exact import encode


class HalfExact(unittest.TestCase):
    def roundtrip(self, weights, shape=(), *, normal=True):
        weights.setflags(write=False)
        half, scale = encode(weights)
        self.assertEqual(half.shape, weights.shape)
        self.assertTrue(half.flags.c_contiguous)
        self.assertEqual(half.dtype, np.float16)
        self.assertIsInstance(scale, np.ndarray)
        self.assertEqual((scale.dtype, scale.shape), (np.float32, shape))
        self.assertTrue(np.all(np.frexp(scale)[0] == .5))
        restored = half.astype(np.float32) * scale
        np.testing.assert_array_equal(restored.view("u4"), weights.view("u4"))
        if normal:
            magnitude = half.view("u2") & 0x7fff
            self.assertFalse(np.any((magnitude > 0) & (magnitude < 1024)))
        return half, scale

    def test_signed_zero_and_native_range(self):
        zeros = np.array([[0., -0.], [-0., 0.]], "f4")
        for data in (zeros, np.vstack((zeros, [65504, -2**-14])).astype("f4")):
            half, scale = self.roundtrip(data)
            self.assertEqual(float(scale), 1.)
            np.testing.assert_array_equal(np.signbit(half), np.signbit(data))

    def test_scalar_shift_extremes_and_empty_magnitude_row(self):
        for value, inverse in ((2**-29, 2**-15), (2**127, 2**112), (2**-149, 2**-135)):
            data = np.array([[0., -0.], [value, -value]], "f4")
            _, scale = self.roundtrip(data)
            self.assertEqual(float(scale), inverse)

    def test_broadcast_on_either_axis_and_non_contiguous_input(self):
        data = np.array([[2**-40, -2**-45, 0.], [2**21, 2**20, -0.]], "f4")
        self.roundtrip(data[:, ::-1], (2, 1))
        self.roundtrip(data.T, (1, 2))
        # A scalar would be exact but would encode the smaller value as subnormal.
        data = np.array([[2**-24, 2**15], [2**-23, -2**14]], "f4")
        self.roundtrip(data, (1, 2))

    def test_subnormal_only_when_neither_axis_can_eliminate_it(self):
        data = np.array([[2**-24, 65504], [-65504, -2**-24]], "f4")
        half, scale = self.roundtrip(data, normal=False)
        self.assertEqual(float(scale), 1.)
        self.assertEqual(int(half.view("u2")[0, 0]), 1)
        self.assertIsNone(encode(np.array([[2**-25, 65504], [-65504, -2**-25]], "f4")))

    def test_verify_last_chunk_and_keep_deterministic_row_scales(self):
        data = np.ones((513, 1024), "f4")
        data[-1] *= 2**-50
        first = self.roundtrip(data, (513, 1))
        for a, b in zip(first, encode(data)):
            self.assertEqual(a.tobytes(), b.tobytes())
        damaged = data.copy()
        damaged.view("u4")[-1, -1] ^= 1
        self.assertIsNone(encode(damaged))

    def test_invalid_or_inexact_input(self):
        for value in (np.nan, np.inf, -np.inf, np.finfo("f4").max, 1. + 2**-23):
            self.assertIsNone(encode(np.array([[value]], "f4")))
        for bad in (None, [[1.]], np.ones((2, 3)), np.ones((2, 3), "f2"),
                    np.ones(2, "f4"), np.ones((2, 0), "f4"), np.ones((1, 2, 3), "f4"),
                    np.ma.array([[1.]], mask=True, dtype="f4")):
            self.assertIsNone(encode(bad))


if __name__ == "__main__":
    unittest.main()
