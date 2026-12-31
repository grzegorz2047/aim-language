"""Verify the stored subspace predictor independently of the floating-point fit."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from aim_lang.weights.archive import compress
from tools.qwen4 import subspace_storage as ss


def expected_record(a):
    raw = a.tobytes()
    lanes = b"".join(raw[i::a.itemsize] for i in range(a.itemsize))
    choices = {"raw": raw, "zstd5": compress(raw), "bytelanes_zstd5": compress(lanes)}
    mode = min(choices, key=lambda key: len(choices[key]))
    return mode, len(choices[mode]) + (11 if a.dtype == np.int16 else 9)


class SubspaceStorageTests(unittest.TestCase):
    def test_sizes_include_every_record_and_both_exponents(self):
        test = (np.arange(2048, dtype=np.float32).reshape(32, 64) % 5 - 2)[:, ::2]
        test *= .25
        test[1, 0] = -0.0
        basis = np.eye(3, 32, dtype=np.float32)
        report = ss.storage(test, basis)
        self.assertEqual(json.loads(json.dumps(report)), report)
        self.assertIs(report["exact"], True)
        self.assertIs(report["optimization_accepted"], False)
        self.assertEqual(report["raw_bytes"], test.nbytes)
        # Unit axes and quarters are exactly representable. Predict only the first three columns.
        predicted = np.zeros_like(test)
        predicted[:, :3] = test[:, :3]
        predicted[1, 0] = 0.0
        xor = test.view("u4") ^ predicted.view("u4")
        self.assertEqual(report["corrected_values"], int(np.count_nonzero(xor)))
        for key, a in (("reference", test), ("basis", (basis * 16384).astype("i2")),
                       ("coefficient", (test[:, :3] * 32768).astype("i2")), ("correction", xor)):
            self.assertEqual((report[key + "_mode"], report[key + "_bytes"]), expected_record(a))
        self.assertEqual(report["candidate_bytes"], sum(report[k + "_bytes"]
                                                       for k in ("basis", "coefficient", "correction")))

    def test_signed_zero_needs_a_bit_correction_and_tiny_headers_count(self):
        report = ss.storage(np.array([[-0.0]], np.float32), np.zeros((1, 1), np.float32))
        self.assertTrue(report["exact"])
        self.assertEqual(report["corrected_values"], 1)
        self.assertEqual((report["reference_bytes"], report["candidate_bytes"]), (13, 39))
        self.assertEqual(report["reference_mode"], "raw")

    def test_integer_decoder_accumulates_beyond_int32_and_only_reads_records(self):
        basis = np.full((4, 5), 32767, dtype=np.int16)
        coeff = np.full((2, 4), 32767, dtype=np.int16)
        coeff[1] *= -1
        dot = 4 * (32767 ** 2)
        expected = np.ldexp(np.array([dot, -dot], dtype=np.float32), -20)
        expected = np.repeat(expected[:, None], 5, axis=1)
        correction = np.zeros((2, 5), dtype=np.uint32)
        correction[0, 0], correction[1, 2] = 1, 0x80000000
        blobs = ss._pack(basis, -12), ss._pack(coeff, -8), ss._pack(correction)
        with patch.object(np, "einsum", side_effect=AssertionError("refit")), \
                patch.object(ss, "_quantize", side_effect=AssertionError("requantized")):
            restored = ss._restore(*blobs)
        np.testing.assert_array_equal(restored.view("u4"), expected.view("u4") ^ correction)

    def test_target_shape_and_bitwise_failure_are_reported(self):
        rng = np.random.default_rng(625)
        test = rng.standard_normal((128, 2048), dtype=np.float32)
        basis = np.eye(16, 2048, dtype=np.float32)
        test.view("u4")[0, 0] = 1
        self.assertTrue(ss.storage(test, basis)["exact"])
        restore = ss._restore

        def faulty(*blobs):
            result = restore(*blobs)
            result.view("u4")[0, 0] ^= 1
            return result

        with patch.object(ss, "_restore", faulty):
            report = ss.storage(test[:2], basis)
        self.assertFalse(report["exact"])
        self.assertFalse(report["optimization_accepted"])

    def test_input_and_record_limits(self):
        x = np.ones((2, 4), dtype=np.float32)
        for bad in (x.astype("f8"), x.ravel(), x[:0], x[:, :-1], x * np.inf, x * np.nan,
                    np.ones((5, 4), np.float32), np.broadcast_to(x[0], (65536, 4))):
            with self.assertRaises(ValueError):
                ss.storage(x, bad)
        blob = ss._pack(x)
        for broken in (blob[:3], blob[:-1], blob + b"x", b"\xff" + blob[1:],
                       ss._HEADER.pack(0, 65535, 65535, 1) + b"x"):
            with self.assertRaises(ValueError):
                ss._unpack(broken)
        with self.assertRaises(ValueError):
            ss._restore(blob, blob, blob)
