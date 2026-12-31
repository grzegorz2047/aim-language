"""Sprawdzenie odtwarzania bitów i wyboru kosztu dla reguł FP32."""

import json
import struct
import unittest
import zlib
from decimal import localcontext

import numpy as np

from aim_lang.weights.rules import RULES, decode_f32, encode_f32, predict_f32


def uncompressed(data, limit):
    if len(data) > limit:
        raise ValueError("Przekroczony limit.")
    return data


class FloatRulesTests(unittest.TestCase):
    def test_formula_samples_and_rounding(self):
        codes = struct.pack("<3H", 0x3F80, 0xBF00, 0x0000)
        self.assertEqual(len(RULES), 13)
        for rule, bias in zip(RULES[:-2], (0, 1, -1, .5, -.5, 2, -2, .25, -.25, 4, -4), strict=True):
            with self.subTest(rule=rule):
                expected = struct.pack("<3f", bias + 1, bias - .5, bias)
                self.assertEqual(predict_f32(rule, codes), expected)
        with localcontext() as ctx:
            ctx.prec = 2
            for sign, rule in [(1, "exp(v)"), (-1, "-exp(v)")]:
                expected = struct.pack("<3f", sign * 2.718281828459045, sign * .6065306597126334, sign)
                self.assertEqual(predict_f32(rule, codes), expected)

    def test_13_candidates_compete_with_shuffle(self):
        raw = struct.pack("<4f", 1.0439453125, 1.05615234375, 1.314453125, 1.087890625) * 128
        sizes = []

        def all_sizes(data):
            compressed = zlib.compress(data)
            sizes.append(len(compressed) + 1)
            return compressed

        payload, info = encode_f32(raw, all_sizes)
        self.assertEqual(len(sizes), 14)
        self.assertEqual(info["bytes"], min(sizes))
        self.assertEqual(info["bytes"], len(payload))
        self.assertEqual(info["best_rule"], "1+v")
        self.assertEqual(info["best_exceptions"], 0)
        self.assertEqual(info["values"], 512)
        self.assertEqual(json.loads(json.dumps(info)), info)
        self.assertEqual(decode_f32(payload, len(raw), lambda data, limit: zlib.decompress(data)), raw)

    def test_exact_neg_exp(self):
        # -exp(-0.2578125), -exp(-2.859375) w układzie FP32 LE.
        pair = bytes.fromhex("4c d2 45 bf 31 b8 6a bd")
        self.assertEqual(predict_f32("-exp(v)", struct.pack("<2H", 0xBE84, 0xC037)), pair)
        raw = pair * 80
        payload, info = encode_f32(raw, bytes)
        self.assertEqual(info["rule"], "-exp(v)")
        self.assertEqual(info["exceptions"], 0)
        self.assertEqual(decode_f32(payload, len(raw), uncompressed), raw)

    def test_exceptions_are_bits_including_negative_zero_nan_and_subnormal(self):
        rng = np.random.default_rng(42)
        raw = rng.integers(0x3700, 0x3B00, size=600, dtype="<u4") << 16
        bits = [0x80000000, 0x00000000, 0x7FC00042, 0x7FA00005, 0xFF800000, 0x7F800000,
                0x3F800001, 0x00000001, 0x80000001, 0x7F7FFFFF, 0xFFFFFFFF]
        raw[:len(bits)] = bits
        raw = raw.astype("<u4").tobytes()
        with np.errstate(all="raise"):
            payload, info = encode_f32(raw, bytes)
            self.assertEqual(info["rule"], "v")
            self.assertEqual(info["exceptions"], len(bits) - 2)
            self.assertEqual(decode_f32(payload, len(raw), uncompressed), raw)

    def test_shuffle_wins_and_still_reports_best_formula(self):
        raw = np.random.default_rng(5).bytes(4 * 1024)
        payload, info = encode_f32(raw, bytes)
        self.assertEqual(info["rule"], "byte_shuffle")
        self.assertIn(info["best_rule"], RULES)
        self.assertGreater(info["best_exceptions"], 0)
        self.assertEqual(decode_f32(payload, len(raw), uncompressed), raw)

    def test_exactly_one_bit_changed_from_representable_bf16(self):
        codes = np.arange(0x3900, 0x3D00, dtype="<u2").tobytes()
        raw = bytearray(predict_f32("v", codes))
        raw[-4] ^= 1
        payload, info = encode_f32(bytes(raw), bytes)
        self.assertEqual((info["rule"], info["exceptions"]), ("v", 1))
        self.assertEqual(len(payload), 1 + len(codes) + 8)
        self.assertEqual(decode_f32(payload, len(raw), uncompressed), raw)

    def test_little_endian_and_bounded_callback(self):
        limits = []

        def record(data, limit):
            limits.append(limit)
            return data

        expected = struct.pack("<2f", 1, -2)
        self.assertEqual(decode_f32(bytes.fromhex("10 80 00 3f c0"), 8, record), expected)
        self.assertEqual(decode_f32(bytes.fromhex("02 00 00 00 00 80 00 3f c0"), 8, record), expected)
        self.assertEqual(limits, [20, 8])

    def test_reject_bad_tags_and_sizes_before_decompression(self):
        def fail(*args):
            self.fail("Nie powinno być próby rozpakowania")

        for payload in (b"", b"\x02", b"\x10", b"\x00abcd", b"\x0fabc", b"\x1dabc"):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                decode_f32(payload, 4, fail)
        for n in (0, -4, 3, 5, 262148, 1 << 80):
            with self.subTest(n=n), self.assertRaises(ValueError):
                decode_f32(b"\x02abc", n, fail)
        for raw in (b"", b"12345", bytes(262148)):
            with self.assertRaises(ValueError):
                encode_f32(raw, fail)

    def test_reject_truncated_or_overlong_data(self):
        for tag, count in [(2, 7), (2, 9), (16, 3), (16, 5), (16, 13), (16, 28)]:
            with self.subTest(tag=tag, count=count), self.assertRaises(ValueError):
                decode_f32(bytes([tag, 0]), 8, lambda data, limit: bytes(count))

    def test_invalid_exception_offsets_and_placeholders(self):
        for indices in [(2,), (0xFFFFFFFF,), (1, 0), (0, 0)]:
            patches = b"".join(struct.pack("<II", i, 0xFFFFFF) for i in indices)
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                decode_f32(b"\x10" + bytes(4) + patches, 8, uncompressed)
        with self.assertRaises(ValueError):
            decode_f32(b"\x10\x01" + bytes(9), 4, uncompressed)

    def test_reject_invalid_latent_codes_and_unknown_rule(self):
        for rule, codes in [("foo", b"xx"), ("v", b"x"), ("v", b"\x80\x7f"),
                            ("-exp(v)", b"\xff\x7f"), ("exp(v)", b"\x00\x43")]:
            with self.subTest(rule=rule, codes=codes), self.assertRaises(ValueError):
                predict_f32(rule, codes)


if __name__ == "__main__":
    unittest.main()
