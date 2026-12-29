"""Synthetic FP32 bit patterns only, no model files or GPU."""

import struct
import unittest
import zlib

import numpy as np

from tools.qwen4.bf16_ans import decode, encode


def _raw(high_words):
    return (np.asarray(high_words, dtype="<u4") << 16).tobytes()


def _checksum(body):
    return body + zlib.crc32(body).to_bytes(4, "little")


class Bf16AnsTests(unittest.TestCase):
    def round_trip(self, raw):
        payload = encode(raw)
        self.assertIsInstance(payload, bytes)
        self.assertEqual(payload, encode(raw))
        restored = decode(payload, len(raw))
        self.assertIsInstance(restored, bytes)
        self.assertEqual(restored, raw)
        return payload

    def test_exact_special_values_and_all_high_words(self):
        # Both zero signs, subnormals, infinities and distinct NaN payloads.
        self.round_trip(_raw([0, 0x8000, 1, 0x807f, 0x7f80, 0xff80,
                              0x7f81, 0x7fc0, 0x7fff, 0xff81, 0xffc1]))
        self.round_trip(_raw(np.arange(65536)))

    def test_degenerate_distributions_and_rare_symbols(self):
        self.round_trip(_raw([0xffff]))
        self.round_trip(bytes(4 * 513))
        raw = _raw([0x3f80] * 65001 + list(range(0x3f00, 0x4000)) + [0xffff])
        self.assertLess(len(self.round_trip(raw)), len(raw) // 10)

    def test_interleaving_and_partial_final_group(self):
        rng = np.random.default_rng(216)
        for n in (63, 64, 65, 127, 128, 129, 3005, 65537):
            with self.subTest(n=n):
                self.round_trip(_raw(rng.integers(0, 65536, n)))

    def test_invalid_length_or_nonzero_low_word(self):
        payload = encode(bytes(4))
        for n in (0, 1, 2, 3, 5, (4 << 20) + 4):
            with self.assertRaises(ValueError):
                encode(bytes(n))
        for n in (0, -4, 8, 3, True, 4.0, (4 << 20) + 4):
            with self.assertRaises(ValueError):
                decode(payload, n)
        for word in (0x1, 0x8000, 0x7fc00001, 0xffffffff):
            with self.assertRaises(ValueError):
                encode(bytes(16) + word.to_bytes(4, "little"))

    def test_truncation_surplus_and_bit_damage(self):
        raw = _raw(np.arange(1024))
        payload = encode(raw)
        for bad in (b"", payload[:8], payload[:-1], payload + b"\0",
                    payload[:10] + bytes([payload[10] ^ 1]) + payload[11:]):
            with self.assertRaises(ValueError):
                decode(bad, len(raw))
        body = payload[:-4]
        _, n = struct.unpack_from("<II", body)
        for bad in (body[:-2], body + b"\0\0", body[:8+n] + bytes(4) + body[12+n:]):
            with self.assertRaises(ValueError):
                decode(_checksum(bad), len(raw))

    def test_invalid_model_even_with_new_checksum(self):
        payload = encode(bytes(4))
        _, n = struct.unpack_from("<II", payload)
        model = payload[8:8+n]
        states = payload[8+n:-4]
        raw_model = zlib.decompress(model)
        for bad in (b"bad", model[:-1], model + model, zlib.compress(bytes(258 * 512)),
                    zlib.compress(raw_model + raw_model), zlib.compress(raw_model[:-1]),
                    zlib.compress(bytes(2) + raw_model[2:])):
            body = struct.pack("<II", 4, len(bad)) + bad + states
            with self.assertRaises(ValueError):
                decode(_checksum(body), 4)
        # A legal initial state must still wind down to the expected final state.
        with self.assertRaises(ValueError):
            decode(_checksum(payload[:8+n] + struct.pack("<I", 65537)), 4)


if __name__ == "__main__":
    unittest.main()
