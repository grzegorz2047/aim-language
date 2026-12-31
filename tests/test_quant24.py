"""Sprawdzenie odwracalności i granic strumieni rANS w GGUF."""

from hashlib import sha256
import unittest
from zlib import crc32

import numpy as np

from aim_lang.weights.quant import decode, encode


TYPES = [(12, 144), (13, 176), (14, 210)]


class Quant24(unittest.TestCase):
    def test_wire_format(self):
        signatures = {
            12: "af7fd78e2509300382c29788f7a11d699e898be3c7ed17edf8fb51e963268cf5",
            13: "8355aa87aaf7c4d87371984eba42d3c8ec135025fb1127b458e71a6740f9d5f0",
            14: "c86c5b49a634f45fe62c8969b2c51ccbfa22c36edb377ae1a5435b62b71751e7",
        }
        for typ, width in TYPES:
            raw = bytes(range(width))
            meta, body = encode(raw, typ)
            self.assertEqual(meta, raw[192:] if typ == 14 else raw[:16])
            self.assertEqual(sha256(meta + body).hexdigest(), signatures[typ])
            self.assertEqual(decode(meta, body, typ, width), raw)

    def test_arbitrary_bits_and_lane_boundaries(self):
        random = np.random.default_rng(42)
        for typ, width in TYPES:
            for count in (3, 4095, 4096, 4097, 32768):
                with self.subTest(typ=typ, blocks=count):
                    raw = random.bytes(width * count)
                    meta, body = encode(raw, typ)
                    self.assertEqual(len(meta), (18 if typ == 14 else 16) * count)
                    self.assertEqual(decode(meta, body, typ, len(raw)), raw)

    def test_singular_scales_and_sparse_codes(self):
        # Zera obu znaków, liczby subnormalne, nieskończoności i NaN w polach FP16.
        scales = bytes.fromhex("0000 0080 0100 ff03 007c ffff ff7b 017d")
        for typ, width in TYPES:
            raw = (scales + bytes(width - len(scales))) * 512
            meta, body = encode(raw, typ)
            self.assertLess(len(meta) + len(body), len(raw))
            self.assertEqual(decode(meta, body, typ, len(raw)), raw)
            for raw in (bytes(width), bytes([255]) * width):
                self.assertEqual(decode(*encode(raw, typ), typ, width), raw)

    def test_invalid_type_and_length(self):
        for typ, size in ((11, 144), (12, 0), (12, 145), (13, 176 * 32769), (14, 209)):
            with self.assertRaises(ValueError):
                encode(bytes(size), typ)
            with self.assertRaises(ValueError):
                decode(b"", b"", typ, size)

    def test_detects_damaged_metadata_state_and_codes(self):
        typ, size = 12, 144
        meta, body = encode(bytes(range(size)), typ)
        for a, b in ((meta[:-1], body), (meta[::-1], body), (meta, body[:-1]), (meta, body[::-1])):
            with self.assertRaises(ValueError):
                decode(a, b, typ, size)
        # Liczności, stany oraz długość muszą być poprawne nawet z nową sumą.
        data = body[:-4]
        for corrupted in (
            bytes(2) + data[2:], data[:256] + bytes(4) + data[260:],
            data[:-2], data + bytes(2), data + bytes(512),
        ):
            checksum = crc32(corrupted, crc32(meta)).to_bytes(4, "little")
            with self.assertRaises(ValueError):
                decode(meta, corrupted + checksum, typ, size)


if __name__ == "__main__":
    unittest.main()
