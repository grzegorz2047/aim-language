"""Syntetyczne macierze i uszkodzone kontenery poprawek względem bazy."""

from hashlib import sha256
import json
import random
import unittest
from unittest.mock import patch

import numpy as np

from tools.qwen4 import rowdelta as rd


def forged(*, n=3, width=2, count=1, tag=1, mapping=b"\x00\x01\x02", mask=b"\x02",
           frame=None, target=b"abXYef"):
    """Zewnętrzna suma jest poprawna nawet dla niepoprawnej mapy lub ramki."""
    header = rd._HEADER.pack(rd._MAGIC, tag, n, width, count, 0 if frame is None else len(frame),
                             sha256(b"abcdef").digest(), sha256(target).digest())
    payload = mapping + mask + (frame or b"")
    return header + sha256(header + payload).digest() + payload


class DeltaTests(unittest.TestCase):
    def test_synthetic_q4_and_q5_order_costs_and_auto(self):
        rng = random.Random(2506)
        order = (np.arange(512) * 17 + 31) % 512
        for width in (8 * 144, 8 * 176):
            with self.subTest(width=width):
                rows = [rng.randbytes(width) for _ in range(512)]
                base = b"".join(rows)
                target = b"".join(rows[i] if j % 4 else rng.randbytes(width) for j, i in enumerate(order))
                packets = []
                for mode in rd.MODES:
                    blob = rd.encode_delta(base, target, order, mode=mode)
                    packets.append(blob)
                    info = rd.inspect_delta(blob)
                    self.assertEqual(json.loads(json.dumps(info)), info)
                    self.assertEqual(info["mode"], mode)
                    self.assertEqual((info["rows"], info["row_bytes"], info["changed_rows"]), (512, width, 128))
                    self.assertEqual((info["base_bytes"], info["raw_bytes"]), (len(base), len(target)))
                    self.assertEqual(info["base_sha256"], sha256(base).hexdigest())
                    self.assertEqual(info["target_sha256"], sha256(target).hexdigest())
                    self.assertEqual(info["map_bytes"], 1024)
                    self.assertEqual(info["mask_bytes"], 64 if mode == "sparse" else 0)
                    self.assertEqual(info["total_bytes"], len(blob))
                    self.assertEqual(len(blob), sum(info[name] for name in
                                                   ("header_bytes", "map_bytes", "mask_bytes", "payload_bytes")))
                    start = info["header_bytes"]
                    self.assertEqual(blob[start:start + 1024], order.astype("<u2").tobytes())
                    self.assertEqual(rd.decode_delta(base, blob), target)
                auto = rd.encode_delta(base, target, order.tolist())
                self.assertEqual(auto, min(packets, key=len))
                self.assertEqual(rd.inspect_delta(auto)["mode"], "sparse")

    def test_sparse_mask_and_corrections_in_target_order(self):
        rows = [bytes([i, i + 1, i + 2]) for i in range(11)]
        order = [(i + 2) % 11 for i in range(11)]
        base = b"".join(rows)
        target = [rows[i] for i in order]
        for i in (1, 7, 10):
            target[i] = bytes([target[i][0] ^ i, target[i][1], target[i][2]])
        blob = rd.encode_delta(base, b"".join(target), order, mode="sparse")
        info = rd.inspect_delta(blob)
        self.assertEqual(info["residual_bytes"], 9)
        mask_pos = info["header_bytes"] + info["map_bytes"]
        self.assertEqual(blob[mask_pos:mask_pos + 2], bytes([130, 4]))
        self.assertEqual(rd.decompress(blob[mask_pos + 2:], 9), bytes([1, 0, 0, 7, 0, 0, 10, 0, 0]))
        self.assertEqual(rd.decode_delta(base, blob), b"".join(target))

    def test_permutation_alone_and_map_width_boundaries(self):
        for n in (1, 256, 257, 65536):
            with self.subTest(n=n):
                base = random.Random(n).randbytes(n)
                blob = rd.encode_delta(base, base[::-1], range(n - 1, -1, -1), mode="sparse")
                info = rd.inspect_delta(blob)
                self.assertEqual(info["map_bytes"], n if n <= 256 else n * 2)
                self.assertEqual(info["changed_rows"], 0)
                self.assertEqual(info["payload_bytes"], 0)
                self.assertEqual(rd.decode_delta(base, blob), base[::-1])

    def test_auto_never_substitutes_direct_target_compression(self):
        base = random.Random(255).randbytes(8192)
        target = bytes(len(base))
        order = [1, 2, 3, 0]
        blob = rd.encode_delta(base, target, order)
        self.assertEqual(rd.inspect_delta(blob)["mode"], "xor")
        self.assertGreater(len(blob), len(target))
        self.assertEqual(rd.decode_delta(base, blob), target)

    def test_bad_inputs_including_map_wraparound_and_bools(self):
        for perm in (None, [], [0, 0], [1, 2], [-1, 0], [0, 257], [0, True], [0.0, 1.0], [0, 1, 2],
                     np.array([0, 1], dtype=bool), np.array([[0, 1]]), np.array(0),
                     range(rd.MAX_ROWS + 1), range(1 << 100)):
            with self.subTest(perm=repr(perm)), self.assertRaises(ValueError):
                rd.encode_delta(b"ab", b"cd", perm)
        for a, b in ((b"", b""), (bytearray(b"a"), b"a"), (b"a", b"abc")):
            with self.assertRaises(ValueError):
                rd.encode_delta(a, b, [0])
        too_wide = bytes(rd.MAX_ROW_BYTES + 1)
        with self.assertRaises(ValueError):
            rd.encode_delta(too_wide, too_wide, [0])
        with self.assertRaises(ValueError):
            rd.encode_delta(b"a", b"a", [0], mode="zstd")

    def test_wrong_base_or_damaged_container_rejected_before_decompression(self):
        base = b"abcdef"
        blob = rd.encode_delta(base, b"cdefAB", [1, 2, 0], mode="sparse")
        with patch.object(rd, "decompress") as decompress:
            for other in (base[::-1], base[:-1], bytearray(base)):
                with self.assertRaisesRegex(ValueError, "baza"):
                    rd.decode_delta(other, blob)
            for i in range(len(blob)):
                corrupt = blob[:i] + bytes([blob[i] ^ 1]) + blob[i + 1:]
                with self.subTest(byte=i), self.assertRaises(ValueError):
                    rd.decode_delta(base, corrupt)
            for other in (b"", blob[:-1], blob + b"x", bytearray(blob)):
                with self.assertRaises(ValueError):
                    rd.inspect_delta(other)
            decompress.assert_not_called()

    def test_rejects_resealed_invalid_shapes_maps_and_masks(self):
        for params in (dict(n=0), dict(n=rd.MAX_ROWS + 1), dict(width=0), dict(width=rd.MAX_ROW_BYTES + 1),
                       dict(n=9, width=rd.MAX_ROW_BYTES), dict(tag=2), dict(count=4),
                       dict(mapping=b"\x00\x01\x01"), dict(mapping=b"\x00\x01\x03"),
                       dict(mask=b"\x80"), dict(mask=b"\x07"), dict(frame=b""), dict(frame=bytes(256))):
            with self.subTest(params=params), self.assertRaises(ValueError):
                rd.inspect_delta(forged(**{"frame": b"x", **params}))

    def test_bounded_single_frame_and_exact_target_verification(self):
        correction = bytes([ord("c") ^ ord("X"), ord("d") ^ ord("Y")])
        frame = rd.zstd.compress(correction, level=1)
        self.assertEqual(rd.decode_delta(b"abcdef", forged(frame=frame)), b"abXYef")
        for wrong in (frame[:-1], frame + frame, rd.zstd.compress(bytes(1 << 20), level=1),
                      rd.zstd.compress(b"x", level=1), rd.zstd.compress(b"\x00\x00", level=1)):
            with self.assertRaises(ValueError):
                rd.decode_delta(b"abcdef", forged(frame=wrong))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            rd.decode_delta(b"abcdef", forged(frame=frame, target=b"abcdef"))
