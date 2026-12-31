"""Syntetyczne grupy macierzy bez plików modelu ani dekwantyzacji."""

from hashlib import sha256
from io import BytesIO
import json
import random
import unittest
from unittest.mock import patch

from tools.qwen4 import shared


def forged(mode, n, width, parts, *, original=b"", sizes=None):
    """Kontener z poprawną zewnętrzną sumą także dla błędnych rozmiarów i ramek."""
    header = shared._HEADER.pack(shared._MAGIC, shared.MODES.index(mode), n, width, sha256(original).digest())
    header += b"".join(shared._SIZE.pack(s) for s in (map(len, parts) if sizes is None else sizes))
    payload = b"".join(parts)
    return header + sha256(header + payload).digest() + payload


class SharedTests(unittest.TestCase):
    def test_auto_minimizes_complete_packets_and_preserves_every_byte(self):
        rng = random.Random(25)
        base = rng.randbytes(8192)
        related = [base, bytes(b ^ 0x11 for b in base), bytes(b ^ 0x80 for b in base)]
        independent = [rng.randbytes(len(base)) for _ in range(3)]
        for rows, winner in ((related, "xor"), (independent, "raw"), ([bytes(4096)], "zstd"),
                             ([b"\x00", b"\x80"], "raw")):
            with self.subTest(winner=winner, width=len(rows[0])):
                packets = []
                raw = b"".join(rows)
                for mode in ("raw", "zstd", "xor", "group"):
                    blob = shared.encode_group(rows, mode=mode)
                    packets.append(blob)
                    info = shared.inspect_group(blob)
                    self.assertEqual(json.loads(json.dumps(info)), info)
                    self.assertEqual((info["mode"], info["rows"], info["row_bytes"]),
                                     (mode, len(rows), len(rows[0])))
                    self.assertEqual(info["raw_sha256"], sha256(raw).hexdigest())
                    self.assertEqual(info["raw_bytes"], len(raw))
                    self.assertEqual(info["block_bytes"], 0)
                    self.assertEqual(info["total_bytes"], len(blob))
                    self.assertEqual(info["payload_bytes"], sum(info["part_bytes"]))
                    self.assertEqual(info["header_bytes"] + info["payload_bytes"], len(blob))
                    decoded = shared.decode_group(blob)
                    self.assertTrue(all(type(row) is bytes for row in decoded))
                    self.assertEqual(decoded, rows)
                auto = shared.encode_group(rows)
                self.assertEqual(auto, min(packets, key=len))
                self.assertEqual(shared.inspect_group(auto)["mode"], winner)

    def test_xor_contains_one_base_and_independent_corrections_against_it(self):
        rows = [bytes(range(256)), bytes(reversed(range(256))), bytes(256)]
        blob = shared.encode_group(rows, mode="xor")
        info = shared.inspect_group(blob)
        pos = info["header_bytes"]
        parts = []
        for size in info["part_bytes"]:
            parts.append(shared.decompress(blob[pos:pos + size], 256))
            pos += size
        self.assertEqual(parts, [rows[0], b"\xff" * 256, rows[0]])
        self.assertEqual(pos, len(blob))
        self.assertEqual(shared.decode_group(blob), rows)

    def test_shuffle_transposes_each_matrix_and_recognizes_exactly_4096_blocks(self):
        rng = random.Random(26)
        for width in (144, 176, 210):
            with self.subTest(width=width):
                row = bytearray(width * 4096)
                row[::2] = rng.randbytes(len(row) // 2)
                row = bytes(row)
                blob = shared.encode_group([row], mode="shuffle")
                info = shared.inspect_group(blob)
                self.assertEqual(info["block_bytes"], width)
                transposed = shared.decompress(blob[info["header_bytes"]:], len(row))
                self.assertEqual(transposed, b"".join(row[i::width] for i in range(width)))
                self.assertEqual(shared.decode_group(blob), [row])
                self.assertEqual(shared.encode_group([row]), blob)
                with self.assertRaises(ValueError):
                    shared.encode_group([row[:-width]], mode="shuffle")

    def test_split_stores_all_metadata_then_all_codes_and_auto_can_select_it(self):
        rng = random.Random(572)
        for width, meta_width in ((144, 16), (176, 16), (210, 18)):
            with self.subTest(width=width):
                rows, metadata, bodies = [], [], []
                dictionary = [rng.randbytes(meta_width) for _ in range(128)]
                for _ in range(2):
                    fields = [rng.choice(dictionary) for _ in range(4096)]
                    codes = [rng.randbytes(width - meta_width) for _ in range(4096)]
                    metadata.append(b"".join(fields))
                    bodies.append(b"".join(codes))
                    rows.append(b"".join(c + m if width == 210 else m + c
                                         for m, c in zip(fields, codes, strict=True)))
                blob = shared.encode_group(rows, mode="split")
                info = shared.inspect_group(blob)
                self.assertEqual(info["block_bytes"], width)
                self.assertEqual(info["header_bytes"], 79 + 8 * len(rows))
                pos = info["header_bytes"]
                for size, data in zip(info["part_bytes"], metadata + bodies, strict=True):
                    self.assertEqual(shared.decompress(blob[pos:pos + size], len(data)), data)
                    pos += size
                self.assertEqual(pos, len(blob))
                self.assertEqual(shared.decode_group(blob), rows)
                self.assertEqual(shared.encode_group(rows), blob)

    def test_columns_transposes_only_metadata_and_preserves_old_mode_tags(self):
        rng = random.Random(252)
        self.assertEqual(shared.MODES[:7], ("raw", "zstd", "xor", "group", "shuffle", "split", "columns"))
        for width, size in ((144, 16), (176, 16), (210, 18)):
            with self.subTest(width=width):
                meta = bytearray(4096 * size)
                meta[::2] = rng.randbytes(len(meta) // 2)
                dictionary = [rng.randbytes(width - size) for _ in range(128)]
                codes = [rng.choice(dictionary) for _ in range(4096)]
                fields = [meta[i:i + size] for i in range(0, len(meta), size)]
                row = b"".join(c + m if width == 210 else m + c
                               for m, c in zip(fields, codes, strict=True))
                split = shared.encode_group([row], mode="split")
                blob = shared.encode_group([row], mode="columns")
                info = shared.inspect_group(blob)
                start = info["header_bytes"]
                ma, mb = info["part_bytes"]
                self.assertEqual(info["block_bytes"], width)
                self.assertEqual(shared.decompress(blob[start:start + ma], len(meta)),
                                 b"".join(meta[i::size] for i in range(size)))
                self.assertEqual(mb, shared.inspect_group(split)["part_bytes"][1])
                self.assertEqual(blob[-mb:], split[-mb:])
                self.assertEqual(shared.decode_group(blob), [row])
                self.assertEqual(shared.read_row(BytesIO(blob), 0, sha256(row).hexdigest()), row)
                self.assertEqual(shared.encode_group([row]), blob)

    def test_split_requires_exact_decompressed_lengths_for_both_streams(self):
        meta = bytes(16 * 4096)
        body = bytes(128 * 4096)
        for a, b in ((meta[:-1], body), (meta + b"x", body), (meta, body[:-1]), (meta, body + b"x")):
            parts = [shared.zstd.compress(raw, level=1) for raw in (a, b)]
            for mode in ("split", "columns"):
                blob = forged(mode, 1, 144 * 4096, parts, original=meta + body)
                with self.assertRaises(ValueError):
                    shared.decode_group(blob)
                with self.assertRaises(ValueError):
                    shared.read_row(BytesIO(blob), 0, sha256(meta + body).hexdigest())

    def test_group_can_span_more_than_one_maximum_row(self):
        rows = [b"a" * (1 << 20)] * 9
        blob = shared.encode_group(rows, mode="group")
        self.assertEqual(len(shared.inspect_group(blob)["part_bytes"]), 1)
        self.assertEqual(shared.decode_group(blob), rows)
        boundary = [b"x"] * shared.MAX_ROWS
        self.assertEqual(shared.decode_group(shared.encode_group(boundary)), boundary)

    def test_rejects_bad_inputs_and_unsupported_layout(self):
        for rows in ([], [b""], [b"a", b"bc"], [bytearray(b"a")], b"foo",
                     [b"x"] * (shared.MAX_ROWS + 1), [bytes(shared.MAX_ROW_BYTES + 1)],
                     [bytes(shared.MAX_RAW_BYTES // shared.MAX_ROWS + 1)] * shared.MAX_ROWS):
            with self.assertRaises(ValueError):
                shared.encode_group(rows)
        for mode in ("bad", "shuffle", "split", "columns"):
            with self.assertRaises(ValueError):
                shared.encode_group([b"a"], mode=mode)

    def test_rejects_corruption_of_header_sizes_digests_and_payload(self):
        blob = shared.encode_group([b"abc", b"xyz"], mode="xor")
        for i in range(len(blob)):
            corrupt = blob[:i] + bytes([blob[i] ^ 1]) + blob[i + 1:]
            with self.subTest(byte=i), self.assertRaises(ValueError):
                shared.decode_group(corrupt)
        for bad in (b"", blob[:10], blob[:-1], blob + b"\0", bytearray(blob)):
            with self.assertRaises(ValueError):
                shared.inspect_group(bad)

    def test_forged_lengths_rejected_before_decompression(self):
        cases = [
            forged("group", 0, 1, [b"x"]),
            forged("group", shared.MAX_ROWS + 1, 1, [b"x"]),
            forged("group", 1, shared.MAX_ROW_BYTES + 1, [b"x"]),
            forged("group", 9, shared.MAX_ROW_BYTES, [b"x"]),
            forged("xor", 2, 8, [b"", b"x"]),
            forged("zstd", 1, 8, [b"x"], sizes=[5]),
            forged("zstd", 1, 8, [bytes(1000)]),
            forged("shuffle", 1, 144, [b"x"]),
            forged("split", 1, 144, [b"x", b"y"]),
            forged("split", 1, 4096 * 210, [bytes(75000), b"x"]),
            forged("split", 1, 4096 * 144, [b"x", bytes(530000)]),
            forged("raw", 1, 8, [b"x"]),
        ]
        with patch.object(shared, "decompress") as decompress:
            for blob in cases:
                with self.assertRaises(ValueError):
                    shared.decode_group(blob)
                with self.assertRaises(ValueError):
                    shared.read_row(BytesIO(blob), 0, "0" * 64)
            decompress.assert_not_called()

    def test_exactly_one_bounded_frame_and_original_digest(self):
        raw = b"a" * 16
        valid = shared.zstd.compress(raw, level=1)
        for frame in (valid + valid, valid[:-1], shared.zstd.compress(raw[:-1], level=1),
                      shared.zstd.compress(b"x" * (1 << 20), level=1)):
            with self.assertRaises(ValueError):
                shared.decode_group(forged("zstd", 1, len(raw), [frame], original=raw))
        changed = forged("zstd", 1, len(raw), [valid], original=b"b" * len(raw))
        self.assertEqual(shared.inspect_group(changed)["mode"], "zstd")
        with self.assertRaisesRegex(ValueError, "skrót odtworzonych"):
            shared.decode_group(changed)


class CountedStream(BytesIO):
    def __init__(self, blob):
        super().__init__(blob)
        self.reads = []

    def read(self, size=-1):
        offset = self.tell()
        data = super().read(size)
        self.reads.append((offset, len(data)))
        return data


class ReadRowTests(unittest.TestCase):
    def test_exact_ranges_and_read_counts_in_every_mode(self):
        rng = random.Random(253)
        width = 4096 * 144
        rows = [rng.randbytes(i * 5000) + bytes([i]) * (width - i * 5000) for i in range(4)]
        for mode in shared.MODES:
            blob = shared.encode_group(rows, mode=mode)
            info = shared.inspect_group(blob)
            head = info["header_bytes"]
            parts = info["part_bytes"]
            stream = CountedStream(blob)
            for index in (2, 0, 3):
                with self.subTest(mode=mode, index=index):
                    stream.reads.clear()
                    digest = sha256(rows[index]).hexdigest()
                    result = shared.read_row(stream, index, digest.upper())
                    self.assertIs(type(result), bytes)
                    self.assertEqual(result, rows[index])
                    if mode == "raw":
                        target = [(head + index * width, width)]
                    elif mode == "group":
                        target = [(head, len(blob) - head)]
                    else:
                        need = [index]
                        if mode == "xor" and index:
                            need.append(0)
                        elif mode in ("split", "columns"):
                            need.append(len(rows) + index)
                        target = [(head + sum(parts[:i]), parts[i]) for i in need]
                    fetched = [(offset, size) for offset, size in stream.reads if offset >= head]
                    self.assertEqual(sorted(fetched), sorted(target))
                    total = sum(size for _, size in stream.reads)
                    self.assertEqual(total, head + sum(size for _, size in target))
                    if mode != "group":
                        self.assertLess(total, len(blob))
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        shared.read_row(stream, index, sha256(rows[index ^ 1]).hexdigest())

    def test_rejects_bad_indices_hashes_and_file_lengths(self):
        blob = shared.encode_group([b"abc", b"xyz"], mode="raw")
        digest = sha256(b"abc").hexdigest()
        for index in (-1, 2, shared.MAX_ROWS, 1.0, False):
            with self.subTest(index=index), self.assertRaises(ValueError):
                shared.read_row(BytesIO(blob), index, digest)
        for bad in (None, b"", digest[:63], digest + " ", "g" * 64, digest.encode()):
            stream = CountedStream(blob)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                shared.read_row(stream, 0, bad)
            self.assertEqual(stream.reads, [])
        for bad in (b"", blob[:47], blob[:-1], blob + b"\0", blob * 2):
            with self.assertRaises(ValueError):
                shared.read_row(BytesIO(bad), 0, digest)

        class ShortRead(BytesIO):
            def read(self, size=-1):
                return super().read(size - 1 if size == 3 else size)

        with self.assertRaisesRegex(ValueError, "Niepełny odczyt"):
            shared.read_row(ShortRead(blob), 0, digest)

    def test_partial_verification_is_scoped_to_the_requested_matrix(self):
        rows = [b"abc", b"xyz"]
        blob = shared.encode_group(rows, mode="raw")
        changed = blob[:-1] + bytes([blob[-1] ^ 1])
        self.assertEqual(shared.read_row(BytesIO(changed), 0, sha256(rows[0]).hexdigest()), rows[0])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            shared.read_row(BytesIO(changed), 1, sha256(rows[1]).hexdigest())
        with self.assertRaises(ValueError):
            shared.decode_group(changed)

    def test_single_frame_group_checks_both_container_digests(self):
        rows = [b"abc", b"xyz"]
        blob = shared.encode_group(rows, mode="group")
        head = shared.inspect_group(blob)["header_bytes"]
        broken = blob[:head - 1] + bytes([blob[head - 1] ^ 1]) + blob[head:]
        wrong_original = forged("group", 2, 3, [blob[head:]], original=b"abcdef")
        for bad in (broken, wrong_original):
            with self.assertRaises(ValueError):
                shared.read_row(BytesIO(bad), 0, sha256(rows[0]).hexdigest())
