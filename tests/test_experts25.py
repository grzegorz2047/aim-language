"""Kontrola plików pojedynczej projekcji i równoległego dostępu do cache."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aim_lang.weights import archive
from tools.qwen4 import experts as cache
from tools.qwen4.experts import cache_expert, expert_path, read_expert


def projection(typ):
    # Zależność między kodem i skalą jak w próbie mixed z test_archive24.
    rng = np.random.default_rng(typ)
    blocks = np.zeros((4096, archive.WIDTH[typ]), np.uint8)
    values = rng.integers(0, 4, size=(2, 4096, 128), dtype=np.uint8)
    codes = values[0] | (values[1] << 4)
    if typ == 14:
        blocks[:, 192:208] = [8, 80] * 8
        codes.reshape(4096, 8, 16)[:, 1::2] += 0xCC
    else:
        blocks[:, 4:8] = [16, 16, 48, 48]
        codes[:, 32:64] += 0xCC
        codes[:, 64:] += 0x66
    start = 0 if typ == 14 else archive.WIDTH[typ] - 128
    blocks[:, start:start+128] = codes
    return blocks.tobytes()


def publish_batch(folder):
    hits = []
    for i in range(12):
        raw = bytes([i]) * (4096 * 144)
        entry = cache_expert(folder, raw, 12, mode="zstd")
        if entry.read() != raw:
            raise ValueError("Inna zawartość po publikacji.")
        hits.append(entry.hit)
    return hits


class ExpertCache(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "cache"

    def test_roundtrip_each_quantization_and_hit(self):
        for typ in (12, 13, 14):
            with self.subTest(typ=typ):
                raw = projection(typ)
                digest = sha256(raw).hexdigest()
                entry = cache_expert(self.folder, raw, typ)
                self.assertFalse(entry.hit)
                self.assertEqual(entry.typ, typ)
                self.assertEqual(entry.encoding, archive.QUANT[typ])
                self.assertEqual(entry.sha256, digest)
                self.assertEqual(entry.path, expert_path(self.folder, typ, digest))
                self.assertEqual(entry.stored_bytes, entry.path.stat().st_size)
                self.assertEqual(entry.raw_bytes, len(raw))
                self.assertLess(entry.stored_bytes, len(raw))
                self.assertEqual(entry.read(), raw)
                with patch.object(archive, "_encode", side_effect=AssertionError("ponowny zapis")):
                    again = cache_expert(self.folder, raw, typ)
                    self.assertTrue(again.hit)
                    self.assertEqual(again.path, entry.path)

    def test_zstd_and_uncompressed_records(self):
        raw = bytes(4096 * 144)
        zstd = cache_expert(self.folder, raw, 12, mode="zstd")
        plain = cache_expert(self.folder, raw, 12, mode="raw")
        self.assertNotEqual(zstd.path, plain.path)
        self.assertEqual(zstd.encoding, "zstd")
        self.assertEqual(zstd.read(), raw)
        self.assertEqual(plain.path.read_bytes(), raw)
        self.assertEqual(plain.read(), raw)
        noise = np.random.default_rng(26).bytes(len(raw))
        fallback = cache_expert(self.folder, noise, 12, mode="zstd")
        self.assertEqual(fallback.encoding, "raw")
        self.assertEqual(fallback.stored_bytes, len(raw))
        self.assertEqual(fallback.read(), noise)

    def test_parallel_requests_publish_one_file(self):
        raw = bytes(4096 * 176)
        with ThreadPoolExecutor(12) as pool:
            results = list(pool.map(lambda _: cache_expert(self.folder, raw, 13, mode="zstd"), range(24)))
        self.assertEqual(sum(not e.hit for e in results), 1)
        self.assertEqual({e.path for e in results}, set(self.folder.iterdir()))
        self.assertEqual(results[0].read(), raw)

    def test_two_processes_share_cache(self):
        with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as workers:
            a, b = workers.map(publish_batch, (self.folder, self.folder))
        self.assertEqual([x + y for x, y in zip(a, b)], [1] * 12)
        self.assertEqual(len(list(self.folder.iterdir())), 12)

    def test_publication_lock_on_first_read_or_after_losing_race(self):
        raw = bytes(4096 * 144)
        entry = cache_expert(self.folder, raw, 12, mode="zstd")
        data = entry.path.read_bytes()
        for race in (False, True):
            reads = ([FileNotFoundError()] if race else []) + [PermissionError(), data]
            with self.subTest(race=race), patch.object(cache, "_READ_RETRY", (0.002,)), \
                    patch.object(cache, "sleep") as pause, \
                    patch.object(cache, "_read_file", side_effect=reads), \
                    patch.object(archive, "output_file", side_effect=FileExistsError()) as publish:
                replay = cache_expert(self.folder, raw, 12, mode="zstd")
                self.assertEqual(publish.call_count, int(race))
                pause.assert_called_once_with(0.002)
                self.assertTrue(replay.hit)
                self.assertEqual(replay.sha256, entry.sha256)
            self.assertEqual(replay.read(), raw)

    def test_permanent_permission_error_retains_cause_and_never_writes(self):
        denied = PermissionError("odmowa dostępu")
        with patch.object(cache, "_READ_RETRY", (0.002, 0.008)), \
                patch.object(cache, "sleep") as pause, \
                patch.object(cache, "_read_file", side_effect=denied) as read:
            with self.assertRaises(PermissionError) as failed:
                cache_expert(self.folder, bytes(4096 * 144), 12, mode="zstd")
            self.assertIs(failed.exception, denied)
            self.assertEqual(read.call_count, 3)
            self.assertEqual(pause.call_count, 2)
        self.assertFalse(self.folder.exists())

    def test_transient_lock_does_not_hide_corruption(self):
        entry = cache_expert(self.folder, bytes(4096 * 144), 12, mode="zstd")
        data = entry.path.read_bytes()
        damaged = data[:-1] + bytes([data[-1] ^ 1])
        with patch.object(cache, "_READ_RETRY", (0.002, 0.008)), \
                patch.object(cache, "sleep") as pause, \
                patch.object(cache, "_read_file", side_effect=[PermissionError(), damaged, data]) as read:
            with self.assertRaises(ValueError):
                entry.read()
            self.assertEqual(read.call_count, 2)
            pause.assert_called_once_with(0.002)

    def test_damaged_records_are_never_reused_or_overwritten(self):
        raw = bytes(4096 * 210)
        for mode in ("raw", "zstd"):
            entry = cache_expert(self.folder, raw, 14, mode=mode)
            data = entry.path.read_bytes()
            for damaged in (data[:-1], data[:-1] + bytes([data[-1] ^ 1]), data + b"x"):
                with self.subTest(mode=mode, size=len(damaged)):
                    entry.path.write_bytes(damaged)
                    with self.assertRaises(ValueError):
                        entry.read()
                    with self.assertRaises(ValueError):
                        cache_expert(self.folder, raw, 14, mode=mode)
                    self.assertEqual(entry.path.read_bytes(), damaged)

    def test_require_the_independent_digest_and_type(self):
        entry = cache_expert(self.folder, bytes(4096 * 144), 12, mode="zstd")
        with self.assertRaises(ValueError):
            read_expert(entry.path, 12, "0" * 64)
        with self.assertRaises(ValueError):
            read_expert(entry.path, 13, entry.sha256)
        with self.assertRaises(ValueError):
            expert_path(self.folder, 12, "../" + entry.sha256)

    def test_bad_arguments_do_not_create_output(self):
        raw = bytes(4096 * 144)
        for data, typ, mode in ((raw, 13, "aim24"), (raw, 12.0, "aim24"), (raw, 11, "raw"),
                                (raw[:-1], 12, "raw"), (bytearray(raw), 12, "zstd"),
                                (raw, 12, "../raw")):
            with self.assertRaises(ValueError):
                cache_expert(self.folder, data, typ, mode=mode)
        self.assertFalse(self.folder.exists())

    def test_failed_decoding_prevents_publication(self):
        with patch.object(archive, "_decode", return_value=b"wrong"):
            with self.assertRaises(ValueError):
                cache_expert(self.folder, bytes(4096 * 144), 12, mode="zstd")
        self.assertEqual(list(self.folder.iterdir()), [])
