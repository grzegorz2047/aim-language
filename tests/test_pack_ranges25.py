"""Synthetic, offline range pack with one projection and one extra PLE row."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.weights.gguf import Tensor
from tests.test_route_store25 import digest, manifest
from tools.qwen4 import pack_ranges as pack, route_store as store


class RangePack(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source"
        self.cache = self.root / "cache"
        self.record = self.root / "reference.json"
        self.output = self.root / "extras.pack"
        self.source.mkdir()
        self.cache.mkdir()
        self.original = (1, 192, 72)
        self.ple = (1, 264, 72)
        self.other = (1, 336, 72)
        self.expert = (0, 64, 4096 * 144)
        self.data = {self.ple: b"R" * 72, self.expert: b"E" * self.expert[2]}
        self.paths = {}
        for key, raw in {**self.data, self.other: b"?" * 72}.items():
            path = self.cache / ("-".join(map(str, key)) + "-" + digest(raw) + ".part")
            path.write_bytes(raw)
            self.paths[key] = path
        # Reverse order in the recording. The original source itself is absent.
        original = [*self.original, digest(b"P" * 72)]
        rows = [[*key, digest(raw)] for key, raw in self.data.items()] + [original]
        self.manifest = dict(revision=store.REVISION, ranges=rows)
        self.record.write_text(json.dumps(dict(store=self.manifest)), encoding="utf-8")
        t = Tensor("blk.0.ffn_up_exps.weight", 12, (2048, 512, 1), 64, self.expert[2])
        patches = patch.multiple(store, verify_files=lambda *a, **k: {t.name: t},
                                 DENSE=manifest(self.source / "dense.jsonl", []),
                                 ACTIVE=manifest(self.source / "active.jsonl", [original]))
        patches.start()
        self.addCleanup(patches.stop)
        fetch = patch.object(store, "fetch", side_effect=AssertionError("network"))
        fetch.start()
        self.addCleanup(fetch.stop)

    def store(self):
        reader = store.RouteStore(self.source, self.cache)
        reader.require_ranges(self.manifest)
        return reader

    def build(self):
        return pack.pack_ranges(self.source, self.cache, self.record, self.output)

    def test_cli_sorted_extras_only_and_concurrent_reads(self):
        argv = ["pack_ranges", str(self.source), "--cache", str(self.cache),
                "--record", str(self.record), "--output", str(self.output)]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as out:
            pack.main()
        report = json.loads(out.getvalue())
        raw = self.data[self.expert] + self.data[self.ple]
        self.assertEqual(self.output.read_bytes(), raw)
        self.assertEqual(report["sha256"], digest(raw))
        self.assertEqual(report["record_sha256"], digest(self.record.read_bytes()))
        self.assertEqual((report["ranges"], report["bytes"]), (2, len(raw)))
        with pack.PackedRanges(self.output, self.store()) as reader:
            self.assertEqual((reader.count, reader.size), (2, len(raw)))
            keys = [self.ple, self.expert] * 12
            with ThreadPoolExecutor(max_workers=4) as pool:
                for key, data in zip(keys, pool.map(reader.read, keys), strict=True):
                    self.assertEqual(data, self.data[key])
            for key in (self.original, self.other, (True, 264, 72), (1, 264., 72), (1, 264), []):
                with self.assertRaises(ValueError):
                    reader.read(key)
        reader.close()
        with self.assertRaises(ValueError):
            reader.read(self.ple)

    def test_pin_manifest_and_validate_size_before_reading(self):
        self.build()
        with self.assertRaisesRegex(ValueError, "require_ranges"):
            pack.PackedRanges(self.output, store.RouteStore(self.source, self.cache))
        raw = self.output.read_bytes()
        for invalid in (raw[:-1], raw + b"!"):
            self.output.write_bytes(invalid)
            with self.assertRaisesRegex(ValueError, "length"):
                pack.PackedRanges(self.output, self.store())
        self.paths[self.ple].unlink()
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.store()

    def test_route_store_keeps_original_rows_and_uses_pack_for_extras(self):
        self.build()
        reader = self.store()
        reader.paths[1].write_bytes(bytes(192) + b"P" * 72)
        with pack.PackedRanges(self.output, reader) as reader.packed:
            with patch.object(store, "_read", side_effect=AssertionError("loose part")):
                for key, data in self.data.items():
                    self.assertEqual(reader(*key), data)
            self.assertEqual(reader(*self.original), b"P" * 72)
            self.assertEqual(reader.snapshot()["ranges"], sorted(self.manifest["ranges"]))
            with self.assertRaises(ValueError):
                reader(*self.other)

    def test_recheck_each_pack_read_against_the_independent_pin(self):
        self.build()
        with pack.PackedRanges(self.output, self.store()) as reader:
            self.assertEqual(reader.read(self.ple), self.data[self.ple])
            with self.output.open("r+b") as f:
                f.seek(-1, 2)
                f.write(b"!")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                reader.read(self.ple)
            self.assertEqual(reader.read(self.expert), self.data[self.expert])

    def test_source_corruption_leaves_no_partial_file(self):
        before = set(self.root.iterdir())
        self.paths[self.ple].write_bytes(b"X" * 72)
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            self.build()
        self.assertEqual(set(self.root.iterdir()), before)
        self.manifest["ranges"][0][-1] = "f" * 64
        self.record.write_text(json.dumps(dict(store=self.manifest)), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.build()
        self.assertEqual(set(self.root.iterdir()), before)

    def test_never_overwrite_an_existing_or_concurrently_created_output(self):
        for destination in (self.source / "new", self.cache / "new", self.record):
            with self.assertRaises(ValueError):
                pack.pack_ranges(self.source, self.cache, self.record, destination)
        original = store.RouteStore.__call__

        def race(reader, *key):
            if not self.output.exists():
                self.output.write_bytes(b"other writer")
            return original(reader, *key)

        with patch.object(store.RouteStore, "__call__", race), self.assertRaises(FileExistsError):
            self.build()
        self.assertEqual(self.output.read_bytes(), b"other writer")
