"""Synthetic, bounded tests of the read-only expert route benchmark."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.qwen4.experts import cache_expert
from aim_lang.weights.gguf import Tensor
from tools.qwen4 import bench_experts as bench


class Benchmark(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "cache"
        self.gguf = self.root / "sample.gguf"

    def small_trace(self):
        trace = bench.Trace(self.gguf, {}, [], {}, {})
        route = []
        with self.gguf.open("xb") as f:
            for role, typ, size in (("gate", 12, 589824), ("up", 13, 720896), ("down", 14, 860160)):
                name = f"blk.0.ffn_{role}_exps.weight"
                dims = (512, 2048, 2) if role == "down" else (2048, 512, 2)
                trace.tensors[name] = Tensor(name, typ, dims, f.tell(), 2 * size)
                f.seek(size, 1)  # Absent expert 0 must never be read.
                data = bytes([typ]) * size
                trace.allowed[f.tell(), size] = name, 1
                trace.digests[name, 1] = sha256(data).hexdigest()
                f.write(data)
                cache_expert(self.cache, data, typ, mode="zstd")
                route.append((name, [1], size))
        trace.routes = [route, route]
        return trace

    def test_direct_and_zstd_two_steps_including_memory_hits(self):
        trace = self.small_trace()
        proof = bench.check_bytes(trace, self.cache)
        size = 589824 + 720896 + 860160
        self.assertEqual(proof["gguf_bytes"], size)
        self.assertEqual(proof["distinct_projections"], 3)
        self.assertLess(proof["cache_bytes"], size)
        for mode in ("direct", "zstd"):
            for mib, policy in ((0, "lru"), (3, "lru"), (4, "layers")):
                with self.subTest(mode=mode, mib=mib, policy=policy):
                    result = bench.replay(trace, self.cache, mode, 1, mib, policy)
                    self.assertTrue(result["all_sha256_verified"])
                    self.assertGreater(result["peak_rss_bytes"], 0)
                    self.assertGreaterEqual(result["wall_with_checks_ns"], result["load_ns"])
                    self.assertEqual([s["checked"] for s in result["steps"]], [3, 3])
                    stats = result["steps"][1]["cumulative_stats"]
                    block, = result["steps"][1]["blocks"]
                    self.assertEqual(block["layer"], 0)
                    self.assertEqual(block["hits"], stats["hits"])
                    self.assertEqual(block["misses"] + block["hits"], 3)
                    self.assertEqual(block["load_ns"], result["steps"][1]["load_ns"])
                    self.assertEqual(sum(s["blocks"][0]["read_bytes"] for s in result["steps"]),
                                     stats["read_bytes"])
                    self.assertEqual(stats["memory_policy"], policy)
                    self.assertEqual(stats["hits"], 3 if mib else 0)
                    files = proof["gguf_bytes" if mode == "direct" else "cache_bytes"]
                    self.assertEqual(stats["read_bytes"], files if mib else 2 * files)

    def test_bound_picks_smallest_repeated_projections_and_checks_assumptions(self):
        trace = self.small_trace()
        self.assertEqual(bench.reuse_bound(trace, 0)["max_hits"], 0)
        self.assertEqual(bench.reuse_bound(trace, 1)["min_bytes_for_max_hits"], 589824)
        self.assertEqual(bench.reuse_bound(trace, 2)["max_hits"], 2)
        self.assertEqual(bench.reuse_bound(trace, 3)["max_hits"], 3)
        trace.routes[1] = trace.routes[0][1:] + [("other", [1], 12)]
        result = bench.reuse_bound(trace, 1)
        self.assertEqual((result["repeated"], result["min_bytes_for_max_hits"]), (2, 720896))
        trace.routes[1].append(trace.routes[1][0])
        with self.assertRaisesRegex(ValueError, "distinct"):
            bench.reuse_bound(trace, 1)
        trace.routes[1][-1] = (trace.routes[0][0][0], [1], 42)
        with self.assertRaisesRegex(ValueError, "size changed"):
            bench.reuse_bound(trace, 1)

    def test_unrecorded_corrupt_or_missing_data(self):
        trace = self.small_trace()
        with self.assertRaisesRegex(ValueError, "Unrecorded"):
            trace.read_range(0, 589824)
        with self.gguf.open("r+b") as f:
            f.seek(589824)
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "GGUF data"):
            bench.check_bytes(trace, self.cache)
        with self.assertRaises(ValueError):
            bench.replay(trace, self.cache, "direct", 1, 0, "lru")
        missing = self.root / "missing"
        with self.assertRaises(FileNotFoundError):
            bench.replay(trace, missing, "zstd", 1, 0, "lru")
        self.assertFalse(missing.exists())

    def test_independent_sha_catches_wrong_stream_output(self):
        trace = self.small_trace()
        with patch.object(bench.ExpertStream, "load", lambda self, k, ids, n: {1: bytes(n)}):
            with self.assertRaisesRegex(ValueError, "Incorrect bytes"):
                bench.replay(trace, self.cache, "direct", 1, 0, "lru")

    def test_zero_budget_is_measured_only_once_per_mode(self):
        configurations = list(bench.configurations([0, 0, 128], ["lru", "layers"]))
        self.assertEqual(configurations[:2], [("direct", 0, "lru"), ("zstd", 0, "lru")])
        self.assertEqual(len(configurations), 6)
        self.assertIn(("zstd", 128, "layers"), configurations)

    def test_recorded_metadata_pins_order_and_digests_before_reading_weights(self):
        # A fake index exposes only metadata. The file ends after the header.
        header = b"sample header"
        (self.root / bench.MODEL.format(1)).write_bytes(header)
        info = [(len(header), len(header), sha256(header).hexdigest(), None)]
        stride = 589824
        events, records, ranges, rows, calls, tensors = [], [], [], [], [], []
        for i in range(120):
            name = f"blk.{i // 3}.ffn_{('gate', 'up', 'down')[i % 3]}_exps.weight"
            t = Tensor(name, 12, (2048, 512, 8), i * 8 * stride + len(header), 8 * stride)
            tensors.append(t)
            ids = list(range(8))
            calls.append((name, ids, stride))
            events.append(dict(op="MUL_MAT_ID", source=name, indices=ids, type_id=t.typ,
                               size=t.size, ne=t.shape, stride=stride))
            for j in ids:
                pos = t.offset + j * stride
                digest = sha256(str(pos).encode()).hexdigest()
                records.append([name, j, digest])
                rows.append([name, j, 12, pos, stride, digest])
                ranges.append([0, pos, stride, digest])
        (self.root / "reference-zstd").mkdir()
        (self.root / "online-zstd").mkdir()
        file = self.root / "reference-zstd/events-0.json"
        file.write_bytes(bench.canonical(events))
        manifest = self.root / "online-zstd/manifest.json"
        manifest.write_bytes(bench.canonical(records))
        (self.root / "active.jsonl").write_text("\n".join(map(json.dumps, ranges)), encoding="utf-8")
        with patch.multiple(bench, PARTS=info, read_index=lambda *a, **k: tensors,
                            ROUTES=[sha256(bench.canonical(calls)).hexdigest()],
                            MANIFEST=sha256(bench.canonical(sorted(rows))).hexdigest()):
            actual = bench.recorded_trace(self.root)
            self.assertEqual(actual.rows(), sorted(rows))
            file.write_bytes(bench.canonical(events[::-1]))
            with self.assertRaisesRegex(ValueError, "route differs"):
                bench.recorded_trace(self.root)
            file.write_bytes(bench.canonical(events))
            records[0][2] = "0" * 64
            manifest.write_bytes(bench.canonical(records))
            with self.assertRaisesRegex(ValueError, "digest"):
                bench.recorded_trace(self.root)
