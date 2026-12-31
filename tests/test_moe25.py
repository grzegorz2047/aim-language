"""Zakresy GGUF i odczyt wyłącznie aktywnych ekspertów bez pliku modelu."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import tempfile
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

from tools.qwen4.experts import cache_expert
from aim_lang.weights.gguf import Tensor
from tools.qwen4.moe import ExpertStream, projection


STRIDES = (589824, 720896, 860160)


def triplet(block):
    offset = (1 << 32) + block * (16 << 20)
    tensors = {}
    for role, typ, stride in zip(("gate", "up", "down"), (12, 13, 14), STRIDES):
        name = f"blk.{block}.ffn_{role}_exps.weight"
        shape = (512, 2048, 3) if role == "down" else (2048, 512, 3)
        tensors[name] = Tensor(name, typ, shape, offset, stride * 3)
        offset += stride * 3
    return tensors


def payload(offset, size):
    # Każdy zakres ma inną zawartość, także powyżej granicy 32 bitów.
    return offset.to_bytes(8, "little") * (size // 8)


class Projections(unittest.TestCase):
    def test_offsets_for_each_type_and_orientation(self):
        for tensor, stride in zip(triplet(1).values(), STRIDES):
            self.assertEqual(projection(tensor, 0), (tensor.offset, stride))
            self.assertEqual(projection(tensor, 2), (tensor.offset + 2 * stride, stride))

    def test_invalid_layout_or_index(self):
        t = next(iter(triplet(0).values()))
        for bad in (replace(t, name="blk.0.ffn_gate.weight"), replace(t, typ=10),
                    replace(t, shape=(2048, 512)), replace(t, shape=(128, 8192, 3)),
                    replace(t, shape=(2048, 511, 3)), replace(t, offset=-1),
                    replace(t, size=t.size + 1)):
            with self.subTest(tensor=bad), self.assertRaises(ValueError):
                projection(bad, 0)
        for index in (-1, 3, True, 1.0):
            with self.subTest(index=index), self.assertRaises(ValueError):
                projection(t, index)


class LayerBuffer(unittest.TestCase):
    def replay(self, tensors, budget, steps, policy="layers", workers=1):
        reads = []

        def source(offset, size):
            reads.append((offset, size))
            return payload(offset, size)

        with ExpertStream(tensors, read_range=source, mode="direct", workers=workers,
                          memory_bytes=budget, memory_policy=policy) as stream:
            for ids in steps:
                for name, tensor in tensors.items():
                    stride = tensor.size // tensor.shape[-1]
                    result = stream.load(name, ids, stride)
                    self.assertEqual(list(result), ids)
                    for i in ids:
                        self.assertEqual(result[i], payload(tensor.offset + i * stride, stride))
                self.assertFalse(stream.pending)
            info = stream.stats()
            self.assertEqual(info["memory_policy"], policy)
            self.assertLessEqual(info["peak_bytes"], budget)
            self.assertEqual(info["misses"], len(reads))
            self.assertEqual(info["read_bytes"], sum(n for _, n in reads))
        self.assertEqual(stream.stats()["current_bytes"], 0)
        return info, reads

    def test_reverse_order_reuses_one_expert_in_each_layer(self):
        tensors = triplet(0) | triplet(1)
        budget = 2 * sum(STRIDES)
        for workers in (1, 4):
            for policy, hits in (("layers", 6), ("lru", 0)):
                with self.subTest(workers=workers, policy=policy):
                    stats, reads = self.replay(tensors, budget, [[0, 1], [1, 0]], policy, workers)
                    self.assertEqual((stats["hits"], stats["misses"]), (hits, 24 - hits))
                    self.assertEqual(stats["current_bytes"], budget)
                    expected = [projection(t, i) for t in tensors.values()
                                for i in ([0, 1, 1] if policy == "layers" else [0, 1, 1, 0])]
                    self.assertCountEqual(reads, expected)

    def test_zero_and_subprojection_budgets(self):
        tensors = triplet(0) | triplet(1)
        gate = STRIDES[0]
        for budget, hits in ((0, 0), (gate - 1, 0), (gate, 1), (2 * gate, 2)):
            with self.subTest(budget=budget):
                stats, _ = self.replay(tensors, budget, [[0], [0]])
                self.assertEqual(stats["hits"], hits)
                self.assertEqual(stats["current_bytes"], hits * gate)
                self.assertEqual(stats["bypasses"], 12 - 2 * hits)
                self.assertEqual(stats["admissions"], hits)

    def test_common_remainder_across_different_projection_costs(self):
        # Blok 10 występuje w słowniku przed 2, lecz przydziały idą po numerach.
        tensors = triplet(10) | triplet(2)
        cheap = "blk.10.ffn_up_exps.weight"
        costly = "blk.2.ffn_up_exps.weight"
        tensors[cheap] = replace(tensors[cheap], typ=12, size=3 * STRIDES[0])
        one_per_block = sum(t.size // 3 for t in tensors.values())
        # Po pierwszej trójce i drugiej bramce w obu blokach zostaje dość
        # bajtów na up bloku 2 albo tylko na tańsze up bloku 10.
        for remaining, selected in ((STRIDES[1], costly), (STRIDES[0], cheap)):
            with self.subTest(remaining=remaining):
                budget = one_per_block + 2 * STRIDES[0] + remaining
                stats, reads = self.replay(tensors, budget, [[0, 1], [0, 1]])
                self.assertEqual(stats["hits"], 9)
                self.assertEqual(stats["current_bytes"], budget)
                self.assertEqual(stats["read_bytes"], 4 * one_per_block - budget)
                for name, t in tensors.items():
                    saved = name == selected or "ffn_gate" in name
                    self.assertEqual(reads.count(projection(t, 1)), 1 if saved else 2)

    def test_unknown_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            ExpertStream(triplet(0), mode="direct", read_range=payload, memory_policy="unknown")


class Stream(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "cache"
        self.tensors = triplet(0)
        self.gate, self.up, self.down = self.tensors

    def test_unique_ranges_original_order_and_offline_replay(self):
        reads = []
        expected = {}
        calls = [(self.up, (2, 0, 2)), (self.down, (0, 2)), (self.gate, (2, 0))]

        def source(offset, size):
            reads.append((offset, size))
            return payload(offset, size)

        for online in (True, False):
            kwargs = dict(read_range=source) if online else dict(digests=expected)
            with ExpertStream(self.tensors, self.folder, workers=2, mode="zstd", **kwargs) as stream:
                for name, ids in calls:
                    tensor = self.tensors[name]
                    stride = tensor.size // 3
                    result = stream.load(name, iter(ids), stride)
                    self.assertEqual(list(result), list(dict.fromkeys(ids)))
                    for index, data in result.items():
                        raw = payload(tensor.offset + index * stride, stride)
                        self.assertEqual(data, raw)
                        expected[name, index] = sha256(raw).hexdigest()
                self.assertEqual(stream.digests, expected)
                self.assertEqual(stream.calls, calls)
                self.assertFalse(stream.pending)
        self.assertCountEqual(reads, [(t.offset + i * n, n)
                                     for t, n in zip(self.tensors.values(), STRIDES) for i in (0, 2)])

    def test_fill_returns_verified_source_without_a_second_decode(self):
        for existing in (False, True):
            with self.subTest(existing=existing), patch(
                    "tools.qwen4.moe.read_expert", side_effect=AssertionError("drugi odczyt")):
                with ExpertStream(self.tensors, self.folder, read_range=payload, mode="zstd") as stream:
                    for tensor, stride in zip(self.tensors.values(), STRIDES):
                        result = stream.load(tensor.name, [1], stride)
                        self.assertEqual(result[1], payload(*projection(tensor, 1)))
                    self.assertEqual(stream.stats()["source_bytes"], sum(STRIDES))
                    self.assertEqual(stream.stats()["cache_bytes"], 0)

    def test_invalid_requests_do_not_start_reads(self):
        source = Mock(side_effect=AssertionError("nieoczekiwany odczyt"))
        n = STRIDES[0]
        for name, ids, stride in (("bad", [0], n), (self.gate, [], n), (self.gate, [1], n + 1),
                                  (self.gate, [1], float(n)), (self.gate, [1, True], n),
                                  (self.gate, [1, 1.0], n)):
            with ExpertStream(self.tensors, self.folder, read_range=source, workers=1) as stream:
                with self.assertRaises(ValueError):
                    stream.load(name, ids, stride)
        for bad in (None, self.tensors[self.up], replace(self.tensors[self.down], size=1)):
            tensors = self.tensors.copy()
            if bad is None:
                del tensors[self.down]
            else:
                tensors[self.down] = bad
            with ExpertStream(tensors, self.folder, read_range=source, workers=1) as stream:
                with self.assertRaises(ValueError):
                    stream.load(self.gate, [0], n)
        source.assert_not_called()
        self.assertFalse(self.folder.exists())

    def test_reject_changed_ids_repeated_role_or_early_block_switch(self):
        other = triplet(1)
        next_gate = next(iter(other))
        with ExpertStream(self.tensors | other, self.folder, read_range=payload,
                          mode="zstd", workers=1) as stream:
            stream.load(self.gate, [1], STRIDES[0])
            for name, i, stride in ((self.up, 2, STRIDES[1]), (self.gate, 1, STRIDES[0]),
                                    (next_gate, 1, STRIDES[0])):
                with self.assertRaises(ValueError):
                    stream.load(name, [i], stride)
            self.assertEqual(stream.calls, [(self.gate, (1,))])
            stream.load(self.up, [1], STRIDES[1])
            stream.load(self.down, [1], STRIDES[2])
            for name, stride in zip(other, STRIDES):
                data = stream.load(name, [0], stride)
                self.assertEqual(data[0], payload(other[name].offset, stride))

    def test_incomplete_source_and_missing_offline_projection(self):
        for reader in (None, lambda offset, size: b"short"):
            with ExpertStream(self.tensors, self.folder, read_range=reader, workers=1) as stream:
                with self.assertRaises(ValueError):
                    stream.load(self.gate, [0], STRIDES[0])
                self.assertFalse(stream.digests)
                self.assertFalse(stream.calls)
            self.assertFalse(stream.pending)
        self.assertFalse(self.folder.exists())

    def test_corrupted_cache_entry_cannot_be_substituted(self):
        t = self.tensors[self.gate]
        entry = cache_expert(self.folder, payload(t.offset, STRIDES[0]), t.typ, mode="raw")
        entry.path.write_bytes(bytes(STRIDES[0]))
        with ExpertStream(self.tensors, self.folder, mode="raw", workers=1,
                          digests={(self.gate, 0): entry.sha256}) as stream:
            with self.assertRaises(ValueError):
                stream.load(self.gate, [0], STRIDES[0])
            self.assertFalse(stream.calls)

    def batch(self, stream, ids):
        for name, stride in zip(self.tensors, STRIDES):
            output = stream.load(name, ids, stride)
            self.assertEqual(list(output), list(dict.fromkeys(ids)))
            for i, raw in output.items():
                self.assertEqual(raw, payload(self.tensors[name].offset + stride * i, stride))

    def pins(self, ids):
        return {(name, i): sha256(payload(*projection(tensor, i))).hexdigest()
                for name, tensor in self.tensors.items() for i in ids}

    def test_direct_reads_parallel_ranges_without_disk_or_decode(self):
        rendezvous = Barrier(3)

        def reader(offset, size):
            rendezvous.wait(timeout=5)
            return payload(offset, size)

        with (patch("tools.qwen4.moe.read_expert", side_effect=AssertionError),
              patch("tools.qwen4.moe.cache_expert", side_effect=AssertionError),
              ExpertStream(self.tensors, self.folder, read_range=reader, digests=self.pins([1]),
                           mode="direct", workers=3) as stream):
            self.batch(stream, [1, 1])
            self.batch(stream, [1])
            info = stream.stats()
            self.assertEqual((info["hits"], info["misses"], info["evictions"]), (0, 6, 0))
            self.assertEqual(info["read_bytes"], 2 * sum(STRIDES))
            self.assertEqual(info["source_bytes"], info["read_bytes"])
            self.assertEqual((info["cache_bytes"], info["decode_ns"]), (0, 0))
            self.assertEqual((info["current_bytes"], info["peak_bytes"]), (0, 0))
            self.assertEqual(info["peak_batch_bytes"], sum(STRIDES))
            self.assertGreater(info["read_ns"], 0)
            self.assertGreater(info["hash_ns"], 0)
        self.assertFalse(self.folder.exists())

    def test_bad_budget_or_missing_reader(self):
        for budget in (-1, True, 1.5, None):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                ExpertStream(self.tensors, read_range=payload, mode="direct", memory_bytes=budget)
        with self.assertRaises(ValueError):
            ExpertStream(self.tensors, digests=self.pins([0]), mode="direct")

    def test_direct_pin_manifest_must_cover_all_three_roles_before_read(self):
        reader = Mock(side_effect=AssertionError("nieoczekiwany odczyt"))
        incomplete = self.pins([0])
        del incomplete[self.down, 0]
        for pins in ({}, incomplete, incomplete | {(self.down, 0): "invalid"}):
            with (self.subTest(keys=list(pins)),
                  ExpertStream(self.tensors, read_range=reader, digests=pins, mode="direct") as stream):
                with self.assertRaises(ValueError):
                    stream.load(self.gate, [0], STRIDES[0])
                self.assertFalse(stream.pending)
                self.assertFalse(stream.calls)
                self.assertEqual(stream.stats()["misses"], 0)
        reader.assert_not_called()

    def test_direct_rejects_short_mutable_and_modified_bytes(self):
        for reader in (lambda o, n: b"x", lambda o, n: bytearray(n), lambda o, n: bytes(n)):
            with (self.subTest(reader=reader),
                  ExpertStream(self.tensors, read_range=reader, mode="direct", digests=self.pins([0]),
                               memory_bytes=sum(STRIDES)) as stream):
                with self.assertRaises(ValueError):
                    stream.load(self.gate, [0], STRIDES[0])
                self.assertFalse(stream.pending)
                self.assertFalse(stream.calls)
                self.assertEqual(stream.stats()["current_bytes"], 0)

    def test_failed_worker_does_not_publish_partial_role_and_retry_works(self):
        broken = projection(self.tensors[self.gate], 1)[0]

        def reader(offset, size):
            if offset == broken:
                raise OSError("test")
            return payload(offset, size)

        with ExpertStream(self.tensors, read_range=reader, mode="direct",
                          memory_bytes=2 * sum(STRIDES)) as stream:
            with self.assertRaisesRegex(OSError, "test"):
                stream.load(self.gate, [0, 1], STRIDES[0])
            self.assertFalse(stream.pending)
            self.assertFalse(stream.digests)
            self.assertFalse(stream.calls)
            self.assertEqual(stream.stats()["current_bytes"], 0)
            broken = None
            self.batch(stream, [0, 1])
            self.assertEqual(stream.digests, self.pins([0, 1]))

    def test_direct_remembers_first_digest_when_unpinned(self):
        with ExpertStream(self.tensors, read_range=payload, mode="direct") as stream:
            self.batch(stream, [0])
            stream.read_range = lambda o, n: bytes(n)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                stream.load(self.gate, [0], STRIDES[0])
            self.assertEqual(stream.digests, self.pins([0]))

    def test_lru_budget_and_worker_independent_eviction(self):
        limit = 2 * sum(STRIDES)
        for workers in (1, 4):
            with (self.subTest(workers=workers),
                  ExpertStream(self.tensors, read_range=payload, mode="direct",
                               memory_bytes=limit, workers=workers) as stream):
                for i in (0, 1, 0, 2, 0, 1):
                    self.batch(stream, [i])
                    self.assertLessEqual(stream.stats()["current_bytes"], limit)
                info = stream.stats()
                self.assertEqual((info["hits"], info["misses"], info["evictions"]), (6, 12, 6))
                self.assertEqual(info["read_bytes"], 4 * sum(STRIDES))
                self.assertEqual((info["memory_bytes"], info["current_bytes"], info["peak_bytes"]),
                                 (limit, limit, limit))
            self.assertEqual(stream.stats()["current_bytes"], 0)
            self.assertEqual(stream.stats()["peak_bytes"], limit)
            self.assertEqual(info["current_bytes"], limit)

    def test_whole_batch_sees_hits_before_pending_entries_are_evicted(self):
        for workers in (1, 4):
            with (self.subTest(workers=workers),
                  ExpertStream(self.tensors, read_range=payload, mode="direct",
                               memory_bytes=sum(STRIDES), workers=workers) as stream):
                self.batch(stream, [0])
                self.batch(stream, [1, 0, 1])
                info = stream.stats()
                self.assertEqual((info["hits"], info["misses"]), (3, 6))
                self.assertEqual(info["read_bytes"], 2 * sum(STRIDES))
                self.assertEqual(info["peak_batch_bytes"], 2 * sum(STRIDES))
                self.assertEqual(info["peak_bytes"], sum(STRIDES))

    def test_oversize_entries_bypass_lru_without_displacing_smaller_one(self):
        with ExpertStream(self.tensors, read_range=payload, mode="direct",
                          memory_bytes=STRIDES[0]) as stream:
            self.batch(stream, [0])
            self.batch(stream, [0])
            info = stream.stats()
            self.assertEqual((info["hits"], info["misses"], info["evictions"]), (1, 5, 0))
            self.assertEqual(info["current_bytes"], STRIDES[0])
            self.assertEqual(info["read_bytes"], 2 * sum(STRIDES) - STRIDES[0])

    def test_offline_lru_counts_compressed_bytes_only_on_miss(self):
        entries = [cache_expert(self.folder, payload(*projection(t, 0)), t.typ, mode="zstd")
                   for t in self.tensors.values()]
        stored = sum(e.stored_bytes for e in entries)
        self.assertLess(stored, sum(STRIDES))
        with ExpertStream(self.tensors, self.folder, mode="zstd", digests=self.pins([0]),
                          memory_bytes=sum(STRIDES)) as stream:
            self.batch(stream, [0])
            for entry in entries:
                entry.path.unlink()
            self.batch(stream, [0])
            info = stream.stats()
            self.assertEqual((info["hits"], info["misses"]), (3, 3))
            self.assertEqual((info["source_bytes"], info["cache_bytes"], info["read_bytes"]),
                             (0, stored, stored))
            self.assertGreater(info["decode_ns"], 0)
            self.assertGreater(info["read_ns"], 0)


class CallTrace(unittest.TestCase):
    def test_limit_does_not_truncate_count(self):
        tensors = triplet(0)
        for limit in (0, 2):
            with ExpertStream(tensors, mode="direct", read_range=payload, call_limit=limit) as stream:
                for name, stride in zip(tensors, STRIDES):
                    stream.load(name, [0], stride)
                self.assertEqual(stream.calls, [(name, (0,)) for name in list(tensors)[:limit]])
                self.assertEqual(stream.stats()["calls"], 3)
        for value in (True, -1, 0.1):
            with self.assertRaises(ValueError):
                ExpertStream(tensors, mode="direct", read_range=payload, call_limit=value)
