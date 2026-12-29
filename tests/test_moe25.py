"""Zakresy GGUF i odczyt wyłącznie aktywnych ekspertów bez pliku modelu."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from aim_experts25 import cache_expert
from aim_gguf24 import Tensor
from aim_moe25 import ExpertStream, projection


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
