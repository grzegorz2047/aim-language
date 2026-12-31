"""Resume unfinished roles after a synthetic read failure, with no external I/O."""

from collections import Counter
from hashlib import sha256
import unittest

from tools.qwen4.moe import ExpertStream, projection
from tests.test_moe25 import STRIDES, payload, triplet


class Retry(unittest.TestCase):
    def setUp(self):
        self.tensors = triplet(0) | triplet(1)
        self.gate, self.up, self.down = triplet(0)
        self.broken = projection(self.tensors[self.up], 1)
        self.reads = []

    def source(self, offset, size):
        self.reads.append((offset, size))
        if self.broken == (offset, size):
            raise OSError("read failure")
        return payload(offset, size)

    def stream(self, **kw):
        return ExpertStream(self.tensors, read_range=self.source, mode="direct", **kw)

    def load(self, stream, name, ids=(0, 1)):
        tensor = self.tensors[name]
        result = stream.load(name, ids, tensor.size // tensor.shape[-1])
        self.assertEqual(list(result), list(dict.fromkeys(ids)))
        for i, data in result.items():
            self.assertEqual(data, payload(*projection(tensor, i)))
            self.assertEqual(stream.digests[name, i], sha256(data).hexdigest())

    def fail_second(self, stream):
        self.load(stream, self.gate)
        with self.assertRaisesRegex(OSError, "read failure"):
            self.load(stream, self.up)
        self.assertFalse(stream.pending)
        self.assertEqual(stream.stats()["calls"], 1)
        self.broken = None

    def test_retry_either_unfinished_role_first_then_switch_layer(self):
        for workers, first, last in ((1, self.up, self.down), (4, self.down, self.up)):
            self.broken = projection(self.tensors[self.up], 1)
            self.reads.clear()
            with self.subTest(first=first), self.stream(workers=workers, call_limit=0) as stream:
                self.fail_second(stream)
                self.assertEqual(set(stream.digests), {(self.gate, i) for i in (0, 1)})
                self.load(stream, first, [1, 0, 1])
                self.assertEqual(set(stream.pending), {(last, i) for i in (0, 1)})
                self.load(stream, last)
                self.assertFalse(stream.pending)
                self.assertEqual(stream.stats()["misses"], 10)
                counts = Counter(self.reads)
                for i in (0, 1):
                    self.assertEqual(counts[projection(self.tensors[self.gate], i)], 1)
                for name in triplet(1):
                    self.load(stream, name)
                self.assertFalse(stream.pending)
                self.assertEqual(stream.stats()["calls"], 6)

    def test_requesting_completed_role_restarts_all_three(self):
        with self.stream(workers=1) as stream:
            self.fail_second(stream)
            for name in (self.gate, self.down, self.up):
                self.load(stream, name)
            self.assertFalse(stream.pending)
            self.assertEqual(stream.stats()["calls"], 4)
            self.assertEqual(stream.stats()["misses"], 12)

    def test_changed_ids_or_layer_start_fresh_without_leaking_retry(self):
        for block, ids in ((0, [1, 2]), (1, [0, 1])):
            self.broken = projection(self.tensors[self.up], 1)
            with self.subTest(block=block), self.stream(workers=1) as stream:
                self.fail_second(stream)
                gate, up, down = triplet(block)
                self.load(stream, up, ids)
                self.assertEqual({name for name, _ in stream.pending}, {gate, down})
                self.load(stream, gate, ids)
                self.load(stream, down, ids)
                self.assertFalse(stream.pending)
                for name in (self.up, self.gate, self.down):
                    self.load(stream, name)
                self.assertFalse(stream.pending)

    def test_retry_last_role_twice_preserves_layer_selection_and_pins(self):
        ids = [1]
        pins = {(name, 1): sha256(payload(*projection(t, 1))).hexdigest()
                for name, t in triplet(0).items()}
        for policy in ("layers", "adaptive"):
            self.broken = projection(self.tensors[self.down], 1)
            with (self.subTest(policy=policy),
                  self.stream(memory_policy=policy, memory_bytes=STRIDES[0],
                              digests=pins, workers=1) as stream):
                self.load(stream, self.up, ids)
                self.load(stream, self.gate, ids)
                with self.assertRaises(OSError):
                    self.load(stream, self.down, ids)
                self.broken = None
                stream.read_range = lambda o, n: bytes(n)
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    self.load(stream, self.down, ids)
                stream.read_range = self.source
                self.load(stream, self.down, ids)
                self.assertFalse(stream.pending)
                self.assertEqual(stream.stats()["current_bytes"], STRIDES[0])
                for name in triplet(0):
                    self.load(stream, name, ids)
                self.assertEqual(stream.stats()["hits"], 1)
                self.assertEqual(stream.stats()["calls"], 6)
