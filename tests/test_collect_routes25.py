"""Syntetyczne zdarzenia Qwen4 bez ładowania DLL, wykonywania modelu i pobrań."""

from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from aim_lang.weights.gguf import Tensor
from tools.qwen4 import collect_routes as capture


STRIDE = 589824
FAKE = bytes(STRIDE)
DIGEST = sha256(FAKE).hexdigest()
NAMES = [f"blk.{layer}.ffn_{role}_exps.weight"
         for layer in range(40) for role in ("gate", "up", "down")]
FIRST = [6859134, 19245882, 28076495, 30402469, 45473891, 50280956, 60026288, 76926879,
         88534154, 97479650, 103450693, 111819513, 127198202, 136060796, 147061722, 152032497]
SECOND = [7560999, 12955505, 22926723, 36835216, 41969316, 51504446, 66583490, 74884329,
          86431788, 91796649, 105702607, 116275210, 122396985, 135804089, 145007778, 150875511]


class Stream:
    def __init__(self, tensors, *, mode, read_range, **kwargs):
        if mode != "direct":
            raise AssertionError(mode)
        self.tensors, self.read = tensors, read_range
        self.calls, self.digests, self.pending = 0, {}, {}
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def load(self, name, ids, stride):
        result = {}
        for i in ids:
            result[i] = self.read(self.tensors[name].offset + stride * i, stride)
            self.digests[name, i] = DIGEST
        self.calls += 1
        return result

    def stats(self):
        return {"calls": self.calls}


class Engine:
    v = 248320

    def __init__(self, path, *, hook, enable, **options):
        if not enable or not callable(hook):
            raise AssertionError("native")
        self.hook = hook
        self.history = []
        self.closed = False
        self.edit = lambda key, event: event

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def tokens(self, prompt):
        return np.array([9419] if prompt == "Hello" else [5, 6], "i4")

    def piece(self, token):
        return str(token)

    def infer(self, ids, reset):
        if len(ids) != 1 or reset != (not self.history):
            raise AssertionError("bad reset or input")
        self.history.extend(ids)
        rows = capture._ple_indices(self.history)
        ple = dict(op="GET_ROWS", source="per_layer_token_embd.weight", stride=72, type_id=20,
                   ne=[128, 160003584, 1, 1], size=11520258048,
                   index_shape=[16, 1, 1, 1], indices=rows)
        e = self.edit("ple", ple)
        if e and self.hook(e) is None:
            raise AssertionError("PLE must be staged")
        for i, name in enumerate(NAMES):
            dims = [512, 2048] if "_down_" in name else [2048, 512]
            event = dict(op="MUL_MAT_ID", source=name, type_id=12, size=STRIDE * 256,
                         stride=STRIDE, ne=[*dims, 256, 1], index_shape=[8, 1, 1, 1],
                         indices=list(range(8)))
            e = self.edit(i, event)
            if e and self.hook(e) is None:
                raise AssertionError("Expert must be staged")
        scores = np.zeros(self.v, "f4")
        scores[11 if len(self.history) == 1 else 353] = 3.25
        return scores, []


class CollectTests(unittest.TestCase):
    def setUp(self):
        self.tensors = {
            k: Tensor(k, 12, (512, 2048, 256) if "_down_" in k else (2048, 512, 256),
                      n * STRIDE * 256, STRIDE * 256) for n, k in enumerate(NAMES)}
        self.rows, self.weights = [], []
        self.edit = lambda key, event: event

    def read(self, shard, offset, count):
        if shard == 1:
            self.rows.append((offset, count))
            return offset.to_bytes(8, "little") * 9
        if shard != 0:
            raise AssertionError("unexpected shard")
        self.weights.append((offset, count))
        return FAKE

    def run_collect(self, prompt="Hello", steps=1, reader=None, stream_class=Stream, **options):
        def cpu(*args, **kwargs):
            self.cpu = Engine(*args, **kwargs)
            self.cpu.edit = self.edit
            return self.cpu

        def stream(*args, **kwargs):
            self.stream = stream_class(*args, **kwargs)
            return self.stream

        with (patch.object(capture, "_cpu", cpu),
              patch.object(capture, "ExpertStream", stream),
              patch.object(capture, "verify_files", return_value=self.tensors) as verify):
            result = capture.collect(Path("."), prompt, steps, reader or self.read, workers=2, **options)
            verify.assert_called_once_with([Path(capture.MODEL.format(i)) for i in (1, 2)], sample=True)
            return result

    def test_eight_ordered_steps_and_bounded_reads(self):
        result = self.run_collect(steps=8)
        json.dumps(result, allow_nan=False)
        self.assertEqual(self.cpu.history, [9419, 11] + [353] * 6)
        self.assertEqual(result["tokens"], [11] + [353] * 7)
        self.assertFalse(result["native_verified"])
        self.assertEqual(result["stream"]["calls"], 960)
        self.assertEqual(result["load_calls"], 960)
        self.assertEqual([s["load_calls"] for s in result["steps"]], [120] * 8)
        self.assertEqual(result["load_seconds"], sum(s["load_seconds"] for s in result["steps"]))
        self.assertEqual(len(result["digests"]), 960)
        self.assertEqual(result["steps"][0]["ple_indices"], FIRST)
        self.assertEqual(result["steps"][1]["ple_indices"], SECOND)
        self.assertCountEqual(self.rows, [(192 + 72 * i, 72) for step in result["steps"]
                                         for i in step["ple_indices"]])
        self.assertEqual(self.weights, [(t.offset + STRIDE * i, STRIDE)
                                       for t in self.tensors.values() for i in range(8)] * 8)
        self.assertEqual(result["routes"], [[[k, list(range(8)), STRIDE] for k in NAMES]] * 8)
        scores = np.zeros(248320, "f4")
        scores[11] = 3.25
        self.assertEqual(result["steps"][0]["sha256"], sha256(scores.tobytes()).hexdigest())
        self.assertTrue(self.cpu.closed and self.stream.closed)

    def test_load_wall_time_excludes_ple_and_gaps_between_calls(self):
        # Jeden prawdziwy blok ExpertStream, dwa wątki i kontrolowany zegar
        # obserwatora. W drugim kroku wszystkie 24 projekcje są w pamięci.
        elapsed_ms = 0
        durations = iter([5, 0, 2, 1, 0, 0])
        pending = []

        class TimedStream(capture.ExpertStream):
            def load(self, name, ids, stride):
                nonlocal elapsed_ms
                result = super().load(name, ids, stride)
                pending.append(len(self.pending))
                elapsed_ms += next(durations)
                return result

        def reader(shard, offset, count):
            nonlocal elapsed_ms
            if shard == 1 and offset in (192 + FIRST[0] * 72, 192 + SECOND[0] * 72):
                elapsed_ms += 11
            return self.read(shard, offset, count)

        def one_block(key, event):
            nonlocal elapsed_ms
            if key == "ple":
                return event
            if key < 3:
                elapsed_ms += 10  # Symulowane obliczenia GGML poza stream.load.
                return event

        self.edit = one_block
        with (patch.object(capture, "_NAMES", NAMES[:3]),
              patch.object(capture, "perf_counter", lambda: elapsed_ms / 1000),
              patch.object(capture, "perf_counter_ns", lambda: elapsed_ms * 1_000_000)):
            report = self.run_collect(steps=2, reader=reader, stream_class=TimedStream,
                                      policy="lru", memory_bytes=24 * STRIDE)
        self.assertEqual(pending, [16, 8, 0] * 2)
        self.assertEqual(report["stream"]["hits"], 24)
        self.assertEqual(len(self.weights), 24)
        self.assertEqual(report["load_calls"], 6)
        self.assertAlmostEqual(report["load_seconds"], .008)
        for step, load in zip(report["steps"], (.007, .001), strict=True):
            self.assertEqual(step["load_calls"], 3)
            self.assertAlmostEqual(step["load_seconds"], load)
            self.assertAlmostEqual(step["infer_seconds"], .030 + load)
            self.assertAlmostEqual(step["ple_seconds"], .011)

    def test_wrong_logit_digest_stops_before_reading_the_next_step(self):
        with self.assertRaisesRegex(ValueError, "logitów"):
            self.run_collect(steps=8, expected_logits=["0"*64])
        self.assertEqual(len(self.rows), 16)
        self.assertEqual(len(self.weights), 960)

    def test_bad_header_or_prompt_never_reads_projections(self):
        with (patch.object(capture, "verify_files", side_effect=ValueError("header")),
              patch.object(capture, "_cpu", side_effect=AssertionError), self.assertRaisesRegex(ValueError, "header")):
            capture.collect(".", "Hello", 8, self.read)
        with self.assertRaisesRegex(ValueError, "jeden token"):
            self.run_collect(prompt="many tokens")
        self.assertTrue(self.cpu.closed and self.stream.closed)
        self.assertFalse(self.rows or self.weights)

    def test_no_fallback_on_bad_or_missing_events(self):
        for pos, changes in [
            ("ple", None), ("ple", {"indices": FIRST[::-1]}), ("ple", {"type_id": 12}),
            ("ple", {"source": "other.weight"}), (0, {"type_id": 13}), (0, {"stride": 1}),
            (0, {"ne": [512, 2048, 256, 1]}), (0, {"indices": [1] * 8}),
            (0, {"indices": [256] + list(range(7))}), (0, {"source": NAMES[1]}),
            (1, {"indices": list(reversed(range(8)))}), (119, None),
        ]:
            with self.subTest(pos=pos, changes=changes):
                self.weights.clear()
                self.edit = lambda key, event: (event if key != pos else
                                                None if changes is None else event | changes)
                with self.assertRaises(ValueError):
                    self.run_collect()
                self.assertEqual(len(self.weights), 0 if pos == "ple" else 8 * pos)
                self.assertTrue(self.cpu.closed and self.stream.closed)

    def test_read_exceptions_short_data_and_unplanned_ranges(self):
        for reader in (lambda s, o, n: b"x", lambda s, o, n: bytes(72) if s else b"x",
                       Mock(side_effect=OSError("test"))):
            with self.subTest(reader=reader), self.assertRaises((ValueError, OSError)):
                self.run_collect(reader=reader)
            self.assertTrue(self.cpu.closed and self.stream.closed)
        callback = Mock(side_effect=AssertionError)
        with self.assertRaisesRegex(ValueError, "spoza"):
            capture._Capture(self.tensors, callback).read_projection(0, STRIDE)
        callback.assert_not_called()

    def test_changed_ple_row_is_rejected_on_reuse(self):
        seen = set()

        def reader(shard, offset, count):
            if shard == 0:
                return FAKE
            data = bytes([int(offset in seen)]) * count
            seen.add(offset)
            return data

        with self.assertRaisesRegex(ValueError, "Zmieniono wiersz"):
            self.run_collect(steps=8, reader=reader)
        self.assertTrue(self.cpu.closed and self.stream.closed)


if __name__ == "__main__":
    unittest.main()
