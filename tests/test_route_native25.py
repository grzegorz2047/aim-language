"""Tiny GGUF fixtures and synthetic CPU callbacks. No network or llama.dll."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from aim_lang.weights.gguf import Tensor
from tools.qwen4 import route_store, verify_route_native as native


def sha(data):
    return sha256(data).hexdigest()


def projection(tensor, index):
    return tensor.offset + 4 * index, 4


def ple(history):
    return list(range(16 * (len(history) - 1), 16 * len(history)))


class NativeRouteTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.source, self.cache, self.scratch = (root / s for s in ("source", "cache", "scratch"))
        for path in (self.source, self.cache, self.scratch):
            path.mkdir()
        (self.scratch / "keep").write_bytes(b"untouched")
        self.output = root / "proof.json"
        self.report = root / "record.json"
        self.argv = [str(self.source), "--cache", str(self.cache), "--scratch", str(self.scratch),
                     "--record", str(self.report), "--output", str(self.output)]
        self.parts = [self.source / native.MODEL.format(i) for i in (1, 2)]
        one, two = bytearray(64 + 120 * 1024), bytearray(192 + 32 * 72)
        one[:8], two[:4] = b"headbody", b"part"
        parts = [(len(one), 4, sha(one[:4]), ""), (len(two), 192, sha(two[:192]), "")]
        tensors = {"dense": Tensor("dense", 0, (1,), 4, 4)}
        for j, name in enumerate(native._NAMES):
            dims = (512, 2048, 256) if "_down_" in name else (2048, 512, 256)
            tensors[name] = Tensor(name, 12, dims, 64 + j * 1024, 1024)
        self.tensors = tensors
        self.scores = np.zeros((2, 32), dtype=np.float32)
        r = self.record = dict(mode="direct", prompt="Synthetic", threads=4, steps=[], routes=[],
                               tokens=[7, 11], store=dict(revision=native.REVISION))
        experts, rows, used = {}, [], {}
        for step, token in enumerate(r["tokens"]):
            self.scores[step, token] = 2.
            indices = ple([5] * (step + 1))
            r["steps"].append(dict(input=[5 if not step else 7], token=token, ple_indices=indices,
                                   sha256=sha(self.scores[step].tobytes())))
            for i in indices:
                pos, data = 192 + i * 72, bytes([i + 1]) * 72
                two[pos:pos + 72] = data
                rows.append([i, sha(data)])
                used[1, pos, 72] = sha(data)
            route = []
            for name in native._NAMES:
                ids = list(range(step, step + 8))
                route.append([name, ids, 4])
                for i in ids:
                    pos, n = projection(tensors[name], i)
                    data = pos.to_bytes(n, "little")
                    one[pos:pos + n] = data
                    experts[name, i] = used[0, pos, n] = sha(data)
            r["routes"].append(route)
        r["digests"] = [[*key, digest] for key, digest in sorted(experts.items())]
        r["ple_digests"] = rows
        ranges = r["store"]["ranges"] = [[*key, digest] for key, digest in sorted(used.items())]
        # One projection exists only in the cache. Other rows come from the original pair.
        shard, pos, n, digest = ranges[0]
        self.fragment = self.cache / f"{shard}-{pos}-{n}-{digest}.part"
        self.fragment.write_bytes(one[pos:pos + n])
        one[pos:pos + n] = bytes(n)
        self.parts[0].write_bytes(one)
        self.parts[1].write_bytes(two)

        def manifest(name, entries):
            data = "".join(json.dumps(e) + "\n" for e in entries).encode()
            (self.source / name).write_bytes(data)
            return sha(data)

        common = dict(verify_files=Mock(return_value=tensors), PARTS=parts, projection=projection)
        self.fetch = Mock(side_effect=AssertionError("unexpected network request"))
        self.free = SimpleNamespace(free=2 << 30)
        for replacement in [
            patch.multiple(route_store, **common, fetch=self.fetch, ACTIVE=manifest("active.jsonl", ranges[1:]),
                           DENSE=manifest("dense.jsonl", [[4, 4, sha(b"body")]])),
            patch.multiple(native, **common, _ntfs=Mock(), _size_sparse=lambda f, n: f.truncate(n),
                           _cpu=self.cpu, _VOCAB=32, _ple_indices=ple),
            patch.object(native.shutil, "disk_usage", return_value=self.free),
        ]:
            replacement.start()
            self.addCleanup(replacement.stop)
        self.invocations, self.finished = [], []
        self.failure = None

    @contextmanager
    def cpu(self, path, *, threads, n_ctx, hook, enable):
        self.assertEqual((threads, n_ctx, enable), (4, 128, hook is not None))
        self.assertEqual(path.parent.parent, self.scratch)
        with path.open("rb") as f:
            self.assertEqual(f.read(8), b"headbody")
            f.seek(64)
            self.assertEqual(f.read(4), (64).to_bytes(4, "little"))
        self.invocations.append(enable)
        step = 0

        def infer(ids, reset):
            nonlocal step
            info = self.record["steps"][step]
            self.assertEqual((ids, reset), (info["input"], step == 0))
            if enable:
                if self.failure != "missing-ple":
                    self.assertIsNone(hook(dict(op="GET_ROWS", source=native._PLE, type_id=20,
                        size=native._ROWS * 72, ne=[128, native._ROWS, 1, 1], stride=72,
                        index_shape=[16, 1, 1, 1], indices=info["ple_indices"])))
                for pos, (name, selected, stride) in enumerate(self.record["routes"][step]):
                    if self.failure == "short" and pos == 119:
                        break
                    if self.failure == "off-route":
                        self.assertEqual(pos, 0)
                        selected = selected[::-1]
                    t = self.tensors[name]
                    self.assertIsNone(hook(dict(op="MUL_MAT_ID", source=name, indices=selected,
                        type_id=t.typ, size=t.size, ne=[*t.shape, 1], stride=stride, index_shape=[8, 1, 1, 1])))
            scores = self.scores[step].copy()
            if not enable and self.failure == "bit":
                scores[0] = -0.0
            if not enable and self.failure == "interrupt":
                raise KeyboardInterrupt
            self.finished.append((enable, step))
            step += 1
            return scores, []

        try:
            yield SimpleNamespace(v=32, tokens=lambda prompt: np.array([5]), infer=infer)
        finally:
            self.assertTrue(path.is_file())

    def invoke(self):
        self.report.write_text(json.dumps(self.record), encoding="utf-8")
        try:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                native.main(self.argv)
        finally:
            self.fetch.assert_not_called()
            self.assertEqual(list(self.scratch.iterdir()), [self.scratch / "keep"])
            self.assertEqual((self.scratch / "keep").read_bytes(), b"untouched")

    def test_guard_then_native_offline(self):
        before = [p.read_bytes() for p in self.parts + [self.fragment]]
        self.invoke()
        self.assertEqual(self.invocations, [True, False])
        self.assertEqual(self.finished, [(True, 0), (True, 1), (False, 0), (False, 1)])
        self.assertEqual(before, [p.read_bytes() for p in self.parts + [self.fragment]])
        result = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertTrue(result["guarded_route_verified"] and result["native_verified"])
        self.assertFalse(result["native_routes_observed"] or result["full_shards_verified"])
        self.assertEqual(result["record_sha256"], sha(self.report.read_bytes()))
        self.assertEqual(result["logits_checked"], 64)
        self.assertEqual(result["expert_calls"], 240)
        self.assertEqual(result["distinct_projections"], 1080)
        self.assertEqual(result["distinct_ple_rows"], 32)
        self.assertEqual(result["download_bytes"], 0)

    def test_refuse_inconsistent_manifest_before_copy(self):
        for edit in (lambda r: r["routes"][0].pop(), lambda r: r["routes"][1][1][1].reverse(),
                     lambda r: r["steps"][0]["ple_indices"].reverse(), lambda r: r["ple_digests"].pop(),
                     lambda r: r["digests"].pop(), lambda r: r["store"]["ranges"].pop(),
                     lambda r: r["steps"][1].update(input=[17])):
            changed = json.loads(json.dumps(self.record))
            edit(changed)
            with self.assertRaises(ValueError):
                native._plan(changed, self.tensors)

    def test_missing_and_corrupt_range(self):
        self.fragment.write_bytes(b"oops")
        with self.assertRaisesRegex(ValueError, "Corrupt range"):
            self.invoke()
        self.fragment.unlink()
        with self.assertRaisesRegex(ValueError, "Missing or changed range"):
            self.invoke()
        self.assertEqual(self.invocations, [])
        self.assertFalse(self.output.exists())

    def test_readback_before_inference(self):
        def read(path, offset, count, digest):
            if path.parent.parent == self.scratch and offset == 64:
                with path.open("r+b") as f:
                    f.seek(offset)
                    f.write(b"oops")
            return route_store._read(path, offset, count, digest)

        with patch.object(native, "_read", read), self.assertRaisesRegex(ValueError, "Corrupt range"):
            self.invoke()
        self.assertEqual(self.invocations, [])
        self.assertFalse(self.output.exists())

    def test_fail_closed_on_route_drift(self):
        for failure in ("missing-ple", "off-route", "short"):
            self.failure = failure
            self.invocations.clear()
            with self.subTest(failure=failure), self.assertRaisesRegex(ValueError, "Off-route|Incomplete"):
                self.invoke()
            self.assertEqual(self.invocations, [True])
            self.assertFalse(self.output.exists())

    def test_different_digest_skips_native(self):
        self.record["steps"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "digest differs"):
            self.invoke()
        self.assertEqual(self.invocations, [True])
        self.assertFalse(self.output.exists())

    def test_signed_zero_is_a_difference(self):
        self.failure = "bit"
        with self.assertRaisesRegex(ValueError, "bits differ at step 0"):
            self.invoke()
        self.assertEqual(self.finished[-1], (False, 0))
        self.assertFalse(self.output.exists())

    def test_interrupt_still_cleans_temporary_files(self):
        self.failure = "interrupt"
        with self.assertRaises(KeyboardInterrupt):
            self.invoke()
        self.assertEqual(self.invocations, [True, False])
        self.assertFalse(self.output.exists())

    def test_refuse_low_space_and_existing_outputs(self):
        self.free.free = 512 << 20
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            self.invoke()
        self.output.write_bytes(b"keep")
        with self.assertRaises(SystemExit):
            self.invoke()
        self.assertEqual(self.output.read_bytes(), b"keep")
        self.assertEqual(self.invocations, [])


if __name__ == "__main__":
    unittest.main()
