"""Synthetic BF16 head and shared-KV integration. No OpenCL installation or GPU."""

from hashlib import sha256
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.qwen4 import probe_smol_generation as smol
from tools.qwen4 import smol_bf16 as bf


class HeadTests(unittest.TestCase):
    def test_validate_ids_and_final_hidden_before_dispatch(self):
        for bad in ([[1]], np.array([1], "i8"), np.array([[1]], "i4"),
                    np.array([[-1]], "i8"), np.array([[bf.VOCAB]], "i8"),
                    np.array([[2**32]], "i8"), np.zeros((2, 1), "i8"),
                    np.zeros((1, 0), "i8"), np.zeros((1, bf.MAX_ROWS + 1), "i8")):
            with self.assertRaises(ValueError):
                bf._ids(bad)
        ids = np.full((1, bf.MAX_ROWS), bf.VOCAB - 1, "i8")
        self.assertEqual(bf._ids(ids).dtype, np.int32)
        np.testing.assert_array_equal(bf._ids(ids), ids)
        for bad in (None, np.zeros((1, 1, bf.WIDTH), "f2"), np.zeros((1, bf.WIDTH), "f4"),
                    np.zeros((2, 1, bf.WIDTH), "f4"), np.zeros((1, 1, bf.WIDTH - 1), "f4"),
                    np.zeros((1, 0, bf.WIDTH), "f4"), np.zeros((1, bf.MAX_ROWS + 1, bf.WIDTH), "f4"),
                    np.full((1, 1, bf.WIDTH), np.inf, "f4"), np.full((1, 1, bf.WIDTH), np.nan, "f4")):
            with self.assertRaises(ValueError):
                bf._hidden(bad)


class FakeOpenCL(unittest.TestCase):
    """Check buffer/dispatch wiring on tiny widths. The kernel source is never executed."""

    def setUp(self):
        cl = self.cl = Mock()
        cl.mem_flags = SimpleNamespace(READ_ONLY=1, READ_WRITE=2, WRITE_ONLY=4, COPY_HOST_PTR=8)
        cl.VERSION_TEXT = "mock"
        gpu = SimpleNamespace(name="synthetic", driver_version="0", platform=SimpleNamespace(name="test"))
        devices = self.devices = [gpu]
        cl.get_platforms.return_value = [Mock(get_devices=Mock(return_value=devices))]
        cl.CommandQueue.side_effect = lambda ctx: SimpleNamespace(context=ctx)
        cl.Buffer.side_effect = self.buffer
        cl.enqueue_copy.side_effect = self.copy
        program = self.program = cl.Program.return_value.build.return_value
        program.lookup.side_effect = self.lookup
        program.project.side_effect = self.project
        for p in (patch.dict(sys.modules, {"pyopencl": cl}), patch.multiple(bf, WIDTH=64, VOCAB=128),
                  patch.multiple(smol, VOCAB=128, STATE=["0.key", "0.value"])):
            p.start()
            self.addCleanup(p.stop)
        self.matrix = np.eye(bf.WIDTH, bf.VOCAB, dtype="f4")
        self.matrix[-1, 0] = -0.
        self.words = (self.matrix.view("u4") >> 16).astype("u2")
        self.words.flags.writeable = False

    def buffer(self, ctx, flags, size=None, hostbuf=None):
        if hostbuf is not None:
            self.assertEqual(flags, self.cl.mem_flags.READ_ONLY | self.cl.mem_flags.COPY_HOST_PTR)
            return SimpleNamespace(data=hostbuf.copy(), size=hostbuf.nbytes)
        return SimpleNamespace(size=size)

    def copy(self, queue, dst, src, *, is_blocking):
        if is_blocking:
            self.assertLessEqual(dst.nbytes, src.size)
            np.copyto(dst, src.data, casting="no")
        else:
            self.assertLessEqual(src.nbytes, dst.size)
            self.assertTrue(src.flags.c_contiguous)
            dst.data = src.copy()

    def lookup(self, queue, grid, local, table, src, dest):
        self.assertEqual((grid, local, src.data.dtype), ((bf.WIDTH, src.data.size), (64, 1), np.int32))
        weights = (table.data.astype("u4") << 16).view("f4")
        dest.data = weights.T[src.data]

    def project(self, queue, grid, local, table, src, dest):
        self.assertEqual((grid, local, src.data.dtype), ((bf.VOCAB, src.data.shape[1]), (64, 1), np.float32))
        weights = (table.data.astype("u4") << 16).view("f4")
        dest.data = src.data @ weights

    def test_reject_invalid_table_and_ambiguous_device_before_allocation(self):
        for bad in (None, self.words.T, self.words.astype("f2"), self.words[:, ::-1]):
            with self.assertRaises(ValueError):
                bf.Head(bad, 0)
        with self.assertRaises(RuntimeError):
            bf.Head(self.words, 1)
        self.devices *= 2
        with self.assertRaises(RuntimeError):
            bf.Head(self.words, 0)
        self.devices.clear()
        with self.assertRaises(RuntimeError):
            bf.Head(self.words, 0)
        self.cl.Buffer.assert_not_called()

    def test_growing_workspace_shared_table_and_successful_calls_only(self):
        head = bf.Head(self.words, 0)
        self.assertEqual(head.info["kernel_sha256"], sha256(bf.SOURCE.encode("ascii")).hexdigest())
        self.assertEqual(head.capacity, 1)
        ids = np.array([[0, 7, 127, 2, 0]], "i8")[:, ::2]
        x = np.arange(6 * bf.WIDTH, dtype="f4").reshape(1, 3, -1)[:, :, ::2]
        saved = ids.tobytes(), x.tobytes(), self.words.tobytes()
        self.assertEqual(head.lookup(ids).tobytes(), self.matrix.T[ids].tobytes())
        allocations = self.cl.Buffer.call_count
        result = head.project(x)
        np.testing.assert_array_equal(result, x @ self.matrix)
        head.lookup(ids[:, :1])
        self.assertEqual(head.capacity, 3)
        self.assertEqual(self.cl.Buffer.call_count, allocations)
        self.assertIs(self.program.lookup.call_args.args[3], head.table)
        self.assertIs(self.program.project.call_args.args[3], head.table)
        self.assertEqual(saved, (ids.tobytes(), x.tobytes(), self.words.tobytes()))
        self.assertEqual(head.calls, {"lookup": 2, "project": 1})
        with self.assertRaises(ValueError):
            head.lookup(np.array([[-1]], "i8"))
        self.program.project.side_effect = RuntimeError("failed kernel")
        with self.assertRaisesRegex(RuntimeError, "failed kernel"):
            head.project(x)
        self.assertEqual(head.calls, {"lookup": 2, "project": 1})

    def test_shared_step_preserves_feed_and_switches_only_head_ports(self):
        session, binding = Mock(), Mock()
        head = bf.Head(self.words, 0)
        ids = np.array([[0, 5]], "i8")
        ids.flags.writeable = False
        feed = {"input_ids": ids, "position_ids": np.array([[0, 1]], "i8")}
        cache = [object() for _ in smol.STATE]
        hidden = self.matrix.T[[[2, 3]]].copy()
        binding.get_outputs.return_value = [Mock(numpy=Mock(return_value=hidden))]
        scores = smol._shared_step(session, feed, cache, head=head, binding=binding)
        session.run_with_iobinding.assert_called_once_with(binding)
        binding.bind_output.assert_called_once_with("hidden", "cpu")
        bound = dict(c.args for c in binding.bind_cpu_input.call_args_list)
        self.assertEqual(set(bound), {"position_ids", "inputs_embeds"})
        self.assertEqual(bound["inputs_embeds"].tobytes(), self.matrix.T[ids].tobytes())
        np.testing.assert_array_equal(scores, hidden @ self.matrix)
        self.assertEqual(set(feed), {"position_ids", "input_ids"})
        self.assertIs(feed["input_ids"], ids)
        self.assertEqual(ids.tolist(), [[0, 5]])
        self.assertEqual(head.calls, {"lookup": 1, "project": 1})

        plain = session.io_binding.return_value
        plain.get_outputs.return_value = [Mock(numpy=Mock(return_value=scores))]
        self.assertIs(smol._shared_step(session, feed, cache), scores)
        plain.bind_output.assert_called_once_with("logits", "cpu")
        self.assertEqual(set(dict(c.args for c in plain.bind_cpu_input.call_args_list)), set(feed))

    def test_generate_uses_projected_scores_and_reuses_kv(self):
        head = bf.Head(self.words, 0)
        session, capture, caches = Mock(), [], []
        with self.assertRaises(ValueError):
            smol._generate(session, 3, 3, head=head)
        with self.assertRaises(ValueError):
            smol._generate(session, 3, 3, head=head, shared_device=0, full_prefix=True)
        self.assertEqual(head.calls, {"lookup": 0, "project": 0})

        def run(binding):
            feed = dict(c.args for c in binding.bind_cpu_input.call_args_list)
            pos = len(caches)
            self.assertEqual(feed["position_ids"].tolist(), [[pos]])
            self.assertEqual(feed["attention_mask"].tolist(), [[1] * (pos+1) + [0] * (2-pos)])
            self.assertEqual(feed["inputs_embeds"].argmax(), 3 + pos)
            self.assertNotIn("input_ids", feed)
            binding.bind_output.assert_called_once_with("hidden", "cpu")
            hidden = np.roll(feed["inputs_embeds"], 1, axis=-1)
            binding.get_outputs.return_value = [Mock(numpy=Mock(return_value=hidden))]
            past = [c.args[1] for c in binding.bind_ortvalue_input.call_args_list]
            self.assertEqual(past, [c.args[1] for c in binding.bind_ortvalue_output.call_args_list])
            caches.append(past)

        session.io_binding.side_effect = [Mock() for _ in range(3)]
        session.run_with_iobinding.side_effect = run
        with patch.object(smol.ort.OrtValue, "ortvalue_from_numpy", side_effect=[object(), object()]):
            report = smol._generate(session, 3, 3, head=head, shared_device=0, capture=capture)
        self.assertEqual(caches[0], caches[1])
        self.assertEqual(caches[1], caches[2])
        self.assertEqual(head.calls, {"lookup": 3, "project": 3})
        self.assertEqual(report["tokens"], [4, 5, 6])
        expected = np.eye(bf.VOCAB, dtype="f4")[4:7]
        np.testing.assert_array_equal(capture, expected)
        self.assertEqual(report["logits_sha256"], [sha256(row.tobytes()).hexdigest() for row in expected])

    def test_nonfinite_hidden_rejected_before_projection(self):
        head = bf.Head(self.words, 0)
        session = Mock()
        bad = np.full((1, 1, bf.WIDTH), np.nan, "f4")
        session.io_binding.return_value.get_outputs.return_value = [Mock(numpy=Mock(return_value=bad))]
        with patch.object(smol.ort.OrtValue, "ortvalue_from_numpy", return_value=object()):
            with self.assertRaisesRegex(ValueError, "hidden"):
                smol._generate(session, 3, 1, head=head, shared_device=0)
        self.assertEqual(head.calls, {"lookup": 1, "project": 0})
        self.program.project.assert_not_called()


if __name__ == "__main__":
    unittest.main()
