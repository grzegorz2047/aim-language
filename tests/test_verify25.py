"""Kontrola kolejności zdarzeń w verify bez GGUF, DLL ani inferencji."""

from contextlib import redirect_stdout
from io import StringIO
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools.qwen4 import bench_experts, verify


class SampleRoute(unittest.TestCase):
    def setUp(self):
        names = [f"blk.{layer}.ffn_{role}_exps.weight"
                 for layer in range(40) for role in ("gate", "up", "down")]
        self.tensors = {k: SimpleNamespace(typ=12, size=589824 * 256) for k in names}
        routes = [[(k, list(range(i, i + 8)), 589824) for k in names] for i in (0, 1)]
        self.recording = SimpleNamespace(routes=routes, digests={}, read_range=Mock())
        self.calls = [item for step in routes for item in step]
        self.stream = Mock(pending={}, digests={})
        self.stream.stats.return_value = {"calls": 240}

    def run_verify(self, *args):
        def execute(paths, tensors, hook=None, **options):
            if hook:
                for name, ids, stride in self.calls:
                    hook(dict(op="MUL_MAT_ID", source=name, indices=ids, stride=stride,
                              type_id=12, size=tensors[name].size))
            return [], [], {}

        with (patch.object(sys, "argv", ["verify.py", ".", *args]),
              patch.object(verify, "verify_files", return_value=self.tensors),
              patch.object(verify, "execute", execute),
              patch.object(verify, "ExpertStream") as stream_type,
              patch.object(bench_experts, "recorded_trace", return_value=self.recording) as record,
              redirect_stdout(StringIO()) as out):
            stream_type.return_value.__enter__.return_value = self.stream
            verify.main()
            return json.loads(out.getvalue()), record.call_count

    def test_exact_recording(self):
        result, calls = self.run_verify("--sample", "--mode", "direct")
        self.assertEqual(calls, 1)
        self.assertTrue(result["replay"]["recorded_route_verified"])
        self.assertEqual(self.stream.load.call_count, 240)

    def test_changed_projection_index_order_or_stride_stops_before_read(self):
        i = 120
        name, ids, stride = self.calls[i]
        for bad in ((name, ids[::-1], stride), (name, ids, stride + 1), self.calls[0]):
            with self.subTest(bad=bad):
                self.stream.reset_mock()
                self.calls[i] = bad
                with self.assertRaisesRegex(ValueError, "trasą"):
                    self.run_verify("--sample", "--mode", "direct")
                self.assertEqual(self.stream.load.call_count, i)

    def test_swapped_missing_and_extra_calls(self):
        original = self.calls
        swapped = original.copy()
        swapped[1], swapped[2] = swapped[2], swapped[1]
        for changed in (swapped, original[:-1], [*original, original[0]]):
            self.calls = changed
            with self.subTest(size=len(changed)), self.assertRaisesRegex(ValueError, "tras"):
                self.run_verify("--sample", "--mode", "direct")

    def test_unrecorded_modes_do_not_load_or_claim_sample_route(self):
        self.calls.reverse()
        for args in (("--mode", "direct"), ("--mode", "zstd", "--sample", "--cache", ".")):
            with self.subTest(args=args):
                result, calls = self.run_verify(*args)
                self.assertEqual(calls, 0)
                self.assertNotIn("recorded_route_verified", result["replay"])


if __name__ == "__main__":
    unittest.main()
