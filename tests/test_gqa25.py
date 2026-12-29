"""Synthetic GroupQueryAttention checks on CPU and mocked DirectML profiles."""

from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import onnx

from tools.qwen4 import probe_gqa as p


class GQATests(unittest.TestCase):
    def test_write_failure_returns_two(self):
        data = dict(complete=True, all_exact_cpu_and_kv=True)
        with TemporaryDirectory() as tmp, patch.object(p, "probe", return_value=data), \
                patch.object(p, "write_report", side_effect=ValueError("invalid JSON")), \
                redirect_stderr(StringIO()) as errors:
            self.assertEqual(p.main(["--output", str(Path(tmp) / "gqa.json")]), 2)
            self.assertIn("invalid JSON", errors.getvalue())

    def test_graph_profiles_and_cpu_reference_for_all_cache_and_length_shapes(self):
        for rank in (2, 1):
            for cache in ("empty", "prefix", "omitted", "shared"):
                with self.subTest(rank=rank, cache=cache):
                    blob = p.graph(rank, cache != "omitted")
                    model = onnx.ModelProto.FromString(blob)
                    node, = model.graph.node
                    self.assertEqual((node.domain, node.op_type), ("com.microsoft", "GroupQueryAttention"))
                    self.assertEqual(list(node.input[3:5]), ["", ""] if cache == "omitted"
                                     else ["past_key", "past_value"])
                    self.assertEqual(len(model.graph.input[-2].type.tensor_type.shape.dim), rank)
                    session = p._cpu(blob)
                    for varying in (False, True):
                        runs = p.sequence(session, rank, cache, varying, 10)
                        self.assertEqual(len(runs), 10)
                        self.assertEqual(runs[0][0], int(cache == "prefix"))
                        for pos, (y, k, v), (mean, keys, values) in runs:
                            self.assertEqual(k.shape, (1, 3, pos + 1, 64))
                            self.assertTrue(np.isfinite(y).all())
                            np.testing.assert_array_equal(k.view("u4"), keys.view("u4"))
                            for head in range(3):
                                expected = -(head + 1 + 4 * pos + 63 / 64) if varying else 0
                                self.assertEqual(k[0, head, pos, 63], expected)
                            np.testing.assert_array_equal(v.view("u4"), values.view("u4"))
                            # The ninth query head shares the third KV head.
                            self.assertEqual(mean[0, -1, -64], 3 * (pos + 1) if varying else 3)
                            self.assertEqual(v[0, 2, pos, 0], 3 * (2 * pos + 1) if varying else 3)
                            if pos + 1 in (1, 2, 4, 8):
                                np.testing.assert_array_equal(y[0, -1].view("u4"), mean[0, -1].view("u4"))
                        self.assertTrue(p.compare(runs, runs)["exact_cpu_and_kv"])

    def test_missing_shared_key_write_detected_even_if_output_and_cpu_bits_agree(self):
        runs = p.sequence(p._cpu(p.graph(2, True)), 2, "shared", True, 9)
        runs[5][1][1][0, 2, 5, :] = 0
        report = p.compare(runs, runs)
        self.assertFalse(report["exact_cpu_and_kv"])
        self.assertEqual(report["first_difference"], 5)
        row = report["results"][5]
        self.assertEqual(row["key"]["different_math"], 64)
        self.assertEqual(row["key"]["different_cpu"], 0)
        self.assertEqual(row["output"]["different_cpu"], 0)

    def test_nonfinite_kv_late_zero_and_last_head_bit_change_are_visible(self):
        ref = p.sequence(p._cpu(p.graph(2, True)), 2, "empty", True, 9)
        actual = deepcopy(ref)
        actual[4][1][1][0, 1, 0, 7] = np.nan
        actual[5][1][0][0, 0, -64:] = 0
        actual[8][1][0].view("u4")[0, 0, -1] ^= 1
        report = p.compare(ref, actual)
        json.dumps(report, allow_nan=False)
        self.assertFalse(report["exact_cpu_and_kv"])
        self.assertEqual(report["first_difference"], 4)
        self.assertEqual(report["results"][4]["key"]["nan"], 1)
        head = report["results"][5]["last_query_head"]
        self.assertEqual((head["first_lane"], head["mean"], head["different_cpu"]), (0, 18, 64))
        self.assertEqual(report["results"][8]["last_query_head"]["different_cpu"], 1)

    def test_shared_binds_same_objects_for_both_roles_across_steps(self):
        session = p._cpu(p.graph(2, True))
        original = p._bound
        identities = []

        def watch(s, state, feed, n):
            self.assertEqual(int(feed["total_sequence_length"]), 16)
            self.assertEqual(feed["seqlens_k"].tolist(), [[n - 1]])
            identities.append(tuple(v.data_ptr() for v in state.values()))
            return original(s, state, feed, n)

        with patch.object(p, "_bound", watch):
            runs = p.sequence(session, 2, "shared", True, 9)
        self.assertEqual(len(set(identities)), 1)
        self.assertNotEqual(*identities[0])
        self.assertTrue(p.compare(runs, runs)["exact_cpu_and_kv"])

    def test_profile_requires_one_real_dml_attention_per_step(self):
        def run(start):
            return dict(cat="Session", name="model_run", ts=start, dur=10)

        def node(start, provider=p.gpu.PROVIDER, op="GroupQueryAttention"):
            return dict(cat="Node", name=op + "_kernel_time", ts=start, dur=1,
                        args=dict(provider=provider, op_name=op))

        first = [run(10), node(11), run(30), node(31, "CPUExecutionProvider", "MemcpyFromHost")]
        self.assertEqual(p.placement(first + [node(32)], 2)["dml_gqa"], 2)
        for more in ([], [node(12)], [node(32, "CPUExecutionProvider")], [node(32, op="MatMul")],
                     [node(32), node(33)], [node(32, op="DmlFusedNode_0")]):
            with self.assertRaises(RuntimeError):
                p.placement(first + more, 2)

    def test_failed_execution_closes_profile_with_switches_applied(self):
        with TemporaryDirectory() as directory:
            for no_meta in (True, False):
                session = Mock()
                session.run.side_effect = ValueError("execution")
                with patch.object(p.dml, "_session", return_value=session) as create, \
                        self.assertRaisesRegex(ValueError, "execution"):
                    p._profile(b"graph", (2, "empty", False, 9), 3, no_meta, directory)
                self.assertEqual(create.call_args.args[:4], (b"graph", 3, str(no_meta).lower(), True))
                session.end_profiling.assert_called_once_with()

    def test_probe_retains_failed_case_and_continues_all_other_controls(self):
        def profile(blob, args, device, no_meta, directory):
            if args == (2, "empty", False, 9) and not no_meta:
                raise RuntimeError("unsupported")
            return p.sequence(p._cpu(blob), *args), {"dml_gqa": 9}

        with patch.object(p.dml, "metacommand_control", return_value={"recognized": True}), \
                patch.object(p, "_profile", profile):
            report = p.probe(0, 9, None)
        self.assertFalse(report["complete"])
        self.assertFalse(report["optimization_accepted"])
        self.assertFalse(report["all_exact_cpu_and_kv"])
        self.assertEqual(len(report["cases"]), 32)
        self.assertEqual(report["cases"][0]["error"]["message"], "unsupported")
        self.assertTrue(all(c["exact_cpu_and_kv"] for c in report["cases"][1:]))
