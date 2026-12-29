"""Synthetic ORT host profiles for SmolLM2."""

import json
import unittest

from tools.qwen4.smol_dispatch import summarize


def run(ts):
    return dict(cat="Session", name="model_run", ts=ts, dur=900)


def node(ts, op, name, dur, provider="DmlExecutionProvider", **fields):
    return dict(cat="Node", ts=ts, dur=dur, name=name + "_kernel_time",
                args=dict(op_name=op, provider=provider, **fields))


class Dispatch(unittest.TestCase):
    def test_gathernd_and_flat_lookup_count_only_the_table_read(self):
        for op in ("GatherND", "Gather"):
            trace = [run(0), run(1000), node(1, op, "aim/lookup/read", 20),
                     node(1001, "Gather", "aim/lookup/normalize", 3),
                     node(1010, "GatherND", "unrelated", 4),
                     node(1020, op, "aim/lookup/read", 5)]
            group = summarize(trace, 2)["dml_groups"]["lookup"]
            self.assertEqual((group["first_us"], group["total_us"], group["calls"]), (20, 5, 1))
            self.assertEqual(group["examples"], ["aim/lookup/read"])

    def test_native_groups_sorted_steps_and_unrelated_cpu_gather(self):
        trace = []
        for i, duration in enumerate((250, 12, 4)):
            start = i * 1000
            trace.extend([
                run(start), dict(cat="Node", name="ignored_fence_before"),
                node(start+1, "Gather", "/model/embed_tokens/Gather", duration),
                node(start+300, "Gather", "/attn_mask_reformat/Gather", 1, "CPUExecutionProvider"),
                node(start+305, "MatMul", "/model/layers.0/up/MatMul", 3),
                node(start+315, "MatMul", "/model/layers.0/down/MatMul", 5),
                node(start+330, "Transpose", "native", 7, input_type_shape=[{"float": [49152, 576]}]),
                node(start+340, "MatMul", "/lm_head/MatMul", 11),
            ])
        result = summarize(trace[::-1], 3)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(result["later_steps"], 2)
        lookup = result["dml_groups"]["lookup"]
        self.assertEqual((lookup["first_calls"], lookup["first_us"]), (1, 250))
        self.assertEqual((lookup["calls"], lookup["total_us"]), (2, 16))
        self.assertEqual(lookup["us_per_step"], [12, 4])
        self.assertEqual(lookup["median_us_per_step"], 8)
        self.assertEqual(result["dml_groups"]["table_transpose"]["total_us"], 14)
        self.assertEqual(result["dml_groups"]["lookup_transpose"]["calls"], 0)
        self.assertEqual(result["dml_groups"]["head_matmul"]["total_us"], 22)
        self.assertEqual(result["dml_ops"]["MatMul"]["calls_per_step"], [3, 3])
        self.assertEqual(result["dml_ops"]["MatMul"]["total_us"], 38)
        self.assertEqual(result["cpu_ops"]["Gather"]["total_us"], 2)
        self.assertEqual(result["dml_total"]["us_per_step"], [38, 30])
        self.assertEqual(result["model_run"]["us_per_step"], [900, 900])

    def test_shared_half_casts_head_post_scale_and_ordinary_activation_cast(self):
        trace = [run(0), run(1000)]
        for start in (0, 1000):
            trace.extend([
                node(start+1, "Gather", "aim/model.embed_tokens.weight.columns", 1),
                node(start+5, "Transpose", "aim//model/embed_tokens/Gather_output_0", 2),
                node(start+8, "MatMul", "output", 3, output_type_shape=[{"float": [1, 1, 49152]}]),
            ])
        shared = summarize(trace, 2)["dml_groups"]
        self.assertEqual(shared["lookup"]["total_us"], 1)
        self.assertEqual(shared["lookup_transpose"]["total_us"], 2)
        self.assertEqual(shared["head_matmul"]["total_us"], 3)
        self.assertEqual(shared["table_transpose"]["calls"], 0)
        trace.extend([
            node(1020, "Cast", "aim/model.embed_tokens.weight.rows.cast", 4),
            node(1030, "Cast", "aim/model.embed_tokens.weight_transposed.cast", 5),
            node(1040, "Cast", "aim/model.layers.2.mlp.up_proj.MatMul.weight.cast", 6),
            node(1050, "Cast", "/model/layers.0/Cast", 7),
            node(1060, "Mul", "aim/logits", 8),
            node(1070, "Mul", "aim/model.embed_tokens.weight.rows", 9),
            node(1080, "Mul", "aim//model/layers.2/up/MatMul_output_0", 10),
        ])
        result = summarize(trace, 2)
        groups = result["dml_groups"]
        self.assertEqual(result["dml_ops"]["Cast"]["total_us"], 22)
        self.assertEqual([groups[k]["total_us"] for k in ("lookup_cast", "head_cast", "weight_cast",
                                                          "other", "head_scale", "lookup_scale",
                                                          "weight_scale")], [4, 5, 6, 7, 8, 9, 10])
        self.assertEqual(sum(g["total_us"] for g in groups.values()), result["dml_total"]["total_us"])

    def test_unknown_fusion_and_absent_dispatches_preserve_zero_samples(self):
        trace = [run(0), run(1000), run(2000), node(1, "MatMul", "body", 1),
                 node(1001, "DmlFusedNode_0", "/lm_head/MatMul", 10),
                 node(2001, "Gather", "anon", 2, input_type_shape=[{"float": [576, 49152]}]),
                 node(2010, "MatMul", "lm_head.MatMul", 0)]
        result = summarize(trace, 3)
        groups = result["dml_groups"]
        self.assertEqual(groups["head_matmul"]["calls_per_step"], [0, 1])
        self.assertEqual(groups["head_matmul"]["total_us"], 0)
        self.assertEqual(groups["lookup"]["median_us_per_step"], 1)
        self.assertEqual(groups["other"]["total_us"], 10)
        self.assertEqual(result["dml_ops"]["DmlFusedNode_0"]["calls"], 1)

    def test_reject_invalid_profile_windows_durations_and_providers(self):
        valid = [run(0), run(1000), node(1, "Cast", "a", 1), node(1001, "Cast", "b", 1)]
        for trace in (valid[:-1], [run(200), *valid[1:]], [*valid, run(3000)],
                      [*valid, node(890, "Cast", "crossing", 11)],
                      [*valid, node(960, "Cast", "outside", 0)],
                      [*valid, node(1020, "Cast", "bad", 10, "OtherProvider")],
                      [*valid, node(1020, "Cast", "bad", -1)],
                      [*valid, node(1020, "Cast", "bad", float("nan"))]):
            with self.assertRaises(ValueError):
                summarize(trace, 2)
        with self.assertRaises(ValueError):
            summarize([valid[0], valid[2]], 1)
