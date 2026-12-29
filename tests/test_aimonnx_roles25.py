"""Synthetic ONNX graphs only. No runtime, model downloads or external files."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from onnx import helper, TensorProto as T

from tools.qwen4 import aimonnx_roles as roles


def op(kind, inputs, output, **attrs):
    return helper.make_node(kind, inputs.split(), [output], name="misleading_label", **attrs)


def mlp():
    return [op("MatMul", "x a", "g"), op("Sigmoid", "g", "s"),
            op("MatMul", "y a", "other"), op("MatMul", "x b", "u"),
            op("Mul", "s g", "activation"), op("Identity", "other", "skip"),
            op("Mul", "u activation", "mid"), op("MatMul", "mid c", "result")]


class RoleTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.dir / "graph.onnx"

    def scan(self, nodes, **weights):
        inputs = {v for n in nodes for v in n.input if v}
        outputs = {v for n in nodes for v in n.output if v}
        graph = helper.make_graph(nodes, "synthetic",
                                  [helper.make_tensor_value_info(k, T.FLOAT, None)
                                   for k in sorted(inputs - outputs - weights.keys())],
                                  [helper.make_tensor_value_info(k, T.FLOAT, None)
                                   for k in sorted(outputs - inputs)])
        for key, shape in weights.items():
            t = graph.initializer.add(name=key, data_type=T.FLOAT, dims=shape, data_location=T.EXTERNAL)
            t.external_data.add(key="location", value="never-created.bin")
        self.path.write_bytes(helper.make_model(graph).SerializeToString())
        return roles.analyse(self.path)

    def test_stateful_delta_path_follows_data_port_and_ignores_state(self):
        for transposed in (False, True):
            ms = "com.microsoft"
            conv = helper.make_node("CausalConvWithState", ["x", "w", "", "old"], ["c", "next"], domain=ms)
            layout = [op("Transpose", "c", "t")] if transposed else []
            delta = helper.make_node("GatedDeltaNet", ["t" if transposed else "c", "", "", "", "a", "b", "s"],
                                     ["d", "ds"], domain=ms)
            nodes = [conv, *layout, delta, op("Reshape", "d size", "r"), op("GatedRMSNorm", "r w gate", "z", domain=ms)]
            self.assertEqual(self.scan(nodes)["counts"], {"stateful_delta_path": 1})
            nodes[-2].input[0] = "ds"
            self.assertEqual(self.scan(nodes)["counts"], {})
            nodes[-2].input[0] = "d"
            nodes[1].input[0] = "next"
            self.assertEqual(self.scan(nodes)["counts"], {})

    def test_expert_path_requires_exact_domain_ports_and_gate(self):
        for kind in ("QMoE", "MoEPacked"):
            ms = "com.microsoft"
            nodes = [op(kind, "x route w", "e", domain=ms), op("MatMulNBits", "y q s", "p", domain=ms),
                     op("GatedAdd", "e p g", "out", domain=ms)]
            self.assertEqual(self.scan(nodes)["counts"], {"gated_expert_path": 1})
            for args in (["p", "e", "g"], ["e", "p", ""], ["e", "q", "g"]):
                nodes[2].input[:] = args
                self.assertEqual(self.scan(nodes)["counts"], {})
            nodes[2].input[:] = ["e", "p", "g"]
            nodes[0].domain = "vendor"
            self.assertEqual(self.scan(nodes)["counts"], {})

    def test_interleaved_swiglu_identical_after_renaming_all_edges(self):
        nodes = mlp()
        weights = dict(a=[4, 9], b=[4, 9], c=[9, 4])
        report = self.scan(nodes, **weights)
        self.assertEqual(report["counts"], {"silu": 1, "gated_mlp": 1})
        self.assertEqual(report["findings"][1]["bindings"],
                         dict(gate=0, up=3, sigmoid=1, silu=4, product=6, down=7))
        self.assertEqual([n["index"] for n in report["findings"][1]["nodes"]], [0, 1, 3, 4, 6, 7])
        names = {v: f"value_{i}" for i, v in enumerate(sorted({x for n in nodes for x in [*n.input, *n.output]}))}
        for node in nodes:
            node.name = "q_proj.k_proj.v_proj.rms_norm"
            for edges in (node.input, node.output):
                edges[:] = [names[x] for x in edges]
        self.assertEqual(report, self.scan(nodes, **{names[k]: s for k, s in weights.items()}))

    def test_wrong_edges_custom_operators_and_missing_down_are_not_function_matches(self):
        weights = dict(a=[4, 9], b=[4, 9], c=[9, 4])
        nodes = mlp()
        nodes[4].input[1] = "u"
        self.assertEqual(self.scan(nodes, **weights)["counts"], {})
        nodes = mlp()
        nodes[1].domain = "unknown"
        self.assertEqual(self.scan(nodes, **weights)["counts"], {})
        nodes = mlp()
        nodes[3].input[0] = "y"
        for graph in (nodes, mlp()[:-1]):
            self.assertEqual(self.scan(graph, **weights)["counts"], {"silu": 1})
        self.assertEqual(self.scan(mlp(), **{**weights, "c": [9, 7]})["counts"], {"silu": 1})

    def test_ort_quantized_dimensions_do_not_require_the_weight_data(self):
        nodes = mlp()
        for i, dims in ((0, (4, 9)), (3, (4, 9)), (7, (9, 4))):
            node = nodes[i]
            nodes[i] = op("MatMulNBits", " ".join(node.input)+" scales", node.output[0],
                          domain="com.microsoft", K=dims[0], N=dims[1], bits=4, block_size=16)
        result = self.scan(nodes, a=[9, 1, 8], b=[9, 1, 8], c=[4, 1, 8], scales=[9])
        self.assertEqual(result["counts"], {"silu": 1, "gated_mlp": 1})

    def test_gemm_requires_an_active_projection_without_a_dynamic_residual(self):
        weights = dict(a=[4, 9], b=[4, 9], c=[9, 4], bias=[9])
        for extra, attrs, active in (
                ("bias", {}, True), ("bias", dict(alpha=-.5), True), ("skip_input", dict(beta=0.), True),
                ("skip_input", {}, False), ("bias", dict(alpha=0.), False), ("bias", dict(alpha=-0.), False),
                ("bias", dict(alpha=float("nan")), False), ("bias", dict(alpha=float("inf")), False),
                ("bias", dict(beta=float("inf")), False), ("bias", dict(transB=2), False)):
            nodes = mlp()
            nodes[0] = op("Gemm", "x a "+extra, "g", **attrs)
            with self.subTest(extra=extra, attrs=attrs):
                counts = self.scan(nodes, **weights)["counts"]
                self.assertEqual(counts, {"silu": 1, "gated_mlp": 1} if active else {"silu": 1})

    def test_ignore_unrelated_tensor_attributes_before_reading_payloads(self):
        marker = b"do-not-read-embedded-weights"
        tensor = helper.make_tensor("payload", T.UINT8, [len(marker)], marker, raw=True)
        vendor = op("Gather", "w ids", "v", domain="vendor", axis=tensor)
        overloaded = op("Gather", "w ids", "o", axis=tensor)
        overloaded.overload = "different"
        standard = op("Gather", "w ids", "x", axis=0, unused=tensor)
        project = op("Gemm", "x w", "out", transB=1)
        metadata = roles._metadata

        def guarded_read(f, p, q):
            part = metadata(f, p, q)
            self.assertNotIn(marker, part)
            return part

        with patch.object(roles, "_metadata", guarded_read):
            result = self.scan([vendor, overloaded, standard, project], w=[12, 4])
            self.assertEqual(result["counts"], {"tied_embedding_projection": 1})
            self.assertEqual(result["findings"][0]["bindings"], dict(gather=2, projection=3))
            with self.assertRaisesRegex(ValueError, "attribute"):
                self.scan([op("Gemm", "x w", "out", alpha=tensor)], w=[4, 12])
        project.attribute.add().CopyFrom(helper.make_attribute("transB", 0))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.scan([standard, project], w=[12, 4])

    def test_qkv_by_attention_ports_with_rotary_and_interleaving(self):
        nodes = [op("MatMul", "x b", "k"), op("MatMul", "x c", "v"),
                 op("RotaryEmbedding", "k p cos sin", "kr", domain="com.microsoft"),
                 op("MatMul", "x a", "q"), op("RotaryEmbedding", "q p cos sin", "qr", domain="com.microsoft"),
                 op("GroupQueryAttention", "qr kr v", "out", domain="com.microsoft")]
        weights = dict(a=[8, 8], b=[8, 4], c=[8, 4])
        result = self.scan(nodes, **weights)
        self.assertEqual(result["counts"], {"qkv": 1})
        self.assertEqual(result["findings"][0]["bindings"],
                         dict(q=3, k=0, v=1, q_rotary=4, k_rotary=2, attention=5))
        self.assertFalse(self.scan(nodes[:-1], **weights)["findings"])
        nodes[-1].input[2] = "k"
        self.assertFalse(self.scan(nodes, **weights)["findings"])
        nodes[-1].input[2] = "v"
        nodes[1].input[0] = "y"
        self.assertFalse(self.scan(nodes, **weights)["findings"])
        nodes[1].input[0] = "x"
        nodes[-1].domain = "vendor"
        self.assertFalse(self.scan(nodes, **weights)["findings"])

    def test_fused_and_decomposed_rms_with_unknown_epsilon(self):
        nodes = [op("SimplifiedLayerNormalization", "x scale", "first"),
                 op("SkipSimplifiedLayerNormalization", "first x scale", "second", domain="com.microsoft"),
                 op("Mul", "x x", "sq"), op("ReduceMean", "sq", "avg", axes=[-1]),
                 op("Add", "epsilon avg", "positive"), op("Sqrt", "positive", "root"),
                 op("Div", "x root", "normalized"), op("Mul", "scale normalized", "out")]
        result = self.scan(nodes, scale=[4], epsilon=[])
        self.assertEqual(result["counts"], {"rms_norm": 3})
        self.assertEqual([f["status"] for f in result["findings"]], ["pattern", "pattern", "hypothesis"])
        nodes[2].input[1] = "other"
        self.assertEqual(self.scan(nodes, scale=[4], epsilon=[])["counts"], {"rms_norm": 2})
        nodes[2].input[1] = "x"
        nodes[3] = op("ReduceMean", "sq", "avg", axes=[0])
        self.assertEqual(self.scan(nodes, scale=[4], epsilon=[])["counts"], {"rms_norm": 2})

    def test_tied_table_both_layouts_and_unrelated_lookalikes(self):
        original = [op("Gather", "w ids", "lookup"), op("Transpose", "w", "head", perm=[1, 0]),
                    op("MatMul", "lookup head", "out")]
        mapped = [op("Gather", "w ids", "columns", axis=1),
                  op("Transpose", "columns", "lookup", perm=[1, 2, 0]),
                  op("MatMul", "lookup w", "out")]
        for graph, shape in ((original, [12, 4]), (mapped, [4, 12])):
            report = self.scan(graph, w=shape)
            self.assertEqual(report["counts"], {"tied_embedding_projection": 1})
            self.assertEqual(report["findings"][0]["status"], "hypothesis")
            self.assertEqual(len(report["findings"][0]["nodes"]), 3)
        mapped[1] = op("Transpose", "columns", "lookup", perm=[2, 1, 0])
        self.assertFalse(self.scan(mapped, w=[4, 12])["findings"])
        original[1].input[0] = "different"
        self.assertFalse(self.scan(original, w=[12, 4], different=[12, 4])["findings"])
        original[1] = op("Transpose", "w", "head", perm=[0, 1])
        self.assertFalse(self.scan(original, w=[4, 4])["findings"])

    def test_shared_table_requires_a_path_to_the_projection_data_input(self):
        rows = [op("Gather", "w ids", "unused"), op("Gather", "w ids2", "x"),
                op("Add", "skip x", "h"), op("Gemm", "h w", "out", transB=1)]
        result = self.scan(rows, w=[12, 4])
        self.assertEqual(result["counts"], {"tied_embedding_projection": 1})
        self.assertEqual(result["findings"][0]["bindings"], dict(gather=1, projection=3))
        rows[3].input[0] = "unrelated"
        self.assertFalse(self.scan(rows, w=[12, 4])["findings"])
        rows[3] = op("Gemm", "h w", "out", transB=1, alpha=0.)
        self.assertFalse(self.scan(rows, w=[12, 4])["findings"])

        columns = [op("Gather", "w ids", "col", axis=1),
                   op("Transpose", "col", "unused", perm=[1, 2, 0]),
                   op("Transpose", "col", "used", perm=[1, 2, 0]),
                   op("Identity", "used", "h"), op("MatMul", "h w", "out")]
        result = self.scan(columns, w=[4, 12])
        self.assertEqual(result["counts"], {"tied_embedding_projection": 1})
        self.assertEqual(result["findings"][0]["bindings"], dict(gather=0, reorder=2, projection=4))
        columns[3].input[0] = "col"
        self.assertFalse(self.scan(columns, w=[4, 12])["findings"])

    def test_many_uses_have_linear_endpoint_output_across_mask_chunks(self):
        nodes = []
        prior = "x"
        n = 1200
        for i in range(n):
            nodes.extend([op("Gather", f"w ids{i}", f"v{i}"),
                          op("Add", f"{prior} v{i}", f"h{i}"),
                          op("Gemm", f"h{i} w", f"p{i}", transB=1)])
            prior = f"h{i}"
        report = self.scan(nodes, w=[12, 4])
        self.assertEqual(report["node_count"], 3600)
        self.assertEqual(report["counts"], {"tied_embedding_projection": 720600})
        self.assertFalse(report["findings"])
        group, = report["grouped"]
        self.assertEqual(group["matches"], 720600)
        self.assertEqual([x["matches"] for x in group["lookups"]], list(range(n, 0, -1)))
        self.assertEqual([x["matches"] for x in group["projections"]], list(range(1, n+1)))
        self.assertLess(len(json.dumps(report, indent=2)), 1 << 20)

    def test_pair_limit_is_per_table_and_counts_reachability_not_path_multiplicity(self):
        nodes = [op("Gather", "w ids", "v"), op("Add", "v v", "h"),
                 op("Gather", "w unused", "disconnected"),
                 op("Gather", "u ids", "v2"), op("Add", "h v2", "both"),
                 op("Gemm", "both u", "other", transB=1)]
        for i in range(roles._PAIR_LIMIT):
            nodes.append(op("Gemm", "both w", f"p{i}", transB=1))
        at_limit = self.scan(nodes, w=[12, 4], u=[12, 4])
        self.assertEqual(len(at_limit["findings"]), roles._PAIR_LIMIT+1)
        self.assertEqual(at_limit["grouped"], [])
        nodes.append(op("Gemm", "both w", "one_more", transB=1))
        with patch.object(roles, "_MASK_BITS", 3):
            report = self.scan(nodes, w=[12, 4], u=[12, 4])
        group, = report["grouped"]
        self.assertEqual(group["lookups"], [dict(bindings=dict(gather=0), matches=roles._PAIR_LIMIT+1)])
        self.assertTrue(all(end["matches"] == 1 for end in group["projections"]))
        self.assertEqual(report["counts"]["tied_embedding_projection"], roles._PAIR_LIMIT+2)
        finding, = report["findings"]
        self.assertEqual(finding["bindings"], dict(gather=3, projection=5))

    def test_ambiguous_producer_rejected_and_cli_writes_only_a_new_report(self):
        with self.assertRaises(ValueError):
            self.scan([op("Identity", "x", "z"), op("Identity", "other", "z")])
        expected = self.scan(mlp(), a=[4, 9], b=[4, 9], c=[9, 4])
        original = self.path.read_bytes()
        target = self.dir / "roles.json"
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            args = [str(self.path), "--output", str(target)]
            self.assertEqual(roles.main(args), 0)
            self.assertEqual(roles.main(args), 2)
        self.assertEqual(json.loads(target.read_bytes()), expected)
        self.assertTrue(expected["diagnostic_only"])
        self.assertFalse(expected["optimization_accepted"])
        self.assertEqual(self.path.read_bytes(), original)
        self.assertFalse((self.dir / "never-created.bin").exists())
