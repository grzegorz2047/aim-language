"""Synthetic scope and metadata checks, without executing any ONNX graph."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from onnx import helper as h, TensorProto as T, ValueInfoProto as V

from tools.qwen4 import aimonnx_captures as captures
from tools.qwen4.dense_hf import _snapshot


def graph(nodes=(), inputs=(), outputs=(), weights=()):
    return h.make_graph(nodes, "demo", [V(name=n) for n in inputs], [V(name=n) for n in outputs], weights)


class Captures(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "demo.onnx"

    def save(self, main):
        self.path.write_bytes(h.make_model(main).SerializeToString())
        return _snapshot(self.path.stat())

    def count(self, main):
        return captures.capture_counts(self.path, self.save(main))

    def test_nested_if_counts_repeated_inputs_and_direct_returns(self):
        inner = graph([h.make_node("Add", ["z", "z"], ["sum"]),
                       h.make_node("Clip", ["sum", "", "limit"], ["tmp"]),
                       h.make_node("Add", ["tmp", "local"], ["out"])], outputs=["out"])
        outer = graph([h.make_node("Identity", ["z"], ["local"]),
                       h.make_node("If", ["nested_cond"], ["selected"], then_branch=inner,
                                   else_branch=graph(outputs=["z"]))], outputs=["selected"])
        sibling = graph([h.make_node("Identity", ["local"], ["other"])], outputs=["other"])
        main = graph([h.make_node("Relu", ["x"], ["z"]),
                      h.make_node("If", ["cond"], ["y"], then_branch=outer, else_branch=sibling)],
                     ["x", "cond", "nested_cond", "limit", "local"], ["y", "z"])
        self.assertEqual(self.count(main), {1: Counter(z=4, nested_cond=1, limit=1, local=1)})

    def test_loop_and_scan_formals_and_local_initializers_hide_outer_names(self):
        body = graph([h.make_node("Constant", [], ["tmp"], value=T(data_type=T.INT32, int32_data=[1])),
                      h.make_node("Sum", ["carry", "dense", "sparse", "tmp", "z"], ["out"])],
                     ["i", "ok", "carry"], ["ok", "out"], [T(name="dense")])
        body.sparse_initializer.add().values.name = "sparse"
        scan = graph([h.make_node("Add", ["carry", "z"], ["next"])], ["carry"], ["next"])
        main = graph([h.make_node("Loop", ["n", "ok", "carry"], ["y"], body=body),
                      h.make_node("Scan", ["carry"], ["w"], body=scan, num_scan_inputs=1)],
                     ["n", "i", "ok", "carry", "dense", "sparse", "tmp", "z"])
        self.assertEqual(self.count(main), {0: Counter(z=1), 1: Counter(z=1)})

    def test_graph_lists_unknown_ids_and_empty_owners(self):
        graphs = [graph(outputs=["a", "missing"]), graph(inputs=["a"], outputs=["a"]),
                  graph([h.make_node("Constant", [], ["missing"])], outputs=["missing"])]
        main = graph([h.make_node("Regions", [], ["self"], domain="test", branches=graphs),
                      h.make_node("Identity", ["a"], ["later"]),
                      h.make_node("Regions", [], ["none"], domain="test", branches=graphs[1:])], ["a"])
        self.assertEqual(self.count(main), {0: Counter(a=1)})

    def test_rejects_direct_and_transitive_self_and_forward_references(self):
        for value in ("self", "later", "nested", "after_nested"):
            for direct in (True, False):
                inner = graph(outputs=[value]) if direct else graph(
                    [h.make_node("Identity", [value], ["tmp"])], outputs=["tmp"])
                child = graph([h.make_node("If", ["cond"], ["nested"], then_branch=inner),
                               h.make_node("Identity", ["x"], ["after_nested"])], outputs=["nested"])
                main = graph([h.make_node("If", ["cond"], ["self"], then_branch=child),
                              h.make_node("Identity", ["x"], ["later"])], ["x", "cond"])
                with self.subTest(value=value, direct=direct), self.assertRaisesRegex(ValueError, "own or a later"):
                    self.count(main)

    def test_visible_outer_weight_before_shadowing_agrees_with_sharing(self):
        from tools.qwen4.aimonnx_sharing import metadata_only

        child = graph([h.make_node("If", ["cond"], ["nested"], then_branch=graph(outputs=["W"]),
                                   else_branch=graph(inputs=["W"], outputs=["W"])),
                       h.make_node("Constant", [], ["W"], value=h.make_tensor("", T.FLOAT, [1], [1.])),
                       h.make_node("Add", ["W", "W"], ["out"])], outputs=["out"])
        other = graph([h.make_node("Add", ["W", "W"], ["out"])], outputs=["out"])
        main = graph([h.make_node("If", ["cond"], ["y"], then_branch=child, else_branch=other)],
                     ["cond"], ["y"], [h.make_tensor("W", T.FLOAT, [1], [2.])])
        counts = self.count(main)
        self.assertEqual(counts, {0: Counter(W=3, cond=1)})
        usage, = metadata_only(self.path)["reuse"]
        self.assertEqual(usage["name"], "W")
        self.assertEqual(counts[0]["W"], len(usage["consumers"]) + len(usage["subgraph_outputs"]))

    def test_does_not_read_external_locations_shapes_or_tensor_data(self):
        external = T(name="ext", data_type=T.FLOAT, data_location=T.EXTERNAL)
        external.external_data.add(key="location", value="absent.bin")
        payload = b"\x7f" * 32768
        inline = T(name="inline", raw_data=payload)
        child = graph([h.make_node("Constant", [], ["bias"], value=T(raw_data=payload)),
                       h.make_node("Sum", ["inline", "ext", "bias"], ["out"])], outputs=["out"])
        main = graph([h.make_node("If", ["cond"], ["y"], then_branch=child,
                                  else_branch=graph(outputs=["ext"]))], ["cond"], ["y"], [external, inline])
        with patch.object(captures, "_metadata", wraps=captures._metadata) as read:
            self.assertEqual(self.count(main), {0: Counter(inline=1, ext=2)})
        self.assertLessEqual(max(c.args[2] - c.args[1] for c in read.call_args_list), len("inline"))

    def test_large_constant_list_does_not_hide_graph_or_graphs_attributes(self):
        main = graph([h.make_node("Constant", [], ["x"], value_floats=[1.5] * 70000),
                      h.make_node("If", ["cond"], ["y"], then_branch=graph(outputs=["x"]),
                                  else_branch=graph(outputs=["x"])),
                      h.make_node("Regions", [], ["z"], domain="test",
                                  branches=[graph(outputs=["x"]), graph(outputs=["y"])])], ["cond"])
        with patch.object(captures, "_MAX_FIELDS", 128):
            self.assertEqual(self.count(main), {1: Counter(x=2), 2: Counter(x=1, y=1)})

    def test_limits_and_changed_source_fail_closed(self):
        main = graph([h.make_node("If", ["cond"], ["y"], then_branch=graph(outputs=["x"]))], ["x"])
        stamp = self.save(main)
        for limit in ("_MAX_FIELDS", "_MAX_DEPTH", "_MAX_NAME_BYTES"):
            with self.subTest(limit=limit), patch.object(captures, limit, 0), self.assertRaises(ValueError):
                captures.capture_counts(self.path, stamp)
        wrong = (*stamp[:-1], stamp[-1]+1)
        with self.assertRaisesRegex(ValueError, "changed before"):
            captures.capture_counts(self.path, wrong)
        with patch.object(captures, "_snapshot", side_effect=[stamp, wrong]):
            with self.assertRaisesRegex(ValueError, "changed during"):
                captures.capture_counts(self.path, stamp)

    def test_main_graph_uses_are_not_counted_and_duplicate_producer_is_rejected(self):
        main = graph([h.make_node("Add", ["x", "x"], ["z"])], ["x"], ["z"])
        self.assertEqual(self.count(main), {})
        main.node.append(h.make_node("Identity", ["x"], ["z"]))
        with self.assertRaisesRegex(ValueError, "Repeated ONNX producer"):
            self.count(main)
