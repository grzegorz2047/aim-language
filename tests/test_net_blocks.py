"""Raport powtarzanych bloków w net multi: tylko opis, kod i dane bez zmian."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from onnx import ModelProto, TensorProto as T, helper, numpy_helper

from aim_lang.net.blocks import find_blocks, summary
from aim_lang.net.cli import command
from aim_lang.net.multi import translate_multi
from tests.test_net_multi25 import graph, port


def layered(sets=(0, 1, 2), scales=None):
    """Warstwy z drogą resztkową; sets[k] wybiera zestaw wag warstwy k."""
    rng = np.random.default_rng(0)
    nodes, weights, made = [], {}, set()
    x = "x"
    for k, s in enumerate(sets):
        if s not in made:
            made.add(s)
            for name, shape in ((f"w{s}", (4, 8)), (f"v{s}", (8, 4))):
                weights[name] = numpy_helper.from_array(rng.standard_normal(shape).astype("f"), name)
        h = f"h{k}"
        nodes += [helper.make_node("MatMul", [x, f"w{s}"], [f"{h}.a"], name=f"/layers.{k}/up"),
                  helper.make_node("Relu", [f"{h}.a"], [f"{h}.b"], name=f"/layers.{k}/act"),
                  helper.make_node("MatMul", [f"{h}.b", f"v{s}"], [f"{h}.c"], name=f"/layers.{k}/down")]
        if scales is not None:
            name = f"scale{k}"
            weights[name] = numpy_helper.from_array(np.full(4, scales[k], "f"), name)
            nodes.append(helper.make_node("Mul", [f"{h}.c", name], [f"{h}.d"], name=f"/layers.{k}/scale"))
            nodes.append(helper.make_node("Add", [x, f"{h}.d"], [h], name=f"/layers.{k}/add"))
        else:
            nodes.append(helper.make_node("Add", [x, f"{h}.c"], [h], name=f"/layers.{k}/add"))
        x = h
    weights["head"] = numpy_helper.from_array(rng.standard_normal((4, 3)).astype("f"), "head")
    nodes.append(helper.make_node("MatMul", [x, "head"], ["y"], name="/head"))
    return graph(nodes, [port("x", T.FLOAT, ["n", 4])], [port("y", T.FLOAT, ["n", 3])],
                 list(weights.values()))


def shuffled(model, seed):
    """Ten sam graf, inna poprawna kolejność węzłów."""
    nodes = list(model.graph.node)
    made = {o: k for k, n in enumerate(nodes) for o in n.output}
    needs = [{made[v] for v in n.input if v in made} for n in nodes]
    order, done, r = [], set(), random.Random(seed)
    while len(order) < len(nodes):
        ready = [k for k in range(len(nodes)) if k not in done and needs[k] <= done]
        k = r.choice(ready)
        order.append(nodes[k])
        done.add(k)
    copy = ModelProto()
    copy.CopyFrom(model)
    del copy.graph.node[:]
    copy.graph.node.extend(order)
    return copy


def kinds(report, level=None):
    return [k for k in report["kinds"] if level is None or k["level"] == level]


def names(model, kind):
    return [sorted(model.graph.node[i].name for i in occ) for occ in kind["node_indices"]]


class Blocks(unittest.TestCase):
    def test_finds_repeated_layers_with_their_weights(self):
        model = layered()
        report = find_blocks(model)
        self.assertTrue(report["diagnostic_only"])
        self.assertEqual((report["main_input"], report["main_output"]), ("x", "y"))
        layer = [k for k in kinds(report, "warstwy") if k["nodes_per_occurrence"] == 4]
        self.assertEqual(len(layer), 1)
        self.assertEqual(layer[0]["occurrences"], 3)
        self.assertEqual(layer[0]["weight_sets"], 3)
        self.assertEqual(names(model, layer[0])[1],
                         ["/layers.1/act", "/layers.1/add", "/layers.1/down", "/layers.1/up"])
        self.assertEqual(layer[0]["weights_per_occurrence"], 2)
        relu = [k for k in kinds(report) if k["operators"] == {"Relu": 1}]
        self.assertEqual((relu[0]["weights_per_occurrence"], relu[0]["weight_sets"]), (0, 1))
        self.assertEqual(report["shared_weights"], [])
        self.assertIn("blok 4 węzłów powtórzony 3 razy", summary(report))

    def test_node_order_does_not_change_the_report(self):
        model = layered()
        first = find_blocks(model)
        key = lambda r: sorted((k["signature"], k["occurrences"], k["weight_sets"]) for k in r["kinds"])
        for seed in range(3):
            self.assertEqual(key(find_blocks(shuffled(model, seed))), key(first))
        self.assertEqual(find_blocks(model), first)

    def test_reused_weights_are_reported_as_one_set_called_many_times(self):
        model = layered(sets=(0, 1, 0, 1))
        report = find_blocks(model)
        pair = [k for k in kinds(report, "warstwy") if k["nodes_per_occurrence"] == 8]
        self.assertEqual(len(pair), 1)
        self.assertEqual((pair[0]["occurrences"], pair[0]["weight_sets"]), (2, 1))
        self.assertEqual(pair[0]["calls_per_weight_set"], [2])
        self.assertIn(pair[0]["signature"], [s["signature"] for s in report["shared_weights"]])
        self.assertEqual({t["tensor"]: t["uses"] for t in report["reused_tensors"]},
                         {"w0": 2, "w1": 2, "v0": 2, "v1": 2})

    def test_small_float_arrays_are_weights_and_do_not_split_kinds(self):
        report = find_blocks(layered(scales=(0.5, 2.0, 3.0)))
        layer = [k for k in kinds(report, "warstwy") if k["nodes_per_occurrence"] == 5]
        self.assertEqual([k["occurrences"] for k in layer], [3])

    def test_a_graph_without_repetition_reports_no_layers(self):
        report = find_blocks(layered(sets=(0,)))
        self.assertEqual(kinds(report, "warstwy"), [])


class BlocksCommand(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name).resolve()
        self.ref = self.dir / "ref.onnx"
        self.ref.write_bytes(layered().SerializeToString())

    def cli(self, out, rc=0, **kwargs):
        config = dict(command="convert", model=self.ref, output=out, multi=True, lower_op=[],
                      flat=False, strict=False, cases=None, with_probes=False, json=True,
                      names=None, names_template=None, blocks=False)
        with redirect_stdout(StringIO()) as text, redirect_stderr(StringIO()) as err:
            self.assertEqual(command(SimpleNamespace(**{**config, **kwargs})), rc, err.getvalue())
        return text.getvalue(), err.getvalue()

    def test_blocks_only_add_a_report_field(self):
        plain, with_blocks = self.dir / "a.aim", self.dir / "b.aim"
        first = json.loads(self.cli(plain)[0])
        second = json.loads(self.cli(with_blocks, blocks=True)[0])
        self.assertNotIn("blocks", first)
        self.assertEqual(second.pop("blocks"), find_blocks(layered()))
        self.assertEqual(plain.read_text("utf8").replace("a.aimdata", "b.aimdata"),
                         with_blocks.read_text("utf8"))
        self.assertEqual(plain.with_suffix(".aimdata").read_bytes(),
                         with_blocks.with_suffix(".aimdata").read_bytes())
        for key in ("roundtrip_exact", "rebuilt_sha256", "reference_sha256"):
            self.assertEqual(first[key], second[key])

    def test_blocks_require_multi(self):
        out = self.dir / "c.aim"
        text, err = self.cli(out, rc=2, multi=False, blocks=True)
        self.assertIn("--blocks wymaga --multi", text + err)
        self.assertFalse(out.exists())

    def test_translate_multi_keeps_old_calls(self):
        files, report = translate_multi(self.ref, self.dir / "d.aim")
        self.assertNotIn("blocks", report)
        files, report = translate_multi(self.ref, self.dir / "d.aim", (), True)
        self.assertIn("blocks", report)


if __name__ == "__main__":
    unittest.main()
