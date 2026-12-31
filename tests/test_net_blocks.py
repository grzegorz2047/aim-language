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

from aim_lang.net.blocks import _Graph, _rule_spans, find_blocks, summary, unfuse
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


def twins(sets=(0, 1, 0, 1), depth=5):
    """Warstwy z dwiema jednakowymi gałęziami (MatMul i kilka Relu), Sub i droga resztkowa."""
    rng = np.random.default_rng(1)
    w, nodes, h = {}, [], "x"
    for k, s in enumerate(sets):
        ends = []
        for b in "ab":
            name = f"w{s}{b}"
            if name not in w:
                w[name] = numpy_helper.from_array(rng.standard_normal((4, 4)).astype("f"), name)
            v = f"{k}{b}0"
            nodes.append(helper.make_node("MatMul", [h, name], [v], name=f"/layers.{k}/{b}/mm"))
            for d in range(depth):
                nodes.append(helper.make_node("Relu", [v], [f"{k}{b}{d + 1}"], name=f"/layers.{k}/{b}/relu{d}"))
                v = f"{k}{b}{d + 1}"
            ends.append(v)
        nodes.append(helper.make_node("Sub", ends, [f"d{k}"], name=f"/layers.{k}/sub"))
        nodes.append(helper.make_node("Add", [h, f"d{k}"], [f"h{k}"], name=f"/layers.{k}/add"))
        h = f"h{k}"
    w["head"] = numpy_helper.from_array(rng.standard_normal((4, 3)).astype("f"), "head")
    nodes.append(helper.make_node("MatMul", [h, "head"], ["y"], name="/head"))
    return graph(nodes, [port("x", T.FLOAT, ["n", 4])], [port("y", T.FLOAT, ["n", 3])], list(w.values()))


def with_layer_outputs(model):
    """Każda warstwa oddaje też swój stan jako wyjście modelu (jak present.N.key)."""
    copy = ModelProto()
    copy.CopyFrom(model)
    for node in copy.graph.node:
        if node.name.endswith("/add"):
            copy.graph.output.append(port(f"present.{node.name.split('.')[1].split('/')[0]}", T.FLOAT, ["n", 4]))
            copy.graph.node.append(helper.make_node("Identity", [node.output[0]], [copy.graph.output[-1].name],
                                                    name=node.name + "/present"))
    return copy


def renamed(model):
    """Wszystkie identyfikatory zamienione na nazwy z samych liter."""
    copy = ModelProto()
    copy.CopyFrom(model)
    names = {}
    def new(value):
        if not value:
            return value
        if value not in names:
            k, text = len(names), ""
            while True:
                text = chr(97 + k % 26) + text
                k //= 26
                if not k:
                    break
            names[value] = "id_" + text
        return names[value]
    g = copy.graph
    for t in g.initializer:
        t.name = new(t.name)
    for v in (*g.input, *g.output, *g.value_info):
        v.name = new(v.name)
    for k, node in enumerate(g.node):
        node.name = new(node.name)
        node.input[:] = [new(v) for v in node.input]
        node.output[:] = [new(v) for v in node.output]
    return copy


def fused(eps=None, axis0=-1, used_sum_at=None, layers=4, swap=()):
    """Norma przed blokiem; od warstwy 1 norma połączona z dodawaniem (Skip…Norm)."""
    rng = np.random.default_rng(0)
    eps = eps or [1e-6] * (layers + 1)
    w, nodes = {}, []
    def weight(name, shape):
        w[name] = numpy_helper.from_array(rng.standard_normal(shape).astype("f"), name)
        return name
    n, h = "n0", "x"
    nodes.append(helper.make_node("SimplifiedLayerNormalization", ["x", weight("g0", (4,))], [n],
                                  name="/layers.0/norm", epsilon=eps[0], axis=axis0))
    for k in range(layers):
        a = f"a{k}"
        nodes += [helper.make_node("MatMul", [n, weight(f"w{k}", (4, 4))], [a + "m"], name=f"/layers.{k}/mm"),
                  helper.make_node("Relu", [a + "m"], [a], name=f"/layers.{k}/relu")]
        outs = [f"n{k + 1}", "", "", f"h{k + 1}"] if k < layers - 1 else ["nF"]
        pair = [h, a] if k in swap else [a, h]
        nodes.append(helper.make_node("SkipSimplifiedLayerNormalization", [*pair, weight(f"g{k + 1}", (4,))], outs,
                                      name=f"/layers.{k + 1}/norm", domain="com.microsoft", epsilon=eps[k + 1]))
        n, h = outs[0], outs[-1]
    extra = []
    if used_sum_at is not None:
        nodes.append(helper.make_node("Identity", [f"h{used_sum_at}"], ["view"], name="/view"))
        extra = [port("view", T.FLOAT, ["n", 4])]
    nodes.append(helper.make_node("MatMul", ["nF", weight("head", (4, 3))], ["y"], name="/head"))
    return graph(nodes, [port("x", T.FLOAT, ["n", 4])], [port("y", T.FLOAT, ["n", 3]), *extra],
                 list(w.values()), ms=True)


def pairs(order):
    """Warstwy MatMul(A) -> Relu -> MatMul(B) -> dodawanie; order[k] = (A, B) warstwy k."""
    rng = np.random.default_rng(1)
    weights = {n: numpy_helper.from_array(rng.standard_normal((4, 4)).astype("f"), n) for n in ("P", "Q")}
    nodes, x = [], "x"
    for k, (a, b) in enumerate(order):
        nodes += [helper.make_node("MatMul", [x, a], [f"u{k}"], name=f"/layers.{k}/a"),
                  helper.make_node("Relu", [f"u{k}"], [f"r{k}"], name=f"/layers.{k}/act"),
                  helper.make_node("MatMul", [f"r{k}", b], [f"d{k}"], name=f"/layers.{k}/b"),
                  helper.make_node("Add", [x, f"d{k}"], [f"h{k}"], name=f"/layers.{k}/add")]
        x = f"h{k}"
    weights["head"] = numpy_helper.from_array(rng.standard_normal((4, 3)).astype("f"), "head")
    nodes.append(helper.make_node("MatMul", [x, "head"], ["y"], name="/head"))
    return graph(nodes, [port("x", T.FLOAT, ["n", 4])], [port("y", T.FLOAT, ["n", 3])], list(weights.values()))


def reshaped(targets):
    """Warstwy z dwiema zmianami kształtu; cele pierwszej podaje węzeł Constant."""
    rng = np.random.default_rng(2)
    weights, nodes, x = [], [], "x"
    back = numpy_helper.from_array(np.array([-1, 8], "int64"), "back")
    for k, target in enumerate(targets):
        w = numpy_helper.from_array(rng.standard_normal((8, 8)).astype("f"), f"w{k}")
        weights.append(w)
        value = numpy_helper.from_array(np.array(target, "int64"), f"c{k}")
        nodes += [helper.make_node("Constant", [], [f"c{k}"], name=f"/layers.{k}/c", value=value),
                  helper.make_node("Reshape", [x, f"c{k}"], [f"s{k}"], name=f"/layers.{k}/s"),
                  helper.make_node("Reshape", [f"s{k}", "back"], [f"b{k}"], name=f"/layers.{k}/b"),
                  helper.make_node("MatMul", [f"b{k}", f"w{k}"], [f"m{k}"], name=f"/layers.{k}/m"),
                  helper.make_node("Add", [x, f"m{k}"], [f"h{k}"], name=f"/layers.{k}/add")]
        x = f"h{k}"
    return graph(nodes, [port("x", T.FLOAT, ["n", 8])], [port(x, T.FLOAT, ["n", 8])], [*weights, back])


def without(model, attribute, op):
    for node in model.graph.node:
        if node.op_type == op:
            keep = [a for a in node.attribute if a.name != attribute]
            del node.attribute[:]
            node.attribute.extend(keep)
    return model


def same(report):
    """Wszystko, co nie zależy od nazw."""
    return sorted((k["signature"], k["occurrences"], k["weight_sets"], tuple(k["calls_per_weight_set"]),
                   tuple(map(tuple, k["node_indices"]))) for k in report.get("kinds", []))


def layer_counts(report, size):
    return sorted(k["occurrences"] for k in report["kinds"]
                  if k["nodes_per_occurrence"] == size and k["level"] in ("warstwy", "części"))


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

    def test_twin_branches_do_not_depend_on_file_order(self):
        model = twins()
        first = find_blocks(model)
        key = lambda r: (sorted((k["signature"], k["occurrences"], k["weight_sets"],
                                 tuple(k["calls_per_weight_set"])) for k in r["kinds"]),
                         sorted((s["signature"], s["weight_sets"]) for s in r["shared_weights"]))
        loop = [k for k in kinds(first, "warstwy") if k["nodes_per_occurrence"] == 2 * 14]
        self.assertEqual([(k["occurrences"], k["weight_sets"]) for k in loop], [(2, 1)])
        for seed in range(20):
            self.assertEqual(key(find_blocks(shuffled(model, seed))), key(first), seed)

    def test_renaming_every_identifier_keeps_the_report(self):
        for model in (with_layer_outputs(layered(sets=(0, 1, 0, 1))), twins(), fused()):
            self.assertEqual(same(find_blocks(renamed(model))), same(find_blocks(model)))
            self.assertEqual(same(find_blocks(renamed(model), unfused=True)), same(find_blocks(model, unfused=True)))
        report = find_blocks(renamed(with_layer_outputs(layered(sets=(0, 1, 0, 1)))))
        pair = [k for k in kinds(report, "warstwy") if k["nodes_per_occurrence"] == 10]
        self.assertEqual([(k["occurrences"], k["weight_sets"]) for k in pair], [(2, 1)])

    def test_unfusing_makes_layers_alike_and_keeps_real_differences(self):
        plain = find_blocks(fused())
        split = find_blocks(fused(), unfused=True)
        self.assertNotIn("origin", plain)
        self.assertEqual(split["split_nodes"], 4)
        self.assertEqual([role for _, role in split["origin"]].count("dodawanie resztkowe"), 4)
        self.assertEqual(layer_counts(plain, 4), [])
        self.assertEqual(layer_counts(split, 4), [4])
        for other in (fused(eps=[1e-6, 1e-6, 1e-5, 1e-6, 1e-6]), fused(axis0=0), fused(used_sum_at=2)):
            self.assertEqual(layer_counts(find_blocks(other, unfused=True), 4), [3])
        self.assertEqual(find_blocks(layered(), unfused=True)["split_nodes"], 0)
        # Zamienione wejścia (najpierw droga resztkowa, potem wynik podwarstwy) dają ten sam blok.
        self.assertEqual(layer_counts(find_blocks(fused(swap=(1, 3)), unfused=True), 4), [4])

    def test_symmetric_pairs_keep_one_encoding(self):
        rng = np.random.default_rng(2)
        weights = [numpy_helper.from_array(rng.standard_normal((4, 4)).astype("f"), n) for n in ("w1", "w2")]
        nodes = []
        for k, w in ((1, "w1"), (2, "w2")):
            nodes += [helper.make_node("MatMul", ["x", w], [f"u{k}"], name=f"mm{k}"),
                      helper.make_node("Relu", ["x"], [f"r{k}"], name=f"relu{k}"),
                      helper.make_node("Add", [f"u{k}", f"r{k}"], [f"y{k}"], name=f"add{k}")]
        model = graph(nodes, [port("x", T.FLOAT, ["n", 4])],
                      [port(f"y{k}", T.FLOAT, ["n", 4]) for k in (1, 2)], weights)
        encodings = set()
        for seed in range(12):
            g = _Graph(shuffled(model, seed).graph)
            encodings.add(g.encode(list(range(len(g.nodes))))[0])
        self.assertEqual(len(encodings), 1)

    def test_weights_in_swapped_places_are_a_different_set(self):
        swapped = find_blocks(pairs([("P", "Q"), ("Q", "P"), ("P", "Q"), ("Q", "P")]))
        alike = find_blocks(pairs([("P", "Q")] * 4))
        layer = lambda r: [(k["weight_sets"], k["calls_per_weight_set"]) for k in r["kinds"]
                           if k["nodes_per_occurrence"] == 4 and k["occurrences"] == 4]
        self.assertEqual(layer(swapped), [(2, [2])])
        self.assertEqual(layer(alike), [(1, [4])])

    def test_argument_order_of_commutative_operators_does_not_matter(self):
        model = layered(sets=(0, 1, 2, 3))
        flipped = ModelProto()
        flipped.CopyFrom(model)
        for node in flipped.graph.node:
            if node.op_type == "Add" and node.name in ("/layers.1/add", "/layers.3/add"):
                node.input[0], node.input[1] = node.input[1], node.input[0]
        self.assertEqual(same(find_blocks(flipped)), same(find_blocks(model)))

    def test_shapes_from_constant_nodes_enter_the_signature(self):
        alike = find_blocks(reshaped([[-1, 2, 4]] * 4))
        mixed = find_blocks(reshaped([[-1, 2, 4], [-1, 4, 2]] * 2))
        self.assertIn(4, layer_counts(alike, 4))
        self.assertNotIn(4, layer_counts(mixed, 4))

    def test_split_norm_without_epsilon_takes_the_skip_default(self):
        # Skip…Norm bez epsilon liczy z 1e-12 (ONNX Runtime), zwykła norma bez epsilon z 1e-5.
        same_eps = without(fused(eps=[1e-12] + [1e-6] * 4), "epsilon", "SkipSimplifiedLayerNormalization")
        other_eps = without(fused(eps=[1e-5] + [1e-6] * 4), "epsilon", "SkipSimplifiedLayerNormalization")
        self.assertEqual(layer_counts(find_blocks(same_eps, unfused=True), 4), [4])
        self.assertEqual(layer_counts(find_blocks(other_eps, unfused=True), 4), [3])

    def test_unfusing_does_not_depend_on_node_names(self):
        model = fused()
        for node in model.graph.node:  # bez wyniku 3: rozbicie musi samo nazwać sumy
            if node.op_type.startswith("Skip"):
                del node.output[1:]
            for k, v in enumerate(node.input):
                if v.startswith("h"):
                    node.input[k] = "n" + v[1:]
        blank = ModelProto()
        blank.CopyFrom(model)
        for node in blank.graph.node:
            node.name = ""
        split, _ = unfuse(blank)
        made = [v for n in split.graph.node for v in n.output if v]
        self.assertEqual(len(made), len(set(made)))
        self.assertEqual(same(find_blocks(blank, unfused=True)), same(find_blocks(model, unfused=True)))

    def test_long_rule_chains_do_not_hit_the_recursion_limit(self):
        spans = _rule_spans([list(range(1100)) * 2], {})
        self.assertIn([(0, 1100), (1100, 2200)], [sorted(where) for where, _ in spans])


def masked(layers=3, inner_shape=False, shared_shape=False):
    """Warstwy z maską liczoną z długości wejścia (Shape), jak w eksportach transformers.js."""
    rng = np.random.default_rng(1)
    w = {"emb": numpy_helper.from_array(rng.standard_normal((10, 4)).astype("f"), "emb"),
         "head": numpy_helper.from_array(rng.standard_normal((4, 3)).astype("f"), "head")}
    nodes = [helper.make_node("Gather", ["emb", "ids"], ["x0"], name="/embed"),
             helper.make_node("Shape", ["ids"], ["len"], name="/mask/shape"),
             helper.make_node("Cast", ["len"], ["lenf"], to=T.FLOAT, name="/mask/cast"),
             helper.make_node("Reciprocal", ["lenf"], ["mask"], name="/mask/inv")]
    if shared_shape:
        nodes.append(helper.make_node("Shape", ["x0"], ["s0"], name="/shared/shape"))
    x = "x0"
    for k in range(layers):
        for name, shape in ((f"w{k}", (4, 8)), (f"v{k}", (8, 4))):
            w[name] = numpy_helper.from_array(rng.standard_normal(shape).astype("f"), name)
        h = f"h{k}"
        nodes += [helper.make_node("Mul", [x, "mask"], [f"{h}.m"], name=f"/layers.{k}/mask"),
                  helper.make_node("MatMul", [f"{h}.m", f"w{k}"], [f"{h}.a"], name=f"/layers.{k}/up"),
                  helper.make_node("Relu", [f"{h}.a"], [f"{h}.b"], name=f"/layers.{k}/act")]
        after = f"{h}.b"
        if inner_shape:
            nodes += [helper.make_node("Shape", [f"{h}.a"], [f"{h}.s"], name=f"/layers.{k}/shape"),
                      helper.make_node("Reshape", [f"{h}.b", f"{h}.s"], [f"{h}.r"], name=f"/layers.{k}/reshape")]
            after = f"{h}.r"
        nodes += [helper.make_node("MatMul", [after, f"v{k}"], [f"{h}.c"], name=f"/layers.{k}/down")]
        last = f"{h}.c"
        if shared_shape:
            nodes.append(helper.make_node("Reshape", [last, "s0"], [f"{h}.q"], name=f"/layers.{k}/keep"))
            last = f"{h}.q"
        nodes.append(helper.make_node("Add", [x, last], [h], name=f"/layers.{k}/add"))
        x = h
    nodes.append(helper.make_node("MatMul", [x, "head"], ["y"], name="/head"))
    return graph(nodes, [port("ids", T.INT64, ["n"])], [port("y", T.FLOAT, ["n", 3])], list(w.values()))


def layer_kinds(report, layers=3):
    return [k for k in report.get("kinds", []) if k["level"] == "warstwy" and k["occurrences"] == layers]


class ShapeIsNotData(unittest.TestCase):
    def test_mask_from_input_length_does_not_hide_the_layers(self):
        report = find_blocks(masked())
        self.assertGreaterEqual(report["trunk_cuts"], 3)
        self.assertTrue(layer_kinds(report), report.get("trunk_cuts"))

    def test_shape_inside_a_layer_belongs_to_that_layer(self):
        report = find_blocks(masked(inner_shape=True))
        sizes = {k["nodes_per_occurrence"] for k in layer_kinds(report)}
        self.assertIn(7, sizes)

    def test_shape_used_by_every_layer_stays_outside_the_layers(self):
        model = masked(shared_shape=True)
        report = find_blocks(model)
        shared = [k for k, n in enumerate(model.graph.node) if n.name == "/shared/shape"][0]
        layers = layer_kinds(report)
        self.assertTrue(layers)
        for kind in layers:
            for nodes in kind["node_indices"]:
                self.assertNotIn(shared, nodes)

    def test_input_reaching_the_output_only_through_shape_gives_a_reason(self):
        one = numpy_helper.from_array(np.ones(1, "f"), "one")
        model = graph([helper.make_node("Shape", ["x"], ["s"], name="/s"),
                       helper.make_node("Expand", ["one", "s"], ["y"], name="/e")],
                      [port("x", T.FLOAT, ["n"])], [port("y", T.FLOAT, ["n"])], [one])
        report = find_blocks(model)
        self.assertIn("reason", report)

    def test_shape_of_a_value_dependent_result_is_data(self):
        model = graph([helper.make_node("NonZero", ["x"], ["nz"], name="/nz"),
                       helper.make_node("Shape", ["nz"], ["s"], name="/s"),
                       helper.make_node("Cast", ["s"], ["y"], to=T.FLOAT, name="/c")],
                      [port("x", T.FLOAT, ["n"])], [port("y", T.FLOAT, [2])])
        g = _Graph(model.graph)
        self.assertFalse(g.shape_only[1])
        self.assertFalse(g.shape_only[2])
        plain = graph([helper.make_node("Shape", ["x"], ["s"], name="/s"),
                       helper.make_node("Cast", ["s"], ["y"], to=T.FLOAT, name="/c")],
                      [port("x", T.FLOAT, ["n"])], [port("y", T.FLOAT, [1])])
        g = _Graph(plain.graph)
        self.assertTrue(g.shape_only[0] and g.shape_only[1])

    def test_main_input_is_the_one_with_the_most_trunk_cuts(self):
        model = masked(layers=6)
        nodes = list(model.graph.node)
        # Druga maska z danych: dłuższa droga niż osadzenia (wygrałaby przy wyborze po drodze),
        # ale wchodzi do każdej warstwy, więc daje mniej cięć pnia.
        chain = [helper.make_node("Abs", ["am"], ["am0"], name="/am/0")]
        for j in range(1, 4):
            chain.append(helper.make_node("Neg" if j % 2 else "Abs", [f"am{j - 1}"], [f"am{j}"],
                                          name=f"/am/{j}"))
        for node in nodes:
            if node.op_type == "Mul" and "mask" in node.input:
                node.input[1] = "am3"
        model = graph(chain + nodes, [port("ids", T.INT64, ["n"]), port("am", T.FLOAT, [1])],
                      list(model.graph.output), list(model.graph.initializer))
        report = find_blocks(model)
        self.assertEqual(report["main_input"], "ids")
        self.assertTrue(layer_kinds(report, 6))

    def test_order_and_names_do_not_matter_with_shape_paths(self):
        model = masked(inner_shape=True, shared_shape=True)
        base = find_blocks(model)
        for seed in range(3):
            other = find_blocks(shuffled(model, seed))
            self.assertEqual(base["trunk_cuts"], other["trunk_cuts"])
            self.assertEqual(sorted(k["signature"] for k in base["kinds"]),
                             sorted(k["signature"] for k in other["kinds"]))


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

    def test_unfused_report_only_when_something_was_split(self):
        self.assertNotIn("blocks_unfused", json.loads(self.cli(self.dir / "e.aim", blocks=True)[0]))
        self.ref.write_bytes(fused().SerializeToString())
        report = json.loads(self.cli(self.dir / "f.aim", blocks=True)[0])
        self.assertEqual(report["blocks_unfused"]["split_nodes"], 4)

    def test_blocks_without_code_when_multi_rejects_the_graph(self):
        branch = lambda op: helper.make_graph([helper.make_node(op, ["x"], ["z"])], "g", [],
                                              [port("z", T.FLOAT, ["n"])])
        model = graph([helper.make_node("If", ["c"], ["y"], then_branch=branch("Identity"),
                                        else_branch=branch("Neg"), name="/if")],
                      [port("c", T.BOOL, []), port("x", T.FLOAT, ["n"])], [port("y", T.FLOAT, ["n"])])
        self.ref.write_bytes(model.SerializeToString())
        out = self.dir / "g.aim"
        text, _ = self.cli(out, rc=1, blocks=True)
        report = json.loads(text)
        self.assertFalse(report["code_written"])
        self.assertTrue(report["multi_error"])
        self.assertEqual(report["blocks"], find_blocks(model))
        self.assertFalse(out.exists())
        self.assertTrue(out.with_suffix(".report.json").exists())
        self.cli(self.dir / "h.aim", rc=2)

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
