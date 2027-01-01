"""Warunek if w programie net: składnia, kontrola grafu, porównanie obu gałęzi i polecenia."""

import contextlib
from dataclasses import replace
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper
import onnxruntime as ort
from safetensors.numpy import save

import aim
from aim_lang.net import cli, verify
from aim_lang.net.branches import flat_nodes, subgraphs
from aim_lang.net.build import build_net, inferred_shapes, shapes_in, validate_model
from aim_lang.net.convert import load_reference, translate
from aim_lang.net.limits import Limits
from aim_lang.net.modules import Modules
from aim_lang.net.syntax import If, format_net, parse_net
from aim_lang.net.wire import model_size, same_bytes


WEIGHTS = {"w": np.array([[.5, -2], [1, 3]], np.float32), "u": np.array([[1, 2], [3, 5]], np.float32),
           "prog": np.array([[.5]], np.float32), "first": np.array([0], np.int64),
           "a": np.array([[1, 2]], np.float32), "b": np.array([[3, 4]], np.float32),
           "one": np.array([[1, 1]], np.float32)}
# p to pierwsza liczba wejścia, więc łatwo trafić dokładnie w próg.
HEAD = "let p = gather(x, first, axis=1) "
EARLY = HEAD + "let s = tanh(x) let y = if p > prog { s } else { let m = s @ w relu(m) } return y"


def program(body=EARLY, weights=None, head="", output="[f32; 1, 2]", opset=17):
    """Program z wagami, których treść lub funkcje fn naprawdę używają."""
    weights = {**WEIGHTS, **(weights or {})}
    words = set((head + body).replace("(", " ").replace(")", " ").replace(",", " ").split())
    used = {name: array for name, array in weights.items() if name in words}
    kinds = {np.dtype(np.float32): "f32", np.dtype(np.int64): "i64", np.dtype(np.float64): "f64",
             np.dtype(bool): "bool"}
    raw = save(used) if used else b""
    declared = "".join(f"weight {name}: [{kinds[a.dtype]}{'; ' * bool(a.shape)}{', '.join(map(str, a.shape))}]\n"
                       for name, a in used.items())
    files = f'weights "w.safetensors" sha256 "{sha256(raw).hexdigest()}"\n' if used else ""
    source = f"opset {opset} ir 8\n{files}{declared}{head}\nnet n(x: [f32; 1, 2]) -> {output} {{ {body} }}"
    return source, {"w.safetensors": raw} if used else {}


def build(body=EARLY, limits=Limits(), **kwargs):
    source, files = program(body, **kwargs)
    return build_net(parse_net(source), files, limits)


def x(*values):
    return np.array([values], np.float32)


def cases(*rows):
    return np.array([[row] for row in rows], np.float32)


def if_node(model, number=0):
    return [n for n in model.graph.node if n.op_type == "If"][number]


def session(model, level):
    options = ort.SessionOptions()
    options.log_severity_level = 4
    if level is not None:
        options.graph_optimization_level = level
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


LEVELS = [None, *(getattr(ort.GraphOptimizationLevel, f"ORT_{name}")
                  for name in ("DISABLE_ALL", "ENABLE_BASIC", "ENABLE_EXTENDED", "ENABLE_ALL"))]


class SyntaxTests(unittest.TestCase):
    def refused(self, body, pattern, **kwargs):
        source, _ = program(body, **kwargs)
        with self.assertRaisesRegex(ValueError, pattern):
            parse_net(source)

    def test_format_and_parse_agree(self):
        for op in (">", ">=", "<", "<=", "=="):
            for branches in ("{ s } else { s @ w }", "{ let m = s @ w relu(m) } else { s }",
                             "{ let m = s @ w m } else { let n = s @ w let k = relu(n) k + n }"):
                source, files = program(f"{HEAD}let s = tanh(x) let y = if p {op} prog {branches} return y")
                net = parse_net(source)
                text = format_net(net)
                self.assertEqual(parse_net(text), net)
                self.assertEqual(format_net(parse_net(text)), text)
                self.assertEqual(net.steps[-1].op, op)
                self.assertEqual(build_net(net, files).SerializeToString(),
                                 build_net(parse_net(text), files).SerializeToString())

    def test_simple_condition_takes_one_line(self):
        source, _ = program(f"{HEAD}let y = if p > prog {{ x }} else {{ x @ w }} return y")
        self.assertIn("    let y = if p > prog { x } else { x @ w }\n", format_net(parse_net(source)))

    def test_mistakes_have_clear_messages(self):
        start = HEAD + "let s = tanh(x) let y = if "
        for body, pattern in (
                (start + "p > prog { if p > prog { s } else { x } } else { s } return y", "wewnątrz innego if"),
                (start + "p > prog { let z = if p > prog { s } else { x } z } else { s } return y", "wewnątrz innego if"),
                (start + "p > 0.5 { s } else { x } return y", "porównuje nazwy"),
                (start + "p > -1 { s } else { x } return y", "porównuje nazwy"),
                (start + "p > prog { s } return y", "musi być else"),
                (start + "p + prog { s } else { x } return y", "jednego porównania"),
                (start + "p = prog { s } else { x } return y", "jednego porównania"),
                (start + "p > = prog { s } else { x } return y", "Oczekiwano nazwy"),
                (start + "p > prog > p { s } else { x } return y", "jedno porównanie"),
                (start + "p > prog { return s } else { x } return y", "bez return"),
                (start + "p > prog { } else { x } return y", "Oczekiwano nazwy"),
                (start + "p > prog { obca } else { x } return y", "Nieznana wartość 'obca'"),
                (start + "obca > prog { s } else { x } return y", "Nieznana wartość 'obca'"),
                (start + "p > prog { let m = relu(s) s } else { x } return y", "wynik ostatniego let")):
            with self.subTest(body=body):
                self.refused(body, pattern)

    def test_branch_names_stay_inside_and_are_never_reused(self):
        start = HEAD + "let s = tanh(x) let y = if p > prog { let m = relu(s) m } else "
        for body, pattern in (
                (start + "{ relu(m) } return y", "Nieznana wartość 'm'"),
                (start + "{ s } let z = relu(m) return z", "Nieznana wartość 'm'"),
                (start + "{ s } return m", "Nieznana wartość 'm'"),
                (start + "{ let m = tanh(s) m } return y", "Powtórzona nazwa 'm'"),
                (start + "{ s } let m = tanh(y) return m", "Powtórzona nazwa 'm'"),
                (start + "{ let s = tanh(x) s } return y", "Powtórzona nazwa 's'"),
                (start + "{ let y = tanh(x) y } return y", "Powtórzona nazwa 'y'"),
                (start + "{ relu(y) } return y", "Nieznana wartość 'y'"),
                (start + "{ relu(later) } let later = relu(y) return later", "Nieznana wartość 'later'")):
            with self.subTest(body=body):
                self.refused(body, pattern)

    def test_condition_is_refused_in_functions_and_modules(self):
        fn = ("fn f(v: [f32; 1, 2], q: [f32; 1, 1]) -> [f32; 1, 2] "
              "{ let r = if q > q { v } else { tanh(v) } return r }")
        self.refused(f"{HEAD}let y = f(x, p) return y", "nie w funkcji fn", head=fn)
        source, files = program(f"{HEAD}let y = if p > prog {{ x }} else {{ tanh(x) }} return y")
        net = parse_net(source)
        step = net.steps[-1]
        other = parse_net(program(f"{HEAD}let y = f(x, p) return y",
                                  head="fn f(v: [f32; 1, 2], q: [f32; 1, 1]) -> [f32; 1, 2] "
                                       "{ let h = v + q return h }")[0])
        fn = replace(other.functions[0], steps=(replace(step, output="h"),))
        with self.assertRaisesRegex(ValueError, "nie w funkcji fn"):
            build_net(replace(other, functions=(fn,)), files)


class OldNamesTests(unittest.TestCase):
    """if i else były zwykłymi nazwami i nadal nimi są."""

    def test_values_weights_and_parameters_called_if_and_else(self):
        source, files = program("let if = relu(x) let else = if + if let y = if * else return y")
        plain = program("let c = relu(x) let d = c + c let y = c * d return y")[0]
        model, other = build_net(parse_net(source), files), build_net(parse_net(plain), files)
        self.assertEqual([n.op_type for n in model.graph.node], ["Relu", "Add", "Mul"])
        self.assertTrue(verify.structure(model, other)["exact"])
        self.assertEqual(format_net(parse_net(source)).count("let y = if * else"), 1)

    def test_function_and_module_called_if(self):
        fn = "fn {}(v: [f32; 1, 2]) -> [f32; 1, 2] {{ let r = relu(v) return r }}"
        source, files = program("let c = if(x) let y = else(c) return y", head=fn.format("if") + fn.format("else"))
        self.assertEqual([n.op_type for n in build_net(parse_net(source), files).graph.node], ["Relu", "Relu"])
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "m.aim").write_text(fn.format("else"), encoding="utf-8")
            source = ('opset 17 ir 8 import "m.aim" as if net n(x: [f32; 1, 2]) -> [f32; 1, 2] '
                      "{ let y = if.else(x) return y }")
            path = Path(folder) / "p.aim"
            path.write_text(source, encoding="utf-8")
            net = parse_net(source, Modules(path))
        self.assertEqual([n.op_type for n in build_net(net, {}).graph.node], ["Relu"])

    def test_values_called_if_and_else_work_inside_a_condition(self):
        body = "let if = gather(x, first, axis=1) let else = tanh(x) let y = if if > prog { else } else { else @ w } return y"
        source, files = program(body)
        net = parse_net(source)
        self.assertEqual(parse_net(format_net(net)), net)
        self.assertEqual(build_net(net, files).graph.node[-1].op_type, "If")

    def test_comparison_names_stay_free_for_functions(self):
        for name in ("greater", "less", "equal", "greaterorequal", "lessorequal"):
            fn = f"fn {name}(v: [f32; 1, 2]) -> [f32; 1, 2] {{ let r = relu(v) return r }}"
            source, files = program(f"let y = {name}(x) return y", head=fn)
            self.assertTrue(build_net(parse_net(source), files))
            with self.assertRaisesRegex(ValueError, "Nieznane działanie"):
                build(f"let y = {name}(x, x) return y")

    def test_old_parse_errors_keep_their_text(self):
        for body, message in (("let y = if return y", "Nieznana wartość 'if'."),
                              ("let y = relu(x) let z = y > x return z",
                               "Oczekiwano wywołania albo operatora @, +, -, * lub /."),
                              ("let y = softmax(x, axis==1) return y", "Oczekiwano liczby.")):
            with self.assertRaises(ValueError) as caught:
                parse_net(program(body)[0])
            self.assertTrue(str(caught.exception).endswith(message), caught.exception)


class BuildTests(unittest.TestCase):
    def test_condition_becomes_a_comparison_and_if_without_local_weights(self):
        model = build()
        onnx.checker.check_model(model, full_check=True)
        self.assertEqual([n.op_type for n in model.graph.node], ["Gather", "Tanh", "Greater", "If"])
        then, other = subgraphs(model.graph.node[-1])
        self.assertEqual([n.op_type for n in then.node], ["Identity"])
        self.assertEqual([n.op_type for n in other.node], ["MatMul", "Relu"])
        for branch in (then, other):
            self.assertFalse(branch.initializer or branch.input)
        self.assertEqual({t.name for t in model.graph.initializer}, {"w", "prog", "first"})
        self.assertEqual({v.name for v in model.graph.value_info}, {"p", "s", "y__if"})
        self.assertEqual([v.name for v in other.value_info], ["m"])
        self.assertEqual(validate_model(model).SerializeToString(), model.SerializeToString())

    def test_generated_names_give_way_to_names_from_the_program(self):
        body = ("let y__if = gather(x, first, axis=1) let y__then = tanh(x) let __fn1 = relu(x) let v = y__then + __fn1 "
                "let y = if y__if > prog { let y__else = f(v) y__else * v } else { f(v) } return y")
        fn = "fn f(v: [f32; 1, 2]) -> [f32; 1, 2] { let r = relu(v) let q = tanh(r) return q }"
        model = build(body, head=fn)
        names = [n.output[0] for _, n in flat_nodes(model.graph)]
        self.assertEqual(len(names), len(set(names)))
        inside = build(f"{HEAD}let y = if p > prog {{ let __fn1 = relu(x) let v = f(__fn1) v + __fn1 }} else {{ x }} return y",
                       head=fn)
        self.assertIn("__fn2", [n.output[0] for _, n in flat_nodes(inside.graph)])
        self.assertLess({"y__if", "y__then", "y__else", "__fn1", "y__if_", "y__then_", "y__else_"}, set(names))

    def test_functions_and_fragments_work_in_branches(self):
        fn = "fn rest(v: [f32; 1, 2], k: [f32; 2, 2]) -> [f32; 1, 2] { let r = v @ k let q = relu(r) return q }"
        model = build(f"{HEAD}let y = if p > prog {{ x }} else {{ let r = rest(x, w) rest(r, u) }} return y", head=fn)
        self.assertEqual([n.op_type for n in subgraphs(model.graph.node[-1])[1].node], ["MatMul", "Relu"] * 2)
        with self.assertRaisesRegex(ValueError, "w wywołaniu 'rest'"):
            build(f"{HEAD}let y = if p > prog {{ x }} else {{ rest(x, u) }} return y",
                  head=fn.replace("k: [f32; 2, 2]", "k: [f32; 2, 3]"))

    def test_mistakes_only_visible_after_parsing(self):
        start = HEAD + "let s = tanh(x) let y = if "
        vector = "fn c(v: [f32; 1, 2]) -> [f32; 1, 2] { let k = vector_f32(values=[1, 2]) let r = v + k return r }"
        for body, pattern, head in (
                (start + "p > prog { s } else { constant(a) } return y", "Stała constant w gałęzi if", ""),
                (start + "p > prog { s } else { vector_f32(values=[1]) } return y", "Stała vector_f32 w gałęzi", ""),
                (start + "p > prog { s } else { c(s) } return y", "Stała vector_f32 w gałęzi", vector),
                (start + "p > prog { s } else { i64(s) } return y", "różne wyniki: f32.*i64", ""),
                (start + "p > prog { s } else { transpose(s, perm=[1, 0]) } return y", r"różne wyniki.*\(1, 2\).*\(2, 1\)", ""),
                (start + "s > p { s } else { x } return y", "jedną wartość bool", ""),
                (start + "p > count { s } else { x } return y", "inconsistent type", ""),
                (start + "yes > no { p * s } else { x } return y", "unsupported type", ""),
                (start + "p > prog { s } else { let m = relu(s) let k = tanh(s) k } return y", "nie wpływa na wyjście", ""),
                (start + "p > prog { s } else { x } let z = relu(x) return z", "nie wpływa na wyjście", ""),
                (start + "p > prog { s } else { nic(s) } return y", "Nieznane działanie", "")):
            with self.subTest(body=body):
                with self.assertRaisesRegex(ValueError, pattern):
                    build(body, head=head, weights={"count": np.array([[1]], np.int64), "yes": np.array([True]),
                                                    "no": np.array([False])})

    def test_one_counter_covers_both_branches(self):
        body = f"{HEAD}let y = if p > prog {{ let c = relu(x) tanh(c) }} else {{ let d = relu(x) let e = tanh(d) relu(e) }} return y"
        source, files = program(body)
        model = build_net(parse_net(source), files, Limits(steps=8))
        self.assertEqual(sum(1 for _ in flat_nodes(model.graph)), 8)
        with self.assertRaisesRegex(ValueError, "Za dużo działań"):
            build_net(parse_net(source), files, Limits(steps=7))
        self.assertTrue(validate_model(model, Limits(steps=8)))
        with self.assertRaisesRegex(ValueError, "razem z gałęziami if. Potrzeba 8"):
            validate_model(model, Limits(steps=7))
        fn = "fn f(v: [f32; 1, 2]) -> [f32; 1, 2] { let r = relu(v) let q = tanh(r) return q }"
        with self.assertRaisesRegex(ValueError, "po rozwinięciu fn. Potrzeba 7."):
            build(f"{HEAD}let y = if p > prog {{ f(x) }} else {{ f(x) }} return y", Limits(steps=6), head=fn)

    def test_sizes_of_both_branches_are_added(self):
        def model(rows, other):
            big = "let {0}1 = c + d let {0}2 = {0}1 * {0}1 let {0}3 = {0}2 * {0}1 reducemean({0}3, axes=[0])"
            small = "reducemean(c, axes=[0])"
            c, d = np.ones((rows, 1), np.float32), np.ones((1, rows), np.float32)
            source, files = program(
                f"{HEAD}let c = p * cc let d = p * dd let y = if p > prog {{ {big.format('g')} }} else "
                f"{{ {big.format('h') if other else 'd * p'} }} return y", {"cc": c, "dd": d}, output=f"[f32; 1, {rows}]")
            return parse_net(source), files
        self.assertTrue(build_net(*model(28, False), Limits(4000)))
        with self.assertRaisesRegex(ValueError, "Za duża suma rozmiarów"):
            build_net(*model(28, True), Limits(4000))

    def test_size_and_bytes_match_protobuf(self):
        model = build(weights={"w": np.ones((2, 2), np.float32)})
        data = model.SerializeToString()
        self.assertEqual(model_size(model), len(data))
        self.assertTrue(same_bytes(model, data))
        if_node(model).attribute[0].g.node[0].name = "inna"
        self.assertFalse(same_bytes(model, data))

    def test_large_captured_weight_is_checked_like_any_other(self):
        big = np.ones((2, 300), np.float32)
        body = f"{HEAD}let y = if p > prog {{ let m = x @ big m @ back }} else {{ x }} return y"
        weights = {"big": big, "back": np.ones((300, 2), np.float32)}
        model = build(body, weights=weights)
        self.assertTrue(verify.compare(model, model)["exact"])
        tensor = next(t for t in model.graph.initializer if t.name == "big")
        tensor.raw_data = tensor.raw_data[:-4] + b"\0\0\xc0\x7f"
        with self.assertRaisesRegex(ValueError, "NaN"):
            validate_model(model)


class GraphTests(unittest.TestCase):
    """Uszkodzenia gotowego grafu, których sam program AIM nie potrafi zapisać."""

    def refused(self, change, pattern, body=EARLY):
        model = build(body)
        change(model, *subgraphs(if_node(model)))
        with self.assertRaisesRegex(ValueError, pattern):
            validate_model(model)

    def test_only_two_plain_branches_are_allowed(self):
        node = if_node
        info = helper.make_tensor_value_info("q", T.FLOAT, [1, 2])
        weight = numpy_helper.from_array(np.ones((2, 2), np.float32), "lokalna")
        sparse = helper.make_sparse_tensor(helper.make_tensor("lokalna", T.FLOAT, [1], [1.0]),
                                           helper.make_tensor("i", T.INT64, [1], [0]), [4])
        for change, pattern in (
                (lambda m, a, b: b.initializer.append(weight), "zawiera wagi"),
                (lambda m, a, b: b.sparse_initializer.append(sparse), "zawiera wagi"),
                (lambda m, a, b: b.input.append(info), "własnych wejść"),
                (lambda m, a, b: a.node.insert(0, helper.make_node("Constant", [], ["c"], value=weight)), "zawiera stałą"),
                (lambda m, a, b: b.output.append(b.output[0]), "jednego wyniku"),
                (lambda m, a, b: b.ClearField("node"), "wymaga działań"),
                (lambda m, a, b: b.metadata_props.add(key="a", value="b"), "niedozwolone pole metadata_props"),
                (lambda m, a, b: setattr(node(m), "overload", "obca"), "niedozwolone pole overload"),
                (lambda m, a, b: b.quantization_annotation.add(), "niedozwolone pole quantization_annotation"),
                (lambda m, a, b: node(m).attribute.append(helper.make_attribute("extra", 1)), "dokładnie dwóch gałęzi"),
                (lambda m, a, b: node(m).attribute.pop(), "dokładnie dwóch gałęzi"),
                (lambda m, a, b: setattr(node(m).attribute[0], "name", node(m).attribute[1].name), "dokładnie dwóch gałęzi"),
                (lambda m, a, b: setattr(node(m).attribute[0], "i", 5), "niedozwolone pole i"),
                (lambda m, a, b: setattr(node(m).attribute[0], "type", onnx.AttributeProto.INT), "musi być grafem"),
                (lambda m, a, b: setattr(node(m), "domain", "obca"), "niedozwolone pole domain"),
                (lambda m, a, b: node(m).output.append("drugi"), "jeden wynik"),
                (lambda m, a, b: node(m).input.append("p"), "jeden warunek"),
                (lambda m, a, b: a.node[0].CopyFrom(helper.make_node("Erf", ["s"], ["y__then"])), "Nieobsługiwany operator ONNX 'Erf'"),
                (lambda m, a, b: a.node[0].CopyFrom(helper.make_node("Greater", ["s", "s"], ["y__then"])), "Nieobsługiwany operator ONNX 'Greater'")):
            with self.subTest(pattern=pattern):
                self.refused(change, pattern)

    def test_branch_name_that_is_not_utf8_is_a_normal_refusal(self):
        data = build().SerializeToString()
        self.assertEqual(data.count(b"then_branch"), 1)
        try:
            model = onnx.load_model_from_string(data.replace(b"then_branch", b"then_bran\xffh"))
        except Exception:
            return  # Starszy protobuf odmawia już przy odczycie.
        with self.assertRaisesRegex(ValueError, "dokładnie dwóch gałęzi"):
            validate_model(model)

    def test_nested_if_is_refused(self):
        def change(m, a, b):
            inner = onnx.NodeProto()
            inner.CopyFrom(if_node(m))
            inner.output[0] = "wewn"
            b.node.append(inner)
        self.refused(change, "Zagnieżdżone działanie If")

    def test_unknown_fields_are_refused_at_every_level(self):
        extra = b"\xba\x3e\x01z"  # Pole 999.
        places = {"węzeł": lambda m, a, b: if_node(m), "atrybut": lambda m, a, b: if_node(m).attribute[0],
                  "gałąź": lambda m, a, b: b, "działanie": lambda m, a, b: b.node[0],
                  "atrybut działania": lambda m, a, b: a.node[0].attribute[0],
                  "typ": lambda m, a, b: b.output[0].type}
        body = f"{HEAD}let y = if p > prog {{ softmax(x, axis=1) }} else {{ x @ w }} return y"
        for name, place in places.items():
            with self.subTest(place=name):
                change = lambda m, a, b: place(m, a, b).MergeFromString(extra)
                if name != "typ":
                    self.refused(change, "nieznane pola", body)
                # Zwykły odczyt usuwa nieznane pola, więc odmowa musi nastąpić wcześniej.
                model = build(body)
                change(model, *subgraphs(if_node(model)))
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "m.onnx"
                    path.write_bytes(model.SerializeToString())
                    with self.assertRaisesRegex(ValueError, "nieznane pola"):
                        load_reference(path)

    def test_names_never_leave_their_branch(self):
        body = f"{HEAD}let y = if p > prog {{ let t = relu(x) tanh(t) }} else {{ let m = x @ w relu(m) }} let z = tanh(y) return z"

        def node_input(branch, i, name):
            branch.node[i].input[0] = name

        def rename(branch, name):
            branch.node[0].output[0] = branch.node[1].input[0] = branch.value_info[0].name = name
        for change, pattern in (
                (lambda m, a, b: node_input(b, 1, "t"), "używa 't'"),
                (lambda m, a, b: node_input(b, 0, "y"), "używa 'y'"),
                (lambda m, a, b: node_input(b, 0, "z"), "używa 'z'"),
                (lambda m, a, b: node_input(b, 0, "y__else"), "używa 'y__else'"),
                (lambda m, a, b: node_input(b, 0, "brak"), "używa 'brak'"),
                (lambda m, a, b: m.graph.node[-1].input.__setitem__(0, "m"), "używa 'm'"),
                (lambda m, a, b: rename(b, "t"), "Powtórzona nazwa wyniku 't'"),
                (lambda m, a, b: rename(b, "p"), "Powtórzona nazwa wyniku 'p'"),
                (lambda m, a, b: rename(b, "x"), "Powtórzona nazwa wyniku 'x'"),
                (lambda m, a, b: rename(b, "w"), "Powtórzona nazwa wyniku 'w'"),
                (lambda m, a, b: rename(b, "z"), "Powtórzona nazwa wyniku 'z'"),
                (lambda m, a, b: rename(b, "y"), "Powtórzona nazwa wyniku 'y'"),
                (lambda m, a, b: setattr(b.output[0], "name", "x"), "musi powstać wewnątrz"),
                (lambda m, a, b: setattr(b.output[0], "name", "y__then"), "musi powstać wewnątrz"),
                (lambda m, a, b: setattr(b.value_info[0], "name", "x"), "typ nieznanej nazwy"),
                (lambda m, a, b: setattr(m.graph.value_info[0], "name", "m"), "Nieznany tensor ONNX 'm'")):
            with self.subTest(pattern=pattern):
                self.refused(change, pattern, body)

    def test_condition_must_be_a_comparison_right_before(self):
        def move(m, a, b):
            nodes = [m.graph.node[i] for i in (0, 2, 1, 3)]
            copies = [onnx.NodeProto.FromString(n.SerializeToString()) for n in nodes]
            m.graph.ClearField("node")
            m.graph.node.extend(copies)

        def cast(m, a, b):
            m.graph.node[2].CopyFrom(helper.make_node("Cast", ["p"], ["y__if"], to=T.BOOL))
        self.refused(move, "tuż przed nim")
        self.refused(cast, "tuż przed nim")
        self.refused(lambda m, a, b: if_node(m).input.__setitem__(0, "p"), "tuż przed nim")
        self.refused(lambda m, a, b: a.node[0].CopyFrom(helper.make_node("Cast", ["y__if"], ["y__then"], to=T.FLOAT)),
                     "tylko warunkiem")

    def test_comparison_without_if_keeps_the_old_refusal(self):
        model = build("let c = relu(x) let y = tanh(c) return y")
        model.graph.node[0].CopyFrom(helper.make_node("Greater", ["x", "x"], ["c"]))
        message = r"^Nieobsługiwany operator ONNX 'Greater' w sieci AIM\.$"
        with self.assertRaisesRegex(ValueError, message):
            validate_model(model)
        self.refused(lambda m, a, b: m.graph.node[1].CopyFrom(helper.make_node("Greater", ["x", "x"], ["s"])),
                     message)

    def test_declared_types_are_compared_and_not_trusted(self):
        for place in ("output", "value_info"):
            def change(m, a, b, dtype=T.FLOAT, shape=(1, 3)):
                value = getattr(b, place)[0]
                value.CopyFrom(helper.make_tensor_value_info(value.name, dtype, shape))
            self.refused(change, r"oczekiwano f32 \(1, 3\)")
            self.refused(lambda m, a, b: change(m, a, b, T.DOUBLE, (1, 2)), "oczekiwano f64")
        # Zgodne kłamstwo w obu gałęziach i na zewnątrz też nie przejdzie.
        def everywhere(m, a, b):
            for value in (a.output[0], b.output[0], m.graph.output[0]):
                value.CopyFrom(helper.make_tensor_value_info(value.name, T.FLOAT, [1, 3]))
        self.refused(everywhere, r"oczekiwano f32 \(1, 3\)")

    def test_missing_types_and_attribute_order_do_not_matter(self):
        model = build()
        expected = model.SerializeToString()
        for branch in subgraphs(if_node(model)):
            branch.output[0].ClearField("type")
            branch.ClearField("value_info")
        self.assertEqual(validate_model(model).SerializeToString(), expected)
        node = if_node(model)
        attributes = [onnx.AttributeProto.FromString(a.SerializeToString()) for a in reversed(node.attribute)]
        node.ClearField("attribute")
        node.attribute.extend(attributes)
        self.assertTrue(verify.structure(build(), validate_model(model))["exact"])
        for item in (node, node.attribute[0], *subgraphs(node)):
            item.doc_string = "opis"
        for domain in ("", "ai.onnx"):
            for item in [*model.graph.node, *subgraphs(node)[0].node]:
                item.domain = domain
            self.assertTrue(verify.structure(build(), validate_model(model))["exact"])

    def test_shapes_are_written_only_for_the_block(self):
        model = build()
        for branch in subgraphs(if_node(model)):
            branch.output[0].ClearField("type")
            branch.ClearField("value_info")
        before = model.SerializeToString()
        with shapes_in(model, inferred_shapes(model)) as shaped:
            self.assertEqual(shaped.SerializeToString(), build().SerializeToString())
        self.assertEqual(model.SerializeToString(), before)


class RuntimeTests(unittest.TestCase):
    """Które wyniki daje ONNX Runtime. Gałęzie zwracają różne stałe, więc wybór widać wprost."""

    def choice(self, active, value):
        y, = active.run(None, {"x": x(value, 0)})
        self.assertIn(y.tolist(), [[[1, 2]], [[3, 4]]])
        return y.tolist() == [[1, 2]]

    def test_every_comparison_around_the_threshold_at_every_optimization_level(self):
        compare = {">": np.greater, ">=": np.greater_equal, "<": np.less, "<=": np.less_equal, "==": np.equal}
        special = [np.nan, np.inf, -np.inf, -0.0, 0.0, 1.0]
        for threshold in (.5, 0.0, -0.0):
            limit = np.float32(threshold)
            values = [np.nextafter(limit, np.float32(-1)), limit, np.nextafter(limit, np.float32(1)), *special]
            for op, expected in compare.items():
                model = build(f"{HEAD}let y = if p {op} prog {{ a }} else {{ b }} return y",
                              weights={"prog": np.array([[limit]])})
                for level in LEVELS:
                    active = session(model, level)
                    for value in values:
                        with self.subTest(op=op, threshold=threshold, level=level, value=value):
                            self.assertEqual(self.choice(active, value), bool(expected(np.float32(value), limit)))

    def test_constant_condition_and_other_types(self):
        for op, first in ((">", True), ("<", False)):
            model = build(f"let z = tanh(x) let y = if one1 {op} zero1 {{ z + a }} else {{ z + b }} return y",
                          weights={"one1": np.array([1], np.float32), "zero1": np.array([0], np.float32)})
            for level in LEVELS:
                y, = session(model, level).run(None, {"x": x(0, 0)})
                self.assertEqual(y.tolist(), [[1, 2]] if first else [[3, 4]])
            result = verify.compare(model, model)
            self.assertTrue(result["exact"])
            self.assertFalse(result["branches_complete"])
            self.assertEqual(result["conditions"][0]["then"], 16 if first else 0)
        for dtype in ("f64", "i64", "i32"):
            array = np.array([[2]], {"f64": np.float64, "i64": np.int64, "i32": np.int64}[dtype])
            body = f"{HEAD}let q = {dtype}(p) let t = {dtype}(two) let y = if q >= t {{ a }} else {{ b }} return y"
            active = session(build(body, weights={"two": array}), None)
            self.assertEqual([self.choice(active, v) for v in (1, 2, 3)], [False, True, True])

    def test_scalar_condition_and_two_conditions(self):
        body = ("let p = reducemax(x, keepdims=0) let q = reducemin(x, keepdims=0) let y = if p > half { x } else { x @ w } "
                "let z = if q < half { y } else { y @ u } return z")
        model = build(body, weights={"half": np.array(.5, np.float32)})
        result = verify.compare(model, model)
        self.assertTrue(result["exact"])
        self.assertEqual([c["layer"] for c in result["conditions"]], [3, 7])


class StructureTests(unittest.TestCase):
    def mismatch(self, change, body=EARLY):
        original, other = build(body), build(body)
        change(other, *subgraphs(if_node(other)))
        result = verify.structure(original, other)
        self.assertFalse(result["exact"])
        return result["first_mismatch"]

    def change_weight(self, name):
        def change(model, a, b):
            tensor = next(t for t in model.graph.initializer if t.name == name)
            array = numpy_helper.to_array(tensor).copy()
            array.flat[-1] += 1
            tensor.CopyFrom(numpy_helper.from_array(array, name))
        return change

    def test_weight_used_only_in_a_branch(self):
        self.assertEqual(self.mismatch(self.change_weight("w")),
                         dict(stage="layer", layer=5, reason="weights", branch="else"))
        body = f"{HEAD}let y = if p > prog {{ x @ w }} else {{ x }} return y"
        self.assertEqual(self.mismatch(self.change_weight("w"), body)["branch"], "then")

    def test_captured_name_operator_attribute_threshold_and_order(self):
        body = (f"{HEAD}let s = tanh(x) let r = relu(x) let y = if p > prog {{ softmax(s, axis=1) }} "
                "else { s * r } return y")

        def attribute(m, a, b): a.node[0].attribute[0].i = 0
        def operator(m, a, b): b.node[0].op_type = "Add"
        def captured(m, a, b): b.node[0].input[1] = "s"
        def order(m, a, b): b.node[0].input[:] = ["r", "s"]
        def comparison(m, a, b): m.graph.node[3].op_type = "GreaterOrEqual"
        def swapped(m, a, b):
            for attr in if_node(m).attribute:
                attr.name = "else_branch" if attr.name == "then_branch" else "then_branch"
        for change, reason in ((attribute, "attributes"), (operator, "operator"), (captured, "connections"),
                               (order, "connections"), (comparison, "operator"), (swapped, "operator"),
                               (self.change_weight("prog"), "weights")):
            with self.subTest(change=change.__name__):
                self.assertEqual(self.mismatch(change, body)["reason"], reason)

    def test_result_of_a_branch_and_the_split_between_branches(self):
        def result(m, a, b): b.output[0].name = "m"
        self.assertEqual(self.mismatch(result), dict(stage="layer", layer=3, reason="connections"))
        left, right = (build(f"{HEAD}let y = if p > prog {{ {a} }} else {{ {b} }} return y") for a, b in (
            ("let t = relu(x) relu(t)", "relu(x)"), ("relu(x)", "let t = relu(x) relu(t)")))
        self.assertEqual(verify.structure(left, right)["first_mismatch"]["reason"], "connections")
        # To samo działanie na tych samych danych, ale w innej gałęzi, nie jest zgodne.
        left, right = (build(f"{HEAD}let y = if p > prog {{ {a} }} else {{ {b} }} return y") for a, b in (
            ("let t = relu(x) let k = tanh(x) t + k", "relu(x)"), ("relu(x)", "let k = tanh(x) let t = relu(x) t + k")))
        self.assertEqual(verify.structure(left, right)["layers"], [True, True, False, True, False, False, False])


class CompareTests(unittest.TestCase):
    then_only = cases([.75, .25], [1, -1], [2, 3])

    def test_change_in_else_is_found_when_every_probe_goes_to_then(self):
        """Test blokujący: ani waga, ani przechwycona nazwa z else nie może przejść niezauważona."""
        body = f"{HEAD}let s = tanh(x) let r = relu(x) let y = if p > prog {{ s + r }} else {{ s @ w }} return y"
        original = build(body)
        for other in (build(body, weights={"w": WEIGHTS["w"] + 1}), build(body.replace("s @ w", "r @ w"))):
            self.assertFalse(verify.structure(original, other)["exact"])
            result = verify.compare(original, other, self.then_only, auto=False)
            self.assertFalse(result["exact"])
            self.assertTrue(result["final"]["exact"])
            self.assertEqual(result["first_mismatch"]["layer"], 6)
            self.assertEqual(result["conditions"][0]["then"], 3)
            self.assertEqual(result["conditions"][0]["else"], 0)
            self.assertFalse(result["branches_complete"])

    def test_equal_numbers_in_both_branches_do_not_hide_another_choice(self):
        body = f"{HEAD}let s = tanh(x) let y = if p > prog {{ s }} else {{ s * one }} return y"
        original, other = build(body), build(body.replace(">", ">="))
        result = verify.compare(original, other, cases([.5, 1]), auto=False)
        self.assertTrue(result["final"]["exact"])
        self.assertFalse(result["exact"])
        self.assertEqual(result["first_mismatch"]["layer"], 2)
        self.assertEqual([result["layers"][2][k] for k in ("op", "dtype", "exact")], ["Greater", "bool", False])

    def test_counts_and_layers(self):
        result = verify.compare(build(), build(), cases([.5, 1], [.75, 1], [.25, 1]), auto=False)
        self.assertTrue(result["exact"] and result["branches_complete"] and result["layers_compared"])
        self.assertEqual(result["conditions"], [{"layer": 3, "output": "y", "then": 1, "else": 2, "choice_differs": 0,
                                                 "forced_undefined": 0, "complete": True}])
        self.assertEqual([(s["op"], s.get("branch")) for s in result["layers"]],
                         [("Gather", None), ("Tanh", None), ("Greater", None), ("If", None),
                          ("Identity", "then"), ("MatMul", "else"), ("Relu", "else")])

    def test_report_without_condition_has_no_new_fields(self):
        model = build("let y = tanh(x) return y")
        result = verify.compare(model, model)
        self.assertNotIn("conditions", result)
        self.assertNotIn("branches_complete", result)
        self.assertNotIn("branch", result["layers"][0])

    def test_nan_in_the_condition_stops_verify_also_in_the_middle_of_the_net(self):
        for op in (">", "=="):
            model = build(f"{HEAD}let q = log(p) let k = abs(q) let y = if k {op} prog {{ x }} else {{ x @ w }} return y")
            with self.assertRaisesRegex(ValueError, "NaN w operandzie 'k' warunku if w próbie 1"):
                verify.compare(model, model, cases([2, 1], [-1, 1]), auto=False)
            with self.assertRaisesRegex(ValueError, "nieskończoność we wzorcu"):
                verify.compare(model, model, cases([0, 1]), auto=False)

    def test_forced_branch_may_be_undefined_but_the_chosen_one_may_not(self):
        body = f"{HEAD}let y = if p > zero {{ a / p }} else {{ b }} return y"
        zero = {"zero": np.array([[0]], np.float32)}
        model = build(body, weights=zero)
        result = verify.compare(model, model, cases([0, 0], [1, 0]), auto=False)
        self.assertTrue(result["exact"] and result["branches_complete"])
        self.assertEqual(result["conditions"][0]["forced_undefined"], 1)
        self.assertEqual([s.get("forced_undefined") for s in result["layers"]], [None, None, None, 1, 0])
        other = build(body.replace("a / p", "one / p"), weights=zero)
        found = verify.compare(model, other, cases([0, 0]), auto=False)
        self.assertTrue(found["exact"])  # inf == inf, dlatego osobno działa kontrola struktury.
        self.assertFalse(verify.structure(model, other)["exact"])
        chosen = build(body.replace(">", ">="), weights=zero)
        with self.assertRaisesRegex(ValueError, "NaN lub nieskończoność we wzorcu 'y"):
            verify.compare(chosen, chosen, cases([0, 0]), auto=False)
        # Nieskończoność w środku wybranej gałęzi zatrzymuje, choć wynik sieci jest skończony.
        hidden = build(body.replace(">", ">=").replace("a / p", "let q = a / p tanh(q)"), weights=zero)
        with self.assertRaisesRegex(ValueError, "NaN lub nieskończoność we wzorcu 'q'"):
            verify.compare(hidden, hidden, cases([0, 0]), auto=False)

    def test_forced_nonfinite_difference_is_still_reported(self):
        body = f"{HEAD}let y = if p > zero {{ a / p }} else {{ b }} return y"
        zero = {"zero": np.array([[0]], np.float32)}
        result = verify.compare(build(body, weights=zero), build(body, weights={**zero, "a": -WEIGHTS["a"]}),
                                cases([0, 0]), auto=False)
        self.assertFalse(result["exact"])
        self.assertEqual((result["first_mismatch"]["reference"], result["first_mismatch"]["candidate"]),
                         ("Infinity", "-Infinity"))
        json.dumps(result, allow_nan=False)

    def test_runtime_error_only_in_the_forced_branch(self):
        body = (f"{HEAD}let i = i64(p) let y = if p < two {{ let g = gather(w, i, axis=0) "
                "reshape(g, size) } else { b } return y")
        weights = {"two": np.array([[2]], np.float32), "size": np.array([1, 2], np.int64)}
        model = build(body, weights=weights)
        result = verify.compare(model, model, cases([1, 0], [5, 0]), auto=False)
        self.assertTrue(result["exact"])
        self.assertEqual(result["conditions"][0]["forced_undefined"], 1)
        larger = build(body, weights={**weights, "w": np.ones((8, 2), np.float32)})
        smaller = verify.compare(larger, model, cases([5, 0]), auto=False)
        self.assertFalse(smaller["exact"])
        self.assertEqual((smaller["first_mismatch"]["reference"], smaller["first_mismatch"]["candidate"]),
                         ("value", "error"))
        json.dumps(smaller, allow_nan=False)
        chosen = build(body.replace("<", ">"), weights=weights)
        with self.assertRaisesRegex(ValueError, "Błąd ONNX Runtime dla próby 0"):
            verify.compare(chosen, chosen, cases([5, 0]), auto=False)

    def test_diagnostic_copies_must_agree_with_the_network(self):
        model, run, values = build(), verify._run, cases([.75, .25])

        def broken(place):
            def replacement(active, names, feed, index):
                found = run(active, names, feed, index)
                if names and place in names:
                    i = names.index(place)
                    found = list(found)
                    found[i] = ~found[i] if found[i].dtype == bool else found[i] + 1
                return found
            return patch.object(verify, "_run", replacement)
        with broken("y__if"), self.assertRaisesRegex(ValueError, "nie zgadza się z warunkiem"):
            verify.compare(model, model, values, auto=False)
        with broken("y__then"), self.assertRaisesRegex(ValueError, "Osobno policzona gałąź then"):
            verify.compare(model, model, values, auto=False)

        def failing(active, names, feed, index):
            if names == ["m", "y__else"]:
                raise ValueError("Błąd grafu pomocniczego.")
            return run(active, names, feed, index)
        with patch.object(verify, "_run", failing), self.assertRaisesRegex(ValueError, "Błąd grafu pomocniczego"):
            verify.compare(model, model, cases([.25, .25]), auto=False)

        def marked(active, names, feed, index):
            found = run(active, names, feed, index)
            return [found[0] + 1, *found[1:]] if names and names[0] == "y" and len(names) == 2 else found
        with patch.object(verify, "_run", marked), self.assertRaisesRegex(ValueError, "Kopia ze znacznikiem"):
            verify.compare(model, model, values, auto=False)

    def test_helper_graph_rounds_like_the_real_branch(self):
        """Stała z głównego grafu i liczby f16 dawały w grafie pomocniczym inne ostatnie bity."""
        rng = np.random.default_rng(0)
        w, u = rng.normal(0, 1, (16, 16)).astype(np.float32), rng.uniform(.3, 2, (1, 16)).astype(np.float32)
        samples = rng.normal(0, 1, (12, 1, 16)).astype(np.float32)
        weights = {"big": w, "u": u, "zero": np.array([[0]], np.float32)}
        for start, branch in (("let z = tanh(x) let k = constant(big)", "z @ k"),
                              ("let z = f16(x) let k = f16(big) let q = f16(u)", "let m = z * q let n = m @ k n + q")):
            half = "f16" in start
            body = (f"{start} let p = reducemax(z, axes=[1]) let t = {'f16(zero)' if half else 'zero * zero'} "
                    f"let r = if p > t {{ {branch} }} else {{ neg(z) }} let y = f32(r) return y")
            source, files = program(body, weights, output="[f32; 1, 16]")
            model = build_net(parse_net(source.replace("x: [f32; 1, 2]", "x: [f32; 1, 16]")), files)
            with self.subTest(half=half):
                self.assertTrue(verify.compare(model, model, samples, auto=False)["exact"])

    def test_copies_of_weights_have_a_limit_before_any_session(self):
        model = build()
        size = WEIGHTS["w"].nbytes
        # W każdym z dwóch modeli jedna sesja gałęzi then i dwie gałęzi else.
        work = 2 * (3 * verify.SESSION_WORK + 2 * size)
        with patch.object(verify, "MAX_BRANCH_WEIGHTS", size), patch.object(verify, "MAX_BRANCH_WORK", work):
            self.assertTrue(verify.compare(model, model)["exact"])
        with patch.multiple(verify, MIN_BATCH=1, MAX_BATCH=1, MAX_BRANCH_WORK=5 * work):
            self.assertTrue(verify.compare(model, model, cases(*[[1, 1]] * 5), auto=False)["exact"])
            with self.assertRaisesRegex(ValueError, "zbyt wiele sesji i kopii wag"):
                verify.compare(model, model)  # 16 prób, każda w osobnej porcji.
        for name, limit, pattern in (("MAX_BRANCH_WEIGHTS", size - 1, "osobnej kopii wag"),
                                     ("MAX_BRANCH_WORK", work - 1, "zbyt wiele sesji i kopii wag")):
            with patch.object(verify, name, limit), patch.object(verify, "make_session") as create, \
                    self.assertRaisesRegex(ValueError, pattern):
                verify.compare(model, model)
            create.assert_not_called()

    def test_batches_grow_when_sessions_are_expensive(self):
        """Porcja ma co najmniej 16 prób, jeśli pozwala na to limit, i zawsze co najmniej jedną."""
        side, info = verify._Conditional(build()), ((1, 2), np.dtype(np.float32))
        probe = 2 * sum(verify.ARRAY + size for size in (4, 8, 1, 8, 8, 8, 8)) + 5 * (verify.ARRAY + 8)
        copies = 4 * WEIGHTS["w"].nbytes
        for low, high, expected in ((20, 9, 20), (4, 9, 9), (4, 90, 16), (20, 90, 20), (0, 0, 1)):
            with patch.multiple(verify, MIN_BATCH=low * probe, MAX_BATCH=high * probe):
                self.assertEqual(verify._batch_size(side, side, info, [info], 16), expected)
        # Porcja może zająć tyle, ile zajęłyby wszystkie kopie naraz, ale nie więcej niż limit.
        with patch.multiple(verify, MIN_BATCH=0, MAX_BATCH=0, ARRAY=0):
            for factor, limit, expected in ((1, 1 << 30, 1), (100, 1 << 30, 100 * copies // (2 * 45 + 40)),
                                            (100, 50 * copies, 50 * copies // (2 * 45 + 40))):
                large = verify._Conditional(build())
                large.sizes = {**large.sizes, "w": factor * large.sizes["w"]}
                with patch.object(verify, "MAX_BRANCH_WEIGHTS", limit):
                    self.assertEqual(verify._batch_size(large, large, info, [info], 16), max(
                        expected, sum(large.sizes.values()) // (2 * 45 + 40)))

    def test_cost_counts_every_own_sample_only_for_large_copies(self):
        side, info = verify._Conditional(build()), ((1, 2), np.dtype(np.float32))
        copies = 4 * WEIGHTS["w"].nbytes
        once = copies + 6 * verify.SESSION_WORK
        for weights, accepted in ((copies, True), (copies - 1, False)):
            with patch.multiple(verify, MIN_BATCH=1, MAX_BATCH=1, MAX_BRANCH_WORK=16 * once,
                                MAX_BRANCH_WEIGHTS=weights):
                self.assertEqual(verify._batch_size(side, side, info, [info], 16), 1)
                if accepted:
                    self.assertEqual(verify._batch_size(side, side, info, [info], 1000), 1)
                else:
                    with self.assertRaisesRegex(ValueError, "liczbą prób"):
                        verify._batch_size(side, side, info, [info], 17)

    def test_cost_uses_the_size_in_memory_and_not_in_the_file(self):
        body = f"{HEAD}let i = i64(x) let y = if p > prog {{ let m = i * mask f32(m) }} else {{ x }} return y"
        model = build(body, weights={"mask": np.array([[1]], np.int64)})
        mask = next(t for t in model.graph.initializer if t.name == "mask")
        plain = sorted(verify._Conditional(model).costs())
        mask.ClearField("raw_data")
        mask.int64_data.append(1)
        self.assertEqual(sorted(verify._Conditional(model).costs()), plain)
        self.assertEqual(plain[-1], 8)

    def test_one_copy_of_weights_at_a_time_and_models_stay_unchanged(self):
        """Najwyżej jedna sesja naraz, także po błędzie w gałęzi spoza ścieżki i przy kilku porcjach."""
        body = (f"{HEAD}let i = i64(p) let s = tanh(x) let y = if p < two {{ let g = gather(w, i, axis=0) "
                "reshape(g, size) } else { let m = s @ w relu(m) } let z = if p > two { let m2 = y @ w m2 + a } "
                "else { y } return z")
        model = build(body, weights={"two": np.array([[2]], np.float32), "size": np.array([1, 2], np.int64)})
        saved, create, alive, made = model.SerializeToString(), verify.make_session, [], []

        def tracked(*args, **kwargs):
            self.assertEqual([ref() for ref in alive if ref() is not None], [])
            made.append(None)
            session = create(*args, **kwargs)
            alive.append(weakref.ref(session))
            return session
        results = []
        for batch, sessions in ((1 << 30, 1), (1, 3)):
            with patch.multiple(verify, make_session=tracked, MIN_BATCH=batch, MAX_BATCH=batch):
                results.append(verify.compare(model, model, cases([1, 0], [5, 0], [0, 1]), auto=False))
            # W modelu dwie kopie całej sieci, dwa razy po dwie sesje, dwie dla m2 i jedna dla Identity.
            self.assertEqual(len(made), sessions * 2 * (2 + 4 + 3 + 1))
            made.clear()
        self.assertEqual(*results)
        self.assertTrue(results[0]["exact"] and results[0]["conditions"][0]["forced_undefined"])
        self.assertEqual(model.SerializeToString(), saved)
        broken = build(body.replace("<", ">"), weights={"two": np.array([[2]], np.float32),
                                                        "size": np.array([1, 2], np.int64)})
        with patch.object(verify, "make_session", tracked), self.assertRaisesRegex(ValueError, "dla próby 1"):
            verify.compare(broken, broken, cases([1, 0], [5, 0]), auto=False)

    def test_kept_results_do_not_hold_the_memory_of_a_session(self):
        """Tablica z ORT jest oknem na bufor sesji i trzymałaby kopię wag po jej usunięciu."""
        model, probes = build(), [(0, x(.75, 1)), (1, x(.25, 1))]
        states, failure = verify._Conditional(model).run(probes, True)
        self.assertIsNone(failure)
        for state in states:
            self.assertEqual(set(state.values), {"x", "p", "s", "y__if", "y", "y__then", "m", "y__else"})
            self.assertTrue(all(value.flags.owndata for value in (*state.values.values(), *state.finals)))
        self.assertTrue(all(value.flags.owndata for found in verify._finals(model, probes)[0] for value in found))

    def test_missing_branch_explains_samples_moved_by_optimization(self):
        proof = {"exact": True, "constant_reference": False, "first_mismatch": None, "cases": 2, "user_cases": 2,
                 "conditions": [{"output": "y", "then": 1, "else": 0, "choice_differs": 1, "forced_undefined": 0}]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "m.onnx"
            path.write_bytes(build().SerializeToString())
            args = SimpleNamespace(command="verify", source=path, against=path, cases=None, with_probes=False,
                                   require_branches=True, json=False)
            err = io.StringIO()
            with patch.object(cli, "compare", return_value=proof), contextlib.redirect_stderr(err):
                self.assertEqual(cli.command(args), 2)
        self.assertIn("nie wybrała gałęzi else", err.getvalue())
        self.assertIn("Nie zaliczono 1 prób, w których optymalizacja", err.getvalue())

    def test_first_error_does_not_depend_on_the_order_of_sessions(self):
        """Etap liczy wszystkie próby naraz, a mimo to o wyniku decyduje najwcześniejsza próba."""
        weights = {"two": np.array([[2]], np.float32)}
        model = build(f"{HEAD}let q = log(p) let y = if q > two {{ x }} else {{ x @ w }} return y", weights=weights)
        nan, inf, fine = [-1, 1], [0, 1], [1, 1]
        for rows, pattern in (((fine, nan, inf), "NaN w operandzie 'q' warunku if w próbie 1"),
                              ((fine, inf, nan), "nieskończoność we wzorcu 'q' w próbie 1"),
                              ((inf, [np.nan, 0]), "nieskończoność we wzorcu 'q' w próbie 0"),
                              ((fine, [np.nan, 0], inf), "na wejściu w próbie 1")):
            for batch in (1 << 30, 1):
                with patch.multiple(verify, MIN_BATCH=batch, MAX_BATCH=batch), self.assertRaisesRegex(ValueError, pattern):
                    verify.compare(model, model, cases(*rows), auto=False)
        # Druga sieć psuje się w próbie 0, pierwsza dopiero w próbie 1.
        other = build(f"{HEAD}let i = i64(p) let g = gather(w, i, axis=0) let r = reshape(g, size) "
                      "let y = if p > two { r } else { x } return y",
                      weights={**weights, "size": np.array([1, 2], np.int64)})
        for rows, pattern in ((([5, 1], nan), "Runtime dla próby 0"), ((nan, [5, 1]), "warunku if w próbie 0")):
            with self.assertRaisesRegex(ValueError, pattern):
                verify.compare(model, other, cases(*rows), auto=False)
        run = verify._run

        def failing(place, number):
            def replacement(session, names, feed, index):
                if index == number and (names or [None])[0] == place:
                    raise ValueError(f"Błąd {place} {number}.")
                return run(session, names, feed, index)
            return patch.object(verify, "_run", replacement)
        # Zwykły wynik sieci (None) liczymy na końcu, ale błąd w próbie 0 jest wcześniejszy niż w próbie 1.
        for place in (None, "z", "m"):
            with failing(place, 0), self.assertRaisesRegex(ValueError, f"Błąd {place} 0"):
                other = build(f"{HEAD}let q = log(p) let z = if q <= two {{ let m = x @ w m + a }} else {{ x }} return z",
                              weights=weights)
                verify.compare(other, other, cases(fine, nan), auto=False)

    def test_first_error_of_the_unchanged_networks(self):
        """Zwykłe przebiegi obu sieci też liczymy osobno. Liczy się próba, a potem kolejność sieci."""
        model, finals, values = build(), verify._finals, cases(*[[.75, 1]] * 4)
        for left, right, expected in ((3, 1, "program 1"), (1, 3, "wzorzec 1"), (2, 2, "wzorzec 2"), (None, 0, "program 0")):
            names = iter((("wzorzec", left), ("program", right)))

            def failing(network, probes):
                name, number = next(names)
                found, failure = finals(network, probes)
                return (found[:number], f"Błąd {name} {number}.") if number is not None and number < len(probes) else (
                    found, failure)
            with patch.object(verify, "_finals", failing), self.assertRaisesRegex(ValueError, f"Błąd {expected}"):
                verify.compare(model, model, values, auto=False)

    def test_failed_session_wins_over_a_failed_probe(self):
        model, create = build(f"{HEAD}let q = log(p) let y = if q > prog {{ x }} else {{ x @ w }} return y"), \
            verify.make_session
        for failing, expected in (([1], 1), ([2], 2), ([1, 3], 3), ([1, 4], 4), ([8], 8), ([9, 10], 9)):
            number = 0

            def broken(*args, **kwargs):
                nonlocal number
                number += 1
                if number in failing:
                    raise ValueError(f"Sesja {number}.")
                return create(*args, **kwargs)
            with patch.object(verify, "make_session", broken), self.assertRaisesRegex(ValueError, f"Sesja {expected}\\."):
                verify.compare(model, model, cases([-1, 1]), auto=False)

    def test_choice_changed_by_optimization_counts_for_no_branch(self):
        model, run = build(), verify._Conditional.run

        def flipped(self, *args):
            states, failure = run(self, *args)
            for state in states:
                state.optimized = [not q for q in state.optimized]
            return states, failure
        with patch.object(verify._Conditional, "run", flipped):
            result = verify.compare(model, model, cases([.75, 0], [0, 0]), auto=False)
        self.assertEqual({k: result["conditions"][0][k] for k in ("then", "else", "choice_differs", "complete")},
                         {"then": 0, "else": 0, "choice_differs": 2, "complete": False})
        self.assertTrue(result["exact"])

        def one_side(self, probes, check):
            return (run if check else flipped)(self, probes, check)
        with patch.object(verify._Conditional, "run", one_side):
            result = verify.compare(model, model, cases([.75, 0]), auto=False)
        self.assertFalse(result["exact"])
        self.assertEqual(result["first_mismatch"]["stage"], "choice")

    def test_different_shape_of_the_network_compares_only_the_result(self):
        other = build("let p = gather(x, first, axis=1) let s = tanh(x) let y = if p > prog { let q = relu(s) s + q } "
                      "else { s } return y")
        result = verify.compare(build(), other)
        self.assertFalse(result["layers_compared"] or result["exact"])
        plain = build("let y = tanh(x) return y")
        for pair in ((build(), plain), (plain, build())):
            result = verify.compare(*pair)
            self.assertFalse(result["layers_compared"] or verify.structure(*pair)["exact"])


class CommandTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def aim(self, *args):
        out, err = io.StringIO(), io.StringIO()
        out.reconfigure = err.reconfigure = lambda **kwargs: None
        with patch.object(sys, "argv", ["aim", *map(str, args)]), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            try:
                aim.main()
                code = 0
            except SystemExit as exc:
                code = exc.code or 0
        return code, out.getvalue(), err.getvalue()

    def write(self, body=EARLY, name="p", **kwargs):
        source, files = program(body, **kwargs)
        path = self.folder / f"{name}.aim"
        path.write_text(source.replace("w.safetensors", f"{name}.weights.safetensors"), encoding="utf-8")
        for raw in files.values():
            (self.folder / f"{name}.weights.safetensors").write_bytes(raw)
        return path

    def test_every_command_on_both_artifacts(self):
        path = self.write()
        code, out, _ = self.aim("check", path)
        self.assertEqual((code, out), (0, "OK: net n, operacje: 7, fragmenty graph: 0, funkcje fn: 0.\n"))
        self.assertEqual(self.aim("build", path)[0], 0)
        results = []
        for suffix in (".onnx", ".safetensors"):
            model = path.with_suffix(suffix)
            results.append([self.aim("run", model, "--tensor", json.dumps([[v, 1]]))[:2] for v in (.5, .75)])
            self.assertIn("Greater → If { Identity } else { MatMul → Relu }", self.aim("inspect", model)[1])
            info = json.loads(self.aim("inspect", model, "--json")[1])
            self.assertEqual(info["conditions"], [{"output": "y", "compare": "Greater", "operands": ["p", "prog"],
                                                   "then": ["Identity"], "else": ["MatMul", "Relu"]}])
            self.assertEqual(len(info["operations"]), 7)
            code, out, _ = self.aim("verify", path, "--against", path.with_suffix(".onnx"))
            self.assertEqual(code, 0)
            self.assertIn("Warunek if 'y': próby w then:", out)
        self.assertEqual(*results)
        s = np.tanh(np.array([[.75, 1]], np.float32))
        self.assertTrue(np.allclose(json.loads(results[0][1][1]), s))
        self.assertTrue(np.allclose(json.loads(results[0][0][1]),
                                    np.maximum(np.tanh(np.array([[.5, 1]], np.float32)) @ WEIGHTS["w"], 0)))

    def test_run_follows_onnx_for_nan(self):
        path = self.write(f"{HEAD}let q = log(p) let y = if q > prog {{ a }} else {{ b }} return y")
        self.assertEqual(self.aim("build", path)[0], 0)
        self.assertEqual(json.loads(self.aim("run", path.with_suffix(".onnx"), "--tensor", "[[-1, 0]]")[1]), [[3, 4]])

    def test_missing_coverage_is_written_plainly(self):
        path = self.write()
        self.aim("build", path)
        np.save(self.folder / "c.npy", CompareTests.then_only)
        args = "verify", path, "--against", path.with_suffix(".onnx"), "--cases", self.folder / "c.npy"
        code, out, _ = self.aim(*args)
        self.assertEqual(code, 0)
        self.assertIn("próby w then: 3, w else: 0", out)
        self.assertIn("Brak pełnego pokrycia: żadna próba nie wybrała gałęzi else", out)
        self.assertFalse(json.loads(self.aim(*args, "--json")[1])["verification"]["branches_complete"])

    def test_require_branches(self):
        """0: pełne pokrycie. 2: brak próby w gałęzi. 1: różnica, także przy braku próby."""
        path = self.write()
        self.aim("build", path)
        model = path.with_suffix(".onnx")

        def verify_with(rows, *extra, source=path, against=model):
            np.save(self.folder / "c.npy", cases(*rows))
            return self.aim("verify", source, "--against", against, "--cases", self.folder / "c.npy", *extra)
        both, then, other = ([.75, .25], [.25, 1]), ([.75, .25], [1, -1]), ([.25, 1], [0, 1])
        code, out, err = verify_with(both, "--require-branches")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out, verify_with(both)[1])
        for rows, side in ((then, "else"), (other, "then")):
            message = f"Warunek if 'y': żadna próba nie wybrała gałęzi {side}"
            self.assertEqual(verify_with(rows)[0], 0)
            code, out, err = verify_with(rows, "--require-branches")
            self.assertEqual((code, out), (2, ""))
            self.assertIn(message, err)
            # Raport JSON ma wszystko to co bez opcji, zmienia się tylko ocena.
            code, out, err = verify_with(rows, "--require-branches", "--json")
            report, usual = json.loads(out), json.loads(verify_with(rows, "--json")[1])
            self.assertEqual((code, err, report["ok"], usual["ok"]), (2, "", False, True))
            self.assertIn(message, report.pop("error"))
            self.assertEqual({**report, "ok": True}, usual)
            self.assertFalse(report["verification"]["branches_complete"])
        # Próby automatyczne dodane do własnych uzupełniają pokrycie.
        self.assertEqual(verify_with(then, "--require-branches", "--with-probes")[0], 0)
        changed = self.write(name="q", weights={"w": WEIGHTS["w"] * 2})
        for rows in (both, then):
            code, out, err = verify_with(rows, "--require-branches", source=changed)
            self.assertEqual((code, out), (1, ""))
            self.assertIn("różni się", err)
            code, out, _ = verify_with(rows, "--require-branches", "--json", source=changed)
            self.assertEqual((code, json.loads(out)["ok"]), (1, False))
        # Ta sama liczba w obu gałęziach. Różni się tylko struktura, a then nie ma próby.
        same = self.write(f"{HEAD}let s = tanh(x) let y = if p > prog {{ s }} else {{ s * one }} return y", name="s")
        moved = self.write(f"{HEAD}let s = tanh(x) let y = if p > prog {{ s }} else {{ one * s }} return y", name="m")
        self.aim("build", same)
        code, _, err = verify_with(other, "--require-branches", source=moved, against=same.with_suffix(".onnx"))
        self.assertEqual(code, 1)
        self.assertIn("struktura", err)

    def test_require_branches_with_many_conditions_and_a_constant_result(self):
        path = self.write(f"{HEAD}let y = if p > prog {{ x }} else {{ x * one }} let q = tanh(p) "
                          "let z = if q > one1 { y } else { y + a } return z",
                          weights={"one1": np.array([[1]], np.float32)})
        self.aim("build", path)
        args = "verify", path, "--against", path.with_suffix(".onnx"), "--require-branches", "--cases"
        np.save(self.folder / "c.npy", CompareTests.then_only)
        code, _, err = self.aim(*args, self.folder / "c.npy")
        self.assertEqual(code, 2)
        self.assertIn("'y': żadna próba nie wybrała gałęzi else", err)
        self.assertIn("'z': żadna próba nie wybrała gałęzi then", err)
        np.save(self.folder / "c.npy", cases([1, 2]))
        code, _, err = self.aim(*args, self.folder / "c.npy")
        self.assertEqual(code, 2)
        self.assertIn("wynik stały", err)
        self.assertIn("'y': żadna próba nie wybrała gałęzi else", err)

    def test_require_branches_changes_nothing_without_if(self):
        path = self.write("let y = tanh(x) return y")
        self.aim("build", path)
        args = "verify", path, "--against", path.with_suffix(".onnx")
        for extra in ((), ("--json",)):
            self.assertEqual(self.aim(*args, *extra), self.aim(*args, *extra, "--require-branches"))
        self.assertEqual(self.aim(*args, "--require-branches")[0], 0)
        np.save(self.folder / "c.npy", cases([1, 2]))
        code, _, err = self.aim(*args, "--cases", self.folder / "c.npy", "--require-branches")
        self.assertEqual((code, err), (2, "Wzorzec daje wynik stały na całej próbie. Sprawdzenie nierozstrzygające.\n"))
        # Bez wzorca, dla programu innego niż net i w convert opcja jest odrzucana, a nie pomijana.
        self.assertEqual(self.aim("verify", path, "--require-branches")[0], 2)
        plain = self.folder / "zwykly.aim"
        plain.write_text("source text = \"a\"\n", encoding="utf-8")
        for extra in ((), ("A 1 2",)):
            code, _, err = self.aim("verify", plain, *extra, "--require-branches")
            self.assertEqual((code, err), (2, "aim: --require-branches działa tylko dla programu net z "
                                              "--against MODEL.onnx.\n"))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.aim("convert", path.with_suffix(".onnx"), "--require-branches")[0], 2)

    def test_changed_else_weight_fails_the_command(self):
        path = self.write()
        self.aim("build", path)
        other = self.write(name="q", weights={"w": WEIGHTS["w"] * 2})
        np.save(self.folder / "c.npy", CompareTests.then_only)
        code, _, err = self.aim("verify", other, "--against", path.with_suffix(".onnx"), "--cases",
                                self.folder / "c.npy")
        self.assertEqual(code, 1)
        self.assertIn('"branch": "else"', err)

    def test_convert_writes_the_condition_back(self):
        body = (f"{HEAD}let s = tanh(x) let y = if p >= prog {{ s }} else {{ let m = s @ w let r = relu(m) r + m }} "
                "let z = if p == prog { relu(y) } else { y * one } return z")
        path = self.write(body)
        self.aim("build", path)
        code, out, err = self.aim("convert", path.with_suffix(".onnx"), "-o", self.folder / "k.aim")
        self.assertEqual(code, 0, err)
        text = (self.folder / "k.aim").read_text(encoding="utf-8")
        for part in ("if p >= prog {\n        s\n    } else {\n        let m = s @ w\n        let r = relu(m)\n        r + m\n    }",
                     "if p == prog { relu(y) } else { y * one }"):
            self.assertIn(part, text)
        self.assertIn("górna granica", out)
        report = json.loads((self.folder / "k.report.json").read_text(encoding="utf-8"))
        self.assertEqual((report["native_ops"], report["total_ops"], report["auxiliary_ops"]), (11, 11, 1))
        self.assertTrue(report["memory"]["both_branches_counted"])
        self.assertEqual(report["names"]["r"], "r")
        self.assertEqual(self.aim("verify", self.folder / "k.aim", "--against", path.with_suffix(".onnx"))[0], 0)
        self.assertEqual(self.aim("build", self.folder / "k.aim")[0], 0)
        for option in ("--names", "--names-template"):
            code, _, err = self.aim("convert", path.with_suffix(".onnx"), "-o", self.folder / "l.aim", option,
                                    self.folder / "n.json")
            self.assertEqual(code, 2)
            self.assertIn("nie wydziela jeszcze funkcji fn", err)

    def test_identity_after_a_local_let_survives_every_command(self):
        """Dawniej zapis skracał identity(m) do m, więc działanie znikało, a build i convert odmawiały."""
        for branch in ("{ let m = relu(s) identity(m) } else { s }", "{ s } else { let m = s @ w identity(m) }"):
            source, files = program(f"{HEAD}let s = tanh(x) let y = if p > prog {branch} return y")
            net = parse_net(source)
            self.assertEqual(parse_net(format_net(net)), net)
            self.assertIn("identity(m)", format_net(net))
            model = build_net(net, files)
            rebuilt = translate(model, "t")[2]
            self.assertTrue(verify.structure(model, rebuilt)["exact"])
        path = self.write(f"{HEAD}let s = tanh(x) let y = if p > prog {{ let m = relu(s) identity(m) }} else {{ s }} return y")
        self.assertEqual(self.aim("build", path)[0], 0)
        self.assertEqual(self.aim("convert", path.with_suffix(".onnx"), "-o", self.folder / "k.aim")[0], 0)
        self.assertEqual(self.aim("verify", path.with_suffix(".safetensors"), "--against", path.with_suffix(".onnx"))[0], 0)

    def test_convert_takes_a_foreign_model_with_other_names_and_a_fragment(self):
        def value(name): return helper.make_tensor_value_info(name, T.FLOAT, [1, 1, 2])
        other = helper.make_graph([helper.make_node("Conv", ["/x.1", "k"], ["conv out"], kernel_shape=[1]),
                                   helper.make_node("Relu", ["conv out"], ["let"])], "e", [], [value("let")])
        then = helper.make_graph([helper.make_node("Identity", ["/x.1"], ["t/1"])], "t", [], [value("t/1")])
        nodes = [helper.make_node("ReduceMax", ["/x.1"], ["1"], keepdims=0), helper.make_node("Less", ["1", "0"], ["2"]),
                 helper.make_node("If", ["2"], ["wynik koncowy"], then_branch=then, else_branch=other)]
        graph = helper.make_graph(nodes, "g", [value("/x.1")], [value("wynik koncowy")],
                                  [numpy_helper.from_array(np.ones((1, 1, 1), np.float32) * 2, "k"),
                                   numpy_helper.from_array(np.array(.5, np.float32), "0")])
        path = self.folder / "obcy.onnx"
        path.write_bytes(helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)]).SerializeToString())
        code, out, err = self.aim("convert", path)
        self.assertEqual(code, 0, err)
        text = (self.folder / "obcy-net.aim").read_text(encoding="utf-8")
        self.assertIn("graph conv1(", text)
        self.assertRegex(text, r"let conv_out = conv1\(\w+, k\)\n        relu\(conv_out\)")
        self.assertEqual(self.aim("convert", path, "--strict", "-o", self.folder / "s.aim")[0], 2)

    def test_static_peak_keeps_captured_values_until_the_end_of_the_condition(self):
        # m trafia tylko do pierwszego działania gałęzi, ale ORT trzyma je do końca If.
        big = np.ones((1, 1000), np.float32)
        source, files = program(f"{HEAD}let m = p * big let y = if p > prog {{ reducemax(m, axes=[1]) }} else "
                                "{ let s = reducemean(m, axes=[1]) let e = s * big let f = tanh(e) "
                                "reducemax(f, axes=[1]) } return y", {"big": big}, output="[f32; 1, 1]")
        info = translate(build_net(parse_net(source), files), "t")[3]
        self.assertGreaterEqual(info["memory"]["peak_live_activation_bytes"], 3 * big.nbytes)
        self.assertEqual(info["native_weights_bytes"], info["weights_bytes"])

    def test_static_balance_counts_weights_seen_only_in_a_branch(self):
        source, files = program()
        model = build_net(parse_net(source), files)
        _, blobs, rebuilt, info = translate(model, "t")
        self.assertEqual(info["weights_bytes"], sum(WEIGHTS[k].nbytes for k in ("w", "prog", "first")))
        self.assertEqual(info["native_weights_bytes"], info["weights_bytes"])
        self.assertEqual({t.name for t in rebuilt.graph.initializer}, {"w", "prog", "first"})
        self.assertIsInstance(parse_net(_).steps[-1], If)

    def test_guide_shows_what_the_commands_really_do(self):
        """Polecenia z rozdziału o if wykonujemy po kolei. Blok text po nich to pełny wynik na ekranie."""
        root = Path(__file__).resolve().parents[1]
        page = (root / "docs" / "onnx-net-23.md").read_text(encoding="utf-8")
        section = page.split("\n## Warunek if\n")[1].split("\n## ")[0]
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.folder)
        blocks = re.findall(r"^```([\w-]+)\n(.*?)^```$", section, re.S | re.M)
        shown, codes, checked = None, [], 0
        for kind, text in blocks:
            if kind == "aim-net":
                self.assertEqual(text, (root / "examples" / "net" / "glosnosc.aim").read_text(encoding="utf-8"))
                Path("glosnosc.aim").write_text(text, encoding="utf-8")
            elif kind == "python":
                exec(text, {})
            elif kind == "sh":
                found = [self.aim(*shlex.split(line)[1:]) for line in text.splitlines()]
                codes += [code for code, _, _ in found]
                shown = "".join(out + err for _, out, err in found)
            else:
                self.assertEqual((kind, text), ("text", shown))
                checked += 1
        self.assertEqual((codes, checked), ([0, 0, 0, 0, 2], 3))


if __name__ == "__main__":
    unittest.main()
