"""Kilka wyjść w zwykłym net: składnia, odmowy, porównanie każdego wyjścia, nazwy, raporty i polecenia."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper
import onnxruntime as ort
from safetensors.numpy import load_file, save

import aim
from aim_lang.net import cli
from aim_lang.net.branches import dependent
from aim_lang.net.build import build_net, validate_model
from aim_lang.net.convert import port_names, translate
from aim_lang.net.limits import DEFAULT
from aim_lang.net.origin import compare_origin
from aim_lang.net.syntax import MAX_OUTPUTS, format_net, parse_net
from aim_lang.net.verify import compare, structure


node = helper.make_node
F, I = T.FLOAT, T.INT64
ONE_OUTPUT_KEYS = {"final", "constant_reference", "classes_checked", "class_mismatches"}


def floats(*shape, seed=0):
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)


def network(nodes, shape, outputs, weights=None, *, described=(), opset=17, source="x"):
    """Sieć o wejściu x. outputs to nazwy z kształtem albo z parą kształt, typ."""
    def info(name, kind):
        shape, dtype = kind if isinstance(kind, tuple) else (kind, F)
        return helper.make_tensor_value_info(name, dtype, shape)
    graph = helper.make_graph(nodes, "siec", [info(source, shape)], [info(*item) for item in outputs.items()],
                              [numpy_helper.from_array(np.asarray(value), name) for name, value in (weights or {}).items()],
                              value_info=[info(*item) for item in dict(described).items()])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8)


def heads(names=("a", "b"), size=3, **extra):
    """Wspólny początek i głowa o tym samym kształcie na każdą nazwę."""
    nodes, weights = [node("Tanh", ["x"], ["h"])], {}
    for i, name in enumerate(names):
        weights[f"w{i}"] = floats(4, size, seed=i)
        nodes.append(node("MatMul", ["h", f"w{i}"], [name]))
    return network(nodes, [1, 4], {name: [1, size] for name in names}, weights, **extra)


def renamed(model, names):
    """Ta sama sieć z innymi nazwami wyjść, także wewnątrz grafu."""
    result = onnx.ModelProto.FromString(model.SerializeToString())
    for n in result.graph.node:
        n.input[:] = [names.get(v, v) for v in n.input]
        n.output[:] = [names.get(v, v) for v in n.output]
    for v in result.graph.output:
        v.name = names.get(v.name, v.name)
    return result


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def choice():
    """Warunek if jako jedno z wyjść, a wynik sprzed if jako drugie."""
    then = helper.make_graph([node("Relu", ["h"], ["p"])], "then", [], [helper.make_tensor_value_info("p", F, [1, 3])])
    other = helper.make_graph([node("Neg", ["h"], ["m"]), node("Abs", ["m"], ["q"])], "else", [],
                              [helper.make_tensor_value_info("q", F, [1, 3])])
    return network([node("MatMul", ["x", "w"], ["h"]), node("ReduceMax", ["x"], ["top"], keepdims=0),
                    node("Greater", ["top", "limit"], ["test"]),
                    node("If", ["test"], ["c"], then_branch=then, else_branch=other)],
                   [1, 4], {"h": [1, 3], "c": [1, 3]}, {"w": floats(4, 3), "limit": np.float32(1)})


def blocks(outputs):
    """Cztery powtórzenia tego samego fragmentu z innymi wagami. convert robi z nich fn."""
    nodes, weights, last = [], {}, "x"
    for i in range(4):
        weights[f"w{i}"], weights[f"c{i}"] = floats(4, 4, seed=i), floats(4, seed=i)
        nodes += [node("MatMul", [last, f"w{i}"], [f"m{i}"]), node("Add", [f"m{i}", f"c{i}"], [f"s{i}"]),
                  node("Tanh", [f"s{i}"], [f"t{i}"]), node("Mul", [f"t{i}", f"t{i}"], [f"q{i}"]),
                  node("Add", [f"q{i}", last], [f"r{i}"])]
        last = f"r{i}"
    return network(nodes, [1, 4], {name: [1, 4] for name in outputs}, weights)


class Output(io.StringIO):
    def reconfigure(self, **kwargs):
        pass


class Commands(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.model, self.program = self.root / "model.onnx", self.root / "siec.aim"

    def cli(self, *args, code=0):
        out, err = Output(), Output()
        argv = ["aim", *map(str, args)]
        with patch.object(sys, "argv", argv), redirect_stdout(out), redirect_stderr(err):
            with self.assertRaises(SystemExit) as result:
                aim.main()
        self.assertEqual(result.exception.code or 0, code, (argv, out.getvalue(), err.getvalue()))
        return json.loads(out.getvalue()) if "--json" in args else out.getvalue() + err.getvalue()

    def save(self, model):
        onnx.save(model, self.model)
        for path in self.root.glob("siec*"):
            path.unlink()

    def convert(self, model, *args, code=0):
        self.save(model)
        return self.cli("convert", self.model, "-o", self.program, *args, code=code)

    def verify(self, *args, code=0):
        return self.cli("verify", self.program, "--against", self.model, *args, code=code)

    def refused(self, model, *args):
        """Odmowa z kodem 2: jedno zdanie, bez śladu z bibliotek i bez zapisanych plików."""
        message = self.convert(model, *args, code=2)
        self.assertEqual(list(self.root.glob("siec*")), [])
        lines = [line for line in message.strip().splitlines() if not line.startswith("Nie sprawdzono na Twoich")]
        self.assertEqual(len(lines), 1, message)
        self.assertNotIn("Traceback", message)
        return message

    def text(self):
        return self.program.read_text(encoding="utf-8")

    def change(self, old, new, count=1):
        """Popraw program, pilnując liczby trafień."""
        text = self.text()
        self.assertEqual(text.count(old), count, text)
        self.program.write_text(text.replace(old, new), encoding="utf-8", newline="\n")

    def header(self, names):
        """Zmień nazwy wyjść programu bez zmiany obliczeń."""
        text = self.text()
        for i, old in enumerate(names):
            text = re.sub(rf"(?<![\w.]){re.escape(old)}(?!\w|\()", f"@{i}@", text)
        for i, new in enumerate(names.values()):
            text = text.replace(f"@{i}@", new)
        self.program.write_text(text, encoding="utf-8", newline="\n")

    def same_numbers(self, model, seed=3, count=20, **dims):
        """Zbudowany program daje te same bity na każdym wyjściu. Liczymy tu sami, bez verify."""
        self.cli("build", self.program)
        left, right = session(model), session(onnx.load(self.program.with_suffix(".onnx")))
        shape = [d.dim_value or dims[d.dim_param] for d in model.graph.input[0].type.tensor_type.shape.dim]
        rng = np.random.default_rng(seed)
        for _ in range(count):
            x = (rng.normal(size=shape) * 10.0 ** rng.integers(-2, 3)).astype(np.float32)
            expected = left.run(None, {left.get_inputs()[0].name: x})
            found = right.run(None, {right.get_inputs()[0].name: x})
            self.assertEqual([(v.dtype, v.shape, v.tobytes()) for v in expected],
                             [(v.dtype, v.shape, v.tobytes()) for v in found])


START = "opset 17 ir 8 net n(x: [f32; 1, 4]) -> "


class SyntaxTests(unittest.TestCase):
    def refused(self, source, *parts):
        with self.assertRaises(ValueError) as caught:
            parse_net(source)
        for part in parts:
            self.assertIn(part, str(caught.exception))

    def test_order_types_and_formatting(self):
        net = parse_net(START + "([f32; 1, 4], [i64; 1]) { let a = relu(x) let b = argmax(x, axis=1, keepdims=0) "
                                "return (a, b) }")
        self.assertEqual([(p.name, p.dtype, p.shape) for p in net.outputs], [("a", "f32", (1, 4)), ("b", "i64", (1,))])
        text = format_net(net)
        self.assertIn(") -> ([f32; 1, 4], [i64; 1]) {", text)
        self.assertIn("    return (a, b)\n", text)
        self.assertEqual(parse_net(text), net)
        other = parse_net(START + "([i64; 1], [f32; 1, 4]) { let a = relu(x) let b = argmax(x, axis=1, keepdims=0) "
                                  "return (b, a) }")
        self.assertEqual([p.name for p in other.outputs], ["b", "a"])

    def test_one_output_has_no_parentheses(self):
        net = parse_net(START + "[f32; 1, 4] { let y = relu(x) return y }")
        self.assertEqual(len(net.outputs), 1)
        self.assertIn(") -> [f32; 1, 4] {", format_net(net))
        self.assertIn("    return y\n", format_net(net))
        self.refused(START + "([f32; 1, 4]) { let y = relu(x) return y }", "bez nawiasów", "-> [f32; 1, 4]")
        self.refused(START + "[f32; 1, 4] { let y = relu(x) return (y) }", "bez nawiasów", "return y")

    def test_number_of_names_and_types_must_match(self):
        two, body = "([f32; 1, 4], [f32; 1, 4])", "{ let a = relu(x) let b = tanh(x) return "
        parse_net(START + two + body + "(a, b) }")
        for end in ("a }", "(a) }", "() }"):
            with self.subTest(end):
                self.refused(START + two + body + end, "return")
        self.refused(START + two + "{ let a = relu(x) let b = tanh(x) let c = exp(x) return (a, b, c) }", "typy 2 wyjść", "3")
        self.refused(START + "[f32; 1, 4]" + body + "(a, b) }", "typ jednego wyjścia", "-> (")
        self.refused(START + two + body + "(a, a) }", "'a'", "dwa razy")
        self.refused(START + two + body + "(a, brak) }", "brak")
        self.refused(START + "()" + body + "a }", "co najmniej jedno wyjście")
        self.refused(START + "()" + body + "() }", "co najmniej jedno wyjście")

    def test_limit_of_outputs(self):
        def source(count):
            lets = " ".join(f"let a{i} = relu(x)" for i in range(count))
            return (START + f"({', '.join(['[f32; 1, 4]'] * count)}) {{ {lets} "
                            f"return ({', '.join(f'a{i}' for i in range(count))}) }}")
        self.assertEqual(MAX_OUTPUTS, 256)
        model = build_net(parse_net(source(256)), {})
        self.assertEqual(len(model.graph.output), 256)
        self.refused(source(257), "najwyżej 256")
        self.refused(START + "([f32; 1, 4], [f32; 1, 4]) { let a = relu(x) return (" + ", ".join(["a"] * 2) + ") }", "dwa razy")
        self.refused(START + "(" + ", ".join(["[f32; 1, 4]"] * 257) + ") { let a = relu(x) return (a) }", "najwyżej 256")
        lets = " ".join(f"let a{i} = relu(x)" for i in range(257))
        self.refused(START + f"([f32; 1, 4], [f32; 1, 4]) {{ {lets} return ({', '.join(f'a{i}' for i in range(257))}) }}",
                     "najwyżej 256")

    def test_functions_and_branches_still_give_one_result(self):
        fn = "opset 17 ir 8 fn f(a: [f32; 1, 4]) -> {} {{ let b = relu(a) {} }} net n(x: [f32; 1, 4]) -> [f32; 1, 4] {{ " \
             "let y = f(x) return y }}"
        parse_net(fn.format("[f32; 1, 4]", "return b"))
        self.refused(fn.format("([f32; 1, 4], [f32; 1, 4])", "let c = tanh(a) return (b, c)"))
        self.refused(fn.format("[f32; 1, 4]", "return (b)"))
        branch = START + "[f32; 1, 4] {{ let p = reduce_max(x, keepdims=0) let q = reduce_min(x, keepdims=0) let y = if p > q {{ relu(x) }} " \
                         "else {{ {} }} return y }}"
        parse_net(branch.format("tanh(x)"))
        self.refused(branch.format("let a = tanh(x) (a, a)"))

    def test_name_from_a_branch_is_not_an_output(self):
        source = START + "([f32; 1, 4], [f32; 1, 4]) {{ let p = reduce_max(x, keepdims=0) let q = reduce_min(x, keepdims=0) let y = if p > q {{ " \
                         "let m = tanh(x) relu(m) }} else {{ x }} return (y, {}) }}"
        self.refused(source.format("m"), "m")


class RefusalTests(Commands):
    """Te sieci przechodzą onnx.checker, a ONNX Runtime je uruchamia. AIM ma odmówić z jasnym powodem."""

    def runs_in_ort(self, model):
        onnx.checker.check_model(model, full_check=True)
        session(model).run(None, {"x": np.ones((1, 4), np.float32)})

    def base(self, extra=(), outputs=("a", "b"), weights=None):
        model = heads()
        graph = model.graph
        graph.node.extend(extra)
        graph.initializer.extend(numpy_helper.from_array(v, k) for k, v in (weights or {}).items())
        kinds = {"x": [1, 4], "a": [1, 3], "b": [1, 3], "w0": [4, 3], "h": [1, 4]}
        del graph.output[:]
        graph.output.extend(helper.make_tensor_value_info(name, F, kinds[name]) for name in outputs)
        return model

    def test_unbroken_network_is_accepted(self):
        self.runs_in_ort(self.base())
        self.convert(self.base())
        self.convert(self.base(outputs=("a", "b", "h")))  # Wynik użyty dalej może być wyjściem.

    def test_input_given_directly(self):
        model = self.base(outputs=("a", "b", "x"))
        self.runs_in_ort(model)
        message = self.refused(model)
        self.assertIn("'x'", message)
        self.assertIn("wprost wejście sieci", message)

    def test_the_same_output_twice(self):
        model = self.base(outputs=("a", "b", "a"))
        with self.assertRaises(ValueError) as caught:
            validate_model(model)
        self.assertIn("'a'", str(caught.exception))
        self.assertIn("dwa razy", str(caught.exception))
        self.assertIn("dwa razy", self.refused(model))

    def test_weight_given_directly(self):
        model = self.base(outputs=("a", "b", "w0"))
        self.runs_in_ort(model)
        message = self.refused(model)
        self.assertIn("'w0'", message)
        self.assertIn("wprost waga", message)

    def test_weight_given_directly_in_a_program(self):
        self.convert(self.base())
        self.change("-> ([f32; 1, 3], [f32; 1, 3])", "-> ([f32; 1, 3], [f32; 1, 3], [f32; 4, 3])")
        self.change("return (a, b)", "return (a, b, w0)")
        for action in ("check", "build"):
            self.assertIn("waga", self.cli(action, self.program, code=1))
        self.change("return (a, b, w0)", "return (a, b, x)")
        self.change("[f32; 4, 3]) {", "[f32; 1, 4]) {")
        self.assertIn("wprost wejście sieci", self.cli("check", self.program, code=1))

    def test_weight_used_only_in_return(self):
        raw = save({"w": floats(1, 4)})
        (self.root / "w.safetensors").write_bytes(raw)
        source = (f'opset 17 ir 8 weights "w.safetensors" sha256 "{cli.digest(raw)}" weight w: [f32; 1, 4] net n(x: [f32; 1, 4]) '
                  "-> ([f32; 1, 4], [f32; 1, 4]) { let a = tanh(x) let b = identity(w) return (a, b) }")
        self.program.write_text(source, encoding="utf-8")
        self.cli("check", self.program)
        self.program.write_text(source.replace(" let b = identity(w)", "").replace("(a, b)", "(a, w)"), encoding="utf-8")
        self.assertIn("'w' to wprost waga", self.cli("check", self.program, code=1))

    def test_condition_of_an_if(self):
        self.convert(choice())
        model = choice()
        model.graph.output.append(helper.make_tensor_value_info("test", T.BOOL, []))
        self.runs_in_ort(model)
        message = self.refused(model)
        self.assertIn("'test'", message)
        self.assertIn("warunkiem If", message)

    def test_no_outputs(self):
        self.assertIn("ten model ONNX nie ma żadnego", self.refused(self.base(outputs=())))
        with self.assertRaisesRegex(ValueError, "co najmniej jednego wyjścia"):
            validate_model(self.base(outputs=()))

    def test_more_than_the_limit(self):
        def many(count):
            return network([node("Relu", ["x"], [f"y{i}"]) for i in range(count)], [1, 4],
                           {f"y{i}": [1, 4] for i in range(count)})
        report = self.convert(many(256), "--json")
        self.assertEqual(len(report["outputs"]), 256)
        self.runs_in_ort(many(257))
        message = self.refused(many(257))
        self.assertIn("256", message)
        self.assertIn("257", message)

    def test_second_input(self):
        model = self.base([node("Identity", ["z"], ["zz"])])
        model.graph.input.append(helper.make_tensor_value_info("z", F, [1]))
        self.assertIn("net wymaga jednego wejścia.", self.refused(model))
        del model.graph.output[1:]
        self.assertIn("net wymaga jednego wejścia i jednego wyjścia.", self.refused(model))

    def test_output_that_only_exists_in_a_branch(self):
        model = choice()
        model.graph.output.append(helper.make_tensor_value_info("m", F, [1, 3]))
        with self.assertRaisesRegex(ValueError, "'m' nie tworzy żadne działanie"):
            validate_model(model)
        self.refused(model)

    def test_unused_operation_next_to_several_outputs(self):
        self.refused(self.base([node("Relu", ["h"], ["zbędne"])]))


class CompareTests(Commands):
    def models(self, *args, **kwargs):
        """Oryginał i osobna kopia do zepsucia. Kopia przed zepsuciem jest zgodna."""
        model = validate_model(heads(*args, **kwargs))
        copy = onnx.ModelProto.FromString(model.SerializeToString())
        self.assertTrue(structure(model, copy)["exact"])
        report = compare(model, copy)
        self.assertTrue(report["exact"])
        self.assertEqual([item["position"] for item in report["finals"]], list(range(len(model.graph.output))))
        return model, copy

    def test_change_only_in_the_last_output(self):
        model, copy = self.models(("a", "b", "c"))
        weight = copy.graph.initializer[2]
        value = numpy_helper.to_array(weight).copy()
        value[1, 2] = np.nextafter(value[1, 2], np.float32(9))
        weight.CopyFrom(numpy_helper.from_array(value, weight.name))
        found = structure(model, copy)["first_mismatch"]
        self.assertEqual(found["reason"], "weights")
        report = compare(model, copy)
        self.assertFalse(report["exact"])
        self.assertEqual([item["exact"] for item in report["finals"]], [True, True, False])
        self.assertEqual((report["first_mismatch"]["output"], report["first_mismatch"]["output_name"]), (2, "c"))

    def test_two_outputs_of_the_same_shape_exchanged(self):
        model, copy = self.models()
        first, second = (onnx.ValueInfoProto.FromString(v.SerializeToString()) for v in copy.graph.output)
        copy.graph.output[0].CopyFrom(second)
        copy.graph.output[1].CopyFrom(first)
        found = structure(model, copy)
        self.assertFalse(found["exact"])
        self.assertEqual((found["first_mismatch"]["output"], found["first_mismatch"]["output_name"]), (0, "a"))
        report = compare(model, copy)
        self.assertFalse(report["exact"])
        self.assertTrue(all(layer["exact"] for layer in report["layers"]))
        self.assertEqual([item["exact"] for item in report["finals"]], [False, False])
        self.assertEqual((report["first_mismatch"]["stage"], report["first_mismatch"]["output_name"]), ("final", "a"))

    def test_exchanged_results_in_a_program(self):
        self.convert(heads())
        self.verify()
        self.change("return (a, b)", "return (b, a)")
        report = self.verify("--json", code=1)
        self.assertFalse(report["ok"])
        self.assertFalse(report["structure"]["exact"])
        self.assertEqual(len(report["swapped_ports"]), 2)

    def test_number_and_shape_of_outputs(self):
        model, copy = self.models(("a", "b", "c"))
        other = validate_model(heads(("a", "b")))
        with self.assertRaisesRegex(ValueError, "3, a program 2"):
            compare(model, other)
        self.assertFalse(structure(model, other)["exact"])
        wide = validate_model(heads(("a", "b", "c"), size=5))
        with self.assertRaisesRegex(ValueError, "wyjścia 0.*'a'"):
            compare(model, wide)
        self.convert(heads(("a", "b", "c")))
        self.change("([f32; 1, 3], [f32; 1, 3], [f32; 1, 3])", "([f32; 1, 3], [f32; 1, 3])")
        self.change("return (a, b, c)", "return (a, b)")
        self.verify(code=2)  # Brakujące wyjście zostawia działanie, które niczemu nie służy.

    def test_program_without_one_of_the_outputs(self):
        """Wyjście użyte dalej można zgubić bez zbędnych działań, więc pilnuje tego liczba wyjść."""
        model = network([node("Tanh", ["x"], ["a"]), node("Relu", ["a"], ["b"])], [1, 4], {"a": [1, 4], "b": [1, 4]})
        self.convert(model)
        self.verify()
        self.change("([f32; 1, 4], [f32; 1, 4])", "[f32; 1, 4]")
        self.change("return (a, b)", "return b")
        self.cli("check", self.program)
        self.assertIn("liczba wyjść", self.verify(code=2).lower())

    def test_one_output_constant_although_it_depends_on_data(self):
        """Inne wyjścia się zmieniają, ale to nie dowodzi niczego o tym jednym."""
        def source(limit):
            return network([node("Tanh", ["x"], ["a"]), node("Max", ["x", "limit"], ["m"]), node("Relu", ["m"], ["stałe"])],
                           [1, 4], {"a": [1, 4], "stałe": [1, 4]}, {"limit": np.float32(limit)})
        self.convert(source(.5))
        message = self.convert(source(1e9), code=2)
        self.assertEqual(list(self.root.glob("siec*")), [])
        self.assertIn("'stałe'", message)
        self.assertIn("zależy od danych", message)
        self.assertIn("nierozstrzygające", message)
        # Własne dane, które ruszają to wyjście, rozstrzygają sprawę.
        cases = self.root / "dane.npy"
        np.save(cases, np.float32([[[2e9, 0, 0, 0]], [[1, 2, 3, 4]]]))
        report = self.cli("convert", self.model, "-o", self.program, "--cases", cases, "--json")
        self.assertEqual([item["constant_reference"] for item in report["verification"]["finals"]], [False, False])
        report = self.verify("--json", code=2)
        self.assertFalse(report["ok"])
        self.assertIn("'stałe'", report["error"])

    def test_output_independent_of_the_input(self):
        nodes = [node("Tanh", ["x"], ["a"]), node("Identity", ["w"], ["wersja"]), node("Add", ["w", "v"], ["suma"]),
                 node("Constant", [], ["numer"], value=numpy_helper.from_array(np.int64([7])))]
        model = network(nodes, [1, 4], {"wersja": [2], "a": [1, 4], "suma": [2], "numer": ([1], I)},
                        {"w": floats(2), "v": floats(2, seed=1)})
        text = self.convert(model)
        self.assertIn("nie zależą od wejścia: 'wersja', 'suma', 'numer'", text + self.verify())
        report = self.verify("--json")
        self.assertEqual(report["independent_outputs"], [{"position": 0, "name": "wersja"}, {"position": 2, "name": "suma"},
                                                         {"position": 3, "name": "numer"}])
        self.assertEqual([item["constant_reference"] for item in report["verification"]["finals"]], [True, False, True, True])
        self.same_numbers(model)
        # Zła wartość takiego wyjścia to zwykła różnica, a nie brak rozstrzygnięcia.
        weights = self.root / "siec.weights.safetensors"
        arrays = load_file(weights)
        old = cli.digest(weights.read_bytes())
        arrays["w"] = np.nextafter(arrays["w"], np.float32(9))
        raw = save(arrays)
        weights.write_bytes(raw)
        self.change(old, cli.digest(raw))
        report = self.verify("--json", code=1)
        self.assertFalse(report["ok"])
        self.assertFalse(report["verification"]["finals"][0]["exact"])

    def test_no_output_depends_on_the_input(self):
        model = network([node("Identity", ["w"], ["a"]), node("Neg", ["w"], ["b"])], [1, 4], {"a": [2], "b": [2]},
                        {"w": floats(2)})
        message = self.refused(model)
        self.assertRegex(message, "wejści")

    def test_dependence_is_read_from_the_graph(self):
        """Wynik x - x jest zawsze zerem, ale zależy od wejścia, więc próby niczego tu nie dowodzą."""
        model = network([node("Tanh", ["x"], ["a"]), node("Sub", ["x", "x"], ["zero"])], [1, 4], {"a": [1, 4], "zero": [1, 4]})
        self.assertEqual(dependent(model.graph), {"x", "a", "zero"})
        self.assertIn("'zero'", self.refused(model))
        graph = choice().graph
        self.assertLessEqual({"h", "test", "c", "p", "q"}, dependent(graph))
        fixed = [node("Identity", ["w"], ["p"])], [node("Neg", ["w"], ["q"])]
        ends = [helper.make_graph(nodes, "g", [], [helper.make_tensor_value_info(nodes[0].output[0], F, [1, 3])])
                for nodes in fixed]
        graph.node[-1].CopyFrom(node("If", ["test"], ["c"], then_branch=ends[0], else_branch=ends[1]))
        found = dependent(graph)
        self.assertIn("c", found)  # Przez sam warunek.
        self.assertNotIn("p", found)
        graph = choice().graph
        graph.node[-1].input[0] = "stały"
        self.assertIn("c", dependent(graph))  # Przez same gałęzie.

    def test_classes_are_counted_for_each_output(self):
        model, copy = self.models(("a", "b"))
        weight = copy.graph.initializer[1]
        weight.CopyFrom(numpy_helper.from_array(-numpy_helper.to_array(weight), weight.name))
        report = compare(model, copy)
        self.assertEqual([item["classes_checked"] for item in report["finals"]], [True, True])
        self.assertEqual(report["finals"][0]["class_mismatches"], 0)
        self.assertGreater(report["finals"][1]["class_mismatches"], 0)
        mixed = network([node("Tanh", ["x"], ["a"]), node("ArgMax", ["x"], ["k"], axis=1)], [1, 4],
                        {"a": [1, 4], "k": ([1, 1], I)})
        report = compare(validate_model(mixed), validate_model(mixed))
        self.assertEqual([(item["classes_checked"], item["class_mismatches"]) for item in report["finals"]],
                         [(True, 0), (False, None)])

    def test_first_mismatch_is_the_earliest_sample(self):
        """Druga głowa różni się już w pierwszej próbie, a pierwsza dopiero w późniejszej."""
        model = validate_model(network([node("Relu", ["x"], ["a"]), node("Tanh", ["x"], ["b"])], [1, 2],
                                       {"a": [1, 2], "b": [1, 2]}))
        other = validate_model(network([node("Abs", ["x"], ["a"]), node("Neg", ["x"], ["b"])], [1, 2],
                                       {"a": [1, 2], "b": [1, 2]}))
        cases = np.float32([[[1, 2]], [[-1, 2]]])
        report = compare(model, other, cases, auto=False)
        self.assertEqual([item["exact"] for item in report["finals"]], [False, False])
        first = report["first_mismatch"]
        self.assertEqual((first["index"], first["output"], first["output_name"]), (0, 1, "b"))

    def test_layer_difference_names_the_output_it_reaches_later(self):
        """Działanie różni się od pierwszej próby, a do wyjścia różnica dociera dopiero w drugiej."""
        def source(kind):
            return validate_model(network([node("Tanh", ["x"], ["a"]), node(kind, ["x"], ["m"]), node("Relu", ["m"], ["b"])],
                                          [1, 1], {"a": [1, 1], "b": [1, 1]}))
        cases = np.float32([[[1]], [[-1]]])
        self.assertTrue(compare(source("Neg"), source("Neg"), cases, auto=False)["exact"])
        report = compare(source("Neg"), source("Sigmoid"), cases, auto=False)
        self.assertEqual((report["first_mismatch"]["stage"], report["first_mismatch"]["output_name"]), ("layer", "b"))
        report = compare(source("Identity"), source("Neg"), np.float32([[[0]], [[-1]]]), auto=False)
        self.assertEqual((report["first_mismatch"]["stage"], report["first_mismatch"]["output"]), ("layer", 1))
        report = compare(source("Softmax"), source("Abs"), np.float32([[[1]], [[-2]]]), auto=False)
        self.assertEqual(report["first_mismatch"]["output_name"], "b")

    def test_name_that_onnx_runtime_makes_up_in_a_branch(self):
        """ONNX Runtime łączy MatMul i Add na f16 i dopisuje w gałęzi własną nazwę, nie patrząc, czy jest wolna.

        Różnica jest dopiero dla wejść powyżej 1000, więc 16 prób jej nie widzi.
        """
        bad = "InsertedPrecisionFreeCast_gemm_input_reshape_arg"

        def source(name, outputs):
            value = lambda v, shape: helper.make_tensor_value_info(v, F, shape)
            then = helper.make_graph(
                [node("MatMul", ["half", "w"], ["m"]), node("Add", ["m", "b"], ["q"]), node("Cast", ["q"], ["c"], to=F),
                 node("Reshape", [name, "full"], ["t"]), node("Add", ["c", "t"], ["p"])], "then", [], [value("p", [2, 3, 4])])
            other = helper.make_graph([node("Reshape", [name, "full"], ["r"])], "else", [], [value("r", [2, 3, 4])])
            half = lambda *shape: floats(*shape).astype(np.float16)
            return network(
                [node("Cast", ["x"], ["half"], to=T.FLOAT16), node("Sub", ["x", "limit"], ["d"]), node("Relu", ["d"], ["over"]),
                 node("Cast", ["half"], ["back"], to=F), node("Add", ["back", "over"], ["sum"]),
                 node("Reshape", ["sum", "flat"], [name]), node("ReduceMax", ["x"], ["top"], keepdims=0),
                 node("Greater", ["top", "zero"], ["test"]), node("If", ["test"], ["y"], then_branch=then, else_branch=other),
                 *([node("Neg", ["x"], ["z"])] if outputs > 1 else [])],
                [2, 3, 4], {v: [2, 3, 4] for v in ("y", "z")[:outputs]},
                {"w": half(4, 4), "b": half(4), "limit": np.float32(1000), "zero": np.float32(0), "flat": np.int64([6, 4]),
                 "full": np.int64([2, 3, 4])})
        x = np.ones((2, 3, 4), np.float32)
        x[1, 2, 3] = 3000
        for outputs in (1, 2):
            with self.subTest(outputs=outputs):
                good = source("zwykla", outputs)
                self.convert(good)
                self.verify()
                self.same_numbers(good)
                self.program.write_text(re.sub(r"\bzwykla\b", bad, self.text()), encoding="utf-8")
                for suffix in (".onnx", ".safetensors"):
                    self.program.with_suffix(suffix).unlink()
                self.cli("build", self.program)
                built = onnx.load(self.program.with_suffix(".onnx"))
                y = [session(m).run(["y"], {"x": x})[0].tobytes() for m in (good, built)]
                # Gdy ta wersja ONNX Runtime liczy poprawnie, program też jest dobry i AIM może go przyjąć.
                if y[0] != y[1]:
                    self.assertIn("inaczej optymalizuje", self.verify(code=2))
                    self.assertIn("inaczej optymalizuje", self.refused(source("/" + bad, outputs)))


class NameTests(Commands):
    def swapped(self, names, order, code=1):
        """Program z convert ma dobre nazwy. Potem wyjścia dostają nazwy w podanej kolejności."""
        model = heads(names)
        self.convert(model)
        report = self.verify("--json")
        self.assertEqual(report["swapped_ports"], [])
        given = [line for line in self.text().splitlines() if line.startswith("    return (")][0]
        given = re.findall(r"[^(), ]+", given)[1:]
        self.assertEqual(given, [port_names(model.graph)[name] for name in names])
        self.header(dict(zip(given, (given[i] if isinstance(i, int) else i for i in order), strict=True)))
        report = self.verify("--json", code=code)
        self.assertTrue(report["verification"]["exact"])
        self.assertTrue(report["structure"]["exact"])
        self.assertEqual(report["ok"], not code)
        return report

    def test_two_exchanged(self):
        report = self.swapped(("zamiar", "obiekt"), (1, 0))
        self.assertEqual(report["swapped_ports"], [
            {"port": "output", "position": 0, "reference": "zamiar", "program": "obiekt", "belongs_to": 1},
            {"port": "output", "position": 1, "reference": "obiekt", "program": "zamiar", "belongs_to": 0}])
        self.assertEqual(report["renamed_ports"], [])
        self.assertIn("Zamienione nazwy wyjść", report["error"])
        message = self.verify(code=1)
        self.assertIn("'obiekt'", message)
        self.assertNotIn("Zgodna struktura", message)

    def test_three_in_a_circle(self):
        report = self.swapped(("a", "b", "c"), (1, 2, 0))
        self.assertEqual([item["belongs_to"] for item in report["swapped_ports"]], [1, 2, 0])

    def test_names_with_dots(self):
        report = self.swapped(("present.0.key", "present.0.value"), (1, 0))
        self.assertEqual([item["program"] for item in report["swapped_ports"]], ["present_0_value", "present_0_key"])

    def test_names_equal_after_correction(self):
        names = ("a.b", "a/b", "a_b")
        self.assertEqual(len(set(port_names(heads(names).graph).values())), 4)  # Trzy wyjścia i wejście.
        self.assertEqual(port_names(heads(names).graph)["a_b"], "a_b")
        for order in ((1, 0, 2), (2, 1, 0), (0, 2, 1), (1, 2, 0), (2, 0, 1)):
            with self.subTest(order):
                report = self.swapped(names, order)
                self.assertEqual([item["position"] for item in report["swapped_ports"]],
                                 [i for i, place in enumerate(order) if i != place])

    def test_one_taken_name_is_enough(self):
        report = self.swapped(("a", "b"), ("b", "nowa"))
        self.assertEqual([item["position"] for item in report["swapped_ports"]], [0])
        self.assertEqual(report["renamed_ports"], [{"port": "output", "position": 1, "reference": "b", "program": "nowa"}])

    def test_new_name_is_only_a_warning(self):
        report = self.swapped(("a", "b"), (0, "nowa"), code=0)
        self.assertEqual(report["swapped_ports"], [])
        self.assertEqual(report["renamed_ports"], [{"port": "output", "position": 1, "reference": "b", "program": "nowa"}])
        self.assertIn("Zmieniona nazwa wyjścia: 'b' → 'nowa'", self.verify())

    def test_original_name_of_another_output_in_an_onnx_file(self):
        """Plik ONNX może mieć nazwy z kropkami, więc liczy się także nazwa oryginalna."""
        names = ("present.0.key", "present.0.value")
        model = heads(names)
        self.save(model)
        other = self.root / "drugi.onnx"
        onnx.save(model, other)
        self.cli("verify", other, "--against", self.model)
        onnx.save(renamed(model, dict(zip(names, ("present_0_key", "present_0_value")))), other)
        report = self.cli("verify", other, "--against", self.model, "--json")
        self.assertEqual(len(report["renamed_ports"]), 2)
        for wrong in (names[::-1], ("present_0_value", "present_0_key")):
            onnx.save(renamed(model, dict(zip(names, wrong))), other)
            report = self.cli("verify", other, "--against", self.model, "--json", code=1)
            self.assertEqual(len(report["swapped_ports"]), 2)

    def test_name_of_the_input_is_not_compared_with_outputs(self):
        model = heads(("a", "b"))
        self.convert(model)
        self.header({"x": "nowe", "a": "x"})
        report = self.verify("--json")
        self.assertEqual(report["swapped_ports"], [])
        self.assertEqual([(item["port"], item["position"], item["program"]) for item in report["renamed_ports"]],
                         [("input", 0, "nowe"), ("output", 0, "x")])

    def test_rule_never_applies_to_one_output(self):
        self.convert(heads(("a",)))
        self.header({"x": "a", "a": "x"})
        report = self.verify("--json")
        self.assertTrue(report["ok"])
        self.assertNotIn("swapped_ports", report)
        self.assertEqual(set(report["renamed_ports"]), {"input", "output"})

    def test_exchanged_names_with_different_shapes(self):
        """Nazwy stoją na cudzych miejscach, a kształty się różnią. Liczb nie da się porównać, ale powód jest jasny."""
        model = network([node("Tanh", ["x"], ["a"]), node("MatMul", ["x", "w"], ["b"])], [1, 4], {"a": [1, 4], "b": [1, 3]},
                        {"w": floats(4, 3)})
        self.convert(model)
        self.verify()
        self.change("([f32; 1, 4], [f32; 1, 3])", "([f32; 1, 3], [f32; 1, 4])")
        self.change("return (a, b)", "return (b, a)")
        report = self.verify("--json", code=1)
        self.assertFalse(report["ok"])
        self.assertIsNone(report["verification"])
        self.assertEqual([item["belongs_to"] for item in report["swapped_ports"]], [1, 0])
        message = self.verify(code=1)
        self.assertIn("Zamienione nazwy wyjść", message)
        self.assertIn("Niezgodny kształt lub typ wyjścia 0", message)

    def test_network_result_and_inner_names_give_way_to_outputs(self):
        """Wynik w środku sieci nie może zabrać nazwy, którą po poprawieniu dostaje wyjście."""
        model = network([node("Tanh", ["x"], ["a_b"]), node("Relu", ["a_b"], ["a.b"]), node("Exp", ["a_b"], ["x/y"])],
                        [1, 4], {"a.b": [1, 4], "x/y": [1, 4]})
        report = self.convert(model, "--json")
        self.assertEqual((report["names"]["a.b"], report["names"]["x/y"]), ("a_b", "x_y"))
        self.assertNotEqual(report["names"]["a_b"], "a_b")
        self.same_numbers(model)


class ReportTests(Commands):
    def test_old_fields_disappear_and_lists_replace_them(self):
        model = heads(("a", "b.1"))
        report = self.convert(model, "--json")
        self.assertEqual(report["outputs"], ["a", "b.1"])
        self.assertNotIn("output", report)
        proof = report["verification"]
        self.assertFalse(ONE_OUTPUT_KEYS & proof.keys())
        self.assertEqual([(v["position"], v["reference"], v["candidate"]) for v in proof["finals"]],
                         [(0, "a", "a"), (1, "b.1", "b_1")])
        for item in proof["finals"]:
            self.assertLessEqual({"exact", "constant_reference", "classes_checked", "class_mismatches"}, item.keys())
        self.assertEqual(report["independent_outputs"], [])
        saved = json.loads(self.program.with_suffix(".report.json").read_text("utf-8"))
        self.assertEqual(saved["verification"]["finals"], proof["finals"])

    def test_one_output_keeps_its_report(self):
        report = self.convert(heads(("a",)), "--json")
        self.assertEqual(report["output"], "a")
        self.assertLessEqual(ONE_OUTPUT_KEYS, report["verification"].keys())
        self.assertFalse({"outputs", "swapped_ports", "independent_outputs"} & report.keys())
        self.assertNotIn("finals", report["verification"])
        self.assertEqual(report["renamed_ports"], {})
        found = self.cli("inspect", self.program, "--json")
        self.assertIsInstance(found["output"], dict)
        self.assertNotIn("outputs", found)

    def test_descriptions_name_the_port(self):
        model = heads(("a", "b"))
        model.graph.input[0].doc_string = "obraz"
        model.graph.output[1].doc_string = "drugi"
        model.graph.output[1].type.tensor_type.shape.dim[0].denotation = "DATA_BATCH"
        model.graph.doc_string = "graf"
        text = self.convert(model)
        self.assertIn("output 'b'.doc_string", text)
        report = self.verify("--json")
        self.assertEqual(report["missing_metadata"]["fields"], [
            *(["graph.doc_string"] if "graph.doc_string" in report["missing_metadata"]["fields"] else []),
            {"port": "input", "position": 0, "name": "x", "field": "doc_string"},
            {"port": "output", "position": 1, "name": "b", "field": "doc_string"},
            {"port": "output", "position": 1, "name": "b", "field": "denotation"}])

    def test_run_and_inspect(self):
        model = network([node("Tanh", ["x"], ["a"]), node("ArgMax", ["x"], ["k"], axis=1)], [1, 4],
                        {"a": [1, 4], "k": ([1, 1], I)})
        self.convert(model)
        source = "[[0, 3, 1, -1]]"
        found = json.loads(self.cli("run", self.program, "--tensor", source))
        self.assertEqual(list(found), ["a", "k"])
        self.assertEqual(found["k"], [[1]])
        full = self.cli("run", self.program, "--tensor", source, "--json")
        self.assertEqual([(v["name"], v["dtype"], v["shape"]) for v in full["outputs"]],
                         [("a", "f32", [1, 4]), ("k", "i64", [1, 1])])
        self.assertEqual(full["outputs"][0]["output"], found["a"])
        self.assertNotIn("output", full)
        info = self.cli("inspect", self.program, "--json")
        self.assertEqual(info["outputs"], [{"name": "a", "dtype": "f32", "shape": [1, 4]},
                                           {"name": "k", "dtype": "i64", "shape": [1, 1]}])
        self.assertNotIn("output", info)
        self.assertEqual(self.cli("inspect", self.program).count("output "), 2)

    def test_run_names_the_output_with_a_wrong_number(self):
        # Próby mają liczby do 255, więc exp daje w nich nieskończoność. Program zapisujemy bez porównania.
        self.program.write_text(format_net(parse_net(
            START + "([f32; 1, 4], [f32; 1, 4]) { let a = tanh(x) let duza = exp(x) return (a, duza) }")), encoding="utf-8")
        self.cli("run", self.program, "--tensor", "[[0, 1, 2, 3]]")
        message = self.cli("run", self.program, "--tensor", "[[0, 1, 2, 300]]", code=1)
        self.assertIn("'duza'", message)
        self.assertIn("nieskończoność", message)

    def test_weight_used_only_by_the_second_output(self):
        model = heads(("a", "b"))
        one = self.convert(heads(("a",)), "--json")
        two = self.convert(model, "--json")
        size = 4 * 3 * 4
        for key in ("weights_bytes", "unique_weights_bytes"):
            self.assertEqual(two["memory"][key], one["memory"][key] + size)

        def numbers(report):
            return {key: value for key, value in report.items() if "weight" in key and isinstance(value, int)}
        self.assertEqual(set(numbers(one)), set(numbers(two)))
        self.assertEqual(two["native_weights_bytes"], one["native_weights_bytes"] + size)
        self.assertEqual(two["native_weights_bytes"], two["weights_bytes"])
        # Waga przepisana wprost na drugie wyjście też należy do obliczeń AIM, a nie do fragmentu graph.
        model = network([node("Tanh", ["x"], ["a"]), node("Identity", ["w"], ["b"])], [1, 4], {"a": [1, 4], "b": [1, 3]},
                        {"w": floats(1, 3)})
        report = self.convert(model, "--json")
        self.assertEqual((report["native_weights_bytes"], report["weights_bytes"]), (12, 12))

    def test_activation_peak_keeps_every_output(self):
        """Oba wyniki żyją do końca, więc szczyt obejmuje je razem."""
        model = network([node("Tanh", ["x"], ["a"]), node("Relu", ["x"], ["m"]), node("Exp", ["m"], ["n"]),
                         node("Sigmoid", ["n"], ["b"])], [1, 4], {"a": [1, 4], "b": [1, 4]})
        alone = network(model.graph.node[1:], [1, 4], {"b": [1, 4]})
        _, _, _, last = translate(validate_model(alone), "siec")
        for names in (("a", "b"), ("b", "a")):
            both = network(model.graph.node, [1, 4], {name: [1, 4] for name in names})
            _, _, _, report = translate(validate_model(both), "siec")
            self.assertEqual(report["memory"]["peak_live_activation_bytes"],
                             last["memory"]["peak_live_activation_bytes"] + 16)


class OperationTests(Commands):
    def accepted(self, model, *args, **dims):
        bind = [part for name, size in dims.items() for part in ("--dim", f"{name}={size}")]
        report = self.convert(model, *bind, *args, "--json")
        self.assertTrue(report["ok"])
        self.verify(*bind)
        self.same_numbers(model, **dims)
        return report

    def test_shapes_from_the_laboratory(self):
        """Te same kształty i działania co w trzech prawdziwych sieciach, ale z losowymi wagami."""
        for size, widths in ((330, (13, 15, 6)), (96, (6, 4, 5, 5)), (384, (12, 5, 1))):
            nodes = [node("MatMul", ["x", "w"], ["m"]), node("Add", ["m", "c"], ["s"]), node("Relu", ["s"], ["h"])]
            weights = {"w": floats(size, 32, seed=size), "c": floats(32)}
            for i, width in enumerate(widths):
                weights |= {f"g{i}": floats(32, width, seed=i), f"d{i}": floats(width, seed=i)}
                last = i == len(widths) - 1
                nodes.append(node("Gemm", ["h", f"g{i}", f"d{i}"], [f"z{i}" if last else f"y{i}"]))
                if last:
                    nodes.append(node("Sigmoid", [f"z{i}"], [f"y{i}"]))
            rows, dims = (["N"], {"N": 3}) if size == 384 else ([1], {})
            model = network(nodes, [*rows, size], {f"y{i}": [*rows, width] for i, width in enumerate(widths)}, weights)
            with self.subTest(size):
                report = self.accepted(model, **dims)
                self.assertEqual(len(report["verification"]["finals"]), len(widths))
                if dims:
                    self.assertEqual(len(report["original"]["finals"]), 3)
                    self.assertEqual(len(report["original"]["untouched"]["plain"]), 3)
                    self.assertNotIn("final", report["original"])

    def test_output_used_further(self):
        model = network([node("Tanh", ["x"], ["a"]), node("MatMul", ["a", "w"], ["b"]), node("Relu", ["b"], ["c"])],
                        [1, 4], {"c": [1, 3], "a": [1, 4], "b": [1, 3]}, {"w": floats(4, 3)})
        self.accepted(model)

    def test_output_inside_a_repeated_fragment(self):
        """Fragment powtarza się, ale wynik z jego środka jest wyjściem, więc nie może zniknąć w fn."""
        self.convert(blocks(["r3"]))
        self.assertRegex(self.text(), r"(?m)^fn ")
        for outputs in (["r3", "r1"], ["r3", "s1"], ["r3", "m0", "q2"], ["t0", "t1", "t2", "t3", "r3"]):
            with self.subTest(outputs):
                self.accepted(blocks(outputs))
                text = self.text()
                self.assertIn(f"return ({', '.join(outputs)})", text)
                if len(outputs) == 2:
                    self.assertRegex(text, r"(?m)^fn ")
                body = text[text.index("\nnet "):]
                for name in outputs:
                    self.assertRegex(body, rf"let {name} = ")

    def test_if_as_one_of_the_outputs(self):
        report = self.accepted(choice())
        self.assertEqual([item["reference"] for item in report["verification"]["finals"]], ["h", "c"])
        cases = self.root / "dane.npy"
        np.save(cases, np.float32([[[2, 0, 0, 0]], [[0, 0, 0, 0]]]))
        report = self.verify("--cases", cases, "--require-branches", "--json")
        self.assertEqual(report["verification"]["user_cases"], 2)

    def test_changed_output_next_to_an_if(self):
        """Porównanie z if idzie osobną drogą. Ono też musi zauważyć zmianę w ostatnim wyjściu."""
        model = validate_model(choice())
        model.graph.node.append(node("Tanh", ["h"], ["last"]))
        model.graph.output.append(helper.make_tensor_value_info("last", F, [1, 3]))
        model = validate_model(model)
        copy = onnx.ModelProto.FromString(model.SerializeToString())
        report = compare(model, copy)
        self.assertTrue(report["exact"])
        self.assertEqual(len(report["finals"]), 3)
        copy.graph.node[-1].op_type = "Sigmoid"
        report = compare(model, copy)
        self.assertEqual([item["exact"] for item in report["finals"]], [True, True, False])
        self.assertEqual(report["first_mismatch"]["output_name"], "last")

    def test_outputs_of_different_types(self):
        model = network([node("Cast", ["x"], ["d"], to=T.DOUBLE), node("ArgMax", ["x"], ["k"], axis=1),
                         node("Cast", ["x"], ["f"], to=T.FLOAT16)],
                        [1, 4], {"d": ([1, 4], T.DOUBLE), "k": ([1, 1], I), "f": ([1, 4], T.FLOAT16)})
        report = self.accepted(model)
        self.assertEqual([item["classes_checked"] for item in report["verification"]["finals"]], [True, False, True])

    def test_conversion_options(self):
        model = blocks(["r3", "s1"])
        self.accepted(model)
        self.assertRegex(self.text(), r"(?m)^fn ")
        self.accepted(model, "--flat")
        self.assertNotRegex(self.text(), r"(?m)^fn ")
        template = self.root / "nazwy.json"
        self.cli("convert", self.model, "--names-template", template)
        names = json.loads(template.read_text("utf-8"))
        names["functions"][0]["name"] = "moj_blok"
        template.write_text(json.dumps(names), encoding="utf-8")
        self.accepted(model, "--names", template)
        self.assertRegex(self.text(), r"(?m)^fn moj_blok\(")
        self.assertIn("return (r3, s1)", self.text())
        cases = self.root / "dane.npy"
        np.save(cases, floats(5, 1, 4))
        report = self.convert(model, "--cases", cases, "--json")
        self.assertEqual(report["verification"]["user_cases"], 5)
        self.assertEqual([item["exact"] for item in report["verification"]["finals"]], [True, True])

    def test_finished_bundle(self):
        self.convert(heads(("a", "b")))
        self.cli("build", self.program)
        source, bundle = "[[0, 1, 2, 3]]", self.program.with_suffix(".safetensors")
        self.assertEqual(self.cli("run", bundle, "--tensor", source, "--json"),
                         self.cli("run", self.program, "--tensor", source, "--json"))
        self.assertEqual(len(self.cli("inspect", bundle, "--json")["outputs"]), 2)
        for file in (bundle, self.program.with_suffix(".onnx")):
            self.cli("verify", file, "--against", self.model)

    def test_formatting_keeps_the_program(self):
        self.convert(heads(("a", "b")))
        self.assertEqual(format_net(parse_net(self.text())), self.text())


class SizeTests(Commands):
    """--dim z kilkoma wyjściami."""

    def source(self, extra=(), outputs=None, weights=None):
        nodes = [node("MatMul", ["x", "w"], ["a"]), node("Tanh", ["x"], ["b"]), *extra]
        return network(nodes, ["N", 4], {"a": ["N", 3], "b": ["N", 4], **(outputs or {})},
                       {"w": floats(4, 3), **(weights or {})})

    def refused(self, *args):
        message = super().refused(self.source(*args), "--dim", "N=3")
        self.assertIn("zależy tylko od rozmiaru wejścia", message)
        return message

    def test_unbroken_network_is_accepted(self):
        for size in (1, 3):
            report = self.convert(self.source(), "--dim", f"N={size}", "--json")
            self.assertTrue(report["ok"])
            self.verify("--dim", f"N={size}")
            self.same_numbers(self.source(), N=size)
        self.assertEqual([(v["position"], v["reference"]) for v in report["original"]["finals"]], [(0, "a"), (1, "b")])
        self.assertEqual(len(report["original"]["untouched"]["optimized"]), 2)
        text = self.verify("--dim", "N=3")
        self.assertIn("wyjście 'b'", text)
        self.verify("--dim", "N=2", code=2)

    def test_any_output_that_depends_only_on_the_size(self):
        shape = node("Shape", ["x"], ["s"])
        self.assertIn("'s'", self.refused([shape], {"s": ([2], I)}))
        # Ułamek z rozmiaru i działanie spoza listy nie są liczone z góry, a i tak nie zależą od danych.
        self.assertIn("'f'", self.refused([shape, node("Cast", ["s"], ["f"], to=F)], {"f": [2]}))
        self.assertIn("'r'", self.refused([shape, node("Cast", ["s"], ["f"], to=F), node("Relu", ["f"], ["r"])], {"r": [2]}))
        self.assertIn("'e'", self.refused([shape, node("Expand", ["v", "s"], ["e"])], {"e": ["N", 4]}, {"v": floats(1, 1)}))
        self.assertIn("'r'", self.refused([node("Relu", ["x"], ["q"]), node("Shape", ["q"], ["s"]),
                                           node("Cast", ["s"], ["r"], to=F)], {"r": [2]}))

    def test_size_mixed_with_data_is_accepted(self):
        extra = [node("Shape", ["x"], ["s"]), node("Cast", ["s"], ["f"], to=F), node("ReduceSum", ["x", "ax"], ["t"]),
                 node("Div", ["t", "f"], ["u"])]
        model = self.source(extra, {"u": [1, 2]}, {"ax": np.int64([0, 1])})
        report = self.convert(model, "--dim", "N=3", "--json")
        self.assertTrue(report["ok"])
        self.same_numbers(model, N=3)

    def test_output_independent_of_the_input(self):
        model = self.source([node("Identity", ["v"], ["wersja"])], {"wersja": [2]}, {"v": floats(2)})
        report = self.convert(model, "--dim", "N=3", "--json")
        self.assertEqual(report["independent_outputs"], [{"position": 2, "name": "wersja"}])
        # Rozmiar wagi AIM liczy z góry, więc po działaniu zostaje sama waga. Następne działanie to zmienia.
        for kind in ("Shape", "Size"):
            shape = [1] if kind == "Shape" else []
            model = self.source([node(kind, ["v"], ["s"])], {"s": (shape, I)}, {"v": floats(2)})
            self.assertIn("'s' to stała liczona z rozmiaru wagi", Commands.refused(self, model, "--dim", "N=3"))
            model = self.source([node(kind, ["v"], ["s"]), node("Cast", ["s"], ["f"], to=F)], {"f": shape}, {"v": floats(2)})
            report = self.convert(model, "--dim", "N=3", "--json")
            self.assertEqual(report["independent_outputs"], [{"position": 2, "name": "f"}])

    def test_difference_with_the_original_names_the_output(self):
        self.convert(self.source(), "--dim", "N=3")
        self.verify("--dim", "N=3")
        real = cli.resize

        def broken(*args, **kwargs):
            """Wersja do tłumaczenia i program mają ten sam błąd. Widzi go tylko oryginał."""
            sized = real(*args, **kwargs)
            sized.model.graph.node[1].op_type = "Sigmoid"
            return sized
        self.change("tanh(x)", "sigmoid(x)")
        with patch.object(cli, "resize", broken), patch.object(cli, "check_structure", lambda *args: {}):
            report = self.verify("--dim", "N=3", "--json", code=1)
        self.assertTrue(report["verification"]["exact"])
        found = report["original"]
        # Bez porównania wyników pośrednich różnicę musi pokazać samo drugie wyjście.
        sized = broken({"N": 3}, self.source(), DEFAULT)
        program = onnx.ModelProto.FromString(sized.model.SerializeToString())
        self.assertFalse(compare_origin(sized, program, None, True, False)["exact"])
        sized = real({"N": 3}, self.source(), DEFAULT)
        program = onnx.ModelProto.FromString(sized.model.SerializeToString())
        self.assertTrue(compare_origin(sized, program, None, True, False)["exact"])
        self.assertEqual([item["exact"] for item in found["finals"]], [True, False])
        self.assertEqual([item["exact"] for item in found["untouched"]["plain"]], [True, False])
        self.assertFalse(found["exact"])
        self.assertEqual((found["finals"][1]["first_mismatch"]["output"], found["finals"][1]["first_mismatch"]["output_name"]),
                         (1, "b"))


class GuideTests(Commands):
    def test_guide_shows_what_the_commands_really_do(self):
        """Polecenia z rozdziału o kilku wyjściach wykonujemy po kolei. Blok text to pełny wynik na ekranie."""
        root = Path(__file__).resolve().parents[1]
        page = (root / "docs" / "onnx-net-23.md").read_text(encoding="utf-8")
        section = page.split("\n## Kilka wyjść\n")[1].split("\n## ")[0]
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        shown, checked = None, 0
        for kind, text in re.findall(r"^```([\w-]+)\n(.*?)^```$", section, re.S | re.M):
            if kind == "aim-net":
                self.assertEqual(text, (root / "examples" / "net" / "pomiar.aim").read_text(encoding="utf-8"))
                Path("pomiar.aim").write_text(text, encoding="utf-8")
                swapped = text.replace("szczyt", "@").replace("srednia", "szczyt").replace("@", "srednia")
                Path("zamiana.aim").write_text(swapped, encoding="utf-8")
            elif kind == "sh":
                shown = "".join(self.cli(*shlex.split(line)[1:]) for line in text.splitlines())
            elif text.startswith("Zamienione nazwy"):
                self.assertIn(text, self.cli("verify", "zamiana.aim", "--against", "pomiar.onnx", code=1))
                checked += 1
            else:
                self.assertEqual((kind, text), ("text", shown))
                checked += 1
        self.assertEqual(checked, 3)


if __name__ == "__main__":
    unittest.main()
