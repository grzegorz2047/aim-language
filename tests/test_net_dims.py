"""Podawanie wymiarów w --dim: od zapisu opcji do porównania z nietkniętym oryginałem."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

import aim
from aim_lang.net import cli, sizes
from aim_lang.net.convert import load_reference
from aim_lang.net.limits import DEFAULT, Limits
from aim_lang.net.origin import check_structure, compare_origin
from aim_lang.net.sizes import resize
from aim_lang.net.verify import make_session


node, info = helper.make_node, helper.make_tensor_value_info


def floats(*shape, seed=0):
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)


def network(nodes, shape, output, weights=None, described=(), *, kind=T.FLOAT, result=T.FLOAT, opset=17):
    graph = helper.make_graph(nodes, "siec", [info("x", kind, shape)], [info("y", result, output)],
                              [numpy_helper.from_array(np.asarray(value), name)
                               for name, value in (weights or {}).items()], value_info=list(described))
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8)


def sequence():
    """Zmienna liczba przykładów i zmienna długość."""
    return network([node("MatMul", ["x", "w"], ["h"]), node("Tanh", ["h"], ["t"]), node("Mul", ["t", "s"], ["y"])],
                   ["batch", "seq_len", 4], ["batch", "seq_len", 3], {"w": floats(4, 3), "s": np.float32(.37)})


def fixed_length():
    """Wymiar ma nazwę, ale sieć działa tylko dla 32."""
    return network([node("Add", ["x", "w"], ["y"])], ["batch", "seq_len"], ["batch", "seq_len"],
                   {"w": floats(1, 32)})


def choice():
    """Warunek if z nieustalonymi wymiarami w obu gałęziach."""
    then = helper.make_graph([node("Relu", ["h"], ["a"])], "then", [], [info("a", T.FLOAT, ["n", "k"])])
    other = helper.make_graph([node("Neg", ["h"], ["m"]), node("Abs", ["m"], ["b"])], "else", [],
                              [info("b", T.FLOAT, None)], value_info=[info("m", T.FLOAT, [None, 3])])
    return network([node("MatMul", ["x", "w"], ["h"]), node("ReduceMax", ["x"], ["top"], keepdims=0),
                    node("Greater", ["top", "limit"], ["test"]),
                    node("If", ["test"], ["c"], then_branch=then, else_branch=other),
                    node("Add", ["c", "h"], ["y"])],
                   ["N", 4], ["N", 3], {"w": floats(4, 3), "limit": np.float32(5)})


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
        self.assertEqual(result.exception.code, code, (argv, out.getvalue(), err.getvalue()))
        return json.loads(out.getvalue()) if "--json" in args else out.getvalue() + err.getvalue()

    def save(self, model):
        onnx.save(model, self.model)

    def dims(self, **values):
        return [part for name, size in values.items() for part in ("--dim", f"{name}={size}")]

    def convert(self, model, *args, code=0, **values):
        self.save(model)
        for path in self.root.glob("siec*"):
            path.unlink()
        return self.cli("convert", self.model, "-o", self.program, *self.dims(**values), *args, code=code)

    def refused(self, model, *args, **values):
        """Odmowa z kodem 2, bez śladu z bibliotek i bez zapisanych plików."""
        message = self.convert(model, *args, code=2, **values)
        self.assertEqual(list(self.root.glob("siec*")), [])
        self.assertEqual(len(message.strip().splitlines()), 1, message)
        self.assertNotIn("Traceback", message)
        return message


class Options(Commands):
    def test_each_wrong_value_is_refused(self):
        for text, reason in (("seq_len", "NAZWA=LICZBA"), ("=4", "NAZWA=LICZBA"), ("", "NAZWA=LICZBA"),
                             ("seq_len=", "od 1"), ("seq_len=0", "od 1"), ("seq_len=-1", "od 1"),
                             ("seq_len=1.5", "od 1"), ("seq_len=1e3", "od 1"), ("seq_len= 4", "od 1"),
                             ("seq_len=٤", "od 1"), ("seq_len=" + "9" * 5000, "Za duży"),
                             ("seq_len=99999999", "Za duży"), ("brak=4", "nie ma wymiaru o nazwie 'brak'"),
                             ("x:2=4", "jest już stały"), ("x:7=4", "3 wymiarów"), ("x:1=4", "ma nazwę"),
                             ("y:1=4", "nie ma wymiaru")):
            with self.subTest(text):
                self.assertIn(reason, self.refused(sequence(), "--dim", "batch=2", f"--dim={text}"))

    def test_repeated_dimension_is_refused(self):
        self.assertIn("więcej niż raz", self.refused(sequence(), "--dim", "batch=2", "--dim", "batch=2"))

    def test_constant_dimension_is_refused(self):
        model = network([node("Relu", ["x"], ["y"])], [2, 3], [2, 3])
        self.assertIn("już stałe", self.refused(model, N=2))
        self.assertIn("już stały", self.refused(model, "--dim", "x:0=2"))

    def test_name_that_looks_like_a_position_is_refused(self):
        model = network([node("Relu", ["x"], ["y"])], ["x:1", None], ["x:1", None])
        self.assertIn("Niejednoznaczny", self.refused(model, "--dim", "x:1=3"))

    def test_options_that_do_not_fit_together(self):
        self.assertIn("--multi", self.refused(sequence(), "--multi", batch=2))
        plain = self.root / "zwykly.aim"
        plain.write_text('print "a"\n', encoding="utf-8")
        for source in (plain, self.program):
            self.assertIn("--against", self.cli("verify", source, "--dim", "batch=2", code=2))

    def test_other_commands_do_not_know_the_option(self):
        for command in ("build", "check", "run", "inspect"):
            with self.subTest(command):
                self.assertIn("--dim", self.cli(command, self.program, "--dim", "batch=2", code=2))

    def test_message_names_missing_dimensions_and_shows_the_option(self):
        message = self.refused(sequence())
        self.assertIn("Pusty lub dynamiczny tensor 'x' albo więcej niż 16 wymiarów.", message)
        self.assertIn("'batch', 'seq_len'", message)
        self.assertIn("--dim batch=32 --dim seq_len=32.", message)
        self.assertIn("np. --dim batch=32.", self.refused(sequence(), seq_len=5))
        self.assertIn("--dim x:1=32", self.refused(network([node("Relu", ["x"], ["y"])], [2, None], [2, None])))

    def test_example_never_contains_shell_syntax_from_the_file(self):
        for name in ("$(touch x)", "a`b`", 'a"b', "a;b", "a\nb", "-o"):
            with self.subTest(name):
                message = self.refused(network([node("Relu", ["x"], ["y"])], [name, 3], [name, 3]))
                self.assertIn("--dim NAZWA=LICZBA", message)
        message = self.refused(network([node("Relu", ["x"], ["y"])], ["liczba słów", 3], [None, 3]))
        self.assertIn('--dim "liczba słów=32"', message)

    def test_zero_is_a_size_and_not_a_missing_dimension(self):
        model = network([node("Relu", ["x"], ["y"])], ["N", 3], ["N", 3])
        model.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 0
        self.assertIn("już stały", self.refused(model, "--dim", "N=2", "--dim", "x:1=3"))
        self.assertIn("Pusty lub dynamiczny", self.refused(model, N=2))
        model = network([node("Relu", ["x"], ["y"])], ["N", 3], ["N", 0])
        self.assertIn("'y'", self.refused(model, N=2))
        model = network([node("Relu", ["x"], ["h"]), node("Neg", ["h"], ["y"])], ["N", 3], ["N", 3],
                        described=[info("h", T.FLOAT, [0, 3])])
        self.assertIn("'h'", self.refused(model, N=2))


class Lengths(Commands):
    def check(self, build, lengths, **names):
        for size in lengths:
            values = {name: size if value is None else value for name, value in names.items()}
            with self.subTest(**values):
                report = self.convert(build, "--json", **values)
                self.assertTrue(report["ok"])
                self.assertTrue(report["original"]["exact"])
                self.assertFalse(report["verification"]["constant_reference"])
                self.assertEqual(report["original"]["untouched"]["plain"]["cases"], 16)
                text = self.cli("verify", self.program, "--against", self.model, *self.dims(**values))
                self.assertIn("Oryginał z tymi wymiarami: te same bity w 16 próbach.", text)
                yield size, report

    def run_both(self, x):
        """Wynik zbudowanego programu i nietkniętego pliku, oba bez optymalizacji."""
        self.cli("build", self.program)
        return [make_session(path.read_bytes(), optimize=False).run(None, {"x": x})[0]
                for path in (self.program.with_suffix(".onnx"), self.model)]

    def test_examples_and_length(self):
        for size, report in self.check(sequence(), (1, 5, 32), batch=2, seq_len=None):
            self.assertEqual(report["dimensions"], [
                {"input": "x", "axis": 0, "name": "batch", "size": 2},
                {"input": "x", "axis": 1, "name": "seq_len", "size": size}])
            a, b = self.run_both(floats(2, size, 4, seed=3))
            self.assertEqual((a.shape, a.tobytes()), (b.shape, b.tobytes()))
            self.assertIn(f"[f32; 2, {size}, 4]", self.program.read_text(encoding="utf-8"))

    def test_unnamed_dimension(self):
        model = network([node("MatMul", ["x", "w"], ["y"])], [None, 4], [None, 3], {"w": floats(4, 3)})
        for size in (1, 2, 7):
            report = self.convert(model, "--json", "--dim", f"x:0={size}")
            self.assertEqual(report["dimensions"], [{"input": "x", "axis": 0, "name": None, "size": size}])

    def test_one_name_sets_every_dimension(self):
        model = network([node("Transpose", ["x"], ["t"], perm=[1, 0]), node("MatMul", ["x", "t"], ["y"])],
                        ["N", "N"], ["N", "N"])
        for size, report in self.check(model, (1, 3, 6), N=None):
            self.assertEqual([d["axis"] for d in report["dimensions"]], [0, 1])

    def test_condition(self):
        for size, report in self.check(choice(), (1, 2, 5), N=None):
            self.assertTrue(report["verification"]["branches_complete"])
            self.assertEqual(report["original"]["layers"]["tensors"], 5)

    def test_names_in_the_file_do_not_decide_about_results(self):
        """Nazwa N przy wyniku o innym wymiarze. Liczbę wyznacza działanie, a nie nazwa."""
        model = network([node("Concat", ["x", "x"], ["h"], axis=0), node("Tanh", ["h"], ["y"])],
                        ["N", 3], ["N", 3], described=[info("h", T.FLOAT, ["N", "N"])])
        sized = resize({"N": 2}, model, DEFAULT)
        self.assertEqual([d.dim_value for d in sized.model.graph.output[0].type.tensor_type.shape.dim], [4, 3])
        self.assertEqual([d.dim_value for d in sized.model.graph.value_info[0].type.tensor_type.shape.dim], [4, 3])

    def test_false_description_of_a_result_is_refused(self):
        model = network([node("Relu", ["x"], ["h"]), node("Neg", ["h"], ["y"])], ["N"], ["N"],
                        described=[info("h", T.FLOAT, [1, "N"])])
        self.assertIn("'h' ma typ f32 [5], a plik ONNX podaje f32 [1, ?]", self.refused(model, N=5))
        model = network([node("Relu", ["x"], ["y"])], ["N"], [1, 5])
        self.assertIn("'y' ma typ f32 [5]", self.refused(model, N=5))
        model = network([node("Relu", ["x"], ["y"])], ["N"], ["N"], result=T.DOUBLE)
        self.assertIn("'y'", self.refused(model, N=5))
        broken = choice()
        broken.graph.node[3].attribute[0].g.value_info[0].type.tensor_type.shape.dim[0].dim_value = 9
        self.assertIn("'m'", self.refused(broken, N=5))

    def test_model_that_works_only_for_its_own_length(self):
        self.convert(fixed_length(), batch=2, seq_len=32)
        message = self.refused(fixed_length(), batch=2, seq_len=5)
        self.assertIn("'x' [2, 5], 'w' [1, 32]", message)
        self.assertIn("tylko dla długości, dla której go zapisano", message)
        # ONNX nie liczy elementów przed Reshape, a indeks poza zakresem widać dopiero w obliczeniach.
        model = network([node("Reshape", ["x", "s"], ["h"]), node("Relu", ["h"], ["y"])], [1, "N"], [1, 80],
                        {"s": np.array([1, 80])})
        self.assertIn("o wartości [1, 80]", self.refused(model, N=16))
        model = network([node("Gather", ["x", "i"], ["y"])], ["N"], [2], {"i": np.array([0, 9])})
        self.assertIn("nie daje się policzyć", self.refused(model, N=5))

    def test_cases_must_have_the_same_length(self):
        cases = self.root / "dane.npy"
        np.save(cases, floats(3, 2, 5, 4))
        report = self.convert(sequence(), "--json", "--cases", str(cases), batch=2, seq_len=5)
        self.assertEqual(report["original"]["untouched"]["plain"]["cases"], 3)
        self.assertIn("(2, 6, 4)", self.refused(sequence(), "--cases", str(cases), batch=2, seq_len=6))

    def test_finished_onnx_program_is_read_as_before(self):
        self.convert(sequence(), batch=2, seq_len=5)
        self.cli("build", self.program)
        for suffix in (".onnx", ".safetensors"):
            self.cli("verify", self.program.with_suffix(suffix), "--against", self.model,
                     "--dim", "batch=2", "--dim", "seq_len=5")
        self.assertIn("dynamiczny tensor 'x'", self.cli(
            "verify", self.model, "--against", self.model, "--dim", "batch=2", "--dim", "seq_len=5", code=2))

    def test_limits_apply(self):
        with self.assertRaisesRegex(ValueError, "Za duży wymiar"):
            resize({"batch": 1, "seq_len": 300}, sequence(), Limits(bytes=1024))
        with self.assertRaisesRegex(ValueError, "Za duża suma|Zbyt duży tensor"):
            resize({"batch": 200, "seq_len": 200}, sequence(), Limits(bytes=1024))


class Differences(Commands):
    def test_other_length_than_in_convert(self):
        self.convert(sequence(), batch=2, seq_len=5)
        message = self.cli("verify", self.program, "--against", self.model, *self.dims(batch=2, seq_len=6), code=2)
        self.assertIn("[2, 5, 4], a oryginał z --dim f32 [2, 6, 4]", message)

    def test_swapped_lengths(self):
        self.convert(sequence(), batch=2, seq_len=5)
        self.assertIn("te same wymiary", self.cli("verify", self.program, "--against", self.model,
                                                 *self.dims(batch=5, seq_len=2), code=2))
        real = sizes.bind

        def swapped(source, pairs, limits):
            return real(source, dict(zip(pairs, reversed(pairs.values()))), limits)
        with patch.object(sizes, "bind", swapped):
            self.assertIn("inny wymiar 0 wejścia", self.refused(sequence(), batch=2, seq_len=5))

    def test_edited_program_gives_code_one(self):
        self.convert(sequence(), batch=2, seq_len=5)
        text = self.program.read_text(encoding="utf-8")
        self.program.write_text(text.replace("tanh(", "sigmoid("), encoding="utf-8")
        report = self.cli("verify", self.program, "--against", self.model, "--json",
                          *self.dims(batch=2, seq_len=5), code=1)
        self.assertIsNone(report["original"]["layers"])
        self.assertEqual(report["original"]["first_mismatch"]["stage"], "final")

    def prepared(self, model, **values):
        """Wersja do tłumaczenia i program zbudowany z niej, bez zapisu na dysk."""
        self.save(model)
        _, sized, _ = load_reference(self.model, DEFAULT, lambda m, limits: resize(values, m, limits))
        with cli.shapes_in(sized.model, sized.shapes) as shaped:
            _, blobs, program, _ = cli.translate(shaped, "siec")
        return sized, program

    def test_every_change_of_the_prepared_network_is_noticed(self):
        def weight(graph):
            graph.initializer[0].CopyFrom(numpy_helper.from_array(floats(4, 3, seed=9), "w"))

        def negative_zero(graph):
            graph.initializer[1].CopyFrom(numpy_helper.from_array(np.float32(-0.37), "s"))

        def operator(graph):
            graph.node[1].op_type = "Sigmoid"

        def missing(graph):
            del graph.node[1]
            graph.node[1].input[0] = "h"

        def attribute(graph):
            graph.node[1].attribute.append(helper.make_attribute("axis", 1))

        def extra(graph):
            graph.initializer.append(numpy_helper.from_array(floats(1), "nowa"))

        def size(graph):
            graph.input[0].type.tensor_type.shape.dim[1].dim_value = 6

        def output(graph):
            graph.output[0].name = "t"

        for change in (weight, negative_zero, operator, missing, attribute, extra, size, output):
            with self.subTest(change.__name__):
                sized, _ = self.prepared(sequence(), batch=2, seq_len=5)
                check_structure(sized, {"batch": 2, "seq_len": 5})
                change(sized.model.graph)
                with self.assertRaisesRegex(ValueError, "nie odpowiada oryginałowi"):
                    check_structure(sized, {"batch": 2, "seq_len": 5})

    def test_change_inside_a_branch_is_noticed(self):
        sized, _ = self.prepared(choice(), N=2)
        check_structure(sized, {"N": 2})
        sized.model.graph.node[3].attribute[0].g.node[0].op_type = "Tanh"
        with self.assertRaisesRegex(ValueError, "inne działanie If"):
            check_structure(sized, {"N": 2})

    def test_results_are_compared_with_the_original(self):
        """Ta sama zmiana w wersji przygotowanej i w programie nie może się ukryć."""
        sized, program = self.prepared(sequence(), batch=2, seq_len=5)
        self.assertTrue(compare_origin(sized, program, None, True, True)["exact"])
        for model in (sized.model, program):
            value = np.nextafter(np.float32(.37), np.float32(1))
            model.graph.initializer[1].CopyFrom(numpy_helper.from_array(value, model.graph.initializer[1].name))
        report = compare_origin(sized, program, None, True, True)
        self.assertFalse(report["exact"] or report["layers"]["exact"] or report["untouched"]["plain"]["exact"])
        self.assertEqual(report["first_mismatch"]["tensor"], "y")

    def test_untouched_file_is_restored(self):
        sized, program = self.prepared(sequence(), batch=2, seq_len=5)
        before = sized.source.SerializeToString(deterministic=True)
        compare_origin(sized, program, None, True, True)
        self.assertEqual(sized.source.SerializeToString(deterministic=True), before)
        with sized.untouched() as model:
            self.assertEqual(model.graph.input[0].type.tensor_type.shape.dim[1].dim_param, "seq_len")

    def test_difference_only_after_optimization_is_an_error(self):
        real = cli.compare_origin

        def differing(*args):
            report = real(*args)
            report["final"].update(exact=False, first_mismatch={"stage": "final"})
            return {**report, "exact": False, "only_after_optimization": True, "first_mismatch": {"stage": "final"}}
        with patch.object(cli, "compare_origin", differing):
            message = self.convert(sequence(), code=1, batch=2, seq_len=5)
        self.assertIn("różnią się po jej włączeniu", message)
        self.assertEqual(list(self.root.glob("siec*")), [])


class Untouched(Commands):
    def test_optimizer_difference_is_reported_but_allowed(self):
        """Przy nieustalonym wymiarze ONNX Runtime nie łączy tych samych działań co przy stałym."""
        real = cli.compare_origin

        def differing(*args):
            report = real(*args)
            report["untouched"]["optimized"].update(exact=False, mismatches=16, max_absolute=1e-6, max_relative=1.2e-7)
            return report
        with patch.object(cli, "compare_origin", differing):
            message = self.convert(sequence(), batch=2, seq_len=5)
        self.assertIn("inne bity w 16 z 16 prób, największa różnica 1e-06, względnie 1.2e-07", message)
        self.assertIn("inaczej optymalizuje plik z nieustalonym wymiarem", message)

    def test_report_without_the_option_has_no_new_fields(self):
        self.save(network([node("Tanh", ["x"], ["y"])], [2, 3], [2, 3]))
        report = self.cli("convert", self.model, "-o", self.program, "--json")
        self.assertFalse({"dimensions", "original", "precomputed"} & report.keys())


if __name__ == "__main__":
    unittest.main()
