"""Podawanie wymiarów w --dim: od zapisu opcji do porównania z nietkniętym oryginałem."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import platform
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper
import onnxruntime as ort

import aim
from aim_lang.net import cli, origin, precompute, sizes
from aim_lang.net.convert import load_reference
from aim_lang.net.limits import DEFAULT, Limits
from aim_lang.net.origin import check_optimized, check_structure, compare_origin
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

    def prepared(self, model, **values):
        """Wersja do tłumaczenia i program zbudowany z niej, bez zapisu na dysk."""
        self.save(model)
        _, sized, _ = load_reference(self.model, DEFAULT, lambda m, limits: resize(values, m, limits))
        with cli.shapes_in(sized.model, sized.shapes) as shaped:
            _, blobs, program, _ = cli.translate(shaped, "siec")
        return sized, program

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

    def test_name_equal_to_its_own_position_is_accepted(self):
        for shape in (["x:0", 3], [3, "x:0"]):
            self.convert(network([node("Relu", ["x"], ["y"])], shape, shape), "--dim", "x:0=2")
            self.cli("verify", self.program, "--against", self.model, "--dim", "x:0=2")

    def test_name_that_looks_like_a_position_is_refused(self):
        model = network([node("Relu", ["x"], ["y"])], ["x:1", None], ["x:1", None])
        self.assertIn("Niejednoznaczny", self.refused(model, "--dim", "x:1=3"))

    def test_options_that_do_not_fit_together(self):
        self.assertIn("--multi", self.refused(sequence(), "--multi", batch=2))
        plain = self.root / "zwykly.aim"
        plain.write_text('print "a"\n', encoding="utf-8")
        for source in (plain, self.program):
            self.assertIn("--dim w verify działa", self.cli("verify", source, "--dim", "batch=2", code=2))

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
        unknown = sequence()
        unknown.graph.input[0].type.tensor_type.ClearField("shape")
        self.assertIn("nawet liczby wymiarów", self.refused(unknown, batch=2))
        self.assertIn("--dim x:1=32", self.refused(network([node("Relu", ["x"], ["y"])], [2, None], [2, None])))

    def test_example_never_contains_shell_syntax_from_the_file(self):
        for name in ("$(touch x)", "a`b`", 'a"b', "a;b", "a\nb", "-o"):
            with self.subTest(name):
                message = self.refused(network([node("Relu", ["x"], ["y"])], [name, 3], [name, 3]))
                self.assertIn("--dim NAZWA=LICZBA", message)
        message = self.refused(network([node("Relu", ["x"], ["y"])], ["liczba słów", 3], [None, 3]))
        self.assertIn('--dim "liczba słów=32"', message)

    def test_program_with_an_open_dimension_gets_its_own_message(self):
        """--dim dotyczy oryginału, więc przy programie podpowiedź o nim myli."""
        self.save(network([node("Relu", ["x"], ["y"])], ["N", 3], ["N", 3]))
        for more in ((), ("--dim", "N=2")):
            against = self.model
            if not more:
                against = self.root / "staly.onnx"
                onnx.save(network([node("Relu", ["x"], ["y"])], [2, 3], [2, 3]), against)
            message = self.cli("verify", self.model, "--against", against, *more, code=2)
            self.assertIn("Program 'model.onnx' musi mieć stałe wymiary wejścia", message)
            self.assertIn("podaj w --against", message)
            self.assertNotIn("--dim", message)
        self.assertIn("np. --dim N=32", self.cli("verify", self.root / "staly.onnx", "--against", self.model, code=2))

    def test_zero_is_a_size_and_not_a_missing_dimension(self):
        model = network([node("Relu", ["x"], ["y"])], ["N", 3], ["N", 3])
        model.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 0
        self.assertIn("już stały", self.refused(model, "--dim", "N=2", "--dim", "x:1=3"))
        message = self.refused(model, N=2)
        self.assertIn("Pusty lub dynamiczny", message)
        self.assertNotIn("Nieustalone wymiary", message)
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
        # Opis wyniku, który zniknie z programu, też nie może kłamać.
        for kind, shape, name in ((T.FLOAT, [3], "sh"), (T.INT64, [3, 1], "sh"), (T.INT64, [0], "sh"),
                                  (T.INT64, [3], "obcy")):
            model = heads()
            model.graph.value_info.append(info(name, kind, shape))
            with self.subTest(kind=kind, shape=shape):
                self.assertIn(f"'{name}'", self.refused(model, batch=2, seq=3))
        broken = choice()
        broken.graph.node[3].attribute[0].g.value_info[0].type.tensor_type.shape.dim[0].dim_value = 9
        self.assertIn("'m'", self.refused(broken, N=5))

    def test_model_that_works_only_for_its_own_length(self):
        self.convert(fixed_length(), batch=2, seq_len=32)
        message = self.refused(fixed_length(), batch=2, seq_len=5)
        self.assertIn("'x' f32 [2, 5], 'w' f32 [1, 32]", message)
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

    def test_tally_notices_type_and_shape(self):
        for other in (np.zeros((1, 2), np.float32), np.zeros((2, 1), np.int32)):
            tally = origin._Tally("final")
            tally.case([("y", np.zeros((2, 1), np.float32), other)], np.zeros(1), 0, 0)
            self.assertFalse(tally.report()["exact"])
            self.assertEqual(tally.report()["first_mismatch"]["reference"], "float32 [2, 1]")

    def test_each_comparison_uses_the_right_model_and_settings(self):
        sized, program = self.prepared(sequence(), batch=2, seq_len=5)
        seen, real = [], make_session

        def recorded(model, *, optimize):
            dims = model.graph.input[0].type.tensor_type.shape.dim
            seen.append((optimize, dims[1].dim_param or dims[1].dim_value, len(model.graph.output)))
            return real(model, optimize=optimize)
        with patch.object(origin, "make_session", recorded):
            compare_origin(sized, program, None, True, True)
        self.assertEqual(seen, [(True, 5, 1)] * 2 + [(False, 5, 3)] * 2 + [
            (False, "seq_len", 1), (False, 5, 1), (True, "seq_len", 1), (True, 5, 1)])

    def test_which_comparisons_decide(self):
        sized, program = self.prepared(sequence(), batch=2, seq_len=5)
        real = origin._Tally.report
        for stage, exact, optimized in (("final", False, True), ("layer", False, False), ("untouched", False, False),
                                        ("untouched_optimized", True, False)):
            def report(tally):
                found = real(tally)
                return {**found, "exact": False, "first_mismatch": tally.stage} if tally.stage == stage else found
            with self.subTest(stage), patch.object(origin._Tally, "report", report):
                found = compare_origin(sized, program, None, True, True)
                self.assertEqual((found["exact"], found["only_after_optimization"]), (exact, optimized))
                self.assertEqual(found["first_mismatch"], None if exact else stage)

    def test_untouched_file_is_restored(self):
        sized, program = self.prepared(sequence(), batch=2, seq_len=5)
        before = sized.source.SerializeToString(deterministic=True)
        compare_origin(sized, program, None, True, True)
        self.assertEqual(sized.source.SerializeToString(deterministic=True), before)
        with sized.untouched() as model:
            self.assertEqual(model.graph.input[0].type.tensor_type.shape.dim[1].dim_param, "seq_len")

    def test_difference_from_the_untouched_file(self):
        """Przy f16 bez optymalizacji odstaje program, a oba oryginały dają to samo. Komunikat nie może mówić inaczej."""
        half = T.FLOAT16
        model = network([node("Sigmoid", ["x"], ["s"]), node("Concat", ["s", "s"], ["c"], axis=0), node("Shape", ["c"], ["sh"]),
                         node("Slice", ["sh", "one", "two"], ["n"]), node("Cast", ["n"], ["f"], to=half),
                         node("Add", ["c", "f"], ["a"]), node("Identity", ["a"], ["y"])], [2, "d1"], [4, "d1"],
                        {"one": ints(1), "two": ints(2)}, kind=half, result=half)
        message = self.convert(model, code=1, d1=3)
        self.assertIn("W zwykłym użyciu program daje te same bity co oryginał z wymiarami z --dim, ale bez optymalizacji "
                      "ONNX Runtime daje inne bity niż nietknięty plik.", message)
        sized, program = self.prepared(model, d1=3)
        samples = [floats(2, 3, seed=seed).astype(np.float16) for seed in range(40)]

        def bits(network, optimize):
            session = make_session(network, optimize=optimize)
            return [session.run(None, {"x": x})[0].tobytes() for x in samples]
        self.assertEqual(bits(sized.source, True), bits(program, True))
        self.assertEqual(bits(sized.source, False), bits(model, False))
        self.assertNotEqual(bits(sized.source, False), bits(program, False))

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


class Folding(Commands):
    """ONNX Runtime musi sam zamienić na stałą to, co program ma gotowe. Inaczej optymalizuje dwie różne sieci."""

    def scaled(self, weights):
        return network([node("Conv", ["x", "w"], ["h"]), node("Size", ["x"], ["n"]), node("Cast", ["n"], ["f"], to=T.FLOAT),
                        node("Mul", ["h", "f"], ["m"]), node("ReduceMax", ["m"], ["y"], keepdims=0)],
                       ["n", 1, 4], [], {"w": weights})

    def ordinary(self, sized, program, samples):
        """Wyniki oryginału z wpisanymi wymiarami i programu w zwykłych sesjach."""
        return [[session.run(None, {session.get_inputs()[0].name: x})[0].tobytes() for x in samples]
                for session in map(make_session, (sized.source, program))]

    def test_difference_that_no_probe_reveals_is_refused(self):
        weights = np.random.default_rng(116).normal(size=(2, 1, 1)).astype(np.float32)
        model = self.scaled(weights)
        sized, program = Differences.prepared(self, model, n=3)
        found = compare_origin(sized, program, None, True, True)
        samples = np.random.default_rng(0).normal(size=(300, 3, 1, 4)).astype(np.float32)
        left, right = self.ordinary(sized, program, samples)
        if (ort.__version__, platform.machine()) == ("1.29.0", "x86_64"):
            # Na innych wersjach i procesorach te same wagi mogą niczego nie pokazać.
            self.assertTrue(found["exact"])
            self.assertNotEqual(left, right)
        message = self.refused(model, n=3)
        self.assertIn("nie zamienia na stałą działania Size, które daje 'n'", message)

    def test_sign_of_zero_is_refused(self):
        """Oryginał daje 10, a program dałby -10."""
        model = network([node("Size", ["x"], ["s"]), node("Sub", ["s", "four"], ["d"]), node("Cast", ["d"], ["zero"], to=T.FLOAT),
                         node("Sub", ["x", "p"], ["a"]), node("Neg", ["a"], ["b"]), node("Add", ["b", "zero"], ["c"]),
                         node("Div", ["one", "c"], ["q"]), node("Clip", ["q", "low", "high"], ["y"])], ["n"], ["n"],
                        {"four": np.int64(4), "p": np.float32(.3), "one": np.float32(1), "low": np.float32(-10),
                         "high": np.float32(10)})
        sized, program = Differences.prepared(self, model, n=4)
        self.assertTrue(compare_origin(sized, program, None, True, True)["exact"])
        left, right = self.ordinary(sized, program, [np.array([.3, 1, 2, 3], np.float32)])
        self.assertNotEqual(left, right)
        self.assertIn("działania Size, które daje 's'", self.refused(model, n=4))

    def test_refusal_does_not_need_any_probe(self):
        for exact in (True, False):
            with patch.object(cli, "compare_origin", return_value={"exact": exact, "only_after_optimization": not exact}):
                self.assertIn("działania Size", self.refused(self.scaled(floats(2, 1, 1)), n=3))

    def test_verify_refuses_a_program_made_by_hand(self):
        self.save(self.scaled(floats(2, 1, 1)))
        sized, program = Differences.prepared(self, self.scaled(floats(2, 1, 1)), n=3)
        ready = self.root / "gotowy.onnx"
        onnx.save(program, ready)
        self.assertIn("działania Size", self.cli("verify", ready, "--against", self.model, "--dim", "n=3", code=2))

    def test_size_folded_to_another_number(self):
        """ONNX Runtime zamienia (1/n)*6 na 6/n, czyli 2, a bez optymalizacji jest to 0."""
        model = network([node("Shape", ["x"], ["sh"]), node("Gather", ["sh", "zero"], ["n"]), node("Div", ["one", "n"], ["q"]),
                         node("Mul", ["q", "six"], ["r"]), node("Add", ["r", "base"], ["b"]),
                         node("Cast", ["b"], ["top"], to=T.FLOAT), node("Clip", ["x", "low", "top"], ["y"])],
                        ["n"], ["n"], {"zero": np.int64(0), "one": np.int64(1), "six": np.int64(6),
                                       "base": np.int64(30000), "low": np.float32(-30000)})
        sized, program = Differences.prepared(self, model, n=3)
        self.assertTrue(compare_origin(sized, program, None, True, True)["exact"])
        left, right = self.ordinary(sized, program, [np.float32([0, 1, 40000])])
        self.assertNotEqual(left, right)
        message = self.refused(model, n=3)
        self.assertIn("inaczej optymalizuje oryginał niż program, choć bez optymalizacji oba liczą to samo", message)
        self.assertIn("Pierwsza różnica dotyczy działania Clip, które daje 'y'", message)

    def test_shape_folded_to_another_number(self):
        """To samo (1/n)*6 w kształcie Reshape. Oryginał daje 40000, a program dałby 70000."""
        model = network([node("Shape", ["x"], ["sh"]), node("Gather", ["sh", "zero"], ["n"]), node("Div", ["one", "n"], ["q"]),
                         node("Mul", ["q", "six"], ["r"]), node("Add", ["r", "two"], ["rows"]),
                         node("Unsqueeze", ["rows", "axis"], ["rows1"]), node("Concat", ["rows1", "rest"], ["target"], axis=0),
                         node("Reshape", ["x", "target"], ["t"]), node("ReduceSum", ["t", "last"], ["s"], keepdims=0),
                         node("ReduceMax", ["s"], ["m"], keepdims=0), node("Max", ["m", "floor"], ["c"]),
                         node("ReduceMax", ["x"], ["e"], keepdims=0), node("Add", ["c", "e"], ["y"])], ["n", 4], [],
                        {"zero": np.int64(0), "one": np.int64(1), "six": np.int64(6), "two": np.int64(2), "axis": ints(0),
                         "rest": ints(-1), "last": ints(1), "floor": np.float32(30000)})
        sized, program = Differences.prepared(self, model, n=3)
        self.assertTrue(compare_origin(sized, program, None, True, True)["exact"])
        left, right = self.ordinary(sized, program, [np.float32([10000] * 6 + [-10000] * 6).reshape(3, 4)])
        self.assertEqual((np.frombuffer(left[0], np.float32)[0], np.frombuffer(right[0], np.float32)[0]), (40000, 70000))
        self.assertIn("działania Reshape, które daje 't'", self.refused(model, n=3))

    def test_default_values_in_branches(self):
        """ONNX Runtime dopisuje wartości domyślne w gałęziach tylko jednej z tych samych sieci."""
        branches = [helper.make_graph([node(op, ["r"], [op])], op, [], [info(op, T.FLOAT, None)])
                    for op in ("Softmax", "LeakyRelu")]
        model = network([node("Shape", ["x"], ["sh"]), node("Gather", ["sh", "zero"], ["n"]), node("Unsqueeze", ["n", "axis"], ["n1"]),
                         node("Concat", ["n1", "rest"], ["target"], axis=0), node("Reshape", ["x", "target"], ["r"]),
                         node("ReduceMax", ["x"], ["top"], keepdims=0), node("Greater", ["top", "limit"], ["test"]),
                         node("If", ["test"], ["c"], then_branch=branches[0], else_branch=branches[1]),
                         node("Mul", ["c", "half"], ["y"])], ["N", 2, 2], ["N", 4],
                        {"zero": np.int64(0), "axis": ints(0), "rest": ints(-1), "limit": np.float32(1), "half": np.float32(.5)})
        self.assertTrue(self.convert(model, "--json", N=3)["ok"])

    def flattened(self, name, rest):
        """Długość odczytana z wyniku if. ONNX Runtime zapisuje ją w oryginale jako 0, a program ma liczbę."""
        return [node("Shape", [name], ["sh2"]), node("Gather", ["sh2", "first"], ["n2"]),
                node("Concat", ["n2", rest], ["target2"], axis=0), node("Reshape", [name, "target2"], ["r2"]),
                node("Neg", ["r2"], ["y"])]

    def branched(self, kind, shape, target, before, inside, flat=1, **weights):
        """Reshape z kształtem policzonym z długości, a potem if z tymi samymi działaniami w obu gałęziach."""
        branches = [helper.make_graph([*inside(name), node(op, [name + "0", "c"], [name])], name, [], [info(name, kind, None)])
                    for name, op in (("a", "Add"), ("b", "Mul"))]
        one = numpy_helper.from_array(np.array(.7, helper.tensor_dtype_to_np_dtype(kind)))
        return network([node("Shape", ["x"], ["sh"]), node("Gather", ["sh", "first"], ["n"]),
                        node("Concat", ["n", "rest"], ["target"], axis=0), node("Reshape", ["x", "target"], ["r"]),
                        *before, node("ReduceSum", ["p"], ["s"], keepdims=0), node("Greater", ["s", "c"], ["test"]),
                        node("If", ["test"], ["i"], then_branch=branches[0], else_branch=branches[1]),
                        *self.flattened("i", "flat")],
                       ["n", *shape], ["n", flat],
                       {"first": ints(0), "rest": ints(*target), "flat": ints(flat), "c": numpy_helper.to_array(one),
                        **weights}, kind=kind, result=kind)

    def half(self):
        return self.branched(T.FLOAT16, [], [1], [node("Identity", ["r"], ["p"])],
                             lambda name: [node("Abs", ["p"], [name + "0"])])

    def test_constant_made_inside_a_branch(self):
        """ONNX Runtime zapisuje wagę utworzoną w gałęzi dwa razy i sam takiego pliku nie otwiera."""
        model = self.branched(T.FLOAT, [], [1], [node("Cast", ["n"], ["size"], to=T.FLOAT), node("Abs", ["r"], ["p"])],
                              lambda name: [node("Sqrt", ["size"], [name + "s"]), node("Div", ["p", name + "s"], [name + "0"])])
        self.assertTrue(self.convert(model, "--json", n=4)["ok"])

    def test_same_name_inside_and_outside_a_branch(self):
        """ONNX Runtime tak samo nazywa wynik w gałęzi i poza nią, a zapisanego pliku sam potem nie otwiera."""
        pool = {"kernel_shape": [3, 3], "pads": [1] * 4}
        image = self.branched(T.FLOAT, [64], [1, 8, 8], [node("Conv", ["r", "w0"], ["h"], pads=[1] * 4),
                                                         node("MaxPool", ["h"], ["p"], **pool)],
                              lambda name: [node("Conv", ["p", "w"], [name + "1"], pads=[1] * 4),
                                            node("MaxPool", [name + "1"], [name + "0"], **pool)],
                              flat=1024, w0=floats(16, 1, 3, 3), w=floats(16, 16, 3, 3))
        for name, model in (("f16", self.half()), ("f32", image)):
            with self.subTest(name):
                self.assertTrue(self.convert(model, "--json", n=4)["ok"])

    def test_failed_measurement_does_not_blame_the_original(self):
        """Bez pomiaru wystarczają sieci zapisane tak samo. Inaczej odmowa mówi, co naprawdę zawiodło."""
        def broken(*_):
            raise ValueError("Nie można otworzyć /tmp/abc/wymiary.onnx")
        other = network([node("Shape", ["x"], ["sh"]), node("Gather", ["sh", "first"], ["n"]),
                         node("Concat", ["n", "rest"], ["target"], axis=0), node("Relu", ["x"], ["h"]),
                         node("Reshape", ["h", "target"], ["r"]), node("Neg", ["r"], ["y"])], ["n", 4], ["n", 2, 2],
                        {"first": ints(0), "rest": ints(-1, 2)})
        sized, program = self.prepared(other, n=3)
        changed = onnx.ModelProto.FromString(program.SerializeToString())
        target = next(t for t in changed.graph.initializer if t.data_type == T.INT64)
        target.CopyFrom(numpy_helper.from_array(ints(3, 2, 2), target.name))
        origin.check_optimized(sized, changed)
        with patch.object(origin._Optimized, "reshaped", broken):
            origin.check_optimized(sized, program)
            with self.assertRaises(ValueError) as caught:
                origin.check_optimized(sized, changed)
        self.assertIn("nie uruchamia kopii sieci", str(caught.exception))
        self.assertNotIn("wymiary.onnx", str(caught.exception))

    def test_network_that_works_only_for_given_cases(self):
        """Samo --cases oznacza, że sieci nie wolno uruchamiać na próbach automatycznych, także do pomiaru kształtów."""
        model = network([node("Sub", ["x", "first"], ["i"]), node("Gather", ["w", "i"], ["e"]),
                         node("Size", ["e"], ["s"]), node("Div", ["s", "four"], ["n"]), node("Unsqueeze", ["n", "zero"], ["n1"]),
                         node("Concat", ["n1", "two", "two"], ["target"], axis=0), node("Reshape", ["e", "target"], ["r"]),
                         node("Relu", ["r"], ["y"])], ["N"], ["N", 2, 2],
                        {"first": np.int64(100), "w": floats(50, 4), "four": np.int64(4), "zero": ints(0), "two": ints(2)},
                        kind=T.INT64)
        cases = self.root / "dane.npy"
        np.save(cases, np.array([[100, 120, 149], [101, 102, 103]]))
        self.assertTrue(self.convert(model, "--cases", cases, "--json", N=3)["ok"])

    def chosen(self, *nodes, shape, **weights):
        """Ułamek 1 wybrany przez Where. Zostaje wagą programu, a w oryginale powstaje po pierwszym kroku."""
        weights = {"zero": np.int64(0), "four": np.int64(4), "one": np.float32(1), "other": np.float32(2), **weights}
        return network([node("Shape", ["x"], ["sh"]), node("Gather", ["sh", "zero"], ["n"]), node("Less", ["n", "four"], ["t"]),
                        node("Where", ["t", "one", "other"], ["u"]), *nodes], ["n", *shape], ["n", *shape], weights)

    def test_operations_joined_in_another_order(self):
        model = self.chosen(node("Mul", ["x", "x"], ["q"]), node("Add", ["q", "a"], ["z1"]), node("Div", ["one", "z1"], ["q1"]),
                            node("Add", ["q", "b"], ["z2"]), node("Div", ["u", "z2"], ["q2"]),
                            node("Mul", ["q1", "q2"], ["y"]), shape=[4], a=np.float32(.83), b=np.float32(.905))
        sized, program = Differences.prepared(self, model, n=3)
        left, right = self.ordinary(sized, program, np.random.default_rng(0).normal(size=(50, 3, 4)).astype(np.float32))
        self.assertNotEqual(left, right)
        with self.assertRaisesRegex(ValueError, "inaczej optymalizuje .* Pierwsza różnica dotyczy działania Div"):
            check_optimized(sized, program)

    def test_long_chain_that_runs_out_of_optimizer_steps(self):
        steps, weights, last = [], {}, "h"
        for i in range(20):
            weights[f"c{i}"] = np.float32([[1 + i / 7], [1 + i / 9]])
            steps.append(node("Add" if i % 2 else "Mul", [last, "u" if not i else f"c{i}"], [f"k{i}"]))
            last = f"k{i}"
        del weights["c0"]
        model = self.chosen(node("Conv", ["x", "w"], ["h"]), *steps, node("Identity", [last], ["y"]), shape=[2, 4],
                            w=floats(2, 2, 1), **weights)
        sized, program = Differences.prepared(self, model, n=3)
        with self.assertRaisesRegex(ValueError, "inaczej optymalizuje oryginał niż program"):
            check_optimized(sized, program)

    def test_size_read_after_a_condition(self):
        """ONNX Runtime usuwa stąd wszystkie rozmiary, więc odmowa byłaby niesłuszna."""
        model = choice()
        model.graph.node[-1].output[0] = "sum"
        model.graph.node.extend([node("Shape", ["c"], ["sh"]), node("Gather", ["sh", "zero"], ["n"]),
                                 node("Cast", ["n"], ["f"], to=T.FLOAT), node("Mul", ["sum", "f"], ["y"])])
        model.graph.initializer.append(numpy_helper.from_array(np.int64(0), "zero"))
        self.assertTrue(self.convert(model, "--json", N=3)["ok"])

    def test_shape_taken_from_a_long_constant(self):
        model = network([node("Shape", ["x"], ["sh"]), node("Concat", ["big", "sh"], ["all"], axis=0),
                         node("Gather", ["all", "last"], ["target"]), node("Reshape", ["x", "target"], ["r"]),
                         node("Shape", ["r"], ["s2"]), node("Gather", ["s2", "zero"], ["n"]),
                         node("Cast", ["n"], ["f"], to=T.FLOAT), node("Mul", ["x", "f"], ["y"])], ["N", 4], ["N", 4],
                        {"big": np.arange(100), "last": ints(101, 100), "zero": np.int64(0)})
        self.assertTrue(self.convert(model, "--json", N=3)["ok"])

    def test_same_shape_written_differently_is_accepted(self):
        """ONNX Runtime wpisuje w kształt -1 i usuwa Size, a w programie stoi tam liczba."""
        model = network([node("Size", ["x"], ["s"]), node("Div", ["s", "twenty"], ["n"]), node("Shape", ["x"], ["sh"]),
                         node("Gather", ["sh", "one"], ["t"]), node("Unsqueeze", ["n", "first"], ["n1"]),
                         node("Unsqueeze", ["t", "first"], ["t1"]),
                         node("Concat", ["n1", "t1", "two", "two"], ["target"], axis=0),
                         node("Reshape", ["x", "target"], ["r"]), node("Relu", ["r"], ["r (wymiary)"]),  # Nazwy pomiaru.
                         node("Tanh", ["r (wymiary)"], ["aim_0"]), node("Neg", ["aim_0"], ["y"])],
                        ["N", "T", 4], ["N", "T", 2, 2],
                        {"one": np.int64(1), "twenty": np.int64(20), "first": ints(0), "two": ints(2)})
        self.assertTrue(self.convert(model, "--json", N=3, T=5)["ok"])

    def test_size_left_in_a_shape_is_refused(self):
        """Size, z którego powstaje tylko kształt, zostaje w oryginale jako działanie."""
        model = network([node("Size", ["x"], ["s"]), node("Unsqueeze", ["s", "first"], ["s1"]), node("Reshape", ["x", "s1"], ["r"]),
                         node("Relu", ["r"], ["y"])], ["N"], ["N"], {"first": ints(0)})
        self.assertIn("nie zamienia na stałą działania Size, które daje 's'", self.refused(model, N=3))

    def test_half_precision_names_the_operation(self):
        """Przy f16 ONNX Runtime zostawia w oryginale działania, których wynik program ma gotowy."""
        model = network([node("Shape", ["x"], ["sh"]), node("Gather", ["sh", "zero"], ["n"]), node("Less", ["n", "four"], ["t"]),
                         node("Where", ["t", "low", "high"], ["u"]), node("Mul", ["x", "u"], ["y"])], ["N"], ["N"],
                        {"zero": np.int64(0), "four": np.int64(4), "low": np.float16(.5), "high": np.float16(2)}, kind=T.FLOAT16, result=T.FLOAT16)
        self.assertIn("nie zamienia na stałą działania Where, które daje 'u'", self.refused(model, N=3))

    def test_every_part_of_the_optimized_network_counts(self):
        """Zmiana wagi, atrybutu, argumentu albo gałęzi daje inny skrót, a zmiana nazwy nie."""
        def form(model):
            x = np.ones([d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim], np.float32)
            return origin._Optimized(model, "Próba", x).measured[0]

        def conv(weights, strides=(1, 1), pair=("x", "h")):
            return network([node("Conv", ["x", "w"], ["h"], strides=list(strides), kernel_shape=[1, 1], group=1),
                            node("Sub", list(pair), ["y"])], [1, 3, 2, 2], [1, 3, 2, 2], {"w": weights})

        weights = floats(3, 3, 1, 1)
        base = form(conv(weights))
        other = weights.copy()
        other.flat[-1] = np.nextafter(other.flat[-1], np.float32(9))
        renamed = onnx.ModelProto.FromString(conv(weights).SerializeToString().replace(b"\x01w", b"\x01v"))
        self.assertEqual(form(renamed), base)
        self.assertNotEqual(form(conv(other)), base)
        self.assertNotEqual(form(conv(weights, pair=("h", "x"))), base)
        big = floats(600, 2)  # Waga zapisana w osobnym pliku.
        changed = big.copy()
        changed[-1, -1] += 1
        wide = [network([node("MatMul", ["x", "w"], ["y"])], [1, 600], [1, 2], {"w": w}) for w in (big, big, changed)]
        first, second, third = map(form, wide)
        self.assertEqual(first, second)
        self.assertNotEqual(first, third)
        pair = [network([node("MatMul", ["x", "w"], ["h"]), node("MatMul", ["h", "v"], ["y"])], [1, 600], [1, 600],
                        {"w": big, "v": v}) for v in (big.T, changed.T)]
        self.assertNotEqual(*map(form, pair))
        branches = []
        for kind in ("Abs", "Neg"):
            model = choice()
            model.graph.node[3].attribute[0].g.node[0].op_type = kind
            model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 2
            branches.append(form(model))
        self.assertNotEqual(*branches)


class Untouched(Commands):
    def test_optimizer_difference_is_reported_but_allowed(self):
        """Gdy długość jest nieznana, ONNX Runtime nie łączy MatMul z dzieleniem przez jej pierwiastek."""
        report = self.convert(attention(), "--json", N=1, T=7)
        found = report["original"]["untouched"]
        self.assertTrue(found["plain"]["exact"])
        self.assertTrue(report["ok"] and report["original"]["exact"])
        if found["optimized"]["exact"]:
            self.skipTest("Ta wersja ONNX Runtime daje te same bity.")
        self.assertLess(found["optimized"]["max_relative"], 1e-6)
        message = self.convert(attention(), N=1, T=7)
        self.assertRegex(message, r"z optymalizacją: inne bity w \d+ z 16 prób, największa różnica [\d.e-]+, względnie")
        self.assertIn("inaczej optymalizuje plik z nieustalonym wymiarem", message)

    def test_half_precision_is_refused_when_rounding_differs(self):
        """ONNX Runtime pomija część zaokrągleń f16 między działaniami, więc gotowa tabela bywa inna."""
        sized, program = Differences.prepared(self, positions(T.FLOAT16), N=1, T=7)
        if compare_origin(sized, program, None, True, True)["exact"]:
            self.skipTest("Ta wersja ONNX Runtime daje te same bity.")
        self.assertIn("inne bity", self.convert(positions(T.FLOAT16), code=1, N=1, T=7))
        self.assertEqual(list(self.root.glob("siec*")), [])

    def test_report_without_the_option_has_no_new_fields(self):
        self.save(network([node("Tanh", ["x"], ["y"])], [2, 3], [2, 3]))
        report = self.cli("convert", self.model, "-o", self.program, "--json")
        self.assertFalse({"dimensions", "original", "precomputed"} & report.keys())


def const(name, value):
    return node("Constant", [], [name], value=numpy_helper.from_array(np.asarray(value)))


def ints(*values):
    return np.array(values, np.int64)


def heads():
    """Reshape z kształtem policzonym z wejścia. Indeksy Gather stoją w osobnych Constant."""
    return network([
        node("MatMul", ["x", "w"], ["h"]), node("Shape", ["h"], ["sh"]),
        const("i0", np.int64(0)), const("i1", np.int64(1)),
        node("Gather", ["sh", "i0"], ["b"]), node("Gather", ["sh", "i1"], ["t"]),
        node("Unsqueeze", ["b", "ax"], ["b1"]), node("Unsqueeze", ["t", "ax"], ["t1"]),
        node("Concat", ["b1", "t1", "two", "three"], ["target"], axis=0),
        node("Reshape", ["h", "target"], ["r"]), node("Transpose", ["r"], ["tr"], perm=[0, 2, 1, 3]),
        node("Softmax", ["tr"], ["s"]), node("ReduceSum", ["s", "ax1"], ["y"], keepdims=0)],
        ["batch", "seq", 4], ["batch", None, None],
        {"w": floats(4, 6), "ax": ints(0), "two": ints(2), "three": ints(3), "ax1": ints(1)})


def positions(kind=T.FLOAT):
    """Tabela położeń z długości i dzielenie przez pierwiastek z długości."""
    dtype = helper.tensor_dtype_to_np_dtype(kind)
    return network([
        node("Shape", ["x"], ["sh"]), const("i1", np.int64(1)), node("Gather", ["sh", "i1"], ["t"]),
        node("Range", ["zero", "t", "one"], ["p"]), node("Cast", ["p"], ["pf"], to=kind),
        node("Unsqueeze", ["pf", "ax"], ["pu"]), node("Mul", ["pu", "freq"], ["angle"]),
        node("Sin", ["angle"], ["sin"]), node("Cos", ["angle"], ["cos"]),
        node("Concat", ["sin", "cos"], ["table"], axis=1), node("Add", ["x", "table"], ["a"]),
        node("Cast", ["t"], ["tf"], to=kind), node("Sqrt", ["tf"], ["root"]), node("Div", ["a", "root"], ["y"])],
        ["N", "T", 4], ["N", "T", 4],
        {"zero": np.int64(0), "one": np.int64(1), "ax": ints(1), "freq": floats(1, 2).astype(dtype)},
        kind=kind, result=kind)


def attention(kind=T.FLOAT):
    """Iloczyn podzielony przez pierwiastek z długości, jak w warstwie uwagi."""
    dtype = helper.tensor_dtype_to_np_dtype(kind)
    return network([
        node("MatMul", ["x", "w"], ["q"]), node("Transpose", ["x"], ["k"], perm=[0, 2, 1]),
        node("MatMul", ["q", "k"], ["s"]), node("Shape", ["x"], ["sh"]), node("Gather", ["sh", "i"], ["n"]),
        node("Cast", ["n"], ["f"], to=kind), node("Sqrt", ["f"], ["r"]), node("Div", ["s", "r"], ["y"])],
        ["N", "T", 4], ["N", "T", "T"], {"w": floats(4, 4).astype(dtype), "i": np.int64(1)}, kind=kind, result=kind)


def only_size():
    """Relu służy wyłącznie do odczytania rozmiaru."""
    return network([node("Relu", ["x"], ["r"]), node("Shape", ["r"], ["sh"]),
                    node("ReduceProd", ["sh"], ["p"], keepdims=1), node("Reshape", ["x", "p"], ["flat"]),
                    node("Tanh", ["flat"], ["y"])], ["N", 3], [None], described=[info("r", T.FLOAT, ["N", 3])])


def sized_choice():
    """Warunek if, którego gałęzie i próg korzystają z wartości policzonych z rozmiaru."""
    then = helper.make_graph([node("Reshape", ["h", "all"], ["a"])], "then", [], [info("a", T.FLOAT, ["k"])])
    other = helper.make_graph([node("Neg", ["h"], ["m"]), node("Reshape", ["m", "all"], ["b"])], "else", [],
                              [info("b", T.FLOAT, None)])
    return network([node("MatMul", ["x", "w"], ["h"]), node("Shape", ["h"], ["sh"]),
                    node("ReduceProd", ["sh"], ["all"], keepdims=1), node("Gather", ["sh", "zero"], ["n"]),
                    node("Cast", ["n"], ["limit"], to=T.FLOAT), node("ReduceMax", ["x"], ["top"], keepdims=0),
                    node("Greater", ["top", "limit"], ["test"]),
                    node("If", ["test"], ["c"], then_branch=then, else_branch=other), node("Tanh", ["c"], ["y"])],
                   ["N", 4], [None], {"w": floats(4, 3), "zero": np.int64(0)})


def from_size(nodes, weights=None, last="v", output=(None,)):
    """Sieć y = x + v, gdzie v powstaje z n, czyli z wymiaru N."""
    nodes = [*nodes, node("Add", ["x", last], ["y"])]
    weights = {"first": ints(0), **(weights or {})}
    for start in (node("Gather", ["sh", "first"], ["n"]), node("Shape", ["x"], ["sh"])):
        if any(start.output[0] in n.input for n in nodes):
            nodes.insert(0, start)
    used = {name for n in nodes for name in n.input}
    return network(nodes, ["N"], output, {name: value for name, value in weights.items() if name in used})


class FromSizes(Commands):
    accepted = Lengths.check

    def operators(self):
        text = self.program.read_text(encoding="utf-8")
        return [line.split("= ")[1].split("(")[0] for line in text.splitlines() if line.startswith("    let")]

    def test_shape_computed_from_the_input(self):
        for size, report in self.accepted(heads(), (1, 2, 9), batch=2, seq=None):
            self.assertEqual(report["precomputed"], {"floats": [], "removed_operations": 8, "removed_weights": 3,
                "values": [{"name": "target", "operator": "Concat", "dtype": "i64", "shape": [4]}]})
            self.assertEqual(report["original"]["structure"], {
                "exact": True, "operations": 13, "unchanged": 5, "precomputed": 1, "unneeded": 7})
            self.assertEqual(report["original"]["layers"]["precomputed"], 1)
            self.assertNotIn("constant(", self.program.read_text(encoding="utf-8"))

    def test_table_of_positions(self):
        for size, report in self.accepted(positions(), (1, 3, 40), N=2, T=None):
            found = report["precomputed"]
            self.assertEqual([v["name"] for v in found["values"]], ["t"])
            self.assertEqual([(v["operator"], v["shape"]) for v in found["floats"]],
                             [("Sin", [size, 2]), ("Cos", [size, 2])])
            # Działania, które AIM zna, zostają. Ich usunięcie mogłoby zmienić optymalizację.
            self.assertEqual(self.operators()[2:4], ["f32", "sqrt"])

    def test_value_used_only_for_its_size(self):
        for size, report in self.accepted(only_size(), (1, 2, 6), N=None):
            self.assertEqual(self.operators(), ["reshape", "tanh"])
            self.assertEqual(report["original"]["structure"]["unneeded"], 2)

    def test_condition_with_values_from_sizes(self):
        for size, report in self.accepted(sized_choice(), (1, 2, 5), N=None):
            self.assertTrue(report["verification"]["branches_complete"])
            self.assertEqual([v["name"] for v in report["precomputed"]["values"]], ["all", "n"])
            self.assertIn("if top > limit", self.program.read_text(encoding="utf-8"))

    def test_older_comparisons_without_a_shape_in_onnx(self):
        """Przed opsetem 16, a w ONNX 1.17 zawsze, opis LessOrEqual i GreaterOrEqual jest bez kształtu."""
        for opset in (13, 15, 16):
            for kind in ("LessOrEqual", "GreaterOrEqual"):
                model = network([node("Shape", ["x"], ["shape"]), node("Gather", ["shape", "one"], ["t"], axis=0),
                                 node("Range", ["zero", "t", "one"], ["steps"]), node(kind, ["steps", "one"], ["early"]),
                                 node("Where", ["early", "a", "b"], ["mask"]), node("Mul", ["x", "mask"], ["y"])],
                                ["N", "T"], ["N", "T"], {"zero": np.int64(0), "one": np.int64(1),
                                                         "a": np.float32(2), "b": np.float32(3)}, opset=opset)
                with self.subTest(kind, opset=opset):
                    sized, program = Differences.prepared(self, model, N=2, T=4)
                    mask = {t.name: numpy_helper.to_array(t).tolist() for t in sized.model.graph.initializer}["mask"]
                    self.assertEqual(mask, [2, 2, 3, 3] if kind == "LessOrEqual" else [3, 2, 2, 2])
                    try:
                        check_optimized(sized, program)
                    except ValueError as exc:  # Nowsze wersje ONNX Runtime nie zamieniają takiego porównania na stałą.
                        self.assertIn(f"działania {kind}, które daje 'early'", str(exc))

    def test_condition_with_an_older_comparison(self):
        """Porównanie na danych zostaje w programie, więc jego opis bez kształtu nie przeszkadza."""
        model = choice()
        model.opset_import[0].version, model.graph.node[2].op_type = 13, "LessOrEqual"
        del model.graph.node[1].attribute[:]
        for _ in self.accepted(model, (1, 3), N=None):
            pass

    def test_condition_on_sizes_alone_is_never_computed(self):
        then = helper.make_graph([node("Relu", ["x"], ["a"])], "then", [], [info("a", T.FLOAT, None)])
        other = helper.make_graph([node("Neg", ["x"], ["b"])], "else", [], [info("b", T.FLOAT, None)])
        model = network([node("Shape", ["x"], ["sh"]), node("Gather", ["sh", "zero"], ["n"]),
                         node("Greater", ["n", "three"], ["test"]),
                         node("If", ["test"], ["y"], then_branch=then, else_branch=other)],
                        ["N", 2], ["N", 2], {"zero": np.int64(0), "three": np.int64(3)})
        for size, side in ((2, "else"), (5, "then")):
            report = self.convert(model, "--json", N=size)
            self.assertEqual([v["name"] for v in report["precomputed"]["values"]], ["n"])
            self.assertEqual(report["verification"]["conditions"][0][side], 16)

    def test_branch_result_without_a_type(self):
        """ONNX pozwala pominąć typ wyniku gałęzi, a zwykła konwersja to przyjmuje."""
        model = choice()
        for attr in model.graph.node[3].attribute:
            attr.g.output[0].ClearField("type")
        for _ in self.accepted(model, (1, 3), N=None):
            pass

    def test_operation_outside_the_list_is_named(self):
        def message(*nodes, **weights):
            return self.refused(from_size([*nodes, node("Cast", ["r"], ["v"], to=T.FLOAT)], weights), N=3)

        weights = {"zero": np.int64(0), "one": np.int64(1)}
        longest = node("ReduceMax", ["sh"], ["m"], keepdims=0)
        direct = message(longest, node("Range", ["zero", "m", "one"], ["r"]), **weights)
        self.assertIn("Zależą od wyniku 'm' działania ReduceMax, a tego działania AIM nie liczy z góry", direct)
        later = message(longest, node("Add", ["m", "one"], ["e"]), node("Range", ["zero", "e", "one"], ["r"]), **weights)
        self.assertIn("wyniku 'm' działania ReduceMax", later)
        branches = [helper.make_graph([node("Identity", [source], [name])], name, [], [info(name, T.INT64, None)])
                    for name, source in (("a", "one"), ("b", "four"))]
        chosen = message(node("Gather", ["sh", "zero"], ["len"]), node("Less", ["len", "four"], ["test"]),
                         node("If", ["test"], ["m"], then_branch=branches[0], else_branch=branches[1]),
                         node("Range", ["zero", "m", "one"], ["r"]), four=np.int64(4), **weights)
        self.assertIn("wyniku 'm' działania If, a tego działania AIM nie liczy z góry", chosen)
        branches = [helper.make_graph([node("Concat", ["len", "rest"], [name + "s"], axis=0),
                                       node("Reshape", ["x", name + "s"], [name])], name, [], [info(name, T.FLOAT, None)])
                    for name in ("a", "b")]
        inside = self.refused(network([
            node("Shape", ["x"], ["sh"]), node("Slice", ["sh", "first", "second"], ["len"]),
            node("ReduceMax", ["x"], ["top"], keepdims=0), node("Greater", ["top", "limit"], ["test"]),
            node("If", ["test"], ["c"], then_branch=branches[0], else_branch=branches[1]), node("Abs", ["c"], ["y"])],
            ["N", 4], ["N", 4], {"first": ints(0), "second": ints(1), "rest": ints(-1), "limit": np.float32(1)}), N=3)
        self.assertIn("wyniku 'as' działania Concat, a w gałęziach if AIM niczego nie liczy z góry", inside)
        # Gdy rozmiar naprawdę zależy od danych albo samych stałych, zostaje dawne wyjaśnienie.
        data = message(node("ReduceMax", ["x"], ["d"], keepdims=0), node("Cast", ["d"], ["m"], to=T.INT64),
                       node("Range", ["zero", "m", "one"], ["r"]), **weights)
        self.assertIn("Zależą od danych", data)
        mixed = message(node("ReduceMax", ["x"], ["d"], keepdims=0), node("Cast", ["d"], ["di"], to=T.INT64),
                        node("Gather", ["sh", "zero"], ["len"]), node("Clip", ["len", "di"], ["m"]),
                        node("Range", ["zero", "m", "one"], ["r"]), **weights)
        self.assertIn("Zależą od danych", mixed)
        both = message(longest, node("ReduceMax", ["x"], ["d"], keepdims=0), node("Cast", ["d"], ["di"], to=T.INT64),
                       node("Range", ["di", "m", "one"], ["r"]), one=np.int64(1))
        self.assertIn("Zależą od danych", both)
        fixed = message(node("ReduceMax", ["three"], ["m"], keepdims=0), node("Range", ["zero", "m", "one"], ["r"]),
                        three=ints(3), **weights)
        self.assertIn("Zależą od danych albo od działań na stałych", fixed)

    def test_shape_inside_a_branch_is_refused(self):
        then = helper.make_graph([node("Shape", ["x"], ["s"]), node("Reshape", ["x", "s"], ["a"])], "then", [],
                                 [info("a", T.FLOAT, None)])
        other = helper.make_graph([node("Neg", ["x"], ["b"])], "else", [], [info("b", T.FLOAT, None)])
        model = network([node("ReduceMax", ["x"], ["top"], keepdims=0), node("Greater", ["top", "limit"], ["test"]),
                         node("If", ["test"], ["y"], then_branch=then, else_branch=other)], ["N", 2], ["N", 2],
                        {"limit": np.float32(1)})
        self.assertIn("'Shape'", self.refused(model, N=3))

    def test_values_inside_a_branch_are_never_computed(self):
        then = helper.make_graph([node("Concat", ["n", "two"], ["s"], axis=0), node("Reshape", ["x", "s"], ["a"])],
                                 "then", [], [info("a", T.FLOAT, None)])
        other = helper.make_graph([node("Neg", ["x"], ["b"])], "else", [], [info("b", T.FLOAT, None)])
        model = network([node("Shape", ["x"], ["sh"]), node("Gather", ["sh", "first"], ["n"]),
                         node("ReduceMax", ["x"], ["top"], keepdims=0), node("Greater", ["top", "limit"], ["test"]),
                         node("If", ["test"], ["y"], then_branch=then, else_branch=other)], ["N", 2], ["N", 2],
                        {"limit": np.float32(1), "first": ints(0), "two": ints(2)})
        self.assertIn("Nie udało się ustalić wymiarów wyniku 'a'", self.refused(model, N=3))

    def test_every_listed_operator_gives_the_value_from_the_original(self):
        f, i = np.float32, np.int64
        to_float, cast = [node("Cast", ["v"], ["z"], to=T.FLOAT)], node("Cast", ["n"], ["f"], to=T.FLOAT)
        weights = {"zero": i(0), "one": i(1), "two": ints(2), "three": ints(3), "axis": ints(0), "half": f([.5])}
        cases = {
            "Size": [node("Size", ["x"], ["v"])], "Slice": [node("Slice", ["sh", "axis", "two"], ["v"])],
            "Squeeze": [node("Squeeze", ["n", "axis"], ["v"])], "Identity": [node("Identity", ["n"], ["v"])],
            "Transpose": [node("Transpose", ["n"], ["v"])], "Gather": [node("Gather", ["sh", "zero"], ["v"])],
            **{op: [node(op, ["n", "three"], ["v"])] for op in ("Add", "Sub", "Mul", "Div", "Mod", "Min", "Max", "Pow")},
            **{op: [node("Sub", ["n", "three"], ["d"]), node(op, ["d"], ["v"])] for op in ("Neg", "Abs", "Sign")},
            **{op: [node(op, ["n", "three"], ["c"]), node("Where", ["c", "n", "two"], ["v"])]
               for op in ("Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual")},
            **{op: [node("Less", ["n", "three"], ["c"]), node("Equal", ["n", "two"], ["e"]),
                    node(op, ["c", "e"], ["v"])] for op in ("And", "Or")},
            "Not": [node("Less", ["n", "three"], ["c"]), node("Not", ["c"], ["v"])],
            "ReduceSum": [node("Concat", ["n", "two"], ["c"], axis=0), node("ReduceSum", ["c"], ["v"])],
            "ReduceProd": [node("Concat", ["n", "two"], ["c"], axis=0), node("ReduceProd", ["c"], ["v"])],
            "Expand": [cast, node("Expand", ["f", "n"], ["z"])], "Tile": [cast, node("Tile", ["f", "n"], ["z"])],
            "ConstantOfShape": [node("ConstantOfShape", ["n"], ["z"], value=numpy_helper.from_array(f([.3])))],
            **{op: [cast, node("Mul", ["f", "half"], ["h"]), node(op, ["h"], ["u"]), node("Sign", ["u"], ["g"]),
                    node("Mul", ["u", "g"], ["z"])] for op in ("Exp", "Log", "Sqrt", "Sin", "Cos", "Atan")},
        }
        used = {"Shape", "Cast", "Concat", "Where", "Unsqueeze", "Reshape", "Range"}  # W pozostałych testach.
        self.assertEqual(cases.keys() | used, sizes.PRECOMPUTED)
        for op, nodes in cases.items():
            tail = [] if nodes[-1].output[0] == "z" else to_float
            model = from_size([*nodes, *tail], weights, last="z")
            for size in (1, 2, 5):
                if op == "Size":  # ONNX Runtime nie zamienia go na stałą.
                    self.assertIn("działania Size", self.refused(model, N=size))
                    continue
                with self.subTest(op, size=size):
                    report = self.convert(model, "--json", N=size)
                    self.assertTrue(report["original"]["exact"])
                    left = {n.op_type for n in load_program(self, self.program).graph.node}
                    self.assertFalse(left & {"Shape", "Size", "Sin", "Cos", "Atan", "Sign", "Where", "Range", "Expand"})

    def test_operations_on_constants_alone_stay_or_are_refused(self):
        """AIM nie wylicza za autora sieci tego, co nie zależy od rozmiaru."""
        model = network([node("Exp", ["w"], ["e"]), node("Mul", ["x", "e"], ["y"])], ["N", 3], ["N", 3],
                        {"w": floats(3)})
        report = self.convert(model, "--json", N=2)
        self.assertEqual(report["precomputed"]["removed_operations"], 0)
        self.assertEqual(self.operators()[0], "exp")
        model.graph.node[0].op_type = "Sin"
        self.assertIn("'Sin'", self.refused(model, N=2))
        # Stała jest jednak dozwolonym argumentem działania na rozmiarach.
        model = from_size([node("Neg", ["minus"], ["p"]), node("Mul", ["n", "p"], ["m"]),
                           node("Cast", ["m"], ["v"], to=T.FLOAT)], {"minus": ints(-3)})
        self.assertEqual(self.convert(model, "--json", N=4)["precomputed"]["values"][0]["name"], "m")

    def test_waste_already_in_the_original_is_refused(self):
        model = only_size()
        model.graph.node.insert(1, node("Neg", ["x"], ["unused"]))
        self.assertIn("'unused' nie wpływa na wyjście", self.refused(model, N=2))
        model = only_size()
        model.graph.node.insert(2, node("Size", ["r"], ["unused"]))
        self.assertIn("'unused' nie wpływa na wyjście", self.refused(model, N=2))
        model = only_size()
        model.graph.initializer.append(numpy_helper.from_array(floats(2), "zapas"))
        self.assertIn("Nieużywana waga", self.refused(model, N=2))

    def test_output_that_depends_only_on_size_is_refused(self):
        model = network([node("Shape", ["x"], ["s"]), node("Cast", ["s"], ["f"], to=T.FLOAT),
                         node("Sin", ["f"], ["y"])], ["N", 3], [2])
        self.assertIn("zależy tylko od rozmiaru", self.refused(model, N=2))


def load_program(test, path):
    test.cli("build", path)
    model = onnx.load(path.with_suffix(".onnx"))
    for suffix in (".onnx", ".safetensors"):
        path.with_suffix(suffix).unlink()
    return model


class Traps(Commands):
    def test_data_dependent_size_is_refused(self):
        """Próby nie przekraczają 255, więc uruchomienie modelu pokazałoby mylący rozmiar 0."""
        nodes = [node("Greater", ["x", "limit"], ["g"]), node("NonZero", ["g"], ["z"])]
        for tail in ([node("Shape", ["z"], ["s"]), node("Cast", ["s"], ["f"], to=T.FLOAT),
                      node("ReduceSum", ["f"], ["v"], keepdims=0)],
                     [node("Cast", ["z"], ["f"], to=T.FLOAT), node("ReduceSum", ["f"], ["v"], keepdims=0)]):
            model = network([*nodes, *tail, node("Add", ["x", "v"], ["y"])], ["N"], ["N"], {"limit": np.float32(300)})
            self.assertIn("'NonZero'", self.refused(model, N=3))
        # Zakres z danych ma dozwolone działania, ale nieznany rozmiar.
        model = network([node("ReduceMax", ["x"], ["m"], keepdims=0), node("Cast", ["m"], ["k"], to=T.INT64),
                         node("Range", ["zero", "k", "one"], ["r"]), node("Size", ["r"], ["s"]),
                         node("Cast", ["s"], ["v"], to=T.FLOAT), node("Add", ["x", "v"], ["y"])], ["N"], ["N"],
                        {"zero": np.int64(0), "one": np.int64(1)})
        self.assertIn("wyniku 'r' działania Range", self.refused(model, N=3))

    def test_sizes_come_from_operations_and_not_from_descriptions(self):
        model = only_size()
        model.graph.value_info[0].CopyFrom(info("r", T.FLOAT, [1, 3]))
        self.assertIn("'r' ma typ f32 [5, 3], a plik ONNX podaje f32 [1, 3]", self.refused(model, N=5))

    def test_values_are_computed_on_one_thread(self):
        seen = []
        real = precompute.make_session

        def counted(model, **options):
            session = real(model, **options)
            seen.append(session.get_session_options().intra_op_num_threads)
            return session
        with patch.object(precompute, "make_session", counted):
            message = self.convert(positions(), N=1, T=7)
        self.assertEqual(set(seen), {1})
        self.assertIn("Na kilku wątkach", message)

    def test_huge_values_are_refused_before_any_computation(self):
        big = np.int64(10**6)
        cases = {
            "Range": [node("Squeeze", ["n"], ["s"]), node("Mul", ["s", "big"], ["e"]),
                      node("Range", ["zero", "e", "one"], ["r"]), node("ReduceSum", ["r"], ["q"])],
            "Expand": [node("Mul", ["n", "big"], ["e"]), node("Expand", ["n", "e"], ["r"]), node("ReduceSum", ["r"], ["q"])],
            "Tile": [node("Mul", ["n", "big"], ["e"]), node("Tile", ["n", "e"], ["r"]), node("ReduceSum", ["r"], ["q"])],
            "ConstantOfShape": [node("Mul", ["n", "big"], ["e"]), node("ConstantOfShape", ["e"], ["r"]),
                                node("Size", ["r"], ["q"])],
        }
        weights = {"zero": np.int64(0), "one": np.int64(1), "big": big}
        for name, nodes in cases.items():
            model = from_size([*nodes, node("Cast", ["q"], ["v"], to=T.FLOAT)], weights)
            with self.subTest(name), patch.object(cli, "compare", side_effect=AssertionError):
                self.assertRegex(self.refused(model, N=50), "Zbyt duży tensor")
        # Rozgłaszanie: z [1, N] i [N, 1] powstaje N razy N.
        model = from_size([node("Squeeze", ["n"], ["s"]), node("Range", ["zero", "s", "one"], ["p"]),
                           node("Unsqueeze", ["p", "first"], ["a"]), node("Unsqueeze", ["p", "second"], ["b"]),
                           node("Sub", ["a", "b"], ["d"]), node("ReduceSum", ["d"], ["q"]),
                           node("Cast", ["q"], ["v"], to=T.FLOAT)],
                          {"zero": np.int64(0), "one": np.int64(1), "second": ints(1)}, output=[1, "N"])
        self.assertIn("'d'", self.refused(model, N=30000))
        self.convert(model, N=3)

    def test_size_beyond_64_bits_is_refused(self):
        """4 razy 2^62 to w liczbach 64-bitowych zero, więc samo wnioskowanie ONNX widzi pusty tensor."""
        model = from_size([node("Concat", ["n"] * 4, ["c"], axis=0), node("Tile", ["c", "huge"], ["t"]),
                           node("Size", ["t"], ["s"]), node("Cast", ["s"], ["v"], to=T.FLOAT)], {"huge": ints(2**62)})
        self.assertIn("Zbyt duży tensor", self.refused(model, N=3))

    def test_range_beyond_exact_floats_is_refused(self):
        """Wnioskowanie ONNX liczy długość w f64, a tam 2^60 i 2^60 + 3 to ta sama liczba."""
        model = from_size([node("Squeeze", ["n"], ["s"]), node("Add", ["s", "far"], ["e"]),
                           node("Range", ["far", "e", "one"], ["r"]), node("Size", ["r"], ["q"]),
                           node("Cast", ["q"], ["v"], to=T.FLOAT)], {"far": np.int64(2**60), "one": np.int64(1)})
        self.assertIn("spoza bezpiecznego zakresu", self.refused(model, N=3))

    def test_other_size_than_announced_is_refused(self):
        class Wrong:
            def run(self, *args):
                return [np.zeros(9, np.int64)]
        model = from_size([node("Add", ["n", "first"], ["a"]), node("Cast", ["a"], ["v"], to=T.FLOAT)])
        with patch.object(precompute, "make_session", lambda *args, **options: Wrong()):
            self.assertIn("a ONNX zapowiada int64 [1]", self.refused(model, N=3))

    def test_weights_that_disappear_are_checked(self):
        nodes = [node("Cast", ["n"], ["f"], to=T.FLOAT), node("Mul", ["f", "extra"], ["m"]), node("Size", ["m"], ["s"]),
                 node("Cast", ["s"], ["v"], to=T.FLOAT)]
        self.assertIn("NaN", self.refused(from_size(nodes, {"extra": np.float32(np.nan)}), N=2))
        model = from_size(nodes, {"extra": np.float32(1)})
        model.graph.initializer.append(numpy_helper.from_array(np.ones(2, np.float32), "x"))
        with patch.object(precompute, "make_session", side_effect=AssertionError):
            self.assertIn("nie może być równocześnie wejściem", self.refused(model, N=2))
        for value, reason in (([1, 2], "pojedynczej liczby"), ([np.inf], "NaN lub nieskończoność")):
            value = numpy_helper.from_array(np.array(value, np.float32))
            model = from_size([node("ConstantOfShape", ["n"], ["c"], value=value), node("Size", ["c"], ["s"]),
                               node("Cast", ["s"], ["v"], to=T.FLOAT)])
            self.assertIn(reason, self.refused(model, N=2))

    def test_sum_of_sizes_in_the_original_has_a_limit(self):
        nodes = [node("Relu", ["x" if i == 0 else f"r{i - 1}"], [f"r{i}"]) for i in range(5)]
        model = network([*nodes, node("Size", ["r4"], ["s"]), node("Cast", ["s"], ["f"], to=T.FLOAT),
                         node("Add", ["x", "f"], ["y"])], ["N", 160], ["N", 160])
        resize({"N": 50}, model, Limits(bytes=1 << 16))
        model = network([*nodes, node("Size", ["r4"], ["s"]), node("Cast", ["s"], ["f"], to=T.FLOAT),
                         node("Add", ["x", "f"], ["y"])], ["N", 160], ["N", 160])
        with self.assertRaisesRegex(ValueError, "Za duża suma"):
            resize({"N": 100}, model, Limits(bytes=1 << 16))

    def test_sum_of_computed_values_has_a_limit(self):
        """Każda tablica mieści się w limicie, a wszystkie razem nie."""
        nodes = [node("Squeeze", ["n"], ["s"]), node("Range", ["zero", "s", "one"], ["p0"])]
        nodes += [node("Add", [f"p{i}", "one"], [f"p{i + 1}"]) for i in range(9)]
        nodes += [node("Cast", ["p9"], ["v"], to=T.FLOAT)]
        weights = {"zero": np.int64(0), "one": np.int64(1)}
        resize({"N": 100}, from_size(nodes, weights), Limits(bytes=1 << 20))
        with self.assertRaisesRegex(ValueError, "Za dużo wartości liczonych z góry"):
            resize({"N": 14000}, from_size(nodes, weights), Limits(bytes=1 << 20))

    def test_limits_are_checked_on_the_original_and_on_the_prepared_network(self):
        resize({"batch": 1, "seq": 2}, heads(), Limits(steps=13))
        with self.assertRaisesRegex(ValueError, "Za dużo działań"):
            resize({"batch": 1, "seq": 2}, heads(), Limits(steps=12))
        # Duży wynik, który potem znika, też musi się zmieścić, bo oryginał i tak go policzy.
        model = network([node("MatMul", ["x", "w"], ["h"]), node("Size", ["h"], ["s"]),
                         node("Cast", ["s"], ["f"], to=T.FLOAT), node("Add", ["x", "f"], ["y"])],
                        ["N", 1], ["N", 1], {"w": floats(1, 200)})
        with self.assertRaisesRegex(ValueError, "'h'"):
            resize({"N": 200}, model, Limits(bytes=1 << 16))

    def test_nothing_runs_before_the_prepared_network_is_checked(self):
        """Oryginał i program uruchamiamy dopiero po kontroli budowy wersji do tłumaczenia."""
        self.save(heads())
        with patch.object(cli, "check_structure", side_effect=ValueError("stop")), \
                patch("aim_lang.net.verify.make_session", side_effect=AssertionError), \
                patch("aim_lang.net.origin.make_session", side_effect=AssertionError):
            self.assertIn("stop", self.refused(heads(), batch=1, seq=2))

    def test_integer_division_that_would_stop_the_process_is_refused(self):
        least = np.array([np.iinfo(np.int64).min])
        for op in ("Div", "Mod"):
            model = from_size([node("Sub", ["n", "two"], ["d"]), node(op, ["six", "d"], ["q"]),
                               node("Cast", ["q"], ["v"], to=T.FLOAT)], {"two": ints(2), "six": ints(6)})
            self.assertIn("dzieli przez zero", self.refused(model, N=2))
            self.convert(model, N=5)
            # Wynik znika, bo potrzebny jest tylko jego rozmiar, ale oryginał i tak by go policzył.
            model = from_size([node("Sub", ["n", "two"], ["d"]), node(op, ["least", "d"], ["q"]),
                               node("Size", ["q"], ["s"]), node("Cast", ["s"], ["v"], to=T.FLOAT)],
                              {"two": ints(2), "least": least})
            self.assertIn("przekracza zakres", self.refused(model, N=1))
            # Dzielnik z danych poznalibyśmy dopiero w trakcie obliczeń.
            model = network([node(op, ["x", "x"], ["q"]), node("Size", ["q"], ["s"]), node("Mul", ["x", "s"], ["y"])],
                            ["N"], ["N"], kind=T.INT64, result=T.INT64)
            self.assertIn("wymaga liczb zmiennoprzecinkowych", self.refused(model, N=2))

    def only_size(self, nodes, weights, shape=("N", 1, 1, 1)):
        """Sieć, w której wynik 'q' służy tylko do odczytania rozmiaru, więc znika z programu."""
        return network([*nodes, node("Shape", ["q"], ["shape"]), node("Cast", ["shape"], ["f"], to=T.FLOAT),
                        node("ReduceSum", ["f"], ["sum"], keepdims=0), node("Add", ["x", "sum"], ["y"])],
                       list(shape), list(shape), weights)

    def test_removed_operation_gets_the_same_checks(self):
        """Za krótkie przesunięcie Conv kończy proces ONNX Runtime, a wnioskowanie ONNX go nie zauważa."""
        conv = node("Conv", ["x", "k", "b"], ["q"])
        weights = {"k": np.ones((64, 1, 1, 1), np.float32), "b": np.ones(1, np.float32)}
        branches = [helper.make_graph([node(*args)], name, [], [info(args[2][0], T.FLOAT, None)]) for args, name in (
            (("Conv", ["x", "k", "b"], ["c"]), "then"), (("Conv", ["x", "k", "k0"], ["d"]), "else"))]
        inside = [node("ReduceMax", ["x"], ["top"], keepdims=0), node("Greater", ["top", "limit"], ["test"]),
                  node("If", ["test"], ["q"], then_branch=branches[0], else_branch=branches[1])]
        gemm = [node("Flatten", ["x"], ["flat"]), node("Gemm", ["flat", "g"], ["q"])]
        clip = [node("Clip", ["x", "low", "high"], ["q"])]
        for nodes, more, reason in (
                ([conv], {}, "Conv"), (inside, {"k0": np.ones(64, np.float32), "limit": np.float32(1)}, "Conv"),
                (gemm, {"g": np.ones((2, 3), np.float32)}, "Gemm"),
                (clip, {"low": np.zeros(2, np.float32), "high": np.float32(1)}, "Clip")):
            with self.subTest(reason), patch.object(precompute, "make_session", side_effect=AssertionError), \
                    patch.object(cli, "compare", side_effect=AssertionError):
                keep = {name: value for name, value in {**weights, **more}.items()
                        if reason == "Conv" or name not in weights}
                self.assertIn(reason, self.refused(self.only_size(nodes, keep), N=2))
        weights["b"] = np.ones(64, np.float32)
        self.convert(self.only_size([conv], weights), N=2)
        branches = [helper.make_graph([node(*args)], name, [], [info(args[2][0], T.FLOAT, None)]) for args, name in (
            (("ReduceMax", ["x"], ["c"]), "then"), (("Neg", ["x"], ["d"]), "else"))]
        inside[2] = node("If", ["test"], ["q"], then_branch=branches[0], else_branch=branches[1])
        self.assertIn("Gałęzie if dla 'q'", self.refused(self.only_size(inside, {"limit": np.float32(1)}), N=2))

    def test_wrong_types_are_refused_without_a_trace(self):
        i64, f64 = np.ones(4, np.int64), np.ones(4, np.float64)
        cases = {"Add f64": [node("Add", ["x", "w"], ["y"])], "Exp i64": [node("Exp", ["w"], ["e"]), node("Add", ["x", "e"], ["y"])],
                 "Where": [node("Where", ["w", "x", "x"], ["y"])], "Gather": [node("Gather", ["x", "w"], ["y"])],
                 "Reshape": [node("Reshape", ["x", "w"], ["y"])],
                 "Cast": [node("Cast", ["x"], ["c"], to=T.COMPLEX64), node("Cast", ["c"], ["y"], to=T.FLOAT)]}
        for name, nodes in cases.items():
            weight = {} if name == "Cast" else {"w": i64 if name in ("Exp i64", "Where") else f64}
            with self.subTest(name):
                self.assertIn("Niepoprawna sieć ONNX", self.refused(network(nodes, ["N", 4], ["N", 4], weight), N=4))

    def test_scalar_instead_of_a_shape_is_refused(self):
        for kind in ("Reshape", "Expand", "Tile"):
            with self.subTest(kind):
                self.refused(network([node(kind, ["x", "w"], ["y"])], ["N", 4], ["N", 4], {"w": np.int64(-1)}), N=3)
        self.refused(network([node("Shape", ["x"], ["shape"]), node("Gather", ["shape", "zero"], ["n"]),
                              node("ConstantOfShape", ["n"], ["c"]), node("Add", ["x", "c"], ["y"])],
                             ["N"], ["N"], {"zero": np.int64(0)}), N=3)

    def test_shape_up_to_the_largest_end(self):
        model = network([node("Shape", ["x"], ["shape"], start=1, end=2**63 - 1), node("Cast", ["shape"], ["f"], to=T.FLOAT),
                         node("Add", ["x", "f"], ["y"])], ["N", "T"], ["N", "T"])
        self.assertTrue(self.convert(model, "--json", N=2, T=3)["ok"])

    def test_description_that_is_not_a_tensor_is_refused(self):
        kind = helper.make_sequence_type_proto(helper.make_tensor_type_proto(T.INT64, [1]))
        model = self.only_size([node("Relu", ["x"], ["q"])], {})
        model.graph.value_info.append(helper.make_value_info("shape", kind))
        self.assertIn("'shape'", self.refused(model, N=2))

    def test_long_chain_of_sizes(self):
        nodes = [node("Identity", ["n"], ["p0"]), *(node("Neg", [f"p{i}"], [f"p{i + 1}"]) for i in range(1500)),
                 node("Cast", ["p1500"], ["v"], to=T.FLOAT)]
        sized = resize({"N": 3}, from_size(nodes), DEFAULT)
        self.assertEqual(len(sized.model.graph.node), 2)

    def test_model_for_one_length_names_the_computation(self):
        model = from_size([node("Gather", ["table", "n"], ["v"])], {"table": floats(8)})
        self.convert(model, N=7)
        # Indeks zależy od rozmiaru, a odczyt z tabeli zostaje w programie.
        self.assertIn("tylko dla długości", self.refused(model, N=9))
        model = from_size([node("Gather", ["table", "n"], ["k"]), node("Cast", ["k"], ["v"], to=T.FLOAT)],
                          {"table": ints(5, 6, 7)})
        self.assertIn("z góry działania Gather, które daje 'k'", self.refused(model, N=9))


class DeliberateFaults(Commands):
    prepared = Differences.prepared

    def check(self, model, **values):
        sized, program = self.prepared(model, **values)
        check_structure(sized, values)
        return sized, program

    def test_changed_constant_in_a_finished_program(self):
        from safetensors.numpy import load_file, save
        self.convert(positions(), N=1, T=5)
        weights = self.root / "siec.weights.safetensors"
        arrays = load_file(weights)
        arrays["sin"][3, 1] = np.nextafter(arrays["sin"][3, 1], np.float32(2))
        raw, old = save(arrays), cli.digest(weights.read_bytes())
        weights.write_bytes(raw)
        self.program.write_text(self.program.read_text(encoding="utf-8").replace(old, cli.digest(raw)), encoding="utf-8")
        report = self.cli("verify", self.program, "--against", self.model, "--json", *self.dims(N=1, T=5), code=1)
        self.assertEqual(report["structure"]["first_mismatch"]["reason"], "weights")
        self.assertFalse(report["original"]["exact"])

    def test_the_same_wrong_constant_in_both_versions(self):
        """Porównanie programu z wersją do tłumaczenia tego nie widzi. Musi zauważyć oryginał."""
        real = precompute.Values._compute
        for broken_op, wrong in (("Sin", lambda v: np.nextafter(v, np.float32(2))), ("Range", lambda v: v + 1),
                                 ("Gather", lambda v: v)):
            def compute(values, node_):
                value = real(values, node_)
                return wrong(value) if node_.op_type == broken_op else value
            with self.subTest(broken_op), patch.object(precompute.Values, "_compute", compute):
                if broken_op == "Gather":
                    self.convert(positions(), N=1, T=6)
                    continue
                message = self.convert(positions(), code=1, N=1, T=6)
                self.assertIn("inne bity niż oryginał", message)
                self.assertIn('"tensor"', message)
                self.assertEqual(list(self.root.glob("siec*")), [])

    def test_lost_operation_that_no_sample_reveals(self):
        """Próby nie przekraczają 255, więc brak Min z granicą 1000 widać wyłącznie w budowie."""
        model = network([node("Min", ["x", "limit"], ["m"]), node("Tanh", ["m"], ["y"])], ["N", 3], ["N", 3],
                        {"limit": np.float32(1000)})
        real = sizes._prepare

        def losing(source, limits):
            result, found = real(source, limits)
            del result.graph.node[0]
            del result.graph.initializer[:]
            result.graph.node[0].input[0] = "x"
            del result.graph.value_info[:]
            return result, found
        with patch.object(sizes, "_prepare", losing):
            self.assertIn("nie odpowiada oryginałowi", self.refused(model, N=2))
            with patch.object(cli, "check_structure", lambda *args: {}):
                with patch.object(cli, "check_optimized"):
                    self.convert(model, N=2)  # Same wyniki prób niczego by nie pokazały.
                self.assertIn("działania Min, które daje 'm'", self.refused(model, N=2))

    def test_changed_sets_of_operations_are_refused(self):
        def constant(name, value):
            return lambda graph: graph.initializer.append(numpy_helper.from_array(value, name))

        def drop(name):
            def change(graph):
                for items in (graph.node, graph.initializer):
                    for i, item in enumerate(items):
                        if (item.output[0] if hasattr(item, "output") else item.name) == name:
                            del items[i]
            return change

        def replace(name, value):
            return lambda graph: (drop(name)(graph), constant(name, value)(graph))

        def swap(graph):
            first = onnx.NodeProto.FromString(graph.node[1].SerializeToString())
            graph.node[1].CopyFrom(graph.node[2])
            graph.node[2].CopyFrom(first)

        def restore(graph):
            graph.node.insert(0, node("Shape", ["x"], ["sh"]))

        for reason, change in (
                ("nie zależy tylko od rozmiaru", replace("a", np.ones((1, 5, 4), np.float32))),
                ("nie zależy tylko od rozmiaru", constant("freq2", np.ones(1, np.float32))),
                ("nie zależy tylko od rozmiaru", constant("x", np.ones((1, 5, 4), np.float32))),
                ("została zbędna waga 'freq'", constant("freq", numpy_helper.to_array(positions().graph.initializer[3]))),
                ("inna waga 'freq'", constant("freq", np.ones((1, 2), np.float32))),
                ("brakuje rzeczy potrzebnej", drop("sin")), ("brakuje rzeczy potrzebnej", drop("root")),
                ("została zbędna wynik 'p'", constant("p", np.arange(5))),
                ("stała 'tf' nie zależy tylko od rozmiaru", constant("tf", np.float32(5))),
                ("powtórzona waga 't'", constant("t", np.int64(5))),
                ("inna kolejność", swap), ("została zbędna wynik 'sh'", restore)):
            with self.subTest(reason):
                sized, _ = self.check(positions(), N=1, T=5)
                change(sized.model.graph)
                with self.assertRaisesRegex(ValueError, reason):
                    check_structure(sized, {"N": 1, "T": 5})

    def test_constant_that_hides_dependence_on_data(self):
        """Wartość zależna od danych nie może udawać rozmiaru, nawet gdy po drodze jest Shape."""
        model = network([node("Shape", ["x"], ["sh"]), node("Cast", ["sh"], ["s"], to=T.FLOAT),
                         node("ReduceSum", ["x"], ["d"]), node("Mul", ["d", "s"], ["m"]), node("Add", ["x", "m"], ["y"])],
                        ["N"], ["N"])
        sized, _ = self.check(model, N=3)
        graph = sized.model.graph
        del graph.node[:3]
        del graph.initializer[:]
        graph.initializer.append(numpy_helper.from_array(np.ones(1, np.float32), "m"))
        with self.assertRaisesRegex(ValueError, "stała 'm' nie zależy tylko od rozmiaru"):
            check_structure(sized, {"N": 3})

    def test_constant_instead_of_a_condition_or_an_unlisted_operation(self):
        def replaced(model, name, value, **values):
            sized, _ = self.check(model, **values)
            graph = sized.model.graph
            for i, item in enumerate(graph.node):
                if item.output[0] == name:
                    del graph.node[i:i + 1]
            del graph.initializer[:]
            graph.initializer.append(numpy_helper.from_array(value, name))
            with self.assertRaisesRegex(ValueError, f"stała '{name}' nie zależy tylko od rozmiaru"):
                check_structure(sized, values)

        branches = [helper.make_graph([node(op, ["x"], [op])], op, [], [info(op, T.FLOAT, None)]) for op in ("Relu", "Neg")]
        replaced(network([node("Size", ["x"], ["n"]), node("Greater", ["n", "three"], ["test"]),
                          node("If", ["test"], ["y"], then_branch=branches[0], else_branch=branches[1])],
                         ["N"], ["N"], {"three": np.int64(3)}), "test", np.bool_(True), N=5)
        # Tanh nie ma na liście działań liczonych z góry.
        replaced(from_size([node("Cast", ["n"], ["f"], to=T.FLOAT), node("Tanh", ["f"], ["v"])]), "v",
                 np.ones(1, np.float32), N=5)

    def test_wrong_original_is_refused(self):
        sized, _ = self.check(sequence(), batch=1, seq_len=2)
        for graph in (sized.source.graph, sized.model.graph):
            graph.input[0].type.tensor_type.elem_type = T.DOUBLE
        with self.assertRaisesRegex(ValueError, "inny typ wejścia"):
            check_structure(sized, {"batch": 1, "seq_len": 2})
        sized, _ = self.check(sequence(), batch=1, seq_len=2)
        sized.source.graph.initializer.append(sized.source.graph.initializer[0])
        with self.assertRaisesRegex(ValueError, "powtórzone nazwy w oryginale"):
            check_structure(sized, {"batch": 1, "seq_len": 2})

    def test_removed_waste_of_the_original_is_refused(self):
        sized, _ = self.check(sequence(), batch=1, seq_len=2)
        sized.source.graph.initializer.append(numpy_helper.from_array(floats(1), "zapas"))
        with self.assertRaisesRegex(ValueError, "zbędne już w oryginale, waga 'zapas'"):
            check_structure(sized, {"batch": 1, "seq_len": 2})


if __name__ == "__main__":
    unittest.main()
