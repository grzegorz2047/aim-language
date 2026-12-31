"""Import funkcji z innych plików w net i net multi. Program rozwinięty ma dać ten sam graf."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T, helper
import onnxruntime as ort
from safetensors.numpy import load_file

import aim
from aim_lang.net import modules
from aim_lang.net.syntax import format_net, parse_net
from aim_lang.net.build import build_net
from aim_lang.net.modules import Modules
from aim_lang.net.multi import read_multi


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/net/uwaga"
MODULE = """# Ujemny wynik zamienia się w zero.
fn dodatnia(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    let d = a - b
    let y = relu(d)
    return y
}
fn suma(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    let y = a + b
    return y
}
"""
NET = """opset 17 ir 8
import "lib/moje.aim" as moje
net test(x: [f32; 2]) -> [f32; 2] {
    let d = neg(x)
    let y = moje.dodatnia(x, d)
    return y
}
"""
MULTI_FN = """fn dwa(a: [f32; "n", 4], b: [f32; ?, 4]) -> ([f32; "n", 4], [f32; *]) {
    let suma = Add(a, b)
    let ujemna = Neg(suma)
    let znak = Abs(ujemna)
    return (suma, znak)
}
"""
MULTI_NET = """net test(x: [f32; "N", 4], s: [f32; 1, 4]) -> ([f32; "N", 4], [f32; "N", 4]) {
    let (p, q) = dwa(x, w)
    let (y, z) = dwa(q, s)
    let r = Mul(p, y)
    return (r, z)
}
"""


class Output(io.StringIO):
    def reconfigure(self, **kwargs):
        pass


class Base(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.program = self.root / "program.aim"

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")

    def cli(self, *args, code=0):
        out, err = Output(), Output()
        with (patch.object(sys, "argv", ["aim", *map(str, args)]),
              redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit) as result):
            aim.main()
        self.assertEqual(result.exception.code, code, out.getvalue() + err.getvalue())
        return out.getvalue() + err.getvalue()


class NetImportTests(Base):
    def setUp(self):
        super().setUp()
        self.write("lib/moje.aim", MODULE)
        self.write("program.aim", NET)

    def parse(self, text):
        return parse_net(text, Modules(self.program))

    def test_import_builds_the_same_graph_as_one_file(self):
        net = self.parse(NET)
        one = parse_net(NET.replace('import "lib/moje.aim" as moje\n', MODULE.partition("fn suma")[0])
                        .replace("moje.dodatnia", "dodatnia"))
        self.assertEqual(build_net(net, {}).SerializeToString(), build_net(one, {}).SerializeToString())
        # Do samodzielnego programu trafia tylko użyta funkcja. Odczyta go też starsze AIM.
        self.assertEqual([fn.name for fn in net.functions], ["moje__dodatnia"])
        self.assertNotIn("import", format_net(net))
        self.assertEqual(parse_net(format_net(net)), net)

    def test_same_names_in_modules_program_and_values_do_not_collide(self):
        self.write("inne.aim", MODULE.replace("relu(d)", "abs(d)"))
        net = self.parse("""opset 17 ir 8
            import "lib/moje.aim" as a
            import "./inne.aim" as b
            fn a__dodatnia(x: [f32; 2]) -> [f32; 2] { let y = neg(x) return y }
            fn dodatnia(x: [f32; 2]) -> [f32; 2] { let y = exp(x) return y }
            net b__dodatnia(a: [f32; 2]) -> [f32; 2] {
                let b = a__dodatnia(a)
                let c = a.dodatnia(a, b)
                let d = b.dodatnia(b, a)
                let e = dodatnia(d)
                let f = a.suma(c, e)
                return f
            }""")
        names = [fn.name for fn in net.functions]
        self.assertEqual(len(names), len(set(names) - {net.name}))
        ops = [node.op_type for node in build_net(net, {}).graph.node]
        self.assertEqual(ops, ["Neg", "Sub", "Relu", "Sub", "Abs", "Exp", "Add"])
        self.assertEqual(parse_net(format_net(net)), net)

    def test_two_aliases_that_join_into_the_same_name_do_not_collide(self):
        body = "fn {}(x: [f32; 2]) -> [f32; 2] {{ let y = {}(x) return y }}"
        self.write("lib/moje.aim", body.format("c", "neg"))
        self.write("inne.aim", body.format("b__c", "abs"))
        net = self.parse("""opset 17 ir 8
            import "lib/moje.aim" as a__b
            import "inne.aim" as a
            net test(x: [f32; 2]) -> [f32; 2] { let p = a__b.c(x) let y = a.b__c(p) return y }""")
        self.assertEqual(len({fn.name for fn in net.functions}), 2)
        self.assertEqual([node.op_type for node in build_net(net, {}).graph.node], ["Neg", "Abs"])

    def test_cli_package_works_after_modules_are_gone(self):
        self.assertIn("OK: net test", self.cli("check", self.program))
        self.cli("build", self.program)
        report = json.loads(self.cli("verify", self.program, "--against",
                                     self.program.with_suffix(".onnx"), "--json"))
        self.assertTrue(report["ok"])
        self.assertEqual(report["files"]["lib/moje.aim"]["sha256"], sha256(MODULE.encode()).hexdigest())
        self.assertEqual(set(report["files"]), {"lib/moje.aim", "program.aim"})
        shutil.rmtree(self.root / "lib")
        package = self.program.with_suffix(".safetensors")
        self.assertEqual(json.loads(self.cli("run", package, "--tensor", "[3, -4]", "--json"))["output"], [6, 0])
        self.assertIn("Nie znaleziono modułu", self.cli("check", self.program, code=1))

    def test_errors_name_the_module_and_its_line(self):
        self.write("lib/moje.aim", MODULE.replace("relu(d)", "relu(e)"))
        with self.assertRaisesRegex(ValueError, r"2:\d+  Moduł 'lib/moje.aim', 4:19  Nieznana wartość 'e'"):
            self.parse(NET)

    def test_reject_bad_imports(self):
        self.write("duze.AIM", MODULE)
        line = 'import "lib/moje.aim" as moje\n'
        for old, new, message in (
            ("lib/moje.aim", "../moje.aim", "w katalogu programu"),
            ("lib/moje.aim", "/moje.aim", "w katalogu programu"),
            ("lib/moje.aim", "C:/moje.aim", "w katalogu programu"),
            ("lib/moje.aim", "lib\\\\moje.aim", "w katalogu programu"),
            ("lib/moje.aim", "lib/moje.txt", "w katalogu programu"),
            ("lib/moje.aim", "lib/MOJE.aim", "na dysku 'lib/moje.aim'|Nie znaleziono modułu"),
            ("lib/moje.aim", "LIB/moje.aim", "na dysku 'lib/moje.aim'|Nie znaleziono modułu"),
            ("lib/moje.aim", "duze.aim", "na dysku 'duze.AIM'|Nie znaleziono modułu"),
            ("lib/moje.aim", "program.aim", "tylko definicje fn"),
            (line, line + line, "Powtórzony alias"),
            (line, line + 'import "lib/moje.aim" as inne\n', "Nieużywany import 'inne'"),
            ("moje.dodatnia", "moje.brak", "Brak funkcji 'brak'"),
            ("moje.dodatnia", "obce.dodatnia", "Nieznany alias"),
            ("moje.dodatnia(x, d)", "moje.dodatnia + d", "wymaga wywołania"),
            ("moje.dodatnia(x, d)", "moje.dodatnia(x)", "Niepoprawne argumenty"),
            ("[f32; 2]", "[f32; 3]", "oczekiwano f32"),
            ("net test", "fn f(a: [f32; 2]) -> [f32; 2] { let b = moje.brak(a, a) return b }\nnet test",
             "Brak funkcji 'brak'"),
            # Nazwa nadana importowi nie jest częścią języka.
            ("net test", "fn f(a: [f32; 2]) -> [f32; 2] { let b = moje__dodatnia(a, a) return b }\nnet test",
             "Nieznane działanie sieci 'moje__dodatnia' w funkcji 'f'"),
        ):
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, message):
                build_net(self.parse(NET.replace(old, new)), {})
        for module in ("", "opset 17 ir 8", MODULE + "net x", 'import "a.aim" as a\n' + MODULE):
            self.write("lib/moje.aim", module)
            with self.subTest(module=module), self.assertRaisesRegex(ValueError, "tylko definicje fn"):
                self.parse(NET)
        with self.assertRaisesRegex(ValueError, "wczytanym z pliku"):
            parse_net(NET)

    def test_function_named_like_an_operator_is_never_called_by_accident(self):
        relu = "fn relu(a: [f32; 2]) -> [f32; 2] { let y = abs(a) return y }"
        self.write("lib/moje.aim", MODULE + relu)
        with self.assertRaisesRegex(ValueError, "czy 'relu' to działanie sieci"):
            self.parse(NET)
        self.write("lib/moje.aim", relu)
        net = self.parse(NET.replace("dodatnia(x, d)", "relu(d)"))
        self.assertEqual([n.op_type for n in build_net(net, {}).graph.node], ["Neg", "Abs"])

        self.write("lib/moje.aim", MODULE.replace("suma", "add"))
        self.parse(NET.replace("dodatnia", "add"))  # Symbol + nie jest wywołaniem funkcji add.

    def test_functions_call_functions_across_files(self):
        nested = MODULE + """fn obie(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
            let p = dodatnia(a, b)
            let y = suma(p, b)
            return y
        }
        fn zbedna(a: [f32; 2]) -> [f32; 2] { let y = obie(a, a) return y }
        """
        self.write("lib/moje.aim", nested)
        net = self.parse(NET.replace("moje.dodatnia", "moje.obie"))
        self.assertEqual([fn.name for fn in net.functions], ["moje__dodatnia", "moje__suma", "moje__obie"])
        self.assertEqual(parse_net(format_net(net)), net)
        expected = ["Neg", "Sub", "Relu", "Add"]
        self.assertEqual([n.op_type for n in build_net(net, {}).graph.node], expected)

        # Funkcja programu może wołać import, a własna funkcja obie nie zmienia modułu.
        local = "fn obie(a: [f32; 2], b: [f32; 2]) -> [f32; 2] { let y = moje.obie(a, b) return y }\nnet test"
        net = self.parse(NET.replace("moje.dodatnia", "obie").replace("net test", local))
        self.assertEqual([n.op_type for n in build_net(net, {}).graph.node], expected)

    def test_module_reports_wrong_order_and_never_uses_program_functions(self):
        for body, message in (
            ("suma(a, b)", "'lib/moje.aim', Funkcja 'dodatnia' może wywoływać tylko .*, a 'suma'"),
            ("dodatnia(a, b)", "Funkcja 'dodatnia' może wywoływać tylko .*, a 'dodatnia'"),
            ("moje.suma(a, b)", "Nieznany alias"),
        ):
            self.write("lib/moje.aim", MODULE.replace("a - b", body))
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, message):
                self.parse(NET)
        self.write("lib/moje.aim", MODULE.replace("relu(d)", "obca(d)"))
        text = NET.replace("net test", "fn obca(a: [f32; 2]) -> [f32; 2] { let y = abs(a) return y }\nnet test")
        with self.assertRaisesRegex(ValueError, "'moje__dodatnia' .*, a 'obca'"):
            build_net(self.parse(text.replace("neg(x)", "obca(x)")), {})
        # Moduł nie może trafić na import po nazwie, którą nadaje mu program.
        self.write("lib/moje.aim", MODULE.replace("relu(d)", "inne__suma(d, d)"))
        self.write("lib/inne.aim", MODULE)
        text = NET.replace("net test", 'import "lib/inne.aim" as inne\nnet test').replace("neg(x)", "inne.suma(x, x)")
        with self.assertRaisesRegex(ValueError, "Nieznane działanie sieci 'inne__suma'"):
            build_net(self.parse(text), {})
        self.write("lib/moje.aim", MODULE.replace("a + b", "dodatnia(a, b)"))
        text = NET.replace("moje.dodatnia", "moje.suma").replace("neg(x)", "moje__dodatnia(x, x)")
        with self.assertRaisesRegex(ValueError, "Nieznane działanie sieci 'moje__dodatnia'"):
            build_net(self.parse(text), {})

    def test_casts_and_vectors_work_in_functions(self):
        self.write("lib/moje.aim", """fn dodatnia(a: [f32; 2], b: [f32; 2]) -> [f64; 2] {
            let c = vector_f32(values=[1, 2])
            let d = a - b
            let e = d * c
            let y = f64(e)
            return y
        }""")
        net = self.parse(NET.replace("-> [f32; 2]", "-> [f64; 2]"))
        self.assertEqual([n.op_type for n in build_net(net, {}).graph.node],
                         ["Neg", "Constant", "Sub", "Mul", "Cast"])

    def test_ordinary_program_starting_with_an_array_function_is_not_a_net(self):
        self.write("zwykly.aim", "fn first(a: [u8; 2]) -> u8 { return a[0] }\n"
                                 "let pair: [u8; 2] = [7, 9]\nprint first(pair)\n")
        args = SimpleNamespace(command="check", source=self.root / "zwykly.aim")
        self.assertFalse(aim.is_net_program(args))

    def test_unknown_operation_names_the_function(self):
        self.write("lib/moje.aim", MODULE.replace("relu(d)", "rellu(d)"))
        self.assertIn("'rellu' w funkcji 'moje__dodatnia'", self.cli("check", self.program, code=1))
        with self.assertRaisesRegex(ValueError, "To jest moduł sieci"):
            parse_net(MODULE)

    def test_limits_and_link_outside_program(self):
        with patch.object(modules, "MAX_SOURCE", len(MODULE.encode())):
            self.parse(NET)
        with (patch.object(modules, "MAX_SOURCE", len(MODULE.encode()) - 1),
              self.assertRaisesRegex(ValueError, "1 MiB")):
            self.parse(NET)
        self.write("inne.aim", MODULE)
        two = NET.replace("net test", 'import "inne.aim" as inne\nnet test').replace("neg(x)", "inne.suma(x, x)")
        with patch.object(modules, "MAX_SOURCE", 2 * len(MODULE.encode())):
            self.parse(two)
        with (patch.object(modules, "MAX_SOURCE", 2 * len(MODULE.encode()) - 1),
              self.assertRaisesRegex(ValueError, "1 MiB")):
            self.parse(two)
        with patch("aim_lang.net.syntax.MAX_IMPORTS", 1), self.assertRaisesRegex(ValueError, "do 1 deklaracji"):
            self.parse(two)
        with patch.object(modules, "MAX_MODULES", 0), self.assertRaisesRegex(ValueError, "modułów"):
            self.parse(NET)
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        target = Path(outside.name) / "obcy.aim"
        target.write_text(MODULE, encoding="utf-8")
        try:
            (self.root / "link.aim").symlink_to(target)
        except OSError:
            self.skipTest("System nie pozwala utworzyć dowiązania.")
        with self.assertRaisesRegex(ValueError, "poza katalog"):
            self.parse(NET.replace("lib/moje.aim", "link.aim"))


class ExampleTests(Base):
    def test_readable_attention_pattern_on_known_repetitions(self):
        shutil.copy(EXAMPLE / "powtorzenia.aim", self.root)
        shutil.copy(EXAMPLE / "uwaga.weights.safetensors", self.root)
        weights = (EXAMPLE / "uwaga.aim").read_text("utf-8")
        weights = weights[weights.index("weights "):weights.index("net uwaga")]
        keep = [line for line in weights.splitlines() if line.startswith(("weights ", "weight numer", "weight jeden"))]
        # Każda waga z pliku musi być użyta, więc test korzysta z własnego, mniejszego pliku.
        from safetensors.numpy import save
        data = load_file(str(EXAMPLE / "uwaga.weights.safetensors"))
        raw = save({name: data[name] for name in ("numer", "jeden")})
        (self.root / "w.safetensors").write_bytes(raw)
        keep[0] = f'weights "w.safetensors" sha256 "{sha256(raw).hexdigest()}"'
        net = parse_net("\n".join(['opset 17 ir 8 import "powtorzenia.aim" as p', *keep, """
            net wzor(ids: [f32; 1, 8]) -> [f32; 8, 8] {
                let y = p.ostatnie_takie_samo(ids, numer, jeden)
                return y
            }"""]), Modules(self.root / "powtorzenia.aim"))
        session = ort.InferenceSession(build_net(net, {"w.safetensors": raw}).SerializeToString(),
                                       providers=["CPUExecutionProvider"])
        for text, points in (
            ("a b c d e f g h", [None] * 8),
            ("a b a b a b a b", [None, None, 0, 1, 2, 3, 4, 5]),
            ("a a a a b b b a", [None, 0, 1, 2, None, 4, 5, 3]),
        ):
            words = text.split()
            expected = np.zeros((8, 8), np.float32)
            for row, column in enumerate(points):
                if column is not None:
                    expected[row, column] = 1
            ids = np.array([[words.index(word) for word in words]], np.float32)
            np.testing.assert_array_equal(session.run(None, {"ids": ids})[0], expected)

    def test_example_checks_and_builds(self):
        shutil.copytree(EXAMPLE, self.root / "uwaga")
        program = self.root / "uwaga/uwaga.aim"
        self.assertIn("funkcje fn: 5", self.cli("check", program))
        self.cli("build", program)
        self.cli("verify", program, "--against", program.with_suffix(".onnx"))


class MultiFunctionTests(Base):
    def setUp(self):
        super().setUp()
        weight = helper.make_tensor("w", T.FLOAT, [1, 4], [1, 2, 3, 4])
        model = helper.make_model(helper.make_graph([], "", [], [], [weight]), ir_version=9,
                                  opset_imports=[helper.make_opsetid("", 17)])
        raw = model.SerializeToString()
        (self.root / "dane.aimdata").write_bytes(raw)
        self.head = "opset 17 ir 9 multi\n"
        self.data = f'weights "dane.aimdata" sha256 "{sha256(raw).hexdigest()}"\nweight w: [f32; 1, 4]\n'
        self.text = self.head + self.data + MULTI_FN + MULTI_NET
        self.write("program.aim", self.text)

    def read(self, text):
        return read_multi(text, self.program)

    def imported(self, module=MULTI_FN):
        self.write("moje.aim", module)
        return (self.head + 'import "moje.aim" as moje\n' + self.data
                + MULTI_NET.replace("dwa(", "moje.dwa("))

    def test_functions_expand_to_the_handwritten_graph(self):
        flat = self.head + self.data + """net test(x: [f32; "N", 4], s: [f32; 1, 4]) -> ([f32; "N", 4], [f32; "N", 4]) {
            let p = Add(x, w)
            let "p.ujemna" = Neg(p)
            let q = Abs("p.ujemna")
            let y = Add(q, s)
            let "y.ujemna" = Neg(y)
            let z = Abs("y.ujemna")
            let r = Mul(p, y)
            return (r, z)
        }"""
        expected, plain = self.read(flat)
        self.assertNotIn("functions", plain)
        for text, name in ((self.text, "dwa"), (self.imported(), "moje.dwa")):
            model, report = self.read(text)
            self.assertEqual(model.SerializeToString(), expected.SerializeToString())
            self.assertEqual(report["functions"], {name: 2})
            self.assertEqual(report["nodes"], 7)
        x, s = np.arange(12, dtype=np.float32).reshape(3, 4), np.ones((1, 4), np.float32)
        r, z = ort.InferenceSession(expected.SerializeToString(), providers=["CPUExecutionProvider"]).run(
            None, {"x": x, "s": s})
        p = x + [1, 2, 3, 4]
        np.testing.assert_array_equal(r, p * (p + 1))
        np.testing.assert_array_equal(z, p + 1)

    def test_functions_call_functions_and_keep_the_flat_graph(self):
        pair = """fn para(a: [f32; "n", 4], b: [f32; ?, 4]) -> ([f32; "n", 4], [f32; *]) {
            let (s, z) = dwa(a, b)
            let y = Mul(s, z)
            return (y, s)
        }
        """
        net = MULTI_NET.replace("= dwa(x, w)", "= para(x, w)")
        flat = self.head + self.data + """net test(x: [f32; "N", 4], s: [f32; 1, 4]) -> ([f32; "N", 4], [f32; "N", 4]) {
            let q = Add(x, w)
            let "q.ujemna" = Neg(q)
            let "p.z" = Abs("q.ujemna")
            let p = Mul(q, "p.z")
            let y = Add(q, s)
            let "y.ujemna" = Neg(y)
            let z = Abs("y.ujemna")
            let r = Mul(p, y)
            return (r, z)
        }"""
        expected, _ = self.read(flat)
        model, report = self.read(self.head + self.data + MULTI_FN + pair + net)
        self.assertEqual(model.SerializeToString(), expected.SerializeToString())
        self.assertEqual(report["functions"], {"para": 1, "dwa": 2})
        self.write("moje.aim", MULTI_FN + pair)
        head = self.head + 'import "moje.aim" as moje\n' + self.data
        model, report = self.read(head + net.replace("dwa(", "moje.dwa(").replace("para(", "moje.para("))
        self.assertEqual(model.SerializeToString(), expected.SerializeToString())
        self.assertEqual(report["functions"], {"moje.para": 1, "moje.dwa": 2})
        model, report = self.read(head + pair.replace("dwa(", "moje.dwa(") + net.replace("dwa(", "moje.dwa("))
        self.assertEqual(model.SerializeToString(), expected.SerializeToString())
        self.assertEqual(report["functions"], {"para": 1, "moje.dwa": 2})

        for text, message in (
            (pair + MULTI_FN + net, "Nieznany operator lub funkcja 'dwa'"),
            (MULTI_FN + pair + MULTI_NET, "Nieużywana funkcja fn 'para'"),
            (MULTI_FN + pair.replace("(a, b)", "(a)") + net, "wymaga 2 argumentów"),
            (MULTI_FN.replace("b: [f32; ?, 4]", "b: [f64; ?, 4]") + pair + net, "Niezgodny typ 'b'.*'dwa'"),
            (MULTI_FN.replace("Neg(suma)", "Negg(suma)") + pair + net, "'Negg' w funkcji 'dwa'"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.read(self.head + self.data + text)

    def test_nested_multi_functions_have_limits_and_report_domains(self):
        def tower(levels, calls, first="Neg(v0)"):
            text = f"fn f0(v0: [f32; *]) -> [f32; *] {{ let y = {first} return y }}\n"
            for i in range(1, levels):
                body = " ".join(f"let v{j + 1} = f{i - 1}(v{j})" for j in range(calls))
                text += f"fn f{i}(v0: [f32; *]) -> [f32; *] {{ {body} return v{calls} }}\n"
            return (self.head + self.data + text + 'net n(x: [f32; 1, 4]) -> ([f32; 1, 4]) {'
                    f" let a = f{levels - 1}(x) let y = Add(a, w) return (y) }}")
        self.assertEqual(self.read(tower(9, 2))[1]["nodes"], 257)
        self.assertEqual(self.read(tower(64, 1))[1]["nodes"], 2)
        with patch("aim_lang.net.multi.MAX_NODES", 63), self.assertRaisesRegex(ValueError, "limit liczby wywołań"):
            self.read(tower(64, 1))
        for text, message in ((tower(64, 2), "limit liczby operacji"), (tower(65, 1), "64 poziomów"),
                              (tower(3, 1, "com.microsoft.Gelu(v0)"), "'com.microsoft', której używa funkcja 'f2'")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.read(text)

    def test_extension_domain_is_required_only_by_called_functions(self):
        module = MULTI_FN + """fn wygladz(a: [f32; *]) -> [f32; *] {
            let y = com.microsoft.Gelu(a)
            return y
        }"""
        text = self.imported(module)
        self.read(text)
        text = text.replace("Mul(p, y)", "moje.wygladz(p)")
        with self.assertRaisesRegex(ValueError, r"^8:\d+  .*'com.microsoft', której używa funkcja 'moje.wygladz'"):
            self.read(text)
        # Domeny aim.iq nie da się dopisać do zwykłego programu, więc błąd nie prosi o wiersz domain.
        self.write("moje.aim", (self.root / "moje.aim").read_text("utf8").replace("com.microsoft.Gelu", "aim.iq.Head"))
        with self.assertRaisesRegex(ValueError, r"^8:\d+  .*'moje.wygladz' używa działań aim.iq.*bind-iq"):
            self.read(text)
        self.write("moje.aim", (self.root / "moje.aim").read_text("utf8").replace("aim.iq.Head", "com.microsoft.Gelu"))
        model, report = self.read(text.replace(" multi\n", ' multi domain "com.microsoft" 1\n'))
        self.assertEqual(report["opsets"], {"ai.onnx": 17, "com.microsoft": 1})
        graph = model.graph
        self.assertEqual((graph.node[-1].domain, graph.node[-1].op_type), ("com.microsoft", "Gelu"))

    def test_leftover_type_description_never_describes_a_local_value(self):
        data = self.root / "dane.aimdata"
        model = onnx.ModelProto.FromString(data.read_bytes())
        model.graph.value_info.append(helper.make_tensor_value_info("p.ujemna", T.FLOAT16, [7]))
        model.graph.quantization_annotation.add(tensor_name="y.ujemna")
        raw = model.SerializeToString()
        text = self.text.replace(sha256(data.read_bytes()).hexdigest(), sha256(raw).hexdigest())
        data.write_bytes(raw)
        outputs = [node.output[0] for node in self.read(text)[0].graph.node]
        self.assertEqual((outputs[1], outputs[4]), ("p.ujemna_", "y.ujemna_"))

    def test_functions_accept_every_operator_that_a_flat_graph_accepts(self):
        for version, call in ((17, "SimplifiedLayerNormalization(a, b, axis=-1)"),
                              (9, "ScaledTanh(suma, alpha=1.5, beta=0.5)")):
            data = self.root / "dane.aimdata"
            model = onnx.ModelProto.FromString(data.read_bytes())
            model.opset_import[0].version = version
            old, raw = sha256(data.read_bytes()).hexdigest(), model.SerializeToString()
            data.write_bytes(raw)
            self.text = self.text.replace(old, sha256(raw).hexdigest())
            text = self.text.replace("opset 17", f"opset {version}").replace(
                "Neg(suma)", call).replace('b: [f32; ?, 4]', "b: [f32; *]")
            if "Simplified" in call:
                text = text.replace("Add(a, b)", "Neg(a)").replace("let znak = Abs(ujemna)", "let znak = Add(suma, ujemna)")
            with self.subTest(call=call):
                self.read(text)

    def test_cli_reports_calls(self):
        self.write("program.aim", self.imported())
        self.assertIn("Wywołania funkcji: {'moje.dwa': 2}", self.cli("check", self.program))
        self.cli("build", self.program)
        onnx.checker.check_model(onnx.load(self.program.with_suffix(".onnx")))

    def test_local_names_do_not_capture_program_values(self):
        text = self.text.replace("let r = Mul(p, y)", 'let "p.ujemna" = Neg(p)\n let ujemna = Neg("p.ujemna")\n'
                                 " let r = Mul(ujemna, y)")
        model, _ = self.read(text)
        outputs = [name for node in model.graph.node for name in node.output]
        self.assertEqual(len(outputs), len(set(outputs)))
        self.assertIn("p.ujemna_", outputs)

    def test_function_boundaries_check_types_and_named_dimensions(self):
        self.read(self.text.replace('b: [f32; ?, 4]', 'b: [f32; *]'))
        for old, new, message in (
            ('a: [f32; "n", 4]', 'a: [f16; "n", 4]', "Niezgodny typ 'a'"),
            ('a: [f32; "n", 4]', 'a: [f32; "n", 5]', "Niezgodny kształt 'a'"),
            ('a: [f32; "n", 4]', 'a: [f32; 4]', "Niezgodny kształt 'a'"),
            ("[f32; *])", "[f32; ?, 3])", "Niezgodny kształt 'znak'"),
            # w ma wymiary 1 i 4, więc nie mogą dzielić jednej nazwy.
            ("Neg(suma)", "Negg(suma)", "Nieznany operator 'Negg' w funkcji 'dwa'"),
            ("b: [f32; ?, 4]", 'b: [f32; "m", "m"]', "Niezgodny kształt 'b'"),
        ):
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, message):
                self.read(self.text.replace(old, new))

    def test_reject_bad_functions_and_calls(self):
        for old, new, message in (
            ("fn dwa", "fn Dwa", "małą literą"),
            ("fn dwa", "fn onnx", "małą literą"),
            ("fn dwa", "fn aim", "małą literą"),
            ("Neg(suma)", "Neg(w)", "Nieznana lub źle"),
            ("Neg(suma)", "dwa(suma)", "Nieznany operator lub funkcja 'dwa'"),
            ("Neg(suma)", 'Neg(suma) @ "etykieta"', "Etykieta"),
            ("let ujemna", "let zbedna = Exp(a)\n let ujemna", "nie wpływa"),
            ("Add(a, b)", "Add(a, a)", "użyć każdego"),
            ("return (suma, znak)", "return (suma, a)", "musi zwracać"),
            ("return (suma, znak)", "return (suma, suma)", "musi zwracać"),
            ("return (suma, znak)", "return suma", "musi zwracać"),
            ("(p, q) = dwa(x, w)", "p = dwa(x, w)", "wymaga 2 argumentów"),
            ("(p, q) = dwa(x, w)", "(p, ?) = dwa(x, w)", "wymaga 2 argumentów"),
            ("dwa(x, w)", "dwa(x, ?)", "wymaga 2 argumentów"),
            ("dwa(x, w)", "dwa(x, brak)", "Nieznana wartość 'brak'"),
            (MULTI_FN, MULTI_FN + MULTI_FN, "Powtórzona nazwa"),
            (MULTI_FN, MULTI_FN + MULTI_FN.replace("dwa", "inna"), "Nieużywana funkcja fn 'inna'"),
        ):
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, message):
                self.read(self.text.replace(old, new))
        line = self.text.splitlines().index("    let (p, q) = dwa(x, w)") + 1
        for new in ("(p, q) = dwa(x, brak)", "(p, p) = dwa(x, w)", "(x, q) = dwa(x, w)", "x = Neg(x)"):
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, rf"^{line}:\d+  "):
                self.read(self.text.replace("(p, q) = dwa(x, w)", new))
        good = self.imported()
        for old, new, message in (
            ("as moje", "as Moje", r"2:22  .*małą literą"),
            ("moje.dwa(x", "moje(x", "Oczekiwano '.'"),
            ("moje.dwa(x", "moje.trzy(x", "Brak funkcji 'trzy'"),
            ("import", 'import "moje.aim" as zapas import', "Nieużywany import 'zapas'"),
        ):
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, message):
                self.read(good.replace(old, new))
        with self.assertRaisesRegex(ValueError, r"Moduł 'moje.aim', 2:\d+  "):
            self.read(self.imported(MULTI_FN.replace("Add(a, b)", "a @ b")))

    def test_expansion_has_node_and_byte_limits(self):
        with patch("aim_lang.net.multi.MAX_NODES", 6), self.assertRaisesRegex(ValueError, "limit liczby operacji"):
            self.read(self.text)
        long = self.text.replace("(p, q)", '("' + "ż" * 2000 + '", q)')
        long = long.replace("Mul(p,", 'Mul("' + "ż" * 2000 + '",')
        with patch("aim_lang.net.multi.MAX_BYTES", 30_000):
            self.read(long)
        with patch("aim_lang.net.multi.MAX_BYTES", 18_000), self.assertRaisesRegex(ValueError, "64 MiB"):
            self.read(long)
        with patch("aim_lang.net.multi.MAX_BYTES", 60), self.assertRaisesRegex(ValueError, "64 MiB"):
            self.read(self.text)


if __name__ == "__main__":
    unittest.main()
