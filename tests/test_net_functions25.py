"""Funkcje tensorowe w programach net i ich rozwijanie przed budową ONNX."""

import hashlib
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save

from aim_lang.net.syntax import Function, Port, Step, format_net, parse_net
from aim_lang.net.build import build_net, expand_functions
from aim_lang.net.verify import make_session, structure


SOURCE = """
opset 17 ir 8
fn roznica(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    let d = a - b
    let y = relu(d)
    return y
}
net test(__fn1: [f32; 2]) -> [f32; 2] {
    let d = neg(__fn1)
    let y = roznica(__fn1, d)
    let __fn2 = roznica(d, __fn1)
    let z = y + __fn2
    return z
}
"""


# Trzy poziomy: net woła srodek, srodek woła dodaj i modul, a dodaj znów modul.
NESTED = """
opset 17 ir 8
fn modul(a: [f32; 2]) -> [f32; 2] {
    let n = neg(a)
    let m = abs(n)
    return m
}
fn dodaj(b: [f32; 2]) -> [f32; 2] {
    let m = modul(b)
    let y = m + b
    return y
}
fn srodek(a: [f32; 2]) -> [f32; 2] {
    let p = dodaj(a)
    let q = dodaj(p)
    let r = p - q
    let y = modul(r)
    return y
}
net test(x: [f32; 2]) -> [f32; 2] {
    let y = srodek(x)
    return y
}
"""


class NetFunctionsTests(unittest.TestCase):
    def test_roundtrip_and_compatibility(self):
        net = parse_net(SOURCE)
        self.assertEqual(net.functions, (Function(
            "roznica", (Port("a", "f32", (2,)), Port("b", "f32", (2,))),
            Port("y", "f32", (2,)),
            (Step("d", "sub", ("a", "b"), {}), Step("y", "relu", ("d",), {})),
        ),))
        self.assertEqual(parse_net(format_net(net)), net)
        old = parse_net("opset 17 ir 8 net fn(fn: [f32]) -> [f32] { let x = relu(fn) return x }")
        self.assertEqual(old.functions, ())
        self.assertEqual(expand_functions(old), old.steps)
        self.assertEqual(parse_net(format_net(old)), old)
        build_net(old, {})

    def test_calls_expand_locals_without_capture_or_reordering(self):
        net = parse_net(SOURCE)
        steps = expand_functions(net)
        self.assertEqual(len(steps), 6)
        self.assertEqual(len({s.output for s in steps} | {net.input.name}), 7)
        self.assertEqual(steps, expand_functions(net))
        flat = parse_net("""
            opset 17 ir 8
            net test(x: [f32; 2]) -> [f32; 2] {
                let d = neg(x)
                let a = x - d
                let b = relu(a)
                let c = d - x
                let e = relu(c)
                let z = b + e
                return z
            }
        """)
        model = build_net(net, {})
        self.assertTrue(structure(build_net(flat, {}), model)["exact"])
        out = make_session(model).run(None, {"__fn1": np.array([3, -5], dtype=np.float32)})
        np.testing.assert_array_equal(out[0], [6, 10])

    def test_constant_parameter_is_checked_even_without_initializer(self):
        blob = save({"w": np.array([3, -1], dtype=np.float32)})
        files = {"w.safetensors": blob}
        source = f"""
            opset 17 ir 8
            weights "w.safetensors" sha256 "{hashlib.sha256(blob).hexdigest()}"
            weight w: [f32; 2]
            fn przesun(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {{
                let c = constant(b)
                let wynik = a + c
                return wynik
            }}
            net test(x: [f32; 2]) -> [f32; 2] {{ let y = przesun(x, w) return y }}
        """
        model = build_net(parse_net(source), files)
        self.assertEqual(len(model.graph.initializer), 0)
        with self.assertRaisesRegex(ValueError, "oczekiwano"):
            build_net(parse_net(source.replace("b: [f32;", "b: [f64;")), files)
        with self.assertRaisesRegex(ValueError, "Nieznana wartość"):
            parse_net(source.replace("constant(b)", "constant(w)"))

    def test_calls_require_declared_types_at_each_boundary(self):
        for old, new in [
            ("b: [f32; 2]", "b: [i64; 2]"),
            ("b: [f32; 2]", "b: [f32; 1, 2]"),
            ("2]) -> [f32; 2]", "2]) -> [f32; 1]"),
        ]:
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, "oczekiwano"):
                build_net(parse_net(SOURCE.replace(old, new, 1)), {})
        # Tylko drugie wywołanie łamie kontrakt, sam graf po rozwinięciu byłby poprawny.
        with self.assertRaisesRegex(ValueError, "Tensor 'a'.*oczekiwano"):
            build_net(parse_net("""
                opset 17 ir 8
                fn srednia(x: [f32; 2]) -> [f32; 1] { let m = reducemean(x) return m }
                net test(x: [f32; 2]) -> [f32; 1] {
                    let a = srednia(x)
                    let b = srednia(a)
                    return b
                }
            """), {})

    def test_local_scope_and_return(self):
        for old, new in [
            ("b: [f32", "a: [f32"), ("let d = a", "let a = a"),
            ("a - b", "a - __fn1"), ("return y", "return d"),
            ("net test", "net roznica"), ("a: [f32; 2], b: [f32; 2]", ""),
        ]:
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, r"^\d+:\d+ "):
                parse_net(SOURCE.replace(old, new))

    def test_reject_unsafe_or_ambiguous_calls(self):
        for text, reason in [
            (SOURCE.replace("let y = relu(d)", "let q = neg(d) let y = relu(d)"), "'q'.*'roznica'"),
            (SOURCE.replace("roznica(__fn1, d)", "roznica(__fn1)"), "argumenty"),
            (SOURCE.replace("roznica(d, __fn1)", "roznica(d, __fn1, a=1)"), "argumenty"),
            (SOURCE.replace("relu(d)", "roznica(d, b)"), "'roznica' nie jest wyżej"),
            (SOURCE.replace("fn roznica", "fn inna"), "Nieużywana"),
            (SOURCE.replace("a - b", "a - a"), "Nieużywany parametr"),
            (SOURCE.replace("roznica", "vector_f32"), "konflikt"),
            (SOURCE.replace("roznica", "f32"), "konflikt"),
            (SOURCE.replace("roznica", "add"), "konflikt"),
        ]:
            with self.subTest(reason=reason, text=text), self.assertRaisesRegex(ValueError, reason):
                build_net(parse_net(text), {})
        declaration = 'graph f(x: [f32; 2]) -> [f32; 2] from "f.onnx" sha256 "' + "a" * 64 + '"'
        text = SOURCE.replace("fn roznica", declaration + " fn roznica")
        text = text.replace("relu(d)", "f(d)").replace("neg(__fn1)", "f(__fn1)")
        with self.assertRaisesRegex(ValueError, "wywoływać fragmentu graph"):
            build_net(parse_net(text), {})

    def test_functions_call_functions_defined_above(self):
        net = parse_net(NESTED)
        self.assertEqual(parse_net(format_net(net)), net)
        flat = parse_net("""
            opset 17 ir 8
            net test(x: [f32; 2]) -> [f32; 2] {
                let p1 = neg(x)
                let p2 = abs(p1)
                let p3 = p2 + x
                let q1 = neg(p3)
                let q2 = abs(q1)
                let q3 = q2 + p3
                let a = p3 - q3
                let r1 = neg(a)
                let y = abs(r1)
                return y
            }
        """)
        model = build_net(net, {})
        self.assertTrue(structure(build_net(flat, {}), model)["exact"])
        names = [node.output[0] for node in model.graph.node]
        self.assertEqual(len(set(names)), 9)
        out = make_session(model).run(None, {"x": np.array([3, -5], dtype=np.float32)})
        np.testing.assert_array_equal(out[0], [6, 0])

    def test_nested_calls_need_order_use_and_matching_types(self):
        inner = NESTED[NESTED.index("fn modul"):NESTED.index("fn dodaj")]
        for text, reason in [
            (NESTED.replace(inner, "").replace("net test", inner + "net test"),
             "'dodaj' może wywoływać tylko funkcje zapisane wyżej, a 'modul'"),
            (NESTED.replace("modul(b)", "dodaj(b)").replace("abs(n)", "dodaj(n)"), "wyżej"),
            (NESTED.replace("modul(b)", "modul(b, b)"), "argumenty funkcji 'modul'"),
            (NESTED.replace("modul(b)", "modul(b, axis=1)"), "argumenty funkcji 'modul'"),
            (NESTED.replace("modul(a: [f32; 2]) -> [f32; 2]", "modul(a: [f64; 2]) -> [f64; 2]"),
             "oczekiwano f64.*'a' w wywołaniu 'modul'"),
            (NESTED.replace("modul(a: [f32; 2]) -> [f32; 2]", "modul(a: [f32; 2]) -> [f32; 1]"),
             "'m' w wywołaniu 'modul'"),
            (NESTED.replace("modul(b)", "brak(b)"), "'brak' w funkcji 'dodaj'"),
            # Zewnętrzna funkcja nie jest potrzebna, więc wskazujemy ją, a nie tę wołaną w środku.
            (SOURCE.replace("net test", inner.replace("modul", "wew") + "fn zew(a: [f32; 2]) -> [f32; 2] "
                            "{ let y = wew(a) return y }\nnet test"), "Nieużywana funkcja fn 'zew'"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                build_net(parse_net(text), {})

    def test_nested_expansion_has_step_and_depth_limits(self):
        def tower(levels, calls):
            text = "opset 17 ir 8 fn krok0(x: [f32]) -> [f32] { let y = neg(x) return y }"
            for i in range(1, levels):
                body = " ".join(f"let v{j + 1} = krok{i - 1}(v{j})" for j in range(calls))
                text += f" fn krok{i}(v0: [f32]) -> [f32] {{ {body} return v{calls} }}"
            return parse_net(text + f" net n(x: [f32]) -> [f32] {{ let y = krok{levels - 1}(x) return y }}")
        self.assertEqual(len(expand_functions(tower(12, 2))), 2048)
        self.assertEqual(len(expand_functions(tower(64, 1))), 1)
        # Podwajanie na każdym poziomie musi zostać odrzucone przed rozwinięciem.
        for net, reason in ((tower(13, 2), "2048"), (tower(64, 2), "2048"), (tower(65, 1), "64 poziomów")):
            with self.assertRaisesRegex(ValueError, reason):
                expand_functions(net)

    def test_limits_apply_to_expanded_net(self):
        calls = " ".join(f"let v{i + 1} = dwa(v{i})" for i in range(1024))
        source = """
            opset 17 ir 8
            fn dwa(x: [f32]) -> [f32] { let a = neg(x) let b = neg(a) return b }
            net n(v0: [f32]) -> [f32] {
        """ + calls
        self.assertEqual(len(expand_functions(parse_net(source + " return v1024 }"))), 2048)
        with self.assertRaisesRegex(ValueError, "2048"):
            build_net(parse_net(source + " let y = neg(v1024) return y }"), {})
        with patch("aim_lang.net.build.MAX_BYTES", 100), self.assertRaisesRegex(ValueError, "argumentów"):
            expand_functions(parse_net(SOURCE.replace("__fn1", "x" * 60)))
