"""Składnia tensorów w AIM, niezależnie od wykonawcy ONNX."""

import json
import unittest

from aim_lang.net.syntax import Graph, Net, Port, Step, format_net, is_identifier, parse_net


SHA = "01ab" * 16
SOURCE = f"""
    # Zapis warstw z oryginalnymi wagami
    opset 17 ir 8
    weights "sieć v1.2.weights.safetensors" sha256 "{SHA}"
    weight w: [f32; 10, 5]
    weight b: [f32; 10]
    graph cechy(x: [f32; 1, 8]) -> [f32; 1, 5]
        from "sieć v1.2.conv1.onnx" sha256 "{SHA}"
    net ocen(x: [f32; 1, 8]) -> [f32; 1, 10] {{
        let a = cechy(x) // zachowany fragment
        let y = gemm(a, w, b, alpha=0.25, transB=1)
        return y
    }}
"""


class NetSyntaxTests(unittest.TestCase):
    def test_graph_weights_and_types(self):
        x = Port("x", "f32", (1, 8))
        net = Net(
            "ocen", x, (Port("y", "f32", (1, 10)),), 17, 8, "sieć v1.2.weights.safetensors", SHA,
            (Port("w", "f32", (10, 5)), Port("b", "f32", (10,))),
            (Graph("cechy", (x,), Port("result", "f32", (1, 5)), "sieć v1.2.conv1.onnx", SHA),),
            (Step("a", "cechy", ("x",), {}),
             Step("y", "gemm", ("a", "w", "b"), {"alpha": 0.25, "transB": 1})),
        )
        self.assertEqual(parse_net("\ufeff" + SOURCE), net)
        self.assertEqual(parse_net(format_net(net)), net)
        self.assertEqual(format_net(parse_net(SOURCE)), format_net(net))

    def test_infix_scalar_and_comments(self):
        net = parse_net("""
            opset 17 ir 8
            net rachunek(x: [f32]) -> [f32] {
                let a = x @ x
                let b = a + x
                let c = b - a
                let d = a * c
                let e = div(d, x)
                return e
            } // }
        """)
        self.assertEqual([s.op for s in net.steps], ["matmul", "add", "sub", "mul", "div"])
        self.assertEqual(net.input.shape, ())
        self.assertIn("let e = d / x", format_net(net))
        self.assertEqual(parse_net(format_net(net)), net)

    def test_comment_ends_at_every_line_ending(self):
        for mark in ("#", "//"):
            nets, errors = [], []
            for end in ("\n", "\r\n", "\r"):
                text = ("opset 17 ir 8\nnet n(x: [f32; 1, 3]) -> [f32; 1, 3] {\n"
                        f"let y = softmax(x {mark} uwaga{end}, axis=0\n)\nreturn y\n}}")
                nets.append(parse_net(text))
                with self.assertRaises(ValueError) as error:
                    parse_net(text.replace("return y", "return z"))
                errors.append(str(error.exception))
            with self.subTest(mark=mark):
                self.assertEqual(nets[0].steps[0].attrs, {"axis": 0})
                self.assertEqual(nets, nets[:1] * 3)
                self.assertEqual(errors, ["6:8  Nieznana wartość 'z'."] * 3)

    def test_multi_input_graph_and_literal_types(self):
        net = parse_net(f"""
            opset 17 ir 8
            graph oblicz(a: [i64; 1], b: [i64; 1]) -> [i64; 1]
                from "a.onnx" sha256 "{SHA}"
            net n(x: [i64; 1]) -> [i64; 1] {{
                let z = oblicz(x, x)
                let t = f(z, axes=[-1, 2], beta=-1.1e-5, mode="a//b#c")
                return t
            }}
        """)
        self.assertEqual(len(net.graphs[0].inputs), 2)
        self.assertEqual(net.steps[1].attrs, {"axes": [-1, 2], "beta": -1.1e-5, "mode": "a//b#c"})
        self.assertEqual(parse_net(format_net(net)), net)

    def test_invalid_declarations(self):
        for old, new in [
            ("opset 17", "opset 0"), ("ir 8", "ir 3.5"), ("let a", "let x"),
            ("weight b", "weight w"), ("net ocen", "net cechy"),
            ("cechy(x:", "cechy(x: [f32], x:"), ("let a", "let a.1"),
            ("let y", "let let"), ("return y", "return unknown"),
            ("[f32; 10]", "[f32; 0]"), ("[f32; 10]", "[f32; ?]"),
            ("[f32; 10]", "[f32; 1.2]"), ("[f32; 10]", "[s32]"),
            ("gemm(a", "gemm(y"), ("gemm(a", "gemm(missing"),
            ("transB=1", "transB=1, transB=0"), ("transB=1", "x"),
            ("alpha=0.25", "alpha=1e999"), ("alpha=0.25", "alpha=[1.0]"),
            ("transB=1", "transB=9999999999999999999999"),
            ("cechy(x)", "__import__('os')"), ("cechy(x)", "f(x, obj=g(x))"),
            ("cechy(x)", "x + x * x"), ("}", "} print x"), (SHA, "01"),
        ]:
            with self.subTest(old=old, new=new), self.assertRaisesRegex(ValueError, r"^\d+:\d+ "):
                parse_net(SOURCE.replace(old, new))

    def test_sidecar_is_a_local_filename(self):
        for name in [
            "../net.onnx", r"a\b.onnx", "/a.onnx", r"C:\net.onnx", "a:stream.onnx",
            "NUL.onnx", "con .v2.onnx", "a\x00.onnx", "a.onnx.txt", ".onnx",
        ]:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "nazwę pliku"):
                parse_net(SOURCE.replace('"sieć v1.2.conv1.onnx"', json.dumps(name)))

    def test_identifiers(self):
        for name in ("_tmp2", "W", "x_0", "input"):
            self.assertTrue(is_identifier(name))
        for name in ("let", "from", "opset", "a.b", "", "2x", "x-y", "a\n"):
            self.assertFalse(is_identifier(name))
