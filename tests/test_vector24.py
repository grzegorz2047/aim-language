"""Wektory w kodzie net bez pliku wag i zgodność z programami AIM 23."""

from contextlib import redirect_stdout
from dataclasses import replace
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from onnx import TensorProto, helper, numpy_helper

from aim_lang.net.syntax import format_net, parse_net
from aim_lang.net.build import build_net
from aim_lang.net.cli import command
from aim_lang.net.verify import make_session


SOURCE = """opset 17 ir 8
net filtr(x: [f32; 1, 4]) -> [f32; 1] {
    let wzorzec = vector_f32(values=[0.0, 0.0, -0.5, 0.5])
    let wynik = x @ wzorzec
    return wynik
}
"""


def source(expr):
    return SOURCE.replace("vector_f32(values=[0.0, 0.0, -0.5, 0.5])", expr)


class VectorF32Tests(unittest.TestCase):
    def test_constant_and_dot_product(self):
        net = parse_net(SOURCE)
        self.assertEqual(parse_net(format_net(net)), net)
        model = build_net(net, {})
        self.assertFalse(model.graph.initializer)
        self.assertEqual([x.op_type for x in model.graph.node], ["Constant", "MatMul"])
        node = model.graph.node[0]
        self.assertFalse(node.input)
        attr, = node.attribute
        self.assertEqual(attr.name, "value")
        self.assertEqual(attr.t.data_type, TensorProto.FLOAT)
        self.assertEqual(tuple(attr.t.dims), (4,))
        expected = np.array([0, 0, -.5, .5], dtype=np.float32)
        self.assertEqual(numpy_helper.to_array(attr.t).tobytes(), expected.tobytes())
        session = make_session(model)
        for x, y in (([100, 5, 2, 8], 3), ([1, 0, 7, 1], -3), ([0, 1, 7, 7], 0)):
            result, = session.run(None, {"x": np.array([x], dtype=np.float32)})
            np.testing.assert_array_equal(result, [y])

    def test_signed_zero_exponents_and_round_trip_keep_bytes(self):
        net = parse_net(source("vector_f32(values=[-0, -0.0, -1.25e-3, 3.4028235e+38])"))
        canonical = format_net(net)
        self.assertIn("values=[-0.0, -0.0,", canonical)
        rebuilt = parse_net(canonical)
        self.assertEqual(format_net(rebuilt), canonical)
        model = build_net(net, {})
        self.assertEqual(build_net(rebuilt, {}).SerializeToString(), model.SerializeToString())
        actual = numpy_helper.to_array(model.graph.node[0].attribute[0].t)
        expected = np.array([-0., -0., -.00125, np.finfo(np.float32).max], dtype=np.float32)
        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_both_length_boundaries(self):
        for n in (1, 4096):
            expr = "vector_f32(values=[" + ",".join(["1"] * n) + "])"
            net = parse_net(source(expr).replace("1, 4]", f"1, {n}]"))
            tensor = build_net(net, {}).graph.node[0].attribute[0].t
            self.assertEqual(tuple(tensor.dims), (n,))
        oversized = "vector_f32(values=[" + "0," * 4096 + "1])"
        with self.assertRaisesRegex(ValueError, "4096"):
            parse_net(source(oversized))

    def test_reject_bad_argument_lists(self):
        for expr in (
            "vector_f32()", "vector_f32(values=[])", "vector_f32(values=2)",
            "vector_f32(values=[[1]])", 'vector_f32(values=["1"])',
            "vector_f32(values=[x])", "vector_f32(values=[0,])",
            "vector_f32(values=[nan])", "vector_f32(values=[-inf])",
            "vector_f32(values=[1e999])", "vector_f32(values=[1, 2, 3, -1e39])",
            "vector_f32(x)", "vector_f32(x, values=[1, 2, 3, 4])",
            "vector_f32(values=[1, 2, 3, 4], type=1)",
            "vector_f32(values=[1], values=[2])", "vector_f32(wrong=[1, 2, 3, 4])",
            "vector_f32(values=[1, 2, 3])",
        ):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                build_net(parse_net(source(expr)), {})

    def test_programmatic_steps_are_checked(self):
        net = parse_net(SOURCE)
        for values in ([], [1] * 4097, [[1]], [True], ["1"], [float("inf")],
                       [float("nan")], [1e40], [10**400]):
            step = replace(net.steps[0], attrs={"values": values})
            with self.assertRaisesRegex(ValueError, "vector_f32"):
                build_net(replace(net, steps=(step, net.steps[1])), {})

    def test_other_attributes_still_require_integer_arrays(self):
        for expr in ("transpose(x, perm=[1.0, 0.0])", "other(values=[1.0])",
                     "vector_f32(axes=[1.0])"):
            with self.subTest(expr=expr), self.assertRaisesRegex(ValueError, "całkowitej"):
                parse_net(source(expr))

    def test_previous_graph_with_same_name_still_compiles(self):
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 2])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 1])
        op = helper.make_node("GlobalMaxPool", ["x"], ["y"])
        graph = helper.make_graph([op], "pool", [x], [y])
        blob = helper.make_model(graph, ir_version=8, opset_imports=[
            helper.make_opsetid("", 17)]).SerializeToString()
        net = parse_net(f"""
            opset 17 ir 8
            graph vector_f32(a: [f32; 1, 1, 2]) -> [f32; 1, 1, 1]
                from "p.onnx" sha256 "{sha256(blob).hexdigest()}"
            net old(x: [f32; 1, 1, 2]) -> [f32; 1, 1, 1] {{
                let y = vector_f32(x)
                return y
            }}
        """)
        model = build_net(net, {"p.onnx": blob})
        self.assertEqual(model.graph.node[0].op_type, "GlobalMaxPool")

    def test_run_source_and_independent_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "filtr.aim"
            path.write_text(SOURCE, encoding="utf-8")
            with redirect_stdout(StringIO()):
                self.assertEqual(command(SimpleNamespace(command="build", source=path)), 0)
            for suffix in (".aim", ".onnx", ".safetensors"):
                args = SimpleNamespace(command="run", model=path.with_suffix(suffix),
                                       tensor="[[1, 2, 6, 12]]", json=True, device="cpu",
                                       live=False, trace=False, rows_json=False,
                                       units=None, shared=None, deadline=None, resume=None,
                                       save_state=None, chunk_size=None)
                with self.subTest(suffix=suffix), redirect_stdout(StringIO()) as output:
                    self.assertEqual(command(args), 0, output.getvalue())
                    self.assertEqual(json.loads(output.getvalue())["output"], [3.0])
