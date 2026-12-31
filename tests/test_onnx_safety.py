"""Dzielenie całkowite w ONNX Runtime z domyślną optymalizacją, poza wykonawcą AIM."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as n
import onnxruntime as ort

from aim_lang.records.extensions import Artifact, FORMATS, compile_pair
from aim_lang.frames.program import ort_session
from aim_lang.core.onnx_safety import protect_division


def plain(raw, **inputs):
    """Zwykły odbiorca modelu: bez AIM i z ustawieniami domyślnymi."""
    return ort.InferenceSession(raw, providers=["CPUExecutionProvider"]).run(None, inputs)


def quotient(dtype=np.int32, one=1, outer=False):
    kind = h.np_dtype_to_tensor_dtype(np.dtype(dtype))
    body = [h.make_node("Div", ["one", "x"], ["q"]), h.make_node("Mul", ["q", "y"], ["z"])]
    extra = [n.from_array(np.full((1, 1), one, dtype), "one")]
    ports = [h.make_tensor_value_info(k, kind, ["B", 1]) for k in "xy"]
    out = h.make_tensor_value_info("z", kind, ["B", 1])
    if outer:
        branch = h.make_graph(body, "then", [], [out])
        other = h.make_graph([h.make_node("Identity", ["y"], ["z"])], "else", [], [out])
        body = [h.make_node("If", ["flag"], ["result"], then_branch=branch, else_branch=other)]
        ports.append(h.make_tensor_value_info("flag", T.BOOL, []))
        out = h.make_tensor_value_info("result", kind, ["B", 1])
    return h.make_model(h.make_graph(body, "g", ports, [out], extra),
                        opset_imports=[h.make_opsetid("", 17)], ir_version=8)


class DivisionTests(unittest.TestCase):
    def test_frame_division_with_fixed_batch_outside_aim(self):
        from aim_lang.frames.compiler import compile_frames
        from aim_lang.frames.program import FrameProgram

        for compile_source, source in (
            (compile_frames, "frame p:[u8;1] output 8 { print 1 / p[0] * 6 }"),
            (compile_pair, "record R { x:u8 } frame p:R output 8 { print 1 / p.x * 6 }"),
        ):
            safe, graph = compile_source(source)
            program = FrameProgram(safe, ".safetensors")
            for batch in (None, 1, 2):
                with self.subTest(source=source, batch=batch):
                    options = ort.SessionOptions()
                    options.intra_op_num_threads = 1
                    if batch is not None:
                        options.add_free_dimension_override_by_name("B", batch)
                    session = ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])
                    for x in (0, 1, 2, 3, 6, 7, 255):
                        data = np.full((batch or 1, 1), x, np.uint8)
                        wanted = program.run(data)
                        actual = session.run(None, {"input": data})
                        for got, expected in zip(actual, wanted, strict=True):
                            np.testing.assert_array_equal(got, expected, err_msg=f"x={x}")

    def test_neutral_operation_between_division_and_product(self):
        # Optymalizator najpierw usuwa + 0, - 0 i / 1, a dopiero potem łączy (1 / x) * y.
        record = "record R { a:u8 b:u8 } "
        sources = (
            record + "frame p:R output 8 { print sum(i in 0..1, 1 / (p.a + 1)) * p.b }",
            record + "frame p:R output 8 { print (1 / (p.a + 1) - 0) * p.b }",
            record + "frame p:R output 8 { print (1 / (p.a + 1)) / 1 * p.b }",
            "raster p:[u8;4] size 2 2 { emit (1 / (p[2] + 1) + 0) * p[3] }",
            record + "decide r:R { propose i from 0..2 check i < 2 "
                     "maximize (1 / (r.a + 1) + 0) * r.b + i else infeasible }",
        )
        for source in sources:
            _, graph = compile_pair(source)
            for batch in (None, 1):
                sessions = []
                for level in (ort.GraphOptimizationLevel.ORT_DISABLE_ALL, ort.GraphOptimizationLevel.ORT_ENABLE_ALL):
                    options = ort.SessionOptions()
                    options.intra_op_num_threads = 1
                    options.graph_optimization_level = level
                    if batch is not None:
                        options.add_free_dimension_override_by_name("B", batch)
                    sessions.append(ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"]))
                port, = sessions[0].get_inputs()
                for row in ((1, 6), (2, 9), (0, 5), (255, 255)):
                    with self.subTest(source=source, batch=batch, row=row):
                        # Obraz nie ma wymiaru partii, a x i y pikseli dolicza graf.
                        data = np.array(row, np.uint8).reshape((1, 2) if len(port.shape) == 2 else 2)
                        wanted, actual = (session.run(None, {port.name: data}) for session in sessions)
                        for got, expected in zip(actual, wanted, strict=True):
                            np.testing.assert_array_equal(got, expected)

    def test_graph_is_protected_for_every_consumer(self):
        x, y = np.array([[1], [2], [3], [9]]), np.array([[6], [6], [9], [9]])
        for dtype in (np.int32, np.int64):
            for outer in (False, True):
                with self.subTest(dtype=dtype.__name__, outer=outer):
                    model = quotient(dtype, outer=outer)
                    self.assertEqual(protect_division(model), 1)
                    onnx.checker.check_model(model, full_check=True)
                    self.assertEqual(protect_division(model), 0)
                    feed = dict(x=x.astype(dtype), y=y.astype(dtype), **({"flag": np.array(True)} if outer else {}))
                    self.assertEqual(plain(model.SerializeToString(), **feed)[0].tolist(), [[6], [0], [0], [0]])
        model = quotient(np.float32)
        before = model.SerializeToString()
        self.assertEqual(protect_division(model), 0)
        self.assertEqual(model.SerializeToString(), before)

    def test_only_possible_constant_one_is_changed(self):
        for one in (2, 0):
            self.assertEqual(protect_division(quotient(one=one)), 0)
        model = quotient()
        model.graph.node[0].input[0] = "y"  # Licznik z wejścia modelu.
        self.assertEqual(protect_division(model), 0)
        model = quotient()
        model.graph.node[0].input[0] = "late"  # Jedynka powstaje przy wczytaniu: 5 % 4.
        model.graph.initializer.extend(n.from_array(np.array([[v]], np.int32), k) for k, v in (("a", 5), ("b", 4)))
        model.graph.node.insert(0, h.make_node("Mod", ["a", "b"], ["late"]))
        self.assertEqual(protect_division(model), 1)

    def test_long_constant_expression(self):
        for steps in (600, 1500):
            source = ("raster p: [u8; 4] size 1 1 { emit (1" + " + 0" * steps + ") / (p[2] + 1) * p[3] }")
            _, graph = compile_pair(source, ".")
            with self.subTest(steps=steps):
                self.assertEqual(plain(graph, input=np.array([1, 6], np.uint8))[0].tolist(), [[0]])

    def test_same_local_name_in_two_branches(self):
        x, y = (np.array([[v]], np.int32) for v in (2, 6))
        for first in ("late", "y"):
            branches = []
            for source in (first, "y" if first == "late" else "late"):
                nodes = [h.make_node("Identity", [source], ["n"]), h.make_node("Div", ["n", "x"], ["q"]),
                         h.make_node("Mul", ["q", "y"], ["z"])]
                branches.append(h.make_graph(nodes, "b", [], [h.make_tensor_value_info("z", T.INT32, ["B", 1])]))
            ports = [h.make_tensor_value_info(k, T.INT32, ["B", 1]) for k in "xy"]
            ports.append(h.make_tensor_value_info("flag", T.BOOL, []))
            node = h.make_node("If", ["flag"], ["result"], then_branch=branches[0], else_branch=branches[1])
            graph = h.make_graph([node], "g", ports, [h.make_tensor_value_info("result", T.INT32, ["B", 1])],
                                 [n.from_array(np.ones((1, 1), np.int32), "late")])
            model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
            self.assertEqual(protect_division(model), 1)
            got = plain(model.SerializeToString(), x=x, y=y, flag=np.array(first == "late"))
            self.assertEqual(got[0].tolist(), [[0]])

    def test_runtime_also_corrects_files_built_by_release_70(self):
        feed = {"x": np.array([[2]], np.int32), "y": np.array([[6]], np.int32)}
        self.assertEqual(ort_session(quotient().SerializeToString()).run(None, feed)[0].tolist(), [[0]])

    def test_raster_and_pipeline_match_safetensors(self):
        rasters = [f"raster p: [u8; 4] size {size} {{ emit {code} }}" for size, code in (
            ("4 4", "1 / (p[2] + 1) * p[3]"), ("4 4", "p[3] * (1 / (p[0] + 1))"),
            ("4 4", "(5 % 4) / (p[1] + 1) * p[3] % 256"), ("1 1", "(p[0] + 1) / (p[2] + 1) * p[3]"))]
        data = np.array([1, 6], np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "a.aim").write_text("record R { a:u8 b:u8 } frame r: R output 8 { print 1 / (r.a + 1) * r.b }", "utf-8")
            (root / "d.aim").write_text("record R { a:u8 b:u8 } decide r: R { propose m from 0..3 check true "
                                        "maximize 1 / (r.a + 1) * r.b else infeasible }", "utf-8")
            (root / "last.aim").write_text("record R { a:u8 b:u8 } frame r: R output 8 { print r.b }", "utf-8")
            pipelines = ['pipeline P input 2 { step t from "a.aim" (input[0:2]) return t }',
                         'pipeline P input 2 { step d from "d.aim" (input[0:2]) step t from "last.aim" '
                         '(d[0] as u8, d[2] as u8) return t report d }']
            for source in (*rasters, *pipelines):
                with self.subTest(source=source):
                    safe, graph = compile_pair(source, root)
                    wanted = Artifact(safe, FORMATS[0]).run(data)
                    for got, port in zip(plain(graph, input=data), wanted, strict=True):
                        np.testing.assert_array_equal(got, port)


if __name__ == "__main__":
    unittest.main()
