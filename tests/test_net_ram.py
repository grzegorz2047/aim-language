"""Oszczędniejsze budowanie net daje te same bajty i te same odmowy."""

from hashlib import sha256
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper
from safetensors.numpy import save

from aim_lang.net import cli, verify
from aim_lang.net.build import DTYPES, _outline, build_net, inferred_shapes, shapes_in, validate_model
from aim_lang.net.convert import _views, load_reference, reference
from aim_lang.net.limits import Limits
from aim_lang.net.syntax import parse_net
from aim_lang.net.wire import constant_size, model_size, same_bytes, tensor_size


def program(dtype="f32", rows=300):
    """Ta sama waga trafia do dwóch constant i do zwykłego działania."""
    array = np.ones((rows, 2), helper.tensor_dtype_to_np_dtype(DTYPES[dtype]))
    raw = save({"w": array})
    source = (f'opset 17 ir 8 weights "w.safetensors" sha256 "{sha256(raw).hexdigest()}" '
              f"weight w: [{dtype}; {rows}, 2] net n(x: [i64; 1]) -> [{dtype}; 1, 2] {{ "
              "let a = constant(w) let b = constant(w) let c = gather(a, x, axis=0) let d = gather(b, x, axis=0) "
              "let e = gather(w, x, axis=0) let f = concat(c, d, e, axis=0) let y = gather(f, x, axis=0) return y }")
    return source, {"w.safetensors": raw}


def gather(*weights, constant=None):
    nodes = [helper.make_node("Gather", ["w", "x"], ["y"], axis=0)]
    if constant is not None:
        nodes.insert(0, helper.make_node("Constant", [], ["w"], value=constant))
    return helper.make_model(helper.make_graph(
        nodes, "g", [helper.make_tensor_value_info("x", T.INT64, [1])],
        [helper.make_tensor_value_info("y", T.FLOAT, [1, 2])], list(weights)),
        ir_version=8, opset_imports=[helper.make_opsetid("", 17)])


def weight(rows=300):
    return numpy_helper.from_array(np.ones((rows, 2), np.float32), "w")


class WireTests(unittest.TestCase):
    def test_size_and_bytes_match_protobuf_for_every_type(self):
        for dtype in DTYPES:
            for rows in (1, 300, 9000):
                with self.subTest(dtype=dtype, rows=rows):
                    source, files = program(dtype, rows)
                    model = build_net(parse_net(source), files)
                    data = model.SerializeToString()
                    self.assertEqual(model_size(model), len(data))
                    self.assertTrue(same_bytes(model, data))

    def test_every_changed_missing_or_added_byte_is_noticed(self):
        source, files = program(rows=2)
        model = build_net(parse_net(source), files)
        data = model.SerializeToString()
        for i in range(len(data)):
            changed = bytearray(data)
            changed[i] ^= 1
            self.assertFalse(same_bytes(model, bytes(changed)), i)
        self.assertFalse(same_bytes(model, data[:-1]))
        self.assertFalse(same_bytes(model, data + b"\0"))

    def test_predicted_constant_size_is_exact(self):
        for size in (1, 100, 127, 128, 200, 16383, 16384, 70000):
            tensor = T(name="w", data_type=T.UINT8, dims=[size])
            node = helper.make_node("Constant", [], ["a"], value=tensor)
            expected = tensor_size(tensor, size), constant_size(node, size)
            tensor.raw_data = node.attribute[0].t.raw_data = bytes(size)
            self.assertEqual(expected, (tensor.ByteSize(), node.ByteSize()))
            self.assertEqual(expected, (tensor_size(tensor, 0), constant_size(node, 0)))


class OutlineTests(unittest.TestCase):
    def test_large_data_is_left_out_and_shape_values_stay(self):
        shape = numpy_helper.from_array(np.ones(300, np.int64), "s")
        for model in (gather(weight(), shape), gather(shape, constant=weight())):
            outline, _ = _outline(model)
            self.assertLess(outline.ByteSize(), model.ByteSize() - 2400 + 200)
            self.assertIn("s", [t.name for t in outline.graph.initializer])

    def test_validation_keeps_the_input_model_unchanged(self):
        for model in (gather(weight()), gather(constant=weight())):
            before = model.SerializeToString()
            result = validate_model(model)
            self.assertEqual(model.SerializeToString(), before)
            self.assertEqual(result.graph.node, model.graph.node)
            self.assertEqual(result.graph.initializer, model.graph.initializer)

    def test_helper_name_does_not_collide_with_the_model(self):
        model = gather(weight(1), constant=weight())
        model.graph.initializer[0].name = "__shape1"
        _, added = _outline(model)
        self.assertEqual(added, ["__shape2"])

    def test_damaged_large_tensors_are_refused(self):
        def short(t): t.raw_data = t.raw_data[:-4]
        def long(t): t.raw_data += b"\0" * 4
        def doubled(t): t.float_data.append(1)
        def missing(t): t.ClearField("raw_data")
        def nan(t): t.raw_data = t.raw_data[:-4] + b"\0\0\xc0\x7f"
        for change in (short, long, doubled, missing, nan):
            damaged = weight()
            change(damaged)
            for model in (gather(damaged), gather(constant=damaged)):
                with self.subTest(change=change.__name__), self.assertRaises(ValueError):
                    validate_model(model)

    def test_repeated_weight_name_is_refused_also_with_different_fields(self):
        other = weight()
        other.ClearField("raw_data")
        other.float_data.extend([1.0] * 600)
        for pair in ((weight(), weight()), (weight(), other), (other, weight()), (weight(), weight(2))):
            with self.assertRaisesRegex(ValueError, "Niepoprawna sieć ONNX"):
                validate_model(gather(*pair))


class BuildTests(unittest.TestCase):
    def test_blobs_are_removed_only_on_request(self):
        source, files = program()
        first = build_net(parse_net(source), files).SerializeToString()
        self.assertEqual(list(files), ["w.safetensors"])
        self.assertEqual(build_net(parse_net(source), files, consume=True).SerializeToString(), first)
        self.assertEqual(files, {})

    def test_limit_still_applies_before_the_graph_is_assembled(self):
        source, files = program()
        model = build_net(parse_net(source), files)
        model.graph.ClearField("value_info")  # Limit dotyczy sieci przed dopisaniem kształtów.
        size = model.ByteSize()
        self.assertTrue(build_net(parse_net(source), files, Limits(size)))
        with patch("aim_lang.net.build._fill") as fill, self.assertRaisesRegex(ValueError, "Za duż"):
            build_net(parse_net(source), files, Limits(7200))
        fill.assert_not_called()
        with self.assertRaisesRegex(ValueError, "Za duża sieć AIM"):
            build_net(parse_net(source), files, Limits(size - 1))

    def test_build_refuses_an_archive_that_restores_another_model(self):
        source, files = program()
        other = gather(weight())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder).resolve() / "p.aim"
            path.write_text(source, encoding="utf-8")
            (path.parent / "w.safetensors").write_bytes(files["w.safetensors"])
            with patch("aim_lang.net.cli._compiled", return_value=other), \
                    self.assertRaisesRegex(ValueError, "identycznego planu"):
                cli._build(path)
            self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ["p.aim", "w.safetensors"])


class ConvertTests(unittest.TestCase):
    def test_views_keep_order_type_shape_and_every_bit(self):
        arrays = {"z": np.array([-0.0, np.nan, 1], np.float32), "a": np.array(5, np.int64),
                  "pusta": np.zeros((0, 3), np.float64), "b": np.array([[True], [False]]),
                  "h": np.arange(6, dtype=np.float16).reshape(2, 3)}
        views = _views(save(arrays), arrays)
        self.assertEqual(list(views), list(arrays))
        for name, array in arrays.items():
            view = views[name]
            self.assertEqual((view.dtype, view.shape, view.tobytes()), (array.dtype, array.shape, array.tobytes()))

    def test_shapes_are_written_only_for_the_block(self):
        for model in (gather(weight()), gather(constant=weight())):
            before, shapes = model.SerializeToString(), inferred_shapes(model)
            with shapes_in(model, shapes) as shaped:
                self.assertIs(shaped, model)
                self.assertEqual(shaped.SerializeToString(), validate_model(gather_copy(before)).SerializeToString())
            self.assertEqual(model.SerializeToString(), before)
            with self.assertRaises(KeyError), shapes_in(model, shapes):
                raise KeyError
            self.assertEqual(model.SerializeToString(), before)

    def test_reference_is_the_loaded_model_with_shapes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "m.onnx"
            path.write_bytes(gather(weight()).SerializeToString())
            model, shapes, info = load_reference(path)
            other, shaped, other_info = reference(path)
            self.assertEqual(info, other_info)
            self.assertEqual(model, other)
            self.assertLess(shapes.ByteSize(), 1000)
            self.assertEqual(shaped.SerializeToString(), validate_model(model).SerializeToString())


def gather_copy(data):
    return onnx.load_model_from_string(data)


class CompareTests(unittest.TestCase):
    def model(self, change=None, value=0.0, op="Tanh"):
        array = np.arange(1, 601, dtype=np.float32).reshape(300, 2) / 1000
        if change is not None:
            array.flat[change] = value
        nodes = [helper.make_node("MatMul", ["x", "w"], ["m"]), helper.make_node(op, ["m"], ["y"])]
        return helper.make_model(helper.make_graph(
            nodes, "g", [helper.make_tensor_value_info("x", T.FLOAT, [1, 300])],
            [helper.make_tensor_value_info("y", T.FLOAT, [1, 2])], [numpy_helper.from_array(array, "w")]),
            ir_version=8, opset_imports=[helper.make_opsetid("", 17)])

    def test_shortcut_gives_the_same_report_as_the_full_comparison(self):
        rng = np.random.default_rng(1)
        for cases, auto in ((None, True), (rng.standard_normal((3, 1, 300), np.float32), False),
                            (rng.standard_normal((2, 1, 300), np.float32), True)):
            with patch.object(verify, "_paired", side_effect=AssertionError):
                quick = verify.compare(self.model(), self.model(), cases, auto=auto)
            with patch.object(verify, "_identical", return_value=None):
                full = verify.compare(self.model(), self.model(), cases, auto=auto)
            self.assertEqual(quick, full)
            self.assertTrue(quick["exact"])

    def test_shortcut_never_accepts_a_difference(self):
        close = np.nextafter(np.float32(0.6), np.float32(1))
        for other in (self.model(-1, close), self.model(0, -7), self.model(op="Sin")):
            with patch.object(verify, "_paired", wraps=verify._paired) as full:
                report = verify.compare(self.model(), other)
            full.assert_called_once()
            self.assertFalse(report["exact"])
            self.assertIsNotNone(report["first_mismatch"])

    def test_difference_only_in_the_last_case_is_found(self):
        cases = np.zeros((4, 1, 300), np.float32)
        cases[:, 0, 0] = 1
        cases[-1, 0, 5] = 1
        report = verify.compare(self.model(), self.model(10, 9), cases, auto=False)
        self.assertEqual((report["first_mismatch"]["index"], report["first_mismatch"]["layer"]), (3, 0))

    def test_errors_keep_the_number_of_the_case(self):
        cases = np.ones((3, 1, 300), np.float32)
        cases[2, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "na wejściu w próbie 2"):
            verify.compare(self.model(), self.model(), cases)

    def test_one_session_at_a_time_when_models_agree(self):
        alive, most = weakref.WeakSet(), []
        create = verify.make_session

        class Session:
            def __init__(self, session): self.session = session
            def __getattr__(self, name): return getattr(self.session, name)

        def make(*args, **kwargs):
            session = Session(create(*args, **kwargs))
            alive.add(session)
            most.append(len(alive))
            return session

        with patch.object(verify, "make_session", make):
            verify.compare(self.model(), self.model())
        self.assertEqual(most, [1, 1, 1, 1])

    def test_models_stay_unchanged(self):
        for other in (self.model(), self.model(0, 3)):
            model = self.model()
            before = model.SerializeToString(), other.SerializeToString()
            verify.compare(model, other)
            verify.structure(model, other)
            self.assertEqual((model.SerializeToString(), other.SerializeToString()), before)

    def test_structure_compares_weight_bits(self):
        self.assertTrue(verify.structure(self.model(0, -0.0), self.model(0, -0.0))["exact"])
        self.assertFalse(verify.structure(self.model(0, -0.0), self.model(0, 0.0))["exact"])


if __name__ == "__main__":
    unittest.main()
