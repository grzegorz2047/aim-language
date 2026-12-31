"""Od grafu ONNX do edytowalnego net multi, bez wykonania nieznanego kodu."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from onnx import AttributeProto as A, ModelProto, TensorProto as T, helper

from aim_lang.net.cli import command
from aim_lang.net.multi import read_multi, translate_multi


port = helper.make_tensor_value_info


def graph(nodes, inputs, outputs, weights=(), ms=False):
    versions = [helper.make_opsetid("", 17)]
    if ms:
        versions.append(helper.make_opsetid("com.microsoft", 1))
    return helper.make_model(helper.make_graph(nodes, "próba 1", inputs, outputs, list(weights)),
                             opset_imports=versions, ir_version=9)


def split_graph():
    shape = ["batch", None, 2]
    return graph([helper.make_node("Add", ["x", "past.0"], ["full"], name="add / 0"),
                  helper.make_node("Split", ["full"], ["y", "present.0"], axis=-1)],
                 [port(name, T.BFLOAT16, shape) for name in ("x", "past.0")],
                 [port(name, T.BFLOAT16, ["batch", None, 1]) for name in ("y", "present.0")])


def external_graph(location="w.data"):
    w = T(name="w", data_location=T.EXTERNAL, data_type=T.UINT8, dims=[4])
    for key, value in [("location", location), ("offset", "3"), ("length", "4")]:
        w.external_data.add(key=key, value=value)
    return graph([helper.make_node("Add", ["x", "w"], ["y"])], [port("x", T.UINT8, [4])],
                 [port("y", T.UINT8, [4])], [w])


class MultiTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name).resolve()
        self.ref = self.dir / "ref.onnx"
        self.src = self.dir / "net.aim"
        self.data = self.dir / "net.aimdata"
        self.shard = self.dir / "w.data"

    def test_external_weights_never_use_an_ambiguous_symlink_base(self):
        self.ref.write_bytes(external_graph().SerializeToString())
        with patch.object(Path, "is_symlink", return_value=True), \
                patch("aim_lang.net.multi._pins") as pins:
            with self.assertRaisesRegex(ValueError, "bezpośrednią ścieżkę"):
                translate_multi(self.ref, self.src)
            pins.assert_not_called()

    def convert(self, model, ops=()):
        self.ref.write_bytes(model.SerializeToString())
        files, report = translate_multi(self.ref, self.src, ops)
        for path, data in files.items():
            path.write_bytes(data)
        return self.src.read_text("utf8"), report

    def cli(self, action, rc=0, **kwargs):
        config = dict(model=self.src if action == "inspect" else self.ref,
                      source=self.src, output=self.src, multi=True, lower_op=[],
                      flat=False, strict=False, cases=None, with_probes=False, json=True,
                      names=None, names_template=None)
        args = SimpleNamespace(command=action, **{**config, **kwargs})
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()):
            self.assertEqual(command(args), rc, out.getvalue())
        return out.getvalue()

    def test_roundtrip_multi_output_bf16_and_dynamic_axes(self):
        model = split_graph()
        text, report = self.convert(model)
        self.assertIn('[bf16; "batch", ?, 2]', text)
        self.assertIn('let (y, "present.0") = Split(full, axis=-1)', text)
        self.assertTrue(report["roundtrip_exact"] and report["source_bytes_exact"])
        self.assertFalse(report["inference_verified"] or report["optimization_enabled"])
        data = ModelProto.FromString(self.data.read_bytes()).graph
        self.assertFalse(data.node or data.input or data.output)
        self.ref.unlink()
        self.cli("check")
        self.cli("build")
        self.assertEqual(self.src.with_suffix(".onnx").read_bytes(), model.SerializeToString())
        self.cli("build", rc=1)

    def test_cli_writes_atomic_artifacts_and_separates_modes(self):
        self.ref.write_bytes(split_graph().SerializeToString())
        for options in (dict(strict=True), dict(flat=True), dict(with_probes=True),
                        dict(cases=self.ref), dict(lower_op=["Foo"], multi=False)):
            self.cli("convert", rc=2, **options)
        self.assertFalse(self.src.exists())
        self.data.write_bytes(b"already here")
        self.cli("convert", rc=2)
        self.assertFalse(self.src.exists())
        self.assertEqual(self.data.read_bytes(), b"already here")
        self.data.unlink()
        report = json.loads(self.cli("convert"))
        self.assertEqual(report, json.loads(self.src.with_suffix(".report.json").read_text()))
        self.assertEqual(json.loads(self.cli("inspect"))["outputs"], 2)

    def test_edits_rebuild_and_bad_connections_are_rejected(self):
        text, _ = self.convert(split_graph())
        edited = text.replace("Add(", "Mul(")
        self.assertEqual(read_multi(edited, self.src)[0].graph.node[0].op_type, "Mul")
        for a, b in [('(y, "present.0")', '(y, y)'), ('Add(x,', 'Add(z,'),
                     ('return (y, "present.0")', 'return (y)'),
                     ('return (y, "present.0")', 'return (y, x2)'),
                     ('Add(', 'Bogus('), ('Add(x, "past.0")', 'Add(x)'),
                     ('"net.aimdata"', '"../net.aimdata"'), ("axis=-1", "axis=1, axis=1")]:
            with self.subTest(edit=b), self.assertRaises(ValueError):
                read_multi(text.replace(a, b), self.src)

    def test_optional_positions_domain_and_scalar_tensor(self):
        value = helper.make_tensor("", T.INT64, [], [-1])
        nodes = [helper.make_node("Constant", [], ["idx"], value=value),
                 helper.make_node("Select25", ["x", "", "idx"], ["", "return"],
                                  domain="com.microsoft", label="abc", f=-0.0)]
        model = graph(nodes, [port("x", T.FLOAT, [0])], [port("return", T.FLOAT, [])], ms=True)
        text, _ = self.convert(model)
        self.assertIn('let (?, "return") = com.microsoft.Select25(x, ?, idx,', text)
        self.assertIn('value=i64 -1', text)
        self.assertEqual(read_multi(text, self.src)[0], model)

    def test_no_hidden_program_in_data(self):
        text, _ = self.convert(split_graph())
        raw = self.data.read_bytes()
        self.data.write_bytes(self.ref.read_bytes())
        with self.assertRaisesRegex(ValueError, "skrót"):
            read_multi(text, self.src)
        changed = text.replace(sha256(raw).hexdigest(), sha256(self.data.read_bytes()).hexdigest())
        with self.assertRaisesRegex(ValueError, "ukryty"):
            read_multi(changed, self.src)

    def test_external_pins_exact_range_only(self):
        self.shard.write_bytes(b"---1234---")
        text, report = self.convert(external_graph())
        self.assertEqual(report["external_bytes"], 4)
        self.assertIn(sha256(b"1234").hexdigest(), text)
        self.shard.write_bytes(b"abc1234xyz")
        self.assertTrue(read_multi(text, self.src)[1]["weights_verified"])
        for bad in ["Bogus(x, w)", "Add(x)"]:
            with self.assertRaises(ValueError):
                read_multi(text.replace("Add(x, w)", bad), self.src)
        self.shard.write_bytes(b"abc1235xyz")
        self.cli("build", rc=1)
        self.assertFalse(self.src.with_suffix(".onnx").exists())
        self.assertFalse(json.loads(self.cli("inspect"))["weights_verified"])

    def test_simplified_layer_norm_inline_and_external_preserve_graph_and_check_schema(self):
        self.shard.write_bytes(b"\x00\x00\x80\x3f" * 4)
        shape = ["batch", 4]
        for external in (False, True):
            w = helper.make_tensor("w", T.FLOAT, [4], [1.] * 4)
            if external:
                w.ClearField("float_data")
                w.data_location = T.EXTERNAL
                w.external_data.add(key="location", value=self.shard.name)
            node = helper.make_node("SimplifiedLayerNormalization", ["x", "w"], ["y"],
                                    axis=-1, epsilon=1e-6, stash_type=T.FLOAT)
            m = graph([node, helper.make_node("Relu", ["y"], ["z"])],
                      [port("x", T.FLOAT, shape)], [port("y", T.FLOAT, shape),
                                                   port("z", T.FLOAT, shape)], [w])
            with self.subTest(external=external):
                text, report = self.convert(m)
                self.assertTrue(report["source_bytes_exact"])
                self.assertEqual(read_multi(text, self.src)[0].SerializeToString(),
                                 m.SerializeToString())
            for old, bad in [
                ("(x, w,", "(x,"), ("(x, w,", "(x, ?,"),
                ("(x, w,", "(x, w, w,"), ("let y =", "let (y, a, b) ="),
                ("let y =", "let (?, y) ="), ("axis=-1", "unknown=-1"),
                ("axis=-1", "axis=-1.0"), ("axis=-1", "axis=2"),
                ("stash_type=1", "stash_type=7"), ("epsilon=", "epsilon=1, old="),
                ("Relu(y)", "Relu(y, y)"), ("Relu(y)", "Unknown(y)"),
                ('-> (\n    [f32; "batch", 4]', '-> (\n    [f32; "batch", 8]'),
                ('-> (\n    [f32;', '-> (\n    [f16;'),
            ]:
                with self.subTest(external=external, edit=bad):
                    self.assertIn(old, text)
                    with self.assertRaises(ValueError):
                        read_multi(text.replace(old, bad), self.src)

    def test_simplified_layer_norm_optional_output_and_defaults(self):
        m = graph([helper.make_node("SimplifiedLayerNormalization", ["x", "w"], ["y", "inv"],
                                    domain="")],
                  [port("x", T.FLOAT16, [2, 4]), port("w", T.FLOAT, [4])],
                  [port("y", T.FLOAT, [2, 4]), port("inv", T.FLOAT, [2, 1])])
        text, _ = self.convert(m)
        self.assertIn("onnx.SimplifiedLayerNormalization(x, w)", text)
        self.assertEqual(read_multi(text, self.src)[0], m)
        with self.assertRaises(ValueError):
            read_multi(text.replace("[f32; 2, 1]", "[i32; 2, 1]"), self.src)

    def test_reduce_sum_empty_ints_is_typed_and_checked_against_opset(self):
        for axes in ([], [0, 1]):
            node = helper.make_node("ReduceSum", ["x"], ["y"])
            node.attribute.append(helper.make_attribute("axes", axes, attr_type=A.INTS))
            m = graph([node], [port("x", T.FLOAT, [2, 4])], [port("y", T.FLOAT, [1, 1])])
            m.opset_import[0].version = 11
            with self.subTest(axes=axes):
                text, report = self.convert(m)
                self.assertIn(f"axes={axes}", text)
                self.assertTrue(report["source_bytes_exact"])
                self.assertEqual(read_multi(text, self.src)[0], m)
                for bad in ("axes=[,]", "axes=[0,]", "axes=[1.0]", "keepdims=[]"):
                    with self.subTest(edit=bad), self.assertRaises(ValueError):
                        read_multi(text.replace(f"axes={axes}", bad), self.src)
                m.opset_import[0].version = 13
                with self.assertRaises(ValueError):
                    self.convert(m)

    def test_inference_ignores_stale_value_info_and_declared_outputs(self):
        self.shard.write_bytes(b"---1234")
        for external in (False, True):
            weights = list(external_graph().graph.initializer) if external else []
            m = graph([helper.make_node("Cast", ["x"], ["z"], to=T.INT32),
                       helper.make_node("Cast", ["z"], ["y"], to=T.FLOAT)],
                      [port("x", T.FLOAT, [2])], [port("y", T.FLOAT, [2])], weights)
            m.graph.value_info.append(port("z", T.INT32, [2]))
            with self.subTest(external=external):
                text, report = self.convert(m)
                self.assertTrue(report["source_bytes_exact"])
                with (patch("aim_lang.net.multi.digest_external", side_effect=AssertionError),
                      self.assertRaisesRegex(ValueError, "typ.*'z'")):
                    read_multi(text.replace("to=6", "to=7"), self.src)
                with self.assertRaisesRegex(ValueError, "typ.*'y'"):
                    read_multi(text.replace("to=1", "to=7"), self.src)
                with self.assertRaisesRegex(ValueError, "kształt.*'y'"):
                    read_multi(text.replace("-> (\n    [f32; 2]", "-> (\n    [f32; 3]"), self.src)
                m.graph.value_info[0].type.tensor_type.shape.dim[0].dim_value = 3
                with self.assertRaisesRegex(ValueError, "kształt.*'z'"):
                    self.convert(m)

    def test_unknown_schema_does_not_hide_matmul_errors_in_another_branch(self):
        branches = [
            helper.make_node("Gelu", ["x"], ["side"], domain="com.microsoft"),
            helper.make_node("SimplifiedLayerNormalization", ["x", "s"], ["side"]),
        ]
        inputs = [port("x", T.FLOAT, [2, 3]), port("s", T.FLOAT, [3]), port("w", T.FLOAT, [2, 4])]
        for branch in branches:
            for connected in (False, True):
                nodes = [branch, helper.make_node("Transpose", ["side" if connected else "x"],
                                                  ["t"], perm=[1, 0]),
                         helper.make_node("MatMul", ["t", "w"], ["y"])]
                m = graph(nodes, inputs, [port("y", T.FLOAT, [3, 4])], ms=True)
                if connected:
                    m.graph.value_info.append(port("side", T.FLOAT, [2, 3]))
                with self.subTest(op=branch.op_type, connected=connected):
                    text, _ = self.convert(m)
                    with self.assertRaisesRegex(ValueError, "MatMul"):
                        read_multi(text.replace("perm=[1, 0]", "perm=[0, 1]"), self.src)

    def test_simplified_checks_inferred_input_type_without_value_info(self):
        for cast_input in ("x", "w", "untyped"):
            nodes = [helper.make_node("Gelu", ["x"], ["untyped"], domain="com.microsoft"),
                     helper.make_node("Cast", [cast_input], ["v"], to=T.FLOAT),
                     helper.make_node("SimplifiedLayerNormalization",
                                      ["x", "v"] if cast_input == "w" else ["v", "w"], ["y"])]
            m = graph(nodes, [port("x", T.FLOAT, [2, 3]), port("w", T.FLOAT, [3])],
                      [port("y", T.FLOAT, [2, 3])], ms=True)
            with self.subTest(cast_input=cast_input):
                text, _ = self.convert(m)
                with self.assertRaisesRegex(ValueError, "SimplifiedLayerNormalization"):
                    read_multi(text.replace("to=1", "to=6"), self.src)

    def test_negative_value_info_dimension_is_unknown_and_preserved(self):
        m = graph([helper.make_node("Relu", ["x"], ["tmp"]),
                   helper.make_node("Identity", ["tmp"], ["y"])],
                  [port("x", T.FLOAT, [3, 4])], [port("y", T.FLOAT, [3, 4])])
        m.graph.value_info.append(port("tmp", T.FLOAT, [-1, 4]))
        text, report = self.convert(m)
        self.assertTrue(report["source_bytes_exact"])
        self.assertEqual(read_multi(text, self.src)[0], m)
        m.graph.value_info[0].type.tensor_type.shape.dim[1].dim_value = 5
        with self.assertRaisesRegex(ValueError, "kształt.*tmp"):
            self.convert(m)

    def test_fractional_resize_axis_remains_unknown_through_its_consumers(self):
        # ONNX 1.24 podaje 12, 13 i 27. ORT 1.32 liczy odpowiednio 13, 14 i 28.
        for width, scale, result in ((10, 1.3, 13), (20, 0.7, 14), (40, 0.7, 28)):
            nodes, weights = [], []
            if width == 10:
                weights.append(helper.make_tensor("s", T.FLOAT, [3], [1., 1., scale]))
                attrs = {}
            else:
                t = helper.make_tensor("", T.FLOAT, [1], [scale])
                nodes.append(helper.make_node("Constant", [], ["s"], value=t))
                attrs = {"axes": [-1]}
            nodes += [helper.make_node("Resize", ["x", "", "s"], ["z"], **attrs),
                      helper.make_node("Identity", ["z"], ["out"]),
                      helper.make_node("MatMul", ["out", "w"], ["y"])]
            m = graph(nodes, [port("x", T.FLOAT, [1, 2, width]), port("w", T.FLOAT, [result, 4])],
                      [port("out", T.FLOAT, [1, 2, result]), port("y", T.FLOAT, [1, 2, 4])], weights)
            m.opset_import[0].version = 18
            with self.subTest(width=width):
                text, report = self.convert(m)
                self.assertTrue(report["source_bytes_exact"])
                self.assertEqual(read_multi(text, self.src)[0], m)
                for bad in ([1, 3, result], [1, 2]):
                    m.graph.output[0].CopyFrom(port("out", T.FLOAT, bad))
                    with self.assertRaisesRegex(ValueError, "kształt.*out"):
                        self.convert(m)

    def test_integer_resize_keeps_strict_shape_checks(self):
        m = graph([helper.make_node("Resize", ["x", "", "s"], ["y"])],
                  [port("x", T.FLOAT, [1, 2, 7])], [port("y", T.FLOAT, [1, 2, 15])],
                  [helper.make_tensor("s", T.FLOAT, [3], [1., 1., 2.])])
        with self.assertRaisesRegex(ValueError, "kształt.*y"):
            self.convert(m)

    def test_pool_with_corrected_schema_keeps_spatial_checks(self):
        m = graph([helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2],
                                    strides=[2], pads=[1, 1], ceil_mode=1)],
                  [port("x", T.FLOAT, [1, 1, 7])], [port("y", T.FLOAT, [1, 1, 5])])
        m.opset_import[0].version = 22
        with self.assertRaisesRegex(ValueError, "kształt.*y"):
            self.convert(m)

    def test_pool_and_transposed_convolution_keep_batch_and_channel_checks(self):
        for op in ("AveragePool", "MaxPool", "LpPool", "ConvTranspose"):
            weights = []
            if op == "ConvTranspose":
                weights.append(helper.make_tensor("w", T.FLOAT, [1, 1, 2], [1., 1.]))
                node = helper.make_node(op, ["x", "w"], ["z"], strides=[2],
                                        auto_pad="SAME_UPPER", output_padding=[1])
                width = 14
            else:
                node = helper.make_node(op, ["x"], ["z"], kernel_shape=[2], strides=[2],
                                        pads=[1, 1], ceil_mode=1)
                width = 4
            m = graph([node, helper.make_node("Relu", ["z"], ["y"])],
                      [port("x", T.FLOAT, [1, 1, 7])], [port("y", T.FLOAT, [1, 1, width])], weights)
            m.opset_import[0].version = 18
            with self.subTest(op=op):
                text, report = self.convert(m)
                self.assertTrue(report["source_bytes_exact"])
                self.assertEqual(read_multi(text, self.src)[0], m)
                m.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 2
                with self.assertRaisesRegex(ValueError, "kształt.*y"):
                    self.convert(m)

    def test_only_intermediate_integer_constant_vector_may_have_scalar_annotation(self):
        def case(dtype, dims, public):
            t = helper.make_tensor("", dtype, dims, [1, 2])
            nodes = [helper.make_node("Constant", [], ["v"], value=t)]
            if public:
                return graph(nodes, [], [port("v", dtype, [])])
            nodes.append(helper.make_node("Identity", ["v"], ["y"]))
            m = graph(nodes, [], [port("y", dtype, dims)])
            m.graph.value_info.append(port("v", dtype, []))
            return m

        for dtype in (T.INT64, T.INT32):
            model = case(dtype, [2], False)
            text, report = self.convert(model)
            self.assertEqual(report["constant_scalar_annotations"], ["v"])
            rebuilt, report = read_multi(text, self.src)
            self.assertEqual(rebuilt, model)
            self.assertEqual(report["constant_scalar_annotations"], ["v"])
        for m in (case(T.FLOAT, [2], False), case(T.INT64, [2], True), case(T.INT32, [1, 2], False)):
            with self.assertRaisesRegex(ValueError, "kształt"):
                self.convert(m)

    def test_bad_inline_data_and_ir_are_rejected_with_external_weights(self):
        self.shard.write_bytes(b"---1234")
        for w in (T(name="bad", data_type=T.FLOAT, dims=[4], raw_data=b"123"),
                  T(name="bad", data_type=T.INT64, dims=[2], int64_data=[1]),
                  T(name="bad", data_type=T.UINT4, dims=[3], raw_data=b"\x21")):
            m = external_graph()
            m.graph.initializer.append(w)
            with self.subTest(tensor=w), self.assertRaisesRegex(ValueError, "bad"):
                self.convert(m)
        m = external_graph()
        m.ir_version = 99
        with self.assertRaisesRegex(ValueError, "IR"):
            self.convert(m)
        mask = T(name="mask", data_type=T.FLOAT, dims=[4], raw_data=b"123")
        m = graph([helper.make_node("Constant", [], ["y"], value=mask)], [], [port("y", T.FLOAT, [4])])
        with self.assertRaisesRegex(ValueError, "raw_data"):
            self.convert(m)

    def test_nonfinite_tensor_masks_and_float_attribute_bits_roundtrip(self):
        mask = helper.make_tensor("", T.FLOAT, [4], [-float("inf"), 0., float("inf"), float("nan")])
        for bits in ("ff800000", "7f800000", "7f800001", "7fc12345"):
            alpha = A.FromString(b"\x15" + bytes.fromhex(bits)[::-1])
            alpha.name, alpha.type = "alpha", A.FLOAT
            act = helper.make_node("LeakyRelu", ["x"], ["y"])
            act.attribute.append(alpha)
            m = graph([helper.make_node("Constant", [], ["x"], value=mask), act],
                      [], [port("y", T.FLOAT, [4])])
            with self.subTest(bits=bits):
                text, report = self.convert(m)
                self.assertIn('value=tensor "', text)
                self.assertIn(f'alpha=f32bits "{bits}"', text)
                self.assertTrue(report["source_bytes_exact"])
                self.assertEqual(read_multi(text, self.src)[0].SerializeToString(),
                                 m.SerializeToString())
                with self.assertRaisesRegex(ValueError, "f32bits"):
                    read_multi(text.replace(f'"{bits}"', '"abcd"'), self.src)

    def test_overflow_after_narrowing_to_f32_is_not_an_infinity_literal(self):
        value = helper.make_tensor("", T.FLOAT, [1], [1.25])
        m = graph([helper.make_node("Constant", [], ["x"], value=value),
                   helper.make_node("LeakyRelu", ["x"], ["y"], alpha=0.25)],
                  [], [port("y", T.FLOAT, [1])])
        text, _ = self.convert(m)
        for old, bad in (("1.25", "1e80"), ("0.25", "-1e80")):
            with self.subTest(number=bad), self.assertRaisesRegex(ValueError, "f32"):
                read_multi(text.replace(old, bad), self.src)

    def test_unranked_ports_are_not_rewritten_as_scalars(self):
        m = graph([helper.make_node("Identity", ["x"], ["y"])],
                  [port("x", T.FLOAT, None)], [port("y", T.FLOAT, None)])
        text, report = self.convert(m)
        self.assertEqual(text.count("[f32; *]"), 2)
        self.assertTrue(report["source_bytes_exact"])
        self.assertEqual(read_multi(text, self.src)[0], m)
        with self.assertRaises(ValueError):
            read_multi(text.replace("Identity(x)", "Add(x)"), self.src)

    def test_missing_external_allows_analysis_only(self):
        text, report = self.convert(external_graph())
        self.assertEqual(report["unpinned_files"], ["w.data"])
        self.assertFalse(report["weights_verified"])
        self.assertIn("sha256 ?", text)
        self.assertTrue(report["source_bytes_exact"])
        self.cli("inspect")
        self.cli("check", rc=1)
        self.shard.write_bytes(b"---1234")
        self.cli("build", rc=1)
        self.assertFalse(self.src.with_suffix(".onnx").exists())

    def test_unsafe_duplicate_and_over_budget_fail_before_io(self):
        duplicate = external_graph()
        duplicate.graph.initializer.append(duplicate.graph.initializer[0])
        with patch("aim_lang.net.multi.digest_external", side_effect=AssertionError):
            for m in (duplicate, external_graph("../w"), external_graph("net.aimdata")):
                with self.assertRaises(ValueError):
                    self.convert(m)
            with patch("aim_lang.net.multi.MAX_EXTERNAL", 3), self.assertRaises(ValueError):
                self.convert(external_graph())
            with patch("aim_lang.net.multi.MAX_NODES", 1), self.assertRaises(ValueError):
                self.convert(split_graph())

    def test_operator_expansion_requires_opt_in_and_is_never_certified(self):
        original = graph([helper.make_node("GatedRMSNorm", ["x", "w", "z"], ["y"],
                                           domain="com.microsoft", activation="sigmoid")],
                         [port("x", T.FLOAT, [1, 4]), port("w", T.FLOAT, [2]),
                          port("z", T.FLOAT, [1, 4])], [port("y", T.FLOAT, [1, 4])], ms=True)
        text, report = self.convert(original)
        self.assertIn("com.microsoft.GatedRMSNorm", text)
        self.assertTrue(report["original_graph_exact"])
        text, report = self.convert(original, ["GatedRMSNorm"])
        self.assertTrue(report["roundtrip_exact"])
        self.assertFalse(report["original_graph_exact"] or report["source_bytes_exact"])
        self.assertFalse(report["inference_verified"] or report["optimization_enabled"])
        self.assertEqual(report["lowered"], {"com.microsoft.GatedRMSNorm": 1})
        self.assertIn("Sqrt(", text)
        self.assertNotIn("com.microsoft", text)
        self.assertGreater(len(read_multi(text, self.src)[0].graph.node), 1)
        with self.assertRaises(ValueError):
            self.convert(original, ["CausalConvWithState"])

    def test_expansion_cannot_rewire_a_neighbour_or_capture_other_inputs(self):
        from aim_lang.net.ops import lower_model
        original = graph([
            helper.make_node("GatedRMSNorm", ["x", "w", "z"], ["r"], domain="com.microsoft"),
            helper.make_node("Add", ["r", "p"], ["y"])],
            [port(name, T.FLOAT, [1, 4]) for name in ("x", "z", "p")] + [port("w", T.FLOAT, [2])],
            [port("y", T.FLOAT, [1, 4])], ms=True)
        _, report = self.convert(original, ["GatedRMSNorm"])
        self.assertEqual(report["expansion_spans"][0]["count"], report["nodes"] - 1)
        for i in (-1, 0):
            bad = lower_model(original)
            if i == -1:
                bad.graph.node[-1].op_type = "Sub"
            else:
                next(n for n in bad.graph.node if "x" in n.input).input[0] = "p"
            with patch("aim_lang.net.ops.lower_model", return_value=bad), self.assertRaises(ValueError):
                self.convert(original, ["GatedRMSNorm"])
