"""Odtwarzanie bitów wag FP32, w tym znaku zera i granic indeksów."""

from dataclasses import replace
from hashlib import sha256
import unittest
from unittest.mock import patch

import numpy as np
from onnx import TensorProto, helper, numpy_helper
from safetensors.numpy import load, save

from aim_lang.net.matrix import restore_matrix
from aim_lang.net.syntax import format_net, parse_net
from aim_lang.net.build import build_net, validate_model
from aim_lang.net.cli import _bundle, _compiled
from aim_lang.net.convert import translate
from aim_lang.net.verify import structure


def graph(weights):
    shape = next(iter(weights.values())).shape
    names = ["x"] + [f"y{i}" for i in range(len(weights))]
    nodes = [helper.make_node("Add", [names[i], key], [names[i+1]]) for i, key in enumerate(weights)]
    x, y = [helper.make_tensor_value_info(n, TensorProto.FLOAT, shape) for n in ("x", names[-1])]
    params = [numpy_helper.from_array(a, name) for name, a in weights.items()]
    model = helper.make_model(helper.make_graph(nodes, "demo", [x], [y], params),
                              ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    return validate_model(model)


def matrices():
    rng = np.random.default_rng(25)
    shape = (37, 41)  # niepełny bajt w ostatniej kolumnie bits
    noise = rng.standard_normal(shape, dtype=np.float32)
    half = noise.astype(np.float16).astype(np.float32)
    half[0, :2] = [0., -0.]
    signs = np.copysign(np.zeros(shape, np.float32), noise)
    sparse = np.zeros(shape, np.float32)
    sparse.ravel()[[0, 100, -1]] = [-0., 1.3, -9.1]
    palette = np.array([0., -0., 2.5, -1.1, 0.9, np.finfo(np.float32).smallest_subnormal], np.float32)
    lookup = palette[rng.integers(len(palette), size=shape)]
    outer = np.multiply.outer(np.arange(1, 38, dtype="f4"), np.arange(1, 42, dtype="f4"))
    outer[0, 0] = -0.
    return dict(bits=signs, f32=half, sparse=sparse, lookup=lookup, outer=outer)


class MatrixEncoding(unittest.TestCase):
    def checked(self, weights):
        source = graph(weights)
        text, assets, rebuilt, _ = translate(source, "demo", strict=True)
        net = parse_net(text)
        self.assertEqual(format_net(net), text)
        self.assertTrue(structure(source, rebuilt)["exact"])
        self.assertTrue(structure(source, _compiled(_bundle(net, assets)))["exact"])
        for tensor in rebuilt.graph.initializer:
            self.assertEqual(tensor.raw_data, weights[tensor.name].tobytes())
        return net, load(assets[net.weights_file])

    def test_all_recipes_restore_original_bits(self):
        for op, matrix in matrices().items():
            with self.subTest(op=op):
                net, arrays = self.checked({"w": matrix})
                rule, = net.recipes
                self.assertEqual(rule.op, op)
                self.assertEqual(rule.attrs["digest"], sha256(matrix).hexdigest())
                parts = tuple(arrays[k] for k in rule.args)
                self.assertEqual(restore_matrix(matrix.shape, rule, parts).tobytes(), matrix.tobytes())
                self.assertIn(0x80000000, matrix.view(np.uint32))

    def test_no_gain_keeps_raw_weights(self):
        matrix = np.random.default_rng(18).standard_normal((31, 31), dtype=np.float32)
        # Wzajemnie dopełniające się bity. Żadna płaszczyzna nie jest stała.
        matrix.view(np.uint32)[0, :2] = [0x3fffffff, 0xc0000000]
        net, arrays = self.checked({"w": matrix})
        self.assertFalse(net.recipes)
        self.assertEqual(arrays["w"].tobytes(), matrix.tobytes())

    def test_generated_arguments_do_not_shadow_other_weights(self):
        m = matrices()
        weights = {"w": m["outer"], "w_0": m["bits"], "w__0": m["sparse"], "w_3": m["f32"]}
        net, arrays = self.checked(weights)
        self.assertEqual(len(net.recipes), 4)
        parts = [arg for rule in net.recipes for arg in rule.args]
        self.assertEqual(len(parts), len(set(parts)))
        self.assertEqual(set(parts), set(arrays))
        self.assertTrue(set(parts).isdisjoint(weights))

    def test_palette_at_byte_boundary(self):
        rng = np.random.default_rng(26)
        for count, dtype in ((256, np.uint8), (257, np.uint16)):
            with self.subTest(count=count):
                palette = rng.standard_normal(count, dtype=np.float32)
                matrix = rng.permutation(np.tile(palette, 20)).reshape(20, count)
                net, arrays = self.checked({"w": matrix})
                rule, = net.recipes
                self.assertEqual(rule.op, "lookup")
                table, codes = (arrays[k] for k in rule.args)
                self.assertEqual(codes.dtype, dtype)
                self.assertEqual(len(table), count)

    def test_bad_mask_and_unused_padding_bits(self):
        matrix = matrices()["bits"]
        net, arrays = self.checked({"w": matrix})
        rule, = net.recipes
        codes = arrays[rule.args[0]]
        for attrs in (dict(mask=-1), dict(mask=2**32), dict(mask=0), dict(base=rule.attrs["mask"])):
            with self.subTest(attrs=attrs), self.assertRaisesRegex(ValueError, "bits"):
                invalid = replace(rule, attrs={**rule.attrs, **attrs})
                restore_matrix(matrix.shape, invalid, (codes,))
        invalid = codes.copy()
        invalid[:, -1] |= 128
        with self.assertRaisesRegex(ValueError, "bits"):
            restore_matrix(matrix.shape, rule, (invalid,))

    def test_rare_bits_use_exact_overrides_including_unsampled_positions(self):
        rng = np.random.default_rng(42)
        # Zmienna mantysa, prawie stały wykładnik i kilka odstępstw.
        words = rng.integers(0, 1 << 20, size=(257, 513), dtype=np.uint32) | 0x3f800000
        words.ravel()[[0, 3, 131073, -1]] = [0x80000000, 1, 0x40000000, 0x3e000000]
        matrix = words.view(np.float32)
        net, arrays = self.checked({"w": matrix})
        rule, = net.recipes
        self.assertEqual(rule.op, "bits")
        codes, indices, values = (arrays[k] for k in rule.args)
        self.assertEqual(codes.shape[0], 20)
        self.assertEqual(indices.tolist(), [0, 3, 131073, matrix.size - 1])
        self.assertEqual(values.tobytes(), words.ravel()[indices].tobytes())
        for bad in (indices[::-1], indices.astype("i4"), np.full(4, matrix.size, "u4")):
            with self.assertRaisesRegex(ValueError, "bits"):
                restore_matrix(matrix.shape, rule, (codes, bad, values))
        with self.assertRaisesRegex(ValueError, "odtworzeniu"):
            restore_matrix(matrix.shape, rule, (codes,))

    def test_bad_indices(self):
        matrix = matrices()["sparse"]
        net, arrays = self.checked({"w": matrix})
        rule, = net.recipes
        values = arrays[rule.args[1]]
        for indices in ([0, 0, 1], [1, 0, 2], [0, 1, matrix.size], [0, 1, 2**32 - 1]):
            with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, "sparse"):
                restore_matrix(matrix.shape, rule, (np.array(indices, np.uint32), values))
        matrix = matrices()["lookup"]
        net, arrays = self.checked({"w": matrix})
        rule, = net.recipes
        table, codes = (arrays[k] for k in rule.args)
        invalid = codes.copy()
        invalid[-1, -1] = len(table)
        with self.assertRaisesRegex(ValueError, "lookup"):
            restore_matrix(matrix.shape, rule, (table, invalid))

    def test_matrix_digest_survives_repacking_and_detects_lost_sign(self):
        net, arrays = self.checked({"w": matrices()["sparse"]})
        rule, = net.recipes
        key = rule.args[1]
        arrays[key] = arrays[key].copy()
        self.assertTrue(np.signbit(arrays[key][0]))
        arrays[key][0] = 0.
        data = save(arrays)
        # Poprawny skrót całego pliku nie wystarcza do potwierdzenia bitów macierzy.
        changed = replace(net, weights_sha256=sha256(data).hexdigest())
        with self.assertRaisesRegex(ValueError, "odtworzeniu"):
            build_net(changed, {net.weights_file: data})

    def test_tensor_and_total_budget_checked_before_reconstruction(self):
        text, assets, _, _ = translate(graph({"w": matrices()["outer"]}), "demo")
        net = parse_net(text)
        w, = net.weights
        huge = replace(w, shape=(4096, 4097))
        maximum = replace(w, shape=(4096, 4096))
        with patch("aim_lang.net.build.restore_matrix", side_effect=AssertionError("przedwczesny odczyt")):
            for weights in ((huge,), (maximum, replace(w, name="extra"))):
                with self.subTest(weights=weights), self.assertRaises(ValueError):
                    build_net(replace(net, weights=weights), assets)
