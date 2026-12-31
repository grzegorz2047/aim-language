"""Sprawdź sam protokół tensorów teach, niezależnie od składni instrukcji learn."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save

from aim_lang.core.compiler import compile_source
from aim_lang.core.runtime import classifiers, infer, learned_heads, prepare_cell
from aim_lang.core.streaming import Stream


def _zero_model(path, hidden=False):
    """Trzy klasy, początkowo remis. Dla x=2 druga ukryta aktywacja jest zerowa."""
    data = {}
    if hidden:
        data["layers.0.weight"] = np.array([[1], [-1]], np.float32)
        data["layers.0.bias"] = np.array([0, -2], np.float32)
    prefix = f"layers.{int(hidden)}."
    data[prefix + "weight"] = np.zeros((3, 2 if hidden else 1), np.float32)
    data[prefix + "bias"] = np.zeros(3, np.float32)
    path.write_bytes(save(data))


def _program(body, layout="dense"):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)
        _zero_model(path / "a.safetensors")
        _zero_model(path / "b.safetensors", hidden=True)
        return compile_source(
            'model a from "a.safetensors" model b from "b.safetensors" ' + body,
            base_dir=path, layout=layout)


def _teach(weights, index=0, target=None):
    prefix = f"model.{index}."
    h = weights["h0"].size
    table = np.zeros((weights[prefix + "steps"].size, 9), np.int64)
    table[0, 0] = 1
    # Każde następne wywołanie wyłącznie czyta. Pierwsze uczy z bieżącego bajtu lub stałej.
    table[0, 1:] = h + (np.arange(8) if target is None else 9 + ((target >> np.arange(8)) & 1))
    weights[prefix + "teach"] = table
    return table


class LearningRuntimeTests(unittest.TestCase):
    def test_exact_correction_and_confidence_before_update(self):
        body = """
            let id: u8 = 0 let p: u8 = 0
            for byte in input {
                (id, p) = a(2) print id print p
                (id, p) = a(2) print id print p
            }
        """
        for layout in ("dense", "sparse"):
            with self.subTest(layout=layout):
                weights = _program(body, layout)
                _teach(weights)
                stream = Stream(weights)
                self.assertEqual(stream.feed(b"\x02"), b"033251")
                # tau = 1 / (2 * (1 + 4)) = 0.1. Klasa 1 pozostaje bez zmian.
                tail = stream._state[weights["h0"].size:]
                expected = np.array([-.2, 0, .2, -.1, 0, .1], np.float32)
                np.testing.assert_array_equal(tail, expected)
                self.assertEqual(stream.feed(b"\x02"), b"251251")
                np.testing.assert_array_equal(stream._state[-6:], expected)
                self.assertEqual(infer(weights, b"\x02\x02"), b"033251251251")

    def test_reuse_in_ensemble_hidden_features_and_separate_heads(self):
        weights = _program("""
            ensemble pair = [a, b]
            for byte in input {
                print pair(2) print a(2) print pair(2) print b(2) print pair(2)
            }
        """)
        _teach(weights, 1, 2)
        _teach(weights, 2, 1)
        original = {key: t.copy() for key, t in weights.items()}
        stream = Stream(weights)
        self.assertEqual(stream.feed(b"."), b"00201")
        self.assertEqual(stream.feed(b".", final=True), b"12111")
        tail = stream._state[weights["h0"].size:]
        heads = learned_heads(classifiers(weights), tail)
        self.assertEqual(set(heads), {"model.1.", "model.2."})
        np.testing.assert_array_equal(heads["model.1."][0],
                                      np.array([[-.2], [0], [.2]], np.float32))
        np.testing.assert_array_equal(heads["model.2."][0],
                                      np.array([[-.2, 0], [.2, 0], [0, 0]], np.float32))
        np.testing.assert_array_equal(heads["model.2."][1],
                                      np.array([-.1, .1, 0], np.float32))
        for key in original:
            np.testing.assert_array_equal(weights[key], original[key])

    def test_bias_only_cross_stream_isolation_reset_and_failure_rollback(self):
        weights = _program('for byte in input { print a(0) print a(0) }')
        _teach(weights)
        left, right = Stream(weights), Stream(weights)
        self.assertEqual(left.feed(b"\x01"), b"01")
        np.testing.assert_array_equal(left._state[-6:], [0, 0, 0, -.5, .5, 0])
        self.assertEqual(right.feed(b"\x02"), b"02")
        self.assertEqual(left.feed(b"\x01"), b"11")
        saved = left._state.copy()
        with self.assertRaisesRegex(ValueError, "Etykieta"):
            left.feed(b"\x02\x03")
        np.testing.assert_array_equal(left._state, saved)
        self.assertTrue(left.failed)
        left.reset()
        self.assertEqual(left.feed(b"\x01"), b"01")
        self.assertEqual(right.feed(b"\x02"), b"22")

    def test_preexisting_head_with_margin_and_large_pixels(self):
        weights = _program('print a(255) print a(255)')
        weights["model.0.layers.0.weight"][0, 0] = 1
        weights["model.0.layers.0.bias"][0] = 1
        _teach(weights, target=1)
        stream = Stream(weights)
        self.assertEqual(stream.feed(final=True), b"01")
        tau = 257 / (2 * (1 + 255**2))
        expected = np.array([1 - 255 * tau, 255 * tau, 0, 1 - tau, tau, 0], np.float32)
        np.testing.assert_array_equal(stream._state[-6:], expected)

    def test_invalid_routing(self):
        weights = _program('print a(1) print a(2)')
        good = _teach(weights)
        invalid = [good.astype(np.int32), good[0], good[:, :-1], good[:1],
                   np.zeros_like(good)]
        for index, value in [((0, 0), 2), ((1, 0), -1), ((1, 1), -1),
                             ((0, 8), weights["h0"].size + 11)]:
            broken = good.copy()
            broken[index] = value
            invalid.append(broken)
        for table in invalid:
            with self.subTest(table=table), self.assertRaisesRegex(ValueError, "teach"):
                prepare_cell({**weights, "model.0.teach": table})
        group = _program('ensemble pair = [a, b] print pair(2)')
        _teach(group, target=1)
        with self.assertRaisesRegex(ValueError, "teach"):
            prepare_cell(group)
