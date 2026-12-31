"""Direct sparse network generation, optimisation and runtime budgets."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import onnxruntime as ort

from aim_lang.core.compiler import CompileError, Program, compile_program, compile_source
from aim_lang.core.network import MAX_STATE
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.optimizer import optimize
from aim_lang.core.runtime import infer
from aim_lang.core.sparse import compress


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
# Ten sam program z tablicą na 32 bajty zamiast 8.
SORT = ((EXAMPLES / "sort.aim").read_text("utf8")
        .replace("[u8; 8] = [0; 8]", "[u8; 32] = [0; 32]").replace("u4", "u8").replace("limit 8", "limit 32"))


class LargeTests(unittest.TestCase):
    def test_large_program_has_no_dense_stage(self):
        zeros = np.zeros
        def no_matrix(shape, *args, **kwargs):
            if isinstance(shape, tuple) and len(shape) == 2:
                self.fail(f"unexpected dense array {shape}")
            return zeros(shape, *args, **kwargs)

        with patch("numpy.zeros", no_matrix):
            weights = compile_source(SORT, optimize=True)
            self.assertNotIn("W", weights)
            self.assertNotIn("V", weights)
            self.assertGreater(weights["b"].size, 2048)
            self.assertLess(weights["W.row"].size + weights["V.row"].size, 30_000)
            self.assertEqual(infer(weights, bytes([2, 1, 0])), b"0 1 2\n")

    def test_direct_generation_matches_dense_and_merge(self):
        for name in ("sort", "spaces", "hybrid", "functions", "histogram", "calc"):
            source = (EXAMPLES / f"{name}.aim").read_text("utf8")
            for optimized in (False, True):
                with self.subTest(program=name, optimized=optimized):
                    dense = compile_source(source, base_dir=EXAMPLES, layout="dense", optimize=optimized)
                    sparse = compile_source(source, base_dir=EXAMPLES, layout="sparse", optimize=optimized)
                    expected = compress(dense)
                    self.assertEqual(set(expected), set(sparse))
                    for key in expected:
                        np.testing.assert_array_equal(expected[key], sparse[key], strict=True)
                    if optimized:
                        again = optimize(sparse)
                        for key in sparse:
                            np.testing.assert_array_equal(again[key], sparse[key], strict=True)

    def test_state_edge_memory_and_width_guards(self):
        two_kib = 'print "' + "x" * 2048 + '"'
        self.assertIn("W.col", compile_source(two_kib))
        with self.assertRaisesRegex(CompileError, "32 MiB"):
            compile_source(two_kib, layout="dense")
        with self.assertRaisesRegex(CompileError, "Stan"):
            compile_program(Program('print "' + "x" * MAX_STATE + '"'), check_only=True)
        for setting, cause in (("MAX_EDGES", "połączeń"), ("MAX_WIDTH", "neuronów")):
            with patch("aim_lang.core.network." + setting, 600), self.assertRaisesRegex(CompileError, cause):
                compile_program(Program(SORT), check_only=True)
        with patch("aim_lang.core.network.MAX_ROUTING_BYTES", 1), self.assertRaisesRegex(CompileError, "Adresy"):
            compile_program(Program((EXAMPLES / "hybrid.aim").read_text("utf8"), EXAMPLES),
                            check_only=True)

    def test_32_bytes_boundary_and_error(self):
        weights = compile_source(SORT, optimize=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        model = ort.InferenceSession(export_onnx(weights), options, providers=["CPUExecutionProvider"])
        for data in (b"", bytes([255, 0, 0, 1, 255]), bytes([0] * 16 + [255] * 16), bytes(range(33))):
            with self.subTest(n=len(data)):
                out, status = model.run(None, {"input": np.frombuffer(data, np.uint8)})
                if len(data) > 32:
                    self.assertEqual((out.tobytes(), status.item()), (b"", 1))
                    with self.assertRaisesRegex(ValueError, "indeks"):
                        infer(weights, data)
                else:
                    expected = (" ".join(map(str, sorted(data))) + "\n").encode()
                    self.assertEqual((out.tobytes(), status.item()), (expected, 0))
                    self.assertEqual(infer(weights, data), expected)
