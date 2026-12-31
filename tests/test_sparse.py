"""Cross-check sparse control weights with both execution engines."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx
import onnxruntime as ort
from safetensors.numpy import load, save

from aim_lang.core.compiler import compile_source
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.runtime import infer, prepare_cell
from aim_lang.core.sparse import compress, output_pair


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def session(blob):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(blob, options, providers=["CPUExecutionProvider"])


def trace(weights, data):
    events = []
    def record(step, cursor, h, byte, advance, halt):
        events.append((step, cursor, h.tobytes(), byte, advance, halt))

    return infer(weights, data, record), events


class SparseTests(unittest.TestCase):
    def test_exact_sizes_and_selection(self):
        for name in ("hello", "sort"):
            source = (EXAMPLES / (name + ".aim")).read_text("utf8")
            dense = compile_source(source, optimize=True)
            small = compile_source(source, optimize=True, layout="sparse")
            pair = output_pair(dense, "auto")
            regular, compact = output_pair(dense, "dense"), output_pair(dense, "sparse")
            self.assertEqual(list(map(len, pair)), [min(len(a), len(b))
                                                   for a, b in zip(regular, compact, strict=True)])
            for key, matrix in zip(("W", "V"), prepare_cell(small)[1:4:2], strict=True):
                self.assertNotIn(key, small)
                restored = np.zeros(matrix.shape, np.float32)
                restored[matrix.row, matrix.col] = matrix.values
                np.testing.assert_array_equal(restored, dense[key])
            if name == "hello":
                self.assertIn("W", load(pair[0]))
            else:
                self.assertIn("W.row", load(pair[0]))
                self.assertLess(len(pair[0]), 64 * 1024)
                self.assertLess(len(pair[1]), 64 * 1024)
                graph = onnx.load_model_from_string(pair[1]).graph
                self.assertFalse(any(t.name in ("W", "V") for t in graph.initializer))
                body = next(n for n in graph.node if n.op_type == "Loop").attribute[0].g
                self.assertEqual(sum(n.op_type == "ScatterElements" for n in body.node), 2)

    def test_runtime_and_onnx_match_dense_traces(self):
        data = bytes([230, 32, 55, 128, 128, 128, 42, 71, 238])
        for name in ("hybrid", "train", "spaces", "functions", "hello"):
            for optimized in (False, True):
                with self.subTest(program=name, optimized=optimized):
                    source = (EXAMPLES / (name + ".aim")).read_text("utf8")
                    dense = compile_source(source, optimize=optimized, base_dir=EXAMPLES)
                    sparse = load(save(compress(dense)))
                    baseline = trace(dense, data)
                    self.assertEqual(trace(sparse, data), baseline)
                    result, *status = session(export_onnx(sparse)).run(
                        None, {"input": np.frombuffer(data, np.uint8)})
                    self.assertEqual(result.tobytes(), baseline[0])
                    if status:
                        self.assertEqual(status[0].item(), 0)

    def test_empty_rows_and_empty_projection(self):
        weights = compile_source('print "A"')
        weights["V"].fill(0)
        sparse = compress(weights)
        self.assertEqual(sparse["V.row"].size, 0)
        self.assertTrue((np.ones(weights["W"].shape[1]) @ prepare_cell(sparse)[3] == 0).all())
        with self.assertRaisesRegex(ValueError, "STOP"):
            infer(sparse)

    def test_malformed_coo(self):
        def replace(**changes):
            return {**compile_source('print "A"', layout="sparse"), **changes}

        bad = replace()
        del bad["W.col"]
        cases = [bad, replace(W=np.zeros((1, 1))), replace(**{"W.values": np.ones(1)}),
                 replace(**{"V.row": np.zeros((2, 1), np.int32)})]
        for field in ("W.row", "W.col", "V.row", "V.col"):
            for invalid in (-1, 32767):
                bad = replace()
                bad[field][-1] = invalid
                cases.append(bad)
        for name in ("W", "V"):
            bad = replace()
            for field in (name + ".row", name + ".col"):
                bad[field][1] = bad[field][0]
            cases.append(bad)
        for bad in cases:
            with self.assertRaises(ValueError):
                infer(bad)
            with self.assertRaises(ValueError):
                export_onnx(bad)

    def test_status_and_suppression_of_partial_output(self):
        program = """
            let tab: [u8; 1] = [9]
            print "partial"
            for b in input {
                while b == 2 limit 2 { print "loop" }
                print tab[b]
            }
        """
        for optimized in (False, True):
            sparse = compile_source(program, layout="sparse", optimize=optimized)
            graph = session(export_onnx(sparse))
            for byte, status in ((1, 1), (2, 2)):
                out, code = graph.run(None, {"input": np.array([byte], np.uint8)})
                self.assertEqual((out.tobytes(), code.item()), (b"", status))
                with self.assertRaisesRegex(ValueError, "indeks" if byte == 1 else "while"):
                    infer(sparse, bytes([byte]))

    def test_cli_build_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "copy.aim")
            path.write_text("for b in input { print b }", "utf8")
            cli = [sys.executable, "-B", EXAMPLES.parent / "aim.py"]
            result = subprocess.check_output([*cli, "verify", path, "--layout", "sparse",
                                              "--bytes", "0", "255"], stderr=subprocess.PIPE)
            self.assertEqual(result, bytes([0, 255]))
            subprocess.check_output([*cli, "build", "-O", path, "--layout", "sparse"])
            path.unlink()
            self.assertIn("V.col", load(path.with_suffix(".opt.safetensors").read_bytes()))
            for suffix in (".opt.safetensors", ".opt.onnx"):
                out = subprocess.check_output([*cli, "run", path.with_suffix(suffix), "test"])
                self.assertEqual(out, b"test")
