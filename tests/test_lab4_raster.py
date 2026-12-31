"""Eksperyment Lab 04. Zgodność rastra z programem pikselowym."""

from hashlib import sha256
from pathlib import Path
import unittest

import numpy as np
import onnx
import onnxruntime as ort
from safetensors.numpy import load

from examples.lab4.raster import compile_raster
from aim_lang.frames.compiler import prepare_frames


HERE = Path(__file__).resolve().parents[1] / "examples" / "lab4"


def session(raw):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])


def render(runtime, phase, seed):
    data = np.array([phase, seed], dtype=np.uint8)
    result, = runtime.run(["output"], {"input": data})
    return result


class RasterTests(unittest.TestCase):
    def test_artifact_and_coordinate_dependence(self):
        source = (HERE / "north.aim").read_text("utf-8")
        raw = (HERE / "raster.onnx").read_bytes()
        model = onnx.load_model_from_string(raw)
        self.assertEqual(raw, compile_raster(source, HERE))
        meta = {item.key: item.value for item in model.metadata_props}
        self.assertEqual(meta["source.sha256"], sha256(source.encode()).hexdigest())
        self.assertFalse(any(n.domain or n.op_type in ("Loop", "If", "Scan")
                             for n in model.graph.node))
        inferred = onnx.shape_inference.infer_shapes(model)
        shapes = [tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
                  for v in inferred.graph.value_info]
        self.assertIn((1, 192), shapes)
        self.assertIn((108, 1), shapes)
        self.assertLess(shapes.count((108, 192)), len(shapes) // 2)

    def test_full_frames_against_both_pixel_backends(self):
        optimized = session((HERE / "raster.onnx").read_bytes())
        baseline = session((HERE / "north.onnx").read_bytes())
        safe = prepare_frames(load((HERE / "north.safetensors").read_bytes()))
        y, x = np.indices((108, 192), dtype=np.uint8)
        for phase, seed in ((0, 0), (1, 42), (31, 255), (64, 73), (255, 0), (255, 255)):
            with self.subTest(phase=phase, seed=seed):
                grid = np.stack((x, y, np.full_like(x, phase), np.full_like(x, seed)), axis=2)
                rows = grid.reshape(-1, 4)
                result = render(optimized, phase, seed)
                self.assertEqual((result.shape, result.dtype), ((108, 192), np.uint8))
                output, lengths, status = baseline.run(["output", "length", "status"], {"input": rows})
                self.assertFalse(status.any())
                self.assertTrue((lengths == 2).all())
                self.assertTrue(((48 <= output) & (output <= 57)).all())
                if (phase, seed) in ((0, 0), (255, 255)):
                    # Ogranicz pamięć wykonawcy NumPy.
                    for start in range(0, len(rows), 2048):
                        part = slice(start, start + 2048)
                        actual = safe(rows[part])
                        for a, b in zip(actual, (output, lengths, status)):
                            np.testing.assert_array_equal(a, b[part])
                digits = output - 48
                reference = (digits[:, 0] * 10 + digits[:, 1]).reshape(108, 192)
                np.testing.assert_array_equal(result, reference)

    def test_different_programs_constants_and_axis_order(self):
        template = "frame p:[u8;4] output 2 { %s }"
        y, x = np.indices((108, 192), dtype=np.int32)
        for body, expected in (
            ('print "07"', np.full_like(x, 7)),
            ('print p[0]%10 print p[1]%10', x % 10 * 10 + y % 10),
            ('if p[2] != p[3] { print "31" } else { print "48" }', np.full_like(x, 31)),
            ('if p[0] > p[1] { print "66" } else { print "00" }', np.where(x > y, 66, 0)),
            ('print p[2]%10 print p[3]%10', np.full_like(x, 83)),
        ):
            with self.subTest(body=body):
                runtime = session(compile_raster(template % body))
                np.testing.assert_array_equal(render(runtime, 8, 3), expected)

    def test_reject_ambiguous_decoding_or_possible_row_error(self):
        for source in (
            'frame p:[u8;3] output 2 { print "11" }',
            'frame p:[u8;4] output 2 { print "X1" }',
            'frame p:[u8;4] output 2 { if p[0] > 4 { print "11" } }',
            'frame p:[u8;4] output 2 { print "1" }',
            'frame p:[u8;4] output 2 { let t = 5/p[2] print "43" }',
            'frame p:[u8;4] output 2 { if false { let t = 5%0 } print "43" }',
            'frame p:[u8;4] output 2 { print sum(p[0:1])%10 print "9" }',
        ):
            with self.subTest(source=source), self.assertRaises(ValueError):
                compile_raster(source)


if __name__ == "__main__":
    unittest.main()
