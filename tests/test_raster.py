"""Testy ogólnego rastra AIM 7 (aim_lang/records/raster.py), przykładów i regresji #421.7c/d."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort
from safetensors.numpy import load, save

from aim_lang.records.raster import (
    MAX_PIXELS,
    RASTER_PLAN,
    RasterProgram,
    check_raster,
    compile_raster,
    raster_source,
)
from examples.lab4 import raster as lab4_raster


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "raster"
LAB4 = ROOT / "examples" / "lab4"


def _ort_run(raw: bytes, params: list[int] | bytes) -> np.ndarray:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(raw, opts, providers=["CPUExecutionProvider"])
    data = np.frombuffer(bytes(params), dtype=np.uint8)
    (out,) = sess.run(["output"], {"input": data})
    return out


def _reference_load_chart(load_a: int, load_b: int, deadline: int, verdict: int) -> np.ndarray:
    w, h = 192, 108
    left, right = 16, 175
    span = right - left + 1
    bar_a_end = left + (load_a * span + 254) // 255
    bar_b_end = left + (load_b * span + 254) // 255
    limit_x = left + (deadline * span + 254) // 255
    out = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            in_plot = 15 <= x <= 177 and 14 <= y <= 84
            on_border = ((x in (15, 177)) and 14 <= y <= 84) or ((y in (14, 84)) and 15 <= x <= 177)
            on_grid = in_plot and (x % 32 == 16)
            in_bar_a = left <= x < bar_a_end and 24 <= y < 44
            in_bar_b = left <= x < bar_b_end and 54 <= y < 74
            on_deadline = x == limit_x and 16 <= y <= 82
            color = 0
            if on_grid:
                color = 2
            if on_deadline:
                color = 6
            if in_bar_a:
                color = 5 if x >= limit_x else 3
            if in_bar_b:
                color = 5 if x >= limit_x else 4
            if on_border:
                color = 1
            if 92 <= y < 102 and left <= x <= right:
                color = 8 if verdict == 1 else (9 if verdict == 2 else 7)
            out[y, x] = color
    return out


class RasterTests(unittest.TestCase):
    def test_north_raster_matches_lab4_pixel_for_pixel(self):
        src_path = EXAMPLES / "north_raster.aim"
        self.assertTrue(raster_source(src_path))
        source = src_path.read_text(encoding="utf-8")
        safe_bytes, onnx_bytes = compile_raster(source)
        safe_prog = RasterProgram(safe_bytes, ".safetensors")
        onnx_prog = RasterProgram(onnx_bytes, ".onnx")
        lab4_raw = (LAB4 / "raster.onnx").read_bytes()

        model = onnx.load_model_from_string(onnx_bytes)
        meta = {m.key: m.value for m in model.metadata_props}
        self.assertEqual(meta["aim.kind"], "raster")
        self.assertEqual(meta["aim.format"], "7")
        self.assertEqual(meta["source.sha256"], sha256(source.replace("\r\n", "\n").encode("utf-8")).hexdigest())
        self.assertFalse(any(n.domain or n.op_type in ("Loop", "If", "Scan") for n in model.graph.node))
        inferred = onnx.shape_inference.infer_shapes(model)
        shapes = [
            tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
            for v in inferred.graph.value_info
        ]
        self.assertIn((1, 192), shapes)
        self.assertIn((108, 1), shapes)
        self.assertLess(shapes.count((108, 192)), len(shapes) // 2)

        for phase, seed in ((0, 0), (1, 42), (64, 73), (255, 0), (255, 255)):
            with self.subTest(phase=phase, seed=seed):
                ref = _ort_run(lab4_raw, [phase, seed])
                got_st = safe_prog.run([phase, seed])
                got_ox = onnx_prog.run([phase, seed])
                np.testing.assert_array_equal(got_st, ref)
                np.testing.assert_array_equal(got_ox, ref)

        # Wszystkie 256 faz dla ziarna 41 (ONNX) oraz 16 wybranych faz dla SafeTensors.
        lab4_sess = ort.InferenceSession(lab4_raw, providers=["CPUExecutionProvider"])
        for phase in range(256):
            (ref,) = lab4_sess.run(["output"], {"input": np.array([phase, 41], dtype=np.uint8)})
            got_ox = onnx_prog.run([phase, 41])
            np.testing.assert_array_equal(got_ox, ref)
            if phase % 16 == 0 or phase == 255:
                np.testing.assert_array_equal(safe_prog.run([phase, 41]), ref)

    def test_load_chart_exact_pixels_and_verdicts(self):
        src_path = EXAMPLES / "load_chart.aim"
        self.assertTrue(raster_source(src_path))
        source = src_path.read_text(encoding="utf-8")
        safe_bytes, onnx_bytes = compile_raster(source)
        safe_prog = RasterProgram(safe_bytes, ".safetensors")
        onnx_prog = RasterProgram(onnx_bytes, ".onnx")

        for params in (
            (0, 0, 0, 0),
            (120, 160, 140, 1),
            (255, 255, 100, 2),
            (200, 180, 255, 1),
            (60, 200, 60, 0),
        ):
            with self.subTest(params=params):
                expected = _reference_load_chart(*params)
                np.testing.assert_array_equal(safe_prog.run(params), expected)
                np.testing.assert_array_equal(onnx_prog.run(params), expected)

    def test_arbitrary_sizes_zero_params_and_corners(self):
        # 1. Zero runtime parameters (N=2), non-standard size 16x8
        src_static = """
        raster p: [u8; 2] size 16 8 {
            emit (p[0] + p[1] * 16) % 256
        }
        """
        st, ox = compile_raster(src_static)
        y, x = np.indices((8, 16), dtype=np.uint8)
        expected = ((x.astype(np.int32) + y.astype(np.int32) * 16) % 256).astype(np.uint8)
        np.testing.assert_array_equal(RasterProgram(st, ".safetensors").run(b""), expected)
        np.testing.assert_array_equal(RasterProgram(ox, ".onnx").run(b""), expected)

        # 2. Size 1x1 with 1 runtime param
        src_tiny = """
        raster p: [u8; 3] size 1 1 {
            emit p[2]
        }
        """
        st1, ox1 = compile_raster(src_tiny)
        for v in (0, 127, 255):
            want = np.array([[v]], dtype=np.uint8)
            np.testing.assert_array_equal(RasterProgram(st1, ".safetensors").run([v]), want)
            np.testing.assert_array_equal(RasterProgram(ox1, ".onnx").run([v]), want)

        # 3. Larger than 255 width (320x180)
        src_wide = """
        raster p: [u8; 2] size 320 180 {
            let edge = 0
            if p[0] == 319 { edge = 100 }
            if p[1] == 179 { edge = edge + 155 }
            emit edge
        }
        """
        stw, oxw = compile_raster(src_wide)
        got_st = RasterProgram(stw, ".safetensors").run(b"")
        got_ox = RasterProgram(oxw, ".onnx").run(b"")
        np.testing.assert_array_equal(got_st, got_ox)
        self.assertEqual(int(got_st[0, 0]), 0)
        self.assertEqual(int(got_st[0, 319]), 100)
        self.assertEqual(int(got_st[179, 0]), 155)
        self.assertEqual(int(got_st[179, 319]), 255)

    def test_independent_ifs_and_lab4_palette_regression(self):
        # #421.7c: dwa niezależne warunki if (w records/raster.py i w examples/lab4/raster.py)
        src_new = """
        raster p: [u8; 4] size 16 12 {
            let v = 10
            if p[0] > 7 { v = v + 20 }
            if p[1] > 5 { v = v + 7 }
            emit v
        }
        """
        st, ox = compile_raster(src_new)
        y, x = np.indices((12, 16), dtype=np.int32)
        want = (10 + np.where(x > 7, 20, 0) + np.where(y > 5, 7, 0)).astype(np.uint8)
        np.testing.assert_array_equal(RasterProgram(st, ".safetensors").run([0, 0]), want)
        np.testing.assert_array_equal(RasterProgram(ox, ".onnx").run([0, 0]), want)

        # Bezpośrednia regresja dla examples/lab4/raster.py: usunięcie warunku p[1] == q[1] w palette psuje wynik.
        lab4_src = (
            'frame p:[u8;4] output 2 { '
            'if p[0] > 95 { print "3" } else { print "1" } '
            'if p[1] > 53 { print "7" } else { print "2" } '
            '}'
        )
        lab4_raw = lab4_raster.compile_raster(lab4_src)
        yl, xl = np.indices((108, 192), dtype=np.int32)
        want_lab4 = (np.where(xl > 95, 30, 10) + np.where(yl > 53, 7, 2)).astype(np.uint8)
        np.testing.assert_array_equal(_ort_run(lab4_raw, [0, 0]), want_lab4)

    def test_deep_let_chain_no_recursion_error(self):
        # #421.7d: łańcuch 500 zależnych let nie może kończyć się RecursionError.
        lines = ["raster p: [u8; 2] size 8 4 {", "let v0 = p[0]"]
        for i in range(1, 501):
            lines.append(f"let v{i} = v{i - 1} + 1")
        lines.append("emit v500 % 256")
        lines.append("}")
        src_500 = "\n".join(lines)
        st, ox = compile_raster(src_500)
        y, x = np.indices((4, 8), dtype=np.int32)
        want = ((x + 500) % 256).astype(np.uint8)
        np.testing.assert_array_equal(RasterProgram(st, ".safetensors").run(b""), want)
        np.testing.assert_array_equal(RasterProgram(ox, ".onnx").run(b""), want)

        # Łańcuch przekraczający MAX_OPS musi dać czytelny błąd (nie RecursionError).
        big_lines = ["raster p: [u8; 2] size 4 4 {", "let v0 = p[0]"]
        for i in range(1, 4200):
            big_lines.append(f"let v{i} = v{i - 1} + 1")
        big_lines.append("emit v4199 % 256")
        big_lines.append("}")
        with self.assertRaises(ValueError):
            compile_raster("\n".join(big_lines))

        # Głęboko zagnieżdżone if również bez RecursionError.
        nested = "raster p: [u8; 2] size 4 4 { " + "if p[0] > 0 { " * 55 + "emit 1" + " } else { emit 0 }" * 55 + " }"
        with self.assertRaises(ValueError):
            compile_raster(nested)

    def test_reject_invalid_sources_and_possible_div_zero(self):
        bad_sources = [
            "raster p: [u8; 1] size 4 4 { emit 0 }",
            "raster p: [u8; 4] size 0 4 { emit 0 }",
            f"raster p: [u8; 2] size 512 512 {{ emit 0 }}",  # 262144 OK — checked below
            "raster p: [u8; 4] size 4 4 { let a = 1 }",
            "raster p: [u8; 4] size 4 4 { if p[0] > 1 { emit 1 } }",
            "raster p: [u8; 4] size 4 4 { emit 1 emit 2 }",
            "raster p: [u8; 4] size 4 4 { emit 256 }",
            "raster p: [u8; 4] size 4 4 { emit -1 }",
            "raster p: [u8; 4] size 4 4 { let t = 5 / p[2] emit 1 }",
            "raster p: [u8; 4] size 4 4 { if false { let t = 5 % 0 } emit 1 }",
            "raster p: [u8; 4] size 4 4 { let t = (p[0] - 1) % 4 emit 1 }",
            "raster p: [u8; 4] size 4 4 { emit p[4] }",
            "raster p: [u8; 4] size 4 4 { print 1 emit 0 }",
        ]
        # Usuń prawidłowy 512x512 (równy MAX_PIXELS) i dodaj przekroczenie limitu 513x512.
        bad_sources[2] = "raster p: [u8; 2] size 513 512 { emit 0 }"
        self.assertEqual(MAX_PIXELS, 262_144)
        for src in bad_sources:
            with self.subTest(src=src), self.assertRaises(ValueError):
                check_raster(src)

        # Przypisanie poza zadeklarowanym typem i martwy kod po emit.
        for src in (
            "raster p: [u8; 2] size 4 4 { let c: u8 = 0; c = 300; emit c }",
            "raster p: [u8; 2] size 4 4 { emit 1; let x = 2 }",
            "raster p: [u8; 2] size 4 4 { if p[0] > 0 { emit 1 } else { emit 2 } let y = 3 }",
        ):
            with self.subTest(src=src), self.assertRaises(ValueError):
                check_raster(src)

        # Poprawność abs(...) w obu formatach.
        abs_src = "raster p: [u8; 2] size 20 2 { emit abs(p[0] - 10) }"
        st_abs, ox_abs = compile_raster(abs_src)
        y, x = np.indices((2, 20), dtype=np.int32)
        want_abs = np.abs(x - 10).astype(np.uint8)
        np.testing.assert_array_equal(RasterProgram(st_abs, ".safetensors").run(b""), want_abs)
        np.testing.assert_array_equal(RasterProgram(ox_abs, ".onnx").run(b""), want_abs)

        # Przekroczenie limitu pamięci przed alokacją.
        with patch("aim_lang.records.raster.MAX_MEMORY_BYTES", 4096):
            with self.assertRaisesRegex(ValueError, "pamięci"):
                compile_raster("raster p: [u8; 2] size 64 64 { emit p[0] % 256 }")

    def test_tampered_artifacts_and_bad_runtime_inputs(self):
        st, ox = compile_raster("raster p: [u8; 4] size 4 4 { emit p[2] }")
        # Złe dane wejściowe w czasie wykonania
        for prog in (RasterProgram(st, ".safetensors"), RasterProgram(ox, ".onnx")):
            with self.assertRaises(ValueError):
                prog.run([1])
            with self.assertRaises(ValueError):
                prog.run([1, 2, 3])
            with self.assertRaises(ValueError):
                prog.run([256, 0])
            with self.assertRaises(ValueError):
                prog.run(np.array([1, 2], dtype=np.int32))

        # Zmodyfikowane metadane SafeTensors
        tensors = load(st)
        bad_meta = save(tensors, metadata={"aim.kind": "frames", "aim.format": "4"})
        with self.assertRaises(ValueError):
            RasterProgram(bad_meta, ".safetensors")

        # Nadmiarowy tensor SafeTensors
        extra = dict(tensors)
        extra["evil"] = np.array([1], dtype=np.int64)
        bad_extra = save(
            extra,
            metadata={
                "aim.kind": "raster",
                "aim.format": "7",
                "aim.raster": '{"width":4,"height":4,"fields":4,"params":2,"ops":1}',
            },
        )
        with self.assertRaises(ValueError):
            RasterProgram(bad_extra, ".safetensors")

        # Uszkodzony JSON w raster.plan
        bad_plan = dict(tensors)
        bad_plan[RASTER_PLAN] = np.frombuffer(b"{not-json", dtype=np.uint8)
        bad_plan_raw = save(
            bad_plan,
            metadata={
                "aim.kind": "raster",
                "aim.format": "7",
                "aim.raster": '{"width":4,"height":4,"fields":4,"params":2,"ops":1}',
            },
        )
        with self.assertRaises(ValueError):
            RasterProgram(bad_plan_raw, ".safetensors")

        # Zmodyfikowany plik ONNX: złe metadane aim.kind i zmieniony kształt wyjścia.
        model_bad_kind = onnx.load_model_from_string(ox)
        for prop in model_bad_kind.metadata_props:
            if prop.key == "aim.kind":
                prop.value = "frames"
        with self.assertRaises(ValueError):
            RasterProgram(model_bad_kind.SerializeToString(), ".onnx")

        model_bad_shape = onnx.load_model_from_string(ox)
        model_bad_shape.graph.output[0].type.tensor_type.shape.dim[0].dim_value = 5
        with self.assertRaises(ValueError):
            RasterProgram(model_bad_shape.SerializeToString(), ".onnx")

    def test_standalone_execution_without_source(self):
        source = (EXAMPLES / "load_chart.aim").read_text(encoding="utf-8")
        st, ox = compile_raster(source)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            st_path = work / "chart.safetensors"
            ox_path = work / "chart.onnx"
            st_path.write_bytes(st)
            ox_path.write_bytes(ox)
            got_st = RasterProgram.open(st_path).run([100, 150, 120, 2])
            got_ox = RasterProgram.open(ox_path).run([100, 150, 120, 2])
            got_raw = _ort_run(ox_path.read_bytes(), [100, 150, 120, 2])
            np.testing.assert_array_equal(got_st, got_ox)
            np.testing.assert_array_equal(got_ox, got_raw)


if __name__ == "__main__":
    unittest.main()
