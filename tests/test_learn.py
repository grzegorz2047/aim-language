"""Semantyka instrukcji learn od źródła po wykonanie bez AIM."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnxruntime as ort

from aim_lang.core.compiler import CompileError, Program, compile_program, compile_source
from aim_lang.core.profiling import inspect_file
from aim_lang.core.runtime import infer, infer_onnx
from aim_lang.core.sparse import output_pair
from aim_lang.core.streaming import Stream


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "adaptive"
SOURCE = (EXAMPLE / "calibrate.aim").read_text("utf-8")
MODEL = SOURCE.split("let value")[0]
SAMPLE = bytes([100, 255, 100, 1, 100, 255])
ANSWER = b"0\n1\n"


class LearnTests(unittest.TestCase):
    def test_instruction_and_formats(self):
        for layout in ("dense", "sparse"):
            for optimize in (False, True):
                w = compile_source(SOURCE, base_dir=EXAMPLE, layout=layout, optimize=optimize)
                initial = {k: v.copy() for k, v in w.items()}
                self.assertEqual(infer(w, SAMPLE), ANSWER)
                self.assertEqual(infer(w, SAMPLE[:2]), b"0\n")
                for k, v in w.items():
                    np.testing.assert_array_equal(initial[k], v)
                _, graph = output_pair(w)
                self.assertEqual(infer_onnx(graph, SAMPLE), ANSWER)
                with self.assertRaisesRegex(ValueError, "Etykieta"):
                    infer_onnx(graph, b"\x64\xff\x64\x02")
                with self.assertRaisesRegex(ValueError, "Etykieta"):
                    infer(w, b"\x64\xff\x64\x02")

    def test_every_cut_and_reopen(self):
        w = compile_source(SOURCE, base_dir=EXAMPLE, optimize=True)
        pair = output_pair(w, "auto", stream=True)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            for ext, raw in zip(("safetensors", "onnx"), pair, strict=True):
                model = path / ("sensor." + ext)
                model.write_bytes(raw)
                info = inspect_file(model)
                self.assertEqual(info["format_version"], "3")
                self.assertEqual(info["policies"], {"sensor": "adaptive"})
                self.assertEqual(info["control_state"], w["h0"].size)
                self.assertEqual(info["learning_state"], 4)
                self.assertEqual(info["state"], w["h0"].size + 4)
                saved = path / "state.safetensors"
                for i in range(len(SAMPLE) + 1):
                    s = Stream.open(model)
                    left = s.feed(SAMPLE[:i])
                    s.save_state(saved)
                    other = Stream.open(model)
                    other.load_state(saved)
                    self.assertEqual(left + other.feed(SAMPLE[i:], final=True), ANSWER)
                    self.assertEqual(Stream.open(model).feed(SAMPLE[:2]), b"0\n")
                    other.reset()
                    self.assertEqual(other.feed(SAMPLE[:2]), b"0\n")

    def test_dynamic_label_rolls_back_raw_onnx(self):
        w = compile_source(SOURCE, base_dir=EXAMPLE)
        graph = output_pair(w, stream=True)[1]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(graph, opts, providers=["CPUExecutionProvider"])

        def feed(data, state):
            return sess.run(None, {"input": np.array(data, np.uint8), "state": state,
                                   "final": np.array(False)})
        state = feed([], np.empty(0, np.float32))[2]
        out, status, after, halted = feed([100, 1, 100, 255, 100, 2], state)
        self.assertEqual((out.size, status.item(), halted.item()), (0, 4, True))
        np.testing.assert_array_equal(state, after)
        self.assertEqual(feed([100, 255], after)[0].tobytes(), b"0\n")

    def test_compile_errors_before_training(self):
        cases = [
            (MODEL.replace("adaptive ", "") + "learn sensor(1) = 1", "adaptive"),
            (MODEL + "learn sensor(1) = 2", "Etykieta"),
            (MODEL + "learn sensor(1) = 256", "Etykieta"),
            (MODEL + "learn sensor() = 0", "argumentu"),
            (MODEL + "learn missing(1) = 0", "adaptive"),
            (MODEL + "learn sensor(1) = true", "true|liczb"),
        ]
        for source, msg in cases:
            with self.subTest(source=source):
                p = Program(source, EXAMPLE)
                with self.assertRaisesRegex(CompileError, msg):
                    compile_program(p, check_only=True)
                self.assertFalse(p.trained)

    def test_import_vector_and_contextual_identifiers(self):
        self.assertEqual(infer(compile_source("let learn=2 let adaptive=1 print learn+adaptive")), b"3")
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"cal.aim").write_text(MODEL, "utf-8")
            (d/"factory.csv").write_bytes((EXAMPLE/"factory.csv").read_bytes())
            source = ('import "cal.aim" let x: [u8; 1] = [100] '
                      'print sensor(x) learn sensor(x) = 1 print sensor(x)')
            self.assertEqual(infer(compile_source(source, base_dir=d)), b"01")
