"""Sprawdzenie obu formatów po optymalizacji i odłączeniu programu od źródeł."""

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
from aim_lang.core.models import load_model
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.runtime import infer


CLI = Path(__file__).resolve().parents[1] / "aim.py"
FORMATS = (".safetensors", ".onnx")


def session(blob):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(blob, options, providers=["CPUExecutionProvider"])


class OptimizedArtifactTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "examples" / "app.aim"
        self.source.parent.mkdir()

    def cli(self, *args, data=b""):
        return subprocess.run(
            [sys.executable, "-B", CLI, *args], cwd=self.root, input=data,
            capture_output=True, check=True, timeout=30
        )

    def test_build_preserves_originals_and_standalone_trace(self):
        self.source.write_text("""
            for b in input { print b print "=" print b + 1 print "," }
        """, encoding="utf-8")
        self.cli("build", "examples/app.aim")
        originals = {ext: self.source.with_suffix(ext).read_bytes() for ext in FORMATS}
        data = bytes([0, 9, 127, 128, 255])
        expected = b"".join(bytes([v]) + f"={v + 1},".encode() for v in data)
        regular = self.cli("run", "examples/app.safetensors", "--stdin", "--trace", data=data)
        self.assertEqual(regular.stdout, expected)
        self.assertIn(b"STOP", regular.stderr)

        self.cli("build", "--optimize", "examples/app.aim")
        self.source.unlink()
        for ext, original in originals.items():
            path = self.source.with_suffix(ext)
            self.assertEqual(path.read_bytes(), original)
            path.unlink()
            packed = self.source.with_suffix(".opt" + ext)
            self.assertLess(packed.stat().st_size, len(original))

        # Uruchamiaj każdy plik osobno, bez źródła i bez drugiego formatu.
        onnx_path = self.source.with_suffix(".opt.onnx")
        graph = onnx_path.read_bytes()
        onnx_path.unlink()
        packed_path = self.source.with_suffix(".opt.safetensors")
        packed_weights = load(packed_path.read_bytes())
        for name in ("W", "b", "V"):
            self.assertEqual(packed_weights[name].dtype, np.int8)
        result = self.cli("run", packed_path, "--stdin", "--trace", data=data)
        self.assertEqual((result.stdout, result.stderr), (expected, regular.stderr))
        packed_path.unlink()
        onnx_path.write_bytes(graph)
        self.assertEqual(self.cli("run", onnx_path, "--stdin", data=data).stdout, expected)
        output, = session(graph).run(None, {"input": np.frombuffer(data, np.uint8)})
        self.assertEqual(output.tobytes(), expected)

        model = onnx.load_model_from_string(graph)
        integers = {t.name for t in model.graph.initializer if t.data_type == onnx.TensorProto.INT8}
        casts = {node.input[0] for node in model.graph.node if node.op_type == "Cast"
                 and any(a.name == "to" and a.i == onnx.TensorProto.FLOAT for a in node.attribute)}
        self.assertEqual(len(integers & casts), 3)

    def test_short_flag_keeps_classifier_names_and_programs_independent(self):
        data = self.source.parent / "data.csv"
        data.write_text("x,label\n0,0\n16,0\n239,1\n255,1\n", encoding="utf-8")
        self.source.write_text("""
            model gate { input 1 hidden 8 relu output 2 }
            train gate from "data.csv" { epochs 100 learning_rate 0.2 seed 42 }
            for b in input { print gate(b) }
        """, encoding="utf-8")
        for ext in FORMATS:
            self.source.with_suffix(ext).write_bytes(b"old program")
        self.cli("build", "-O", "examples/app.aim")
        self.source.unlink()
        data.unlink()
        for ext in FORMATS:
            self.assertEqual(self.source.with_suffix(ext).read_bytes(), b"old program")
            classifier = self.source.with_suffix(".gate" + ext)
            self.assertEqual(load_model(classifier)[0][0].shape, (8, 1))
            classifier.unlink()
        for ext in FORMATS:
            result = self.cli("run", self.source.with_suffix(".opt" + ext),
                              "--bytes", "8", "255", "0", "244")
            self.assertEqual(result.stdout, b"0101")

    def test_checked_program_preserves_status_and_discards_partial_output(self):
        source = """
            let a: [u8; 2] = [255, 7]
            print ">"
            for b in input {
                while b == 255 limit 256 {}
                print a[b]
            }
        """
        packed = load(save(compile_source(source, optimize=True)))
        self.assertEqual(packed["W"].dtype, np.int16)
        self.assertEqual(packed["steps_per_token"].dtype, np.int64)
        model = session(export_onnx(packed))
        for data, expected, code in [(b"", b">", 0), (b"\x00\x01", b">2557", 0),
                                     (b"\x01\x02", b"", 1), (b"\x00\xff", b"", 2)]:
            with self.subTest(data=data):
                result, status = model.run(None, {"input": np.frombuffer(data, np.uint8)})
                self.assertEqual((result.tobytes(), status.item()), (expected, code))
                if code:
                    with self.assertRaisesRegex(ValueError, "indeks" if code == 1 else "while"):
                        infer(packed, data)
                else:
                    self.assertEqual(infer(packed, data), expected)

    def test_hybrid_confidence_matches_unoptimized_program(self):
        examples = CLI.parent / "examples"
        source = (examples / "hybrid.aim").read_text(encoding="utf-8")
        regular = compile_source(source, base_dir=examples)
        packed = load(save(compile_source(source, base_dir=examples, optimize=True)))
        model = session(export_onnx(packed))
        data = bytes([78, 109, 12, 25, 30, 105, 240, 211, 45])
        expected = "nie wiem 79%\nczarny 80%\nżółty 97%\n".encode()
        self.assertEqual(infer(regular, data), expected)
        self.assertEqual(infer(packed, data), expected)
        result, status = model.run(None, {"input": np.frombuffer(data, np.uint8)})
        self.assertEqual((result.tobytes(), status.item()), (expected, 0))
