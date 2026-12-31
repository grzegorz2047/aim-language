"""Czytnik pól formularza. Wyłącznie własne dane syntetyczne, bez sieci i pobierania."""

from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from safetensors.numpy import load

from aim_lang.core.compiler import compile_source
from aim_lang.core.evaluation import evaluate
from examples.digits import demo, prepare
from aim_lang.core.runtime import infer, infer_onnx
from aim_lang.core.sparse import output_pair


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "digits"


def field(index):
    return bytes(16 if k == index else 0 for k in range(64))


def row(index):
    return ",".join(map(str, (*field(index), index))) + "\n"


class DigitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / "example.zip"

    def test_prepare_preserves_file_order_and_separates_splits(self):
        with ZipFile(self.archive, "w", compression=ZIP_DEFLATED) as z:
            z.writestr("optdigits.tra", row(0) * 3822 + row(1))
            z.writestr("optdigits.tes", row(9) + row(8) * 1796)
            z.writestr("unused.raw", "skip")
        dest = self.root / "project"
        prepare.prepare(self.archive, dest)
        self.assertEqual(sorted(p.name for p in dest.iterdir()), ["reader.aim", "test.csv", "train.csv"])
        self.assertEqual((dest / "reader.aim").read_bytes(), (EXAMPLE / "reader.aim").read_bytes())
        train = (dest / "train.csv").read_text("utf-8").splitlines()
        self.assertEqual(len(train), 3824)
        self.assertTrue(train[0].startswith("r0c0,r0c1,"))
        self.assertTrue(train[0].endswith("r7c7,label"))
        self.assertEqual(train[1], row(0).strip())
        self.assertEqual(train[-1], row(1).strip())
        self.assertEqual(demo.read_fields(dest / "test.csv", 2), (field(9) + field(8), ["9", "8"]))
        with self.assertRaisesRegex(ValueError, "już istnieje"):
            prepare.prepare(self.archive, dest)

    def test_missing_bad_or_partial_data_never_publishes_output(self):
        for bad in (None, row(1), row(2).replace("16", "17"), row(1)[:-2] + "10\n", "a,b,c\n"):
            with self.subTest(bad=bad):
                with ZipFile(self.archive, "w", compression=ZIP_DEFLATED) as z:
                    z.writestr("optdigits.tra", row(0) * 3823)
                    if bad is not None:
                        z.writestr("optdigits.tes", bad)
                with self.assertRaisesRegex(ValueError, "optdigits.tes"):
                    prepare.prepare(self.archive, self.root / "out")
                self.assertFalse((self.root / "out").exists())

    def test_read_fields_checks_header_and_range(self):
        path = self.root / "bad.csv"
        header = ",".join(prepare.HEADER) + "\n"
        for data in ("x,y,label\n0,1,1\n", header + row(0).replace("16", "17"), header):
            path.write_text(data, encoding="utf-8")
            with self.assertRaises(ValueError):
                demo.read_fields(path, 1)
        for count in (0, 33):
            with self.assertRaises(ValueError):
                demo.read_fields(path, count)

    def test_example_trains_with_contract_and_both_formats_handle_frames(self):
        train = self.root / "train.csv"
        header = ",".join(prepare.HEADER) + "\n"
        train.write_text(header + "".join(map(row, range(10))), encoding="utf-8")
        source = (EXAMPLE / "reader.aim").read_text("utf-8")
        weights = compile_source(source, base_dir=self.root, optimize=True, layout="sparse")
        train.unlink()
        safe, graph = output_pair(weights, "sparse")
        onnx = self.root / "reader.opt.onnx"
        onnx.write_bytes(graph)
        test = self.root / "test.csv"
        test.write_text(header + row(5) + row(8), encoding="utf-8")
        report = evaluate(onnx, test, threshold=90, name="digit")
        self.assertEqual(report["features"], list(prepare.HEADER[:-1]))
        self.assertEqual(report["classes"], list(map(str, range(10))))
        self.assertEqual(report["accepted_correct"], 2)
        fields, expected = demo.read_fields(test, 2)
        self.assertEqual(demo.run(onnx, fields), expected)
        # Zły bajt musi odrzucić całą bieżącą ramkę, lecz nie następną.
        payload = field(5) + bytes(63) + b"\x11" + bytes(64) + field(8) + b"\x01"
        expected = b"5\nINVALID\nBLANK\n8\nINCOMPLETE\n"
        self.assertEqual(infer(load(safe), payload), expected)
        self.assertEqual(infer_onnx(graph, payload), expected)
        self.assertEqual(infer(weights, b""), b"")

    def test_low_score_is_distinct_from_blank_or_malformed(self):
        # Kontrolowane logity równe zero dają ocenę 10% bez względu na platformę.
        from aim_lang.core.models import export_classifier

        zeros = ((np.zeros((10, 64), np.float32), np.zeros(10, np.float32)),)
        (self.root / "zero.onnx").write_bytes(export_classifier(zeros)[1])
        source = (EXAMPLE / "reader.aim").read_text("utf-8")
        body = source[source.index("let pixels:"):]
        weights = compile_source('model digit from "zero.onnx"\n' + body,
                                 base_dir=self.root, layout="sparse")
        safe, graph = output_pair(weights, "sparse")
        self.assertEqual(infer(load(safe), field(0)), b"?\n")
        self.assertEqual(infer_onnx(graph, field(0)), b"?\n")
