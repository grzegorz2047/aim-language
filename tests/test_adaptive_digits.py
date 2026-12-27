"""Niewielkie testy miernika bez danych UCI i bez dostępu do sieci."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnxruntime as ort

from tests import verify_adaptive_digits as bench


def field(index):
    return bytes(16 if pos == index else 0 for pos in range(64))


class AdaptiveDigitTests(unittest.TestCase):
    def test_separate_training_corrections_and_hidden_labels(self):
        first = field(1) + b"\x01"
        last = field(2) + b"\x02"
        test = [field(3) + b"\x03"] + [field(4) + b"\x04"] * 9 + [field(5) + b"\x05"]
        train = [first] + [last] * bench.CORRECTIONS
        base, corrections, queries, labels = bench.split(train, test)
        self.assertEqual(base, [first])
        self.assertEqual(corrections, (field(3) + b"\x02") * bench.CORRECTIONS)
        self.assertEqual(queries, field(4) + b"\xff" + field(6) + b"\xff")
        self.assertEqual(labels, [3, 5])
        # Zmiana etykiet testowych nie może wpłynąć na żadne z wejść ONNX.
        modified = [r[:-1] + b"\x09" for r in test]
        self.assertEqual(bench.split(train, modified)[:3], (base, corrections, queries))
        self.assertEqual(bench.shift(field(7)), bytes(64))
        self.assertEqual(bench.shift(field(8)), field(9))
        with self.assertRaisesRegex(ValueError, "To samo pole"):
            bench.split(train, [last])

    def test_regressions_and_different_wrong_answers(self):
        report = bench.compare([1, 2, 3, 4], [1, 2, 0, 0], [1, 0, 3, 1])
        self.assertEqual(report, {"tested": 4, "correct_before": 2, "correct_after": 2,
                                  "fixed": 1, "regressed": 1})
        with self.assertRaises(ValueError):
            bench.compare([1], [], [1])

    def test_bad_labels_or_values_stop_before_build(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "train.csv"
            for row in (field(2) + b"\xff", bytes([17]) + bytes(64), bytes(64)):
                with path.open("w", encoding="utf-8", newline="") as stream:
                    csv.writer(stream).writerows([bench.HEADER, row])
                with self.assertRaisesRegex(ValueError, "wiersz 2"):
                    bench.read_rows(path, 1)


class AdaptiveGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = [field(label) + bytes([label]) for label in range(10)]
        with tempfile.TemporaryDirectory() as work:
            cls.blob = bench.build(Path(work), base, bench.ROOT / "aim.py")

    def test_correction_in_standalone_graph_and_reset(self):
        query = field(0) + b"\xff"
        correction = field(0) + b"\x01"
        self.assertEqual(bench.run(self.blob, b"", query), [0])
        self.assertEqual(bench.run(self.blob, correction * 3, query, chunk=37), [1])
        self.assertEqual(bench.run(self.blob, b"", query), [0])

    def test_known_bad_or_partial_frame_and_forbidden_label(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(self.blob, options, providers=["CPUExecutionProvider"])
        invalid = bytes([17]) + bytes(63) + b"\x01"
        for data, result, code in (
                (invalid + field(0) + b"\xff" + field(3), b"INVALID\n0\nINCOMPLETE\n", 0),
                (field(2) + b"\x0a", b"", 4)):
            output, status = session.run(
                ["output", "status"], {"input": np.frombuffer(data, np.uint8),
                                       "state": np.empty(0, np.float32), "final": np.array(True)})
            self.assertEqual((output.tobytes(), status.item()), (result, code))
