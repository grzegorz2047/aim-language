from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aim_lang.core.training import fit


class TrainingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.train = Path(temp.name) / "train.csv"
        self.valid = Path(temp.name) / "valid.csv"

    def fit(self, sizes=(1, 2), *, epochs=200, seed=42, validation=None):
        return fit(self.train, sizes, epochs=epochs, learning_rate=0.2,
                   seed=seed, validation=validation)

    def test_linear_classifier_and_held_out_scores(self):
        self.train.write_text(
            '\n"jasność", label\n0,0\n20,0\n230,1\n"255",1\n',
            encoding="utf-8-sig",
        )
        self.valid.write_text("jasność,label\n10,0\n240,1\n250,0\n", encoding="utf-8")
        result = self.fit(validation=self.valid)
        self.assertEqual((result.rows, result.correct), (4, 4))
        self.assertEqual((result.validation_rows, result.validation_correct), (3, 2))
        (w, bias), = result.layers
        self.assertEqual(w.shape, (2, 1))
        self.assertEqual(bias.shape, (2,))
        loss = 0.0
        for value, label in [(0, 0), (20, 0), (230, 1), (255, 1)]:
            logits = (w @ np.array([value], np.float32) + bias).astype(np.float64)
            self.assertEqual(logits.argmax(), label)
            loss += np.logaddexp.reduce(logits) - logits[label]
        self.assertAlmostEqual(result.loss, loss / 4, places=12)

    def test_hidden_layers_learn_xor_and_repeat_for_same_seed(self):
        self.train.write_text("0,0,0\n0,1,1\n1,0,1\n1,1,0\n", encoding="utf-8")
        sizes = (2, 8, 8, 2)
        result = self.fit(sizes)
        self.assertEqual(result.correct, 4)
        self.assertLess(result.loss, 0.02)
        self.assertLess(result.loss, self.fit(sizes, epochs=1).loss)
        self.assertEqual((result.validation_rows, result.validation_correct), (0, 0))
        self.valid.write_text("255,255,1\n", encoding="utf-8")
        again = self.fit(sizes, validation=self.valid)
        self.assertEqual(again.validation_rows, 1)
        self.assertEqual(again.loss, result.loss)
        for i, (w, bias) in enumerate(result.layers):
            self.assertEqual(w.shape, (sizes[i + 1], sizes[i]))
            self.assertEqual(bias.shape, (sizes[i + 1],))
            for value, repeated in zip((w, bias), again.layers[i]):
                self.assertEqual(value.dtype, np.float32)
                self.assertTrue(value.flags.c_contiguous)
                self.assertTrue(np.isfinite(value).all())
                np.testing.assert_array_equal(value, repeated)
        self.assertFalse(np.array_equal(result.layers[0][0], self.fit(sizes, seed=7).layers[0][0]))

    def test_constant_feature_and_three_classes(self):
        self.train.write_text("255,255,0,0\n255,0,255,1\n255,0,0,2\n", encoding="utf-8")
        self.valid.write_text("255,220,10,0\n255,5,222,1\n255,10,10,2\n", encoding="utf-8")
        result = self.fit((3, 3), validation=self.valid)
        self.assertEqual(result.correct, 3)
        self.assertEqual(result.validation_correct, 3)

    def test_chunking_still_uses_one_update_per_epoch(self):
        # Bloki zawierają różne klasy. Aktualizacja po każdym zmieniłaby wagi.
        self.train.write_text("0,0\n255,1\n", encoding="utf-8")
        single = self.fit(epochs=1)
        self.train.write_text("0,0\n" * 1025 + "255,1\n" * 1025, encoding="utf-8")
        repeated = self.fit(epochs=1)
        self.assertEqual(repeated.rows, 2050)
        for small, large in zip(single.layers[0], repeated.layers[0]):
            np.testing.assert_allclose(large, small, atol=1e-7)

    def test_csv_errors_include_path_and_row(self):
        for row in (b"0", b"0,1,0", b"0,", b",0", b"-1,1", b"256,1", b"1.0,1",
                    b"+1,0", b"0,2", b"0,-1", b"1,nan", b'1,"0', b"1,\xff"):
            self.train.write_bytes(b"x,label\n0,0\n" + row + b"\n")
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, r"train\.csv, wiersz 3"):
                self.fit()
        with patch("aim_lang.core.training.MAX_ROWS", 2):
            self.train.write_text("0,0\n255,1\n100,1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "wiersz 3"):
                self.fit()

    def test_empty_incomplete_and_duplicate_headers(self):
        for data in ("", "\n\n", "x,label\n", "1,0\n2,0\n", "label,label\n1,0\n2,1\n",
                     ",label\n1,0\n2,1\n", "x,class\n1,0\n2,1\n"):
            self.train.write_text(data, encoding="utf-8")
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, r"train\.csv"):
                self.fit()

    def test_validation_requires_separate_file_and_matching_columns(self):
        self.train.write_text("x,y,label\n0,1,0\n1,0,1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "różnych plików"):
            self.fit((2, 2), validation=self.train)
        for data in ("", "1,0,1\n", "y,x,label\n1,0,1\n", "x,y,label\n1,0,2\n"):
            self.valid.write_text(data, encoding="utf-8")
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, r"valid\.csv"):
                self.fit((2, 2), validation=self.valid)
