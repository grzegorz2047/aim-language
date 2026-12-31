"""Testy narzędzia tools/text9_web.py i tools/text9_web.mjs (etap 8.4)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from aim_lang.text.editor import Editor
from tools import text9_web


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "examples" / "text9" / "model"
VENDOR_ORT = ROOT / "site" / "node_modules" / "onnxruntime-web" / "dist" / "ort.wasm.min.mjs"


def _browser_available() -> bool:
    return shutil.which("node") is not None and VENDOR_ORT.is_file()


class Text9WebTests(unittest.TestCase):
    def test_default_batches_and_python_parity(self) -> None:
        ed_st = Editor(MODEL_DIR, backend="safetensors")
        ed_ox = Editor(MODEL_DIR, backend="onnx")
        batches = text9_web.default_batches(ed_st)
        self.assertEqual([b["name"] for b in batches], [
            "single_record",
            "context_pairs_batch",
            "boundary_and_invalid_batch",
        ])
        self.assertEqual(batches[0]["matrix"].shape, (1, 12))
        self.assertGreater(batches[1]["matrix"].shape[0], 1)
        self.assertEqual(batches[2]["matrix"].shape, (6, 12))

        verified = text9_web.verify_python_parity(ed_st, ed_ox, batches)
        self.assertEqual(len(verified), 3)
        # Trzy ostatnie wiersze w boundary_and_invalid_batch są niepoprawne (status=1).
        boundary_decoded = verified[2]["decoded"]
        self.assertEqual([r["status"] for r in boundary_decoded], [0, 0, 0, 1, 1, 1])

    def test_skip_browser_and_custom_text_and_cases_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cases_file = Path(tmp) / "cases.json"
            cases_file.write_text(
                json.dumps([{"name": "custom_single", "rows": [[0, 0, 0, 0, 1, -1, -1, -1, -1, -1, -1, -1]]}]),
                encoding="utf-8",
            )
            report = text9_web.run_web_check(
                model_dir=MODEL_DIR,
                texts=["Za domem rosnie sad jabloniowy."],
                cases_json=cases_file,
                skip_browser=True,
            )
            self.assertTrue(report["ok"])
            self.assertTrue(report["python_st_onnx_ok"])
            self.assertFalse(report["web_checked"])
            names = [b["name"] for b in report["batches"]]
            self.assertIn("custom_text_1", names)
            self.assertIn("custom_single", names)

    def test_skip_browser_tamper_fails(self) -> None:
        report = text9_web.run_web_check(
            model_dir=MODEL_DIR,
            skip_browser=True,
            tamper_expected=True,
        )
        self.assertFalse(report["ok"])
        self.assertFalse(report["batches"][0]["ok"])

    def test_rejects_wrong_model_onnx_and_non_onnx_file(self) -> None:
        with self.assertRaises(ValueError):
            text9_web.run_web_check(
                model_dir=MODEL_DIR,
                model_onnx=ROOT / "examples" / "lab7" / "marks.onnx",
                skip_browser=True,
            )
        with self.assertRaises(ValueError):
            text9_web.run_web_check(
                model_dir=MODEL_DIR,
                model_onnx=ROOT / "docs" / "tekst-web.md",
                skip_browser=True,
            )
        # Jawne wskazanie właściwego language.onnx musi przejść także z --skip-browser.
        same = text9_web.run_web_check(
            model_dir=MODEL_DIR,
            model_onnx=MODEL_DIR / "language.onnx",
            skip_browser=True,
        )
        self.assertTrue(same["ok"])

    @unittest.skipUnless(_browser_available(), "Brak Node lub onnxruntime-web w site/node_modules.")
    def test_chromium_ort_web_parity_and_tamper(self) -> None:
        report = text9_web.run_web_check(
            model_dir=MODEL_DIR,
            texts=["Za domem rosnie sad jabloniowy. W tej sprawie orzekl sad okregowy."],
        )
        self.assertTrue(report["ok"], report)
        self.assertTrue(report["web_checked"])
        self.assertEqual(report["output_names"], ["scores", "best", "decision", "status"])
        for batch in report["batches"]:
            self.assertTrue(batch["ok"], batch)
            self.assertEqual(batch["ports_checked"], 4)

        # Negatywny test: uszkodzony skrót portu musi zakończyć się ok=False.
        bad = text9_web.run_web_check(model_dir=MODEL_DIR, tamper_expected=True)
        self.assertFalse(bad["ok"])
        self.assertFalse(bad["batches"][0]["ok"])
        self.assertIn("mismatches", bad["batches"][0])


if __name__ == "__main__":
    unittest.main()
