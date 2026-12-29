"""Interrupt-safe publication of range data and JSON reports."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.qwen4 import atomic


class Publication(unittest.TestCase):
    def test_complete_report_is_preserved(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            atomic.write_report(out, {"tekst": "świat"})
            with self.assertRaises(FileExistsError):
                atomic.write_report(out, {"tekst": "nie"})
            self.assertEqual(json.loads(out.read_bytes()), {"tekst": "świat"})
            self.assertEqual(list(out.parent.iterdir()), [out])

    def test_interruption_leaves_no_partial_file_and_allows_retry(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "part"
            method = ("pathlib.Path.rename" if atomic.os.name == "nt" else "os.link")
            with patch(method, side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                atomic.publish(out, b"interrupted")
            self.assertFalse(list(out.parent.iterdir()))
            atomic.publish(out, b"retry")
            self.assertEqual(out.read_bytes(), b"retry")

    def test_json_error_does_not_claim_output_path(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            with self.assertRaises(ValueError):
                atomic.write_report(out, {"time": float("nan")})
            self.assertFalse(list(out.parent.iterdir()))
