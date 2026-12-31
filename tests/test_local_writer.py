import json
from pathlib import Path
import tempfile
import unittest

from aim_lang.generation.program import parse_generation
from aim_lang.generation.lab import replay, run_adapter


ROOT = Path(__file__).resolve().parents[1] / "examples/generation"
ROW = [48, 48, 51, 49, 50, 52, 240, 0, 9]


class LocalWriterTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.log = Path(d.name) / "my drafts.json"
        self.adapter = Path(d.name) / "adapter.py"
        self.g, _ = parse_generation((ROOT / "notice.aim").read_text("utf8"))
        self.model = ROOT / "notice.onnx"

    def check(self, script, timeout=20000, attempts=2):
        result = run_adapter(self.g, self.model, ROW, script, self.log, attempts=attempts, timeout_ms=timeout)
        log = json.loads(self.log.read_text("utf8"))
        self.assertEqual(result, replay(self.g, self.model, ROW, log, attempts=attempts, timeout_ms=timeout))
        return result

    def test_real_model_then_replay_and_no_overwrite(self):
        result = self.check(ROOT / "adapter.py")
        self.assertEqual(result["decision"], "ACCEPTED")
        self.assertIn("240 min.", result["text"])
        with self.assertRaises(ValueError):
            self.check(ROOT / "adapter.py")

    def test_wrong_unit_and_real_deadline(self):
        self.adapter.write_text("print('\"240 h\"')", "utf8")
        result = self.check(self.adapter)
        self.assertEqual(result["steps"], ["GRAMMAR", "GRAMMAR"])
        self.assertEqual(result["text"], "")
        self.log = self.log.with_name("slow.json")
        self.adapter.write_text("import time; time.sleep(10)", "utf8")
        self.assertEqual(self.check(self.adapter, timeout=40)["decision"], "TIMEOUT")

    def test_bad_output(self):
        self.adapter.write_text("print('123')", "utf8")
        with self.assertRaisesRegex(ValueError, "napis"):
            self.check(self.adapter)
        self.assertFalse(self.log.exists())
