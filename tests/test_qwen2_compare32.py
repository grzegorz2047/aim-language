"""Synthetic CPU runners and paired statistics. No models or compiler required."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.qwen4 import qwen2_compare32 as bench


_RUNNER = """
import json, struct, sys
from pathlib import Path
model, prompt, threads, steps, logits = sys.argv[1:]
steps = int(steps)
arm = Path(sys.argv[0]).stem
assert Path(model).name == {"ref": "model.gguf", "aim": "model.plan"}[arm]
assert Path(prompt).name == 'prompt' and threads == '3'
mode = Path(prompt).read_text() if arm == 'aim' else ''
print('test log', arm, file=sys.stderr)
if mode == 'error':
    sys.exit(7)
warm = Path(logits).name.startswith('warmup')
first = -0.0 if mode == 'bits' else 0.0
if mode == 'nan':
    first = float('nan')
raw = struct.pack('=fff', first, 1., -1.) * (steps + 1)
Path(logits).write_bytes(raw[:-1] if mode == 'short' else raw)
times = (99, 2.) if arm == 'ref' else (100, 1.)
if warm and arm == 'aim':
    times = (500, 300.)
if mode == 'slow':
    times = (100, 3.)
print(json.dumps(dict(ids=[2 if mode == 'ids' else 1] * (steps + 1), steps=steps,
                      n_prompt=11 if mode == 'count' else 12, vocab=3,
                      load_s=.01, prefill_s=times[0], decode_s=times[1],
                      peak_kib=900 if warm else (200 if arm == 'ref' else 150))))
"""


class Compare32(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "results"
        for arm in bench.ARMS:
            (self.root / (arm + ".py")).write_text(_RUNNER, encoding="utf-8")
        for name in ("model.gguf", "model.plan"):
            (self.root / name).touch()

    def execute(self, mode="", pairs=2, warmup=0, code=0):
        (self.root / "prompt").write_text(mode, encoding="utf-8")
        args = ["--ref", self.root / "ref.py", "--aim", self.root / "aim.py",
                "--gguf", self.root / "model.gguf", "--plan", self.root / "model.plan",
                "--prompt", self.root / "prompt", "--threads", 3, "--steps", 2,
                "--pairs", pairs, "--warmup", warmup, "--out", self.out]
        # Use actual child processes on Windows and POSIX without executable scripts.
        original = subprocess.run

        def child(cmd, **kwargs):
            return original([bench.sys.executable, "-B", *cmd], **kwargs)

        with patch.object(bench.subprocess, "run", child), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            actual = bench.main([str(a) for a in args])
        report = json.loads((self.out / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(actual, code, report)
        return report

    def test_paired_runs_exact_boundary_and_warmup_exclusion(self):
        report = self.execute(warmup=1)
        self.assertEqual(report["decision"], "pass")
        self.assertEqual([r["arm"] for r in report["runs"] if not r["warmup"]],
                         ["ref", "aim", "aim", "ref"])
        self.assertEqual(len(report["runs"]), 6)
        self.assertTrue(report["same_logits"] and report["same_ids"] and report["greedy_ids"])
        self.assertEqual(report["prefill"]["ci95"], [.99, .99])
        self.assertAlmostEqual(report["decode"]["ratio"], 2.)
        self.assertAlmostEqual(report["decode"]["tokens_s"]["ref"], 1.)
        self.assertEqual(report["peak_rss"]["max_kib"], {"ref": 200, "aim": 150})
        self.assertEqual(report["peak_rss"]["max_saved_percent"], 25.)
        for row in report["runs"]:
            self.assertEqual((self.out / row["logits"]).stat().st_size, 36)
            self.assertIn("test log", (self.out / row["stderr"]).read_text())
            self.assertEqual(json.loads((self.out / row["stdout"]).read_text()), row["metrics"])
        self.assertEqual(self.execute(code=2), report)  # Existing output is untouched.

    def test_logit_signed_zero_and_ids_are_separate_failures(self):
        for mode in ("bits", "ids"):
            with self.subTest(mode=mode):
                self.out = self.root / mode
                report = self.execute(mode, code=1)
                self.assertEqual(report["decision"], "fail")
                self.assertEqual(report["same_ids"], mode != "ids")
                self.assertEqual(report["greedy_ids"], mode != "ids")
                self.assertEqual(report["same_logits"], mode != "bits")

    def test_incomplete_or_invalid_observations_keep_logs(self):
        for mode in ("short", "nan", "count", "error"):
            with self.subTest(mode=mode):
                self.out = self.root / mode
                report = self.execute(mode, code=2)
                self.assertEqual(report["decision"], "error")
                self.assertTrue(report["error"])
                self.assertEqual(len(report["runs"]), 2)
                last = report["runs"][-1]
                self.assertIn("test log aim", (self.out / last["stderr"]).read_text())
                if mode == "error":
                    self.assertEqual(last["returncode"], 7)

    def test_slower_decode_is_not_compensated_by_prefill(self):
        report = self.execute("slow", code=1)
        self.assertEqual(report["prefill"]["decision"], "pass")
        self.assertEqual(report["decode"]["decision"], "fail")
        self.assertEqual(report["decision"], "fail")

    def test_one_pair_has_no_interval(self):
        report = self.execute(pairs=1, code=1)
        self.assertIsNone(report["decode"]["ci95"])
        self.assertEqual(report["decision"], "inconclusive")

    def test_paired_geometric_interval(self):
        for df, critical in [(1, 12.706204736), (2, 4.302652730), (9, 2.262157163), (99, 1.984216952)]:
            self.assertAlmostEqual(bench._t975(df), critical, places=8)
        pairs = [dict(ref=dict(t=a, n=4), aim=dict(t=b, n=4)) for a, b in [(1, 2), (100, 50)]]
        cell = bench.speed(pairs, "t", "n")
        self.assertEqual(cell["paired_ratios"], [0.5, 2])
        self.assertAlmostEqual(cell["ratio"], 1.)
        self.assertAlmostEqual(math.log(cell["ci95"][1]), 12.706204736 * math.log(2), places=8)
        self.assertEqual(cell["decision"], "inconclusive")

    def test_invalid_child_fields(self):
        path = self.root / "result.json"
        good = dict(steps=2, vocab=3, ids=[0, 1, 2], n_prompt=1, peak_kib=123,
                    load_s=0, prefill_s=.1, decode_s=.2)
        for k, v in [("ids", [1, 2]), ("ids", [True, 1, 1]), ("ids", [0, 3, 0]), ("steps", 3),
                     ("peak_kib", 0), ("decode_s", 0), ("prefill_s", float("inf"))]:
            path.write_text(json.dumps({**good, k: v}), encoding="utf-8")
            with self.assertRaises(ValueError):
                bench._metrics(path, 2)


if __name__ == "__main__":
    unittest.main()
