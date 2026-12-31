"""Krótki przebieg pomiaru i kontrola wykrywania błędnych rozstrzygnięć."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save

from examples.planning import benchmark as bench
from aim_lang.planning.graph import EXACT, INFEASIBLE, LPT, OPTIMAL, PROPOSER, UNKNOWN


class PlannerMeasurementTests(unittest.TestCase):
    def test_isolated_cli_all_pairs_and_deadline_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.safetensors"
            # Wszystkie wiersze z zerowymi przesunięciami powinny powtarzać LPT.
            path.write_bytes(save({PROPOSER: np.zeros((8, 24), np.float32)}))
            raw = subprocess.check_output(
                [sys.executable, "-I", bench.__file__, "--count", "6", "--timed", "3",
                 "--proposal", path, "--json"], cwd=tmp, timeout=60
            )
        report = json.loads(raw)
        self.assertEqual(report["config"]["timed"], 3)
        self.assertEqual(report["config"]["seed"], 501)
        self.assertEqual(report["config"]["random_weight_seed"], 42)
        self.assertEqual(len(report["methods"]), 7)
        self.assertGreater(report["process_peak_bytes"], 0)
        self.assertGreaterEqual(report["python_bitset"]["p95_us"], report["python_bitset"]["p50_us"])
        for name, row in report["methods"].items():
            with self.subTest(method=name):
                self.assertEqual(set(row["groups"]), set(bench.GROUPS))
                for group in row["groups"].values():
                    self.assertEqual(sum(group["paths"].values()), 6)
                    self.assertEqual(sum(group[k] for k in (
                        "unknown", "invalid", "optimal", "infeasible")), 6)
                self.assertEqual(row["groups"]["invalid"]["invalid"], 6)
                mixed = row["groups"]["loose_bound"]
                if name.startswith("fast_"):
                    self.assertEqual(mixed["unknown"], 6)
                    self.assertEqual(row["dp_state_bytes"], 0)
                else:
                    self.assertEqual((mixed["optimal"], mixed["infeasible"]), (3, 3))
                    self.assertEqual(row["dp_state_bytes"], 24488)
                if name.endswith(("_trained", "_lpt")):
                    self.assertEqual(row["groups"]["uniform24"]["confirmed"],
                                     report["uniform_baseline"]["lpt_repair"])
                for fmt in ("onnx", "safetensors"):
                    self.assertGreater(row["bytes"][fmt], 0)
                    self.assertGreaterEqual(row["load_ms"][fmt], 0)
                    timing = row["timing"][fmt]
                    self.assertGreaterEqual(timing["p95_us"], timing["p50_us"])
                    self.assertGreater(timing["records_per_second"], 0)

    def test_reference_detects_false_claims_and_fake_costs(self):
        raw = bench.pack([3, 3, 4], 6)
        answer = bench.unpack(bench.python_bitset(raw))
        self.assertEqual(answer, ([OPTIMAL, 4, 4, 6, 6], EXACT, 0))
        for bad in [([OPTIMAL, 4, 4, 6, 6], LPT, 0), ([OPTIMAL, 4, 4, 6, 5], EXACT, 0),
                    ([INFEASIBLE, 0, 0, 0, 0], EXACT, 0), ([UNKNOWN, 0, 0, 0, 0], 0, 0)]:
            with self.subTest(result=bad), self.assertRaises(ValueError):
                bench.check("exact_trained", raw, bad, answer)

    def test_limits_and_deterministic_cases(self):
        for count, timed in [(0, 1), (10, 0)]:
            with self.assertRaisesRegex(ValueError, "count"):
                bench.measure(count=count, timed_count=timed)

        def rows():
            return [(kind, frame.tobytes()) for kind, frame in bench.cases(2, 501, 2)]

        self.assertEqual(rows(), rows())
        self.assertEqual(len(rows()), 14)
