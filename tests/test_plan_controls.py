"""Spójność pomiaru jakości z wykonawcą planu i kontrolą losową."""

from hashlib import sha256
import json
from pathlib import Path
from random import Random
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save

from examples.planning import controls
from examples.roadmap import balance
from aim_lang.planning import graph


class PlanControlTests(unittest.TestCase):
    def test_kk_reconstructs_a_split_with_the_differencing_gap(self):
        rng = Random(51)
        cases = [[], [3, 3, 2, 2, 2], [5, 3, 3], [255] * 24]
        cases += [[rng.randint(1, 255) for _ in range(n)] for n in range(1, 25)]
        for jobs in cases:
            a, b = balance.loads(jobs, controls.kk(jobs))
            values = jobs.copy()
            while len(values) > 1:
                values.sort()
                values.append(values.pop() - values.pop())
            self.assertEqual(abs(a - b), sum(values))

    def test_vectorized_repairs_match_individual_fast_candidates(self):
        rng = np.random.default_rng(42)
        priority = rng.integers(0, 256, (8, 24), dtype=np.int32)
        priority[0] = 0
        tensors = {**graph._constants("fast", True), graph.PROPOSER: priority.astype(np.float32)}
        for n in (1, 3, 7, 9, 14, 23, 24):
            rows = rng.integers(1, 256, (16, n)).tolist() + [[8] * n, [255] * n]
            target = np.array([2 * balance.bound(jobs) - sum(jobs) for jobs in rows])
            actual = controls._hits(rows, priority, target)
            expected = []
            for jobs in rows:
                raw = bytes([n, *jobs, *([0] * (24 - n)), 255, 255])
                args = graph._decode(tensors, raw)
                masks = graph._candidates(tensors, args)[2:]
                expected.append(graph.verify_masks(raw, masks))
            np.testing.assert_array_equal(actual, expected)

    def test_substituting_a_random_candidate_does_not_show_learning(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "random.safetensors"
            weights = np.random.default_rng(controls.PLACEBO).integers(0, 256, (8, 24))
            path.write_bytes(save({graph.PROPOSER: weights.astype(np.float32)}))
            report = controls.measure(path, count=64, other=32)
            self.assertFalse(report["consistent_advantage"]["candidate"])
            for group in report["groups"].values():
                self.assertEqual(group["candidate"], group["placebo"])
            with self.assertRaises(ValueError):
                controls.measure(path, count=0)
        self.assertFalse(controls._compare(9, np.array([2, 9]))["above_random_max"])
        self.assertTrue(controls._compare(10, np.array([2, 9]))["above_random_max"])

    def test_frozen_quality_report_is_bound_to_weights_and_uses_attainable_counts(self):
        report = json.loads((controls.HERE / "controls.json").read_text("utf-8"))
        digest = sha256((controls.HERE / "proposer.safetensors").read_bytes()).hexdigest()
        self.assertEqual(digest, report["proposal_sha256"])
        self.assertEqual(len(set(report["control_seeds"])), 20)
        self.assertNotIn(report["placebo_seed"], report["control_seeds"])
        self.assertEqual(report["consistent_advantage"], {"candidate": False, "placebo": False})
        full = report["groups"]["uniform24"]
        self.assertEqual((full["attainable"], full["repair"], full["kk"],
                          full["candidate"]["confirmed"]), (10000, 6645, 9794, 9983))
        for group in report["groups"].values():
            controls_list = group["random"]["counts"]
            self.assertEqual(len(controls_list), 20)
            self.assertLessEqual(group["attainable"], group["rows"])
            self.assertLessEqual(group["lpt"], group["repair"])
            self.assertLessEqual(group["kk"], group["attainable"])
            for key in ("candidate", "placebo"):
                result = group[key]
                count = result["confirmed"]
                self.assertLessEqual(group["repair"], count)
                self.assertLessEqual(count, group["attainable"])
                self.assertEqual(result, controls._compare(count, np.array(controls_list)))
            self.assertTrue(all(group["repair"] <= n <= group["attainable"]
                                for n in controls_list))


if __name__ == "__main__":
    unittest.main()
