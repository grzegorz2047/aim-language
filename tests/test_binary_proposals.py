"""AIM 4.5. Porównanie masek, ruchów i zakresu odpowiedzialności naprawy."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save

from examples.planning.binary import METHODS, _proof, compare, masks
from examples.roadmap.balance import bound, improve, loads
from aim_lang.planning.graph import MAX_JOBS, PROPOSER, _candidates, _constants, _decode, _repair
from aim_lang.planning import training


FILES = Path(training.__file__).resolve().parent / "examples" / "planning"
FIXED = _constants("fast", False)


def queue(jobs):
    record = bytes([len(jobs), *jobs, *([0] * (MAX_JOBS - len(jobs))), 255, 255])
    return _decode(FIXED, record)


class BinaryProposalTests(unittest.TestCase):
    def test_positions_ties_thresholds_and_unpaired_job(self):
        args = queue([3, 5, 5, 2, 1])  # rangi w kolejności 1,2,0,3,4
        weights = np.zeros((2, MAX_JOBS), np.float32)
        weights[0, :6] = [127, 128, 128, 128, 129, 128]
        np.testing.assert_array_equal(masks("bits", FIXED, args, weights), [29, 0])
        np.testing.assert_array_equal(masks("pairs", FIXED, args, weights), [21, 19])
        for method in METHODS:
            np.testing.assert_array_equal(masks(method, FIXED, queue([]), weights), [0, 0])
        with self.assertRaises(ValueError):
            masks("bad", FIXED, args, weights)
        with self.assertRaises(ValueError):
            _proof(FIXED, args, np.array([32], np.int64))

    def test_masks_and_proof_against_independent_calculation(self):
        random = np.random.default_rng(42)
        weights = random.integers(0, 256, (8, MAX_JOBS)).astype(np.float32)
        for jobs in ([3, 3, 4], [3, 3, 2, 2, 2], [255] * 24,
                     random.integers(1, 256, 21).tolist(), [4, 8, 8, 10, 12]):
            args = queue(jobs)
            lower = bound(jobs)
            for method in METHODS:
                proposals = masks(method, FIXED, args, weights)
                left = [loads(jobs, int(m)) for m in proposals]
                repaired = [improve(jobs, int(m)) for m in proposals]
                pre, post = _proof(FIXED, args, proposals)
                np.testing.assert_array_equal(pre, [max(pair) == lower for pair in left])
                np.testing.assert_array_equal(
                    post, [max(loads(jobs, int(m))) == lower for m in repaired])
                if method == "moves":
                    delta = np.array([a - b for a, b in left])
                    calculated = _repair(args[0], FIXED["plan.bits"], proposals, delta)
                    actual = _candidates({**FIXED, PROPOSER: weights}, args)[2:]
                    np.testing.assert_array_equal(calculated, actual)

    def test_no_validation_leak_and_weights_check(self):
        with tempfile.TemporaryDirectory() as temp:
            train, valid = (Path(temp) / f"{name}.csv" for name in ("train", "valid"))
            train.write_text("1,3,3,3,5,5\n3,3,4\n", encoding="utf-8")
            valid.write_text("4,3,3\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "wspólne"):
                compare(train, valid)
            valid.write_text("1,2,3,4\n", encoding="utf-8")
            report = compare(train, valid)
            valid.write_text("9,2,1\n1,1,1,1,1\n", encoding="utf-8")
            other = compare(train, valid)
            for key in ("chosen", "gains", "train"):
                self.assertEqual(report[key], other[key])
            self.assertNotEqual(report["valid"]["all"]["rows"], other["valid"]["all"]["rows"])
            weights = Path(temp) / "zero.safetensors"
            weights.write_bytes(save({PROPOSER: np.zeros((8, 24), np.float32)}))
            with self.assertRaisesRegex(ValueError, "przesunięcia"):
                compare(train, valid, check_weights=weights)
            with self.assertRaisesRegex(ValueError, "Ziarno"):
                compare(train, valid, seed=-1)

    def test_validation_snapshot_without_test_data(self):
        report = compare(FILES / "train.csv", FILES / "valid.csv",
                         check_weights=FILES / "proposer.safetensors")
        self.assertTrue(report["checked_weights"])
        self.assertEqual(report["chosen"]["moves"], [8, 124, 46, 65, 118, 97, 17, 68])
        valid = report["valid"]["all"]
        self.assertEqual((valid["rows"], valid["attainable"]), (256, 249))
        self.assertEqual(valid["lpt"], {"before": 37, "after": 154})
        self.assertEqual(valid["unique_after_lpt"], {"pairs": 2, "moves": 2})
        for method, expected in (("bits", (3, 240, 243, 230)), ("pairs", (46, 244, 245, 244)),
                                 ("moves", (70, 242, 245, 242))):
            fields = ("before", "after", "with_lpt_after", "first_eight_with_lpt_after")
            self.assertEqual(tuple(valid[method][f] for f in fields), expected)


if __name__ == "__main__":
    unittest.main()
