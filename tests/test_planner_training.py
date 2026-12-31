"""Uczenie propozycji i niezależna weryfikacja podziału danych planisty."""

from hashlib import sha256
import json
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load, save

from aim_lang.planning.graph import PROPOSER, build_plan, run_plan
from aim_lang.planning.training import (HEADS, POOL_SIZE, _select, load_proposer, score_proposer,
                              train_proposer)


HERE = Path(__file__).resolve().parents[1] / "examples" / "planning"


class PlannerTrainingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.training = self.root / "train.csv"
        self.validation = self.root / "valid.csv"
        self.training.write_text("1,3,3,3,5,5\n3,3,4\n7,1,1,1\n", encoding="utf-8")
        self.validation.write_text("13,17,26,2,6\n3,3,2,2,2\n7,1,1\n", encoding="utf-8")

    def fit(self, seed=42):
        return train_proposer(self.training, self.validation, seed)

    def test_examples_are_disjoint_including_frozen_10000_queue_holdout(self):
        def groups(filename):
            lines = (HERE / filename).read_text("utf-8").splitlines()
            return {tuple(sorted(map(int, row.split(",")))) for row in lines}

        training, validation = groups("train.csv"), groups("valid.csv")
        self.assertEqual((len(training), len(validation)), (1024, 256))
        self.assertTrue(training.isdisjoint(validation))
        rng = Random(501)
        known = training | validation
        for _ in range(10000):
            self.assertNotIn(tuple(sorted(rng.randint(1, 255) for _ in range(24))), known)

    def test_marginal_gain_rewards_new_cases_not_duplicate_coverage(self):
        hits = np.zeros((5, POOL_SIZE), dtype=bool)
        hits[:3, :2] = True
        hits[3:, 2] = True
        selected, gains = _select(hits)
        self.assertEqual(selected[:2], [0, 2])
        self.assertEqual(gains, [3, 2, 0, 0, 0, 0, 0, 0])
        self.assertEqual(len(set(selected)), HEADS)

    def test_holdout_has_no_influence_on_weights_and_seed_replays(self):
        first, report = self.fit()
        self.assertEqual(self.fit(), (first, report))
        self.assertNotEqual(first, self.fit(99)[0])
        self.assertEqual(report["train"]["additional"], sum(report["gains"]))
        self.assertEqual(sum(report["gains"]), 1)
        self.validation.write_text("11\n", encoding="utf-8")
        again, other = self.fit()
        self.assertEqual(first, again)
        self.assertNotEqual(report["validation"]["sha256"], other["validation"]["sha256"])
        self.assertEqual(report["train"]["sha256"], sha256(self.training.read_bytes()).hexdigest())

    def test_independent_scores_equal_executable_fast_path(self):
        blob, report = train_proposer(HERE / "train.csv", HERE / "valid.csv", 42)
        weights = load_proposer(blob)
        ready = load_proposer((HERE / "proposer.safetensors").read_bytes())
        np.testing.assert_array_equal(ready[PROPOSER], weights[PROPOSER])
        base = score_proposer(None, HERE / "valid.csv")
        evaluated = score_proposer(weights, HERE / "valid.csv")
        self.assertEqual(evaluated, report["validation"])
        self.assertEqual(evaluated["repair"], base["confirmed"])
        self.assertEqual(evaluated["regressions"], 0)
        self.assertGreater(evaluated["confirmed"], base["confirmed"])
        self.assertLessEqual(evaluated["confirmed"], evaluated["attainable"])
        tensors = load(build_plan(mode="fast", proposal=weights)[0])
        confirmed = []
        for i, row in enumerate((HERE / "valid.csv").read_text("utf-8").splitlines(), 1):
            jobs = list(map(int, row.split(",")))
            raw = bytes([len(jobs), *jobs, *([0] * (24 - len(jobs))), 255, 255])
            out, _, status = run_plan(tensors, raw)
            self.assertEqual(status, 0)
            if out[0] == 1:
                confirmed.append(i)
        self.assertEqual(evaluated["confirmed_rows"], confirmed)

    def test_invalid_csv_or_permuted_leakage(self):
        self.validation.write_text("3,5,5,3,3,1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "permutacje"):
            self.fit()
        for bad in ("", "5,2\n\n", "a,b", "1,0", "256", "2.5", "-1", "3,4,", "1," * 24 + "1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.validation.write_text(bad, encoding="utf-8")
                self.fit()
        for bad in (-1, 2**32, 1.5, True):
            with self.subTest(seed=bad), self.assertRaisesRegex(ValueError, "Ziarno"):
                self.fit(bad)

    def test_easy_training_reports_no_signal_and_rejects_malformed_weights(self):
        self.training.write_text("3,3,4\n4,3,3\n2\n", encoding="utf-8")
        _, report = self.fit()
        self.assertEqual((report["train"]["groups"], report["train"]["rows"]), (2, 3))
        self.assertTrue(report["warnings"])
        self.assertEqual(sum(report["gains"]), 0)
        for data in (b"bad", save({}), save({PROPOSER: np.ones((8, 24), np.float64)}),
                     save({PROPOSER: np.full((8, 24), np.nan, np.float32)})):
            with self.assertRaises(ValueError):
                load_proposer(data)

    def test_standalone_file_metadata_and_existing_output_protection(self):
        path = self.root / "proposer.safetensors"
        cmd = [sys.executable, "-I", HERE / "train.py", "--train", self.training,
               "--valid", self.validation, "--seed", "23", "-o", path]
        report = json.loads(subprocess.check_output(cmd, cwd=self.root, timeout=30))
        before = path.read_bytes()
        with safe_open(str(path), framework="numpy") as handle:
            metadata = json.loads(handle.metadata()["aim.proposer"])
            self.assertEqual(metadata["seed"], 23)
            self.assertEqual(metadata["chosen"], report["chosen"])
            self.assertEqual(metadata["train_sha256"], report["train"]["sha256"])
            self.assertEqual(handle.keys(), [PROPOSER])
        failed = subprocess.run(cmd, cwd=self.root, capture_output=True, timeout=30)
        self.assertEqual(failed.returncode, 1)
        self.assertEqual(path.read_bytes(), before)
