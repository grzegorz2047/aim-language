"""Synthetic head timings and bitwise validation, without a model or GPU."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools.qwen4 import probe_smol_sync as sync


class Separate:
    def project(self, x):
        return self.logits(x, "A")

    def lookup(self, ids):
        return self.embedding(ids, "A")


class FakeHead(Separate):
    def __init__(self):
        self.info = {"device": "mock"}
        self.calls = dict(lookup=0, project=0)
        self.stats = dict(combined=0, hits=0, misses=0, mismatches=0)
        self.order = []
        self.tick = 0
        self.fault = None

    def reset_sequence(self):
        self.order.append("")

    def clock(self):
        self.tick += 1
        return self.tick

    def logits(self, x, arm):
        self.calls["project"] += 1
        self.order[-1] += arm
        self.tick += 9 if arm == "A" else 13
        scores = np.zeros((1, 1, 16), "f4")
        self.token = (int(x[0, 0, 0]) + 1) % 16
        scores[0, 0, self.token] = 1
        # Last measured B pass. Signed zero drift leaves the winner unchanged.
        if self.fault == "scores" and len(self.order) == 17:
            scores[0, 0, self.token - 1] = -0.0
        return scores

    def embedding(self, ids, arm):
        if ids.dtype != np.int64 or ids.shape != (1, 1) or ids.item() != self.token:
            raise AssertionError("Wrong CPU selection")
        self.calls["lookup"] += 1
        self.tick += 8 if arm == "A" else 1
        y = np.array([[[self.token, 0]]], dtype="f4")
        if self.fault == "vector" and len(self.order) == 17:
            y[0, 0, 1] = -0.0
        return y

    def project(self, x):
        self.stats["combined"] += 1
        return self.logits(x, "B")

    def lookup(self, ids):
        miss = self.fault == "fallback" and len(self.order) == 17
        self.stats["misses" if miss else "hits"] += 1
        return self.embedding(ids, "B")


class SyncTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "sync.json"
        self.args = ["--mapped", "m", "--mapped-sha256", "a"*64, "--dll", "d",
                     "--sha256", "b"*64, "--output", str(self.path)]
        matrix = np.zeros((2, 16), "f4")
        matrix[0] = np.arange(16)
        self.table = (matrix.view("u4") >> 16).astype("u2")
        self.head = FakeHead()

    def run_probe(self, code):
        mapping = (None, {}, self.table, {"table_sha256": "c"*64})
        with (patch.object(sync, "load", return_value=mapping) as load,
              patch.object(sync, "Head", Separate),
              patch.object(sync, "PrefetchHead", return_value=self.head) as create,
              patch.object(sync, "perf_counter_ns", self.head.clock)):
            self.assertEqual(sync.main(self.args), code)
        load.assert_called_once_with(Path("m"), "a"*64)
        create.assert_called_once_with(self.table, 0, Path("d"), "b"*64)
        return json.loads(self.path.read_text("utf8"))

    def test_one_head_abba_excludes_warmup_and_reports_stage_medians(self):
        r = self.run_probe(0)
        self.assertEqual(self.head.order, [a*16 for a in "AB" + "ABBA"*4])
        self.assertEqual(r["samples_per_arm"], 128)
        self.assertEqual(r["warmup_prefetch"]["hits"], 16)
        self.assertEqual(r["prefetch"]["hits"], 128)
        self.assertEqual(r["samples_ns"]["A"], [[10, 1, 9, 20]] * 128)
        self.assertEqual(r["samples_ns"]["B"], [[14, 1, 2, 17]] * 128)
        self.assertEqual(r["medians"]["total"],
                         dict(A_ns=20, B_ns=17, B_minus_A_ns=-3, change_pct=-15))
        self.assertTrue(all(r["checks"].values()))
        self.assertFalse(r["optimization_accepted"])

    def test_late_bit_drift_or_fallback_even_with_matching_tokens(self):
        for fault, check in (("scores", "same_logits"), ("vector", "same_embeddings"),
                             ("fallback", "all_hits")):
            with self.subTest(fault=fault):
                self.head = FakeHead()
                self.head.fault = fault
                r = self.run_probe(1)
                self.assertEqual([k for k, passed in r["checks"].items() if not passed], [check])
                self.assertFalse(r["optimization_accepted"])
                self.path.unlink()

    def test_bad_digest_and_write_failure_return_two(self):
        with (patch.object(sync, "load", side_effect=ValueError("digest")),
              patch.object(sync, "PrefetchHead") as create, patch.object(sync.sys, "stderr")):
            self.assertEqual(sync.main(self.args), 2)
            self.assertFalse(json.loads(self.path.read_text("utf8"))["complete"])
            self.path.unlink()
            with patch.object(sync, "write_report", side_effect=OSError("disk")):
                self.assertEqual(sync.main(self.args), 2)
            create.assert_not_called()

    def test_existing_report_refused_before_loading(self):
        self.path.write_bytes(b"keep")
        with patch.object(sync, "load") as load, patch.object(sync.sys, "stderr"):
            with self.assertRaises(SystemExit) as exc:
                sync.main(self.args)
            self.assertEqual(exc.exception.code, 2)
        load.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b"keep")
