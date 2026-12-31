"""AIM 6.2, 6.8 i 6.9. Uczenie, replay i pełny protokół oceny."""

import copy
import csv
from contextlib import redirect_stdout, redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from examples.generation import review, study
from aim_lang.generation.program import (PARAMS, assemble, compile_generation, decode_generation, parse_generation,
                        read_weights, writer_cli)
from aim_lang.generation.lab import matches, replay, request
from aim_lang.generation.model import split, train_writer


HERE = review.HERE
TRAIN, VALID = HERE / "data/train.jsonl", HERE / "data/valid.jsonl"
SOURCE = HERE / "notice.aim"
WEIGHTS = HERE / "writer.safetensors"


class WriterTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.g, _ = parse_generation(SOURCE.read_text("utf-8"))

    def cli(self, *args, status=0):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(writer_cli(list(map(str, args))), status)
        return json.loads(err.getvalue() if status else out.getvalue())

    def test_learned_embedding_reproducibility_and_comparisons(self):
        model, report = train_writer(self.g, TRAIN, VALID)
        self.assertEqual((model, report), train_writer(self.g, TRAIN, VALID))
        self.assertLess(report["train_losses"][-1], report["train_losses"][0])
        self.assertEqual(report["parameters"], 334)
        self.assertFalse(set(report["train_families"]) & set(report["valid_families"]))
        self.assertEqual(report["quality"]["symbols"], 126)
        self.assertEqual(report["quality"]["embedding"]["next_correct"], 71)
        self.assertEqual(report["quality"]["bigram"]["next_correct"], 50)
        self.assertEqual(report["quality"]["context_bigram"]["next_correct"], 67)
        self.assertEqual(report["quality"]["first_options"]["next_correct"], 42)
        after = read_weights(self.g, model)
        before = read_weights(self.g, train_writer(self.g, TRAIN, VALID, epochs=1)[0])
        for key in PARAMS[:-1]:
            self.assertFalse(np.array_equal(after[key], before[key]))
        changed = self.root / "other.jsonl"
        changed.write_text(VALID.read_text("utf-8").splitlines()[0] + "\n", "utf-8")
        self.assertEqual(model, train_writer(self.g, TRAIN, changed)[0])
        self.assertEqual(assemble(self.g, after), compile_generation(SOURCE.read_text("utf-8"), HERE))

    def test_invalid_families_unknown_tokens_and_reordered_vocabulary(self):
        tmp = self.root / "bad.jsonl"
        line = json.loads(TRAIN.read_text("utf-8").splitlines()[0])
        for entry in ("", "{}", "[]", json.dumps(dict(line, family="nowa rodzina")),
                      json.dumps(dict(line, words=["żuk"])), json.dumps(dict(line, minutes=True))):
            tmp.write_text(entry, "utf-8")
            with self.assertRaises(ValueError):
                split(self.g, TRAIN, tmp)
        with self.assertRaises(ValueError):
            split(self.g, TRAIN, TRAIN)
        with self.assertRaises(ValueError):
            compile_generation(SOURCE.read_text("utf-8").replace("Potwierdzamy", "Znamy"), HERE)
        for kwargs in ({"seed": True}, {"epochs": 0}, {"seed": -1}):
            with self.assertRaises(ValueError):
                train_writer(self.g, TRAIN, VALID, **kwargs)

    def test_cli_refuses_overwrite_and_trace_checks_seed(self):
        dst = self.root / "fresh.safetensors"
        args = ["train", SOURCE, "--train", TRAIN, "--validate", VALID, "-o", dst, "--epochs", "5"]
        report = self.cli(*args)
        digest = sha256(dst.read_bytes()).digest()
        self.assertEqual(report["train_rows"], 84)
        self.assertIn("error", self.cli(*args, status=1))
        self.assertEqual(sha256(dst.read_bytes()).digest(), digest)
        row = json.loads((HERE / "local.json").read_text("utf-8"))["request"]["row"]
        trace = self.cli("trace", SOURCE, "--row", *row)
        self.assertEqual(trace["length"], 75)
        self.assertEqual(trace["path"], 1)
        self.assertEqual(len(trace["steps"]), 4)
        self.assertIn("error", self.cli("trace", SOURCE, "--row", 256, status=1))

    def test_offline_contract_and_timeout_are_cumulative(self):
        sample = json.loads((HERE / "local.json").read_text("utf-8"))
        row = sample["request"]["row"]
        self.assertEqual(request(self.g, WEIGHTS, row), sample["request"])
        result = self.cli("replay", SOURCE, HERE / "local.json", "--weights", WEIGHTS, "--row", *row)
        self.assertEqual(result["steps"], ["GRAMMAR", "ACCEPTED"])
        self.assertEqual(result["elapsed_ms"], 875)
        for key in ("seed", "model_sha256", "grammar_sha256", "row", "attempts", "timeout_ms"):
            copy_log = copy.deepcopy(sample)
            copy_log["request"][key] = None
            with self.assertRaises(ValueError):
                replay(self.g, WEIGHTS, row, copy_log)
        with self.assertRaises(ValueError):
            replay(self.g, HERE / "notice.safetensors", row, sample)
        with self.assertRaises(ValueError):
            request(self.g, WEIGHTS, [10, *row[1:]])
        with self.assertRaises(ValueError):
            request(self.g, WEIGHTS, row, attempts=9)
        sample["drafts"][1]["elapsed_ms"] = 501
        result = replay(self.g, WEIGHTS, row, sample)
        self.assertEqual((result["text"], result["decision"]), ("", "TIMEOUT"))

    def test_replay_rejects_injection_wrong_unit_and_long_utf8(self):
        sample = json.loads((HERE / "local.json").read_text("utf-8"))
        row = sample["request"]["row"]
        sample["drafts"] += [{"elapsed_ms": 1, "text": "ą"*65}]
        sample["drafts"][1]["text"] += " 8"
        result = replay(self.g, WEIGHTS, row, sample)
        self.assertEqual(result["steps"], ["GRAMMAR", "GRAMMAR", "TOO_LONG"])
        self.assertEqual((result["text"], result["decision"]), ("", "EXHAUSTED"))
        sample["drafts"].append({"elapsed_ms": 1, "text": ""})
        with self.assertRaisesRegex(ValueError, "limit"):
            replay(self.g, WEIGHTS, row, sample)
        self.assertTrue(matches([["a", "ab"], ["c"]], "abc"))
        self.assertFalse(matches([["a", "ab"], ["c"]], "ab"))

    def test_blind_pairs_cover_100_messages_and_require_provenance(self):
        review.prepare(self.root)
        for name in ("pairs.csv", "ballot.csv", "key.json"):
            self.assertEqual((HERE / name).read_text("utf-8"), (self.root / name).read_text("utf-8"))
        ballot = HERE / "ballot-ag.csv"
        result = review.score(ballot, origin="ai", reviewer="Antigravity")
        self.assertEqual((result["generator"]["wins"], result["ties"], result["template"]["wins"]),
                         (51, 21, 28))
        self.assertEqual(result["origin"], "ai")
        with self.assertRaises(ValueError):
            review.score(ballot, origin="", reviewer="")
        with self.assertRaises(ValueError):
            review.score(HERE / "ballot.csv", origin="ai", reviewer="test")
        with (HERE / "pairs.csv").open(encoding="utf-8") as f:
            duplicates = [e for e in csv.DictReader(f) if e["A"] == e["B"]]
        self.assertEqual(len(duplicates), 21)
        with self.assertRaises(ValueError):
            review.prepare(self.root)

    def test_schema_reference_and_full_report(self):
        report = json.loads((HERE / "results.json").read_text("utf-8"))
        self.assertEqual(report["sha256"], sha256(study.records(10000)).hexdigest())
        self.assertEqual(report["coverage"]["tight"]["main"], 3812)
        self.assertEqual(report["coverage"]["tiny"]["budget"], 4004)
        for item in report["coverage"].values():
            self.assertEqual(item["invalid_accepted"], 0)
            self.assertEqual(item["bad_input"], 1000)
            self.assertEqual(sum(item.values()), 10000)
        data = np.array([list(b"003124") + [240, 0, 9]], np.uint8)
        g, w = decode_generation((HERE / "notice.safetensors").read_bytes())
        ports = study.execute(g, w, data)
        study.verify(data, ports)
        ports[0][0, 0] = 65
        with self.assertRaises(ValueError):
            study.verify(data, ports)

    @unittest.skipUnless(shutil.which("gcc"), "Do niezależnego pomiaru potrzebny jest GCC.")
    def test_tiny_reproduction_including_native_reference(self):
        cmd = [sys.executable, "-X", "utf8", "-I", str(HERE / "study.py"),
               "--output", str(self.root / "run"), "--count", "100", "--rounds", "1"]
        proc = subprocess.run(cmd, capture_output=True, encoding="utf-8")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report["coverage"]["random"]["main"], 90)
        self.assertEqual(len(report["speed"]["methods"]), 6)


if __name__ == "__main__":
    unittest.main()
