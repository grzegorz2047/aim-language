"""Jawna regresja eksperymentu AIM Lab na pytaniach o odbiór odpadów."""

import hashlib
import json
from pathlib import Path
import unittest

from demos.role20 import role
from tests.test_frozen_names import original

HERE = Path(role.__file__).resolve().parent


def read(*names):
    rows = []
    for name in names:
        rows.extend(json.loads((HERE / name).read_bytes()))
    return rows


class RoleTests(unittest.TestCase):
    def test_frozen_hashes(self):
        for model, expected in zip(role.models([]), [
            "cf13336fcc7bbe721f070efefbe1407da226798350fbc47a110c047b04c75a42",
            "9ddac45bbcf8a7b3352a743c1ac09780efd70bd7aeaa7a3fce6d8ab5e3a916b8",
        ], strict=True):
            raw = b"".join(v.astype("<f4").tobytes() for p in model._layers for v in p)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), expected)
        for name, sha in [
            ("ag2.json", "836fa015626d190df53458733adca7a00261273c703ed5447986ad9af859cba5"),
            ("claude2.json", "2e3462cfaaddf1b5859212837b258a93e4ec810e7f71c48bcfb55d4db8bca4db"),
        ]:
            self.assertEqual(hashlib.sha256((HERE / name).read_bytes()).hexdigest(), sha)
        self.assertEqual(hashlib.sha256(original("demos/role20/role.py")).hexdigest(),
                         "83e26a3ccbcdf052b2c6ad697f54f10b127eb73396e4c1103b11f0f437b645ab")

    def test_seed_questions_are_separate(self):
        seeds = role.score(role.TRAIN)
        self.assertEqual(len(seeds["repeats"]), 20)
        for arm in seeds["summary"].values():
            self.assertEqual(arm, dict(correct=15, wrong_intent=0, false_positive=0, missed=0))

    def test_held_out_questions_now_public(self):
        scored = role.score(read("ag2.json", "claude2.json"))
        self.assertEqual(scored["total"], 24)
        self.assertEqual(scored["answerable"], 12)
        self.assertEqual(scored["clarifications"], 3)
        self.assertEqual(scored["repeats"], [])
        self.assertEqual(scored["summary"], {
            "frozen": dict(correct=2, wrong_intent=1, false_positive=4, missed=9),
            "rules": dict(correct=8, wrong_intent=0, false_positive=0, missed=4),
            "roles": dict(correct=11, wrong_intent=0, false_positive=0, missed=1),
            "agree": dict(correct=8, wrong_intent=0, false_positive=0, missed=4),
            "one_choice": dict(correct=11, wrong_intent=0, false_positive=0, missed=1),
        })

    def test_options_do_not_consume_expected_label(self):
        data = read("ag2.json", "claude2.json", "kontrasty.json")
        computed = role.score(data)
        unlabeled = role.score([dict(text=x["text"], intent="ASK") for x in data])
        for observed, control in zip(computed["report"], unlabeled["report"], strict=True):
            for key in ["frozen", "roles", "rules", "agree", "choices"]:
                self.assertEqual(observed[key], control[key])
            self.assertIn(len(observed["choices"]), (0, 2))
            if observed["one_choice"] != observed["agree"]:
                self.assertIn(observed["truth"], observed["choices"])

    def test_contrasts_expose_false_positives(self):
        scored = role.score(read("kontrasty.json"))
        self.assertEqual(scored["total"], 24)
        self.assertEqual(scored["answerable"], 12)
        self.assertEqual(scored["clarifications"], 4)
        self.assertEqual(scored["repeats"], [])
        self.assertEqual(scored["summary"], {
            "frozen": dict(correct=6, wrong_intent=1, false_positive=3, missed=5),
            "rules": dict(correct=10, wrong_intent=0, false_positive=4, missed=2),
            "roles": dict(correct=11, wrong_intent=0, false_positive=5, missed=1),
            "agree": dict(correct=10, wrong_intent=0, false_positive=4, missed=2),
            "one_choice": dict(correct=11, wrong_intent=0, false_positive=4, missed=1),
        })
        trap = next(row for row in scored["report"] if row["text"] == "Dzień odbioru paczki?")
        self.assertEqual(trap["truth"], "ASK")
        self.assertEqual(trap["roles"], "termin_odbioru")
        self.assertEqual(trap["rules"], "termin_odbioru")
