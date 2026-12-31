"""Bounded inbox labels. Compare every AIM decision against a separately ordered family."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations
import json
import unittest
from unittest.mock import patch

import numpy as np

from aim_lang.records.agreement import Agreement, MESSAGES, _aggregate, command, register
from examples.roadmap12.agree import rules

A = (3, 4, 1, 0)
B = (3, 7, 1, 0)
MID = (3, 5, 1, 0)
SINGLE = ((A, 1), ((3, 7, 1, 1), 1), ((2, 4, 1, 0), 0),
          ((3, 4, 0, 0), 0), ((3, 3, 1, 0), 0), ((3, 8, 1, 0), 0))


class AgreementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.family = rules()
        assert cls.family.shape == (4914, 288)

    def verify(self, trial):
        table = self.family
        for lesson in trial.lessons:
            table = table[table[:, MESSAGES.index(lesson.message)] == lesson.label]
        self.assertEqual(trial.remaining, len(table))
        rows = trial.inspect()
        self.assertEqual(len(rows), 288)
        for i, decision in enumerate(rows):
            votes = set(map(int, table[:, i]))
            answer = votes.pop() if len(votes) == 1 else None
            self.assertEqual(decision.message, MESSAGES[i])
            self.assertEqual(decision.value, answer)
            yes = int(table[:, i].sum())
            self.assertEqual((decision.no, decision.yes), (len(table)-yes, yes))
            status = "AGREE" if answer is not None else "ASK" if len(table) else "CONFLICT"
            self.assertEqual(decision.status, status)

    def test_every_record_before_after_and_after_undo(self):
        t = Agreement()
        self.verify(t)
        t.learn(A, 1)
        t.learn(B, 1)
        self.verify(t)
        self.assertEqual(t.remaining, 200)
        self.assertEqual(t.ask(MID).value, 1)
        self.assertEqual(t.report()["counts"], {"AGREE": 4, "ASK": 284, "CONFLICT": 0})
        self.assertEqual(t.report()["next"], (0, 4, 1, 0))
        t.undo()
        self.verify(t)
        self.assertEqual(t.remaining, 320)
        self.assertEqual(t.ask(MID).status, "ASK")

    def test_one_known_rule_for_all_288_and_both_labels(self):
        t = Agreement()
        for row, y in SINGLE:
            t.learn(row, y)
        self.assertEqual(t.remaining, 1)
        self.verify(t)
        for decision in t.inspect():
            sender, size, attached, _ = decision.message
            self.assertEqual(decision.value, int(sender == 3 and 4 <= size <= 7 and attached))
        self.assertIsNone(t.report()["next"])

    def test_missing_and_conflicting_subgroups_cannot_disappear(self):
        # The only yes vote can fall across any of the internal 32-vote boundaries.
        for n in (1, 31, 32, 33, 512, 4914):
            mixed = np.zeros((4, n), np.uint8)
            mixed[0].fill(1)
            mixed[1, 0] = mixed[2, -1] = 1
            mixed[3].fill(255)
            result = _aggregate(mixed)
            contrast = [1, 1] if n == 1 else [2, 255]
            self.assertEqual(result.tolist(), [[1, 1], contrast, contrast, [0, 255]])

    def test_order_and_replay_do_not_restore_forgotten_lessons(self):
        for events in permutations(((A, 1), (B, 1), (MID, 0))):
            t = Agreement()
            ids = {x: t.learn(x, y) for x, y in events}
            self.assertEqual(t.remaining, 0)
            self.verify(t)
            self.assertEqual({r.message for r in t.conflict()}, {A, B, MID})
            with self.assertRaisesRegex(ValueError, "Konflikt"):
                t.learn((0, 1, 0, 1), 1)
            t.forget(ids[MID])
            self.assertEqual(t.remaining, 200)
            self.assertFalse(t.conflict())
            self.assertEqual(t.learn(B, 1), ids[B])
            t.undo()
            self.assertEqual(len(t.lessons), 1)
            self.assertNotEqual(t.lessons[0].message, MID)
            self.verify(t)

    def test_duplicate_and_ambiguous_feature_conflict(self):
        t = Agreement()
        t.learn(B, 1)
        self.assertEqual(t.learn(A, 1), 2)
        self.assertEqual(t.learn(A, 1), 2)
        t.learn(A, 0)
        self.assertEqual([r.id for r in t.conflict()], [2, 3])
        self.assertEqual(t.ask(MID).status, "CONFLICT")
        t.forget(3)
        self.assertEqual(t.learn((0, 2, 0, 0), 0), 4)
        self.assertFalse(t.conflict())
        self.verify(t)

    def test_audit_never_writes_or_uses_more_than_the_budget(self):
        t = Agreement(budget=1, audit_percent=10)
        t.learn(A, 1)
        t.learn(B, 1)
        old = t.lessons
        with patch("aim_lang.records.agreement.secrets.randbelow", side_effect=[10, 9]) as draw:
            self.assertEqual(t.ask((2, 6, 1, 0)).status, "ASK")
            self.assertEqual(t.report()["budget"], 1)
            self.assertEqual(t.ask(MID).value, 1)
            decision = t.ask(MID)
            self.assertEqual((decision.status, decision.value, decision.audit), ("AUDIT", None, True))
            self.assertEqual(t.budget, 0)
            self.assertEqual(t.ask(MID).value, 1)
            self.assertEqual(draw.call_count, 2)
        self.assertEqual(old, t.lessons)
        # A separately confirmed audit can disprove the whole family.
        t.learn(MID, 0)
        self.assertEqual(t.ask(A).status, "CONFLICT")
        self.assertEqual(t.report()["counts"]["CONFLICT"], 288)
        t.undo()
        self.assertEqual(t.budget, 0)

    def test_missing_features_non_integers_and_limits_fail_without_effect(self):
        t = Agreement()
        for row in [None, "0123", [], [1, 2, 0], (6, 0, 0, 0), (0, 12, 0, 0),
                    (0, 0, None, 0), (0, 0, 1, -1), (0, 0, 0, 2), (0, 0, True, 0)]:
            for fn in (t.ask, lambda m: t.learn(m, 1)):
                with self.assertRaises(ValueError):
                    fn(row)
        for label in [-1, 2, 1., True, None, 255]:
            with self.assertRaises(ValueError):
                t.learn(A, label)
        for opt in (dict(budget=-1), dict(budget=21), dict(audit_percent=101), dict(budget=True)):
            with self.assertRaises(ValueError):
                Agreement(**opt)
        self.assertEqual(t.lessons, ())
        with self.assertRaises(ValueError):
            t.undo()
        with self.assertRaises(ValueError):
            t.forget(1)

    def test_command_is_ordered_and_does_not_share_state(self):
        parser = argparse.ArgumentParser()
        register(parser.add_subparsers())
        def invoke(text):
            with redirect_stdout(StringIO()) as out:
                command(parser.parse_args(("agree --json " + text).split()))
            return json.loads(out.getvalue())

        log = invoke("--learn 3 4 1 0 1 --learn 3 7 1 0 1 --ask 3 5 1 0 --learn 3 5 1 0 0 "
                     "--ask 3 5 1 0 --forget 3 --ask 3 5 1 0 --undo --ask 3 5 1 0 "
                     "--audit-percent 100 --budget 1 --all")
        self.assertEqual(len(log["rows"]), 288)
        self.assertEqual([r["status"] for r in log["log"] if r["step"] == "ask"],
                         ["AUDIT", "CONFLICT", "AGREE", "ASK"])
        self.assertEqual(log["remaining"], 320)
        self.assertEqual(invoke("")["remaining"], 4914)
