from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.learn.diff import compare
from aim_lang.records.extensions import Artifact
from aim_lang.learn import generations as gen
from aim_lang.learn.generations_model import DEFAULT, ORDERS, parse, simulator, step
from examples.roadmap13.paczki import EVENTS


class Generations(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.folder = self.root / "sklep"
        self.now = 1800000000

    def init(self, *, simulator=True, **kw):
        return gen.Project.create(self.folder, clock=lambda: self.now, simulator=simulator, **kw)

    def open(self):
        return gen.Project(self.folder, clock=lambda: self.now)

    def approved(self, event, **options):
        candidate = self.open().propose(event, confirm=True, **options)
        report = self.open().compare(candidate["id"], confirm=True)
        self.assertTrue(report["eligible"])
        self.open().activate(report["receipt"])
        return candidate["id"]

    def test_restarts_three_rounds_then_rollback_revoke_and_no_resurrection(self):
        p = self.init()
        base = self.root/"base.onnx"
        p.export(base, confirm=p.status()["revision"])
        stages = []
        for i, event in enumerate(EVENTS[1:], 1):
            stages.append(self.approved(event, derived=i == 2))
            p = self.open()
            self.assertEqual(p.status()["active"], f"N{i}")
        self.assertEqual(p.status()["weights"], (2, 3, 4, 0))
        n3 = self.root/"N3.safetensors"
        p.export(n3, confirm=p.status()["revision"])
        diff = compare(base, n3)
        self.assertEqual((diff["total"], diff["changed_decisions"]), (342, 64))
        self.assertEqual(p.rollback("N1", confirm=True)["weights"], (2, 3, 2, 0))
        removed = self.open().revoke(stages[0], confirm=True)
        self.assertEqual(removed["active"], "N0")
        self.assertEqual([r["id"] for r in removed["rows"]], [stages[2]])
        self.assertIsNone(removed["rows"][0]["approval"])
        content = p.path.read_text("utf8")
        self.assertNotIn(stages[0], content)
        self.assertNotIn(stages[1], content)
        again = self.open()
        with self.assertRaises(ValueError):
            again.rollback("N1", confirm=True)
        restored = self.root/"restored.onnx"
        again.export(restored, confirm=again.status()["revision"])
        self.assertEqual(base.read_bytes(), restored.read_bytes())
        self.assertEqual(Artifact.open(n3).test(bytes((0, 3, 0))), b"\x09")
        with self.assertRaisesRegex(ValueError, "budżet"):
            again.propose(EVENTS[1], confirm=True)

    def test_proposal_and_review_are_two_distinct_permissions(self):
        p = self.init()
        with self.assertRaises(ValueError):
            p.propose(EVENTS[1])
        q = p.propose(EVENTS[1], confirm=True)
        self.assertEqual((q["estimate_before"], q["estimate_after"]), (6, 9))
        self.assertEqual(p.predict([0, 3, 0]), 6)
        with self.assertRaises(ValueError):
            p.compare(q["id"])
        with self.assertRaises(ValueError):
            p.activate(q["id"])
        r = p.compare(q["id"], confirm=True, limit=342)
        self.assertEqual((r["controls"]["before"], r["controls"]["after"]), (305, 215))
        self.assertEqual(r["diff"]["changed_decisions"], 26)
        self.assertEqual(p.predict([0, 3, 0]), 6)
        p.activate(r["receipt"])
        self.assertEqual(p.predict([0, 3, 0]), 9)
        with self.assertRaises(ValueError):
            p.activate(r["receipt"])

    def test_cut_report_replaces_old_approval(self):
        p = self.init()
        q = p.propose(EVENTS[1], confirm=True)
        receipt = p.compare(q["id"], confirm=True)["receipt"]
        r = p.compare(q["id"], confirm=True, limit=341)
        self.assertEqual(r["blocks"], ["partial"])
        self.assertIsNone(r["receipt"])
        with self.assertRaises(ValueError):
            p.activate(receipt)
        self.assertEqual(self.open().status()["active"], "N0")

    def test_external_verifier_vetoes_gain_with_regressions_and_false_promises(self):
        p = self.init(declaration=DEFAULT.replace("[2, 2, 2]", "[2, 4, 5]"))
        q = p.propose([0, 1, 1, 7], confirm=True)
        result = p.compare(q["id"], confirm=True)
        self.assertEqual(result["controls"]["regressions"], 0)
        self.assertEqual(result["controls"]["new_false_yes"], 2)
        self.assertIsNone(result["receipt"])

    def test_each_of_four_reproduction_cases(self):
        p = self.init()
        q = p.propose(EVENTS[0], confirm=True)
        report = p.compare(q["id"], confirm=True)
        self.assertFalse(report["eligible"])
        self.assertEqual(report["controls"]["regressions"], 6)
        self.assertEqual(report["controls"]["after"], 168)
        self.assertEqual(p.status()["weights"], (2, 2, 2, 0))

    def test_private_measurement_is_never_its_own_test(self):
        p = self.init(simulator=False)
        q = p.propose(EVENTS[1], confirm=True)
        r = p.compare(q["id"], confirm=True)
        self.assertFalse(r["eligible"])
        self.assertIsNone(r["census"])
        weak = p.compare(q["id"], confirm=True, checks=[EVENTS[1]])
        self.assertIn("no_independent_census", weak["blocks"])
        controls = [(*x, simulator(x)) for x in ORDERS]
        good = p.compare(q["id"], confirm=True, checks=controls)
        self.assertTrue(good["eligible"])
        other = controls.copy()
        other[-1] = (6, 6, 6, 55 + 1)
        with self.assertRaises(ValueError):
            p.activate(good["receipt"], checks=other)
        self.assertEqual(p.status()["active"], "N0")
        p.activate(good["receipt"], checks=controls)
        self.assertEqual(p.status()["active"], "N1")

    def test_untrusted_or_unknown_measurements_and_noop_cannot_activate(self):
        p = self.init()
        with self.assertRaisesRegex(ValueError, "symulatora"):
            p.propose((0, 3, 0, 8), confirm=True)
        for opts in (dict(tolerance=1), dict(scope="unknown")):
            q = p.propose(EVENTS[1], confirm=True, **opts)
            self.assertIn("uncertain_measurement", p.compare(q["id"], confirm=True)["blocks"])
        q = p.propose((1, 0, 0, 2), confirm=True)
        self.assertIn("unchanged", p.compare(q["id"], confirm=True)["blocks"])

    def test_scope_and_expiry(self):
        p = self.init(ttl_days=1)
        q = p.propose(EVENTS[1], confirm=True)
        receipt = p.compare(q["id"], confirm=True)["receipt"]
        self.now += gen.DAY
        with self.assertRaises(ValueError):
            p.activate(receipt)
        self.assertEqual(p.status()["rows"], [])

    def test_clock_reversal_allows_removal_even_across_restart(self):
        self.init()
        first = self.approved(EVENTS[1])
        second = self.approved(EVENTS[2], derived=True)
        self.now -= 7200
        p = self.open()
        with self.assertRaisesRegex(ValueError, "Zegar"):
            p.predict((0, 3, 0))
        result = p.revoke(first, confirm=True)
        self.assertEqual(result["removed"], 2)
        self.assertNotIn(second, p.path.read_text("utf8"))
        self.now += 7200
        self.assertEqual(self.open().predict((0, 3, 0)), 6)

    def test_interrupt_and_stale_handle(self):
        p = self.init()
        stale = self.open()
        q = p.propose(EVENTS[1], confirm=True)
        with self.assertRaisesRegex(ValueError, "ponownie"):
            stale.propose(EVENTS[2], confirm=True)
        report = p.compare(q["id"], confirm=True)
        with patch("aim_lang.chat.memory.os.replace", side_effect=OSError("interrupted")), self.assertRaises(OSError):
            p.activate(report["receipt"])
        self.assertEqual(self.open().status()["active"], "N0")
        self.assertFalse(gen._lock(p.path).exists())
        self.open().revoke(q["id"], confirm=True)
        with self.assertRaises(ValueError):
            self.open().activate(report["receipt"])

    def test_process_exit_before_replace_keeps_old_model_and_permits_withdrawal(self):
        p = self.init()
        q = p.propose(EVENTS[1], confirm=True)
        report = p.compare(q["id"], confirm=True)
        # Osobny proces kończy się po fsync pliku tymczasowego, przed atomową podmianą.
        code = """
import os
import sys
from aim_lang.learn import generations as gen
project = gen.Project(sys.argv[1], clock=lambda: 1800000000)
def stop(before, after):
    os._exit(37)
os.replace = stop
project.activate(sys.argv[2])
"""
        child = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code,
                                str(self.folder), report["receipt"]], cwd=Path(gen.__file__).parents[2],
                               timeout=60, capture_output=True)
        self.assertEqual(child.returncode, 37, child.stderr)
        self.assertTrue(gen._lock(p.path).is_file())
        self.assertEqual(p.path.read_bytes(), p.raw)
        self.now -= 7200
        after = self.open()
        self.assertFalse(gen._lock(p.path).exists())
        self.assertEqual(after.status()["active"], "N0")
        self.assertEqual(after.revoke(q["id"], confirm=True)["rows"], [])
        self.assertNotIn(q["id"].encode(), p.path.read_bytes())

    def test_active_writer_blocks_export_and_foreign_lock_survives(self):
        p = self.init()
        with gen._transaction(p.path, writing=True):
            with self.assertRaisesRegex(ValueError, "Inna sesja"):
                p.export(self.root/"saved.onnx", confirm=p.status()["revision"])
        self.assertFalse((self.root/"saved.onnx").exists())
        path = gen._lock(p.path)
        path.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "Obca blokada"):
            self.open()
        self.assertEqual(path.read_bytes(), b"other")

    def test_private_expiration_removes_descendants_and_keeps_unrelated_learning_opt_in(self):
        p = self.init(simulator=False, ttl_days=1)
        controls = [(*x, simulator(x)) for x in ORDERS]
        first = p.propose(EVENTS[1], confirm=True)
        report = p.compare(first["id"], confirm=True, checks=controls)
        p.activate(report["receipt"], checks=controls)
        self.now += 60
        second = p.propose(EVENTS[2], derived=True, confirm=True)
        report = p.compare(second["id"], confirm=True, checks=controls)
        p.activate(report["receipt"], checks=controls)
        third = p.propose(EVENTS[3], confirm=True)
        old_receipt = p.compare(third["id"], confirm=True, checks=controls)["receipt"]
        self.now += gen.DAY - 60
        p = self.open()
        self.assertEqual(p.status()["active"], "N0")
        self.assertEqual([r["id"] for r in p.status()["rows"]], [third["id"]])
        self.assertNotIn(second["id"].encode(), p.path.read_bytes())
        self.assertIsNone(p.status()["pending"])
        with self.assertRaises(ValueError):
            p.activate(old_receipt, checks=controls)

    def test_private_control_file_cannot_reuse_one_order_for_full_census(self):
        p = self.init(simulator=False)
        q = p.propose(EVENTS[1], confirm=True)
        repeated = [EVENTS[1]] * 342
        with self.assertRaises(ValueError):
            p.compare(q["id"], confirm=True, checks=repeated)
        conflict = [(*x, simulator(x) + int(x == (0, 3, 0))) for x in ORDERS]
        r = p.compare(q["id"], confirm=True, checks=conflict)
        self.assertIn("measurement_conflict", r["blocks"])
        self.assertFalse(r["eligible"])

    def test_caps_and_invalid_specs(self):
        for bad in (DEFAULT.replace("confirm", "auto"), DEFAULT.replace("step", "my_model"),
                    DEFAULT.replace("64,", "65,"), DEFAULT.replace("rounds 3", "rounds 17"),
                    DEFAULT.replace("2, 2", "0, 2"), DEFAULT + " export"):
            with self.assertRaises(ValueError):
                parse(bad)
        p = self.init(declaration=DEFAULT.replace("65536", "1"))
        with self.assertRaisesRegex(ValueError, "delta_bytes"):
            p.propose(EVENTS[1], confirm=True)
        self.assertEqual(p.status()["rows"], [])

    def test_limits_and_shape_checked_by_host_and_model(self):
        self.assertEqual(step((9, 1, 9, 0), (1, 1, 0, 2))[1], (8, 1, 9, 0))
        for bad in ((0, 0, 0, 0), (7, 0, 0, 9), (0, 2, 0, 19), (1, 1, 1, True)):
            with self.assertRaises(ValueError):
                step((2, 2, 2, 0), bad)
        with self.assertRaises(ValueError):
            step((2, 2, 2, 0), EVENTS[1], extend=True)
        with patch.object(gen, "LIMIT_SECONDS", -1):
            p = self.init()
            q = p.propose(EVENTS[1], confirm=True)
            with self.assertRaisesRegex(ValueError, "czasu"):
                p.compare(q["id"], confirm=True)

    def test_modified_history_or_old_report_cannot_be_loaded(self):
        p = self.init()
        q = p.propose(EVENTS[1], confirm=True)
        report = p.compare(q["id"], confirm=True)
        history = p.path.read_bytes()
        p.path.write_bytes(history.replace(b'"rounds":0', b'"rounds":1'))
        with self.assertRaises(ValueError):
            self.open()
        p.path.write_text(json.dumps(report), encoding="utf8")
        with self.assertRaises(ValueError):
            self.open()

    def test_new_feature_needs_observation_compilation_verification_and_approval(self):
        p = self.init(declaration=DEFAULT.replace("[2, 2, 2]", "[2, 3, 4]"))
        q = p.propose((1, 1, 1, 10), confirm=True, extend=True)
        r = p.compare(q["id"], confirm=True)
        self.assertEqual(r["candidate"], (2, 3, 4, 1))
        self.assertEqual(r["diff"]["changed_decisions"], 3)
        self.assertEqual(r["census"]["after"], 0)
        self.assertEqual(p.predict((1, 3, 1)), 15)
        p.activate(r["receipt"])
        self.assertEqual(p.predict((1, 3, 1)), 16)

    def test_cli_and_export_permissions(self):
        parser = ArgumentParser()
        gen.register(parser.add_subparsers(dest="command"))

        def call(action, *args):
            with redirect_stdout(StringIO()) as output:
                rc = gen.command(parser.parse_args(["generation", action, str(self.folder), *args, "--json"]))
            self.assertEqual(rc, 0)
            return json.loads(output.getvalue())

        state = call("init", "--simulator")
        target = self.root/"learned.safetensors"
        q = call("propose", "0", "3", "0", "9", "--confirm")
        r = call("compare", q["id"], "--confirm")
        call("activate", "--confirm", r["receipt"])
        with self.assertRaises(ValueError):
            call("export", str(target), "--confirm", state["revision"])
        revision = call("status")["revision"]
        call("export", str(target), "--confirm", revision)
        self.assertEqual(Artifact.open(target).test(bytes([0, 3, 0])), b"\x09")
        with self.assertRaises(ValueError):
            call("export", str(target), "--confirm", revision)
        self.assertNotIn(q["id"].encode(), target.read_bytes())
