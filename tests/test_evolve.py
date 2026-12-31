"""Consent, exact evidence, cold replay and executable exports (AIM 14.1–15.0)."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aim_lang.learn import diff
from aim_lang.learn import evolve as ev
from aim_lang.learn import evolve_model as model
from aim_lang.learn.generations import _serialize
from aim_lang.learn.generations_model import INDEX, ORDERS, execute, models

FIRST = (0, 3, 0, 9)
SECOND = (0, 0, 2, 8)
BLOCKED = (0, 4, 3)
CHANGED = (0, 4, 2)
SAMPLE = ["reading1", *CHANGED, 20, "min"]


class ProjectCase(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.folder = self.root / "sklep"
        self.now = 1800000000

    def init(self, **kw):
        return ev.Project.create(self.folder, clock=lambda: self.now, **kw)

    def fresh(self):
        return ev.Project(self.folder, clock=lambda: self.now)

    def propose(self, event=FIRST):
        return self.fresh().propose(event, unit="min", confirm=True)["id"]

    def review(self, token, **kw):
        return self.fresh().review(token, confirm=True, **kw)

    def activate(self, report):
        return self.fresh().activate(confirm=report["receipt"], replace=True)

    def cli(self, *args, expected=0):
        parser = ArgumentParser()
        commands = parser.add_subparsers(dest="command")
        ev.register(commands)
        diff.register(commands)
        parsed = parser.parse_args([*map(str, args), "--json"])
        with redirect_stdout(StringIO()) as output:
            result = (ev.command if parsed.command == "evolve" else diff.command)(parsed)
        self.assertEqual(result, expected)
        return json.loads(output.getvalue())


class Consent141(ProjectCase):
    def test_one_off_no_record_proposal_and_shadow_never_change_active(self):
        p = self.init()
        original = p.path.read_bytes()
        corrected = p.correct((*CHANGED, 1200), unit="s")
        self.assertFalse(corrected["fits"])
        self.assertFalse(corrected["saved"])
        with self.assertRaises(ValueError):
            p.propose(FIRST, unit="min")
        self.assertEqual(original, p.path.read_bytes())
        q = p.propose(FIRST, unit="min", confirm=True)
        self.assertEqual(q["proposed"], [2, 3, 2, 0])
        self.assertEqual(q["active"], "N0")
        before = p.path.read_bytes()
        info = self.fresh().predict(CHANGED, shadow=True)
        self.assertTrue(info["fits"])
        self.assertNotIn("shadow", self.fresh().predict(CHANGED))
        self.assertFalse(info["shadow"]["proposed"])
        self.assertEqual(before, p.path.read_bytes())
        with self.assertRaises(ValueError):
            p.review(q["id"])
        with self.assertRaises(ValueError):
            p.measure(q["id"], SAMPLE)
        with self.assertRaises(ValueError):
            p.propose(SECOND, unit="min", confirm=True)

    def test_pause_resume_and_separate_projects(self):
        p = self.init()
        q = p.propose(FIRST, unit="min", confirm=True)["id"]
        report = p.review(q, checks=[SAMPLE], measured_only=True, confirm=True)
        other = ev.Project.create(self.root/"dom", clock=lambda:self.now)
        with self.assertRaises(ValueError):
            other.measure(q, SAMPLE, confirm=True)
        with self.assertRaises(ValueError):
            other.activate(confirm=report["receipt"], replace=True)
        p.pause()
        self.assertTrue(self.fresh().status()["paused"])
        self.assertTrue(p.predict(CHANGED)["fits"])
        self.assertFalse(p.correct((*CHANGED, 20), unit="min")["fits"])
        for task in (lambda: p.resume(), lambda: p.predict(CHANGED, shadow=True), p.diff,
                     lambda: p.measure(q, SAMPLE, confirm=True), lambda: p.review(q, confirm=True)):
            with self.assertRaises(ValueError):
                task()
        p.resume(confirm=True)
        self.assertFalse(p.status()["reviewed"])
        with self.assertRaises(ValueError):
            self.activate(report)

    def test_unit_bounds_and_repeat_training(self):
        p = self.init()
        for event, unit in [(FIRST, ""), (FIRST, "h"), ((0, 0, 0, 1), "min"),
                            ((0, 3, 0, True), "s"), ((0, 3, 0, 550), "s"),
                            ((7, 0, 0, 9), "min"), ((0, 3, 0, 0), "s")]:
            with self.subTest(event=event, unit=unit), self.assertRaises(ValueError):
                p.propose(event, unit=unit, confirm=True)
        for t in (14, 15, 16):
            with self.assertRaisesRegex(ValueError, "drugi"):
                p.propose((0, 3, 0, t), unit="min", confirm=True)
        with self.assertRaisesRegex(ValueError, "Niezgodne"):
            p.propose((0, 3, 0, 15), unit="min", repeat=16, confirm=True)
        p.propose((0, 3, 0, 900), unit="s", repeat=900, confirm=True)
        self.assertEqual(p.diff()["step"], [0, 3, 0, 900, "s", 900])

    def test_profile_shape_checksum_location_and_foreign_locks(self):
        p = self.init()
        other = self.root/"kopia"
        shutil.copytree(p.folder, other)
        with self.assertRaises(ValueError):
            ev.Project(other)
        lock = ev._lock(p.path)
        lock.write_bytes(b"foreign")
        with self.assertRaisesRegex(ValueError, "Obca"):
            self.fresh()
        self.assertEqual(lock.read_bytes(), b"foreign")
        lock.unlink()
        p.path.write_bytes(p.raw.replace(b'"deadline":15', b'"deadline":17'))
        with self.assertRaises(ValueError):
            self.fresh()
        for change in (dict(schema="generation.packing/1"), dict(extra=True), dict(deadline=True)):
            p.path.write_bytes(_serialize(dict(p.data, **change)))
            with self.assertRaises(ValueError):
                self.fresh()


class Comparison142(ProjectCase):
    def test_recommendation_minutes_and_exception_witness(self):
        p = self.init(simulator=True)
        q = self.propose()
        before = p.path.read_bytes()
        d = self.fresh().diff()
        self.assertEqual((d["checked"], d["changed_minutes"], d["changed_decisions"]), (342, 294, 26))
        self.assertIsNone(d["receipt"])
        self.assertEqual(d["next"]["order"], list(CHANGED))
        self.assertEqual(d["hypothesis"]["orders"], [])
        self.assertEqual(d["rows"][INDEX[CHANGED]]["effects"], {"b": 4})
        self.assertEqual(p.path.read_bytes(), before)
        r = self.review(q, simulate=True)
        self.assertEqual(r["schema"], "aim.evolve.report/2")
        self.assertTrue(r["eligible"])
        self.assertEqual((r["accepted"], len(r["controls"]), r["counts"]["keep"]), (25, 29, 1))
        self.assertEqual(r["hypothesis"]["orders"], [list(CHANGED), list(BLOCKED)])
        self.assertIsNone(r["next"])
        self.assertEqual(r["rows"][INDEX[BLOCKED]]["state"], "keep")
        self.assertEqual(r["rows"][INDEX[BLOCKED]]["readings"], 2)
        self.assertEqual(self.fresh().status()["active"], "N0")
        self.assertEqual(len(ev.summary(r).split("Kwit v2")), 2)

    def test_seconds_and_equal_repeats_are_compared_without_rounding(self):
        self.init()
        q = self.propose()
        p = self.fresh()
        for i, t in enumerate((839, 840, 900, 901, 960, 961)):
            x = [r for r in p.diff()["rows"] if r["state"] == "missing"][0]["order"]
            p.measure(q, [f"s{i}", *x, t, "s"], confirm=True)
            row = p.diff()["rows"][INDEX[tuple(x)]]
            if 840 <= t <= 960:
                self.assertEqual(row["state"], "repeat")
                second = [t//60, "min"] if t % 60 == 0 else [t, "s"]
                p.measure(q, [f"r{i}", *x, *second], confirm=True)
                row = p.diff()["rows"][INDEX[tuple(x)]]
            self.assertEqual(row["state"], "keep" if t <= 900 else "eligible")
        report = p.review(q, confirm=True)
        self.assertFalse(report["eligible"])
        self.assertEqual(len(report["controls"]), 10)
        self.assertEqual(report["controls"][0][-2:], [839, "s"])
        self.assertIn("incomplete_controls", report["blocks"])

    def test_extra_control_revokes_receipt_and_conflict_stays_out(self):
        self.init()
        token = self.propose()
        first = self.review(token, checks=[SAMPLE], measured_only=True)
        self.assertTrue(first["eligible"])
        p = self.fresh()
        with self.assertRaisesRegex(ValueError, "Powtórzony"):
            p.measure(token, SAMPLE, confirm=True)
        p.measure(token, ["other", *CHANGED, 14, "min"], confirm=True)
        self.assertFalse(p.status()["reviewed"])
        with self.assertRaises(ValueError):
            self.activate(first)
        conflict = self.review(token, measured_only=True)
        self.assertEqual(conflict["counts"]["conflict"], 1)
        self.assertFalse(conflict["eligible"])
        self.assertIsNone(conflict["receipt"])

    def test_measurement_without_independent_control_never_approves(self):
        p = self.init()
        token = self.propose((*CHANGED, 20))
        r = self.review(token, measured_only=True)
        self.assertEqual(r["accepted"], 0)
        self.assertIsNone(r["receipt"])
        self.assertEqual(r["rows"][INDEX[CHANGED]]["state"], "missing")
        with self.assertRaises(ValueError):
            self.review(token, simulate=True)
        r = self.review(token, checks=[["control", *CHANGED, 14, "min"]], measured_only=True)
        self.assertEqual(r["rows"][INDEX[CHANGED]]["state"], "conflict")
        self.assertIsNone(r["receipt"])
        self.assertTrue(p.path.exists())

    def test_limit_and_new_reviews_invalidate_receipt_other_deadline_only_previews(self):
        self.init(simulator=True)
        q = self.propose()
        previous = self.review(q, simulate=True)
        another = self.review(q)
        self.assertNotEqual(previous["receipt"], another["receipt"])
        with self.assertRaises(ValueError):
            self.activate(previous)
        partial = self.review(q, limit=341)
        self.assertIn("partial", partial["blocks"])
        self.assertIsNone(partial["receipt"])
        with self.assertRaises(ValueError):
            self.activate(another)
        full = self.review(q)
        before = self.fresh().raw
        other = self.review(q, deadline=20)
        self.assertIn("other_deadline", other["blocks"])
        self.assertIsNone(other["receipt"])
        self.assertEqual(before, self.fresh().raw)
        self.assertEqual(self.activate(full)["active"], "N1")

    def test_second_reading_respects_threshold_side(self):
        self.init()
        token = self.propose()
        def verify(seconds):
            return self.review(token, checks=[[f"s{s}", *CHANGED, s, "s"] for s in seconds],
                               measured_only=True)
        self.assertTrue(verify([1300, 1301])["eligible"])
        self.assertEqual(verify([900, 901])["counts"]["conflict"], 1)
        self.fresh().revoke(token, confirm=True)
        with self.assertRaisesRegex(ValueError, "Niezgodne"):
            self.fresh().propose((0, 3, 0, 900), unit="s", repeat=901, confirm=True)
        self.fresh().propose((0, 3, 0, 900), unit="s", repeat=899, confirm=True)

    def test_cli_csv_json_compare_html_preview_inert_and_no_overwrite(self):
        f = self.folder
        self.cli("evolve", "init", f)
        q = self.cli("evolve", "propose", f, *FIRST, "--unit", "min", "--confirm")["id"]
        csv = self.root/"odczyt.csv"
        csv.write_text("id,a,b,c,value,unit\nprywatny,0,4,2,20,min\n", "utf-8-sig")
        r = self.cli("evolve", "review", f, q, "--confirm", "--checks", csv, "--measured-only")
        self.assertTrue(r["receipt"])
        path = self.root/"report.html"
        d = self.cli("diff", "--project", f, "--html", path)
        self.assertEqual(d["accepted"], 1)
        self.assertIsNone(d["receipt"])
        text = path.read_text("utf8")
        for value in (r["receipt"], "prywatny", q, "script", "http://", "https://"):
            self.assertNotIn(value, text)
        self.assertIn("20 min", text)
        with self.assertRaises(FileExistsError):
            ev.write_html(r, path)
        partial = self.cli("diff", "--project", f, "--limit", 5, expected=2)
        self.assertEqual(partial["checked"], 5)
        for raw in ("a,b,c,x,y,z\n", "id,a,b,c,value,unit\ns,a,4,2,20,min\n",
                    'id,a,b,c,value,unit\n"x,0,4,2,20,min\n'):
            csv.write_text(raw, "utf8")
            with self.assertRaises(ValueError):
                ev._read_checks(csv)


class Release150(ProjectCase):
    def test_invalidated_receipt_from_old_json_never_reactivates(self):
        p = self.init()
        q = self.propose()
        for action in ("pause", "review", "measure"):
            r = self.review(q, measured_only=True, checks=[SAMPLE] if action == "pause" else [])
            original = p.path.read_bytes()
            if action == "pause":
                self.fresh().pause()
            elif action == "review":
                self.review(q)
            else:
                self.fresh().measure(q, ["conflict", *CHANGED, 12, "min"], confirm=True)
                self.fresh().pause()
            p.path.write_bytes(original)
            with self.assertRaisesRegex(ValueError, "Unieważniony"):
                self.activate(r)
            self.assertFalse(self.fresh().status()["reviewed"])

    def test_clock_jump_recovery_and_stale_window_can_withdraw(self):
        p = self.init()
        q = self.propose()
        self.activate(self.review(q, checks=[SAMPLE], measured_only=True))
        old = self.fresh()
        version = old.predict(CHANGED)["revision"]
        self.fresh().pause()
        self.assertEqual(old.revoke(q, confirm=True)["active"], "N0")
        self.assertNotEqual(version, old.predict(CHANGED)["revision"])
        old.resume(confirm=True)
        self.propose()
        self.now += 9 * 365 * ev.DAY
        self.assertIsNone(self.fresh().status()["pending"])
        self.now -= 9 * 365 * ev.DAY
        p = self.fresh()
        self.assertFalse(p.status()["ready"])
        with self.assertRaises(ValueError):
            p.reset_clock()
        self.assertEqual(p.reset_clock(confirm=True)["active"], "N0")
        self.assertTrue(p.predict(CHANGED)["fits"])
        self.propose()
        self.assertIsNone(self.fresh().reset_clock(confirm=True)["pending"])

    def test_partial_scope_changes_only_measured_decision_and_never_minutes(self):
        self.init()
        q = self.propose()
        r = self.review(q, checks=[SAMPLE], measured_only=True)
        self.assertEqual(r["accepted"], 1)
        with self.assertRaisesRegex(ValueError, "replace"):
            self.fresh().activate(confirm=r["receipt"])
        with self.assertRaises(ValueError):
            self.fresh().activate(confirm=q, replace=True)
        result = self.activate(r)
        self.assertEqual(result["verification"]["checked_per_format"], 342*256)
        self.assertEqual(result["switched"], 1)
        p = self.fresh()
        self.assertEqual(p.status()["active"], "N1")
        self.assertFalse(p.predict(CHANGED)["fits"])
        self.assertTrue(p.predict(BLOCKED)["fits"])
        self.assertTrue(p.predict(CHANGED, deadline=14)["fits"])
        with self.assertRaises(ValueError):
            self.activate(r)
        self.assertTrue(p.diff()["archived"])

    def test_untrusted_receipt_tampering_and_two_format_verification(self):
        self.init()
        q = self.propose()
        r = self.review(q, checks=[SAMPLE], measured_only=True)
        p = self.fresh()
        # Even with a new outer checksum, changed evidence must not authorize the same version.
        p.data["pending"]["controls"][0][-2] += 1
        p.path.write_bytes(_serialize(p.data))
        with self.assertRaisesRegex(ValueError, "Powtórzone"):
            self.activate(r)
        p.path.write_bytes(p.raw)
        code, wrong = model.assemble(15, model.initial(15))
        with patch.object(ev, "assemble", return_value=(code, wrong)), self.assertRaisesRegex(ValueError, "program"):
            self.activate(r)
        expected = model.initial(15)
        expected[INDEX[CHANGED]] = False
        _, right = model.assemble(15, expected)
        with self.assertRaisesRegex(ValueError, "Niezgodne porty"):
            model.verify_program((right[0], wrong[1]), 15, expected)
        self.assertEqual(self.fresh().status()["active"], "N0")

    def test_n0_n1_n2_full_decisions_export_revoke_restore_and_stale_handle(self):
        self.init(simulator=True)
        q1 = self.propose()
        r1 = self.review(q1, simulate=True)
        first = self.activate(r1)
        self.assertEqual(first["switched"], 25)
        q2 = self.propose(SECOND)
        r2 = self.review(q2, simulate=True)
        self.assertEqual(r2["before_weights"], r1["candidate_weights"])
        self.assertEqual(r2["changed_decisions"], 24)
        self.assertTrue(r2["rows"][INDEX[BLOCKED]]["masked"])
        self.assertEqual(r2["rows"][INDEX[BLOCKED]]["state"], "keep")
        second = self.activate(r2)
        self.assertEqual((second["active"], second["switched"]), ("N2", 23))
        p = self.fresh()
        self.assertTrue(p.predict(BLOCKED)["fits"])
        dest = self.root/"export"
        with self.assertRaises(ValueError):
            p.export(dest, confirm=first["revision"])
        out = p.export(dest, confirm=second["revision"])
        self.assertEqual(out["hashes"], p.verify(dest)["hashes"])
        with self.assertRaises(FileExistsError):
            p.export(dest, confirm=second["revision"])
        pair = tuple((dest/("deadline."+ext)).read_bytes() for ext in ("safetensors", "onnx"))
        self.assertEqual(pair, model.compile_pair((dest/"deadline.aim").read_text("utf8")))
        for raw in pair:
            self.assertNotIn(q1.encode(), raw)
            self.assertNotIn(q2.encode(), raw)
        programs = models(pair)
        # Reconstruct the expected decisions independently of the selection algorithm.
        def reference(order):
            old = 2*sum(order) <= 15
            a, b, c = order
            for estimate in (2*a+3*b+2*c, 2*a+3*b+3*c):
                choice = estimate <= 15
                if choice == (model.special(order) <= 15):
                    old = choice
            return old
        rows = [(*x, 15) for x in ORDERS]
        got = execute(programs, rows, 1)[:, 0]
        self.assertEqual(got.tolist(), list(map(reference, ORDERS)))
        self.assertEqual(int(np.count_nonzero(got != model.initial(15))), 48)
        other = self.fresh()
        old = p.path.read_bytes()
        removed = p.revoke(q1, confirm=True)
        self.assertEqual((removed["removed"], removed["active"]), (2, "N0"))
        with self.assertRaisesRegex(ValueError, "ponownie"):
            other.predict(CHANGED)
        new_raw = p.path.read_bytes()
        self.assertNotIn(q1.encode(), new_raw)
        self.assertNotIn(q2.encode(), new_raw)
        self.assertNotIn(r1["receipt"].encode(), new_raw)
        # Old profile JSON restored in the same project cannot resurrect a withdrawn stage.
        p.path.write_bytes(old)
        self.assertEqual(self.fresh().status()["active"], "N0")
        self.assertTrue(self.fresh().predict(CHANGED)["fits"])
        with self.assertRaises(ValueError):
            self.fresh().verify(dest)
        self.assertEqual((dest/"deadline.onnx").read_bytes(), pair[1])

    def test_expiry_during_activation_and_clock_rollback(self):
        self.init(ttl_days=1)
        q = self.propose()
        r = self.review(q, checks=[SAMPLE], measured_only=True)
        self.now -= 30
        with self.assertRaisesRegex(ValueError, "Zegar"):
            self.activate(r)
        self.assertFalse(self.fresh().status()["ready"])
        self.fresh().revoke(q, confirm=True)
        self.now += 30
        self.assertIsNone(self.fresh().status()["pending"])
        q = self.propose()
        r = self.review(q, checks=[SAMPLE], measured_only=True)
        def expire(*args):
            self.now += ev.DAY
            return {}
        with patch.object(ev, "verify_program", side_effect=expire), self.assertRaises(ValueError):
            self.activate(r)
        self.assertIsNone(self.fresh().status()["pending"])
        self.assertEqual(self.fresh().status()["active"], "N0")

    def test_failed_write_preserves_state_and_withdrawal_marker(self):
        p = self.init()
        q = self.propose()
        r = self.review(q, checks=[SAMPLE], measured_only=True)
        before = p.path.read_bytes()
        with patch("aim_lang.chat.memory.os.replace", side_effect=OSError("interrupted")), self.assertRaises(OSError):
            self.activate(r)
        self.assertEqual(p.path.read_bytes(), before)
        self.assertFalse(ev._lock(p.path).exists())
        self.assertEqual(self.fresh().status()["active"], "N0")
        self.activate(r)
        with patch("aim_lang.chat.memory.os.replace", side_effect=OSError("interrupted")), self.assertRaises(OSError):
            self.fresh().revoke(q, confirm=True)
        self.assertEqual(self.fresh().status()["active"], "N0")
        self.assertNotIn(q.encode(), p.path.read_bytes())

    def test_real_process_termination_before_swap_then_replay(self):
        p = self.init()
        q = self.propose()
        r = self.review(q, checks=[SAMPLE], measured_only=True)
        old = p.path.read_bytes()
        code = """
import os, sys
from aim_lang.learn.evolve import Project
p = Project(sys.argv[1], clock=lambda: 1800000000)
os.replace = lambda before, after: os._exit(37)
p.activate(confirm=sys.argv[2], replace=True)
"""
        child = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code,
                                str(self.folder), r["receipt"]], cwd=Path(ev.__file__).parents[2],
                               env=dict(os.environ, PYTHONHASHSEED="45"), capture_output=True, timeout=90)
        self.assertEqual(child.returncode, 37, child.stderr)
        self.assertTrue(ev._lock(p.path).is_file())
        self.assertEqual(p.path.read_bytes(), old)
        self.assertEqual(self.fresh().status()["active"], "N0")
        self.assertFalse(ev._lock(p.path).exists())
        self.assertEqual(self.activate(r)["active"], "N1")


if __name__ == "__main__":
    unittest.main()
