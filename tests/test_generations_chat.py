from pathlib import Path
import tempfile
import unittest

from aim_lang.learn.generations import Project
from aim_lang.learn.generations_chat import Chat, advise
from examples.roadmap13.paczki import EVENTS


class PackingChat(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.project = Project.create(Path(work.name)/"shop", simulator=True)

    def test_from_observation_to_two_explicit_consents_and_one_activation(self):
        chat = Chat(self.project)
        first = chat.send("Czy zdążę spakować trzy kruche paczki w osiem minut?")
        self.assertEqual((first["estimate"], first["verdict"]), (6, "UNKNOWN"))
        self.assertIn("Brak pomiarów", first["message"])
        question = chat.send("Zajęło mi dziewięć minut.")
        self.assertEqual(question["event"], (0, 3, 0, 9))
        self.assertEqual(self.project.status()["rows"], [])
        chat.send("Tak, sprawdź poprawkę.")
        self.assertEqual(self.project.predict((0, 3, 0)), 6)
        response = chat.send("Pokaż, co się zmieni przy terminie 15 minut.")
        self.assertIn("26 z 342", response["message"])
        self.assertEqual(self.project.predict((0, 3, 0)), 6)
        receipt = response["comparison"]["receipt"]
        chat.send("/przyjmij " + receipt)
        self.assertEqual(self.project.predict((0, 3, 0)), 9)
        self.assertNotIn("Zajęło", self.project.path.read_text("utf8"))

    def test_ambiguous_confirmations_leave_no_measurement(self):
        c = Chat(self.project)
        for refusal in ("OK", "Tak, sprawdź poprawkę?", "/sprawdz?", "Nie, dziękuję.", "Tak"):
            c.send("pomiar 0 3 0 9")
            c.send(refusal)
            c.send("/sprawdz")
        self.assertFalse(self.project.status()["rows"])

    def test_mixed_first_measurement_prefers_single_kind(self):
        self.assertEqual(advise(EVENTS[:1])["question"]["order"], (0, 1, 0))

    def test_question_and_extension_with_exact_clock(self):
        r = advise(EVENTS)
        self.assertEqual((r["yes"], r["no"], r["unknown"]), (46, 290, 6))
        self.assertEqual(r["question"]["order"], (1, 1, 1))
        self.assertEqual(r["question"]["interval"], [9, 12])
        self.assertEqual(r["interval"], [15, 18])
        full = advise(EVENTS+((1, 1, 1, 10),))
        self.assertEqual(full["verdict"], "NO")
        self.assertTrue(full["extension"])
        self.assertEqual(full["bonuses"], [1])
        self.assertIsNone(full["question"])
        self.assertFalse(advise(EVENTS+((1, 1, 1, 10),), current_bonus=1)["extension"])

    def test_timer_uncertainty_wrong_source_and_underestimate(self):
        r = advise(EVENTS, tolerance=1)
        self.assertEqual((r["hypotheses"], r["unknown"]), (12, 38))
        self.assertEqual(r["question"]["order"], (6, 1, 1))
        unreliable = advise(EVENTS+((1, 1, 1, 8),), tolerance=1)
        self.assertEqual(unreliable["verdict"], "YES")
        self.assertEqual(unreliable["hypotheses"], 3)
        uncertain = advise(EVENTS, order=(1, 0, 0), scope="unknown")
        self.assertEqual(uncertain["unknown"], 342)
        self.assertIsNone(uncertain["question"])
        with self.assertRaisesRegex(ValueError, "minut"):
            advise([dict(event=(0, 3, 0, 9), unit="seconds")])

    def test_several_distinct_jobs_are_not_one_large_job(self):
        events = [dict(event=e, tolerance=0) for e in EVENTS] + [dict(event=[1, 1, 1, 10], tolerance=1)]
        self.assertIsNone(advise(events, tolerance=1)["question"])
        r = advise(events, tolerance=1, repeats=2)
        self.assertEqual(r["question"]["interval"], [18, 22])
        self.assertEqual(r["question"]["repeats"], 2)
        self.assertIsNone(advise(events, tolerance=1, repeats=2, minutes=21)["question"])
        self.assertIsNone(advise(events, tolerance=1, repeats=2, scope="process")["question"])
        twice = dict(event=[1, 1, 1, 20], tolerance=1, repeats=2)
        self.assertEqual(advise(events+[twice])["hypotheses"], 1)
        self.assertEqual(advise(events+[dict(twice, scope="process")])["hypotheses"], 3)
        self.assertEqual(advise(EVENTS+((1, 1, 1, 10),), order=(2, 2, 2))["interval"], [19, 19])

    def test_conflict_does_not_vacuously_guarantee_success(self):
        conflict = advise(EVENTS+((1, 1, 1, 10), (1, 1, 1, 9)))
        self.assertEqual((conflict["hypotheses"], conflict["verdict"]), (0, "CONFLICT"))
        self.assertEqual((conflict["yes"], conflict["no"], conflict["unknown"]), (0, 0, 342))

    def test_reject_out_of_domain_and_avoid_extra_write(self):
        for kw in (dict(tolerance=-1), dict(scope="n/a"), dict(repeats=17), dict(minutes=0),
                   dict(deadline=True), dict(order=(0, 0, 0))):
            with self.assertRaises(ValueError):
                advise([], **kw)
        chat = Chat(self.project, repeats=2)
        chat.send("seria 1 1 1 2 20")
        self.assertEqual(self.project.status()["rows"], [])
