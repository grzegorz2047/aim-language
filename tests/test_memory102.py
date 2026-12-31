"""AIM 10.2. Dziennik operatora i próba N+1, bez uczestników ani ruchu sieciowego."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.chat.session import Chat
from aim_lang.chat.model import ENGINES, RULES, Version, WORDS
from aim_lang.chat.memory import DAY
from aim_lang.chat.candidate import Limits, separate_words


class Candidate(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name) / "profil.json"
        self.now = 1_800_000_000
        self.chat = self.open()

    def open(self):
        return Chat(profile=self.path, project="wyjazdy", ttl_days=1, clock=lambda: self.now)

    def grant(self, word="kima", field="nocleg"):
        self.chat.send(f"Czy {word} w Gdańsku?")
        reply = self.chat.send("/przyklad " + field)
        self.assertIn(f"„{word}” → pole {field}", reply)
        self.assertIn("Dodano przykład", self.chat.send("/zgoda"))
        return self.chat.profile.rows("grant")[-1]["id"]

    def test_explicit_fragment_only_and_separate_approvals(self):
        chat = self.chat
        for line in ["Gdańsk kima", "/przyklad nocleg", "/przyjmij",
                     "Gdańsk kima", "/ucz nocleg", "/zgoda",
                     "Gdańsk kima", "/przyklad nocleg", "OK", "/zgoda"]:
            chat.send(line)
        self.assertFalse(self.path.exists())
        with self.assertRaisesRegex(ValueError, "Brak przykładów"):
            chat.build_candidate()
        grant = self.grant()
        stored = self.path.read_text("utf8")
        for forbidden in ["Czy", "Gdańsku", "gdansk", "Fala", "08:15"]:
            self.assertNotIn(forbidden, stored)
        row, = self.open().profile.rows("grant")
        self.assertEqual((row["word"], row["label"], row["version"], row["origin"]),
                         ("kima", 3, chat.model.key, "operator"))
        self.assertIn(grant, self.open().send("/zgody"))
        self.assertIn("Nie znam", chat.ask("Toruń kima"))
        chat.send("Gdańsk kima")
        self.assertIn("już", chat.send("/ucz powrot"))
        self.assertIsNone(chat.pending)

    def test_shadow_never_promoted_and_both_formats_checked(self):
        self.grant()
        self.grant("zawijamy", "powrot")
        before = self.path.read_bytes()
        chat = self.open()
        active = chat.model
        report = chat.build_candidate()
        self.assertIs(chat.model, active)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(chat.candidate.parent_key, active.key)
        self.assertEqual(report["training"], {"count": 2, "fixed": 2, "broken": 0, "refused": [2, 0]})
        self.assertEqual(report["controls"]["broken"], 0)
        self.assertEqual(report["controls"]["count"], len(WORDS)*3)
        self.assertFalse(report["promotion"])
        self.assertEqual(report["participants"], 0)
        for engine in ENGINES:
            self.assertEqual(chat.candidate.classify({"kima"}, engine=engine), 3)
            self.assertEqual(chat.candidate.classify({"zawijamy"}, engine=engine), 2)
            self.assertGreaterEqual(report["candidate"]["p95_ns"][engine], 0)
        self.assertGreater(report["counted_bytes"], report["active"]["bytes"])
        self.assertIn("p95", chat.send("/raport"))
        chat.ask("Wyjazd do Gdańska?")
        self.assertIn("Hostel", chat.send("/proba Kima w Toruniu?"))
        self.assertIn("Peron 3", chat.ask("A skąd?"))
        self.assertIn("Nie znam", chat.ask("Kima w Toruniu?"))
        self.assertIn("zablokowany", chat.send("/awans"))
        self.assertEqual(chat.model.key, self.open().model.key)
        with self.assertRaisesRegex(ValueError, "Brak nowych"):
            chat.build_candidate()

    def test_withdrawal_purges_word_disables_candidate_and_resists_undo(self):
        chat = self.chat
        eid = self.grant()
        self.grant("meta", "miejsce")
        chat.build_candidate()
        chat.send("/wycofaj " + eid)
        self.assertIsNone(chat.candidate)
        self.assertIsNone(chat.report)
        self.assertNotIn("kima", self.path.read_text("utf8"))
        self.assertIn("wycofanie", chat.send("/zgody"))
        self.assertIn(eid, chat.send("/zgody"))
        chat.send("/cofnij")
        again = self.open()
        again.build_candidate()
        self.assertNotIn("kima", again.candidate.names)
        self.assertIn("meta", again.candidate.names)
        self.now += DAY
        self.assertIsNone(again.candidate)
        self.assertNotIn("meta", self.path.read_text("utf8"))

    def test_stale_grant_after_active_lesson_and_frozen_rules(self):
        self.grant()
        chat = self.chat
        with patch.dict(RULES, version="obca"):
            with self.assertRaisesRegex(ValueError, "reguła"):
                chat.build_candidate()
        for line in ["Torun zawijamy", "/ucz powrot", "/przyjmij"]:
            chat.send(line)
        with self.assertRaisesRegex(ValueError, "wersja zgody"):
            chat.build_candidate()
        self.assertIsNone(chat.candidate)
        self.assertIn("17:20", chat.ask("Gdańsk zawijamy"))

    def test_no_external_source_no_paraphrase_leakage(self):
        chat = self.chat
        chat.ask("Kima w Toruniu?")
        chat.send("/przyklad nocleg")
        chat.send("/zgoda")
        self.assertFalse(self.path.exists())
        self.grant()
        chat.profile._data["items"][0]["origin"] = "document"
        with self.assertRaisesRegex(ValueError, "Źródło"):
            chat.build_candidate()
        for variant in ["KIMA!", "A gdzie kima w Toruniu?", "Czy kímą?"]:
            with self.assertRaisesRegex(ValueError, "Przeciek"):
                separate_words(["kima"], [variant])
        separate_words(["kima"], ["Nocleg w Toruniu?"])

    def test_limits_interruptions_and_failed_guard_leave_n_untouched(self):
        chat = self.chat
        self.grant()
        self.grant("meta", "miejsce")
        active, before = chat.model, self.path.read_bytes()
        for budget in [Limits(rounds=2), Limits(rounds=0), Limits(examples=1),
                       Limits(payload_bytes=20), Limits(seconds=float("nan")), Limits(seconds=0)]:
            with self.assertRaisesRegex(ValueError, "limit"):
                chat.build_candidate(budget)
        with patch("aim_lang.chat.candidate.monotonic", side_effect=[1000, 1006]):
            with self.assertRaisesRegex(ValueError, "limit czasu"):
                chat.build_candidate()
        with self.assertRaisesRegex(ValueError, "przerwana"):
            chat.build_candidate(cancelled=lambda: True)
        with patch.object(Version, "with_words", return_value=active):
            with self.assertRaisesRegex(ValueError, "historia"):
                chat.build_candidate()
        self.assertIs(chat.model, active)
        self.assertIsNone(chat.candidate)
        self.assertIsNone(chat.report)
        self.assertEqual(before, self.path.read_bytes())

    def test_interrupted_write_never_publishes_lesson_or_partial_grant(self):
        chat = self.chat
        self.grant()
        before, base = self.path.read_bytes(), chat.model
        for action, confirmation in [("/ucz powrot", "/przyjmij"), ("/przyklad miejsce", "/zgoda")]:
            chat.send("Gdańsk zawijamy")
            chat.send(action)
            with patch("aim_lang.chat.memory.os.replace", side_effect=OSError("przerwanie")):
                with self.assertRaises(OSError):
                    chat.send(confirmation)
            self.assertIs(chat.model, base)
            self.assertEqual(before, self.path.read_bytes())
            self.assertEqual(list(self.path.parent.iterdir()), [self.path])
            self.assertEqual(len(self.open().profile.rows("grant")), 1)


if __name__ == "__main__":
    unittest.main()
