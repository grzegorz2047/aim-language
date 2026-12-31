"""Regresje z przeglądu Claude'a #582. Pracujemy na znanych wersjach własnych profili."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.chat.session import Chat
from aim_lang.chat.memory import DAY, REMOVED_VERSION, Profile


class ForgetTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name, "profil.json")
        self.lock = self.path.with_name(self.path.name + ".lock")
        self.now = 1_800_000_000
        self.chat = self.open()

    def open(self):
        return Chat(profile=self.path, project="lato", ttl_days=1, clock=lambda: self.now)

    def learn(self, word, *, grant=False):
        self.chat.send(f"Kiedy {word} z Gdańska?")
        self.chat.send("/przyklad powrot" if grant else "/ucz powrot")
        self.assertIn(" ID ", self.chat.send("/zgoda" if grant else "/przyjmij"))
        return self.chat.profile.rows()[-1]["id"]

    def pin(self):
        self.chat.send("/domyslny Toruń")
        self.assertIn("ID", self.chat.send("/przyjmij"))

    def test_removed_word_and_its_versions_absent_from_survivors_and_legacy_profile(self):
        self.learn("kotwica")
        first = self.chat.model.key
        self.learn("zawijamy")
        second = self.chat.model.key
        self.learn("spadamy", grant=True)
        self.pin()
        self.chat.send("/zapomnij kotwica")
        for value in ["kotwica", first, second]:
            self.assertNotIn(value, self.path.read_text("utf8"))
        self.assertEqual([r["version"] for r in self.chat.profile.rows()], [REMOVED_VERSION]*3)
        self.assertIn("wersja źródłowa usunięta", self.chat.send("/pamiec"))
        self.assertIn("Bez zmiany wersji N", self.chat.send("/kandydat"))
        # W starszym zapisie przetrwały pierwotne identyfikatory źródłowe.
        data = json.loads(self.path.read_bytes())["profile"]
        for row, version in zip(data["items"], [first, second, second], strict=True):
            row["version"] = version
        self.path.write_bytes(Profile._serialize(data))
        reopened = self.open()
        self.assertEqual(reopened.model.lessons, self.chat.model.lessons)
        for value in [first, second]:
            self.assertNotIn(value, self.path.read_text("utf8"))
        self.assertIn("18:05", reopened.send("Kiedy zawijamy?"))

    def test_withdrawal_invalidates_grant_even_if_word_later_returns(self):
        eid = self.learn("kotwica")
        version = self.chat.model.key
        self.learn("zawijamy", grant=True)
        self.chat.send("/wycofaj " + eid)
        self.assertNotIn(version, self.path.read_text("utf8"))
        self.learn("kotwica")
        self.assertEqual(self.chat.model.key, version)
        self.assertIn("Bez zmiany wersji N", self.chat.send("/kandydat"))
        self.assertIn("Usunięto lekcję „kotwica”", self.chat.send("/cofnij"))

    def test_expiry_erases_version_references_on_restart(self):
        self.learn("kotwica")
        old = self.chat.model.key
        self.now += 60
        self.learn("inne")
        self.pin()
        self.now += DAY - 60
        chat = self.open()
        self.assertIn("inne", chat.model.names)
        for value in [old, "kotwica"]:
            self.assertNotIn(value, self.path.read_text("utf8"))
        self.assertIn("Brak", chat.send("/raport"))

    def test_unknown_tmp_or_lock_is_never_overwritten_or_removed(self):
        neighbor = self.path.with_name(self.path.name + ".tmp")
        neighbor.write_bytes(b"obcy plik")
        self.learn("kotwica")
        before = self.path.read_bytes()
        os.link(neighbor, self.lock)
        with self.assertRaisesRegex(ValueError, "zablokowany"):
            self.chat.send("/cofnij")
        with self.assertRaises(ValueError):
            self.open()
        self.assertEqual(before, self.path.read_bytes())
        self.assertEqual(self.lock.read_bytes(), b"obcy plik")
        self.lock.unlink()  # tylko dowiązanie utworzone powyżej przez test
        self.chat.send("/wyczysc")
        self.assertIn("Usunięto profil", self.chat.send("/usun profil"))
        self.assertEqual(neighbor.read_bytes(), b"obcy plik")
        self.assertFalse(self.path.exists())

    def test_new_lock_after_replace_belongs_to_a_different_writer(self):
        self.learn("kotwica")
        real_replace = os.replace

        def replace_and_create_new_lock(src, dst):
            real_replace(src, dst)
            self.lock.write_bytes(b"inny proces")

        with patch("aim_lang.chat.memory.os.replace", side_effect=replace_and_create_new_lock):
            self.chat.send("/cofnij")
        self.assertEqual(self.lock.read_bytes(), b"inny proces")
        self.assertNotIn("kotwica", self.path.read_text("utf8"))

    def test_abrupt_exit_before_link_or_replace_leaves_only_the_lock(self):
        code = (
            "import os, sys\n"
            "from aim_lang.chat.session import Chat\n"
            "chat = Chat(profile=sys.argv[1], project='lato', clock=lambda:1800000001)\n"
            "chat.send('Gdansk zawijamy')\n"
            "chat.send('/ucz powrot')\n"
            "os.link = os.replace = lambda *a: os._exit(9)\n"
            "chat.send('/przyjmij')\n"
        )
        for exists in (False, True):
            with self.subTest(existing_profile=exists):
                if exists:
                    self.pin()
                before = self.path.read_bytes() if exists else None
                run = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code, str(self.path)],
                                     cwd=Path(__file__).resolve().parents[1], timeout=60)
                self.assertEqual(run.returncode, 9)
                self.assertEqual(self.path.read_bytes() if self.path.exists() else None, before)
                self.assertIn(b"zawijamy", self.lock.read_bytes())
                with self.assertRaisesRegex(ValueError, "zablokowany"):
                    self.open()
                # Potwierdzony koniec procesu. Usuwamy wyłącznie jego znaną blokadę testową.
                self.lock.unlink()
                self.chat = self.open()
                self.chat.send("/wyczysc")
                self.assertIn("Usunięto profil", self.chat.send("/usun profil"))
                self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_trial_labels_its_own_source_but_keeps_operator_topic(self):
        self.learn("zawijamy", grant=True)
        self.chat.build_candidate()
        self.chat.send("Kiedy wyjazd do Gdańska?")
        self.assertIn("Toruń", self.chat.send("/proba Kiedy zawijamy z Torunia?"))
        self.assertTrue(self.chat.evidence_is_trial)
        self.assertEqual(self.chat.evidence.line, 3)
        proof = self.chat.send("/źródło")
        self.assertIn("Próba N+1", proof)
        self.assertIn("wiersz 3", proof)
        self.assertIn("Peron 3", self.chat.send("A skąd?"))
        self.assertFalse(self.chat.evidence_is_trial)
        self.assertEqual(self.chat.evidence.line, 2)
        self.chat.send("/proba nie nocleg")
        self.assertIsNone(self.chat.evidence)
        self.assertIn("Próba N+1 · Brak pola", self.chat.send("/źródło"))

    def test_default_does_not_replace_lost_topic_after_refusal(self):
        self.pin()
        self.assertIn("Fala", self.chat.send("Gdańsk nocleg"))
        self.assertNotIn("Źródło", self.chat.send("A nie nocleg?"))
        self.assertIn("O który", self.chat.send("Nocleg"))
        self.chat.send("/nowa")
        self.assertIn("Hostel", self.chat.send("Nocleg"))
        self.chat.send("Toruń i Gdańsk")
        self.assertIn("O który", self.chat.send("Powrót"))
        self.assertIn("Fala", self.chat.send("Gdańsk nocleg"))

    def test_ask_has_a_separate_topic_and_new_resets_both(self):
        self.chat.send("Wyjazd do Gdańska")
        self.assertIn("Hostel", self.chat.ask("Nocleg w Toruniu"))
        self.assertIn("17:20", self.chat.send("A powrót?"))
        self.assertIn("18:05", self.chat.ask("A powrót?"))
        self.chat.send("/nowa")
        self.assertIn("O który", self.chat.ask("A powrót?"))
        self.assertIn("O który", self.chat.send("A powrót?"))

    def test_clock_rollback_never_blocks_revocation(self):
        self.learn("kotwica")
        self.learn("zawijamy")
        grant = self.learn("ruszamyrazem", grant=True)
        self.now -= 7200
        self.chat = self.open()
        for command in ("/kandydat", "/przyjmij", "/zgoda", "/proba kotwica", "/ucz powrot"):
            self.assertIn("Zegar", self.chat.send(command))
        self.assertIn("kotwica", self.chat.send("/pamięć"))
        self.assertIn(grant, self.chat.send("/zgody"))
        self.assertIn("Zegar", self.chat.ask("/zapomnij kotwica"))
        self.assertIn(b"kotwica", self.path.read_bytes())
        self.chat.send("/zapomnij kotwica")
        self.assertNotIn(b"kotwica", self.path.read_bytes())
        self.chat.send("/wycofaj " + grant)
        self.assertNotIn(b"ruszamyrazem", self.path.read_bytes())
        self.chat.send("/cofnij")
        self.assertNotIn(b"zawijamy", self.path.read_bytes())
        self.assertIn("Zegar", self.chat.send("/kandydat"))

    def test_clock_rollback_requires_two_trusted_erase_commands(self):
        self.learn("kotwica")
        self.now -= 1
        self.chat = self.open()
        self.chat.send("/usun profil")
        self.assertTrue(self.path.exists())
        self.chat.send("/wyczysc")
        self.chat.ask("/usun profil")
        self.chat.send("/usun profil")
        self.assertTrue(self.path.exists())
        self.chat.send("/wyczysc")
        self.chat.send("/usun profil")
        self.assertFalse(self.path.exists())
        self.assertIn("Hostel", self.chat.send("Nocleg w Toruniu?"))

    def test_terminal_handles_clock_rollback_without_losing_erase_confirmation(self):
        from aim_lang.chat.session import _interactive
        from contextlib import redirect_stdout
        from io import StringIO
        self.learn("kotwica")
        self.now -= 7200
        transcript = StringIO()
        with patch("builtins.input", side_effect=["/pamiec", "/wyczysc", "/usun profil", "ab12", "/koniec"]), \
                patch("aim_lang.chat.session.secrets.token_hex", return_value="ab12"), redirect_stdout(transcript):
            _interactive(self.open())
        self.assertIn("Zegar", transcript.getvalue())
        self.assertIn("Usunięto profil", transcript.getvalue())
        self.assertFalse(self.path.exists())

    def test_clock_before_last_consent_blocks_current_and_restarted_session(self):
        self.learn("kotwica")
        before = self.path.read_bytes()
        self.now -= DAY * 20
        self.assertIn("Zegar", self.chat.send("Gdańsk kotwica"))
        reopened = self.open()
        self.assertIn("Zegar", reopened.ask("Gdańsk kotwica"))
        with self.assertRaisesRegex(ValueError, "Zegar"):
            _ = reopened.model
        self.assertEqual(before, self.path.read_bytes())
        self.now += DAY * 21
        self.assertNotIn("kotwica", self.open().model.names)


if __name__ == "__main__":
    unittest.main()
