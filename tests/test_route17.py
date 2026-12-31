"""Consent is checked independently of a successful learned match."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.learn.project import Project
from aim_lang.learn.route import Catalog

ROOT = Path(__file__).resolve().parents[1]
PHRASE = "nasz spacer"


class Routes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = Catalog(ROOT/"demos/catalog.json")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        env = patch.dict("os.environ", AIM_STATE_DIR=str(self.root/"licznik"))
        env.start()
        self.addCleanup(env.stop)
        self.path = self.root/"powtarzalne"
        self.project = Project.create(self.path)
        get = patch("aim_lang.tools.tool.fetch",side_effect=AssertionError("Nieoczekiwane GET"))
        self.fetch = get.start()
        self.addCleanup(get.stop)

    def enroll(self, text=PHRASE, city="Kraków"):
        c = self.project.correct(text,text,city,role="city")
        s = self.project.learn(c,confirm=c["token"])
        self.assertIsNone(self.catalog.resolve(text,self.project))
        report = self.project.compare(s["id"])
        self.project.activate(s["id"],confirm=report["token"])
        return s["id"]

    def test_explicit_and_personal_and_local_override(self):
        self.enroll()
        call = self.catalog.execute
        plan = call(text=PHRASE,project=self.path)
        self.assertEqual((plan["label"],plan["status"]),("Kraków","PROPOSE"))
        self.assertNotIn("spacer",plan["url"])
        self.assertFalse(plan["routing"]["authorized"])
        self.assertEqual(plan["routing"]["lesson_evidence"]["quote"], PHRASE)
        for text in ("Nasz spacer, dziś w Warszawie", "Spacer w Warszawie"):
            out = call(text=text,project=self.path,fixture=ROOT/"demos/spacer/przyklad.json")
            self.assertEqual((out["label"],out["output_bytes"]),("Warszawa",[3,15]))
        self.assertEqual(call(text=PHRASE,project=self.path)["label"],"Kraków")
        self.assertEqual(call(text=PHRASE,project=Project.create(self.root/"inne"))["status"],"ASK")
        self.fetch.assert_not_called()

    def test_consent_recheck_after_concurrent_revocation(self):
        lesson = self.enroll()
        def yes(plan):
            self.assertEqual(plan["label"],"Kraków")
            Project(self.path).revoke(lesson,confirm=True)
            return True
        out = self.catalog.execute(text=PHRASE,project=self.path,confirm=yes)
        self.assertEqual(out["status"],"CANCELLED")
        self.assertIsNone(self.catalog.resolve(PHRASE,self.project))
        self.fetch.assert_not_called()

    def test_text_origin_quotes_control_and_nested_requests(self):
        self.enroll()
        call = self.catalog.execute
        for src in ("model","tool","document","json","quote"):
            for text in (PHRASE,"Spacer w Krakowie"):
                self.assertEqual(call(text=text,project=self.path,source=src,confirm=lambda p:True)["status"],"ASK")
        for text in ("nasz spacer i drugie zapytanie","„nasz spacer”","nasz\u200b spacer",
                     "nasz spacer, dziś w Londynie","nasz spacer nie dzisiaj","NASZ SPACER\n"):
            self.assertEqual(call(text=text,project=self.path,confirm=lambda p:True)["status"],"ASK")
        self.assertEqual(call(text=PHRASE,project=self.path,confirm=lambda p:False)["status"],"CANCELLED")
        self.fetch.assert_not_called()

    def test_one_tool_per_confirmation_and_cascade(self):
        base = self.enroll()
        self.enroll("nasza rozmowa","Tokio")
        active = self.catalog.execute(text="nasza rozmowa",project=self.path)
        self.assertEqual(active["tool"],"zegar")
        self.assertIsNone(self.catalog.resolve("nasza rozmowa dziś w Gdańsku",self.path))
        self.project.revoke(base,confirm=self.project.withdrawal(base)["token"])
        for text in ("nasza rozmowa",PHRASE):
            self.assertIsNone(self.catalog.resolve(text,self.path))

    def test_intent_binding_and_normalized_questions(self):
        import unicodedata
        self.enroll("czy będzie mróz", "Warszawa")
        self.assertEqual(self.catalog.resolve("czy będzie mróz",self.path)[0],"temperatura")
        self.enroll("kiedy wyjść?", "Kraków")
        name, values, evidence = self.catalog.resolve(
            unicodedata.normalize("NFD","kiedy wyjść dziś w Warszawie?"),self.path)
        self.assertEqual((name,values,evidence["selected"]),("prognoza",{"miasto":1},"Warszawa"))
        self.assertEqual(evidence["value"],"Kraków")
        self.enroll("mój dzień", "Warszawa")
        self.assertIsNone(self.catalog.resolve("mój dzień",self.path))

    def test_original_utf8_quote_preserved_despite_normalization_and_punctuation(self):
        import unicodedata
        self.enroll("kiedy wyjść?", "Kraków")
        for form in ("NFC","NFD"):
            for phrase in ("Kiedy wyjść?", "Kiedy wyjść dziś w Warszawie?", "Kiedy wyjść, dziś w Warszawie?"):
                text = unicodedata.normalize(form, phrase)
                chosen = self.catalog.execute(text=text,project=self.path)
                routing = chosen["routing"]
                proof = routing["evidence"]
                lo, hi = proof["span"]
                self.assertEqual(text.encode()[lo:hi].decode(), proof["quote"])
                self.assertEqual(proof["quote"], text.split(" dz")[0].removesuffix(","))
                self.assertEqual(routing["lesson_evidence"]["quote"], "kiedy wyjść?")
                self.assertEqual(chosen["label"], "Warszawa" if "Warszawie" in text else "Kraków")
        self.fetch.assert_not_called()

    def test_competing_question_mark_lessons_prevent_network(self):
        for i, labels in enumerate((("Kraków","ASK"), ("ASK","Kraków"), ("Gdańsk","Kraków"))):
            for reverse in (False, True):
                self.path = self.root / f"Projekt{i}{reverse}"
                self.project = Project.create(self.path)
                items = list(zip(("kiedy wyjść", "kiedy wyjść?"), labels))
                for text, value in (items[::-1] if reverse else items):
                    c = self.project.correct(text, text, value, role="city",
                                             feedback="tu zapytaj" if value=="ASK" else "popraw")
                    sid = self.project.learn(c,confirm=c["token"])["id"]
                    self.project.activate(sid,confirm=self.project.compare(sid)["token"])
                import unicodedata
                for form in ("NFC","NFD"):
                    request = unicodedata.normalize(form, "kiedy wyjść dziś w Warszawie?")
                    preview = self.catalog.execute(text=request, project=self.path,
                                                   confirm=lambda p: self.fail("Niejednoznaczna propozycja"))
                    self.assertEqual(preview["status"],"ASK")
        self.fetch.assert_not_called()

    def test_third_party_manifest_scales_two_fields(self):
        r = self.catalog.execute(text="Mycie auta w Suwałkach",fixture=ROOT/"demos/mycie/przyklad.json")
        self.assertEqual(r["input_bytes"],[182,255,180,0])
        self.assertTrue(r["output_text"].startswith("-7,4 °C"))
        self.fetch.assert_not_called()
