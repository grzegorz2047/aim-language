"""8.6 i 8.7. Nauka wymaga zgody, niezależnej kontroli i jawnego wyboru wersji."""
import json
from pathlib import Path
import tempfile
import unittest

from aim_lang.text.editor import Editor
from aim_lang.text.model import digest, encode
from aim_lang.text.tune import (activate, audit, example, examples, forget, record,
                           rollback, tune)

HERE = Path(__file__).resolve().parents[1] / "examples/text9"
MODEL = HERE / "model"
VALID = HERE / "valid.txt"
EXAMPLES = HERE / "consented.jsonl"


class TuneTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "private.jsonl"
        self.out = self.root / "candidate"

    def test_consent_requires_full_flag(self):
        from aim_lang.text.cli import parser
        from contextlib import redirect_stderr
        import io
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser().parse_args(["examples", "private.jsonl", "--add", "x", "y", "--con"])

    def test_explicit_consent_and_revocation(self):
        with self.assertRaises(ValueError):
            record(self.data, "sad", "sąd")
        self.assertFalse(self.data.exists())
        self.assertEqual(record(self.data, "sad", "sąd", consent=True), 1)
        self.assertEqual(examples(self.data), [example("sad", "sąd")])
        self.assertEqual(forget(self.data, 1), 0)
        self.assertEqual(examples(self.data), [])
        with self.assertRaises(ValueError):
            example("test@serwer.pl", "tęst@serwer.pl")
        with self.assertRaises(ValueError):
            example("sąd", "sad")
        with self.assertRaises(ValueError):
            example("sad", "sadek")
        self.data.write_bytes(b'{"consent":false}\n')
        with self.assertRaises(ValueError):
            examples(self.data)

    def test_jsonl_keeps_unicode_separators(self):
        for sep in ("\u2028","\u2029","\u0085"):
            text, approved = "sad"+sep+"pada", "sąd"+sep+"pada"
            record(self.data, text, approved, consent=True)
            self.assertEqual(examples(self.data)[0]["text"], text)
            self.assertEqual(forget(self.data, 1),0)

    def test_new_spelling_cannot_silently_disappear(self):
        record(self.data,"zaba","żaba",consent=True)
        record(self.data,"sad","sąd",consent=True)
        with self.assertRaisesRegex(ValueError,"słownika"):
            tune(MODEL,self.data,VALID,self.out)
        self.assertFalse(self.out.exists())

    def test_multiline_cannot_hide_validation_examples(self):
        valid = VALID.read_text("utf8").strip()
        for sep in ("\n","\r\n","\u2028"):
            text = sep.join(valid.splitlines())
            self.data.unlink(missing_ok=True)
            record(self.data, text.replace("Sąd","Sad"), text, consent=True)
            with self.assertRaisesRegex(ValueError, "podobny"):
                tune(MODEL,self.data,VALID,self.out)
            self.assertFalse(self.out.exists())

    def test_multiline_history_excludes_each_line_from_later_validation(self):
        from aim_lang.text.tune import _validate
        accepted = "Wybieramy sąd\nRozmowę prowadzi sąd"
        record(self.data, accepted.replace("sąd", "sad"), accepted, consent=True)
        tune(MODEL, self.data, VALID, self.out)
        candidate = Editor(self.out)
        for line in accepted.splitlines():
            with self.subTest(line=line), self.assertRaisesRegex(ValueError, "wcześniejszego treningu"):
                _validate(candidate, [line])

    def test_independent_validation(self):
        for validation in (HERE/"train.txt", self.root/"leak.txt"):
            if validation.suffix == ".txt" and validation.name == "leak.txt":
                validation.write_text("Wybieramy sąd", encoding="utf-8")
            with self.assertRaises(ValueError):
                tune(MODEL, EXAMPLES, validation, self.out)
        self.assertFalse(self.out.exists())

    def test_regression_leaves_no_candidate(self):
        for text in ("Sad informuje", "Sad miejski", "Polecenie przekazał sad", "Dzisiaj sad decyduje",
                     "Nowy sad wyrokuje", "Tutaj orzeka sad", "W tej kwestii sad rozstrzyga",
                     "Oskarżenie przyjął sad", "Sprawami zajmuje się sad", "Czy to jest sad"):
            record(self.data, text, text.replace("sad", "sąd").replace("Sad", "Sąd"), consent=True)
        report = tune(MODEL, self.data, VALID, self.out)
        self.assertTrue(report["regressions"])
        self.assertFalse(report["published"])
        self.assertFalse(self.out.exists())

    def test_promotion_rollback_and_private_example(self):
        marker = "WylacznieDoTestuPrywatnosci"
        self.data.write_bytes(EXAMPLES.read_bytes())
        record(self.data, marker, marker, consent=True)
        initial = Editor(MODEL)
        sentence = "Wybieramy sad"
        before = initial.scan(sentence)
        result = tune(MODEL, self.data, VALID, self.out)
        self.assertTrue(result["published"])
        self.assertEqual(result["profiles"]["40"]["all"]["evidence"], "small")
        self.assertNotIn(marker.encode(), encode(result))
        for path in self.out.iterdir():
            self.assertNotIn(marker.encode(), path.read_bytes())
        self.assertEqual(Editor(MODEL).scan(sentence), before)
        updated = Editor(self.out, backend="onnx").scan(sentence)
        self.assertNotEqual(updated[-1]["suggestion"], before[-1]["suggestion"])
        self.assertEqual(audit(self.out, MODEL)["parent"], initial.version)
        versions = self.root / "versions"
        with self.assertRaises(ValueError):
            activate(versions, MODEL, confirm=False)
        activate(versions, MODEL, confirm=True)
        with self.assertRaises(ValueError):
            rollback(versions)
        with self.assertRaises(ValueError):
            activate(versions, self.out, confirm=True)
        activate(versions, self.out, confirm=True, valid_path=VALID)
        self.assertEqual(Editor(versions).scan(sentence), updated)
        rollback(versions)
        self.assertEqual(Editor(versions).scan(sentence), before)
        # Nawet uszkodzenie aktywnego pliku nie powinno zablokować zdrowej kopii.
        rollback(versions)
        active = Editor(versions).root
        (active / "manifest.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            Editor(versions)
        rollback(versions)
        self.assertEqual(Editor(versions).scan(sentence), before)

    def test_tampered_graph_or_lexicon(self):
        tune(MODEL, EXAMPLES, VALID, self.out)
        manifest = self.out / "manifest.json"
        original = manifest.read_bytes()
        for name in ("language.onnx", "lexicon.json", "notes.onnx"):
            path = self.out / name
            data = path.read_bytes()
            path.write_bytes(data+b" ")
            with self.assertRaises(ValueError):
                audit(self.out)
            forged = json.loads(original)
            forged["files"][name] = digest(path.read_bytes())
            manifest.write_bytes(encode(forged))
            with self.assertRaises(ValueError):
                audit(self.out)
            path.write_bytes(data)
            manifest.write_bytes(original)
        self.assertTrue(audit(self.out)["version"])
