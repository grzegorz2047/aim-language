from collections import Counter
import json
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import unittest

from aim_lang.learn.notes import Observer, spans
from demos.lekcje.ocena import assess, report, frozen, HERE
from demos.lekcje.pracownia import Blind, Phrases


class Lessons(unittest.TestCase):
    def test_remote_wins_and_ack_does_not_teach(self):
        blind = Blind()
        blind.event("rule", 80, command="a")
        self.assertIn("bez nauki", blind.event("ack", 80, command="a"))
        blind.event("rule", 20, command="b")
        blind.event("remote", 41)
        for event in ("ack", "rule"):
            blind.event(event, 20, command="b")
            self.assertEqual(blind.position, 41)
            self.assertTrue(blind.paused)
        with self.assertRaises(ValueError):
            blind.event("resume")
        blind.event("resume", consent=True)
        blind.event("rule", 70, command="c")
        self.assertEqual(blind.position, 70)

    def test_shared_word_and_exact_evidence(self):
        obs = Observer(frozen(HERE/"train.jsonl"))
        for text in ("GmbH", "Alfa Druk oraz Beta Papier", "NIE od Alfa Druk", "n\u200bie Beta Papier",
                     "Nieznany dostawca", "„Alfa Druk”", "dodaj mi otuchy"):
            self.assertEqual(obs.observe(text)["N1"], "ASK")
        for text, expected in (("Zapłata firmie Alfa Druk", "ALFA"), ("Jest faktura od Beta Papier", "BETA")):
            result = obs.observe(text)
            self.assertEqual(result["N1"], expected)
            a, b = result["span"]
            self.assertEqual(text.encode()[a:b].decode().casefold(), result["reason"])

    def test_frozen_experiment_blocks_text_activation(self):
        rows, excluded = assess()
        self.assertFalse(excluded)
        result = report(rows)
        self.assertEqual((len(rows), result["traps"]), (95, 56))
        self.assertEqual(result["N1"], dict(refused=66, wrong=10, correct=19))
        self.assertEqual(result["changed"], dict(checked=29, harms=10))
        self.assertFalse(result["passed"])
        self.assertEqual(Counter(r["source"] for r in rows), {"antigravity": 36, "claude": 59})

    def test_stale_session_is_not_authority(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"app.sqlite"
            book = Phrases(p)
            with self.assertRaises(ValueError):
                book.add("mail chimp", "Mailchimp")
            with self.assertRaises(ValueError):
                book.add("quand tu", "Quanta", consent=True)
            a = book.add("mail chimp", "Mailchimp", consent=True)
            b = book.add("open office", "OpenOffice", consent=True)
            self.assertEqual(book.suggest("mail chimp"), "Mailchimp")
            self.assertEqual(Phrases(Path(d)/"other.sqlite").suggest("mail chimp"), "mail chimp")
            for s in ("quand tu", "qui ont", "„mail chimp”", "cytuję mail chimp"):
                self.assertEqual(book.suggest(s), s)
            self.assertEqual(book.revoke(a, confirm=True), 2)
            for s in ("mail chimp", "open office"):
                self.assertEqual(Phrases(p).suggest(s, session=b), s)

    @unittest.skipUnless(shutil.which("node"), "Wymaga Node.js")
    def test_10000_original_utf8_spans_match_javascript(self):
        rnd = random.Random(130215)
        parts = ["x","ąć","a\u0301","𐍈","👩🏼‍💻","📄","\r\n","\u200bnie","🇵🇱", "Ż"," "]
        cases = []
        for i in range(10000):
            prefix = "".join(rnd.choices(parts, k=rnd.randrange(1,17)))+" "
            text = prefix + ("Alfa Druk" if i%2 else "ALFA DRUK") + " 🛒"
            where = spans(text, ("alfa","druk"))
            self.assertEqual(where, [len(prefix.encode()), len(prefix.encode())+9])
            cases.append([text, where])
        src = """
        for(const [text,span] of JSON.parse(require('fs').readFileSync(0,'utf8'))){
          const index=text.search(/alfa druk/i);
          const bytes=i=>new TextEncoder().encode(text.slice(0,i)).length;
          if(index<0||bytes(index)!==span[0]||bytes(index+9)!==span[1])process.exit(1);
        }"""
        subprocess.run(["node","-e",src],input=json.dumps(cases).encode(),check=True,timeout=60)
