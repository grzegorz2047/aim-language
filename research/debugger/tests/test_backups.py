"""Zapas: ukryte zestawy znalezione, sieci bez zapasu bez alarmu, liczby zgodne z osobnym rachunkiem."""

from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netdbg import backups, synthetic
from netdbg.backups import Backups
from netdbg.causes import Causes
from netdbg.model import parse_piece, softmax
from netdbg.runner import Runner

MAIN = Path(__file__).resolve().parents[1] / "__main__.py"


def search(kind, seed=0, count=16, **options):
    m, truth = synthetic.spare(kind, seed)
    texts = synthetic.copying(count, seed)
    b = Backups(Causes(m))
    return b, truth, [m.encode(t) for t in texts], b.run([m.encode(t) for t in texts], texts, **options)


def sure(r):
    return [tuple(s["pieces"]) for s in r["sets"] if s["status"] == "potwierdzony"]


def ahead(logits, word):
    """Przewaga policzona inaczej niż w backups.py: z szansy, w FP64."""
    logits = np.asarray(logits, np.longdouble)
    others = np.delete(logits, word)
    return float(logits[word] - others.max() - np.log(np.exp(others - others.max()).sum()))


class NetworkTest(unittest.TestCase):
    def test_networks_answer_correctly(self):
        for kind in synthetic.SPARE:
            m, truth = synthetic.spare(kind, 4)
            runner = Runner(m)
            for text in synthetic.copying(8, 4):
                words = text.split()
                want = words[words.index(words[-1]) + 1]
                self.assertEqual(m.word(int(runner.run(m.encode(text)).logits[-1].argmax())).strip() == want, kind != "hamulec")
            self.assertEqual(bool(truth), kind not in ("brak", "hamulec"))
        with self.assertRaises(ValueError):
            synthetic.spare("x")

    def test_old_networks_did_not_change(self):
        m = synthetic.planted()
        self.assertEqual((m.cfg.layers, m.name), (3, "mała sieć z ukrytą odpowiedzią"))


class SearchTest(unittest.TestCase):
    def test_finds_every_planted_set(self):
        for kind, label in (("para", "czynny"), ("lancuch", "czynny"), ("rownolegle", "rownolegle")):
            for seed in range(6):
                _, truth, _, r = search(kind, seed)
                self.assertIn(truth[0], sure(r), (kind, seed))
                first = r["sets"][0]
                self.assertEqual((tuple(first["pieces"]), first["kind"]), (truth[0], label), (kind, seed))

    def test_no_alarm_without_a_backup(self):
        for kind in ("brak", "hamulec"):
            for seed in range(6):
                self.assertEqual(sure(search(kind, seed)[3]), [], (kind, seed))

    def test_mean_does_not_wake_an_active_backup_and_says_so(self):
        _, _, _, r = search("para", method="srednia")
        self.assertEqual(sure(r), [])
        self.assertIn("nie obudzić", " ".join(r["notes"]))

    def test_numbers_match_a_separate_calculation(self):
        b, truth, rows, r = search("para", 1)
        runner, pair = Runner(b.m), truth[0]
        for part, which in (("found", "found_on"), ("checked", "checked_on")):
            x, lost = r["sets"][0][part], {(): [], (pair[0],): [], (pair[1],): [], pair: []}
            for n in r[which]:
                clean = runner.run(rows[n]).logits[-1]
                word = int(clean.argmax())
                for off in lost:
                    lost[off].append(ahead(clean, word) - ahead(runner.run(rows[n], [f"{p}=off" for p in off]).logits[-1], word))
            mean = {k: float(np.mean(v)) for k, v in lost.items()}
            self.assertAlmostEqual(x["together"], mean[pair], places=3)
            for m, other in zip(x["members"], pair[::-1]):
                self.assertAlmostEqual(m["alone"], mean[(m["piece"],)], places=3)
                self.assertAlmostEqual(m["need"], mean[pair] - mean[(other,)], places=3)
                self.assertAlmostEqual(m["covered"], 1 - m["alone"] / m["need"], places=9)

    def test_written_amounts_match_the_trail_of_the_changed_network(self):
        b, _, rows, _ = search("lancuch", 2)
        clean, runner = b.b.clean([rows[0]]), Runner(b.m)
        i = len(rows[0]) - 1
        word = int(runner.run(rows[0]).logits[-1].argmax())
        for off in ((), ("L1.H2",), ("L2.MLP", "L1.H2")):
            got = b.look(clean, (np.array([0]), np.array([i]), np.array([word])), {parse_piece(p): None for p in off})
            t = runner.run(rows[0], [f"{p}=off" for p in off])
            x = runner.run(rows[0]).resid[-1][i].astype(np.float64)
            d = (b.m.emb[word] - b.m.emb.mean(0)) * b.m.norm / np.sqrt((x * x).mean() + b.cfg.eps)
            for n, p in enumerate(b.pieces):
                if p.kind == "H":
                    self.assertAlmostEqual(got[1][n, 0], float(d @ b.m.head(p.layer, p.index)[3] @ t.z[p.layer][p.index, i]), places=3)
            if not off:
                self.assertTrue(np.array_equal(got[1], got[2]))

    def test_search_agrees_with_all_pairs(self):
        """Wszystkie pary głowic po kolei. Szukanie nie może pominąć żadnej, w której zapas pisze wprost do odpowiedzi."""
        for kind in ("para", "rownolegle", "brak"):
            b, truth, rows, r = search(kind, 3)
            runner, heads, good = Runner(b.m), [str(p) for p in b.pieces if p.kind == "H" and p.layer], []
            rows = [rows[n] for n in r["found_on"][:4]]
            clean = [runner.run(x).logits[-1] for x in rows]
            word = [int(c.argmax()) for c in clean]

            def cost(*off):
                return float(np.mean([ahead(c, w) - ahead(runner.run(x, [f"{p}=off" for p in off]).logits[-1], w) for x, c, w in zip(rows, clean, word)]))
            one = {h: cost(h) for h in heads}
            for p, q in combinations(heads, 2):
                both = cost(p, q)
                if min(both - one[p], both - one[q]) >= 1 and both - one[p] - one[q] >= 1:
                    good.append((p, q))
            self.assertEqual(good, truth, kind)

    def test_few_texts_are_not_called_confirmed(self):
        _, truth, _, r = search("para", count=7)
        self.assertEqual((r["checked_on"], r["sets"][0]["status"], r["sets"][0]["checked"]), ([], "bez sprawdzenia", None))
        self.assertIn("mniej niż 8", r["notes"][0])

    def test_halves_do_not_share_texts(self):
        _, _, _, r = search("para", count=9)
        self.assertEqual(sorted(r["found_on"] + r["checked_on"]), list(range(9)))
        self.assertEqual((r["sets"][0]["found"]["n"], r["sets"][0]["checked"]["n"]), (5, 4))

    def test_given_start_and_limit(self):
        _, truth, _, r = search("para", 1, starts=(synthetic.spare("para", 1)[1][0][0],))
        self.assertEqual(sure(r), truth)
        old, backups.STARTS = backups.STARTS, 0
        try:
            _, _, _, r = search("lancuch", 1)
        finally:
            backups.STARTS = old
        self.assertIn("Pominięte początki", " ".join(r["notes"]))

    def test_stop(self):
        for limit in (0, 5, 26, 30):
            count, seen = [0], []

            def stopped():
                count[0] += 1
                return count[0] > limit
            r = search("para", stopped=stopped, progress=lambda *a: seen.append(a))[3]
            self.assertTrue(r["stopped"])
            self.assertIn("Przerwane", r["notes"][0])
            self.assertTrue(all(done <= total for done, total, _ in seen))
            json.dumps(r, allow_nan=False)

    def test_many_places_and_blocks(self):
        b, _, rows, r = search("para")
        from netdbg import causes
        old, causes.BLOCK = causes.BLOCK, 20
        try:
            again = Backups(b.c).run(rows)
        finally:
            causes.BLOCK = old
        self.assertEqual([s["pieces"] for s in again["sets"]], [s["pieces"] for s in r["sets"]])
        self.assertAlmostEqual(again["sets"][0]["found"]["together"], r["sets"][0]["found"]["together"], places=3)
        r = Backups(b.c).run(rows, measure="nastepne")
        json.dumps(r, allow_nan=False)

    def test_refusals(self):
        m = synthetic.spare("para")[0]
        b, row = Backups(Causes(m)), m.encode(synthetic.copying(1)[0])
        for args in (dict(rows=[]), dict(rows=[row], method="x"), dict(rows=[row], measure="x"), dict(rows=[row], fixed=("L1.H0",)), dict(rows=[row], starts=("L1.N2",)),
                     dict(rows=[row], starts=("L9.H0",)), dict(rows=[[-1]]), dict(rows=[row], target=999)):
            with self.assertRaises(ValueError):
                b.run(**args)


class CommandTest(unittest.TestCase):
    def call(self, *args):
        r = subprocess.run([sys.executable, str(MAIN), *args], capture_output=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "cp1250"})
        self.assertNotIn("Traceback", r.stderr)
        return r.returncode, r.stdout, r.stderr

    def test_command(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "zapas.json"
            code, out, _ = self.call("--siec", "zapasowa", "zapas", "--przyklady", "16", "--zapisz", str(path))
            self.assertEqual(code, 0)
            truth = synthetic.spare("lancuch")[1][0]
            for text in (" + ".join(truth) + ": zapas czynny, potwierdzony", "zapas pokrywa", "nie pisze wprost do odpowiedzi", "Zapisano zapas.json"):
                self.assertIn(text, out)
            self.assertEqual(json.loads(path.read_text("utf-8"))["format"], "zapas 1")
        code, _, err = self.call("--siec", "mala", "zapas", "--przyklady", "3")
        self.assertNotEqual(code, 0)
        self.assertIn("tylko z --siec zapasowa", err)
        self.assertIn("--przyklady", self.call("zapas", "--help")[1])


if __name__ == "__main__":
    unittest.main()
