"""Zapas: ukryte zestawy znalezione, sieci bez zapasu bez alarmu, liczby zgodne z osobnym rachunkiem."""

from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hard_networks as hard
from netdbg import backups, synthetic
from netdbg.backups import Backups, _Look
from netdbg.causes import Causes, repeated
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

    def test_steady_amounts_match_a_separate_calculation(self):
        """Druga tablica: dopisek bliższy zwykłemu z liczonych przy prawdziwej skali i przy skali z sieci bez zmian, słowo po słowie w FP64."""
        for m, off in ((hard.later("mlp", 1)[0], ("L1.H1", "L1.H2")), (hard.hidden(60, 1)[0], ("L3.MLP",)), (hard.hidden(20, 1)[0], ("L0.H1", "L3.MLP"))):
            self.steady(m, off, hard.texts(1, 3)[0])

    def test_steady_amounts_are_chosen_in_every_text_before_the_mean(self):
        """W jednych tekstach bliższa jest skala prawdziwa, w innych z sieci bez zmian, a w tekstach z odpowiedzią 0 obie liczby są ujemne."""
        for m, off, part in ((hard.spoiled(30)[0], hard.spoiled(30)[1][0][:1], "L2.MLP"), (hard.later("mlp", 1)[0], ("L1.H1", "L1.H2"), "L3.MLP"), (hard.hidden(20, 1)[0], ("L0.H1", "L3.MLP"), "L4.MLP")):
            rows = hard.texts(40, 3)
            rows = [r for r in rows if 0 in r][:2] + [r for r in rows if 0 not in r][:6]
            b = Backups(Causes(m))
            look = _Look(b, rows, "zdania", "odpowiedz", "zero", -1, None, 0, lambda: False, lambda *a: None)
            key = b._key(tuple(parse_piece(p) for p in off))
            look.add([key], "")
            n = b.at[parse_piece(part)]
            want = [self.steady(m, off, r)[n] for r in rows]
            self.assertLess(abs(look.same[key][n] - np.mean(want)), 1e-3 + 1e-5 * max(map(abs, want)))
            if part == "L2.MLP":
                self.assertLess(max(want[:2]), 0)
                self.assertGreater(min(want[2:]), 1)

    def steady(self, m, names, row):
        b, c, wants = Backups(Causes(m)), m.cfg, {}
        clean, i = b.b.clean([row]), len(row) - 1
        word, off = int(Runner(m).run(row).logits[-1].argmax()), {parse_piece(p): None for p in names}
        places = np.array([0]), np.array([i]), np.array([word])
        got, usual = b.look(clean, places, off), b.look(clean, places, {})[1]
        t, size = Runner(m).run(row, [f"{p}=off" for p in names]), lambda x: 1 / np.sqrt((x.astype(float) ** 2).mean(-1, keepdims=True) + c.eps)
        last = clean.last[0, i].astype(float)
        d = (m.emb[word] - m.emb.mean(0)) * m.norm / np.sqrt((last ** 2).mean() + c.eps)
        for l in range(max(p.layer for p in off) + 1, c.layers):
            L = m.layers[l]
            x = t.resid[l].astype(float)
            mid = x + np.concatenate(list(t.z[l]), -1) @ L.o.T
            y = mid[i] * size(clean.mid[l][0])[i] * L.n2
            gate = L.gate @ y
            self.same(wants, got, usual, b.at[parse_piece(f"L{l}.MLP")], float(d @ (L.down @ (gate / (1 + np.exp(-np.clip(gate, -80, None))) * (L.up @ y)))))
            y = x * size(clean.resid[l][0]) * L.n1
            for h in range(c.heads):
                q, k, v = (y @ w[h * c.head:(h + 1) * c.head].T for w in (L.q, L.k, L.v))
                angle = i * c.theta ** (-np.arange(c.head // 2) / (c.head // 2)), np.arange(len(row))[:, None] * c.theta ** (-np.arange(c.head // 2) / (c.head // 2))
                turn = lambda v, a: v[..., :c.head // 2] * np.cos(a) - v[..., c.head // 2:] * np.sin(a), lambda v, a: v[..., c.head // 2:] * np.cos(a) + v[..., :c.head // 2] * np.sin(a)
                qq, kk = np.concatenate([f(q[i], angle[0]) for f in turn], -1), np.concatenate([f(k, angle[1]) for f in turn], -1)
                a = softmax((kk @ qq)[None] / np.sqrt(c.head))[0]
                self.same(wants, got, usual, b.at[parse_piece(f"L{l}.H{h}")], float(d @ L.o[:, h * c.head:(h + 1) * c.head] @ (a @ v)))
        return wants

    def same(self, wants, got, usual, n, frozen):
        real, base = float(got[1][n, 0]), float(usual[n, 0])
        want = wants[n] = sorted((real, base, frozen))[1]   # Środkowa z trzech liczb to ta sama reguła zapisana inaczej.
        self.assertLess(abs(got[2][n, 0] - want), 1e-3 + 1e-5 * abs(want))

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


def hunt(m, count=16, seed=0, **options):
    return Backups(Causes(m)).run(hard.texts(count, seed), **options)


class HardTest(unittest.TestCase):
    """Przypadki, na których pierwsza wersja się myliła."""

    def test_amplified_later_parts_do_not_join(self):
        for kind in ("mlp", "head"):
            for count in (1, 3):
                for strength in (0, 0.5, 1):
                    m, truth = hard.later(kind, strength, count, 2)
                    r = hunt(m, seed=2)
                    self.assertEqual([tuple(s["pieces"]) for s in r["sets"] if s["kind"] == "czynny"], truth, (kind, count, strength))
                    # Połowa zapasu i trzy bloki: brak jednej części z grupy kosztuje około 1, a bez reszty ponad 4. To prawdziwa grupa równoległa.
                    self.assertEqual(len(r["sets"]) - len(truth), (kind, count, strength) == ("mlp", 3, 0.5))

    def test_independent_heads_are_not_a_backup(self):
        for args in ((4, 2, 12, 1), (4, 2, 30, 2.5), (4, 1, 6, 0.5), (2, 1, 6, 0.5), (2, 6, 6, 0.5)):
            self.assertEqual(sure(hunt(hard.independent(*args))), [], args)
        # Cztery mocne głowice: brak jednej prawie nic nie kosztuje, więc to naprawdę grupa równoległa, choć żadna nie wie o innych.
        r = hunt(hard.independent(4, 4, 6, 0.5))
        self.assertEqual([(len(s["pieces"]), s["kind"], s["status"]) for s in r["sets"]], [(4, "rownolegle", "potwierdzony")])
        self.assertTrue(all(x["alone"] < 1 < 6 < x["need"] for x in r["sets"][0]["checked"]["members"]))
        m, blocks = hard.two_blocks()
        b = Backups(Causes(m))
        look = make(b, hard.texts(8, 0))
        self.assertEqual(b._judge(look, tuple(map(parse_piece, blocks)))["kind"], "rownolegle")

    def test_passenger_does_not_hide_the_pair(self):
        for seed in range(4):
            m, truth = hard.passenger(1, seed)
            self.assertEqual(sure(hunt(m, seed=seed)), truth, seed)

    def test_sequences_and_chat_without_a_backup(self):
        for seed in range(3):
            for kind in ("hamulec", "brak"):
                m = synthetic.spare(kind, seed)[0]
                self.assertEqual(sure(Backups(Causes(m)).run(repeated(m, 8, 16).tolist(), kind="ciagi")), [], (kind, seed))
            m, truth = synthetic.spare("lancuch", seed)
            r = Backups(Causes(m)).run(repeated(m, 16, 16).tolist(), kind="ciagi")
            self.assertEqual((sure(r), r["sets"][0]["kind"]), (truth, "rownolegle"))   # Na ciągach wszystkie trzy piszą zawsze.

    def test_copies_stay_in_one_half(self):
        rows = hard.texts(8, 0)
        m = hard.later("head", 1)[0]
        r = Backups(Causes(m)).run([x for row in rows for x in (row, row)])
        self.assertFalse({n // 2 for n in r["found_on"]} & {n // 2 for n in r["checked_on"]})
        self.assertIn("Powtórzone teksty: 8", " ".join(r["notes"]))
        r = Backups(Causes(m)).run([rows[0]] * 10)
        self.assertEqual((r["checked_on"], [s["status"] for s in r["sets"]]), ([], ["bez sprawdzenia"]))

    def test_left_out_quiet_parts_are_named(self):
        with mock.patch.object(backups, "QUIET", 1):
            r = search("rownolegle", 1)[3]
        self.assertIn("Pominięte części: ", " ".join(r["notes"]))
        r = search("lancuch", 1, starts=("L0.H1",))[3]
        self.assertTrue(all("L0.H1" in s["pieces"] for s in r["sets"]))
        self.assertEqual(search("rownolegle", 1, starts=("L0.H1",))[3]["sets"], [])

    def test_bigger_state_does_not_fake_a_takeover(self):
        """Blok L3 usuwa duży kierunek. Bez niego skala z sieci bez zmian daje blokowi L4 wzrost o ponad 50, a prawdziwy jest mały."""
        for seed in range(3):
            for backup in (0, 1):
                m, truth = hard.hidden(200, backup, seed)
                r = hunt(m, seed=seed)
                block = next(p for p in r["parts"] if p["piece"] == "L3.MLP")
                self.assertGreater(block["ahead"], 1)
                self.assertIsNone(block["takes_over"])
                self.assertEqual(sure(r), truth)
                with mock.patch.object(backups, "STARTS", 1):   # Zmyślony wzrost nie może zabrać miejsca prawdziwej parze.
                    self.assertEqual(sure(hunt(m, seed=seed)), truth)

    def test_spoiled_texts_do_not_hide_a_takeover(self):
        """Zapas działa w większości tekstów, a w kilku skala z sieci bez zmian daje ogromną liczbę ujemną. Nie może ona przeważyć średniej."""
        for seed in range(4):
            m, truth = hard.spoiled(30, seed)
            r = hunt(m, 64, seed=seed)
            self.assertEqual(next(p for p in r["parts"] if p["piece"] == truth[0][0])["takes_over"], "L2.MLP")
            self.assertIn(truth[0], sure(r))

    def test_amplified_part_does_not_take_over(self):
        r = hunt(hard.later("mlp", 0)[0])
        self.assertIsNone(next(p for p in r["parts"] if p["piece"].startswith("L1.H") and p["share"] > 2)["takes_over"])


P, Q = parse_piece("L1.H2"), parse_piece("L2.H3")


def make(b, rows, kind="zdania", measure="odpowiedz"):
    return _Look(b, rows, kind, measure, "zero", -1, None, int(kind == "ciagi"), lambda: False, lambda *a: None)


class Given:
    """Straty podane z ręki zamiast sieci."""
    proof, rows = False, [0] * 4

    def __init__(self, b, lost, same):
        self.b, self.values, self.same = b, lost, same

    def add(self, *args):
        pass

    def lost(self, s):
        return np.asarray(self.values[self.b._key(s)], float)

    def ahead(self, s):
        return float(self.lost(s).mean())
    nats = ahead


class RuleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = Backups(Causes(synthetic.spare("para")[0]))

    def judge(self, p, q, both, without=(4, 4)):
        def row(x, y):
            v = np.zeros(len(self.b.pieces))
            v[self.b.at[P]], v[self.b.at[Q]] = x, y
            return v
        full = lambda v: [v] * 4 if np.isscalar(v) else v
        return self.b._judge(Given(self.b, {(): full(0), (P,): full(p), (Q,): full(q), (P, Q): full(both)}, {(): row(4, 4), (Q,): row(without[0], 0), (P,): row(0, without[1])}), (P, Q))

    def test_good(self):
        active = dict(without=(4, 7))
        for args, options, good in (((0, 0, 1), {}, True), ((1, 1, 2), {}, False), ((0, 0, 0.15), {}, False), ((0, 0, 0.3), {}, True), ((-2, 0.1, 0.1), {}, False),
                                    ((3, 3, 10), {}, False), ((3, 3, 10), active, True), ((4, 4, 10), active, False), ((-9, 0, 10), active, False),
                                    ((0.1, 0.1, 0.38), active, False), ((-0.05, 0, 0.18), active, False)):
            self.assertEqual(self.judge(*args, **options)["good"], good, (args, options))

    def test_sure_and_kind(self):
        for values, want in (([4, -2, 4, -2], False), ([0, 2, 0, 2], False), ([0.2, 1.8, 0.2, 1.8], True)):
            self.assertEqual(self.judge(0, 0, values)["sure"], want, values)
        self.assertEqual(self.judge(0, 0, [0.1, 1, 1, 0])["members"][0]["texts"], 2)
        for without, kind in (((4, 5), "rownolegle"), ((4, 7), "czynny"), ((7, 4), "czynny")):
            self.assertEqual(self.judge(0, 0, 1, without)["kind"], kind)

    def keep(self, good, sure, kinds=("czynny", "czynny"), proof=2):
        out = {"sets": []}
        answers = {1: dict(good=True, sure=True, kind=kinds[0]), 2: dict(good=good, sure=sure, kind=kinds[1])}
        with mock.patch.object(self.b, "_reduce", lambda look, s: s), \
                mock.patch.object(self.b, "_judge", lambda look, s: {**answers[look], "members": [{"extra": 1}] * len(s)}):
            self.b._keep(1, proof, (P, Q), set(), out)
        return out["sets"][0]["status"], out["sets"][0]["kind"]

    def test_statuses(self):
        self.assertEqual(self.keep(True, True), ("potwierdzony", "czynny"))
        self.assertEqual(self.keep(True, False)[0], "niepotwierdzony")
        self.assertEqual(self.keep(False, True)[0], "niepotwierdzony")
        self.assertEqual(self.keep(True, True, ("czynny", "rownolegle")), ("potwierdzony", "niepewny"))
        self.assertEqual(self.keep(True, True, proof=None), ("bez sprawdzenia", "czynny"))

    def test_weakest_part_goes_first(self):
        R, asked, out = parse_piece("L3.H0"), [], {"sets": []}

        def judge(look, s):
            asked.append(s)
            return {"good": len(s) == 2, "sure": True, "kind": "czynny", "members": [{"extra": {P: 3, Q: 1, R: 2}[p]} for p in s]}
        with mock.patch.object(self.b, "_reduce", lambda look, s: s), mock.patch.object(self.b, "_judge", judge):
            self.b._keep(1, None, (P, Q, R), set(), out)
        self.assertEqual((asked, out["sets"][0]["pieces"]), ([(P, Q, R), (P, R)], ["L1.H2", "L3.H0"]))

    def test_pieces_of_a_confirmed_set_are_dropped(self):
        def one(names, status, extra=1):
            return {"pieces": names, "status": status, "kind": "czynny", "found": {"extra": extra}}
        out = {"sets": [one(["a", "b"], "potwierdzony"), one(["a", "b", "c"], "potwierdzony"), one(["d", "e", "f"], "niepotwierdzony"), one(["d", "e"], "potwierdzony", 9),
                        one(["g", "h"], "niepotwierdzony")]}
        self.b._tidy(out)
        self.assertEqual([x["pieces"] for x in out["sets"]], [["d", "e"], ["a", "b", "c"], ["g", "h"]])

    def test_steps(self):
        b, truth, rows, _ = search("para", 1)
        pair, look = tuple(map(parse_piece, truth[0])), make(b, rows)
        self.assertEqual(b._reduce(look, (*pair, parse_piece("L3.H3"))), pair)
        self.assertEqual(b._grow(look, pair[0]), pair)
        with mock.patch.object(backups, "BIG", -np.inf):
            self.assertEqual(len(b._grow(look, pair[0])), backups.MAX_SET)
        with mock.patch.object(backups, "STARTS", 0):
            r = search("rownolegle", 1)
            self.assertEqual(sure(r[3]), r[1])

    def test_single_parts_and_options(self):
        b, truth, rows, full = search("para", 1)
        runner = Runner(b.m)
        for options, pos, target in ((dict(), -1, None), (dict(pos=-2, target=7), -2, 7), (dict(measure="nastepne"), None, None)):
            r = b.run(rows[:3], **options)
            for name in (truth[0][0], "L0.H1"):
                nats, margin = [], []
                for x in rows[:3]:
                    c, o = runner.run(x).logits, runner.run(x, [name + "=off"]).logits
                    places = [(i, x[i + 1]) for i in range(len(x) - 1)] if pos is None else [(pos, int(c[pos].argmax()) if target is None else target)]
                    both = np.array([(ahead(c[i], w), ahead(o[i], w)) for i, w in places])
                    margin.append((both[:, 0] - both[:, 1]).mean())
                    nats.append((np.logaddexp(0, -both[:, 1]) - np.logaddexp(0, -both[:, 0])).mean())
                part = next(p for p in r["parts"] if p["piece"] == name)
                self.assertAlmostEqual(part["effect"], float(np.mean(nats)), places=3)
                self.assertAlmostEqual(part["ahead"], float(np.mean(margin)), places=3)
        self.assertEqual(next(p for p in full["parts"] if p["piece"] == truth[0][0])["takes_over"], truth[0][1])

    def test_switched_off_blocks(self):
        m = synthetic.planted()
        b, x, runner = Backups(Causes(m)), m.encode(synthetic.SENTENCE), Runner(m)
        clean, i, word = b.b.clean([x]), len(x) - 1, int(runner.run(x).logits[-1].argmax())
        at = np.array([0]), np.array([i]), np.array([word])
        base = b.look(clean, at, {})
        last = clean.last[0, i].astype(float)
        d = (m.emb[word] - m.emb.mean(0)) * m.norm / np.sqrt((last * last).mean() + m.cfg.eps)
        for l in range(m.cfg.layers):
            p = parse_piece(f"L{l}.MLP")
            self.assertAlmostEqual(b.look(clean, at, {p: None})[0][0], ahead(runner.run(x, [f"{p}=off"]).logits[-1], word), places=3)
            self.assertAlmostEqual(b.look(clean, at, {p: clean.mlp[l][0]})[0][0], base[0][0], places=3)
            self.assertAlmostEqual(base[1][b.at[p], 0], float(d @ clean.mlp[l][0, i]), places=3)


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
            for text in (" + ".join(truth) + ": zapas czynny, potwierdzony", "reszta pokrywa", "nie pisze wprost do odpowiedzi", "Zapisano zapas.json"):
                self.assertIn(text, out)
            self.assertEqual(json.loads(path.read_text("utf-8"))["format"], "zapas 1.1")
        code, _, err = self.call("--siec", "mala", "zapas", "--przyklady", "3")
        self.assertNotEqual(code, 0)
        self.assertIn("tylko z --siec zapasowa", err)
        self.assertIn("--przyklady", self.call("zapas", "--help")[1])
        for args, text in ((("--przyklady", "-5"), "--przyklady musi"), (("--przyklady", "8", "--ziarno", "3"), "--ziarno działa tylko"), (("--ciagi", "8", "--ziarno", "-7"), "ujemne"),
                           (("--ciagi", "8", "--slowo", "3"), "tylko przy pomiarze odpowiedz"), (("--przyklady", "8", "--mierz", "nastepne", "--odpowiedz", "kot"), "tylko przy pomiarze")):
            code, _, err = self.call("--siec", "zapasowa", "zapas", *args)
            self.assertNotEqual(code, 0)
            self.assertIn(text, err)


if __name__ == "__main__":
    unittest.main()
