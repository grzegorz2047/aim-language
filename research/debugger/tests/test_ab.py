"""Porównanie A/B: dokładne zera, właściwe pierwsze miejsce, właściwa część i zgodność po zamianie stron."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netdbg import ab, synthetic, weights
from netdbg.model import softmax
from netdbg.runner import Runner
from netdbg.session import Session

MAIN = Path(__file__).resolve().parents[1] / "__main__.py"
M = synthetic.planted()
R = synthetic.control(3)   # Sieć losowa: tu każda część coś robi, więc żadna zmiana nie ginie.
TEXT, OTHER = synthetic.SENTENCE, "sad lis las las lis"   # Różnią się tylko słowem nr 2.
IDS = M.encode(TEXT)
LAYERS = M.cfg.layers


def side(model=M, edits=(), texts=(TEXT,), about=None):
    return ab.Side(model, [model.encode(t) for t in texts], list(texts), edits, about)


def run(a, b, **options):
    r = ab.compare(a, b, **options)
    json.dumps(r, allow_nan=False)
    return r


def rel(r, n=0):
    return np.array(r["sentences"][n]["rel"])


def rows(r, key="restore"):
    return {x["part"]: x for x in r[key]}


def noise(*logits):
    """Dopuszczalny szum FP32: 8 najmniejszych kroków FP32 przy największym logicie.

    Porównywane drogi mają te same stany i różnią się tylko kształtem ostatniego mnożenia. Kolejność sumowania zależy wtedy od
    biblioteki i liczby wątków. Szum rośnie z wielkością logitów, więc granica też. Testy dokładnego zera jej nie używają.
    """
    return 8 * float(np.finfo(np.float32).eps) * max(float(abs(x).max()) for x in logits)


def broken(part, model=R, size=1.5):
    """Model z popsutymi wagami jednej części."""
    new, rng = weights.fork(model), np.random.default_rng(5)
    for place, name in weights.tensors(new, part):
        w = getattr(place, name)
        setattr(place, name, w * (1 + size * rng.standard_normal(w.shape)).astype(np.float32))
    return new


class SameTest(unittest.TestCase):
    def test_equal_sides_have_exactly_zero_everywhere(self):
        small = weights.round_model(R, 4)
        for a, b in ((side(), side()), (side(edits=["L1.H0=off"]), side(edits=["L1.H0=off"])), (side(small), side(small)),
                     (side(small), side(weights.round_model(R, 4))), (side(R), side(weights.fork(R)))):
            for where in ab.PLACES:
                r = run(a, b, where=where)
                self.assertEqual(np.count_nonzero(rel(r)), 0)
                self.assertEqual((r["distance"]["effect"], r["change"]["effect"]), (0, 0))
                self.assertEqual((r["sentences"][0]["word"], ab.first(rel(r)), r["exact"]), (None, None, True))
                self.assertIn("dokładnie zero", r["notes"][0])
                self.assertEqual({x["reason"] for x in r["restore"] + r["insert"]}, {"taka sama w A i B"})

    def test_same_calculation_as_the_runner(self):
        for edits in ((), ("L1.H0=off", "L0.MLP*0.5", "L1.R3=2"), ("L0.H0->L1.H0=off", "L1.H2~takie_samo"), ("L0.MLP->out=off",)):
            s = side(R, edits)
            pair = ab.Pair(s, s, 0, [], "wszystkie", None)
            t = Runner(R).run(IDS, edits)
            self.assertTrue(np.array_equal(np.stack(t.resid), np.stack(pair.runs[0].resid)))
            self.assertTrue(np.array_equal(pair.walks[0].answer_logits(pair.runs[0].end), t.logits))


class PlaceTest(unittest.TestCase):
    def test_first_difference_in_every_layer(self):
        for l in range(LAYERS):
            for edit, stage in ((f"L{l}.H1*0.5", "uwaga"), (f"L{l}.MLP*0.5", "MLP"), (f"L{l}.N2=3", "MLP"), (f"L{l}.R7=1", "MLP"), (f"L{l}=off", "uwaga")):
                r = run(side(R), side(R, [edit]), causes=False)
                place = ab.first(rel(r))
                self.assertEqual((r["stages"][place["stage"]], place["word"]), (f"L{l} {stage}", 0), edit)
            for kind in ("uwaga", "MLP"):
                r = run(side(R), side(broken(f"L{l}.{kind}")), causes=False)
                self.assertEqual(r["stages"][ab.first(rel(r))["stage"]], f"L{l} {kind}")
        self.assertEqual(ab.first(rel(run(side(R), side(broken("emb")), causes=False)))["stage"], 0)
        for a, b in ((side(R), side(broken("norma"))), (side(R), side(R, ["L0.MLP->out=off"]))):   # Stan ten sam, inna tylko odpowiedź.
            self.assertEqual(run(a, b, causes=False)["stages"][ab.first(rel(run(a, b, causes=False)))["stage"]], "odpowiedź")

    def test_words_before_the_change_are_exactly_equal(self):
        for k in range(len(IDS)):
            for edit in (f"L1.H1[{k}]=off", f"L0.MLP[{k}]=off", f"L2.R4[{k}]=3"):
                d = rel(run(side(R), side(R, [edit]), causes=False))
                self.assertEqual(np.count_nonzero(d[:, :k]), 0)
                self.assertGreater(np.count_nonzero(d[:, k]), 0)
        d = rel(run(side(R), side(R, texts=[OTHER]), causes=False))
        self.assertEqual((np.count_nonzero(d[:, :2]), ab.first(d)["stage"], ab.first(d)["word"]), (0, 0, 2))

    def test_size_and_threshold(self):
        a, b = np.array([[3.0, 4.0], [0, 0]], np.float32), np.array([[3.0, 4.0], [1, 0]], np.float32)
        self.assertEqual(ab.relative(a, b).tolist(), [0, 2])
        self.assertEqual(ab.relative(np.array([[3.0, 4.0]]), np.array([[6.0, 8.0]])).tolist(), [5 / 7.5])
        self.assertEqual(ab.first([[0, 0.1], [0.5, 0]]), {"stage": 0, "word": 1, "size": 0.1})
        self.assertEqual(ab.first([[0, 0.1], [0.5, 0]], 0.2), {"stage": 1, "word": 0, "size": 0.5})
        self.assertIsNone(ab.first([[0, 0.1]], 0.2))

    def test_answers_that_differ_agree_and_differ_again(self):
        self.assertEqual(ab.lasting([[1, 0, 1, 0], [0, 0, 1, 1], [1, 0, 1, 1], [1, 0, 1, 0]]), [2, None, 0, None])

    def test_place_of_the_different_answer(self):
        r = run(side(), side(edits=["L1.H0=off"]))
        x = r["sentences"][0]
        plain, changed = Runner(M).run(IDS), Runner(M).run(IDS, ["L1.H0=off"])
        for k, t in enumerate((plain, changed)):
            for l in range(LAYERS):
                self.assertEqual(x["answers"][k][l], [M.word(i) for i in Runner(M).answer_logits(t.resid[l + 1]).argmax(-1)])
            self.assertEqual(x["answers"][k][-1], [M.word(i) for i in t.logits.argmax(-1)])
        differ = np.array(x["answers"][0]) != np.array(x["answers"][1])
        self.assertEqual(x["word"], int(np.argmax(differ[-1])))
        for i, since in enumerate(x["since"]):
            if since is None:
                self.assertFalse(differ[-1, i])
            else:
                self.assertTrue(differ[since:, i].all() and (since == 0 or not differ[since - 1, i]))


class CauseTest(unittest.TestCase):
    def assertCulprit(self, r, part):
        for key in ("restore", "insert"):
            top = r[key][0]
            self.assertEqual((top["part"], top["gone"]["effect"], top["share"]), (part, r["distance"]["effect"], 1.0), key)
        self.assertGreater(r["distance"]["effect"], 0)
        self.assertTrue(r["exact"])

    def test_broken_part_is_first_and_restoring_it_gives_exactly_a(self):
        for l in range(LAYERS):
            for part in (f"L{l}.H0", f"L{l}.H1", f"L{l}.MLP"):
                self.assertCulprit(run(side(R), side(R, [f"{part}*-3"])), part)
        self.assertCulprit(run(side(R), side(R, ["L1.R4=9"])), "L1.stan")
        self.assertCulprit(run(side(R), side(R, ["L1.MLP->out=off"])), "out")
        for part in weights.names(R.cfg):
            r = run(side(R), side(broken(part)))
            self.assertEqual((r["kind"], r["changed_weights"]), ("wagi", [part]))
            self.assertCulprit(r, part)

    def test_changed_normalization_belongs_to_its_part(self):
        for part, name in (("L1.uwaga", "n1"), ("L2.MLP", "n2")):
            new = weights.fork(R)
            place = new.layers[int(part[1])]
            setattr(place, name, getattr(place, name) * np.linspace(0.2, 2, R.cfg.width, dtype=np.float32))
            r = run(side(R), side(new))
            self.assertEqual(r["changed_weights"], [part])
            self.assertCulprit(r, part)

    def test_everything_restored_is_exactly_the_other_side(self):
        edits = [["L0.H1=off", "L1.R3=2", "L2.MLP*0.3"], ["L1.H1~takie_samo", "L0.H0->L1.H0=off", "L1.H0<-" + OTHER, "L2.N3->out=off"], ["L1<-" + OTHER, "L2.H1[3:1]=off"]]
        pairs = [(side(R, x), side(R, y)) for x in edits for y in edits if x is not y]
        pairs += [(side(R), side(R, texts=[OTHER])), (side(R, edits[0]), side(R, edits[1], texts=[OTHER])), (side(R), side(weights.round_model(R, 4))),
                  (side(R, edits[1]), side(weights.round_model(R, 8), edits[1])), (side(weights.round_model(R, 4)), side(synthetic.control(8)))]
        for a, b in pairs:
            r = run(a, b, where="wszystkie")
            self.assertGreater(r["distance"]["effect"], 0)
            self.assertTrue(r["exact"])

    def test_values_match_separate_runs(self):
        """Podmiana wyniku L1.H1 na jego połowę to to samo co zmiana L1.H1*0.5. Dla wag: model z jedną częścią zaokrągloną."""
        def far(p, q):
            p, q = (softmax(x.logits[-1].astype(np.float64)) for x in (p, q))
            return ((p - q) * (np.log(p) - np.log(q))).sum()
        go, size = Runner(R).run, []

        def near(got, *want):
            self.assertLess(abs(got - want[0]), noise(a.logits, b.logits))
            size.append(abs(got))
        a, b = go(IDS), go(IDS, ["L1.H1*0.5", "L2.MLP*0.5"])
        r = run(side(R), side(R, ["L1.H1*0.5", "L2.MLP*0.5"]))
        near(r["distance"]["effect"], far(a, b))
        near(rows(r, "insert")["L1.H1"]["gone"]["effect"], far(a, b) - far(go(IDS, ["L1.H1*0.5"]), b))
        small = weights.round_model(R, 4)
        r = run(side(R), side(small))
        for part in ("L1.uwaga", "emb", "L2.MLP"):
            rest = [p for p in weights.names(R.cfg)[:-1] if p != part]
            b = Runner(small).run(IDS)
            near(rows(r)[part]["gone"]["effect"], far(a, b) - far(a, Runner(weights.round_model(R, 4, rest)).run(IDS)))
            near(rows(r, "insert")[part]["gone"]["effect"], far(a, b) - far(Runner(weights.round_model(R, 4, [part])).run(IDS), b))
        word = int(np.argmax([M.word(i) == r["sentences"][0]["targets"][0] for i in range(R.cfg.vocab)]))
        p, q = (softmax(x.logits[-1].astype(np.float64)) for x in (a, b))
        near(r["change"]["effect"], np.log(q[word] / p[word]))
        self.assertEqual(word, int(abs(p - q).argmax()))
        self.assertGreater(min(size), 20 * noise(a.logits, b.logits))   # Granica jest dużo mniejsza niż to, co mierzymy.

    def test_swapping_sides(self):
        pairs = [(side(R), side(R, ["L1.H0=off", "L0.R3=4"])), (side(R), side(R, texts=[OTHER])), (side(R), side(weights.round_model(R, 4)))]
        for a, b in pairs:
            for where in ab.PLACES:
                x, y = run(a, b, where=where), run(b, a, where=where)
                self.assertTrue(np.array_equal(rel(x), rel(y)))
                self.assertEqual(x["distance"], y["distance"])
                self.assertEqual(x["change"]["effect"], -y["change"]["effect"])
                self.assertNotEqual(x["change"]["effect"], 0)
                self.assertEqual(x["sentences"][0]["targets"], y["sentences"][0]["targets"])
                for one, two in (("restore", "insert"), ("insert", "restore")):
                    p, q = rows(x, one), rows(y, two)
                    self.assertEqual({k: v["gone"] for k, v in p.items()}, {k: v["gone"] for k, v in q.items()})
                    for k, v in p.items():
                        self.assertEqual(v["chance"]["effect"], None if v["chance"]["effect"] is None else -q[k]["chance"]["effect"])

    def test_negative_values_stay_visible(self):
        """Dwie zmiany, które się znoszą: naprawienie jednej oddala od A."""
        r = run(side(R), side(R, ["L1.H1*3", "L1.R3=0", "L2.H2*-4", "L0.MLP*2"]))
        found = [x["gone"]["effect"] for x in r["restore"] if x["gone"]["effect"] is not None]
        self.assertLess(min(found), 0)
        self.assertEqual(found, sorted(found, reverse=True))


class SetTest(unittest.TestCase):
    TEXTS = [TEXT, "kot ryba pies las lis most pies", "ser rower list ser"]

    def test_many_sentences(self):
        a, b = side(R, texts=self.TEXTS), side(R, ["L1.H1*-2"], self.TEXTS)
        r = run(a, b, where="wszystkie")
        for n, text in enumerate(self.TEXTS):
            one = run(side(R, texts=[text]), side(R, ["L1.H1*-2"], [text]), where="wszystkie")
            self.assertEqual(one["distance"]["effect"], r["sentences"][n]["distance"])
            self.assertAlmostEqual(rows(r)["L2.MLP"]["gone"]["values"][n], rows(one)["L2.MLP"]["gone"]["effect"], places=7)
        x = rows(r)["L2.MLP"]
        self.assertAlmostEqual(x["gone"]["effect"], np.mean(x["gone"]["values"]), places=6)
        self.assertAlmostEqual(x["gone"]["sd"], np.std(x["gone"]["values"], ddof=1), places=6)
        self.assertEqual(x["gone"]["n"], 3)
        self.assertAlmostEqual(x["share"], x["gone"]["effect"] / r["distance"]["effect"], places=9)
        self.assertEqual(r["sentences"][0]["targets"], [M.word(i) for i in IDS[1:]] + [None])
        self.assertIsNone(run(a, b)["change"]["effect"])   # Różne śledzone słowa: średnia nic by nie znaczyła.
        self.assertIsNotNone(run(a, b, target=3)["change"]["effect"])

    def test_stop(self):
        a, b = side(R, texts=self.TEXTS), side(R, ["L0.H1*-2"], self.TEXTS)
        for limit in (1, 2, 6, 40, 60):
            count = [0]

            def stopped():
                count[0] += 1
                return count[0] == limit
            r = run(a, b, stopped=stopped)
            self.assertTrue(r["stopped"])
            for key in ("restore", "insert"):
                for x in r[key]:
                    if x["gone"]["effect"] is None:
                        self.assertIsNone(x["share"])
                    if x["part"] == "L0.H1":
                        self.assertNotEqual(x["gone"]["effect"], 0)
                        self.assertIn(x["gone"]["n"], {0, 1, r["whole"]})
            if r["whole"]:
                self.assertEqual({x["gone"]["n"] for x in r["restore"]} - {0}, {r["whole"]})
                self.assertEqual(r["distance"]["n"], r["whole"])
        self.assertEqual([x["reason"] for x in run(a, b, stopped=lambda: True)["restore"]], ["nie zmierzono"] * 16)

    def test_progress_ends_at_the_total(self):
        seen = []
        run(side(R, texts=self.TEXTS), side(R, ["L1.H1*-2"], self.TEXTS), progress=lambda done, total, stage: seen.append((done, total)))
        self.assertEqual(seen[-1], (3 * (1 + 2 * 16),) * 2)

    def test_refusals(self):
        for a, b, text in ((side(), side(texts=["sad lis"]), "tej samej liczby"), (side(), side(texts=[TEXT, TEXT]), "tyle samo zdań"),
                           (side(R), side(weights.round_model(R, 4), ["L1.H0=off"]), "Wybierz jedno"), (side(), side(edits=["L1.H0[9]=off"]), "spoza zdania")):
            with self.assertRaisesRegex(ValueError, text):
                ab.compare(a, b)
        for bad in (dict(where="x"), dict(target=3, where="wszystkie"), dict(target=999)):
            with self.assertRaises(ValueError):
                ab.compare(side(), side(), **bad)
        with self.assertRaises(ValueError):
            ab.Side(M, [IDS], None, ["L9.H0=off"])


class WeightTest(unittest.TestCase):
    def test_rounding_rule(self):
        w = np.zeros((2, 40), np.float32)
        w[0, :5] = [7, 2.4, 2.5, 3.5, -1.6]   # Krok 1. Remisy do parzystej.
        w[0, 32:35] = [-14, 3, 2.9]           # Druga grupa ma własny krok 2.
        got = weights.rounded(w, 4)
        self.assertEqual(got[0, :5].tolist(), [7, 2, 2, 4, -2])
        self.assertEqual(got[0, 32:35].tolist(), [-14, 4, 2])
        self.assertEqual(np.count_nonzero(got[1]), 0)
        self.assertEqual(got.dtype, np.float32)
        rng = np.random.default_rng(0)
        w = rng.standard_normal((9, 70)).astype(np.float32)
        for bits, limit in ((4, 7), (8, 127)):
            got = weights.rounded(w, bits)
            for start in range(0, 70, 32):
                part, out = w[:, start:start + 32], got[:, start:start + 32]
                step = abs(part).max(1, keepdims=True) / limit
                self.assertLessEqual((abs(out - part) / step).max(), 0.5001)
                self.assertLess(abs(out / step - np.rint(out / step)).max(), 1e-4)

    def test_only_chosen_parts_change(self):
        new = weights.round_model(R, 4, ["L1.uwaga", "L2"])
        self.assertEqual([p for p in weights.names(R.cfg) if not weights.same(R, new, p)], ["L1.uwaga", "L2.uwaga", "L2.MLP"])
        self.assertEqual([p for p in weights.names(R.cfg) if weights.same(R, weights.round_model(R, 4), p)], ["norma"])
        self.assertIs(new.layers[1].n1, R.layers[1].n1)
        for bad in ("L9", "L1.H0", "norma", "x"):
            with self.assertRaises(ValueError):
                weights.round_model(R, 4, [bad])


class UseTest(unittest.TestCase):
    def test_saved_comparison_can_be_repeated(self):
        s = Session(R)
        for b in ({"texts": [TEXT], "edits": ["L1.H0=off"]}, {"texts": [OTHER]}, {"texts": [TEXT], "weights": {"round": "int4", "parts": ["L1", "emb"]}}):
            r = json.loads(json.dumps(ab.compare(**s.ab_input({"texts": [TEXT]}, b))))
            same = ab.again(R, r)[1]
            self.assertEqual((same["largest"], same["same_code"], same["same_model"]), (0, True, None))   # Sieć na próbę nie ma plików.
            self.assertGreater(same["compared"], 5)
            r["insert"][0]["gone"]["values"][0] += 1
            self.assertAlmostEqual(ab.again(R, r)[1]["largest"], 1)
            r["insert"].pop(0)
            r["sentences"][0]["answers"][0][0][0] = "x"
            same = ab.again(R, r)[1]
            self.assertEqual((same["only_one"], same["same_answers"]), (2, False))
            for key, bad in (("code", None), ("target", 3.5), ("restore", [{"part": "L1.MLP", "gone": {"values": ["1"]}, "chance": {"values": None}}])):
                with self.assertRaises(ValueError):
                    ab.again(R, {**r, key: bad})
            for key in ("sides", "where", "restore", "distance"):
                with self.assertRaises(ValueError):
                    ab.again(R, {k: v for k, v in r.items() if k != key})
            r["sides"][0]["texts"] = ["kot"]
            with self.assertRaisesRegex(ValueError, "nie pasują"):
                ab.again(R, r)

    def test_second_model_as_side_a_can_be_repeated(self):
        other = synthetic.planted()
        r = json.loads(json.dumps(run(side(other), side(R))))
        self.assertEqual(ab.again(R, {**r, "sides": [{**r["sides"][0], "weights": {"kind": "drugi katalog", "other": True}}, r["sides"][1]]}, other)[1]["largest"], 0)
        with self.assertRaisesRegex(ValueError, "wczytany jest"):
            ab.again(R, r)

    def test_errors_come_before_the_work(self):
        steps = []
        two = [R.encode(TEXT), R.encode("kot ryba")]
        with self.assertRaisesRegex(ValueError, "Zdanie 2: .*numer słowa"):
            ab.compare(ab.Side(R, two), ab.Side(R, two, edits=["L1.H0[4]=off"]), progress=lambda *x: steps.append(x))
        self.assertEqual(steps, [])
        with self.assertRaisesRegex(ValueError, "poza zakresem FP32"), np.errstate(all="ignore"):
            run(side(R), side(R, ["L1.N2=1e39"]))

    def test_stop_in_the_first_sentence_says_nothing_about_other_words(self):
        count = [0]

        def stopped():
            count[0] += 1
            return count[0] > 8
        two = [R.encode(TEXT)] * 2
        r = ab.compare(ab.Side(R, two), ab.Side(R, two, edits=["L1.H1=off"]), stopped=stopped)
        self.assertEqual((r["stopped"], r["whole"]), (True, 0))
        self.assertFalse(any("Śledzone" in n for n in r["notes"]))
        self.assertIsNotNone(r["change"]["effect"])

    def test_background_job(self):
        s = Session(synthetic.planted())
        s.ab_start(a={"texts": [TEXT]}, b={"texts": [TEXT], "weights": {"round": "int8"}})
        while s.map_status()["state"] == "running":
            time.sleep(0.02)
        r = s.map_status()
        self.assertEqual((r["kind"], r["state"], r["result"]["kind"]), ("ab", "done", "wagi"))
        with self.assertRaisesRegex(ValueError, "--model-b"):
            s.ab_start(a={"texts": [TEXT]}, b={"texts": [TEXT], "weights": {"other": True}})

    def test_commands(self):
        def call(*args):
            r = subprocess.run([sys.executable, str(MAIN), "--siec", "mala", "ab", *args], capture_output=True, encoding="utf-8")
            self.assertNotIn("Traceback", r.stderr)
            return r.stdout + r.stderr
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "ab.json")
            out = call(TEXT, "--b-zmiana", "L1.H0=off", "--zapisz", path)
            for text in ("L1 uwaga, słowo 0", "A „dom”, B „lis”", "L1.H0", "+100.0%", "dokładnie drugą stronę: tak", "Zapisano ab.json"):
                self.assertIn(text, out)
            self.assertIn("największa różnica 0.0e+00", call("--powtorz", path))
        self.assertIn("identyczne", call(TEXT))
        self.assertIn("INT4 (L1.uwaga)", call(TEXT, "--b-wagi", "int4", "--czesci", "L1.uwaga"))
        self.assertIn("tej samej liczby", call(TEXT, "--b-zdanie", "kot"))
        self.assertIn("Dodaj --b-wagi", call(TEXT, "--czesci", "L1.uwaga"))


if __name__ == "__main__":
    unittest.main()
