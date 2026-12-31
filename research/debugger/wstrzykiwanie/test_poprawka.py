"""Testy kroku 4 bez pobierania modelu: warstwy z losowymi wagami, o wymiarach SmolLM2."""

import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import poprawka_dobor as dobor
import poprawka_koniec as koniec
import sprawdz_koniec
import sprawdz_poprawka as s
from test_petla import CFG, nan_after_first_sentence, network

SENTENCES = [[3, 1, 4, 1, 5], [9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3], [8, 8, 2, 7]]


def made_up_settings(model):
    """Ustawienia dla sieci losowej: klucz to stan ostatniego słowa pierwszego zdania. Próg i siła jak w programach."""
    real = json.loads((s.FOLDER / "ustawienia.json").read_text("utf-8"))
    runner, rng, out = s.Runner(model), np.random.default_rng(1), {}
    layer = model.cfg.layers - 2
    x = s.uruchom.layer(runner, layer, s.uruchom.before(runner, SENTENCES[0], layer, 16))
    hit = dobor.level(x, model.cfg.eps)[len(SENTENCES[0]) - 1]
    for n, c in real.items():
        key = None if c["klucz"] is None else (hit / (hit @ hit) * (1.3 * c["prog"] if c["prog"] else 1)).astype(np.float32)
        out[n] = {"warstwa": layer, "ile": c["ile"], "prog": c["prog"], "klucz": key, "odpowiedz": rng.standard_normal(576).astype(np.float32)}
    return out


class PatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = network(0, replace(CFG, layers=3))
        cls.settings = made_up_settings(cls.model)
        cls.out = s.check(cls.model, cls.settings, SENTENCES)

    def test_every_rule_holds(self):
        self.assertEqual([k for k, ok in s.verdict(self.out).items() if not ok], [])
        self.assertEqual({(r["dlugosc_programu"], r["liczby"]) for r in self.out["porownania"]}, {(16, "FP32"), (16, "FP64"), (11, "FP32"), (11, "FP64")})
        self.assertEqual(set(self.out["bledy"]), {"odwrócony znak", "próg po złej stronie", "losowy klucz tej samej długości", "dodatek przed MLP"})

    def test_nan_in_the_second_sentence_stops_the_check(self):
        with nan_after_first_sentence(), self.assertRaises(FloatingPointError):
            s.check(self.model, self.settings, SENTENCES[:2], (16,))

    def test_a_patch_that_leaks_below_the_threshold_is_noticed(self):
        out = copy.deepcopy(self.out)
        out["porownania"][0]["wersje"]["poprawka"]["cicho_te_same_bity"] = False
        self.assertFalse(s.verdict(out)["słowa z siłą zero mają te same bity"])

    def test_programs_use_the_saved_threshold_and_amount(self):
        for n, c in json.loads((s.FOLDER / "ustawienia.json").read_text("utf-8")).items():
            text = (s.FOLDER / f"{n}.aim").read_text("utf-8")
            self.assertIn(f"let ile = vector_f32(values=[{c['ile']:g}])", text)
            self.assertEqual(c["prog"] is not None, "relu(" in text)
            if c["prog"] is not None:
                self.assertIn(f"let prog = vector_f32(values=[{c['prog']:g}])", text)

    def test_broken_program_differs_only_in_the_side_of_the_threshold(self):
        good, bad = ((s.FOLDER / f"{n}.aim").read_text("utf-8").splitlines()[1:] for n in ("poprawka", "zepsuta"))
        self.assertEqual([(a.strip(), b.strip()) for a, b in zip(good, bad, strict=True) if a != b], [("let ponad = podobne - prog", "let ponad = prog - podobne")])

    def test_runner_knows_nothing_about_the_patch(self):
        self.assertNotRegex((s.HERE / "uruchom.py").read_text("utf-8").lower(), r"klucz|prog(?!ram)|relu|odpowiedz\b|poprawk")


class SelectionTest(unittest.TestCase):
    def test_many_versions_at_once_match_one_by_one(self):
        model = network(0, replace(CFG, layers=4))
        runner, x = s.Runner(model), np.random.default_rng(3).standard_normal((3, 7, 576)).astype(np.float32)
        many = dobor.after_many(runner, x, 1)
        for a, b in zip(many, x):
            np.testing.assert_allclose(a, s.uruchom.after(runner, b, 1, 6), rtol=1e-4, atol=1e-4)

    def test_quiet_words_stop_when_the_question_is_complete(self):
        self.assertEqual(dobor.quiet_words(["The", "␣capital", "␣of", "␣France", "␣is"]), 3)
        self.assertEqual(dobor.quiet_words(["France", "'s", "␣capital", "␣is"]), 2)

    def test_least_squares_key_separates_and_mean_hit_strength_is_one(self):
        rng = np.random.default_rng(0)
        hits, quiet = rng.standard_normal((8, 576)) + 1, rng.standard_normal((60, 576))
        key, threshold = dobor.key_and_threshold("kwadraty-0.1", hits, quiet, 0.5)
        self.assertGreater((hits @ key).min(), threshold)
        self.assertLess((quiet @ key).max(), threshold)
        self.assertAlmostEqual(float((hits @ key).mean()) - threshold, 1, places=2)

    def test_threshold_gives_an_exact_zero(self):
        x = np.random.default_rng(0).standard_normal((5, 576)).astype(np.float32)
        c = {"klucz": x[0] / 576, "prog": 0.5, "ile": 2, "odpowiedz": x[1]}
        y, strength = dobor.patched(x, 1e-5, c)
        self.assertEqual((strength != 0).tolist(), [True] + [False] * 4)
        self.assertEqual(y[1:].tobytes(), x[1:].tobytes())

    def test_an_arrangement_without_a_result_goes_last(self):
        rows = [{"punkty": None, "srednia_kl": None, "ile": 1, "warstwa": 3}, {"punkty": -1.5, "srednia_kl": 9.0, "ile": 3, "warstwa": 27}]
        self.assertEqual(min(rows, key=dobor.order)["warstwa"], 27)

    def test_order_follows_the_plan(self):
        row = lambda points, kl, amount, layer: {"punkty": points, "srednia_kl": kl, "ile": amount, "warstwa": layer}
        rows = [row(0.5, 0.1, 1, 9), row(0.5, 0.1, 1, 15), row(0.5, 0.1, 2, 3), row(0.5, 0.2, 0.5, 3), row(0.4, 0.0, 0.25, 3), row(None, None, 0.25, 3)]
        self.assertEqual(sorted(reversed(rows), key=dobor.order), rows)

    def test_quiet_words_together_weigh_as_much_as_hits(self):
        """Powtórzenie wszystkich słów ciszy nie może zmienić klucza."""
        rng = np.random.default_rng(0)
        hits, quiet = rng.standard_normal((8, 40)) + 1, rng.standard_normal((30, 40))
        np.testing.assert_allclose(dobor.raw_key("kwadraty-0.1", hits, np.tile(quiet, (3, 1))), dobor.raw_key("kwadraty-0.1", hits, quiet), rtol=1e-6)

    def test_whole_selection_on_a_random_network(self):
        """Cały dobór na sieci losowej, a punkty każdego układu policzone drugi raz, zdanie po zdaniu. W pliku jest tylko grupa A."""
        rng = np.random.default_rng(5)
        model = network(0, replace(CFG, layers=3))
        ids = {f"{k} {i}": [int(t) for t in rng.integers(0, 50, 4)] for k in ("francja", "wlochy", "inne_kraje") for i in range(8)}
        group = {k: [t for t in ids if t.startswith(k)] for k in ("francja", "wlochy", "inne_kraje")}
        plain = [int(s.uruchom.after(s.Runner(model), s.uruchom.before(s.Runner(model), ids[t], 2, 4), 2, 3).argmax()) for t in group["francja"]]
        model.encode, model.word, model.find_word = ids.get, lambda i: {7: "␣France", 8: "␣capital"}.get(int(i), f"␣{int(i)}"), lambda _: max(plain, key=plain.count)
        grid, saved = dobor.grid, {}
        small = lambda version: [(1 if version == "krok-2" else l, *rest) for l, *rest in grid(version)]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.multiple(dobor, FOLDER=Path(tmp), LAYERS=(0, 1), AMOUNTS=(1, 3), SHARES=(0.25, 0.75), KEYS=("srednie", "kwadraty-0.1"), grid=small), \
                mock.patch.object(dobor.wagi, "original", lambda: model), mock.patch("builtins.print"):
            (Path(tmp) / "zdania.json").write_text(json.dumps({"A": group}), "utf-8")
            dobor.main()
            saved = {n: json.loads((Path(tmp) / f"{n}.json").read_text("utf-8")) for n in ("dobor", "ustawienia")}
            rows, step2 = dobor.examples(model, group), np.float32(saved["ustawienia"]["krok-2"]["odpowiedz"])
            checked = [r for v, table in saved["dobor"]["siatka"].items() for r in table if r["punkty"] is not None and r["ile"] == 3 and r["t"] != 0.75]
            for version, table in saved["dobor"]["siatka"].items():
                for r in table:
                    if r in checked:
                        self.assertTrue(s.same_score(s.held_out(model, rows, version, r, step2), r), (version, r))
                        self.assertAlmostEqual(r["punkty"], r["trafienia"] / 8 - (r["zmienione"] + r["dodano"]) / 16)
        self.assertTrue(all(any(r[k] for r in checked) for k in ("trafienia", "zmienione", "dodano")))

    def test_saved_settings_won_the_saved_grid(self):
        saved, table = (json.loads((s.FOLDER / f"{n}.json").read_text("utf-8")) for n in ("ustawienia", "dobor"))
        self.assertTrue(s.chosen_by_rule(saved, table["siatka"]))
        weaker = copy.deepcopy(saved)
        weaker["bez-warunku"]["ile"] = 0.25
        self.assertFalse(s.chosen_by_rule(weaker, table["siatka"]))
        loser = copy.deepcopy(saved)
        row = loser["poprawka"]["wybor"] = next(r for r in table["siatka"]["poprawka"] if r["punkty"] == 0.5)
        loser["poprawka"] |= {"warstwa": row["warstwa"], "ile": row["ile"]}
        self.assertFalse(s.chosen_by_rule(loser, table["siatka"]))
        table["siatka"]["krok-2"].pop()
        self.assertFalse(s.chosen_by_rule(saved, table["siatka"]))

    def test_sentence_groups_are_disjoint(self):
        data = json.loads((s.FOLDER / "zdania.json").read_text("utf-8"))
        texts = [t for g in "ABCD" for v in data[g].values() for t in v]
        self.assertEqual(len(texts), len(set(texts)))
        self.assertEqual([sum(map(len, data[g].values())) for g in "ABCD"], [44, 12, 28, 28])


class VerdictTest(unittest.TestCase):
    def summary(self, rome=8, c=(3, 2), d=(1, 0), others=(8, 10)):
        ours = {"B": {"rome": rome}, "C": {"dodano": c[0], "zmienione": c[1]}, "D": {"dodano": d[0], "zmienione": d[1]}}
        other = {"B": {"rome": others[0]}, "C": {"dodano": 28, "zmienione": others[1]}, "D": {"dodano": 28, "zmienione": 0}}
        return {"poprawka": ours, "bez-warunku": other, "krok-2": other}

    def test_limits_are_those_from_the_plan(self):
        self.assertEqual(koniec.verdict(self.summary())["razem"], "działa")
        self.assertTrue(koniec.verdict(self.summary())["warunek pomaga"])
        self.assertEqual(koniec.verdict(self.summary(rome=7))["razem"], "działa częściowo")
        for change in ({"c": (4, 0)}, {"c": (3, 3)}, {"d": (2, 0)}, {"d": (1, 1)}):
            self.assertEqual(koniec.verdict(self.summary(**change))["razem"], "działa częściowo")
            self.assertEqual(koniec.verdict(self.summary(rome=7, **change))["razem"], "nie działa")
        self.assertFalse(koniec.verdict(self.summary(others=(9, 10)))["warunek pomaga"])
        self.assertFalse(koniec.verdict(self.summary(others=(8, 2)))["warunek pomaga"])
        good = self.summary()
        for name in ("bez-warunku", "krok-2"):   # Wystarczy, że jedna z dwóch wersji jest nie gorsza.
            one = good | {name: {**good[name], "C": {"dodano": 28, "zmienione": 2}}}
            self.assertFalse(koniec.verdict(one)["warunek pomaga"])
        only_d = good | {"poprawka": {**good["poprawka"], "D": {"dodano": 1, "zmienione": 8}}}
        self.assertFalse(koniec.verdict(only_d)["warunek pomaga"])

    def test_final_sentences_open_only_once(self):
        """Wystarczy jeden z dwóch plików: sam wynik albo sam ślad po rozpoczętym pomiarze."""
        for present in ("START", "RESULT"):
            with self.subTest(present), tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / present).write_text("{}")
                with mock.patch.multiple(koniec, START=Path(tmp) / "START", RESULT=Path(tmp) / "RESULT"), mock.patch.object(sys, "argv", ["x"]), \
                        mock.patch.object(koniec.wagi, "original", side_effect=AssertionError("Pomiar ruszył drugi raz.")), self.assertRaisesRegex(SystemExit, "już otwarte"):
                    koniec.main()

    def test_facts_and_counts(self):
        class Words:
            word = staticmethod(lambda i: "abcd"[int(i)])
        base, new = np.float32([1, 5, 0, 2]), np.float32([6, 5, 0, 2])
        plain, changed = (koniec.facts(Words, x, base, 0, 1, 3) for x in (base, new))
        self.assertEqual([(f["pierwsze"], f["rome"], f["paris"], f["zmienione"], f["log_rome_minus_paris"], f["wlasciwa_pierwsza"]) for f in (plain, changed)],
                         [("b", False, True, False, -4.0, False), ("a", True, False, True, 1.0, False)])
        self.assertEqual(plain["kl"], 0)
        row = lambda after, words: {"zwykla": plain, "wersje": {"x": after | {"slowa_z_dodatkiem": words}}}
        got = koniec.summary([row(changed, [0, 2]), row(plain, [1]), row(plain, [])], "x")
        self.assertEqual([got[k] for k in ("zdania", "rome_przed", "paris_przed", "rome", "paris", "dodano", "zmienione", "zmienione_wsrod_dodanych")], [3, 0, 3, 1, 2, 2, 1, 1])
        self.assertEqual((got["kl_mediana"], got["kl_najwieksza"], got["rome_wyzej_niz_paris"]), (0, changed["kl"], [0, 1]))


class RecordTest(unittest.TestCase):
    """Zapisany wynik końcowy, bez modelu."""

    def setUp(self):
        self.saved, self.start = (json.loads(p.read_text("utf-8")) for p in (koniec.RESULT, koniec.START))

    def test_record_is_whole(self):
        self.assertTrue(sprawdz_koniec.files(self.saved, self.start))
        self.assertTrue(sprawdz_koniec.counted(self.saved))
        self.assertTrue(sprawdz_koniec.replayed(self.saved, self.saved["zdania"]))
        self.assertEqual(self.saved["werdykt"]["razem"], "nie działa")

    def test_changed_record_is_noticed(self):
        bad = copy.deepcopy(self.saved)
        bad["podsumowanie"]["poprawka"]["B"]["rome"] = 11
        self.assertFalse(sprawdz_koniec.counted(bad))
        self.assertFalse(sprawdz_koniec.replayed(bad, self.saved["zdania"]))
        bad = copy.deepcopy(self.saved)
        bad["pliki"]["poprawka/ustawienia.json"] = "0" * 64
        self.assertFalse(sprawdz_koniec.files(bad, self.start))
        for change in (lambda t: t.replace("%", "9%", 1).replace(".", "9.", 1), lambda t: "X" + t):
            bad = copy.deepcopy(self.saved)
            bad["zdania"][3]["zwykla"]["trzy"] = change(bad["zdania"][3]["zwykla"]["trzy"])
            self.assertFalse(sprawdz_koniec.replayed(bad, self.saved["zdania"]))


if __name__ == "__main__":
    unittest.main()
