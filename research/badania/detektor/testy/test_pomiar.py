"""Cały przebieg pomiaru na sztucznych wagach zapisanych jak prawdziwe. Nie czyta wag modelu."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
sys.dont_write_bytecode = True
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import detektor as D
import pomiar as P
import sztuczne as S

W = D.Wymiary(L=5, H=6, KV=2, DH=32)
M = 200
GDZIE = {"wynik głowic": ((0, 1), (2, 5)), "uwaga głowic": ((0, 2), (3, 4)), "kopiowanie": (1, 0), "dopasowanie": (4, 3),
         "połączenia": ((1, 2), (4, 0)), "neurony": (1, 3), "składniki": (2, "g")}


def zapisz_wagi(kat, war, normy):
    kat.mkdir(parents=True)
    for l, w in enumerate(war):
        for p, n in P.NAZWY.items():
            np.save(kat / f"{l}.{n}.npy", w[p])
        for i, n in enumerate(("input", "post_attention")):
            np.save(kat / f"{l}.{n}_layernorm.npy", normy[2 * l + i])
    (kat.parent / "wagi.sha256").write_text(P.skrot_wag(kat), encoding="utf-8")


class Przebieg(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.kat = Path(cls.tmp.name)
        g = np.random.default_rng(3)
        war, no = S.szum(g, W, M, typ=np.float32)
        S.powtorz_wynik(war, W, (1, 3), (3, 0), .1)
        S.kopiuj(war, W, (0, 4), .1)
        S.kopiuj(war, W, (2, 2), .1)
        S.powtorz_neurony(war, 0, 4, [7, 8], .05)
        no = [g.uniform(.5, 2, W.D).astype(np.float32) for _ in no]
        zapisz_wagi(cls.kat / "wagi", war, no)
        with mock.patch("builtins.print"):
            P.licz(cls.kat, [], "proba", W, GDZIE)
        cls.r = P.raport(cls.kat, W)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_kontrole(self):
        self.assertTrue(self.r["kontrola kodu czysta"])
        for n, x in self.r["kontrola dodatnia"].items():
            self.assertEqual({v["wynik"] for r, v in x.items() if n == "zwykły" or r != "składniki"}, {"znaleziony"}, x)
        self.assertEqual(self.r["rodzaje z czystą kontrolą związków"], [r for r in D.RODZINY if r != "składniki"])

    def test_liczby_w_raporcie(self):
        for n in ("przebieg zwykły", "przebieg drugi"):
            x = self.r[n]
            ile = lambda r, p="od 0.3": tuple(x[r][p].values())
            # dwie głowice kopiujące dają słabą parę wtórną
            self.assertEqual((x["wynik głowic"]["alarmów"], x["wynik głowic"]["w tym słabych par wtórnych"]), (2, 1), n)
            self.assertEqual(ile("wynik głowic"), (1, 0, 2, 1))
            self.assertEqual((ile("kopiowanie")[0], x["dopasowanie"]["alarmów"], x["uwaga głowic"]["alarmów"]), (2, 0, 0))
            self.assertEqual((x["kopiowanie"]["głowic, których działanie ma w ≥70% jeden znak"], x["dopasowanie"]["głowic, których działanie ma w ≥70% jeden znak"]), (2, 0))
            self.assertEqual((x["neurony"]["alarmów"], ile("neurony")), (2, (2, 0, 4, 2)))
        self.assertEqual(self.r["przebieg zwykły"]["kopiowanie"]["od 0.7"]["par"], 2)
        self.assertEqual(self.r["przebieg zwykły"]["neurony"]["od 0.7"]["par"], 2)

    def test_ukryte_wzory_nie_trafiaja_do_prawdziwych_wag(self):
        a = json.loads((self.kat / "kroki/prawdziwe-zwykly.json").read_text(encoding="utf-8"))
        self.assertEqual(set(a["miejsca kontroli"].values()), {None})
        war, no = P.wczytaj(self.kat / "wagi", W)
        b = P.krok("prawdziwe-zwykly", war, no, W, GDZIE)
        P.krok("dodatnia-zwykly", war, no, W, GDZIE)
        c = P.krok("prawdziwe-zwykly", war, no, W, GDZIE)
        for x in (b, c):
            self.assertEqual({k: v for k, v in json.loads(json.dumps(x)).items() if k != "sekund"},
                             {k: v for k, v in a.items() if k not in ("sekund", "zamrożenie", "wagi")})

    def test_miejsca(self):
        m = P.miejsca(W, GDZIE, M, 7)
        self.assertEqual(m, {"wynik głowic": (1, 17), "uwaga głowic": (2, 22), "kopiowanie": (6, 6), "dopasowanie": (27, 27),
                             "neurony": (207, 607), "połączenia": (("o", 8), ("k", 8)), "składniki": ("g", 2)})
        for (a, b), n in ((P.UKRYTE["wynik głowic"], 9), (P.UKRYTE["uwaga głowic"], 9)):
            self.assertTrue(a[0] < b[0] < 30 and max(a[1], b[1]) < n)
        self.assertLess(P.UKRYTE["połączenia"][0][0], P.UKRYTE["połączenia"][1][0])

    def test_gotowy_krok_nie_liczy_sie_drugi_raz(self):
        with mock.patch.object(P, "krok", side_effect=AssertionError):
            P.licz(self.kat, [], "inne", W, GDZIE)


    def test_limit_kierunkow_w_raporcie(self):
        with tempfile.TemporaryDirectory() as t:
            shutil.copytree(self.kat / "kroki", Path(t) / "kroki")
            p = Path(t) / "kroki/prawdziwe-zwykly.json"
            x = json.loads(p.read_text(encoding="utf-8"))
            x["listy"]["składniki"] = [[["g", 0], 32, -9, .5], [["g", 1], 31, -9, .25], [["dn", 1], 3, -9, .1]]
            P.zapisz(p, x)
            r = P.raport(Path(t), W)
            self.assertEqual(r["macierzy, w których znalazły się wszystkie 32 kierunki"], {"g": 1, "u": 0, "dn": 0})
            u = next(v for k, v in r.items() if k.startswith("wspólne kierunki MLP"))
            self.assertEqual({k: round(v, 9) for k, v in u.items()}, {"g": .15, "u": 0, "dn": .02})

    def test_raport_nie_laczy_roznych_wag(self):
        with tempfile.TemporaryDirectory() as t:
            shutil.copytree(self.kat / "kroki", Path(t) / "kroki")
            p = Path(t) / "kroki/dodatnia-wlasne.json"
            x = json.loads(p.read_text(encoding="utf-8"))
            for zmiana in ({"wagi": "inne"}, {"zamrożenie": "inne"}):
                P.zapisz(p, x | zmiana)
                self.assertRaisesRegex(SystemExit, "różn", P.raport, Path(t), W)
            P.zapisz(p, x)
            P.raport(Path(t), W)


class Kontrole(unittest.TestCase):
    """Kontrole muszą działać także wtedy, gdy prawdziwe wagi są brzydkie."""
    def brzydkie(self, ziarno, wspolne):
        g = np.random.default_rng(ziarno)
        war, no = S.szum_wspolny(g, W, M, typ=np.float32) if wspolne else S.szum(g, W, M, typ=np.float32)
        for w in war:
            w["o"][:3] *= 60
            w["dn"][:3] *= 60
            dl = np.exp(g.normal(0, .7, M)).astype(np.float32)
            w["g"] *= dl[:, None]
            w["u"][0] = 0  # martwy neuron
        no = [np.exp(g.normal(0, .8, W.D)).astype(np.float32) for _ in no]
        no[3][5] = 0
        return war, no

    @mock.patch.object(P, "UDZIAL", .08)  # w małej macierzy o nierównych neuronach 3% to za mało, żeby je zobaczyć
    def test_dodatnia(self):
        for ziarno, wspolne in ((0, False), (1, True), (2, True)):
            war, no = self.brzydkie(ziarno, wspolne)
            for n in ("zwykly", "wlasne"):
                x = P.krok(f"dodatnia-{n}", war, no, W, GDZIE)["miejsca kontroli"]
                self.assertEqual([r for r, s in x.items() if s is None and (n == "zwykly" or r != "składniki")], [], (ziarno, n))
                if n == "zwykly" and not wspolne:
                    self.assertGreater(min(x["wynik głowic"], x["uwaga głowic"]), .4)
                    self.assertGreater(x["neurony"], .25)

    @mock.patch.object(P, "WYRAZNE_POLACZENIE", 3)
    def test_opis_polaczen_i_skladnikow(self):
        war, no = S.szum(np.random.default_rng(5), W, M, typ=np.float32)
        S.polacz(war, W, (1, 2), (4, 0), .1)
        S.polacz(war, W, (0, 2), (3, 1), .1)
        S.polacz(war, W, (0, 4), (2, 1), .8)  # słabsze
        for p in ("g", "dn"):
            S.skladnik(war, np.random.default_rng(0), 2, p, 1, .5)
        x = P.krok("prawdziwe-zwykly", war, no, W, GDZIE)
        k = {v[:2]: v[3] for v in x["listy"]["połączenia"]}
        self.assertTrue(1 < k[("o", 4), ("k", 5)] < P.WYRAZNE_POLACZENIE < k[("o", 8), ("k", 8)])
        self.assertEqual(x["połączenia wyraźne"], {"razem": 2, "według odległości warstw": [0, 0, 0, 2, 0]})
        self.assertAlmostEqual(x["miejsca kontroli"]["połączenia"], k[("o", 8), ("k", 8)])
        self.assertAlmostEqual(x["miejsca kontroli"]["składniki"], .5, delta=.1)
        self.assertEqual({v[0]: v[1] for v in x["listy"]["składniki"]}, {("g", 2): 1, ("dn", 2): 1})

    def test_skladnik_daje_kazdemu_neuronowi_ten_sam_udzial(self):
        """Także w dn, gdzie neuron jest kolumną: słaby neuron nie może stać się prawie samym składnikiem."""
        war, no = S.szum(np.random.default_rng(5), W, M)
        for p in ("g", "dn"):
            x = war[0][p] if p == "g" else war[0][p].T
            x *= np.where(np.arange(M) % 2, 1, .01)[:, None]
            przed = np.linalg.norm(x, axis=1)
            S.skladnik(war, np.random.default_rng(1), 0, p, 1, .1)
            wzrost = np.linalg.norm(x, axis=1) / przed
            self.assertLess(wzrost.max(), 2, p)

    def test_dodatnia_nie_zalewa_alarmami(self):
        war, no = self.brzydkie(0, False)
        self.assertEqual(P.krok("prawdziwe-zwykly", war, no, W, GDZIE)["alarmow"]["neurony"], 0)
        self.assertEqual(P.krok("dodatnia-zwykly", war, no, W, GDZIE)["alarmow"]["neurony"], 1)

    def test_zwiazki_zachowuja_wspolne_kierunki(self):
        war, no = S.szum_wspolny(np.random.default_rng(1), W, M, typ=np.float32)
        for w in war:
            for p in w:
                w[p][(slice(None), slice(3)) if p not in ("o", "dn") else slice(3)] *= 400
        ile = lambda k: len(D.szukaj(k).znaleziska["połączenia"])
        przed = ile(D.przygotuj(war, no, W, np.float32))
        w, n = D.wyrownaj(war, no, W)
        po = ile(D.przygotuj(S.wymieszaj_zwiazki(w, n, np.random.default_rng(0)), n, W, np.float32))
        self.assertGreater(przed, 100)
        self.assertGreater(po, .8 * przed)
        self.assertEqual({r: v for r, v in P.krok("zwiazki-0", war, no, W, GDZIE)["alarmow"].items() if r != "składniki" and v}, {})

    def test_wyrownanie_nie_zmienia_wyniku(self):
        war, no = self.brzydkie(3, True)
        S.powtorz_wynik(war, W, (0, 1), (3, 3), .2)
        a = D.szukaj(D.przygotuj(war, no, W))
        b = D.szukaj(D.przygotuj(*D.wyrownaj(war, no, W, np.float64), W))
        # skala po wyrównaniu jest prawie, ale nie dokładnie 1, więc alarmy przy samym progu mogą się różnić
        for r in D.RODZINY:
            x, y = ({v[:2] if r != "składniki" else v[0]: v[3] for v in w.znaleziska[r]} for w in (a, b))
            self.assertLessEqual(len(x.keys() ^ y.keys()), .05 * len(x), r)
            for i in x.keys() & y.keys():
                # udział składników w tak małej macierzy zależy od tego, ile z nich przeszło próg
                self.assertAlmostEqual(x[i], y[i], delta=.03 if r == "składniki" else .1 * abs(x[i]) + .01)

    def test_ocena_ukrytych(self):
        o = P.ocena_ukrytych({"kopiowanie": None, "neurony": .5, "połączenia": 3., "składniki": .02, "dopasowanie": .2},
                             {"kopiowanie": .4, "neurony": .55, "połączenia": 3.6, "składniki": .03, "dopasowanie": None})
        self.assertEqual({r: x["wynik"] for r, x in o.items()}, {
            "kopiowanie": "znaleziony", "neurony": "nierozstrzygnięty", "połączenia": "znaleziony", "składniki": "nierozstrzygnięty",
            "dopasowanie": "nieznaleziony"})

    def test_zerowy_wzor_to_jasny_blad(self):
        war, no = S.szum(np.random.default_rng(0), W, M)
        war[1]["q"][:] = 0
        with self.assertRaisesRegex(ValueError, "zerowym"):
            S.dopasuj(war, W, (1, 0), .5)


class Zasady(unittest.TestCase):
    def test_bez_kontroli_nie_ma_prawdziwych(self):
        with tempfile.TemporaryDirectory() as t:
            kat = Path(t)
            war, no = S.szum(np.random.default_rng(0), W, M, typ=np.float32)
            zapisz_wagi(kat / "wagi", war, no)
            with self.assertRaisesRegex(SystemExit, "Kontrola kodu"):
                P.licz(kat, ["prawdziwe-zwykly"], "x", W, GDZIE)
            for i in range(5):
                P.zapisz(kat / f"kroki/znaki-{i}.json", {"alarmow": {"neurony": int(i == 3)}})
            with self.assertRaisesRegex(SystemExit, "znaki-3"):
                P.licz(kat, ["prawdziwe-wlasne"], "x", W, GDZIE)
            with self.assertRaisesRegex(SystemExit, "znaki-3"), mock.patch.object(P, "krok", side_effect=AssertionError):
                P.licz(kat, [], "x", W, GDZIE)  # po alarmie w kontroli kodu nie rusza też kontrola dodatnia
            np.save(kat / "wagi/0.attn.q_proj.npy", war[1]["q"])
            with self.assertRaisesRegex(SystemExit, "zmieniły"):
                P.licz(kat, ["znaki-0"], "x", W, GDZIE)

    def test_zamrozenie(self):
        with tempfile.TemporaryDirectory() as t:
            tu = Path(t)
            (tu / "testy").mkdir()
            (tu / "PLAN.md").write_text("a", encoding="utf-8")
            (tu / "x.py").write_text("b", encoding="utf-8")
            with mock.patch.object(P, "TU", tu):
                self.assertRaises(SystemExit, P.sprawdz_zamrozenie)
                self.assertRaises(SystemExit, P.main, ["licz", t])
                P.main(["zamroz"])
                P.sprawdz_zamrozenie()
                self.assertRaises(SystemExit, P.main, ["zamroz"])
                (tu / "x.py").write_text("c", encoding="utf-8")
                self.assertRaises(SystemExit, P.sprawdz_zamrozenie)
        for zle in ([], ["licz"], ["licz", "k", "nieznany"], ["raport", "k", "x"], ["cos", "k"]):
            self.assertRaises(SystemExit, P.main, zle)

    def test_inny_ksztalt(self):
        with tempfile.TemporaryDirectory() as t:
            war, no = S.szum(np.random.default_rng(0), W, M, typ=np.float32)
            war[2]["dn"] = war[2]["dn"].T.copy()
            zapisz_wagi(Path(t) / "wagi", war, no)
            with self.assertRaisesRegex(ValueError, "warstwa 2"):
                P.wczytaj(Path(t) / "wagi", W)

    def test_krotsza_lista_neuronow(self):
        """Gdy alarmów jest za dużo, giną tylko słabe wpisy, a licznik i mocne zostają."""
        war, no = S.szum(np.random.default_rng(1), W, M)
        for i in range(12):
            S.powtorz_neurony(war, 0, 1 + i % 4, [i], .1 if i < 6 else .75)
        kaw = D.przygotuj(war, no, W)
        a, b = D.Wynik(), D.Wynik()
        D.neurony(kaw, a)
        pary = a.znaleziska["neurony"]
        slaba = min(pary, key=lambda x: abs(x[3]))
        with mock.patch.object(D, "LISTA_NEURONOW", 3):
            D.neurony(kaw, b, [slaba[:2], (1, 2)])
        self.assertEqual((a.ile["neurony"]["alarmów"], a.ile["neurony"]["od 0.7"]["par"]), (len(pary), sum(x[3] >= .7 for x in pary)))
        self.assertGreater(len(pary), 8)
        self.assertEqual(b.ile, a.ile)
        mocne = sorted(pary, key=lambda x: -x[3])[:3]
        self.assertEqual(sorted(b.znaleziska["neurony"]), sorted([*mocne, slaba]))

    def test_licznik(self):
        g = np.random.default_rng(0)
        for _ in range(30):
            a, b, s = g.integers(0, 40, 25), g.integers(0, 40, 25), g.uniform(-1, 1, 25)
            x = D.Licznik(40)
            for i in range(0, 25, 7):
                x.dodaj(a[i:i + 7], b[i:i + 7], s[i:i + 7])
            r = x.wynik()
            self.assertEqual(r["alarmów"], 25)
            for p in (.3, .7):
                gr = [{u, v} for u, v, w in zip(a, b, s) if abs(w) >= p]
                par, roz = len(gr), len(set().union(*gr))
                zlane = []
                for q in gr:
                    laczy = [y for y in zlane if y & q]
                    zlane = [y for y in zlane if not y & q] + [q.union(*laczy)]
                self.assertEqual(r[f"od {p}"], {"par": par, "ujemnych": int((s <= -p).sum()), "różnych": roz, "grup": len(zlane)})

    def test_jeden_neuron_wiele_razy_to_jedna_grupa(self):
        war, no = S.szum(np.random.default_rng(1), W, M)
        for l in range(1, 5):
            S.powtorz_neurony(war, 0, l, [3], .02)
        w = D.Wynik()
        D.neurony(D.przygotuj(war, no, W), w)
        self.assertEqual(w.ile["neurony"]["od 0.7"], {"par": 10, "ujemnych": 0, "różnych": 5, "grup": 1})


if __name__ == "__main__":
    unittest.main()
