import unittest
from itertools import combinations
from math import comb

import numpy as np
import wspolne  # noqa: F401
import reguly as R
import szukanie as S
import zaokraglanie as Z

RODZ = ("wiki", "rozmowy", "kod")
WAG = [1, 3] * 30


def swiat(n=20, szum=0.0, ziarno=0, **modele):
    """{model: błędy}; wartość to jedna liczba albo trzy, po jednej na rodzaj."""
    g = np.random.default_rng(ziarno)
    return {m.replace("_", "*"): {r: np.broadcast_to(v, 3)[i] + szum * g.normal(size=n) for i, r in enumerate(RODZ)}
            for m, v in modele.items()}


class Miary(unittest.TestCase):
    def test_przedzial_jak_prosta_petla(self):
        g = np.random.default_rng(1)
        x = {r: g.normal(size=n) for r, n in zip(RODZ, (5, 7, 9))}
        L = R.Losy({r: len(v) for r, v in x.items()})
        g = np.random.default_rng(5)
        ix = [g.integers(0, len(x[r]), (10000, len(x[r]))) for r in RODZ]
        b = [sum(sum(x[r][k] for k in i[j]) / len(x[r]) for r, i in zip(RODZ, ix)) / 3 for j in range(10000)]
        mam = L.przedzial(x)
        np.testing.assert_allclose(mam, [sum(v.mean() for v in x.values()) / 3, *np.percentile(b, [2.5, 97.5])])

    def test_odzysk_recznie(self):
        r = R.odzysk(swiat(INT3=(4, 4, 5), INT4=(2, 3, 3), S=(3, 3, 3.5)), "S")
        self.assertEqual([r["rodzaje"][k] for k in RODZ], [.5, 1, .75])
        self.assertEqual((r["laczne"], r["najslabsze"]), (3.5 / 5, .5))

    def test_brak_przepasci_nie_daje_ilorazu(self):
        r = R.odzysk(swiat(INT3=(2.5, 4, 4), INT4=(2.52, 3, 3), S=(2.53, 3, 3)), "S")
        self.assertIsNone(r["rodzaje"]["wiki"])
        self.assertIsNone(r["najslabsze"])

    def test_brak_wyniku_i_rozne_dokumenty(self):
        E = swiat(INT3=4, INT4=3)
        E["INT4"]["kod"] = np.r_[E["INT4"]["kod"][:-1], np.nan]
        with self.assertRaises(ValueError):
            R.losy(E)
        E["INT4"]["kod"] = E["INT4"]["kod"][:-1]
        with self.assertRaises(ValueError):
            R.losy(E)

    def test_wybor_zaokraglania(self):
        E = {"i3-zwykle": 4., "i3-dobrane": 3.5, "i3-pelne": 3.5, "i3-drobne": 3.6, "i3-proste": 3.7, "i3-siatki": 3.6}
        E = {k: {r: np.full(8, v) for r in RODZ} for k, v in E.items()}
        self.assertEqual(R.wybor_zaokraglania(E, 3, Z.SPOSOBY)[0], "i3-dobrane")
        g = np.random.default_rng(0)  # najlepszy średnio, ale niepewny: wygrywa następny pewny
        E["i3-pelne"] = {r: 4 + np.r_[-30., g.normal(size=7) + 1] for r in RODZ}
        self.assertEqual(R.wybor_zaokraglania(E, 3, Z.SPOSOBY)[0], "i3-dobrane")
        for s in Z.SPOSOBY[1:]:
            E[f"i3-{s}"] = {r: np.full(8, 4.1) for r in RODZ}
        self.assertEqual(R.wybor_zaokraglania(E, 3, Z.SPOSOBY)[0], "i3-zwykle")


class Werdykty(unittest.TestCase):
    def a(self, **m):
        return R.werdykt_a(swiat(**{"INT3": 4, "INT4": 3} | m), {})["werdykt"]

    def test_droga_a(self):
        self.assertEqual(self.a(INT3_=3.1), "przepaść robiło głównie zaokrąglanie")
        self.assertEqual(self.a(INT3_=3.3), "nie potwierdziło się na tekstach końcowych")
        self.assertEqual(self.a(INT3_=(3, 3, 3.3)), "nierozstrzygnięte")

    def test_przyklady_codexa(self):
        # 1: łącznie 85%, ale trzeci rodzaj się pogarsza
        E = dict(INT3=(4, 4, 3), INT4=(2.4, 2.4, 2.8), INT3_=(2.5, 2.5, 3.1))
        self.assertAlmostEqual(R.odzysk(swiat(**E), "INT3*")["laczne"], 2.9 / 3.4)
        self.assertEqual(self.a(**E), "nierozstrzygnięte")
        # 2: odwrócona przepaść
        self.assertIn("przepaść nie jest pewna", self.a(INT3=2.5, INT4=2.52, INT3_=2.53))
        self.assertIn("przepaść nie jest pewna", self.a(INT3=3, INT4=3, INT3_=3))
        # 3: 90%, z czego 60 punktów daje zaokrąglanie
        w = self.b(INT3=4, INT4=3, INT3_=3.4, INT4_=2, S=3.1)
        self.assertEqual(w["werdykt"], "mała naprawa istnieje")
        self.assertAlmostEqual(w["R"]["INT3*"]["laczne"], .6)
        self.assertAlmostEqual(w["INT3* minus S"][0], .3)
        self.assertAlmostEqual(w["S minus INT4*"][0], 1.1)

    def b(self, udzial=.25, kontrole=3.9, ile=20, to_samo=False, szesc=.2, sklad=20, rywal=3.3, cena=.25, **m):
        E = swiat(**{"INT3": 4, "INT4": 3, "INT3_": 4, "INT4_": 3, "S": 3.1} | m)
        E["blad wag"] = E["S"] if to_samo else {r: np.full(20, 3.5) for r in RODZ}
        E |= {f"cena {i}": {r: np.full(20, kontrole + i / 1e6) for r in RODZ} for i in range(ile)}
        E |= {f"sklad {i}": {r: np.full(20, 3.0 if i == 0 else 3.9) for r in RODZ} for i in range(sklad)}
        E |= {"rywal": {r: np.full(20, rywal) for r in RODZ}}
        return R.werdykt_b(E, {"rywal": cena}, udzial, [f"cena {i}" for i in range(ile)], [f"sklad {i}" for i in range(sklad)], to_samo, szesc)

    def test_pytanie_1(self):
        self.assertEqual(self.b()["werdykt"], "mała naprawa istnieje")
        self.assertEqual(self.b(kontrole=3)["werdykt"], "mała naprawa istnieje")
        self.assertEqual(self.b(S=3.5)["werdykt"], "naprawa częściowa")
        self.assertEqual(self.b(S=3.5, kontrole=3.4)["werdykt"], "małej naprawy nie znaleźliśmy")
        self.assertEqual(self.b(S=3.5, ile=5)["werdykt"], "małej naprawy nie znaleźliśmy")
        self.assertEqual(self.b(S=3.66)["werdykt"], "małej naprawy nie znaleźliśmy")
        self.assertEqual(self.b(S=(3, 3, 3.4), kontrole=3)["werdykt"], "nierozstrzygnięte")
        self.assertIn("przepaść", self.b(INT4=(3, 3, 4))["werdykt"])

    def test_czesciowa_liczy_tylko_platny_zysk(self):
        # R dla S to 0,60, ale 0,50 daje samo zaokrąglanie, więc płatne 0,10 z 0,50 za 25% ceny to za mało
        self.assertEqual(self.b(S=3.4, INT3_=3.5)["werdykt"], "małej naprawy nie znaleźliśmy")
        self.assertEqual(self.b(S=3.3, INT3_=3.5, INT4_=3)["werdykt"], "naprawa częściowa")

    def test_czesciowa_osiagalna_po_dobrym_zaokragleniu(self):
        # kontrprzykład Antigravity #2420: INT3* ma już 0,78, a S za 15% zamyka 86% reszty
        m = dict(udzial=.15, INT3_=3.22, S=(3.21, 2.95, 2.93), INT4_=3)
        self.assertEqual(self.b(**m)["werdykt"], "naprawa częściowa")
        # S gorsze od INT3* nie może przejść, nawet gdy INT4* jest gorsze od INT3*
        self.assertNotEqual(self.b(INT3_=3.3, S=3.31, INT4_=3.4)["werdykt"], "naprawa częściowa")

    def test_rownosc_z_progiem(self):
        for i4 in (2.3, 2.2, 2.7, 1.9):
            self.assertEqual(self.a(INT3=3., INT4=i4, INT3_=.2 * 3 + .8 * i4), "przepaść robiło głównie zaokrąglanie")
        s = frozenset({0})
        self.assertEqual(S.wybierz({s: (4 - 2.2) / 2}, WAG)[0], s)

    def test_niepewna_przepasc_blokuje_wszystkie_pytania(self):
        self.assertEqual(set(self.b(INT3=(3, 3, 2), INT4=(2, 2, 2.1))), {"werdykt", "luka"})

    def test_rywale(self):
        r = lambda **k: self.b(**k)["rywale"]["rywal"]
        self.assertEqual([r(rywal=x)["wystarcza"] for x in (3.1, 3.3)], ["tak", "nie"])
        self.assertEqual([r(rywal=x)["lepszy od S"] for x in (3.0, 3.3, 3.1)], ["tak", "nie", "nierozstrzygnięte"])
        self.assertEqual(r(rywal=3, udzial=.2)["lepszy od S"], "droższy od S, tylko opis")
        a = R.werdykt_a(swiat(INT3=4, INT4=3, INT3_=3.1, r=3.1), {"r": .1})["rywale"]["r"]
        self.assertEqual(a["wystarcza"], "tak")
        self.assertNotIn("lepszy od S", a)

    def test_dolny_koniec_a_nie_srednia(self):
        g = np.random.default_rng(2)
        E = swiat(INT3=4, INT4=3, INT3_=3.15)
        for r in RODZ:
            E["INT3*"][r] = E["INT3*"][r] + g.normal(size=20) * .5
        self.assertEqual(R.werdykt_a(E, {})["werdykt"], "nierozstrzygnięte")

    def test_pytania_2_i_3(self):
        w = self.b()
        self.assertEqual((w["liczy sie dobor kawalkow"], w["liczy sie numer warstwy"]), ("tak", "nie wykazano"))
        self.assertEqual(self.b(ile=18)["liczy sie dobor kawalkow"], "za mało innych zestawów, tylko opis")
        self.assertEqual(self.b(ile=19)["liczy sie dobor kawalkow"], "tak")
        self.assertEqual(self.b(kontrole=3.1)["liczy sie dobor kawalkow"], "nie wykazano")
        self.assertEqual(w["model byl potrzebny do wyboru"], "nie wykazano, że zbędny")
        self.assertEqual(self.b(S=3.46)["model byl potrzebny do wyboru"], "nie: błąd wag dorównuje")
        self.assertEqual(self.b(to_samo=True)["model byl potrzebny do wyboru"], "nie: ten sam zestaw")

    def test_szkody_rozlozone(self):
        zle = dict(S=3.8)
        self.assertTrue(self.b(**zle)["szkody rozlozone"])
        self.assertFalse(self.b(szesc=.3, **zle)["szkody rozlozone"])
        self.assertFalse(self.b(szesc=None, **zle)["szkody rozlozone"])
        self.assertFalse(self.b()["szkody rozlozone"])


class Szukanie(unittest.TestCase):
    def test_budzety_i_okna(self):
        g = np.random.default_rng(0)
        a, b = g.random(60), g.random(60)
        k = S.kandydaci(a, b, WAG)
        okna = [s for s in k if len(s) == 9 and not any(i % 2 for i in s) and max(s) - min(s) == 16]
        self.assertGreaterEqual(len(okna), 22)
        self.assertIn(frozenset(range(32, 50, 2)), k)
        self.assertEqual(len(k), 37)
        self.assertLessEqual(max(S.cena(s, WAG) for s in k), 60)
        s = S.napelnij(S.kolejnosc(a, WAG), WAG, 25)
        self.assertEqual(S.cena(s, WAG), 30)
        self.assertTrue(S.miesci(frozenset(range(0, 60, 2)), WAG, 25))
        self.assertFalse(S.miesci(frozenset([*range(0, 60, 2), 1]), WAG, 25))

    def test_za_drogie_pomijamy(self):
        w = np.zeros(60)
        w[0], w[1], w[3], w[2] = 10, 27, 24, 1  # na wagę: 10, 9, 8, 1
        self.assertEqual(S.napelnij(S.kolejnosc(w, WAG), WAG, 5), {0, 1, 2, 4})

    def test_wybor(self):
        A, B, C, D = (frozenset(x) for x in ({0, 2}, {4, 6}, range(1, 41, 2), {8}))
        self.assertEqual(S.wybierz({A: .9, B: .95, C: 1., D: .5}, WAG), (B, B))
        self.assertEqual(S.wybierz({A: .89, C: .91, D: .5}, WAG), (C, A))
        self.assertEqual(S.wybierz({A: .1, D: .5}, WAG), (None, D))
        self.assertEqual(S.wybierz({C: .1}, WAG), (None, None))

    def test_wyjmowanie_powtarza_przejscia(self):
        # 0 daje się wyjąć dopiero po wyjęciu 2
        r = lambda s: .95 if {4} <= s and not (2 in s and 0 not in s) else .5
        w = np.zeros(60)
        w[[0, 2, 4]] = 1, 2, 3
        self.assertEqual(S.wyjmuj(frozenset({0, 2, 4}), w, WAG, r), {4})
        self.assertEqual(S.wyjmuj(frozenset({4}), w, WAG, lambda s: 1), {4})

    def test_kontrole(self):
        for s in (range(0, 60, 2), [1], [0, 2], range(32, 50, 2), range(1, 21, 2), [0, 3, 7, 8]):
            s = frozenset(s)
            cena, sklad = S.kontrole(s, WAG)
            self.assertEqual((cena, sklad), S.kontrole(s, WAG))
            for l in (cena, sklad):
                self.assertEqual(len(set(l)), len(l))
                self.assertNotIn(s, l)
                self.assertTrue(all(S.cena(q, WAG) == S.cena(s, WAG) for q in l))
            self.assertEqual(len(cena), 20)
            self.assertTrue(all(sum(i % 2 for i in q) == sum(i % 2 for i in s) for q in sklad))
            m = sum(i % 2 for i in s)
            self.assertEqual(len(sklad), min(20, comb(30, m) * comb(30, len(s) - m) - 1))

    def test_kontrole_kazdy_zestaw_z_ta_sama_szansa(self):
        wag, s = [1, 3] * 4, frozenset({0, 2, 4, 1})
        wsz = [frozenset(q) for n in range(1, 9) for q in combinations(range(8), n) if S.cena(q, wag) == 6 and set(q) != s]
        stare, S.KONTROLI = S.KONTROLI, 1
        try:
            ile = dict.fromkeys(wsz, 0)
            for z in range(3000):
                ile[S.kontrole(s, wag, z)[0][0]] += 1
        finally:
            S.KONTROLI = stare
        oczek = 3000 / len(wsz)
        self.assertLess(sum((v - oczek) ** 2 / oczek for v in ile.values()), 2.2 * len(wsz))

    def test_blad_wag_i_szesc(self):
        z = np.zeros(60)
        z[1], z[0], z[2] = 30, 9, 8
        self.assertEqual(S.wedlug_bledu_wag(z, frozenset({0, 2, 4, 6}), WAG), {0, 1})
        self.assertAlmostEqual(S.udzial_szesciu(np.ones(60)), .1)
        self.assertIsNone(S.udzial_szesciu(-np.ones(60)))

    def test_przewidywanie_z_krzywej(self):
        d3, d4 = np.full(60, 1 / 60), np.full(60, .2 / 60)
        a, b = S.przewidywane([(0, 0), (1, 2)], d3, d4)
        np.testing.assert_allclose([a.sum(), b.sum()], [1.6, 1.6])
        x = np.linspace(0, 1, 200)
        a, b = S.przewidywane(list(zip(x, x ** 2)), d3, d4)
        self.assertGreater(a.sum(), .96)
        self.assertLess(b.sum(), .96)
        with self.assertRaises(ValueError):
            S.przewidywane([(0, 0), (.5, 2)], d3, d4)


if __name__ == "__main__":
    unittest.main()
