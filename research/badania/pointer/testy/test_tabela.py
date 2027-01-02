import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np

import sztuczne as X
import regula as R
import tabela as T
import zapis as Z


class Tabela(unittest.TestCase):
    def test_wagi(self):
        w = T.wagi(["a", "b", "b"], [10, 5, 20])
        np.testing.assert_allclose(w, [0.05, 0.05, 0.0125])
        self.assertAlmostEqual(sum(a * n for a, n in zip(w, [10, 5, 20])), 1)

    def test_m1(self):
        g = np.random.default_rng(0)
        p, f = [g.random((30, 5)) for _ in range(3)], [g.random(30) for _ in range(3)]
        t, mi, blad = T.wybierz_m1(p, f, ["a", "b", "b"])
        wszystkie = {(a, b): np.mean([-np.log((1 - b) * p[0][:, i] + b * f[0]).mean(),
                                      np.mean([-np.log((1 - b) * p[k][:, i] + b * f[k]).mean() for k in (1, 2)])])
                     for i, a in enumerate(T.T_LISTA) for b in T.MI_LISTA}
        self.assertEqual((t, mi), min(wszystkie, key=wszystkie.get))
        self.assertAlmostEqual(blad, min(wszystkie.values()))
        same = [np.full((4, 5), 0.5)]
        self.assertEqual(T.wybierz_m1(same, [np.full(4, 0.5)], ["a"])[:2], (1.0, 0.0))

    def test_pola(self):
        y = np.array([5, 260, 5, 9, 260, 9])
        glosy = np.array([[0, 0, 0], [1, 0, 0], [2, 2, 1], [0, 0, 3], [0, 1, 0], [1, 1, 0]])
        p = np.array([[0, 0, 0], [0.01, 0, 0], [0.1, 0.9, 0], [0, 0, 0.5], [0, 0.90001, 0], [0.010001, 1, 0]])
        dl = np.array([0, 0, 1, 2, 4, 3])
        # brak; bez zgodności; długość 1 po pospolitym 260, p = 0,1; długość 2, p = 0,5; długość 4, p > 0,9; długość 3 po 260, p nieco ponad 0,01
        self.assertEqual(T.pola(glosy, p, dl, y).tolist(), [-1, 40, 0 + 5 + 1, 10 + 2, 30 + 4, 20 + 5 + 1])

    def test_dobierz(self):
        g = np.random.default_rng(1)
        n = 700
        pole = np.repeat([0, 1, 2, 3, 40], [99, 100, 200, 200, 101])
        m, h, w = g.uniform(0.01, 0.9, n), (g.random(n) < 0.4) * 1.0, g.random(n)
        h[pole == 2] = 1            # zawsze trafia
        h[pole == 3] = m[pole == 3]  # λ nic nie zmienia
        lam = T.dobierz(pole, m, h, w)
        self.assertEqual((lam[0], lam[2], lam[3]), (0, 0.95, 0))
        self.assertFalse(lam[4:40].any())
        for c in (1, 40):
            s = pole == c
            blad = [-(w[s] * np.log((1 - x) * m[s] + x * h[s])).sum() for x in T.LAMBDY]
            self.assertAlmostEqual(blad[int(round(lam[c] * 100))], min(blad))
        # Dobór każdego pola osobno daje najmniejszy błąd całości.
        calosc = lambda q: (w * T.zmieszaj(pole, m, h, q)).sum()
        for c, d in itertools.product((1, 2, 40), (-0.01, 0.01)):
            q = lam.copy()
            q[c] = np.clip(q[c] + d, 0, 0.95)
            self.assertGreaterEqual(calosc(q), calosc(lam))

    def test_nan_zatrzymuje(self):
        for zle in (np.nan, np.inf):
            with self.assertRaises(ValueError):
                T.skonczone(np.array([0.1, zle]), "x")
        with self.assertRaises(ValueError):
            T.wybierz_m1([np.full((4, 5), np.nan)], [np.full(4, 0.5)], ["a"])

    def test_kod(self):
        T.sprawdz_kod(T.kod(), T.kod())
        self.assertEqual(set(T.kod()), set(T.KOD))
        with self.assertRaises(ValueError):
            T.sprawdz_kod(T.kod(), T.kod() | {"regula.py": "x"})

    def test_przedzialy(self):
        g = np.random.default_rng(2)
        a = g.normal(0.02, 0.05, 80)
        r = np.stack([a, a, a + 1, -a], 1)
        sr, dol, gora = T.przedzialy(r)
        np.testing.assert_allclose(sr, r.mean(0))
        self.assertEqual((dol[0], gora[0]), (dol[1], gora[1]))
        np.testing.assert_allclose(dol[2], dol[0] + 1)
        np.testing.assert_allclose(dol[3], -gora[0])
        self.assertAlmostEqual((gora[0] - dol[0]) / 2, 1.96 * a.std() / 80 ** 0.5, delta=0.001)

    def test_decyzja(self):
        siatka = (-0.02, 0, 0.005, 0.01, 0.02)
        for d1, g1, d0, k1, k2 in itertools.product(siatka, repeat=5):
            if d1 > g1:
                continue
            w = T.decyzja({"M1": d1, "M0": d0, "K1": k1, "K2": k2}, {"M1": g1, "M0": 1, "K1": 1, "K2": 1}, 1)
            self.assertEqual(w == "podpowiedź pomaga w dokumentacji technicznej", d1 >= 0.01 and min(d0, k1, k2) > 0)
            self.assertEqual(w == "podpowiedź szkodzi", g1 < 0)
            self.assertEqual(w == "nierozstrzygnięte", g1 >= 0.01 > d1)
            self.assertEqual(w == "zysk jest, ale za mały", 0 < d1 and g1 < 0.01)
        tak = {"M1": 0.02, "M0": 0.02, "K1": 0.02, "K2": 0.02}
        self.assertTrue(T.decyzja(tak, tak, 0).endswith("ale nie liczbę trafień"))

    def test_zwyciezca(self):
        """Skrót z tokenami tekstu i zwycięzcą M1 daje to samo co pełny rozkład. Liczby całkowite, więc remisy są dokładne."""
        g = np.random.default_rng(3)
        n, v, remisy = 20000, 12, 0
        p = g.integers(1, 6, (n, v)).astype(float)
        u = np.sort(g.choice(v, 5, replace=False))
        seen = g.random((n, 5)) < 0.7
        glosy = np.where(seen, g.integers(0, 3, (n, 5)), 0)
        glosy[glosy.sum(1) == 3] = 0  # tylko dzielniki bez zaokrągleń
        glosy[~np.isin(glosy.sum(1), (1, 2, 4, 8))] = 0
        lam = g.choice([0, 0.25, 0.5, 0.75], n)
        pelny = (1 - lam[:, None]) * p
        pelny[:, u] += lam[:, None] * glosy / np.maximum(glosy.sum(1, keepdims=True), 1)
        remisy = ((pelny == pelny.max(1, keepdims=True)).sum(1) > 1).sum()
        top = p.argmax(1)
        got = T.zwyciezca(glosy, np.where(seen, p[:, u], 0), u, seen, top, p.max(1), lam)
        np.testing.assert_array_equal(got, pelny.argmax(1))
        self.assertGreater(remisy, 1000)


class Calosc(unittest.TestCase):
    """Cała droga na sztucznych tekstach: zapis, dobór i ocena na nowych tekstach."""
    V, N, ILE = 300, 400, 12

    def droga(self, rodzaj):
        with tempfile.TemporaryDirectory() as d:
            m, tok = X.model(self.V), X.Tok()
            w = X.wiersze(rodzaj, self.V, self.N, self.ILE, role=("czestosc", "lambda"))
            Z.robocze(w, m, tok, d, {}, self.V, self.N)
            tab = T.dobor(T.czytaj(d)) | {"M1": T.json.loads((Path(d) / "ustawienia.json").read_text("utf8"))["M1"]}
            k = Path(d) / "koniec"
            nowe = X.wiersze(rodzaj, self.V, self.N, 30, role=("koniec",), zrodla=("git",), ziarno=1)
            Z.koncowe(nowe, m, tok, k, {}, tab | {"stop": False}, np.load(Path(d) / "czestosc.npy"), self.N)
            return tab, T.ocen(T.czytaj(k), tab, k), len(list(k.glob("ocena-*.npz")))

    def test_kopie(self):
        tab, w, zapisane = self.droga("kopie")
        self.assertFalse(tab["stop"])
        self.assertTrue(w["wynik"].startswith("podpowiedź pomaga"), w)
        self.assertGreater(w["odpowiedzi"]["naprawione"], w["odpowiedzi"]["zepsute"])
        self.assertEqual((w["dokumenty"], zapisane, w["odpowiedzi"]["miejsca"]), (30, 30, 30 * self.N))

    def test_losowe_nie_pomaga(self):
        tab, w, _ = self.droga("losowe")
        self.assertTrue(tab["stop"])
        self.assertIn(w["wynik"], ("nie pomaga w istotnym stopniu", "podpowiedź szkodzi"))

    def test_worek_to_zasluga_k1(self):
        """Tokeny wracają, ale bez kolejności: dopasowanie miejsca nie może dostać pochwały."""
        w = self.droga("worek")[1]
        self.assertLess(w["zysk P"]["K1"][2], 0)
        self.assertNotEqual(w["wynik"].split(";")[0], "podpowiedź pomaga w dokumentacji technicznej")


if __name__ == "__main__":
    unittest.main()
