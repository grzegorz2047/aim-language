import gzip
import json
import tempfile
import unittest

import numpy as np
from wspolne import maly, stary
import model as M
import teksty as T
import zaokraglanie as Z

S = stary()


def wagi(ziarno=0, a=5, b=96):
    w = np.random.default_rng(ziarno).standard_t(3, (a, b)).astype(np.float32) * .1  # b to wielokrotność grup
    w[0, :48] = 0
    w[1, 7] = -5
    return w


class Zaokraglanie(unittest.TestCase):
    def test_zwykle_jak_w_zamrozonej_probie(self):
        for z in range(20):
            for bity in (3, 4):
                np.testing.assert_array_equal(Z.scisnij(wagi(z), f"i{bity}-zwykle"), S.squeeze(wagi(z), bity))

    def test_kody_mieszcza_sie_w_bitach(self):
        for n, (lo, hi, *_) in Z.WARIANTY.items():
            k = np.concatenate([Z.koduj(wagi(z, b=192), n)[0].ravel() for z in range(20)])
            self.assertEqual((k.min(), k.max()), (lo, hi), n)
            if n.startswith("i"):
                self.assertLessEqual(hi - lo + 1, 2 ** int(n[1]))

    def test_dobrane_i_pelne_wedlug_definicji(self):
        for n in ("i3-dobrane", "i3-pelne", "i4-dobrane", "i4-pelne", "i3-drobne", "i4-drobne", "i3-proste", "i4-proste",
                  "i3-siatki", "i4-siatki", "rywal-64", "rywal-192"):
            lo, hi, znak, dob, G, f16, siatki = Z.WARIANTY[n]
            for z in range(3):
                w, mam = wagi(z, b=192), Z.scisnij(wagi(z, b=192), n)
                for r in range(len(w)):
                    for g in range(0, 192, G):
                        x = w[r, g:g + G]
                        m = max(x, key=abs)
                        baza = m / np.float32(lo) if znak else abs(m) / np.float32(hi)
                        best = None
                        for p in range(100, 29, -5) if dob else [100]:
                            for bit in range(2 if siatki else 1):
                                s = np.float32(baza * np.float32(p / 100))
                                if f16:
                                    s = np.float16(s)
                                    if siatki and s != 0:
                                        s = np.uint16(int(s.view(np.uint16)) // 2 * 2 + bit).view(np.float16)
                                    s = np.float32(s)
                                poz = list(range(lo, hi + 1))
                                if bit:
                                    poz[0] = 1.5 * lo
                                # najbliższy dozwolony poziom; remis rozstrzyga parzysty kod
                                q = np.array([0 if s == 0 else min(poz, key=lambda c: (abs(v / s - c), c % 2)) for v in x],
                                             np.float32) * s
                                e = sum((float(np.float32(a - b))) ** 2 for a, b in zip(x, q))
                                if best is None or e < best[0] * (1 - 1e-12):
                                    best = e, q
                        np.testing.assert_array_equal(mam[r, g:g + G], best[1], n)

    def test_pelne_uzywa_najnizszego_kodu_dla_najwiekszej_wagi(self):
        for znak in (1, -1):
            x = np.zeros((1, 32), np.float32)
            x[0, 3] = znak * 2
            k, s = Z.koduj(x, "i3-pelne")
            self.assertEqual(k[0, 0, 3], -4)
            self.assertEqual(Z.scisnij(x, "i3-pelne")[0, 3], znak * 2)

    def test_dobieranie_nie_pogarsza(self):
        for b in "34":
            e = {n: ((wagi(9) - Z.scisnij(wagi(9), f"i{b}-{n}")).astype(float) ** 2).sum()
                 for n in Z.SPOSOBY}
            self.assertLess(e["drobne"], e["pelne"])
            self.assertLess(e["drobne"], e["proste"])
            self.assertLess(e["siatki"], e["drobne"])
            self.assertLess(e["dobrane"], e["zwykle"])
            self.assertLess(e["pelne"], e["zwykle"])

    def test_zera_i_zle_liczby(self):
        for n in Z.WARIANTY:
            self.assertFalse(Z.scisnij(np.zeros((2, 192)), n).any())
            with self.assertRaises(ValueError):
                Z.scisnij(np.full((1, 192), np.nan), n)

    def test_bajty_z_planu(self):
        wsz = 106168320
        doplata = Z.bajty(wsz, "i4-zwykle") - Z.bajty(wsz, "i3-zwykle")
        self.assertEqual(doplata, 13271040)
        self.assertEqual(Z.bajty(884736, "i4-pelne") - Z.bajty(884736, "i3-pelne"), 110592)
        self.assertEqual(Z.bajty(2654208, "i4-zwykle") - Z.bajty(2654208, "i3-zwykle"), 331776)
        for b in "34":
            self.assertEqual(len({Z.bajty(wsz, f"i{b}-{n}") for n in Z.SPOSOBY}), 1)
        self.assertEqual([Z.bajty(wsz, f"i{b}-siatki") for b in "34"], [53084160, 66355200])  # jak #2417
        self.assertEqual([Z.bajty(wsz, n) * 8 / wsz for n in Z.RYWALE], [4 + 1 / 12, 4.25])
        self.assertEqual([Z.doplata(n) for n in ("i3-siatki", "rywal-64", "i4-zwykle")], [0, .25, 1])

    def test_wybor_siatki_siedzi_w_bicie_skali(self):
        x = np.zeros((1, 16), np.float32)
        x[0, :4] = -6, 3, 2, 1  # pasuje dokładnie tylko do poziomów −6, −3…3
        k, s = Z.koduj(x, "i3-siatki")
        self.assertEqual(int(s.astype(np.float16).view(np.uint16)[0, 0, 0]) & 1, 1)
        self.assertEqual(list(k[0, 0, :4]), [-4, 3, 2, 1])
        np.testing.assert_allclose(Z.scisnij(x, "i3-siatki"), x, rtol=.026)  # mnożnik 0,65 daje skalę 0,975


class ModelMaly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kat = tempfile.TemporaryDirectory()
        cls.m = maly(cls.kat.name)
        cls.y = np.random.default_rng(3).integers(1, 60, 150)

    @classmethod
    def tearDownClass(cls):
        cls.m = None
        import gc
        gc.collect()
        cls.kat.cleanup()

    def test_to_samo_co_zamrozony_model(self):
        w = self.m.wym
        S.L, S.H, S.KV, S.DH, S.D = w.L, w.H, w.KV, w.DH, w.H * w.DH
        s = S.Model(self.kat.name)
        ids = np.r_[0, self.y[:-1]][None]
        x = S.run(s, s.W, ids)
        np.testing.assert_allclose(M.bieg(self.m, self.m.dokladne, M.wejscie(self.m, self.y)), x[0], rtol=0, atol=2e-5)
        l = S.logits(s, x[0]).astype(float)
        nll = np.log(np.exp(l).sum(1)) - l[np.arange(len(self.y)), self.y]
        self.assertAlmostEqual(M.blad(self.m, x[0], self.y), nll.mean(), 6)

    def test_od_srodka_to_samo_co_od_poczatku(self):
        W = [{p: Z.scisnij(w, "i3-zwykle") for p, w in k.items()} for k in self.m.dokladne]
        x = M.wejscie(self.m, self.y)
        st = M.stany(self.m, W, x)
        for i in range(self.m.n):
            V = list(W)
            V[i] = self.m.dokladne[i]
            np.testing.assert_array_equal(M.bieg(self.m, V, st[i], i), M.bieg(self.m, V, x))
        self.assertEqual(len(st), self.m.n + 1)

    def test_kolejnosc_kawalkow_i_liczba_wag(self):
        self.assertEqual([sorted(k) for k in self.m.dokladne[:2]], [["k", "o", "q", "v"], ["dn", "g", "u"]])
        self.assertEqual(self.m.wag[0], 192 * 192 * 2 + 96 * 192 * 2)

    def test_przyszlosc_nie_wplywa_na_przeszlosc(self):
        y = self.y.copy()
        y[100:] = 1
        a, b = (M.bieg(self.m, self.m.dokladne, M.wejscie(self.m, v)) for v in (self.y, y))
        np.testing.assert_allclose(a[:101], b[:101], atol=1e-6)
        self.assertGreater(np.abs(a[101:] - b[101:]).max(), 1e-3)


def zapis(doki, luka=None):
    l = [{"type": "meta"}]
    for k, (s, y) in doki.items():
        l.append({"type": "doc", "split": s, "doc_id": k, "n": len(y), "mean_nll": {"M0": 1.0}})
        l += [{"type": "t", "id": k, "pos": p, "y": int(t)} for p, t in enumerate(y) if (k, p) != luka]
    return gzip.compress("\n".join(map(json.dumps, l)).encode())


class Teksty(unittest.TestCase):
    def test_luka_zatrzymuje(self):
        d = {"a": ("x", [5, 6, 7])}
        self.assertEqual(list(T.czytaj_zapis(zapis(d))["a"][1]), [5, 6, 7])
        for p in range(3):
            with self.assertRaises(ValueError):
                T.czytaj_zapis(zapis(d, ("a", p)))

    def test_wybor_z_prawdziwych_plikow_jak_w_planie(self):
        t, z = T.wczytaj()
        self.assertEqual([len(t["robocze"]), len(t["koncowe"])], [24, 60])
        num = lambda q: [int(k[7:]) for r, k, _ in t[q] if r == "rozmowy"]
        self.assertEqual(num("robocze"), [0, 1, 2, 3, 4, 6, 8, 9])
        self.assertEqual(num("koncowe"), [20, 22, 23, 24, *range(26, 33), 35, 36, *range(38, 44), 46])
        self.assertEqual([k for r, k, _ in t["koncowe"] if r == "wiki"], [f"wt2_lambda_{i:04}" for i in range(8, 28)])
        self.assertEqual([sum(len(y) for *_, y in t[q]) for q in ("robocze", "koncowe")], [5833, 17552])
        self.assertTrue(all(128 <= len(y) <= (256 if q == "robocze" else 320) for q in t for *_, y in t[q]))
        self.assertEqual(len(z), 107)
        self.assertEqual(T.skrot(t), T.skrot(T.wczytaj()[0]))


if __name__ == "__main__":
    unittest.main()
