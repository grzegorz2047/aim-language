import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
sys.dont_write_bytecode = True
import numpy as np

KOD = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOD))
import detektor as D
import sztuczne as S

W = S.MALE
RODZAJE = os.environ.get("SZUM", "").split()  # pozwala podzielić test szumu na części


def szukaj(war, normy, typ=np.float64):
    return D.szukaj(D.przygotuj(war, normy, W, typ))


def ile(wyn):
    return {r: len(z) for r, z in wyn.znaleziska.items() if z}


class Szum(unittest.TestCase):
    """W wagach bez związków detektor ma milczeć."""

    def test_brak_falszywych_alarmow(self):
        for rodzaj in RODZAJE or S.RODZAJE:
            for z in range(40):
                wyn = szukaj(*S.szum(np.random.default_rng([z, 1]), rodzaj=rodzaj))
                self.assertEqual(set(wyn.znaleziska), set(D.RODZINY))
                self.assertEqual(ile(wyn), {}, (rodzaj, z))


class Wzory(unittest.TestCase):
    """Granice, na których opiera się obietnica 1%."""

    def test_granica_hoeffdinga_dla_dowolnych_liczb(self):
        g = np.random.default_rng(2)
        for a in (np.ones(64), g.standard_t(2, 64), np.r_[100, np.ones(63)], np.r_[1, 1, np.zeros(62)]):
            z = D.wynik_z(a * g.choice([-1, 1], (200000, 64)))
            for t in (.5, 1, 2, 3):
                self.assertLessEqual((np.abs(z) >= t).mean(), 2 * np.exp(-t * t / 2) + .004)

    def test_granica_sumy_kwadratow(self):
        g = np.random.default_rng(3)
        for n in (4, 32):
            a = g.standard_t(3, (n, 16))
            z = np.stack([D.wynik_z(a[j] * g.choice([-1, 1], (100000, 16))) for j in range(n)])
            for m in (1.2, 1.6, 2.5):
                self.assertLessEqual(((z ** 2).sum(0) >= m * n).mean(), np.exp(D.log_ogon(m * n, n)) + .002)
        self.assertEqual(D.log_ogon(np.array([0., 5.]), 10).tolist(), [0, 0])

    def test_prog_dzieli_alfa_na_wszystkie_sprawdzenia(self):
        for n, strony in ((1, 2), (36315, 2), (10 ** 9, 1)):
            z = D.prog(n, strony)
            self.assertAlmostEqual(strony * n * len(D.RODZINY) * np.exp(-z * z / 2), D.ALFA)

    def test_liczba_sprawdzen(self):
        wyn = szukaj(*S.szum(np.random.default_rng(0)))
        n, m = W.L * W.H, W.L * 160
        # czyta późniejszy kawałek: 4 głowice, 2 klucze, 2 wartości, 2 macierze MLP
        pol = sum((8 * (4 * l + l)) + 2 * (4 * (l + 1) + l) for l in range(W.L))
        self.assertEqual(wyn.sprawdzen, {"wynik głowic": n * (n - 1) // 2, "uwaga głowic": n * (n - 1) // 2,
                                         "kopiowanie": n, "dopasowanie": n, "neurony": 2 * m * (m - 1),
                                         "połączenia": pol, "składniki": 3 * W.L * 32})


class Przestawienia(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(4)
        self.war, self.no = S.szum(g)
        self.no = [g.uniform(.5, 2, W.D) for _ in self.no]
        S.powtorz_wynik(self.war, W, (0, 1), (2, 2), .3)
        S.powtorz_uwage(self.war, W, (0, 0), (3, 3), .3)
        S.powtorz_neurony(self.war, 0, 2, range(5), .3)
        self.war2, self.no2, self.mapa = S.przestaw(self.war, self.no, W, g)

    def test_model_liczy_to_samo(self):
        """Dowód, że usuwana dowolność naprawdę nie zmienia modelu. Wzorcem jest model z planu INT3."""
        s = importlib.util.spec_from_file_location("wzorzec", KOD.parent / "claude-przepasc/model.py")
        m = importlib.util.module_from_spec(s)
        sys.modules["wzorzec"] = m
        s.loader.exec_module(m)
        x = np.random.default_rng(5).standard_normal((12, W.D)) * 5
        y = []
        for war, no in ((self.war, self.no), (self.war2, self.no2)):
            kaw = [{p: w[p] / np.sqrt(W.D) for p in cz} for w in war for cz in m.CZESCI]
            mod = SimpleNamespace(wym=W, normy=no, n=2 * W.L)
            y.append(m.stany(mod, kaw, x))
        for a, b in zip(*y):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6 * np.abs(a).max())
        self.assertGreater(np.abs(y[0][-1] - x).max(), .1)

    def test_detektor_widzi_to_samo(self):
        a, b = szukaj(self.war, self.no), szukaj(self.war2, self.no2)
        self.assertEqual(ile(a), {"wynik głowic": 1, "uwaga głowic": 1, "neurony": 5})
        nowe = {"głowice": W.H, "neurony": 160}
        for r, rodz in (("wynik głowic", "głowice"), ("uwaga głowic", "głowice"), ("neurony", "neurony")):
            n = nowe[rodz]
            stare = lambda i: i // n * n + int(self.mapa[rodz][i // n][i % n])
            z = sorted((*sorted((stare(p), stare(q))), round(v, 5), round(w, 5)) for p, q, v, w in b.znaleziska[r])
            self.assertEqual(z, sorted((p, q, round(v, 5), round(w, 5)) for p, q, v, w in a.znaleziska[r]))

    def test_surowe_wagi_nie_widza(self):
        """Zwykłe porównanie tych samych fragmentów macierzy po przestawieniu nic nie pokazuje."""
        cos = lambda x, y: abs((x * y).sum()) / np.linalg.norm(x) / np.linalg.norm(y)
        i, j = list(self.mapa["głowice"][0]).index(1), list(self.mapa["głowice"][2]).index(2)
        self.assertGreater(cos(S.czesc(self.war, W, "o", 0, 1), S.czesc(self.war, W, "o", 2, 2)), .7)
        self.assertLess(cos(S.czesc(self.war2, W, "o", 0, i), S.czesc(self.war2, W, "o", 2, j)), .2)


class Ukryte(unittest.TestCase):
    """Każdy wzór ma być znaleziony we właściwym miejscu i nic poza nim. Zawsze po przestawieniu modelu."""

    def sprawdz(self, ukryj, rodzina, ktore, rodzaje=S.RODZAJE):
        for rodzaj in rodzaje:
            for z in range(4):
                g = np.random.default_rng([z, 6])
                war, no = S.szum(g, rodzaj=rodzaj)
                ukryj(war, g)
                war, no, mapa = S.przestaw(war, no, W, g)
                wyn = szukaj(war, no)
                self.assertEqual(list(ile(wyn)), [rodzina], (rodzaj, z))
                ktore(wyn.znaleziska[rodzina], mapa)

    def glowice(self, *oczekiwane):
        def f(zn, mapa):
            st = lambda i: (i // W.H, int(mapa["głowice"][i // W.H][i % W.H]))
            self.assertEqual({(st(a), st(b)) for a, b, *_ in zn}, set(oczekiwane))
        return f

    def test_powtorzony_wynik(self):
        self.sprawdz(lambda w, g: S.powtorz_wynik(w, W, (0, 1), (2, 2), .3), "wynik głowic", self.glowice(((0, 1), (2, 2))))

    def test_powtorzona_uwaga(self):
        self.sprawdz(lambda w, g: S.powtorz_uwage(w, W, (1, 0), (3, 3), .3), "uwaga głowic", self.glowice(((1, 0), (3, 3))))

    def test_kopiowanie(self):
        self.sprawdz(lambda w, g: S.kopiuj(w, W, (1, 0), .3), "kopiowanie", self.glowice(((1, 0), (1, 0))))

    def test_dopasowanie(self):
        self.sprawdz(lambda w, g: S.dopasuj(w, W, (2, 3), .3), "dopasowanie", self.glowice(((2, 3), (2, 3))))

    def test_odwrotnosc_ma_ujemna_sile(self):
        def ukryj(w, g):
            S.powtorz_wynik(w, W, (0, 1), (2, 2), .3)
            S.czesc(w, W, "o", 2, 2)[...] *= -1

        def ktore(zn, mapa):
            self.glowice(((0, 1), (2, 2)))(zn, mapa)
            self.assertLess(zn[0][2], 0)
            self.assertLess(zn[0][3], -.5)
        self.sprawdz(ukryj, "wynik głowic", ktore)

    def test_neurony(self):
        def ktore(zn, mapa):
            st = lambda i: (i // 160, int(mapa["neurony"][i // 160][i % 160]))
            self.assertEqual({tuple(sorted((st(a), st(b)))) for a, b, *_ in zn}, {((0, i), (2, i)) for i in range(5)})
        self.sprawdz(lambda w, g: S.powtorz_neurony(w, 0, 2, range(5), .3), "neurony", ktore)

    def test_neurony_w_jednej_warstwie(self):
        def ukryj(w, g):
            for p, x in w[1].items():
                if p in ("g", "u"):
                    x[7] = x[3]
                elif p == "dn":
                    x[:, 7] = -x[:, 3]
            w[1]["u"][7] *= -1

        def ktore(zn, mapa):
            self.assertEqual({int(mapa["neurony"][1][i - 160]) for i in zn[0][:2]}, {3, 7})
            self.assertAlmostEqual(zn[0][3], 1, 6)
        # przy trzech jednakowych wektorach w neuronie i mocnych współrzędnych wzór jest ten sam, więc bez wyjątków
        self.sprawdz(ukryj, "neurony", ktore)

    def test_polaczenie(self):
        def ktore(zn, mapa):
            (o, k, z, krot), = zn
            self.assertEqual((o[0], k[0]), ("o", "k"))
            self.assertEqual(int(mapa["głowice"][o[1] // W.H][o[1] % W.H]) + o[1] // W.H * W.H, 1 * W.H + 2)
            grupa = [int(x[0]) // W.G for x in mapa["głowice"][k[1] // W.KV].reshape(W.KV, W.G)]
            self.assertEqual((k[1] // W.KV, grupa[k[1] % W.KV]), (3, 1))
            self.assertGreater(krot, 1.5)
        # „rząd”: podmiana całej macierzy na trzy kierunki daje inny wzór, sprawdzamy tylko pozostałe szumy
        self.sprawdz(lambda w, g: S.polacz(w, W, (1, 2), (3, 1), .2), "połączenia", ktore, ("gauss", "ogony", "skrajne", "profil", "neuron"))

    def test_skladnik(self):
        for p in ("g", "u", "dn"):
            def ktore(zn, mapa):
                self.assertEqual([x[0] for x in zn], [(p, 3)])
                self.assertIn(zn[0][1], (2, 3, 4))  # liczba kierunków jest orientacyjna
                self.assertTrue(.1 < zn[0][3] < .3, zn)
            self.sprawdz(lambda w, g: S.skladnik(w, g, 3, p, 2, .2), "składniki", ktore, ("gauss", "ogony", "profil"))


class Kontrole(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(11)
        self.war, self.no = S.szum(g, rodzaj="ogony")
        S.powtorz_wynik(self.war, W, (0, 1), (2, 2), .1)
        S.powtorz_uwage(self.war, W, (0, 0), (3, 3), .1)
        S.kopiuj(self.war, W, (1, 0), .1)
        S.dopasuj(self.war, W, (1, 3), .1)
        S.polacz(self.war, W, (1, 2), (2, 1), .1)
        S.powtorz_neurony(self.war, 0, 2, range(5), .1)
        S.skladnik(self.war, g, 3, "g", 2, .3)

    def test_wymieszane_znaki_gasza_wszystko(self):
        self.assertEqual(set(ile(szukaj(self.war, self.no))), set(D.RODZINY))
        for z in range(10):
            war = S.wymieszaj_znaki(self.war, np.random.default_rng(z))
            self.assertTrue(all((np.abs(a[p]) == np.abs(b[p])).all() for a, b in zip(war, self.war) for p in a))
            self.assertEqual(ile(szukaj(war, self.no)), {}, z)

    def test_glowice_kopiujace_sa_tez_podobne_do_siebie(self):
        """Dwie głowice kopiujące z różnych, losowych podprzestrzeni robią częściowo to samo. To nie fałszywy alarm."""
        war, no = S.szum(np.random.default_rng(12))
        S.kopiuj(war, W, (0, 0), 0)
        S.kopiuj(war, W, (2, 3), 0)
        wyn = szukaj(war, no)
        self.assertEqual(ile(wyn), {"wynik głowic": 1, "kopiowanie": 2})
        self.assertEqual(wyn.znaleziska["wynik głowic"][0][:2], (0, 11))
        sila = wyn.znaleziska["wynik głowic"][0][3]  # przy idealnie równych kierunkach byłoby dokładnie DH/D
        self.assertTrue(.1 < sila < W.DH / W.D, sila)


class Brzegi(unittest.TestCase):
    def test_zera(self):
        for typ in (np.float64, np.float32):
            self.zera(typ)

    def zera(self, typ):
        war, no = S.szum(np.random.default_rng(8))
        for p in "qkvo":
            war[1][p][:] = 0
        war[2]["g"][:9] = 0
        war[2]["dn"][:, 5:20] = 0
        with np.errstate(all="raise", under="ignore"):
            self.assertEqual(ile(szukaj(war, no, typ)), {})

    def test_zle_liczby(self):
        for zla in (np.nan, np.inf):
            war, no = S.szum(np.random.default_rng(8))
            war[3]["dn"][1, 1] = zla
            with self.assertRaisesRegex(ValueError, "warstwa 3"):
                szukaj(war, no)

    def test_float32_daje_to_samo(self):
        g = np.random.default_rng(9)
        war, no = S.szum(g)
        S.powtorz_wynik(war, W, (0, 1), (2, 2), .3)
        S.powtorz_neurony(war, 0, 2, range(5), .3)
        a, b = szukaj(war, no), szukaj(war, no, np.float32)
        self.assertEqual(ile(a), ile(b))
        for r in D.RODZINY:
            for x, y in zip(a.znaleziska[r], b.znaleziska[r]):
                np.testing.assert_allclose(x[2:], y[2:], rtol=1e-3)

    def test_kod_nie_czyta_plikow(self):
        for f in ("detektor.py", "sztuczne.py", "czulosc.py"):
            t = (KOD / f).read_text(encoding="utf8")
            for zakazane in ("open(", "np.load", "fromfile", "memmap", "onnx", "safetensors", "E:/", "pathlib"):
                self.assertNotIn(zakazane, t, f)


if __name__ == "__main__":
    unittest.main()
