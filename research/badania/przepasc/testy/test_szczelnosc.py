"""Testy szczelności z trzeciej recenzji: każdy wykrywa konkretne celowe zepsucie, którego inne testy nie widziały."""
import os, sys, tempfile, unittest, gzip, json, io, contextlib
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import wspolne
import model as M, reguly as R, szukanie as S, zaokraglanie as Z, teksty as T, pomiar as P
RODZ = ("wiki", "rozmowy", "kod"); WAG = [1, 3] * 30
def tab(v, sz=0.0, n=20):
    zn = np.where(np.arange(n) % 2, 1.0, -1.0)
    v = np.broadcast_to(v, 3)
    return {r: v[i] + sz * zn for i, r in enumerate(RODZ)}
class Reg(unittest.TestCase):
    def test_luka_szum(self):
        E = {"INT3": tab((4, 4, 3.1), 3), "INT4": tab(3), "INT3*": tab(3)}
        self.assertIn("przepaść nie jest pewna", R.werdykt_a(E, {})["werdykt"])
    def test_a_szum(self):
        a = lambda v, s=0.: R.werdykt_a({"INT3": tab(4), "INT4": tab(3), "INT3*": tab(v, s)}, {})["werdykt"]
        self.assertEqual(a(3.15, .5), "nierozstrzygnięte")
    def test_a_szum_gora(self):
        a = lambda v, s=0.: R.werdykt_a({"INT3": tab(4), "INT4": tab(3), "INT3*": tab(v, s)}, {})["werdykt"]
        self.assertEqual(a(3.22, .5), "nierozstrzygnięte")
    def test_cel(self):
        a = lambda v, s=0.: R.werdykt_a({"INT3": tab(4), "INT4": tab(3), "INT3*": tab(v, s)}, {})["werdykt"]
        self.assertEqual((a(3.19), a(3.21)), ("przepaść robiło głównie zaokrąglanie", "nie potwierdziło się na tekstach końcowych"))
    def b(self, S, sz=0., bw=3.9, szbw=0., kon=3.95):
        E = {"INT3": tab(4), "INT4": tab(3), "INT3*": tab(4), "INT4*": tab(3), "S": tab(S, sz), "blad wag": tab(bw, szbw)}
        k = [f"cena {i}" for i in range(20)]
        E |= {n: tab(kon) for n in k}
        return R.werdykt_b(E, {}, .25, k, k, False, .5)
    def test_b_szum(self):
        self.assertEqual(self.b(3.15, .5, kon=3)["werdykt"], "nierozstrzygnięte")
    def test_b_szum_gora(self):
        self.assertEqual(self.b(3.22, .5, kon=3)["werdykt"], "nierozstrzygnięte")
    def test_nad_szum(self):
        self.assertEqual(self.b(3.6, 1)["werdykt"], "małej naprawy nie znaleźliśmy")
    def test_zysk_szum(self):
        # nadwyżka ponad cenę jest pewna, bo szum S i INT4* się znosi, ale sam zysk S nie jest pewny
        E = {"INT3": tab(4), "INT4": tab(3), "INT3*": tab(4), "INT4*": tab(3, 2 / .35), "S": tab(3.6, 2), "blad wag": tab(3.9)}
        k = [f"cena {i}" for i in range(20)]
        w = R.werdykt_b(E | {n: tab(3.95) for n in k}, {}, .25, k, k, False, .5)
        self.assertGreater(w["nadwyzka S ponad cene"][1], 0); self.assertLess(w["INT3* minus S"][1], 0)
        self.assertEqual(w["werdykt"], "nierozstrzygnięte")
    def test_bw(self):
        w = lambda *a: self.b(3.1, 0, *a)["model byl potrzebny do wyboru"]
        self.assertEqual(w(3.14), "nie: błąd wag dorównuje")
        self.assertEqual(w(3.18), "nie wykazano, że zbędny")
        self.assertEqual(w(3.14, 1), "nie wykazano, że zbędny")
        self.assertEqual(w(3.16, 1), "nie wykazano, że zbędny")
    def test_darmowy(self):
        E = {"INT3": tab(4), "INT4": tab(3), "INT3*": tab(3.6), "INT4*": tab(3), "S": tab(3.1), "blad wag": tab(3.1)}
        self.assertAlmostEqual(R.werdykt_b(E, {}, .1, [], [], True, .5)["INT3 minus INT3*"][0], .4)
    def test_rywale(self):
        def r(v, s=0., S=3.1, d=.2):
            E = {"INT3": tab(4), "INT4": tab(3), "S": tab(S), "x": tab(v, s)}
            w = R.rywale(E, R.losy(E), {"x": d}, .25)["x"]
            return w["wystarcza"], w["lepszy od S"]
        self.assertEqual(r(3.05), ("tak", "tak"))
        self.assertEqual(r(3.15, .5), ("nierozstrzygnięte", "nierozstrzygnięte"))   # średnia dobra, przedział nie
        self.assertEqual(r(3.22, .5)[0], "nierozstrzygnięte")
        self.assertEqual(r(3.05, .5)[1], "nierozstrzygnięte")
        self.assertEqual(r(3.25), ("nie", "nie"))
        self.assertEqual(r(3.05, d=.26)[1], "droższy od S, tylko opis")
        self.assertEqual(r(3.05, d=.25)[1], "tak")
class Szu(unittest.TestCase):
    def test_budzety(self):
        self.assertEqual((S.BUDZETY, S.MALA), ((5, 10, 15, 25, 50), 25))
    def test_male(self):
        A, D = frozenset(range(1, 24, 2)), frozenset({8})   # 30%, tani
        self.assertEqual(S.wybierz({A: .8, D: .5}, WAG), (None, D))
    def test_male_remis(self):
        A, D = frozenset({0, 2}), frozenset({8})
        self.assertEqual(S.wybierz({A: .5, D: .5}, WAG)[1], D)
    def test_suma(self):
        a, b = np.zeros(60), np.zeros(60)
        a[[0, 2, 4, 6, 8, 10, 12, 14]] = 9, 9, 9, 9, 9, 9, 0, 0
        b[[12, 14, 16, 18, 20, 22, 4, 6]] = 9, 9, 9, 9, 9, 9, 1, 1
        a[[24, 26, 28, 30, 32, 34]] = b[[24, 26, 28, 30, 32, 34]] = 6
        k = S.kandydaci(a, b, WAG)
        self.assertEqual(S.napelnij(S.kolejnosc(a + b, WAG), WAG, 5), {24, 26, 28, 30, 32, 34})
        self.assertIn(frozenset({24, 26, 28, 30, 32, 34}), k)
    def test_kolejnosc_wyjmowania(self):
        w = np.zeros(60); w[[0, 2]] = 1, 2
        self.assertEqual(S.wyjmuj(frozenset({0, 2}), w, WAG, lambda s: 1), {2})
    def test_prog_rowny(self):
        w = np.zeros(60); w[[0, 2]] = 1, 2
        self.assertEqual(S.wyjmuj(frozenset({0, 2}), w, WAG, lambda s: .9), {2})
        A, B = frozenset({0}), frozenset({0, 2})
        self.assertEqual(S.wybierz({A: .9, B: .95}, WAG)[0], A)
    def test_ziarna(self):
        s = frozenset({0, 3, 7, 8})
        self.assertEqual(S.kontrole(s, WAG), S.kontrole(s, WAG, 42))
        self.assertEqual(S.kontrole(s, WAG, 41)[1], S._losuj([(2, 2, 435 * 435)], s, 30, np.random.default_rng(42)))
    def test_bw_pomija(self):
        z = np.zeros(60); z[0], z[1], z[2], z[4] = 30, 60, 10, 5
        self.assertEqual(S.wedlug_bledu_wag(z, frozenset({0, 2}), WAG), {0, 2})
    def test_straznik_mlp(self):
        with self.assertRaises(ValueError): S.kontrole(frozenset({0}), [1, 2] * 30)
    def test_krzywa_sort(self):
        k = [(1, 2), (0, 0)]
        np.testing.assert_allclose(S.przewidywane(k, [.5], [.25])[0], .5)
class Zao(unittest.TestCase):
    def test_tabela(self):
        self.assertEqual(Z.SIATKA, (100, 95, 90, 85, 80, 75, 70, 65, 60, 55, 50, 45, 40, 35, 30))
        self.assertEqual([Z.WARIANTY[f"poziomy-{n}"][:2] for n in (9, 11, 13)], [(-4, 4), (-5, 5), (-6, 6)])
    def test_bajty(self):
        self.assertEqual(Z.bajty(32, "poziomy-9"), 20)
        with self.assertRaises(ValueError): Z.bajty(33, "i4-zwykle")
class Tek(unittest.TestCase):
    def test_skrot(self):
        t, _ = T.wczytaj()
        self.assertEqual(T.skrot(t), T.SKROT)
        t["robocze"][0] = (*t["robocze"][0][:2], t["robocze"][0][2] + 1)
        self.assertNotEqual(T.skrot(t), T.SKROT)
    def test_pozycje(self):
        l = [{"type": "doc", "split": "x", "doc_id": "a", "n": 2, "mean_nll": {"M0": 1.}}] + [{"type": "t", "id": "a", "pos": p, "y": 5} for p in (1, 0)]
        z = lambda l: gzip.compress("\n".join(map(json.dumps, l)).encode())
        with self.assertRaises(ValueError): T.czytaj_zapis(z(l))
    def test_powtorzony(self):
        d = {"type": "doc", "split": "x", "doc_id": "a", "n": 1, "mean_nll": {"M0": 1.}}
        with self.assertRaises(ValueError): T.czytaj_zapis(gzip.compress("\n".join(map(json.dumps, [d, d, {"type": "t", "id": "a", "pos": 0, "y": 5}])).encode()))
    def dane(self):
        z = {}
        for c, n in (("oasst1_seen20", 8), ("stdlib_seen20", 8), ("oasst1_fresh30", 20), ("stdlib_fresh40", 20)):
            for i in range(n): z[f"{c}{i}"] = (c, np.full(130, len(z)), 1.)
        return z, {f"wt2_lambda_{i:04}": np.full(130, 1000 + i) for i in range(28)}
    def test_wybierz(self):
        z, w = self.dane(); T.wybierz(z, w)
        z2 = dict(z); z2["oasst1_seen201"] = z["oasst1_seen200"]
        with self.assertRaisesRegex(ValueError, "powtórzony"): T.wybierz(z2, w)
        z2 = dict(z); del z2["stdlib_fresh403"]
        with self.assertRaisesRegex(ValueError, "za mało"): T.wybierz(z2, w)
    def test_plik(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "x"; p.write_bytes(b"x")
            with mock.patch.dict(T.SHA, {p: "0"}), self.assertRaises(ValueError): T.bajty_pliku(p)
class Mod(unittest.TestCase):
    def test_nan(self):
        m = mock.Mock(norma=np.ones(4, np.float32), E=np.full((5, 4), np.nan, np.float32))
        with self.assertRaises(ValueError): M.blad(m, np.ones((3, 4), np.float32), np.array([1, 2, 3]))
I3, I4 = "i3-pelne", "i4-drobne"
class Sztuczna(P.Praca):
    def __init__(self, k, f, bledy, n=(2, 3)):
        super().__init__(k, mock.Mock(wag=WAG, n=60), {z: [(r, f"{z}{r}{i}", np.arange(1, 5)) for r in RODZ for i in range(ile)] for z, ile in zip(("robocze", "koncowe"), n)})
        self.f, self.b, self.ile = f, bledy, dict(zip(("robocze", "koncowe"), n))
    def e(self, *a):
        o = self.opis(*a); v = np.broadcast_to(self.f(o), 3)
        return {r: np.full(self.ile[o["zbior"]], float(v[i])) for i, r in enumerate(RODZ)}
    def bledy_wag(self, n): return self.b[n]
    def na_dysk(self, n): pass
class Pom(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory(); self.k = Path(self.t.name)
    def tearDown(self): self.t.cleanup()
    def et0(self, tabl):
        P.zapisz(self.k / "odtworzenie.json", {"zgodne": True})
        b = {n: [i + 1.0] for i, n in enumerate(("i4-zwykle", *reversed(P.POZIOMY), "i3-zwykle"))}
        p = Sztuczna(self.k, lambda o: tabl.get(o["baza"], 5), b)
        return P.etap0(p)
    def test_droga_085(self):
        w = self.et0({"i3-zwykle": 4, "i4-zwykle": 3, "i3-pelne": 3.15, "i4-drobne": 2.5})
        self.assertEqual((w["droga"], w["INT3*"], w["INT4*"]), ("B", "i3-pelne", "i4-drobne"))
        self.assertAlmostEqual(w["R INT3*"]["laczne"], .85)
        self.assertEqual(w["krzywa"][0][0], 0); self.assertEqual(len(w["krzywa"]), 6)
    def test_droga_najslabsze(self):
        w = self.et0({"i3-zwykle": 4, "i4-zwykle": 3, "i3-pelne": (3, 3, 3.2)})
        self.assertEqual(w["droga"], "B")
    def test_etap1(self):
        P.zapisz(self.k / "etap0.json", {"droga": "B", "INT3*": I3, "INT4*": I4, "krzywa": [[0, 0], [100, 1]], "srednie": {I3: {"a": 1}, I4: {"a": 0}}})
        p = Sztuczna(self.k, None, {I3: [1.] * 60, I4: [.5] * 60})
        g = np.random.default_rng(0); A, B = g.random((6, 60)), g.random((6, 60)) ** 4
        p.mapa = lambda j, a, b: {"a": A[j].tolist(), "b": B[j].tolist()}
        w = P.etap1(p)
        np.testing.assert_allclose(w["a"], A.mean(0)); np.testing.assert_allclose(w["b"], B.mean(0))
        self.assertAlmostEqual(w["szesc"], np.sort(B.mean(0))[-6:].sum() / B.mean(0).sum())
    def et2(self, szkoda, a, b, b3, b4):
        P.zapisz(self.k / "etap0.json", {"droga": "B", "INT3*": I3, "INT4*": I4})
        P.zapisz(self.k / "etap1.json", {"a": list(a), "b": list(b), "szesc": .5})
        def f(o):
            if o["nad"] is None: return {"i3-zwykle": 4., "i4-zwykle": 3., I3: 3.8, I4: 2.9}[o["baza"]]
            return szkoda(set(o["S"]))
        return P.etap2(Sztuczna(self.k, f, {I3: list(b3), I4: list(b4)}))
    def test_etap2(self):
        # 1 i 3 (MLP) wystarczaja; rodzaje roznia sie; miara zawsze od zwyklych
        g = np.random.default_rng(1); a, b = g.random(60) * .01, g.random(60) * .01
        a[[1, 3, 0]] = 9, 8, 0.1; b[[1, 3]] = 1, 2
        szk = lambda s: np.array([3.7, 3.6, 3.7]) - (.35 if 1 in s else 0) - (.3 if 3 in s else 0) - .0005 * len(s)
        b3, b4 = g.random(60) + 1, g.random(60)
        w = self.et2(szk, a, b, b3, b4)
        R_ = lambda s: float(min(4 - szk(set(s))))
        zm = [k[0] for k in w["zmierzone"]]
        kand = [sorted(s) for s in S.kandydaci(a, b, WAG)]
        self.assertEqual(zm[:len(kand)], kand)
        for s, r in w["zmierzone"]: self.assertAlmostEqual(r, R_(s))
        self.assertEqual(w["S"], [1, 3]); self.assertTrue(w["S osiaga prog"])
        self.assertAlmostEqual(w["R robocze S"], R_([1, 3])); self.assertAlmostEqual(w["cena S"], 6 / 120)
        self.assertEqual(w["blad wag"], sorted(S.wedlug_bledu_wag(b3 - b4, frozenset({1, 3}), WAG)))
        c, k = S.kontrole(frozenset({1, 3}), WAG)
        self.assertEqual((w["kontrole ceny"], w["kontrole skladu"]), ([sorted(s) for s in c], [sorted(s) for s in k]))
    def test_etap2_wyjmowanie_a_plus_b(self):
        # kazde jedno z {0, 2} wystarcza; a+b wskazuje, ze zostaje 0; samo b, ze 2
        a, b = np.zeros(60), np.zeros(60); a[[0, 2]], b[[0, 2]] = (5, 1), (1, 2)
        w = self.et2(lambda s: 3.0 if s & {0, 2} else 3.8, a, b, np.ones(60), np.zeros(60))
        self.assertEqual(w["S"], [0])
    def wybor(self, w):
        P.zapisz_wybor(P.Praca(self.k, mock.Mock(wag=WAG, n=60), {}), w)
    def test_etap3_podmieniony_wybor(self):
        self.wybor({"droga": "A", "INT3*": I3, "INT4*": I4})
        (self.k / "wybor.json").write_text((self.k / "wybor.json").read_text("utf8").replace(I4, "i4-zwykle"), "utf8", newline="\n")
        with self.assertRaisesRegex(RuntimeError, "zmienił się"): P.etap3(Sztuczna(self.k, lambda o: 3, {}))
    def test_etap2_tansze_z_wyjmowania(self):
        # kawałek 0 szkodzi, a jest w każdym tanim kandydacie; najlepszy tani zestaw powstaje dopiero przy wyjmowaniu
        g = np.random.default_rng(4); a, b = g.random(60), g.random(60)
        a[0] = b[0] = 9
        w = self.et2(lambda s: 4 - min(1, sum(WAG[i] for i in s) / 34) + .05 * (0 in s), a, b, np.ones(60), np.zeros(60))
        cena = lambda s: sum(WAG[i] for i in s)
        self.assertFalse(w["S osiaga prog"]); self.assertEqual(cena(w["S duzy"]), 31)
        self.assertNotIn(frozenset(w["S"]), S.kandydaci(a, b, WAG))
        self.assertEqual(cena(w["S"]), 30); self.assertAlmostEqual(w["R robocze S"], 30 / 34)
    def test_etap3(self):
        S_, bw = [1], [0, 2, 4]
        ceny, skl = [[5 + 2 * i] for i in range(20)], [[2 * i, 2 * i + 2, 2 * i + 4] for i in range(1, 20)]
        self.wybor({"droga": "B", "INT3*": I3, "INT4*": I4, "S": S_, "blad wag": bw, "kontrole ceny": ceny, "kontrole skladu": skl, "S duzy": None, "cena S": .025, "szesc": .5})
        klucz = lambda o: 3 + int(P.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()[:6], 16) / 2 ** 24
        p = Sztuczna(self.k, klucz, {})
        with mock.patch.object(P.Rg, "werdykt_b", return_value={}) as wb: P.etap3(p)
        E, dop, ud, c, s, ten, sz = wb.call_args[0]
        self.assertEqual(dop, {m: Z.doplata(m) for m in Z.RYWALE})
        ocz = {"INT3": ("i3-zwykle",), "INT4": ("i4-zwykle",), "INT3*": (I3,), "INT4*": (I4,), "S": (I3, I4, S_), "blad wag": (I3, I4, bw), "odwrotny": (I4, I3, S_)} | {m: (m,) for m in Z.RYWALE}
        for n, a in ocz.items(): self.assertEqual(E[n]["kod"][0], klucz(p.opis("koncowe", *a)), n)
        for l, zb in ((c, ceny), (s, skl)): self.assertEqual([E[n]["kod"][0] for n in l], [klucz(p.opis("koncowe", I3, I4, q)) for q in zb])
        self.assertEqual((ud, ten, sz), (.025, False, .5))
        self.assertEqual(P.czytaj(self.k / "wynik.json")["SHA-256 wybor.json"], P.sha256((self.k / "wybor.json").read_bytes()).hexdigest())
    def test_etap3_ten_sam(self):
        self.wybor({"droga": "B", "INT3*": I3, "INT4*": I4, "S": [1], "blad wag": [1], "kontrole ceny": [], "kontrole skladu": [], "S duzy": None, "cena S": .025, "szesc": .5})
        w = P.etap3(Sztuczna(self.k, lambda o: {"i3-zwykle": 4, "i4-zwykle": 3}.get(o["baza"], 3.5), {}))
        self.assertEqual(w["model byl potrzebny do wyboru"], "nie: ten sam zestaw")
    def test_etap3_a(self):
        self.wybor({"droga": "A", "INT3*": I3, "INT4*": I4})
        w = P.etap3(Sztuczna(self.k, lambda o: {"i3-zwykle": 4, I3: 3.5}.get(o["baza"], 3), {}))
        self.assertEqual(w["werdykt"], "nie potwierdziło się na tekstach końcowych")
    def test_podmiana_opisu(self):
        m = mock.Mock(wag=WAG, n=60)
        p = P.Praca(self.k, m, {"robocze": [("kod", "a", np.arange(4))]})
        p.licz = lambda o, d: [1. if o["baza"] == I3 else 2.]
        p.e("robocze", I3)
        P.zapisz(p.plik(p.opis("robocze", I4)), P.czytaj(p.plik(p.opis("robocze", I3))))
        with self.assertRaises(RuntimeError): p.e("robocze", I4)
    def test_mapa_klucz(self):
        p = P.Praca(self.k, mock.Mock(wag=WAG, n=60), {"robocze": [("kod", "a", np.arange(4))]})
        P.zapisz(self.k / "mapa/00.json", {"klucz": [I3, "i4-zwykle", "a"], "a": [], "b": []})
        with self.assertRaises(RuntimeError): p.mapa(0, I3, I4)
    def test_nan(self):
        with self.assertRaises(ValueError): P.zapisz(self.k / "x.json", {"a": float("nan")})
    def test_odtworz_int4(self):
        d = {"odtworzenie": [("rozmowy", "a", np.arange(4)), ("kod", "b", np.arange(4))]}
        p = P.Praca(self.k, mock.Mock(wag=WAG, n=60), d)
        p.licz = lambda o, _: [4., 4.] if o["baza"] == "i3-zwykle" else [2.723103, 2.7]
        self.assertFalse(P.odtworz(p, znane3={"a": 4., "b": 4.})["zgodne"])
    def test_odtworz_znane(self):
        d = {"odtworzenie": [("rozmowy", "a", np.arange(4)), ("kod", "b", np.arange(4))]}
        p = P.Praca(self.k, mock.Mock(wag=WAG, n=60), d)
        p.licz = lambda o, _: [4., 4.] if o["baza"] == "i3-zwykle" else [2.723103, 2.622229]
        self.assertTrue(P.odtworz(p, znane3={"a": 4., "b": 4.})["zgodne"])
    def main(self, krok, teksty, **kw):
        zap = {"r": ("oasst1_fresh30", np.arange(4), 1.), "k": ("stdlib_fresh40", np.arange(4), 2.)}
        with mock.patch.multiple(P, sprawdz_zamrozenie=lambda: None, KROKI=P.KROKI | {krok: (f := mock.Mock(return_value=None))}), \
             mock.patch.multiple(P.T, wczytaj=lambda: (teksty, zap), **kw), mock.patch.object(P.M, "Model"):
            P.main([krok, str(self.k / "w")])
        return f.call_args[0][0]
    def test_main_teksty(self):
        t = {"robocze": [("kod", "a", np.arange(4))]}
        with self.assertRaisesRegex(SystemExit, "inne teksty"): self.main("etap0", t)
    def test_main_rodzaje_start(self):
        t = {"robocze": [("kod", "a", np.arange(4))]}
        pr = self.main("etap0", t, SKROT=T.skrot(t))
        self.assertEqual([d[:2] for d in pr.teksty["odtworzenie"]], [("rozmowy", "r"), ("kod", "k")])
        self.assertTrue((self.k / "w/start.json").exists())
    def test_main_onnx(self):
        (self.k / "m").write_bytes(b"zly")
        with mock.patch.multiple(P, sprawdz_zamrozenie=lambda: None, ONNX=self.k / "m"), mock.patch.object(P.M, "eksport"), self.assertRaises(SystemExit):
            P.main(["wagi", str(self.k / "w")])
    def test_zamrozenie_plan_i_testy(self):
        t = self.k / "kod"; (t / "testy").mkdir(parents=True)
        for n in ("PLAN.md", "a.py", "testy/b.py"): (t / n).write_text(n)
        with mock.patch.object(P, "TU", t):
            (t / "SKROTY.sha256").write_text(P.skroty(), newline="\n")
            for n in ("PLAN.md", "testy/b.py"):
                (t / n).write_text("zmiana")
                with self.assertRaises(SystemExit): P.sprawdz_zamrozenie()
                (t / n).write_text(n)
    def test_czesci_pokrywaja(self):
        z = []
        for i in range(3): P.wykonaj([lambda j=j: z.append(j) for j in range(7)], (i, 3))
        self.assertEqual(sorted(z), list(range(7)))
if __name__ == "__main__":
    unittest.main()
