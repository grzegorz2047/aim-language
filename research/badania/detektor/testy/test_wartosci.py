"""Porównanie z definicjami policzonymi wprost z surowych wag oraz użyte progi. Napisane po celowym psuciu kodu."""
import sys
import unittest
from pathlib import Path
from unittest import mock
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import detektor as D
import sztuczne as S

W = D.Wymiary(L=3, H=6, KV=2, DH=8)  # G = 3, KV = 2: zamiana G i KV musi wyjść na jaw
MM = 30
RODZ = "q", "k", "v", "g", "u", "o", "dn"


def mno(we=None, wy=None, D_=W.D):
    we, wy = (np.ones(D_) if x is None else 1 / x for x in (we, wy))
    return dict.fromkeys(RODZ[:5], we) | dict.fromkeys(RODZ[5:], wy)


def model(z=0, rodzaj="ogony", wym=W, M=MM):
    g = np.random.default_rng([z, 77])
    war, no = S.szum(g, wym, M, rodzaj)
    return war, [g.uniform(.3, 3, wym.D) for _ in no], g


def pelne(war, no, l, wym=W):
    """Pełne macierze działania, policzone wprost z surowych wag."""
    w, na, nm = war[l], no[2 * l], no[2 * l + 1]
    h, out = wym.DH // 2, {"ov": [], "qk": [], "mlp": [w["dn"][:, i:i + 1] * (w["u"][i] * nm) for i in range(len(w["u"]))]}
    for a in range(wym.H):
        g = a // wym.G
        c = lambda p, i: w[p][i * wym.DH:(i + 1) * wym.DH] * na
        q, k = c("q", a), c("k", g)
        out["ov"].append(w["o"][:, a * wym.DH:(a + 1) * wym.DH] @ c("v", g))
        out["qk"].append([np.outer(q[p] - 1j * q[p + h], k[p] + 1j * k[p + h]) for p in range(h)])
    return out


def bez_progu(kaw, f):
    wyn = D.Wynik()
    with mock.patch.object(D, "prog", lambda *a: 0):
        f(kaw, wyn)
    return wyn


def zgodna(sila, z):
    return sila if sila * z > 0 else 0


def zp(a, os=-1):
    """wynik_z niezależnie od kodu"""
    b = np.sort(np.abs(a), axis=os); n = a.shape[os]
    p = .9 * (n - 1); i = int(p)
    c = np.take(b, [i], os) * (1 - p + i) + np.take(b, [min(i + 1, n - 1)], os) * (p - i)
    a = np.where(c > 0, np.sign(a) * np.minimum(np.abs(a), c), a)
    return a.sum(os) / np.sqrt((a ** 2).sum(os))


class Postac(unittest.TestCase):
    def test_kanon_zachowuje_dzialanie(self):
        war, no, g = model()
        we, wy = np.exp(g.normal(0, 1, (2, W.D)))
        k = D.kanon(war, no, W, np.float64, mno(we, wy))
        for l in range(W.L):
            p = pelne(war, no, l)
            for a in range(W.H):
                i, j = l * W.H + a, l * W.KV + a // W.G
                np.testing.assert_allclose(k.O[i] @ k.V[j], p["ov"][a] / wy[:, None] / we, atol=1e-9)
                for x in range(W.DH // 2):
                    np.testing.assert_allclose(np.outer(k.Q[i, x].conj(), k.K[j, x]), p["qk"][a][x] / we / we[:, None], atol=1e-9)
            np.testing.assert_allclose(k.bramka[l], war[l]["g"] * no[2 * l + 1] / we, atol=1e-12)
            for m in range(MM):
                np.testing.assert_allclose(np.outer(k.zapis[l, m], k.wzmoc[l, m]) * k.sila[l, m], p["mlp"][m] / wy[:, None] / we, atol=1e-9)
        np.testing.assert_allclose(k.V @ k.V.transpose(0, 2, 1), np.broadcast_to(np.eye(W.DH), (len(k.V), W.DH, W.DH)), atol=1e-9)
        nq = (np.abs(k.Q) ** 2).sum(-1).reshape(-1, W.G, W.DH // 2).sum(1)
        np.testing.assert_allclose(nq, (np.abs(k.K) ** 2).sum(-1), rtol=1e-9)

    def test_skala_wspolrzednych(self):
        """Mnożnik ma być średnim udziałem współrzędnej w energii kawałka, osobno dla czytania i pisania."""
        war, no, _ = model(1)
        war[0]["g"][:] *= 50
        war[1]["dn"][3] *= 100
        war[2]["q"][:, 5] *= 100
        k0 = D.kanon(war, no, W, np.float64, mno())
        e = lambda x, os: (lambda y: y / y.sum())((np.abs(x) ** 2).sum(os))
        we, wy = [], []
        we += [e(x, 0) for x in k0.Q] + [e(x, 0) for x in k0.K]
        for l in range(W.L):
            p = pelne(war, no, l)
            we += [e(np.concatenate(p["ov"][g * W.G:(g + 1) * W.G]), 0) for g in range(W.KV)]
            we += [e(k0.bramka[l], 0), e(np.concatenate([np.linalg.norm(m) * m[np.abs(m).sum(1).argmax()][None] / np.linalg.norm(m[np.abs(m).sum(1).argmax()]) for m in p["mlp"]]), 0)]
            wy += [e(x, 1) for x in k0.O[l * W.H:(l + 1) * W.H]]
            wy += [e(np.stack([np.linalg.norm(m) * m[:, np.abs(m).sum(0).argmax()] / np.linalg.norm(m[:, np.abs(m).sum(0).argmax()]) for m in p["mlp"]]), 0)]
        we, wy = (np.sqrt(np.mean(x, 0) * W.D) for x in (we, wy))
        k = D.przygotuj(war, no, W)
        np.testing.assert_allclose(k.bramka, k0.bramka / we, rtol=1e-9)
        p = pelne(war, no, 0)["ov"][0]
        np.testing.assert_allclose(k.O[0] @ k.V[0], p / wy[:, None] / we, atol=1e-9 * np.abs(p).max())

    def test_wiele_mocnych_wspolrzednych(self):
        """Zachowanie: 1/4 współrzędnych ×30 w czytaniu lub w pisaniu nie zmienia siły powtórek i połączeń."""
        for czyta, pisze in ((30, 1), (1, 30)):
            g = np.random.default_rng(21)
            war, no = S.szum(g)
            S.powtorz_wynik(war, S.MALE, (0, 1), (2, 2), .3); S.powtorz_uwage(war, S.MALE, (0, 0), (3, 3), .3)
            S.powtorz_neurony(war, 0, 2, range(5), .3)
            a = D.szukaj(D.przygotuj(war, no, S.MALE)).znaleziska
            for w in war:
                for p in w:
                    w[p][slice(32) if p in ("o", "dn") else (slice(None), slice(32))] *= pisze if p in ("o", "dn") else czyta
            b = D.szukaj(D.przygotuj(war, no, S.MALE)).znaleziska
            for r in D.RODZINY[:3]:
                self.assertEqual([x[:2] for x in a[r]], [x[:2] for x in b[r]])
                for x, y in zip(a[r], b[r]):
                    self.assertLess(abs(x[3] - y[3]), .08, (r, czyta, pisze, x, y))


class Wartosci(unittest.TestCase):
    """z i siły z definicji, przy progu 0. Sprawdza też, że każde sprawdzenie naprawdę jest policzone."""
    def setUp(self):
        self.war, no, g = model(2, "gauss")
        S.kopiuj(self.war, W, (1, 4), .3)
        S.powtorz_uwage(self.war, W, (0, 1), (0, 5), .3)
        S.czesc(self.war, W, "q", 0, 5)[...] *= -1
        S.dopasuj(self.war, W, (2, 1), .3)
        S.czesc(self.war, W, "q", 2, 1)[...] *= -1
        self.no = [np.ones(W.D) for _ in no]
        self.k = D.kanon(self.war, self.no, W, np.float64, mno())
        p = [pelne(self.war, self.no, l) for l in range(W.L)]
        self.ov = [x for q in p for x in q["ov"]]
        self.qk = [np.stack(x) for q in p for x in q["qk"]]
        self.mlp = [q["mlp"] for q in p]

    def test_pary(self):
        wyn = bez_progu(self.k, D.pary_glowic); n = W.L * W.H
        pary = [(a, b) for a in range(n) for b in range(a + 1, n)]
        for r, M in ((D.RODZINY[0], self.ov), (D.RODZINY[1], self.qk)):
            zn = wyn.znaleziska[r]
            self.assertEqual([x[:2] for x in zn], pary)
            self.assertEqual(wyn.sprawdzen[r], len(zn))
            for a, b, z, s in zn:
                il = (M[a] * M[b].conj()).real
                skl = il.sum(1) if M is self.ov else il.sum((0, 2))
                self.assertAlmostEqual(z, zp(skl), 8)
                self.assertAlmostEqual(s, zgodna(il.sum() / np.linalg.norm(M[a]) / np.linalg.norm(M[b]), z), 8)

    def test_proste(self):
        wyn = bez_progu(self.k, D.proste_glowice)
        for r, M in ((D.RODZINY[3], self.ov), (D.RODZINY[4], [x.real.sum(0) for x in self.qk])):
            self.assertEqual([x[:2] for x in wyn.znaleziska[r]], [(a, a) for a in range(W.L * W.H)])
            self.assertEqual(wyn.sprawdzen[r], len(M))
            for a, _, z, s in wyn.znaleziska[r]:
                d = np.diag(M[a])
                self.assertAlmostEqual(z, zp(d), 8)
                self.assertAlmostEqual(s, zgodna(d.sum() / np.sqrt(W.DH * (M[a] ** 2).sum()), z), 8)

    def test_neurony_wartosci(self):
        with mock.patch.object(D, "MIN_SREDNIA_NEURONU", .1):
            wyn = bez_progu(self.k, D.neurony)
        j = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
        G, U, Z = (np.concatenate(x) for x in ([j(w["g"]) for w in self.war], [j(w["u"]) for w in self.war], [j(w["dn"].T) for w in self.war]))
        ocz = {}
        for a in range(len(G)):
            for b in range(a + 1, len(G)):
                g, u, d = G[a] * G[b], U[a] * U[b], Z[a] * Z[b]
                s = g + np.sign(u.sum()) * u + np.sign(d.sum()) * d
                if s.sum() >= .3 and zp(s) >= 0:
                    ocz[a, b] = (zp(s), g.sum() * u.sum() * d.sum())
        m = {x[:2]: x[2:] for x in wyn.znaleziska["neurony"]}
        self.assertEqual(set(m), set(ocz)); self.assertEqual(len(m), len(wyn.znaleziska["neurony"]))
        for x in m: np.testing.assert_allclose(m[x], ocz[x], atol=1e-9)

    def test_polaczenia_wartosci(self):
        wyn = bez_progu(self.k, D.polaczenia)
        r = lambda l, p, i, n: self.war[l][p][i * n:(i + 1) * n]
        czyta, pisze = {}, {}
        for l in range(W.L):
            for a in range(W.H): czyta["q", l * W.H + a] = self.k.Q[l * W.H + a], 2 * l; pisze["o", l * W.H + a] = self.k.O[l * W.H + a].T, 2 * l
            for a in range(W.KV):
                czyta["k", l * W.KV + a] = self.k.K[l * W.KV + a], 2 * l
                czyta["v", l * W.KV + a] = np.concatenate(self.ov[(l * W.KV + a) * W.G:(l * W.KV + a + 1) * W.G]), 2 * l
            czyta["g", l] = self.war[l]["g"], 2 * l + 1
            nz = np.linalg.norm(self.war[l]["dn"], axis=0); nu = np.linalg.norm(self.war[l]["u"], axis=1)
            czyta["u", l] = self.war[l]["u"] * nz[:, None], 2 * l + 1
            pisze["dn", l] = self.war[l]["dn"].T * nu[:, None], 2 * l + 1
        ocz = {(p, c) for p in pisze for c in czyta if pisze[p][1] < czyta[c][1]}
        zn = wyn.znaleziska["połączenia"]
        self.assertEqual({x[:2] for x in zn}, ocz)
        self.assertEqual((wyn.sprawdzen["połączenia"], len(zn)), (len(ocz),) * 2)
        for p, c, z, kr in zn:
            A, B = ((x.conj().T @ x).real for x in (czyta[c][0], pisze[p][0]))
            s = (A * B)[::2, 1::2].sum(1)
            self.assertAlmostEqual(z, zp(s), 7)
            self.assertAlmostEqual(kr, (np.abs(czyta[c][0] @ pisze[p][0].T) ** 2).sum() / (np.diag(A) * np.diag(B)).sum() if c[0] not in "qk"
                                   else (A * B).sum() / (np.diag(A) * np.diag(B)).sum(), 7)

    def test_skladniki_udzial(self):
        g = np.random.default_rng(5); war, no = S.szum(g)
        for l, p in enumerate(("g", "u", "dn")): S.skladnik(war, g, l, p, 1, .5)
        k = D.kanon(war, no, S.MALE, np.float64, mno(D_=S.MALE.D)); wyn = D.Wynik(); D.skladniki(k, wyn)
        for ((p, l), n, lp, u), (l0, p0) in zip(wyn.znaleziska["składniki"], enumerate(("g", "u", "dn"))):
            self.assertEqual((p, l, n), (p0, l0, 1))
            x = {"g": k.bramka[l], "u": k.wzmoc[l] * k.sila[l][:, None], "dn": k.zapis[l] * k.sila[l][:, None]}[p]
            v = np.linalg.svd(x[:, ::2], full_matrices=False)[0][:, 0]; b = x[:, 1::2]; y = v @ b
            self.assertAlmostEqual(u, (y ** 2).sum() / (b ** 2).sum(), 9)
            t = (y ** 2 / (v ** 2 @ b ** 2)).sum(); m = b.shape[1]
            self.assertAlmostEqual(lp, (m / 2 * np.log(t / m) + (m - t) / 2) / np.log(10), 6)


class Progi(unittest.TestCase):
    def test_uzyte_progi(self):
        """Każda rodzina pyta o próg dla dokładnie tylu sprawdzeń, ile podaje, i z właściwą liczbą stron."""
        war, no, _ = model(3); p = D.prog
        k = D.przygotuj(war, no, W)
        for f, rodz, str_ in ((D.pary_glowic, D.RODZINY[:2], 2), (D.proste_glowice, D.RODZINY[3:5], 2), (D.neurony, ["neurony"], 1), (D.polaczenia, ["połączenia"], 2)):
            wyn, uz = D.Wynik(), []
            def szpieg(*a, **b): uz.append(p(*a, **b)); return uz[-1]
            with mock.patch.object(D, "prog", szpieg): f(k, wyn)
            for r in rodz:
                self.assertAlmostEqual(min(uz), np.sqrt(2 * np.log(str_ * wyn.sprawdzen[r] * 7 / .01)), 9, r)
        # wspólne kierunki: próg na log p
        with mock.patch.object(D, "log_ogon", lambda t, n: np.full(len(t), np.log(.01 / 7 / (3 * W.L * 24)) + 1e-9)):
            wyn = D.Wynik(); D.skladniki(k, wyn)
            self.assertEqual(wyn.sprawdzen["składniki"], 3 * W.L * 24); self.assertEqual(wyn.znaleziska["składniki"], [])
        with mock.patch.object(D, "log_ogon", lambda t, n: np.full(len(t), np.log(.01 / 7 / (3 * W.L * 24)) - 1e-9)):
            wyn = D.Wynik(); D.skladniki(k, wyn)
            self.assertEqual([x[1] for x in wyn.znaleziska["składniki"]], [24] * 9)

    def test_wynik_z(self):
        g = np.random.default_rng(6)
        for a in (g.standard_t(2, 64), -np.abs(g.standard_normal(64)), g.standard_normal(20) - 1, np.r_[-3, np.zeros(30)]):
            self.assertAlmostEqual(float(D.wynik_z(a)), zp(a), 12)
            self.assertEqual(D.wynik_z(-a), -D.wynik_z(a))
        self.assertEqual(D.wynik_z(np.zeros(5)), 0)
        self.assertEqual(D.ALFA, .01)


class Brzegi2(unittest.TestCase):
    def test_martwe_same_q_albo_same_k(self):
        for p in "qkvo":
            war, no, _ = model(4); war[1][p][:] = 0
            with np.errstate(all="raise", under="ignore"):
                k = D.przygotuj(war, no, W)
                wyn = D.szukaj(k)
            for x in (k.V, k.O, k.Q, k.K): self.assertTrue(np.isfinite(x).all())
            self.assertEqual({r for r, z in wyn.znaleziska.items() if z}, set())

    def test_zla_norma(self):
        for zla in (np.nan, np.inf):
            for i in (2, 3):
                war, no, _ = model(4); no[i][2] = zla
                with self.assertRaisesRegex(ValueError, "warstwa 1"): D.przygotuj(war, no, W)


class Neurony2(unittest.TestCase):
    @staticmethod
    def kaw(b, w, z):
        w1 = D.Wymiary(L=1, H=2, KV=1, DH=b.shape[1] // 2); j = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
        return D.Kawalki(w1, None, None, None, None, b[None], j(w)[None], j(z)[None], np.ones((1, len(b))))

    def test_jedna_wspolna_wspolrzedna_i_przeciwna_reszta(self):
        x = np.r_[1, np.full(127, .02)]; a = np.stack([x, np.r_[1, -x[1:]]]); g = np.random.default_rng(8).standard_normal((2, 128))
        s = D.jednostkowe(a)[0]; self.assertLess(D.wynik_z(3 * s[0] * s[1]), -D.prog(2, 1))
        wyn = D.Wynik(); D.neurony(self.kaw(a, a, a), wyn); self.assertEqual(wyn.znaleziska["neurony"], [])

    def test_ponad_4096_par(self):
        x = np.random.default_rng(9).standard_normal((3, 1, 128)).repeat(100, 1)
        wyn = D.Wynik(); D.neurony(self.kaw(*x), wyn); self.assertEqual(len(wyn.znaleziska["neurony"]), 4950)


    def test_znoszace_sie_neurony_maja_ujemna_sile(self):
        g, u, d = np.random.default_rng(10).standard_normal((3, 1, 128)).repeat(2, 1)
        for zu, zd, znak in ((1, 1, 1), (-1, -1, 1), (1, -1, -1), (-1, 1, -1)):
            wyn = D.Wynik()
            D.neurony(self.kaw(g, u * [[1], [zu]], d * [[1], [zd]]), wyn)
            (_, _, _, sila), = wyn.znaleziska["neurony"]
            self.assertAlmostEqual(sila, znak, 9)


class Wspolne(unittest.TestCase):
    """Kierunki wspólne dla wszystkich kawałków to nie jest związek między dwoma konkretnymi."""
    W = S.MALE

    def ile(self, war, no, wspolne):
        """Połączenia poniżej 1 pomijamy: usuwanie wspólnych kierunków samo tworzy słabe „unikanie”."""
        zn = D.szukaj(D.przygotuj(war, no, self.W, wspolne=wspolne)).znaleziska
        return {r: n for r, z in zn.items() if (n := len([x for x in z if r != "połączenia" or x[3] > 1]))}

    def test_zwykly_detektor_myli_wspolne_z_wlasnym(self):
        """Zapisana granica metody: kawałki są niezależne, a alarmów jest bardzo dużo."""
        self.assertGreater(self.ile(*S.szum_wspolny(np.random.default_rng(1)), False)["połączenia"], 100)

    def test_po_usunieciu_wspolnych_cisza(self):
        for rodzaj in ("potęgowy", "kierunek", "średnia"):
            for z in range(12):
                war, no = S.szum_wspolny(np.random.default_rng([z, 60]), rodzaj=rodzaj)
                self.assertEqual(self.ile(war, no, True), {}, (rodzaj, z))
        for rodzaj in S.RODZAJE:
            for z in range(6):
                self.assertEqual(self.ile(*S.szum(np.random.default_rng([z, 61]), rodzaj=rodzaj), True), {}, (rodzaj, z))

    def test_wlasny_zwiazek_zostaje(self):
        for z in range(4):
            g = np.random.default_rng([z, 62])
            war, no = S.szum_wspolny(g)
            S.powtorz_wynik(war, self.W, (0, 1), (2, 2), .3)
            S.powtorz_uwage(war, self.W, (0, 0), (3, 3), .3)
            S.kopiuj(war, self.W, (1, 0), .3)
            S.dopasuj(war, self.W, (2, 3), .3)
            S.polacz(war, self.W, (1, 2), (3, 1), .2)
            S.powtorz_neurony(war, 0, 2, range(5), .3)
            zn = D.szukaj(D.przygotuj(war, no, self.W, wspolne=True)).znaleziska
            self.assertEqual({r: [x[:2] for x in v if r != "połączenia" or x[3] > 1] for r, v in zn.items()},
                             {"wynik głowic": [(1, 10)], "uwaga głowic": [(0, 15)], "kopiowanie": [(4, 4)], "dopasowanie": [(11, 11)],
                              "neurony": [(i, 320 + i) for i in range(5)], "połączenia": [(("o", 6), ("k", 7))], "składniki": []})
            # kontrola usuwa konkretny związek, a wspólne kierunki zostawia
            k = S.wymieszaj_zwiazki(war, no, g)
            self.assertEqual(self.ile(k, no, True), {})
            self.assertGreater(self.ile(k, no, False)["połączenia"], 50)

    def test_kontrola_dziala_w_ukladzie_po_normie(self):
        """Mnożnik normy można przenieść do wag i z powrotem, a kontrola ma dać ten sam model."""
        war, no = S.szum_wspolny(np.random.default_rng(7))
        n2 = [np.random.default_rng([7, i]).uniform(.3, 3, self.W.D) for i in range(len(no))]
        w2 = [{p: x / n2[2 * l + (p in "gu")] if p not in ("o", "dn") else x for p, x in w.items()} for l, w in enumerate(war)]
        a, b = (S.wymieszaj_zwiazki(w, n, np.random.default_rng(8)) for w, n in ((war, no), (w2, n2)))
        for l in range(self.W.L):
            for p in a[l]:
                np.testing.assert_allclose(b[l][p] * (n2[2 * l + (p in "gu")] if p not in ("o", "dn") else 1), a[l][p], atol=1e-9)

    def test_skala_wspolrzednych_nic_nie_zmienia(self):
        """Rozciągnięcie współrzędnych, osobno przy czytaniu i pisaniu, daje te same własne związki i prawie te same liczby."""
        g = np.random.default_rng(9)
        war, no = S.szum_wspolny(g)
        S.powtorz_wynik(war, self.W, (0, 1), (2, 2), .3)
        S.polacz(war, self.W, (1, 2), (3, 1), .2)
        r, o = np.exp(g.normal(0, 1, (2, self.W.D)))
        w2 = [{p: x * o[:, None] if p in ("o", "dn") else x * r for p, x in w.items()} for w in war]
        a, b = (D.szukaj(D.przygotuj(w, no, self.W, wspolne=True)).znaleziska for w in (war, w2))
        for rodz in a:
            x, y = ([v for v in zn[rodz] if rodz != "połączenia" or v[3] > 1] for zn in (a, b))
            self.assertEqual([v[:2] for v in x], [v[:2] for v in y])
            np.testing.assert_allclose([v[2:] for v in x], [v[2:] for v in y], rtol=.05)
            self.assertEqual(len(x), rodz in ("wynik głowic", "połączenia"))

    def test_rodzaje_wspolnych_kierunkow(self):
        w = S.szum_wspolny(np.random.default_rng(1), rodzaj="kierunek")[0][0]
        self.assertAlmostEqual(np.linalg.svd(w["g"])[1][0] ** 2 / (w["g"] ** 2).sum(), .05, 1)
        self.assertGreater(np.linalg.svd(w["g"])[1][0] ** 2 / (w["g"] ** 2).sum(), .04)
        w = S.szum_wspolny(np.random.default_rng(1), rodzaj="średnia")[0]
        self.assertAlmostEqual(np.mean([x["g"].mean() for x in w]), .15, 2)

    def test_odwrotny_pierwiastek(self):
        x = np.random.default_rng(3).standard_normal((3, 400, 24)) * np.linspace(.3, 3, 24)
        x[1] *= 100  # wielki kawałek nie może zdominować średniej
        p = D.odwrotny_pierwiastek(x)
        C = np.mean([a.T @ a / (a ** 2).sum() for a in x], 0) * 24
        np.testing.assert_allclose(p @ C @ p, np.eye(24), atol=1e-9)
        x[:, :, 0] = 0
        self.assertAlmostEqual(np.linalg.norm(D.odwrotny_pierwiastek(x), 2), 10, 9)
        np.testing.assert_array_equal(D.odwrotny_pierwiastek(np.zeros((2, 3, 4))), np.eye(4))


class Dodatki(unittest.TestCase):
    def test_wtorne(self):
        war, no = S.szum(np.random.default_rng(12))
        S.kopiuj(war, S.MALE, (0, 0), 0)
        S.kopiuj(war, S.MALE, (2, 3), 0)
        S.powtorz_wynik(war, S.MALE, (0, 1), (1, 2), .1)
        wyn = D.szukaj(D.przygotuj(war, no, S.MALE))
        self.assertEqual([x[:2] for x in wyn.znaleziska["wynik głowic"]], [(0, 11), (1, 6)])
        self.assertEqual(D.wtorne(wyn), {"wynik głowic": [(0, 11)], "uwaga głowic": []})

    def test_wtorne_wymaga_obu_glowic(self):
        # para mocno podobna nie jest wtórna, nawet gdy obie głowice kopiują: to może być zwykły duplikat
        wyn = D.Wynik({"wynik głowic": [(1, 2, 9, .2), (1, 3, 9, -.29), (3, 5, 9, .3), (3, 5, 9, -.9)], "uwaga głowic": [(1, 2, 9, .2)],
                       "kopiowanie": [(1, 1, 9, .9), (3, 3, 9, .1), (5, 5, 9, .9)], "dopasowanie": [(2, 2, 9, .9)]})
        self.assertEqual(D.wtorne(wyn), {"wynik głowic": [(1, 3)], "uwaga głowic": []})

    def test_duplikat_glowicy_kopiujacej(self):
        war, no = S.szum(np.random.default_rng(12))
        S.kopiuj(war, S.MALE, (0, 1), .5)
        S.powtorz_wynik(war, S.MALE, (0, 1), (2, 2), .02)
        wyn = D.szukaj(D.przygotuj(war, no, S.MALE))
        self.assertEqual({x[0] for x in wyn.znaleziska["kopiowanie"]}, {1, 10})
        self.assertEqual((wyn.ile["wynik głowic"]["od 0.7"]["par"], D.wtorne(wyn)["wynik głowic"]), (1, []))

    def test_dodatnie_nie_zalezy_od_liczby_kierunkow(self):
        """Czyste kopiowanie i dopasowanie ma 1 (albo −1 po zmianie znaku) przy dowolnie nierównych kierunkach, a szum około 0."""
        war, no = S.szum(np.random.default_rng(3))
        n, d = S.MALE.DH, 1 / np.arange(1, 1 + S.MALE.DH)[:, None]
        war[0]["v"][:n] = d * np.linalg.qr(war[0]["v"][:n].T)[0].T
        war[0]["o"][:, :n] = -war[0]["v"][:n].T
        war[1]["k"][:n] *= d
        war[1]["q"][:n] = war[1]["k"][:n]
        kaw = D.kanon(war, no, S.MALE, np.float64, dict.fromkeys("q k v o g u dn".split(), np.ones(S.MALE.D)))
        wyn = D.Wynik()
        D.proste_glowice(kaw, wyn)
        k, u = (np.array(wyn.dodatnie[r]) for r in ("kopiowanie", "dopasowanie"))
        self.assertAlmostEqual(k[0], -1, 9)
        self.assertAlmostEqual(u[4], 1, 9)
        self.assertLess(max(np.abs(np.delete(k, 0)).max(), np.abs(np.delete(u, 4)).max()), .2)
        self.assertLess(abs(wyn.znaleziska["kopiowanie"][0][3]), .5)  # zwykła siła jest tu myląco mała
        # wzór z sumą wartości osobliwych liczony wprost, dla głowicy z szumu
        q, x = (np.concatenate([y.real, y.imag]) for y in (kaw.Q[7], kaw.K[3]))
        self.assertAlmostEqual(u[7], np.trace(q.T @ x) / np.linalg.svd(q.T @ x, compute_uv=False).sum(), 9)

    def test_wynik_z_nie_zalezy_od_skali(self):
        a = np.random.default_rng(0).standard_normal((5, 90)).astype(np.float32)
        for x in (1e-30, 1e-22, 1e20, 1e30):
            np.testing.assert_allclose(D.wynik_z(a * np.float32(x)), D.wynik_z(a), rtol=1e-5)
        self.assertEqual(D.wynik_z(np.zeros(4)), 0)

    def test_sila_przeczaca_pewnosci(self):
        self.assertEqual([D.sila(*x) for x in ((-2, 4, 5), (2, 4, 5), (-2, 4, -5), (1, 0, 5))], [0, .5, -.5, 0])

    def test_niepelne_o(self):
        """Wspólna martwa kolumna O albo O o trzech kierunkach nie może przerwać programu."""
        for typ in (np.float32, np.float64):
            war, no, g = model(4)
            war[0]["o"][:, ::W.DH] = 0
            war[1]["o"] = np.concatenate([g.standard_normal((W.D, 3)) @ g.standard_normal((3, W.DH)) for _ in range(W.H)], 1)
            war[2]["v"][:] = 0
            for wspolne in (False, True):
                k = D.przygotuj(war, no, W, typ, wspolne)
                self.assertEqual(k.V.dtype, typ)
                with np.errstate(all="raise", under="ignore"):
                    D.szukaj(k)


class Sztuczne(unittest.TestCase):
    def test_wmieszaj(self):
        g = np.random.default_rng(7)
        c, w = g.standard_normal((2, 200000)); w *= 5; e = np.linalg.norm(c); s = c.copy()
        S.wmieszaj(c, w, .2)
        cos = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)
        self.assertAlmostEqual(cos(c, w) ** 2, .8, 2); self.assertAlmostEqual(cos(c, s) ** 2, .2, 2); self.assertAlmostEqual(np.linalg.norm(c) / e, 1, 2)

    def test_powtorz_z_wlasciwej_grupy(self):
        for f, p, r in ((S.powtorz_wynik, "v", "o"), (S.powtorz_uwage, "k", "q")):
            war, no, _ = model(5); f(war, W, (0, 2), (2, 4), 0)
            j = lambda x: x / np.linalg.norm(x)
            np.testing.assert_allclose(j(S.czesc(war, W, r, 2, 4)), j(S.czesc(war, W, r, 0, 2)))
            np.testing.assert_allclose(j(S.czesc(war, W, p, 2, 1)), j(S.czesc(war, W, p, 0, 0)))

    def test_przestaw_zmienia_kazdy_rodzaj_zapisu(self):
        war, no, g = model(6); w2, n2, mapa = S.przestaw(war, no, W, g)
        j = lambda x: x / np.linalg.norm(x)
        for l in range(W.L):
            a, b = pelne(war, no, l), pelne(w2, n2, l)
            gl = mapa["głowice"][l]; nn = mapa["neurony"][l]
            for i in range(W.H):
                np.testing.assert_allclose(b["ov"][i], a["ov"][gl[i]], atol=1e-8)
                np.testing.assert_allclose(np.stack(b["qk"][i]), np.stack(a["qk"][gl[i]]), atol=1e-8)
                for p, x in (("o", i), ("q", i), ("v", i // W.G), ("k", i // W.G)):
                    y = gl[i] if p in "oq" else gl[i] // W.G
                    m = 1 if p == "o" else n2[2 * l] / no[2 * l]
                    A, B = S.czesc(w2, W, p, l, x) * m, S.czesc(war, W, p, l, y)
                    self.assertLess(abs((j(A) * j(B)).sum()), .9, p)
            for i in range(MM):
                np.testing.assert_allclose(b["mlp"][i], a["mlp"][nn[i]], atol=1e-8)
        self.assertTrue(any((x != np.arange(MM)).any() for x in mapa["neurony"]))
        self.assertTrue(any((x % W.G != np.arange(W.H) % W.G).any() for x in mapa["głowice"]))

    def test_rodzaje_szumu(self):
        kurt = lambda x: (x ** 4).mean() / (x ** 2).mean() ** 2
        g = np.random.default_rng
        self.assertGreater(kurt(S.szum(g(0), rodzaj="ogony")[0][0]["g"]), 6)
        w = S.szum(g(0), rodzaj="skrajne")[0]
        e = [np.flatnonzero((x := (m[p] ** 2).mean(1 if p in ("o", "dn") else 0)) > 50 * np.median(x)).tolist() for m in w for p in m]
        self.assertEqual(len(e[0]), 2); self.assertTrue(all(x == e[0] for x in e))


if __name__ == "__main__":
    unittest.main()
