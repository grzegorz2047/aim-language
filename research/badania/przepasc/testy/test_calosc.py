import contextlib
import gc
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from wspolne import maly
import model as M
import pomiar as P
import zaokraglanie as Z

RODZ = ("wiki", "rozmowy", "kod")


def teksty(rob=2, kon=3, dl=40, V=60):
    g = np.random.default_rng(8)
    d = lambda z, n: [(r, f"{z}-{r}-{i}", g.integers(1, V, dl + i)) for r in RODZ for i in range(n)]
    return {"robocze": d("r", rob), "koncowe": d("k", kon), "odtworzenie": d("o", 2)[2:]}


class Baza(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.k = Path(self.t.name)

    def tearDown(self):
        self.__dict__.pop("pr", None)
        gc.collect()
        self.t.cleanup()


class PrawdziweLiczenie(Baza):
    """Mały model z prawdziwym przejściem w przód."""

    def setUp(self):
        super().setUp()
        (self.k / "w").mkdir()
        self.pr = P.Praca(self.k / "p", maly(self.k / "w"), teksty())

    def zwykle_e(self, W, y):
        x = M.wejscie(self.pr.model, y)
        for i, w in enumerate(W):
            x = M.kawalek(self.pr.model, i, w, x)
        return M.blad(self.pr.model, x, y)

    def test_zestaw_i_mapa_wprost(self):
        pr, i3, i4 = self.pr, "i3-pelne", "i4-drobne"
        ex = pr.model.dokladne
        W = {n: [{p: Z.scisnij(a, n) for p, a in w.items()} for w in ex] for n in (i3, i4)}
        zloz = lambda baza, nad, S: [W[nad][i] if i in S else W[baza][i] for i in range(6)]
        for dysk in (False, True):
            if dysk:
                pr.na_dysk(i3), pr.na_dysk(i4)
            e = pr.e("koncowe", i3, i4, {1, 4})
            for r in RODZ:
                np.testing.assert_allclose(e[r], [self.zwykle_e(zloz(i3, i4, {1, 4}), y) for q, _, y in
                                                  pr.teksty["koncowe"] if q == r], rtol=0, atol=1e-6)
            for p in (pr.k / "pomiary").iterdir():
                p.unlink()
        y = pr.teksty["robocze"][3][2]
        m = pr.mapa(3, i3, i4)
        e3, e4 = self.zwykle_e(W[i3], y), self.zwykle_e(W[i4], y)
        np.testing.assert_allclose(m["a"], [e3 - self.zwykle_e(zloz(i3, i4, {i}), y) for i in range(6)], atol=1e-6)
        np.testing.assert_allclose(m["b"], [self.zwykle_e(zloz(i4, i3, {i}), y) - e4 for i in range(6)], atol=1e-6)

    def test_bledy_wag(self):
        b = self.pr.bledy_wag("i3-dobrane")
        d = self.pr.model.dokladne
        self.assertAlmostEqual(b[1], sum(((d[1][p].astype(float) - Z.scisnij(d[1][p], "i3-dobrane")) ** 2).sum() for p in d[1]))
        self.pr.na_dysk("i3-dobrane")
        self.assertEqual(b, self.pr.bledy_wag("i3-dobrane"))

    def test_jeden_model_ma_jeden_opis(self):
        o = self.pr.opis
        self.assertEqual(o("koncowe", "i3-pelne", "i4-pelne", range(6)), o("koncowe", "i4-pelne"))
        self.assertEqual(o("koncowe", "i3-pelne", "i4-pelne", ()), o("koncowe", "i3-pelne"))
        self.assertEqual(o("koncowe", "i3-pelne", "i4-pelne", {4, 1}), o("koncowe", "i3-pelne", "i4-pelne", [1, 4]))
        self.assertNotEqual(o("koncowe", "i3-pelne", "i4-pelne", {1}), o("robocze", "i3-pelne", "i4-pelne", {1}))
        self.assertNotEqual(o("koncowe", "i3-pelne", "i4-pelne", {1}), o("koncowe", "i4-pelne", "i3-pelne", {1}))

    def test_odtworzenie(self):
        doki = self.pr.teksty["odtworzenie"]
        znane = {k: self.zwykle_e([{p: Z.scisnij(a, "i3-zwykle") for p, a in w.items()} for w in self.pr.model.dokladne], y)
                 for _, k, y in doki}
        e4 = {r: float(v.mean()) for r, v in self.pr.e("odtworzenie", "i4-zwykle").items()}
        with mock.patch.object(P, "INT4_ZNANE", e4):
            self.assertTrue(P.odtworz(self.pr, znane3=znane)["zgodne"])
            (self.pr.k / "odtworzenie.json").unlink()
            znane[doki[0][1]] += .003
            self.assertFalse(P.odtworz(self.pr, znane3=znane)["zgodne"])
        with self.assertRaisesRegex(RuntimeError, "nie odtworzyły"):
            P.etap0(self.pr)

    def test_eksport_jak_w_poprzedniej_probie(self):
        import onnx
        from onnx import helper, numpy_helper
        from wspolne import stary
        g = np.random.default_rng(0)
        w = {"model.layers.3.attn.q_proj.MatMul.weight": g.normal(size=(4, 6)), "model.embed_tokens.weight": g.normal(size=(5, 4)),
             "model.layers.30.final_norm_layernorm.weight": g.normal(size=4), "cos_cache": g.normal(size=3)}
        init = [numpy_helper.from_array(a.astype(np.float32), n) for n, a in w.items()]
        onnx.save(helper.make_model(helper.make_graph([], "g", [], [], init)), self.k / "m.onnx")
        M.eksport(self.k / "m.onnx", self.k / "a")
        stary().export(self.k / "m.onnx", self.k / "b")
        nazwy = sorted(p.name for p in (self.k / "a").iterdir())
        self.assertEqual(nazwy, sorted(p.name for p in (self.k / "b").iterdir()))
        self.assertEqual(nazwy, ["3.attn.q_proj.npy", "30.final_norm_layernorm.npy", "model.embed_tokens.npy"])
        for n in nazwy:
            self.assertEqual((self.k / "a" / n).read_bytes(), (self.k / "b" / n).read_bytes())


class Udawany:
    """60 kawałków; szkoda kawałka to waga wrażliwości razy kwadrat błędu zaokrąglenia."""

    def __init__(self, wrazliwe, krzywa):
        g = np.random.default_rng(4)
        self.n, self.krzywa = 60, krzywa
        self.dokladne = [{"q" if i % 2 == 0 else "g": g.normal(size=(1, 576 if i % 2 else 192)).astype(np.float32)}
                         for i in range(60)]
        self.wag = [576 if i % 2 else 192 for i in range(60)]
        s = [sum(((a - Z.scisnij(a, "i3-zwykle")) ** 2).sum() for a in w.values()) for w in self.dokladne]
        self.c = np.array([wrazliwe.get(i, wrazliwe[None]) * self.wag[i] / 192 / s[i] for i in range(60)])
        self.c /= sum(self.c * s)  # zwykłe INT3 ma szkodę 1

    def kawalek(self, _, i, w, x):
        return x + self.c[i] * sum(float(((a - w[p]) ** 2).sum()) for p, a in self.dokladne[i].items())

    def blad(self, _, x, y):
        return 2.5 + self.krzywa(x) * (1 + .05 * np.sin(float(y.sum())))


class CalaProba(Baza):
    def proba(self, wrazliwe, krzywa=lambda x: 1.6 * x, kroki=None, czesci=False, sposoby=Z.SPOSOBY):
        u = Udawany(wrazliwe, krzywa)
        self.pr = P.Praca(self.k, u, teksty(8, 20))
        P.zapisz(self.k / "odtworzenie.json", {"zgodne": True})
        with (mock.patch.multiple(M, kawalek=u.kawalek, blad=u.blad, wejscie=lambda m, y: 0.0),
              mock.patch.object(Z, "SPOSOBY", sposoby)):
            for n in kroki or ("etap0", "etap1", "etap2", "etap3"):
                if czesci:
                    for i in range(3):
                        self.assertIsNone(P.KROKI[n](self.pr, (i, 3)))
                out = P.KROKI[n](self.pr)
                self.assertEqual(P.KROKI[n](self.pr), out)  # powtórka niczego nie zmienia
        return out

    def test_znajduje_ukryte_slabe_punkty(self):
        slabe = {i: 100 for i in (7, 20, 32, 41)}
        w = self.proba({None: .05} | slabe, czesci=True)
        wyb = self.pr.wez("wybor.json")
        self.assertEqual(wyb["droga"], "B")
        self.assertLessEqual(set(wyb["S"]), set(slabe))
        self.assertTrue(wyb["S osiaga prog"])
        self.assertEqual(w["werdykt"], "mała naprawa istnieje")
        self.assertEqual((w["liczy sie dobor kawalkow"], w["liczy sie numer warstwy"]), ("tak", "tak"))
        self.assertEqual([len(wyb["kontrole ceny"]), len(wyb["kontrole skladu"])], [20, 20])
        self.assertGreater(self.pr.wez("etap1.json")["szesc"], .9)

    def test_szkody_rozlozone(self):
        w = self.proba({None: 1}, lambda x: 2 * x ** 1.35, sposoby=("zwykle",))
        z = self.pr.wez("etap0.json")
        self.assertEqual((z["droga"], z["INT3*"], z["INT4*"]), ("B", "i3-zwykle", "i4-zwykle"))
        m = self.pr.wez("etap1.json")  # krzywa przewiduje sumy, choć żadna nie równa się luce
        self.assertGreater(m["suma a"], 1.1 * m["luka"])
        self.assertLess(m["suma b"], .8 * m["luka"])
        self.assertLess(abs(m["suma b z krzywej"] / m["suma b"] - 1), .25)
        self.assertEqual((w["werdykt"], w["szkody rozlozone"]), ("małej naprawy nie znaleźliśmy", True))

    def test_wina_zaokraglania(self):
        w = self.proba({None: 1}, lambda x: 0 if x < .6 else 1.6)
        self.assertEqual(w["rywale"]["rywal-192"]["wystarcza"], "tak")
        self.assertEqual(self.pr.wez("etap0.json")["droga"], "A")
        self.assertEqual(self.pr.wez("wybor.json")["droga"], "A")
        self.assertEqual(w["werdykt"], "przepaść robiło głównie zaokrąglanie")
        self.assertFalse((self.k / "mapa").exists())

    def test_brak_przepasci(self):
        w = self.proba({None: 1}, lambda x: 0)
        self.assertEqual(self.pr.wez("etap0.json")["droga"], "stop")
        self.assertIn("nierozstrzygnięte", w["werdykt"])
        self.assertFalse(list((self.k / "pomiary").glob("koncowe-*")))

    def test_drogi_zestaw_nie_zaslania_taniego(self):
        slabe = {i: 100 for i in range(1, 37, 3) if i % 2} | {i: 100 for i in range(2, 60, 10)}
        slabe |= {i: 100 for i in (39, 41, 43, 45, 47, 49)}
        w = self.proba({None: .01} | slabe, sposoby=("zwykle",))
        wyb = self.pr.wez("wybor.json")
        self.assertFalse(wyb["S osiaga prog"])
        self.assertLessEqual(wyb["cena S"], .25)
        self.assertGreater(sum(self.pr.wag[i] for i in wyb["S duzy"]) / sum(self.pr.wag), .25)
        self.assertIn("S duzy", w["R"])
        self.assertGreater(w["R"]["S duzy"]["laczne"], w["R"]["S"]["laczne"])

    def test_kolejnosc_krokow_i_zapis_raz(self):
        self.pr = P.Praca(self.k, Udawany({None: 1}, float), teksty(8, 20))
        for n in ("etap0", "etap1", "etap2", "etap3"):
            with self.assertRaisesRegex(RuntimeError, "najpierw wcześniejszy krok"):
                P.KROKI[n](self.pr)
        self.assertEqual(self.pr.raz("x.json", {"a": (1, 2)}), {"a": [1, 2]})
        self.pr.raz("x.json", {"a": [1, 2]})
        with self.assertRaisesRegex(RuntimeError, "inną treść"):
            self.pr.raz("x.json", {"a": [1, 3]})

    def test_zmieniony_wybor_zatrzymuje_etap_3(self):
        self.proba({None: 1}, kroki=("etap0", "etap1", "etap2"), sposoby=("zwykle",))
        w = self.pr.wez("wybor.json")
        w["S"][0] = next(i for i in range(60) if i not in w["S"])
        P.zapisz(self.k / "wybor.json", w)
        with self.assertRaisesRegex(RuntimeError, "zmienił się"):
            P.etap3(self.pr)
        self.assertFalse(list((self.k / "pomiary").glob("koncowe-*")))

    def test_podmieniony_pomiar_zatrzymuje(self):
        self.proba({None: 1}, kroki=("etap0",))
        p = self.pr.plik(self.pr.opis("robocze", "i3-zwykle"))
        d = P.czytaj(p)
        P.zapisz(p, d | {"id": d["id"][::-1]})
        with self.assertRaisesRegex(RuntimeError, "zły zapis"):
            self.pr.e("robocze", "i3-zwykle")


class Zamrozenie(Baza):
    def test_bez_zgodnych_skrotow_nie_rusza(self):
        t = self.k / "kod"
        (t / "testy").mkdir(parents=True)
        for n in ("PLAN.md", "a.py", "testy/b.py"):
            (t / n).write_text(n)
        with mock.patch.object(P, "TU", t), mock.patch.object(T := P.T, "wczytaj", side_effect=AssertionError("ruszyło")):
            for n in ("wagi", *P.KROKI):
                with self.assertRaisesRegex(SystemExit, "nie są zamrożone"):
                    P.main([n, str(self.k / "w")])
            (t / "SKROTY.sha256").write_text(P.skroty(), newline="\n")
            P.sprawdz_zamrozenie()
            (t / "a.py").write_text("zmiana")
            with self.assertRaisesRegex(SystemExit, "różnią się"):
                P.main(["etap0", str(self.k / "w")])
        self.assertFalse((self.k / "w").exists())

    def test_zla_czesc(self):
        for c in ("2/2", "-1/2"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                P.main(["etap0", str(self.k), f"--czesc={c}"])


if __name__ == "__main__":
    unittest.main()
