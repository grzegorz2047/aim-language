import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

import sztuczne as X
import koncowe as K
import model as M
import regula as R
import tabela as T
import zapis as Z

V, N = 80, 300
MODEL = "E:/AIM/models/HuggingFaceTB/SmolLM2-135M-Instruct/12fd25f77366fa6b3b4b768ec3050bf629380bac/tokenizer.json"


class Zapis(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        self.m, self.tok = X.model(V), X.Tok()
        self.w = X.wiersze("kopie", V, N, 2, role=("czestosc", "lambda"))

    def pelne(self, y, t, mi, f):
        s = M.logits(self.m, Z.stan(self.m, y)).astype(np.float64)
        return Z.softmax(s), (1 - mi) * Z.softmax(s / t) + mi * f

    def test_liczby(self):
        y = Z.tokeny(self.tok, self.w[0]["tekst"], N)
        f = Z.wygladz(np.arange(V))
        self.assertAlmostEqual(f.sum(), 1)
        p0, p1 = self.pelne(y, 0.9, 0.05, f)
        np.testing.assert_allclose(p1.sum(1), 1)
        d = Z.liczby(self.m, Z.stan(self.m, y), y, 0.9, 0.05, f)
        r = np.arange(N)
        np.testing.assert_allclose(d["m0"], p0[r, y], rtol=1e-5)
        np.testing.assert_allclose(d["m1"], p1[r, y], rtol=1e-5)
        np.testing.assert_array_equal(d["lider0"], p0.argmax(1))
        np.testing.assert_array_equal(d["lider1"], p1.argmax(1))
        np.testing.assert_allclose(d["p_lider1"], p1.max(1), rtol=1e-5)
        for i in range(N):
            for j, t in enumerate(d["u"]):
                if t in y[:i]:
                    self.assertAlmostEqual(d["p_m1"][i, j], p1[i, t], places=6)
                else:
                    self.assertEqual(d["p_m1"][i, j], 0)
        p = Z.przy_temperaturach(self.m, Z.stan(self.m, y), y)
        np.testing.assert_allclose(p[:, 2], d["m0"], rtol=1e-12)
        np.testing.assert_allclose(0.95 * p[:, 1] + 0.05 * f[y], d["m1"], rtol=1e-12)

    def test_ocena_z_pelnym_rozkladem(self):
        """Błąd i zwycięzca z zapisu są takie same jak z pełnego rozkładu wszystkich tokenów."""
        t, mi = Z.robocze(self.w, self.m, self.tok, self.d, {}, V, N)
        f = Z.wygladz(np.load(self.d / "czestosc.npy"))
        g = np.random.default_rng(0)
        tab = {"okno K1": 64, "lambda": {k: g.integers(0, 96, 41) / 100 for k in ("P", "K1", "K2")}}
        for d in T.czytaj(self.d):
            o, y = T.ocen_dokument(d, tab), d["y"]
            p1 = self.pelne(y, t, mi, f)[1]
            u, glosy, _ = R.podpowiedzi(y, str(d["id"]))
            for k, v in (("P", "P"), ("K1", "K1-64"), ("K2", "K2")):
                h = np.zeros((N, V))
                h[:, u] = glosy[v] / np.maximum(glosy[v].sum(1, keepdims=True), 1)
                x = o[f"lambda {k}"][:, None]
                q = (1 - x) * p1 + x * h
                np.testing.assert_allclose(q.sum(1), 1)
                np.testing.assert_allclose(o[f"nll {k}"], -np.log(q[np.arange(N), y]), rtol=1e-5)
                self.assertGreaterEqual((o[f"top {k}"] == q.argmax(1)).mean(), 0.999)

    def test_czestosc_tylko_z_osobnych_tekstow(self):
        Z.robocze(self.w, self.m, self.tok, self.d, {}, V, N)
        self.assertEqual(np.load(self.d / "czestosc.npy").sum(), 4 * N)
        self.assertEqual(len(list(self.d.glob("dok-*.npz"))), 4)
        self.assertEqual(json.loads((self.d / "ustawienia.json").read_text("utf8"))["dokumenty"], 4)

    def test_wznowienie(self):
        Z.robocze(self.w, self.m, self.tok, self.d, {"a": 1}, V, N)
        przed = {p.name: {k: v.tobytes() for k, v in np.load(p).items()} for p in self.d.glob("dok-*.npz")}
        (self.d / "dok-0001.npz").unlink()
        (self.d / "krok1/stan-0002.npz").unlink()
        (self.d / "dok-0003.npz.tmp").write_bytes(b"polowa")
        Z.robocze(self.w, self.m, self.tok, self.d, {"a": 1}, V, N)
        self.assertEqual(przed, {p.name: {k: v.tobytes() for k, v in np.load(p).items()} for p in self.d.glob("dok-*.npz")})
        with self.assertRaises(ValueError):
            Z.robocze(self.w, self.m, self.tok, self.d, {"a": 2}, V, N)

    def test_teksty(self):
        p = self.d / "t.jsonl"

        def czytaj(w, role):
            p.write_text("".join(json.dumps(r) + "\n" for r in w), "utf8")
            return Z.wczytaj_teksty(p, role)
        role = {"czestosc", "lambda"}
        self.assertEqual(czytaj([dict(self.w[0], tekst="1\r\n2"), self.w[-1]], role)[0]["tekst"], "1\n2")
        for zle in ([self.w[0], dict(self.w[-1], id=self.w[0]["id"])], [self.w[0], dict(self.w[-1], tekst=self.w[0]["tekst"])],
                    [self.w[0], dict(self.w[-1], id="git-add.adoc")], self.w[:1], self.w + [dict(self.w[0], id="k", rola="koniec", tekst="1")]):
            with self.assertRaises(ValueError):
                czytaj(zle, role)
        for tekst, n in (("1 2 3", 4), ("1 0 3 4", 4)):
            with self.assertRaises(ValueError):
                Z.tokeny(self.tok, tekst, n)
        # Znaki, które Python też uważa za koniec wiersza, oraz numer jako liczba.
        dziwny = "a\u0085b\u2028c\u2029d\x0be"
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in (dict(self.w[0], tekst=dziwny, id=7), self.w[-1])), "utf8", newline="\n")
        r = Z.wczytaj_teksty(p, role)[0]
        self.assertEqual((r["tekst"], r["id"]), (dziwny, "7"))

    def test_ustawienia(self):
        Z.ustal(self.d / "a", {"x": 1})
        Z.ustal(self.d / "a", {"x": 1})
        self.assertEqual([p.name for p in (self.d / "a").iterdir()], ["ustawienia.json"])
        (self.d / "b").mkdir()
        (self.d / "b/dok-0000.npz").write_bytes(b"")
        with self.assertRaises(ValueError):
            Z.ustal(self.d / "b", {"x": 1})

    def test_polecenia(self):
        """Cała droga przez te same wejścia co z wiersza poleceń, ze sztucznym modelem i tokenizerem."""
        d = self.d / "z odstępem"
        d.mkdir()
        pliki = {"robocze": X.wiersze("kopie", V, N, 6, role=("czestosc", "lambda")), "koniec": X.wiersze("kopie", V, N, 9, role=("koniec",), zrodla=("git",), ziarno=5)}
        for k, w in pliki.items():
            (d / f"{k}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in w), "utf8")
        (d / "wagi").mkdir()
        np.save(d / "wagi/w.npy", np.arange(3))
        (d / "tok.json").write_text("{}")
        s = lambda k: str(d / k)
        falszywe = types.SimpleNamespace(Tokenizer=types.SimpleNamespace(from_file=lambda p: self.tok))
        with mock.patch.dict(sys.modules, tokenizers=falszywe), mock.patch.object(M, "Model", lambda f: self.m), \
                mock.patch.multiple(Z, N=N, SLOWNIK=V), mock.patch.object(T, "MIN_TOKENOW", 1000):
            Z.main("robocze", s("robocze.jsonl"), s("wagi"), s("tok.json"), s("r"))
            T.main("dobierz", s("r"), s("tabela.json"))
            koncowe = ("koncowe", s("koniec.jsonl"), s("wagi"), s("tok.json"), s("k"), s("tabela.json"), s("r/czestosc.npy"))
            Z.main(*koncowe)
            T.main("ocen", s("k"), s("tabela.json"), s("wynik.json"))
            self.assertEqual(json.loads((d / "wynik.json").read_text("utf8"))["dokumenty"], 9)
            with np.load(d / "k/ocena-0000.npz") as o, np.load(d / "k/dok-0000.npz") as z:
                k2 = np.zeros((N, N), int)
                k2[tuple(o["miejsca_K2"][:, :2].T - 1)] = o["miejsca_K2"][:, 2]
                np.testing.assert_array_equal(k2, R.losowe(R.miejsca(z["y"])[1], "koniec-git-0"))
                self.assertGreater(k2.sum(), 0)
            # Zmiana kodu, progów, wag, tekstów końcowych użytych do doboru i niepełny zapis muszą zatrzymać program.
            with mock.patch.object(T, "kod", lambda: {"tabela.py": "inny"}):
                for f, a in ((T.main, ("ocen", s("k"), s("tabela.json"), s("w2.json"))), (Z.main, koncowe), (T.main, ("dobierz", s("r"), s("t2.json")))):
                    with self.assertRaises(ValueError):
                        f(*a)
            with self.assertRaises(ValueError):
                T.main("dobierz", s("k"), s("t2.json"))
            (d / "k/dok-0003.npz").unlink()
            with self.assertRaises(ValueError):
                T.main("ocen", s("k"), s("tabela.json"), s("w2.json"))
            np.save(d / "wagi/w.npy", np.arange(4))
            with self.assertRaises(SystemExit):
                Z.main(*koncowe)
        self.assertFalse((d / "w2.json").exists() or (d / "t2.json").exists())

    def test_stop_blokuje_koncowe(self):
        with self.assertRaises(ValueError):
            Z.koncowe(self.w, self.m, self.tok, self.d / "k", {}, {"stop": True}, None, N)
        self.assertFalse((self.d / "k").exists())

    def test_wybor_plikow(self):
        f = self.d / "git"
        duzy = "1 " * 3000
        for n in ("RelNotes/2.1", "git-checkout", "git-switch", "config", "howto/x", "maly", *(f"git-p{i:03}" for i in range(110))):
            (f / n).parent.mkdir(parents=True, exist_ok=True)
            (f / f"{n}.adoc").write_text({"maly": "1 2", "howto/x": duzy + "\ninclude::../config.adoc[]\n"}.get(n, duzy), "utf8")
        (f / "git-p000.adoc").write_text("111111111 " * 600, "utf8")  # dość bajtów, za mało tokenów
        pliki = K.kandydaci(f)
        self.assertEqual(sorted(set(pliki) - {f"git-p{i:03}" for i in range(110)}), ["git-checkout", "howto/x"])
        pliki = {k: b.replace(b"include::../config.adoc[]", b"") for k, b in pliki.items()}
        a = K.losuj(pliki, self.tok)
        self.assertEqual((len(a), a), (100, K.losuj(pliki, self.tok)))
        self.assertNotIn("git-p000.adoc", [r["id"] for r in a])
        self.assertEqual(len(K.losuj(dict(list(pliki.items())[:90]), self.tok)), 89)
        with self.assertRaises(ValueError):
            K.losuj(dict(list(pliki.items())[:80]), self.tok)

    @unittest.skipUnless(os.path.exists(MODEL), "brak lokalnego tokenizera")
    def test_prawdziwy_tokenizer(self):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(MODEL)
        s = "Ala\tma   kota.\n\n\n`git x` 12345 <|im_start|>user\nzażółć<|im_end|>\n"
        self.assertEqual(tok.decode(Z.tokeny(tok, s, None).tolist(), skip_special_tokens=False), s)
        self.assertEqual(tok.token_to_id("<|endoftext|>"), 0)
        self.assertEqual(Z.tokeny(tok, "<|im_start|>", None).tolist(), [tok.token_to_id("<|im_start|>")])
        self.assertEqual(tok.get_vocab_size(), Z.SLOWNIK)


if __name__ == "__main__":
    unittest.main()
