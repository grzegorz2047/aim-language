import functools
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
KOD = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOD))
import numpy as np

import dowod
import simplify as s

GLOWA = """# Próbny program
record W { p: [u8; 8] }

immutable fn prog(n: i32) -> u31 { return if n > 0 { abs(n) } else { 0 } }

frame x: W output 4 {
"""
KONIEC = """    # Większy z dwóch
    let k = if z1 > z0 { 1 } else { 0 }
    let m = max(z0, z1)
    print k
}
"""


def program(W, c, Z, cz, d=7):
    linia = lambda n, w, st, co: f"    let {n} = " + co.format(" ".join(
        [str(st)] + [f"{'+' if v >= 0 else '-'} {x} * {abs(v)}" for x, v in w]).replace("+ -", "- "))
    t = [linia(f"w{i}", [(f"x.p[{j}]", v) for j, v in enumerate(w)], st, f"prog({{}}) / {d}") for i, (w, st) in enumerate(zip(W, c))]
    t += [linia(f"z{i}", [(f"w{j}", v) for j, v in enumerate(w)], st, "{}") for i, (w, st) in enumerate(zip(Z, cz))]
    return GLOWA + "\n".join(t) + "\n" + KONIEC


def losowy(g, maks=7, n=5):
    return program(g.integers(-maks, maks + 1, (n, 8)), g.integers(0, 500, n), g.integers(-maks, maks + 1, (2, n)), g.integers(0, 90, 2))


@functools.lru_cache(64)
def skompiluj(tekst):
    out = []
    for n, w in re.findall(r"^    let (\w+) = (.*)$", re.sub(r"\n {8,}", " ", tekst), re.M):
        m = re.fullmatch(r"if (.*) \{ (.*) \} else \{ (.*) \}", w)
        out.append(f"{n} = " + (f"({m[2]}) if ({m[1]}) else ({m[3]})" if m else w.replace("/", "//")))
    return compile("\n".join(out), "program", "exec")


def wykonaj(tekst, x):
    """Zwykłe wykonanie programu w Pythonie, bez kodu simplify i dowod."""
    sr = {"x": SimpleNamespace(p=[int(v) for v in x]), "prog": lambda n: max(n, 0), "max": max}
    exec(skompiluj(tekst), sr)
    return {n: v for n, v in sr.items() if re.fullmatch(r"[wzkm]\d*", n)}


def zapisy(tekst):
    cz = s.czytaj(tekst)
    sumy = [c for c in cz if isinstance(c, s.Suma)]
    g = s.zrodla(sumy)
    yield s.grupuj(cz)
    for o in (True, False):
        for r in (True, False):
            for k in (True, False):
                yield s.zapisz(cz, s.uprosc(sumy, o, r, z_roznicami=k), g)
        for k in (True, False):
            yield s.zapisz(cz, s.plaszczyzny(sumy, o, k), g)


class Zgodnosc(unittest.TestCase):
    def test_losowe_programy(self):
        for z in range(60):
            g = np.random.default_rng(z)
            t = losowy(g, [1, 3, 7, 40, 1000][z % 5])
            X = [np.zeros(8, int), np.full(8, 255), *g.integers(0, 256, (6, 8)), *g.choice([0, 255], (6, 8))]
            for nowy in zapisy(t):
                dowod.sprawdz(t, nowy, w_aim=False)
                if z % 6 == 0 and z % 5 < 4:
                    dowod.sprawdz(t, nowy)
                for x in X:
                    self.assertEqual(wykonaj(t, x), wykonaj(nowy, x))

    def test_wszystkie_wejscia_malego_programu(self):
        t = program([[3, -5, 0, 0, 0, 0, 0, 0], [6, -5, 0, 0, 0, 0, 0, 0]], [9, 0], [[3, -7], [-3, 7]], [0, 5])
        for nowy in zapisy(t):
            for a in range(0, 256, 5):
                for b in range(256):
                    self.assertEqual(wykonaj(t, [a, b, *[0] * 6]), wykonaj(nowy, [a, b, *[0] * 6]))

    def test_potegi_daja_te_sama_wage(self):
        for w in [*range(-300, 0), *range(1, 300), 65535, -(2 ** 20) + 1]:
            for o in (True, False):
                p = s.potegi(w, o)
                self.assertEqual(sum(z << i if z > 0 else -(1 << i) for i, z in p), w)
                self.assertEqual(len({i for i, _ in p}), len(p))
            self.assertLessEqual(len(s.potegi(w, True)), len(s.potegi(w, False)))

    def test_wspolny_fragment_jest_liczony_raz(self):
        t = program([[1, 1, 1, 1, 0, 0, 0, 0]] * 4, [1, 2, 3, 4], [[1, 1, 0, 0], [0, 0, 1, 1]], [0, 0])
        nowy, _ = s.upraszczaj(t)
        self.assertEqual(s.policz(nowy)[2], 3 + 4 + 2)  # x0+x1+x2+x3 raz, cztery stałe, dwie sumy wyników

    def test_plaszczyzny(self):
        """Nawiasy przy tej samej potędze dwójki dają z powrotem te same wagi, także gdy części sumy są sobie równe."""
        g = np.random.default_rng(5)
        for z in range(40):
            W = g.integers(-40, 41, (6, 5)) if z % 2 else g.choice([-9, -3, 0, 3, 9], (6, 5))
            sumy = [s.Suma(f"y{r}", {f"x{k}": int(v) for k, v in enumerate(w) if v}, 0, "{}") for r, w in enumerate(W) if w.any()]
            for o in (True, False):
                for kol in (True, False):
                    u = s.plaszczyzny(sumy, o, kol)
                    zn = {f"x{k}": np.eye(5, dtype=int)[k] for k in range(5)}
                    for i, f in enumerate(u.fragmenty):
                        zn[f"wsp{i}"] = (zn[f.a] << f.i) + f.znak * (zn[f.b] << f.j)
                    for x, w in zip(sumy, u.wiersze):
                        np.testing.assert_array_equal(sum(y * (zn[n] << k) for (n, k), y in w.items()), [x.wagi.get(f"x{k}", 0) for k in range(5)])

    def test_poprawka_kolumny(self):
        """Dwie prawie równe kolumny: druga ma być policzona jako pierwsza plus mała poprawka."""
        a = [85, 51, 90, 77, 105, 43]
        self.assertEqual(s.roznice({"a": a, "b": [*a[:5], 171], "c": [-v for v in a]}, True), {"b": ("a", 1), "c": ("a", -1)})
        self.assertEqual(s.roznice({"a": a, "b": [*a[:5], 171], "c": [-v for v in a]}, False), {"b": ("a", 1)})
        self.assertEqual(s.roznice({"a": [1, 0, 0], "b": [0, 1, 0]}, True), {})

    def test_zapas_tylko_przy_mnozeniu(self):
        t = GLOWA + "    let a = x.p[0] - x.p[1] + x.p[2]\n    let b = x.p[0] - x.p[1] + x.p[3]\n    let c = x.p[0] - x.p[1] + x.p[4]\n    print max(a, b)\n}\n"
        self.assertIn("let wsp0 = x.p[0] - x.p[1]\n", s.upraszczaj(t)[0])

    def test_ten_sam_wynik_za_kazdym_razem(self):
        t = losowy(np.random.default_rng(3))
        kod = "import sys;sys.path.insert(0,sys.argv[1]);import simplify;print(simplify.upraszczaj(sys.stdin.read(),True)[0],end='')"
        r = [subprocess.run([sys.executable, "-X", "utf8", "-c", kod, str(KOD)], input=t, capture_output=True, encoding="utf-8",
                            env={"PYTHONHASHSEED": h, "SYSTEMROOT": "C:\\Windows"}, check=True, timeout=60).stdout for h in "12"]
        self.assertEqual(r[0], r[1])
        self.assertIn("wsp0", r[0])


class Falszerstwa(unittest.TestCase):
    """Dowód ma odrzucić każdą zmianę znaczenia, nawet najmniejszą."""

    def setUp(self):
        self.t = losowy(np.random.default_rng(5))
        self.n = s.upraszczaj(self.t, True)[0]
        dowod.sprawdz(self.t, self.n)

    def zle(self, nowy, co=""):
        self.assertNotEqual(nowy, self.n)
        with self.assertRaisesRegex(dowod.Niezgodne, co):
            dowod.sprawdz(self.t, nowy)

    def test_kazda_liczba_i_kazdy_znak(self):
        ramka = self.n.index("    let ")
        koniec = self.n.index("    # Większy")
        ile = 0
        for m in re.finditer(r"\d+| ([+-]) ", self.n[ramka:koniec]):
            a, b = ramka + m.start(), ramka + m.end()
            if self.n[a - 1].isalpha():
                continue  # numer w nazwie, sprawdzany niżej
            nowe = f" {'-' if m[1] == '+' else '+'} " if m[1] else str(int(m[0]) + 1)
            self.zle(self.n[:a] + nowe + self.n[b:])
            ile += 1
        self.assertGreater(ile, 60)

    def test_zamiana_nazw(self):
        for a, b in (("wsp0", "wsp1"), ("w0", "w1"), ("x.p[0]", "x.p[1]")):
            for m in re.finditer(re.escape(a) + r"(?=\W)", self.n):
                self.zle(self.n[:m.start()] + b + self.n[m.end():])

    def test_uklad(self):
        l = self.n.split("\n")
        z = [i for i, x in enumerate(l) if x.startswith("    let z")]
        self.zle("\n".join(l[:z[0]] + [l[z[1]], l[z[0]]] + l[z[1] + 1:]))
        for i in [i for i, x in enumerate(l) if x.startswith("    let ")]:
            self.zle("\n".join(l[:i] + l[i + 1:]))
        self.zle(self.n.replace("print k", "print m"), "układ")
        self.zle(self.n.replace("print k", "print wsp0"), "układ")
        self.zle(self.n + "frame y: W output 4 {\n}\n", "jedną ramkę")
        self.zle(self.n.replace("output 4", "output 5"), "przed ramką")
        self.zle(self.n.replace("n > 0", "n > 1"), "przed ramką")
        self.zle(self.n.replace("max(z0, z1)", "max(z1, z0)"), "m liczy")
        self.zle(self.n.replace("max(z0, z1)", "max(z0, wsp0)"))

    def test_zakres_i_ujemne(self):
        """Błędy zapisu wykrywa dowód, a zakresy liczb kompilator AIM."""
        glowa, reszta = self.t.split("    let w0 = ", 1)
        for dodatek, co in (("x.p[0] * 16777216", "poza zakres"), ("(x.p[0] - x.p[1]) * 2", "nieujemnych"), ("x.p[0] * x.p[1]", "iloczyn"),
                            ("nieznane + 1", "nieznana"), ("x.p[0] +", "oczekiwałem"), ("x.p[0] % 2", "nie rozumiem"), ("x.p[8]", "nieznana"),
                            ("y.p[0]", "nieznana"), ("prog(x.p[0])", "próg w nowym"), ("prog(x.p[0]) / 3", "próg w nowym"), ("x.p[0] / 3", "nie rozumiem"), ("(" * 3000 + "1", "nawiasów")):
            self.zle(f"{glowa}    let wsp0 = {dodatek}\n    let w0 = {reszta}", co)

    def test_nowa_nazwa_nie_zaslania(self):
        glowa, reszta = self.t.split("    let w0 = ", 1)
        for n in ("prog", "in", "true", "x", "W", "max", "1a"):
            self.zle(f"{glowa}    let {n} = x.p[0] + 1\n    let w0 = {reszta}")
        self.zle(self.n.replace("    let w1 = ", "    let w0 = x.p[0] + 1\n    let w1 = ", 1), "dwa razy")


class CudzyZapis(unittest.TestCase):
    """Zapis, w którym AIM widzi inne granice wyrażeń niż dowód. Każdy przypadek kiedyś przeszedł, choć wynik był inny."""

    def odrzuca(self, ramka, glowa=GLOWA):
        t = glowa.replace("output 4", "output 20") + ramka + "}\n"
        dowod.kompiluj(t)  # AIM taki program przyjmuje
        with self.assertRaises(dowod.Niezgodne):
            dowod.sprawdz(t, t)

    def test_wiersze_i_komentarze(self):
        a = "    let a = x.p[0] * 2 + x.p[1] * 2 + 7\n"
        for r in (a + "      * 5\n    print a\n", a + "    # uwaga\n    * 5\n    print a\n", a + "    print a\n    - 5\n",
                  a + "    print a # c\n        + 1\n", "    let a = x.p[0] # c\n        + 1\n    print a\n", a + "    # c\n        print 5\n",
                  "    let a = x.p[0]; print a\n", "    let a = if x.p[0] > 5 { x.p[1] } else { 0 }\n    print a\n", "    let c: u16 = x.p[0]\n    print c\n"):
            self.odrzuca(r)

    def test_bloki_i_rekordy(self):
        self.odrzuca("    if x.p[0] > 5 {\n    let a = x.p[0] + x.p[1]\n    print a\n    }\n    print 1\n")
        for typ in ("i16le", "u16le", "u24le"):
            self.odrzuca("    print x.p[0]\n", GLOWA.replace("[u8; 8]", f"[{typ}; 4]"))
        self.odrzuca("    print prog(x.p[0])\n", GLOWA.replace("n > 0", "n > 1"))

    def test_zakres_progu_jak_w_aim(self):
        """Dla AIM prog(5 - x) sięga 250, a nie 5."""
        t = GLOWA.replace("output 4", "output 9") + "    let w = prog(5 - x.p[0]) / 1\n    let z = 10 - w * 2\n    print z\n}\n"
        dowod.kompiluj(t)
        with self.assertRaisesRegex(dowod.Niezgodne, "nieujemnych"):
            dowod.sprawdz(t, t.replace("    let z = 10 - w * 2", "    let q = 5 - w\n    let z = q * 2"))

    def test_limit_dzialan(self):
        t = GLOWA + "    let a = x.p[0] + x.p[1]\n    print a\n}\n"
        n = t.replace("    let a", "".join(f"    let q{i} = x.p[0] + {i}\n" for i in range(4200)) + "    let a")
        dowod.sprawdz(t, n, w_aim=False)
        with self.assertRaisesRegex(dowod.Niezgodne, "4096"):
            dowod.sprawdz(t, n)


class Odmowy(unittest.TestCase):
    def test_liczba_po_lewej(self):
        t = GLOWA + "    let a = 3 * x.p[0] + 3 * x.p[1] + 3 * x.p[2]\n    print a\n}\n"
        self.assertEqual(s.policz(t), (3, 0, 2))
        n = s.upraszczaj(t)[0]
        self.assertLess(sum(s.policz(n)), 5)
        dowod.sprawdz(t, n)

    def test_nie_wiekszy_niz_oryginal(self):
        t = losowy(np.random.default_rng(1), 1000)
        with self.assertRaisesRegex(s.Odmowa, "krótszego"):
            s.upraszczaj(t)
        self.assertEqual(s.policz(s.upraszczaj(t, True)[0])[0], 0)

    def test_zajete_i_nieznane_nazwy(self):
        t = losowy(np.random.default_rng(1))
        with self.assertRaisesRegex(s.Odmowa, "wsp0"):
            s.upraszczaj(t.replace("# Próbny", "# wsp0"))
        with self.assertRaisesRegex(s.Odmowa, "zakresu"):
            s.upraszczaj(t.replace("    let w0 = prog(", "    let w0 = inna("))

    def test_plik_powstaje_tylko_po_dowodzie(self):
        with tempfile.TemporaryDirectory() as k:
            a, b = Path(k) / "a.aim", Path(k) / "b.aim"
            u = lambda *x: subprocess.run([sys.executable, "-X", "utf8", KOD / "simplify.py", a, b, *x], capture_output=True, encoding="utf-8", timeout=60)
            a.write_text("record W { p: [u8; 8] }\nframe x: W output 4 {\n    print 1\n}\n", encoding="utf-8")
            r = u()
            self.assertEqual((r.returncode, b.exists()), (1, False))
            self.assertIn("Odmowa", r.stderr)
            t = losowy(np.random.default_rng(1))
            a.write_text(t, encoding="utf-8", newline="\n")
            r = u("--bez-mnozen")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("udowodniona", r.stdout)
            dowod.sprawdz(t, b.read_text(encoding="utf-8"))
            self.assertEqual(s.policz(b.read_text(encoding="utf-8"))[0], 0)


class WAim(unittest.TestCase):
    def test_aim_daje_te_same_bajty(self):
        import onnx

        import zmierz
        import na_aim
        m = onnx.load(KOD.parent / "claude-onnx-kod/przyklady-aim/cyfry-geste.onnx")
        t = na_aim.konwertuj(m, "cyfry-geste.onnx", bity=2)[0]
        n = s.upraszczaj(t)[0]
        dowod.sprawdz(t, n)
        self.assertLess(sum(s.policz(n)), .6 * sum(s.policz(t)))
        self.assertGreater(zmierz.porownaj(t, n)[0], .8)
        zla = re.sub(r"(let z0 = )", r"\g<1>9000 + ", n)
        with self.assertRaisesRegex(AssertionError, "inne odpowiedzi"):
            zmierz.porownaj(t, zla)


if __name__ == "__main__":
    unittest.main()
