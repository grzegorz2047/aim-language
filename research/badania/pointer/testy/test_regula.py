"""Reguła w Pythonie i w AIM na sztucznych ciągach. AIM_REPO: katalog z aim.py w wersji 26 lub nowszej."""
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import regula as R


def wprost(y, r):
    """Definicja z planu, słowo po słowie. r: numer przewidywanego miejsca od zera."""
    najlepsza, gdzie = 0, []
    for k in range(1, r):
        n = 0
        while n < 4 and k - 1 - n >= 0 and y[k - 1 - n] == y[r - 1 - n]:
            n += 1
        if n > najlepsza:
            najlepsza, gdzie = n, []
        if n and n == najlepsza:
            gdzie.append(k)
    return najlepsza, gdzie


def ciagi():
    g = np.random.default_rng(0)
    out = [np.array([7]), np.array([7, 7]), np.full(12, 3), np.tile([1, 2, 3], 6)]
    return out + [g.integers(0, v, n) for v in (2, 3, 6, 20) for n in (2, 5, 17, 40)]


class Regula(unittest.TestCase):
    def test_z_definicja(self):
        for y in ciagi():
            u, g, dl = R.podpowiedzi(y, "x")
            for r in range(len(y)):
                n, gdzie = wprost(y, r)
                self.assertEqual(dl[r], n)
                np.testing.assert_array_equal(g["P"][r], [sum(y[k] == t for k in gdzie) for t in u])
                for w in R.OKNA:
                    np.testing.assert_array_equal(g[f"K1-{w}"][r], [np.sum(y[max(0, r - w):r] == t) for t in u])
                np.testing.assert_array_equal(R.widziane(y, u)[r], [t in y[:r] for t in u])

    def test_okna(self):
        y = np.random.default_rng(1).integers(0, 9, 1024)
        u, g, _ = R.podpowiedzi(y, "x")
        for r in (0, 1, 63, 64, 65, 256, 257, 1023):
            for w in R.OKNA:
                np.testing.assert_array_equal(g[f"K1-{w}"][r], [np.sum(y[max(0, r - w):r] == t) for t in u])

    def test_losowe(self):
        for y in ciagi():
            m = R.miejsca(y)[1]
            k = R.losowe(m, "a")
            for r in range(len(y)):
                self.assertFalse((k[r] * m[r]).any())
                self.assertFalse(k[r, r:].any())
                self.assertEqual(k[r].sum(), m[r].sum() if m[r].any() and (~m[r, :r]).any() else 0)
        y = np.random.default_rng(2).integers(0, 5, 400)
        m = R.miejsca(y)[1]
        np.testing.assert_array_equal(R.losowe(m, "a"), R.losowe(m, "a"))
        self.assertFalse(np.array_equal(R.losowe(m, "a"), R.losowe(m, "b")))
        # Wybór jest równomierny: iloraz faktycznych i oczekiwanych trafień blisko 1 w obu połowach puli.
        k, dol, ocz = R.losowe(m, "a"), 0, 0
        for r in range(50, 400):
            pula = np.flatnonzero(~m[r, :r])
            pol = pula[:len(pula) // 2]
            dol, ocz = dol + k[r, pol].sum(), ocz + k[r].sum() * len(pol) / len(pula)
        self.assertLess(abs(dol / ocz - 1), 0.05)

    def test_przyszlosc_nie_wplywa(self):
        g = np.random.default_rng(3)
        for _ in range(20):
            y = g.integers(0, 6, 60)
            r = int(g.integers(1, 59))
            z = np.concatenate([y[:r], g.integers(0, 6, 60 - r)])
            (ua, a, da), (ub, b, db) = R.podpowiedzi(y, "x"), R.podpowiedzi(z, "x")
            np.testing.assert_array_equal(da[:r + 1], db[:r + 1])
            for k in a:
                for t in range(6):
                    np.testing.assert_array_equal(*(v[k][:r + 1, w == t].sum(1) for w, v in ((ua, a), (ub, b))))


class Aim(unittest.TestCase):
    def test_te_same_liczby(self):
        import onnx
        from onnx import helper
        import onnxruntime as ort
        repo = os.environ.get("AIM_REPO")
        self.assertTrue(repo, "ustaw AIM_REPO")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            shutil.copy(HERE.parent / "regula.aim", d)
            raw = helper.make_model(helper.make_graph([], "", [], [], []), ir_version=9, opset_imports=[helper.make_opsetid("", 17)]).SerializeToString()
            (d / "dane.aimdata").write_bytes(raw)
            (d / "proba.aim").write_text(f'''opset 17 ir 9 multi
import "regula.aim" as regula
weights "dane.aimdata" sha256 "{sha256(raw).hexdigest()}"

net proba(ids: [i64; "b", "t"]) -> ([f32; "b", "t"], [f32; "b", "t", "t"], [f32; "b", "t", "t"]) {{
    let dl = regula.dlugosc(ids)
    let m = regula.miejsca(ids)
    let g = regula.glosy(ids)
    return (dl, m, g)
}}
''', "utf8", newline="\n")
            p = subprocess.run([sys.executable, "-B", str(Path(repo) / "aim.py"), "build", str(d / "proba.aim")], capture_output=True, text=True,
                               encoding="utf8", stdin=subprocess.DEVNULL)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            opt = ort.SessionOptions()
            opt.intra_op_num_threads = 2
            s = ort.InferenceSession((d / "proba.onnx").read_bytes(), opt, providers=["CPUExecutionProvider"])
            for y in ciagi() + [np.random.default_rng(4).integers(0, 30, 1024)]:
                u, g, dl = R.podpowiedzi(y, "x")
                a_dl, a_m, a_g = (x[0] for x in s.run(None, {"ids": y[None].astype(np.int64)}))
                nr = np.searchsorted(u, y)
                # Wiersz i w AIM mówi o miejscu i + 1.
                np.testing.assert_array_equal(a_dl[:-1], dl[1:])
                np.testing.assert_array_equal(a_m[:-1], R.miejsca(y)[1][1:])
                np.testing.assert_array_equal(a_g[:-1], g["P"][1:][:, nr])


if __name__ == "__main__":
    unittest.main()
