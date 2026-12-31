"""Dodatkowy opis do testu 17/4 i 17/5: rachunek na liczbach o znanej odpowiedzi."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from checks import glowice_17 as g
from checks import glowice_17_opis as d

n = 40
CLEAN = {"powtorka": 1.0, "bez_powtorki": 9.0}
HARM = {"L16.H0": 2.0, "L17.H3": 1.0, "L18.H6": 0.5, "L18.H7": 0.5, "L17.H4": 0.8, "L17.H5": 0.4}


def raw(rng):
    """Błąd rośnie na powtórce o sumę szkód. Bez A wkład H jest cztery razy mniejszy. Bliźniak reaguje dziesięć razy słabiej."""
    def harm(name):
        parts = name.split("+")
        weak = 0.25 if {"L16.H0", "L17.H3"} <= set(parts) else 1
        return sum(HARM.get(p, 0.1) * (weak if p in ("L17.H4", "L17.H5") else 1) for p in parts)
    late = {f"L{l}.H{h}": [0.0] * n for l in range(g.LATE, g.LAYERS) for h in range(g.HEADS)}
    out = {}
    for kind in g.KINDS:
        k, base = 1 if kind == "powtorka" else 0.1, CLEAN[kind] + rng.normal(0, 0.1, n)
        out[kind] = {"bez_zmian": {"blad": base.tolist(), "margines": (12 - base).tolist(), "pozne": late}}
        for m in (*g.METHODS, *([g.ZERO] if k == 1 else [])):
            sets, sums = g.expected(kind, m)
            out[kind][m] = {"blad": {s: (base + k * harm(s)).tolist() for s in sorted(sets)},
                            "margines": {s: (12 - base - 2 * k * harm(s)).tolist() for s in sorted(sets)},
                            "suma": {s: (base + k * harm(s) - 0.3).tolist() for s in sorted(sums)}, "pozne": late}
    return out


class DescribeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = raw(np.random.default_rng(1))
        cls.out = d.describe(cls.raw, draws=500)

    def near(self, got, want):
        self.assertAlmostEqual(got["wartosc"], want, places=9)
        self.assertLessEqual(got["przedzial"][0] - 1e-9, want)
        self.assertGreaterEqual(got["przedzial"][1] + 1e-9, want)

    def test_gain(self):
        clean = np.mean(self.raw["bez_powtorki"]["bez_zmian"]["blad"]) - np.mean(self.raw["powtorka"]["bez_zmian"]["blad"])
        x = self.out["zysk_z_powtorki"]["dawca"]
        self.near(x["siec_bez_zmian"]["blad"], clean)
        self.near(x["siec_bez_zmian"]["margines"], clean)
        self.near(x["bez_B"]["blad"], clean - 0.9 * 2)
        self.near(x["bez_A_i_B"]["margines"], clean - 2 * 0.9 * 4)

    def test_contribution(self):
        clean = self.out["zysk_z_powtorki"]["srednia"]["siec_bez_zmian"]["blad"]["wartosc"]
        for measure, k in (("blad", 1), ("margines", 2)):
            x = self.out["zestawy"]["L17.H4"]["srednia"][measure]
            now, later, whole, left = 0.72 * k, 0.18 * k, clean - 1.8 * k, clean - 3.6 * k
            self.near(x["niesie_z_A"], now)
            self.near(x["niesie_bez_A"], later)
            self.near(x["zostaje_bez_A_i_B_minus_wklad_H"], left - now)
            self.near(x["czesc_kopiowania"]["z_A"], now / whole)
            self.near(x["czesc_kopiowania"]["bez_A"], later / left)
            self.near(x["czesc_kopiowania"]["roznica"], later / left - now / whole)
            self.assertEqual(x["ciagi_w_ktorych_H_pomaga"], {"z_A": 1.0, "bez_A": 1.0})

    def test_advantage_and_places(self):
        x = self.out["zestawy"]["L17.H4"]["dawca"]["przewaga_na_samych_powtorkach"]
        self.assertEqual(set(x["V"]), {f"L17.H{h}" for h in (0, 1, 2, 6, 7, 8)})
        self.near(x["U"]["L17.H0"], 0.7)
        self.near(x["V"]["L17.H0"], 1.4)
        self.near(x["S"]["L17.H0"], 0)
        self.assertEqual(len(self.out["zestawy"]["L17.H4+L17.H5"]["dawca"]["przewaga_na_samych_powtorkach"]["U"]), 15)
        self.near(self.out["mianowniki"]["zero"]["U"], 2)
        self.near(self.out["mianowniki"]["srednia"]["V"], 4)

    def test_zero(self):
        z = self.out["zero"]
        self.near(z["L17.H4"]["dV"], (1.6 - 0.4) / 4)
        self.near(z["L17.H4"]["dS"], 0)
        self.near(z["L17.H5"]["samo_H_blad"], 0.4)
        self.near(z["para_minus_pojedyncza_margines"]["L17.H4"], 0.8)
        self.near(z["S_dla_A_zamiast_H"], 0.3)


if __name__ == "__main__":
    unittest.main()
