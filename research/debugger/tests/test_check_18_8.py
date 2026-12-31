"""Ocena testu 18/8 na sztucznych liczbach o znanym werdykcie. Bez modelu i bez ciągów."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "checks"))
import glowica_18_8 as g


def raw(change=None, n=64):
    """Szkoda jak na ciągach roboczych: A 5,4, B 4,2, C 5,5. Pozostałe głowice nic nie robią. change nadpisuje zestawy."""
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.05, n)
    harm = {}
    for key, heads in g.sets().items():
        inside = set(heads)
        harm[key] = 5.5 if set(g.C) <= inside else 5.4 if set(g.A) <= inside else 4.2 if set(g.B) <= inside else 0.0
    harm |= change or {}
    base = 0.5 + noise
    return {"bez_zmian": base.tolist(), "pierwsza_polowa": (base + 9.5 + rng.normal(0, 0.1, n)).tolist(),
            "zestawy": {k: {m: (base + h + rng.normal(0, 0.02, n)).tolist() for m in g.METHODS} for k, h in harm.items()},
            "logit": {"bez_zmian": [9.0] * n, "zestawy": {k: {m: [9.0 - 2 * h] * n for m in g.METHODS} for k, h in harm.items()}}}


B, C, A = (g.name(x) for x in (g.B, g.C, g.A))
MAIN, SPARE = g.MAIN, g.SPARE


class JudgeTest(unittest.TestCase):
    def judge(self, **change):
        return g.judge(raw(change), draws=500)

    def test_sets(self):
        self.assertEqual((len(g.JOIN), len(g.SWAP)), (15, 16))
        self.assertIn(MAIN, g.JOIN)
        self.assertIn(SPARE, g.SWAP)
        self.assertEqual(len(g.sets()), 3 + 23 + 15 + 15 + 16)

    def test_nothing_there(self):
        r = self.judge()
        self.assertEqual([r[t]["werdykt"] for t in ("T1", "T2", "T3")], ["nie", "nie", "niepotwierdzone"])
        self.assertFalse(r["T1"]["zapas"])

    def test_spare_against_independent(self):
        r = self.judge(**{f"{B}+{MAIN}": 5.0})
        self.assertEqual((r["T1"]["werdykt"], r["T1"]["zapas"]), ("tak", True))
        self.assertAlmostEqual(r["T1"]["udzial"]["wartosc"], 0.8 / 1.3, delta=0.02)
        r = self.judge(**{f"{B}+{MAIN}": 5.0, MAIN: 0.9})
        self.assertEqual((r["T1"]["werdykt"], r["T1"]["zapas"]), ("tak", False))

    def test_another_head_stronger(self):
        r = self.judge(**{f"{B}+{MAIN}": 5.0, f"{B}+L17.H8": 5.1})
        self.assertEqual(r["T1"]["werdykt"], "częściowo albo nierozstrzygnięte")

    def test_partial_and_no_room(self):
        self.assertEqual(self.judge(**{f"{B}+{MAIN}": 4.42})["T1"]["werdykt"], "częściowo albo nierozstrzygnięte")
        self.assertEqual(self.judge(**{C: 4.4, f"{B}+{MAIN}": 5.0})["T1"]["werdykt"], "nierozstrzygnięte")

    def test_rest_and_repetition(self):
        r = self.judge(**{f"{C}+{MAIN}": 7.0, f"{A}+{SPARE}": 6.6})
        self.assertEqual((r["T2"]["werdykt"], r["T3"]["werdykt"]), ("tak", "tak"))
        self.assertAlmostEqual(r["T3"]["E"]["wartosc"], 1.2, delta=0.02)

    def test_t2_without_room_and_t3_beaten(self):
        r = self.judge(**{C: 9.4, f"{A}+{SPARE}": 6.6, f"{A}+L16.H5": 6.8})
        self.assertEqual((r["T2"]["werdykt"], r["T3"]["werdykt"]), ("nierozstrzygnięte", "niepotwierdzone"))

    def test_zero_is_only_a_description(self):
        r = g.judge(raw(), "zero", draws=50)
        self.assertTrue(r["tylko_opis"])
        self.assertFalse(any("werdykt" in r[t] or "zapas" in r[t] for t in ("T1", "T2", "T3")))

    def test_logit_description(self):
        r = self.judge(**{f"{A}+{SPARE}": 6.6})["opis_logit"]
        self.assertAlmostEqual(r["E3"]["wartosc"], 2.4, places=6)
        self.assertAlmostEqual(r["E1"]["wartosc"], 0, places=6)

    def test_incomplete_results_are_refused(self):
        for spoil in (lambda r: r["zestawy"].pop(C), lambda r: r["zestawy"][C]["zero"].pop(), lambda r: r["bez_zmian"].__setitem__(0, None),
                      lambda r: r["zestawy"][f"{B}+L18.H5"]["srednia"].__setitem__(3, float("nan"))):
            r = raw()
            spoil(r)
            with self.assertRaises(ValueError):
                g.judge(r, draws=10)

    def test_nothing_runs_without_frozen_rules(self):
        with self.assertRaises(SystemExit):
            g.frozen({"kod": "nie ma takiej sumy"})


if __name__ == "__main__":
    unittest.main()
