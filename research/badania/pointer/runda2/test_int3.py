"""Sprawdzenie na sztucznym zapisie zrobionym oryginalnym kodem Antigravity. ROUND2: katalog ze skryptami rundy 2."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

import sprawdz_int3 as S

spec = importlib.util.spec_from_file_location("sub4", Path(os.environ["ROUND2"]) / "run_sub4_int3_controls.py")
sub4 = importlib.util.module_from_spec(spec)
sys.modules["sub4"] = sub4
spec.loader.exec_module(sub4)


def zapis(plik, sila, ile=S.ILE, v=60):
    """Model prawie nic nie wie, a teksty powtarzają fragmenty."""
    g = np.random.default_rng(1)
    grupy = []
    for s, n in ile.items():
        dok = []
        for i in range(n):
            y = list(g.integers(1, v, 30))
            while len(y) < 90:
                a = int(g.integers(0, len(y) - 6))
                y += y[a:a + 6]
            y = np.array(y[:90])
            u = np.unique(y)
            dok.append(sub4.extract_doc_stats_from_logits(g.normal(0, 1, (90, v)), y, u, sub4.widziane(y, u), f"{s}-{i}", s, t_only=1.0, t_m1=1.1, mu_m1=0.05,
                                                          freq_prior=np.full(v, 1 / v)))
        grupy.append((s, dok))
    tab = {"okno_K1": 64, "lambda": {}}
    lam = {k: np.full(41, w) for k, w in (("P", sila), ("K1", 0.05), ("K2", 0.05))}
    for nazwa in ("lambda", "lam", "tables", "lambdas"):
        tab[nazwa] = lam
    tab |= {f"lam_{k}": w for k, w in lam.items()}
    sub4.write_int3_replay_gz(Path(plik), grupy, tab, sub4.load_pospolite()[0], 1.1, 0.05)


def raport(rozmowy, kod, gora=50.0, tokeny=60000, zgodny=True):
    odz = {"pointer_only_recovery_pct": 1.0, "pointer_only_recovery_ci95_pct_descriptive": [0.0, gora]}
    return {"dane": {"r1_oasst1_val_sha256_match": zgodny},
            "results": {"oasst1_fresh30_verdict": {"mean_nll": {"FP32_M0": rozmowy}}, "stdlib_fresh40_verdict": {"mean_nll": {"FP32_M0": kod}}},
            "pre_registered_frozen_verdict": {"verdict": "?", "lambda_train_total_tokens": tokeny,
                                              "pointer_only_recovery_oasst1_fresh30": odz, "pointer_only_recovery_stdlib_fresh40": odz}}


class Int3(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.p = Path(t.name) / "r.jsonl.gz"

    def test_werdykty(self):
        zapis(self.p, 0.5)
        meta, dok = S.czytaj(self.p)
        w = S.ocen(meta, dok, raport(1.0, 1.0))
        self.assertEqual(w["werdykt"], "ACCEPT", w)
        self.assertLess(max(w["największe odstępstwa od zapisu (udział, λ, średnia)"]), 2e-3)
        # Ten sam zysk przy ogromnej stracie jest za mały. Wykluczenie zależy tylko od górnego końca.
        w = S.ocen(meta, dok, raport(-100.0, 1.0))
        self.assertEqual((w["werdykt"], w["ACCEPT wykluczony"]), ("REVISE", False))
        self.assertTrue(S.ocen(meta, dok, raport(-100.0, 1.0, gora=9.9))["ACCEPT wykluczony"])
        # Złe dane nigdy nie dają ACCEPT.
        for r in (raport(9.0, 1.0), raport(1.0, 1.0, tokeny=49999), raport(1.0, 1.0, zgodny=False)):
            self.assertEqual(S.ocen(meta, dok, r)["werdykt"], "REVISE")
        dok.pop(next(k for k in dok if k[0] == "oasst1_fresh30"))
        self.assertEqual(S.ocen(meta, dok, raport(1.0, 1.0))["werdykt"], "REVISE")
        # Brak całego zbioru nie może wywrócić programu.
        dok = {k: d for k, d in dok.items() if k[0] != "stdlib_fresh40"}
        self.assertEqual(S.ocen(meta, dok, raport(1.0, 1.0))["werdykt"], "REVISE")

    def test_wykrywa_zmiane(self):
        zapis(self.p, 0.5, {"oasst1_fresh30": 1})
        meta, dok = S.czytaj(self.p)
        (k, d), = dok.items()
        d["t"][50]["y"] = d["t"][50]["y"] % 59 + 1
        with self.assertRaises(ValueError):
            for i in range(51, 90):
                d["t"][i]["y"] = d["t"][50]["y"]
            S.sprawdz_dokument(k[1], d, 64)


if __name__ == "__main__":
    unittest.main()
