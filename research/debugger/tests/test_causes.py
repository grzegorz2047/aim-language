"""Mapa przyczyn: zero bez zmian, wszczepiona głowica na czele, pary, przerwanie i zapis do powtórzenia."""

import json
from pathlib import Path
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netdbg import causes, synthetic
from netdbg.batch import Batch
from netdbg.causes import Causes, again, pad, repeated
from netdbg.model import parse_piece, softmax
from netdbg.runner import Runner
from netdbg.session import Session
from netdbg.trail import Trail

M = synthetic.planted()
C = Causes(M)
IDS = M.encode(synthetic.SENTENCE)
TEXTS = ["sad lis dom las lis", "kot ryba pies las lis most pies", "ser rower list ser"]


def table(r):
    return {x["piece"]: x for x in r["parts"]}


class BatchTest(unittest.TestCase):
    def test_same_as_the_runner(self):
        rows = [M.encode(t) for t in TEXTS]
        batch, runner = Batch(M), Runner(M)
        clean = batch.clean(pad(rows)[0])
        for off in ((), ("L0.H0",), ("L1.MLP",), ("L0.H1", "L1.H0", "L2.MLP")):
            x = batch.run(clean, {parse_piece(p): None for p in off})
            for n, ids in enumerate(rows):   # Dopełnienie krótszych tekstów niczego nie zmienia.
                logits = runner.run(ids, [f"{p}=off" for p in off]).logits.astype(np.float64)
                want = -np.log(softmax(logits))[np.arange(len(ids)), 5]
                got = batch.loss(x, ([n] * len(ids), range(len(ids)), [5] * len(ids)))
                self.assertLess(abs(want - got).max(), 1e-4)

    def test_putting_the_same_output_back_changes_no_bit(self):
        batch = Batch(M)
        clean = batch.clean(np.array([IDS]))
        for name in ("L0.H0", "L0.MLP", "L1.H0"):
            p = parse_piece(name)
            own = clean.mlp[p.layer] if p.kind == "MLP" else clean.z[p.layer][:, p.index]
            self.assertTrue(np.array_equal(batch.run(clean, {p: own}), clean.last))
        with self.assertRaises(ValueError):
            batch.run(clean, {parse_piece("L0.N1"): None})


class MapTest(unittest.TestCase):
    def test_finds_the_planted_heads(self):
        for method in causes.METHODS:
            r = C.run([IDS], method=method)
            self.assertEqual({x["piece"] for x in r["parts"][:2]}, {"L0.H0", "L1.H0"})
            t = table(r)
            self.assertEqual(t["L0.H0"]["mark"], "mały wkład, duży skutek")
            self.assertEqual(r["measured"], len(C.pieces))
        self.assertEqual(table(C.run([IDS], pairs=False))["L2.H3"]["effect"], 0.0)   # Martwa głowica: dokładnie zero.

    def test_effect_and_share_match_other_views(self):
        r, runner = C.run([IDS], pairs=False), Runner(M)
        t = runner.run(IDS)
        word = int(t.logits[-1].argmax())
        p0 = softmax(t.logits[-1].astype(np.float64))[word]
        plain, over = ({x["piece"]: x["value"] for x in Trail(runner, t, word, contrast=c).root["parts"]} for c in (None, "mean"))
        for x in r["parts"]:
            p = softmax(runner.run(IDS, [x["piece"] + "=off"]).logits[-1].astype(np.float64))[word]
            self.assertAlmostEqual(x["effect"], float(np.log(p0 / p)), places=4)
            self.assertAlmostEqual(x["share_plain"], plain[x["piece"]], places=4)
            self.assertAlmostEqual(x["share"], over[x["piece"]], places=4)

    def test_pairs_and_own_set(self):
        r = C.run([IDS], sets=[("L1.H0", "L2.H0")])
        self.assertEqual(len(r["pairs"]), 66)
        t, own = table(r), r["sets"][0]
        self.assertGreater(own["extra"]["effect"], 0.2)   # L2.H0 to wszczepiona powtórka L1.H0.
        self.assertAlmostEqual(own["extra"]["effect"], own["together"]["effect"] - t["L1.H0"]["effect"] - t["L2.H0"]["effect"], places=9)

    def test_fixed_part_moves_the_starting_point(self):
        t = table(C.run([IDS], fixed=("L0.H0",), pairs=False))
        self.assertIsNone(t["L0.H0"]["effect"])
        self.assertEqual(t["L0.H0"]["reason"], "stale wyłączona")
        both = C.run([IDS], sets=[("L0.H0", "L1.H0")], pairs=False)
        want = both["sets"][0]["together"]["effect"] - table(both)["L0.H0"]["effect"]
        self.assertAlmostEqual(t["L1.H0"]["effect"], want, places=5)

    def test_many_texts(self):
        rows = [M.encode(t) for t in TEXTS]
        r = C.run(rows, pairs=False)
        x = table(r)["L1.H0"]
        self.assertEqual((x["n"], len(x["values"])), (3, 3))
        self.assertAlmostEqual(x["effect"], np.mean(x["values"]), places=6)
        self.assertAlmostEqual(x["sd"], np.std(x["values"], ddof=1), places=6)
        alone = table(C.run([rows[1]], pairs=False))["L1.H0"]["effect"]   # Kolejność tekstów jest zachowana.
        self.assertAlmostEqual(x["values"][1], alone, places=4)

    def test_stop_leaves_none_and_not_zero(self):
        count = [0]

        def stopped():
            count[0] += 1
            return count[0] == 4
        r = C.run([IDS], stopped=stopped)
        self.assertTrue(r["stopped"])
        self.assertEqual(r["measured"], 4)
        rest = [x for x in r["parts"] if x["effect"] is None]
        self.assertEqual(len(rest), len(C.pieces) - 4)
        self.assertTrue(all(x["reason"] == "nie zmierzono" and x["n"] == 0 and x["values"] is None for x in rest))
        self.assertEqual(r["pairs"], [])
        json.dumps(r, allow_nan=False)

    def test_stop_in_the_second_block_compares_the_same_texts(self):
        old, causes.BLOCK = causes.BLOCK, 7
        try:
            count = [0]

            def stopped():
                count[0] += 1
                return count[0] == len(C.pieces) + 2
            r = C.run([M.encode(t) for t in TEXTS], stopped=stopped)
        finally:
            causes.BLOCK = old
        self.assertEqual({x["n"] for x in r["parts"]}, {1})
        self.assertEqual({sum(v is not None for v in x["values"]) for x in r["parts"]}, {1})

    def test_saved_map_can_be_repeated(self):
        for kind, rows in (("zdania", [IDS]), ("ciagi", repeated(M, 3, 4))):
            r = json.loads(json.dumps(C.run(rows, kind=kind, method="srednia", sets=[("L1.H0", "L2.H0")], fixed=("L0.H1",)), allow_nan=False))
            new, same = again(C, r)
            self.assertLess(same["largest"], 1e-6)
            self.assertTrue(same["same_code"] and same["same_revision"])
            self.assertEqual(new["fixed"], ["L0.H1"])
            for key in ("texts", "code", "revision", "method", "fixed", "mean"):
                self.assertIn(key, r)

    def test_refusals(self):
        for args in (dict(rows=[]), dict(rows=[IDS], method="x"), dict(rows=[IDS], fixed=("L0.N1",)), dict(rows=[IDS], fixed=("L9.H0",)),
                     dict(rows=[IDS], sets=[("L1.H0",)]), dict(rows=[IDS], sets=[("L1.H0", "L1.H0")]), dict(rows=[IDS[:3]], measure="powtorka"),
                     dict(rows=[IDS], pos=9)):
            with self.assertRaises(ValueError):
                C.run(**args)


class JobTest(unittest.TestCase):
    def test_background_job(self):
        s = Session(synthetic.planted())
        self.assertEqual(s.map_status(), {"state": "idle"})
        s.map_start(texts=[synthetic.SENTENCE], sets=[["L1.H0", "L2.H0"]])
        for _ in range(600):
            r = s.map_status()
            if r["state"] != "running":
                break
            time.sleep(0.05)
        self.assertEqual((r["state"], r["done"], r["total"]), ("done", 82, 82))
        with self.assertRaises(ValueError):
            s.map_start(texts=[" "])
        s.map_start(sequences=64)
        s.map_stop()
        while s.map_status()["state"] == "running":
            time.sleep(0.05)
        self.assertEqual(s.map_status()["state"], "stopped")


if __name__ == "__main__":
    unittest.main()
