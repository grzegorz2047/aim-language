import types
import unittest

import numpy as np

import decyzja as D
import model as M
import pomiar as X

rng = np.random.default_rng(0)
SHAPES = {"q": (576, 576), "k": (192, 576), "v": (192, 576), "o": (576, 576), "g": (1536, 576), "u": (1536, 576), "dn": (576, 1536)}
FAKE = types.SimpleNamespace(W=[{p: rng.standard_normal(s).astype("f") for p, s in SHAPES.items()}] * M.L)
SAVED = 516096


class Tests(unittest.TestCase):
    def test_squeeze(self):
        w = FAKE.W[0]["dn"].copy()
        w[0, :32] = 0
        for bits in (8, 4, 3, 2):
            for group in (32, None):
                q = M.squeeze(w, bits, group)
                x, y = (a.reshape(len(w), -1, group or 1536) for a in (w, q))
                step = np.abs(x).max(-1, keepdims=True) / (2 ** (bits - 1) - 1)
                self.assertTrue((np.abs(x - y) <= step / 2 + 1e-5).all())
                self.assertLessEqual(max(len(np.unique(row)) for row in y[:3].reshape(-1, y.shape[-1])), 2 ** bits - 1)
                np.testing.assert_allclose(np.abs(y).max(-1), np.abs(x).max(-1), rtol=1e-6)
        self.assertTrue((M.squeeze(w, 4)[0, :32] == 0).all())

    def test_kept_weights(self):
        W, n = M.damaged(FAKE, 3, keep=X.PROTECT["P4"])
        self.assertEqual(n, SAVED)
        for (l, p), rule in X.PROTECT["P4"].items():
            m = M.chosen(SHAPES[p], rule)
            np.testing.assert_array_equal(W[l][p][m], FAKE.W[l][p][m])
            np.testing.assert_array_equal(W[l][p][~m], M.squeeze(FAKE.W[l][p], 3)[~m])
        np.testing.assert_array_equal(W[16]["o"][:, :64], FAKE.W[16]["o"][:, :64])
        np.testing.assert_array_equal(W[17]["k"][64:128], FAKE.W[17]["k"][64:128])
        total = sum(a * b for a, b in SHAPES.values()) * M.L
        T, exact = M.damaged(FAKE, 3, only=X.PROTECT["P4"])
        self.assertEqual(exact, total - SAVED)
        for l in range(M.L):
            for p in SHAPES:
                m = M.chosen(SHAPES[p], X.PROTECT["P4"].get((l, p)))
                np.testing.assert_array_equal(T[l][p][~m], FAKE.W[l][p][~m])
                if m.any():
                    np.testing.assert_array_equal(T[l][p][m], M.squeeze(FAKE.W[l][p], 3)[m])
        self.assertEqual(M.damaged(FAKE, 3)[1], 0)
        self.assertEqual([M.damaged(FAKE, 8, keep=X.PROTECT[k])[1] for k in ("U18", "U24", "UW", "MW")],
                         [2654208, 7962624, 26542080, 79626240])

    def test_controls(self):
        every = X.matched()
        self.assertEqual((len(every), len(set(every))), (216, 216))
        used = {(l, h // 3) for l, h in M.CIRCUIT}
        for c in every:
            self.assertFalse(used & {(l, h // 3) for l, h in c})
        got = X.controls()
        self.assertEqual((len(set(got)), got), (20, X.controls()))
        for c in got[:3]:
            self.assertEqual(M.damaged(FAKE, 8, keep=M.keep_heads(c))[1], SAVED)

    def test_level(self):
        base = np.array([[12.0, 2.0, 1]] * 4)
        part = lambda x: np.array([[12.0, 12 - 10 * x, 0]] * 4)
        data = {"dokladny": base, "b8": part(1), "b4": part(.75), "b3": part(.4), "b2": part(0)}
        self.assertEqual(D.level(data), ("b3", "b"))
        data["b4"] = data["b3"] = part(.9)
        self.assertEqual(D.level(data), (None, "w"))
        data.update({"w" + b: part(x) for b, x in zip(D.LADDER, (1, .79, .1, 0))})
        self.assertEqual(D.level(data), ("w4", "w"))
        data["w4"] = part(.81)
        self.assertEqual(D.level(data), (None, None))

    def test_rescue(self):
        base, bad = np.array([[12.0, 2.0, 1]] * 9), np.array([[11.0, 7.0, 0]] * 9)
        self.assertAlmostEqual(D.rescue(base, bad, bad)[0], 0)
        self.assertAlmostEqual(D.rescue(base, bad, base)[0], 1)
        r, ci = D.rescue(base, bad, np.array([[11.0, 4.0, 0]] * 9))
        self.assertAlmostEqual(r, .5)
        self.assertAlmostEqual(ci[0], .5)
        # Gorsza pierwsza połowa daje najwyżej powrót do poziomu modelu bez zmian.
        self.assertAlmostEqual(D.rescue(base, bad, np.array([[14.0, 7.0, 0]] * 9))[0], 1 / 6)
        worse = np.array([[13.0, 7.0, 0]] * 9)
        self.assertAlmostEqual(D.rescue(base, worse, np.array([[15.0, 7.0, 0]] * 9))[0], 0)
        self.assertLess(D.rescue(base, bad, np.array([[14.0, 8.5, 0]] * 9))[1][1], 0)

    def test_decisions(self):
        self.assertEqual(D.stage1([.11, .3], [0, .1]), "etap 2")
        self.assertIn("szersza", D.stage1([.10, .19], [.2, .5]))
        self.assertIn("nie pomaga", D.stage1([0, .19], [0, .19]))
        for p4, u24 in (([0, .1], [.1, .2]), ([.09, .45], [.2, .3]), ([.09, .2], [.05, .19])):
            self.assertIn("nierozstrzygnięte", D.stage1(p4, u24))
        self.assertIn("częściowo", D.stage2(.5, .4, [.2, .6], [.39]))
        self.assertIn("ratuje", D.stage2(.5, .6, [.5, .7], [.39]))
        self.assertIn("nie wykazano", D.stage2(.5, .6, [.5, .7], [.1, .6]))
        self.assertEqual(D.stage2(.5, .4, [.19, .6], [.39]), "nierozstrzygnięte")
        self.assertEqual(D.stage2(.5, .35, [.19, .5], [0, .36]), "nierozstrzygnięte")
        self.assertEqual(D.stage2(.5, .1, [.05, .19], [.09]), "efekt swoisty, ale za mały")
        self.assertEqual(D.stage2(.5, .1, [.05, .19], [.1]), "nie działa")
        self.assertEqual(D.stage2(.5, -.05, [-.09, -.01], [-.06]), "nie działa")
        self.assertIn("nieważne", D.stage2(.81, .4, [.2, .6], [.1]))


if __name__ == "__main__":
    unittest.main()
