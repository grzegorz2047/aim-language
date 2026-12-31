from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnxruntime as ort

if __package__:
    from . import export_shadow as e
else:
    import export_shadow as e

from aim_lang.frames.program import FrameProgram


class DecisionExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(dir=e.shadow.HERE)
        cls.addClassCleanup(temp.cleanup)
        cls.out = Path(temp.name)/"result"
        cls.report = e.export(cls.out)

    def test_artifacts_match_direct_policy_and_hidden_exception(self):
        old, new = e.shadow.forecasts()
        log, expected = e.shadow.observe(old, new, e.shadow.special, monotone=False, budget=26)
        changed = {x for x in e.ORDERS if expected[x] != old[x]}
        self.assertEqual(len(log), 26)
        self.assertEqual(len(changed), 25)
        self.assertNotIn(e.shadow.EXCEPTION, changed)
        self.assertEqual(self.report["retained"], 317)
        self.assertEqual(self.report["errors"], 41)
        for suffix in (".onnx", ".safetensors"):
            raw = (self.out/("deadline"+suffix)).read_bytes()
            p = FrameProgram(raw, suffix)
            e._check([p], [(*x, 15) for x in e.ORDERS], [expected[x] for x in e.ORDERS])

    def test_onnx_runs_alone_and_another_limit_keeps_n0(self):
        raw = (self.out/"deadline.onnx").read_bytes()
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])
        rows = np.array([[0, 4, 2, 15], [0, 4, 3, 15], [0, 4, 2, 14],
                         [0, 4, 2, 16], [7, 4, 2, 15], [0, 0, 0, 15]], np.uint8)
        out, length, status = session.run(None, {"input": rows})
        self.assertEqual(out[:4, 0].tolist(), [0, 1, 1, 1])
        self.assertEqual(length.tolist(), [1, 1, 1, 1, 0, 0])
        self.assertFalse(status.any())

    def test_remove_all_but_one_observation_no_transfer_to_neighbours(self):
        old, new = e.shadow.forecasts()
        for single in ((0, 4, 2), None):
            def measure(x):
                return e.shadow.special(x) if x == single else None

            _, pair, simulated, _ = e.assemble(old, new, measure)
            permitted = {single} if single else set()
            self.assertEqual({x for x in e.ORDERS if simulated[x] != old[x]}, permitted)
            for program in e.models(pair):
                rows = np.array([(*x, 15) for x in e.ORDERS], np.uint8)
                out, length, status = program.run(rows)
                self.assertTrue((length == 1).all() and not status.any())
                self.assertEqual({x for x, y in zip(e.ORDERS, out) if old[x] != bool(y[0])}, permitted)

    def test_all_255_other_deadlines_keep_the_base_rule(self):
        pair = tuple((self.out/("deadline"+suffix)).read_bytes() for suffix in (".safetensors", ".onnx"))
        programs = e.models(pair)
        for start in range(0, 256, 8):
            batch = [(*x, t) for t in range(start, start+8) if t != 15 for x in e.ORDERS]
            e._check(programs, batch, [2*(a+b+c) <= t for a, b, c, t in batch])

    def test_recompilable_source_and_no_overwrite(self):
        path = self.out/"deadline.aim"
        source = path.read_text(encoding="utf-8")
        pair = e.compile_pair(source)
        self.assertEqual(pair[0], (self.out/"deadline.safetensors").read_bytes())
        self.assertEqual(pair[1], (self.out/"deadline.onnx").read_bytes())
        with self.assertRaises(FileExistsError):
            e.export(self.out)
        self.assertEqual(path.read_text(encoding="utf-8"), source)

    def test_wrong_base_or_direction_rejected(self):
        old, new = e.shadow.forecasts()
        old[0, 4, 2] = False
        with self.assertRaises(ValueError):
            e.assemble(old, new, e.shadow.special)
        old[0, 4, 2] = True
        new[6, 6, 6] = True
        with self.assertRaises(ValueError):
            e.assemble(old, new, e.shadow.special)


if __name__ == "__main__":
    unittest.main()
