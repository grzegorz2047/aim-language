"""Model proposals must be reproducible, optional and checked outside the model."""
from itertools import product
from pathlib import Path
import tempfile
import unittest

from examples.roadmap13 import paczki as p


class Packing(unittest.TestCase):
    def test_graph_contains_the_update(self):
        base = p.Program.build(p.BASE)
        self.assertEqual(base.evaluate([(0, 3, 0, 0, 0), (0, 3, 0, 9, 1)]),
                         [[6, 2, 2, 2], [6, 2, 3, 2]])
        self.assertEqual(base.predict([(0, 3, 0)]), [6])
        self.assertEqual(base.propose(p.EVENTS[1]).predict([(0, 3, 0)]), [9])
        self.assertEqual(base.weights, p.BASE)

    def test_one_step_and_range_for_every_batch(self):
        for weights in (p.BASE, (1, 9, 4), (5, 5, 5), (9, 1, 9)):
            model = p.Program.build(weights)
            data = []
            for items in product(range(7), repeat=3):
                n = sum(items)
                if n:
                    estimate = sum(x*w for x, w in zip(items, weights))
                    for time in {n, 9*n, estimate, min(9*n, estimate+n//2), max(n, estimate-n//2)}:
                        data.append((*items, time, 1))
            for (*counts, actual, _), (pred, *update) in zip(data, model.evaluate(data), strict=True):
                expected = sum(x*w for x, w in zip(counts, weights))
                self.assertEqual(pred, expected)
                d = actual - pred
                step = 0 if abs(d)*2 <= sum(counts) else (1 if d > 0 else -1)
                self.assertEqual(update, [max(1, min(9, w + (step if x else 0)))
                                          for w, x in zip(weights, counts)])

    def test_lower_error_on_every_case_can_still_break_a_deadline(self):
        old = p.Program.build((2, 4, 5))
        candidate = old.propose((0, 1, 1, 7))
        decision = p.check_candidate(old, candidate)
        self.assertEqual((decision["error_before"], decision["error_after"]), (157, 27))
        self.assertEqual(decision["regressions"], 0)
        self.assertEqual(decision["new_false_promises"], [(1, 3, 1), (2, 1, 2)])
        self.assertFalse(decision["applied"])

    def test_invalid_is_not_a_lesson(self):
        model = p.Program.build(p.BASE)
        for port in model.models:
            import numpy as np
            _, length, status = port.run(np.array([[1, 1, 1, 0, 1]], dtype=np.uint8))
            self.assertEqual((length.item(), status.item()), (0, 0))
        for row in [(1, 1, 1, 0, 1), (1, 1, 1, 20, 0), (0, 0, 0, 0, 0), (7, 0, 1, 0, 0),
                    (2, 1, 0, 2, 1), (2, 0, 0, 19, 1), (2, 0, 0, 3, 2),
                    (256, 1, 1, 0, 0), (True, 1, 2, 0, 0), (1, 2, 3)]:
            with self.assertRaises(ValueError):
                model.evaluate([row])
        for bad in ((0, 1, 1), (1, 2, 10), (2, "3", 4), (2, 2)):
            with self.assertRaises(ValueError):
                p.source(bad)

    def test_reject_better_average_with_regressions_and_rebuild(self):
        versions, history = p.replay()
        self.assertLess(history[0]["error_after"], history[0]["error_before"])
        self.assertEqual(history[0]["regressions"], 6)
        self.assertEqual([r["applied"] for r in history], [False, True, True, True])
        self.assertEqual([v.weights for v in versions], [p.BASE, (2, 3, 2), (2, 3, 3), (2, 3, 4)])
        shorter, _ = p.replay(omit=(4,))
        self.assertEqual(shorter[-1].pair, versions[-2].pair)
        without_first, _ = p.replay(omit=(2,))
        self.assertEqual(without_first[-1].weights, (2, 2, 4))
        self.assertEqual(without_first[-1].pair, p.Program.build((2, 2, 4)).pair)

    def test_disjoint_panels_export_and_simple_competitor(self):
        self.assertEqual(len(set(p.CONTROL) | p.TRAIN | set(p.TEST)), 342)
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)/"demo"
            data = p.report(folder)
            self.assertEqual([data[k] for k in ("training", "control", "test")], [4, 60, 278])
            result = data["test_results"]
            self.assertEqual([result[f"N{i}"]["mean_abs_minutes"] for i in range(4)],
                             [10.712, 7.356, 4.018, 0.680])
            self.assertEqual(result["N3"], result["simple"])
            self.assertEqual(len(list(folder.iterdir())), 13)
            for i, version in enumerate(p.replay()[0]):
                self.assertEqual((folder/f"N{i}.aim").read_text("utf8"), version.code)
                for ext, raw in zip(("safetensors", "onnx"), version.pair):
                    self.assertEqual((folder/f"N{i}.{ext}").read_bytes(), raw)
            with self.assertRaises(FileExistsError):
                p.report(folder)

    def test_all_decisions_include_cases_at_the_boundary(self):
        versions, _ = p.replay()
        delta = p.compare(versions[0], versions[-1])
        self.assertEqual((delta["domain"], delta["changed_times"], delta["changed_decisions"]),
                         (342, 336, 64))
        changed = {x["order"] for x in delta["changes"]}
        self.assertEqual(changed, {(a, b, c) for a, b, c in product(range(7), repeat=3)
                                   if 2*(a+b+c) <= 15 < 2*a + 3*b + 4*c})
        self.assertEqual(delta["still_late"], [(1, 3, 1), (2, 1, 2), (4, 1, 1)])

    def test_browser_example_is_real_source(self):
        guide = (Path(__file__).resolve().parents[1]/"docs/paczki-13.md").read_text("utf8")
        self.assertIn(p.source(p.BASE), guide)
