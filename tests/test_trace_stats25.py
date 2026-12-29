"""Metadata-only tests of expert reuse and isolated adjacent-pair bounds."""

from itertools import combinations
import json
import unittest

from tools.qwen4.trace_stats import trace_stats


def triplet(layer, ids, sizes=(2, 7, 5)):
    return [(f"blk.{layer}.ffn_{role}_exps.weight", list(ids), size)
            for role, size in zip(("gate", "up", "down"), sizes, strict=True)]


class TraceStats(unittest.TestCase):
    def test_history_includes_returns_after_gaps_and_keeps_layers_separate(self):
        routes = [
            triplet(2, [1, 2]) + triplet(9, [3], (1, 1, 1)),
            triplet(9, [1], (1, 1, 1)) + triplet(2, [2, 3])[::-1],
            triplet(2, [3, 1, 2]) + triplet(9, [3], (1, 1, 1)),
        ]
        report = trace_stats(json.loads(json.dumps(routes)), memory_bytes=100)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(report["memory_bytes"], 100)
        self.assertIn("isolated pair", report["scope"])
        summary = report["summary"]
        self.assertEqual((summary["ids"], summary["repeated_ids"]), (10, 5))
        self.assertEqual((summary["projections"], summary["repeated_projections"]), (30, 15))
        self.assertEqual(summary["repeat_fraction"], .5)
        self.assertEqual((summary["bytes"], summary["repeated_bytes"]), (107, 59))
        self.assertAlmostEqual(summary["repeated_byte_fraction"], 59 / 107)
        self.assertEqual([(s["step"], s["ids"], s["repeated_ids"]) for s in report["steps"]],
                         [(0, 3, 0), (1, 3, 1), (2, 4, 4)])
        self.assertEqual([(s["layer"], s["repeat_fraction"]) for s in report["layers"]],
                         [(2, 4 / 7), (9, 1 / 3)])
        self.assertEqual([(p["from_step"], p["to_step"], p["max_hits"], p["repeated_bytes"])
                          for p in report["adjacent"]], [(0, 1, 3, 14), (1, 2, 6, 28)])
        self.assertEqual(report["adjacent"][1]["repeat_fraction"], .5)

    def test_always_selected_respects_layer_and_gaps(self):
        steps = [triplet(5, [3, 6, 8]) + triplet(7, [3, 4], (1, 2, 3)),
                 triplet(7, [4], (1, 2, 3)) + triplet(5, [6, 3]),
                 triplet(5, [8, 6, 3]) + triplet(7, [3, 4], (1, 2, 3))]
        info = trace_stats(steps)["layers"]
        self.assertEqual([(l["layer"], l["always_selected"], l["always_selected_bytes"])
                          for l in info], [(5, [3, 6], 28), (7, [4], 6)])

    def test_pair_bound_matches_every_fitting_subset_with_ties(self):
        steps = [triplet(5, [3, 6]) + triplet(7, [3], (1, 2, 3)),
                 triplet(5, [6, 3]) + triplet(7, [3, 7], (1, 2, 3))]
        candidates = [2, 7, 5] * 2 + [1, 2, 3]
        choices = [(k, -sum(items)) for k in range(len(candidates) + 1)
                   for items in combinations(candidates, k)]
        for budget in range(sum(candidates) + 2):
            with self.subTest(budget=budget):
                hits, negative_cost = max((k, c) for k, c in choices if -c <= budget)
                pair, = trace_stats(steps, budget)["adjacent"]
                self.assertEqual(pair["max_hits"], hits)
                self.assertEqual(pair["min_bytes_for_max_hits"], -negative_cost)
                self.assertEqual(pair["repeated_ids"], 3)
                self.assertEqual(pair["repeated_projections"], len(candidates))
                self.assertEqual(pair["repeated_bytes"], sum(candidates))
                self.assertEqual(pair["repeat_fraction"], .75)

    def test_nonadjacent_reuse_is_outside_pair_bound(self):
        report = trace_stats([triplet(0, [i]) for i in (0, 1, 0)], 14)
        self.assertEqual(report["summary"]["repeated_projections"], 3)
        self.assertEqual([p["max_hits"] for p in report["adjacent"]], [0, 0])
        self.assertEqual([p["min_bytes_for_max_hits"] for p in report["adjacent"]], [0, 0])

    def test_invalid_budget_and_incomplete_steps(self):
        route = triplet(0, [0])
        for budget in (-1, 1.0, False, None, "1"):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                trace_stats([route, route], budget)
        for routes in ([], [route], None, iter([route, route]), [route, []],
                       [route, route[:-1]], [route, route + route],
                       [route, route + triplet(1, [0])], [route, triplet(1, [0])],
                       [route, triplet(0, [1], (7, 2, 5))]):
            with self.subTest(routes=routes), self.assertRaises(ValueError):
                trace_stats(routes)

    def test_invalid_tensors_ids_and_strides(self):
        route = triplet(0, [1, 2])
        name, ids, size = route[0]
        bad = [None, (), "abc", (name, ids), (name, ids, size, 1), route[1],
               triplet(1, ids)[0], (name, ids[::-1], size)]
        bad.extend((n, ids, size) for n in (False, None, "other", name + ".extra"))
        bad.extend((name, i, size) for i in ([], [1, 1], [-1], [True, 2], [1., 2],
                                            [[1]], "12", {1, 2}, None))
        bad.extend((name, ids, n) for n in (-1, 0, True, 2., "2", None))
        for row in bad:
            with self.subTest(row=row), self.assertRaises(ValueError):
                trace_stats([route, [row] + route[1:]])
