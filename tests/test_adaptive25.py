"""Causal layer budgets, retention across gaps and verified reads without a model."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools.qwen4.moe import ExpertStream, projection
from tests.test_moe25 import STRIDES, payload, triplet
from tools.qwen4 import record


EXPERT = sum(STRIDES)


class Adaptive(unittest.TestCase):
    def replay(self, route, budget, *, workers=1, policy="adaptive"):
        # A third layer is present in the metadata but never called.
        tensors = triplet(0) | triplet(1) | triplet(2)
        reads, snapshots = [], []

        def source(offset, size):
            reads.append((offset, size))
            return payload(offset, size)

        with ExpertStream(tensors, mode="direct", read_range=source, workers=workers,
                          memory_bytes=budget, memory_policy=policy) as stream:
            for block, ids in route:
                # The order in which the caller requests roles need not be gate/up/down.
                for t in reversed(triplet(block).values()):
                    data = stream.load(t.name, ids, t.size // t.shape[-1])
                    self.assertEqual(list(data), list(dict.fromkeys(ids)))
                    for i, raw in data.items():
                        self.assertEqual(raw, payload(*projection(t, i)))
                    self.assertLessEqual(stream.stats()["peak_bytes"], budget)
                self.assertFalse(stream.pending)
                snapshots.append(stream.stats())
        self.assertEqual(stream.stats()["current_bytes"], 0)
        stats = snapshots[-1]
        self.assertEqual(stats["memory_policy"], policy)
        self.assertEqual(stats["read_bytes"], sum(n for _, n in reads))
        self.assertEqual(stats["misses"], len(reads))
        self.assertEqual(stats["hits"] + stats["misses"], sum(3 * len(set(ids)) for _, ids in route))
        return snapshots, reads

    def test_return_after_gap_uses_space_left_by_current_ranking(self):
        route = [(b, [i]) for i in (0, 1, 0) for b in (0, 1)]
        for policy, hits in (("adaptive", 6), ("layers", 0)):
            with self.subTest(policy=policy):
                stats, _ = self.replay(route, 4 * EXPERT, policy=policy)
                self.assertEqual(stats[-1]["hits"], hits)
                self.assertEqual(stats[-1]["current_bytes"], (4 if hits else 2) * EXPERT)

    def test_new_active_layer_reclaims_space_and_preserves_pending_hits(self):
        route = [(0, [0, 1]), (1, [2]), (0, [1, 0]), (1, [2]), (0, [1])]
        for workers in (1, 4):
            with self.subTest(workers=workers):
                stats, reads = self.replay(route, 2 * EXPERT, workers=workers)
                self.assertEqual([s["hits"] for s in stats], [0, 0, 3, 6, 9])
                self.assertEqual([s["current_bytes"] for s in stats], [2 * EXPERT] * len(route))
                self.assertEqual(stats[1]["evictions"], 3)
                expected = [projection(t, i) for t in triplet(0).values() for i in (0, 1, 1)]
                expected += [projection(t, 2) for t in triplet(1).values()]
                self.assertCountEqual(reads, expected)

    def test_recent_use_determines_which_older_expert_survives(self):
        route = [(0, [i]) for i in (0, 1, 0, 2, 0, 1)]
        stats, _ = self.replay(route, 2 * EXPERT)
        self.assertEqual([s["hits"] for s in stats], [0, 0, 3, 3, 6, 6])

    def test_subprojection_and_partial_expert_budgets(self):
        route = [(0, ids) for ids in ([1, 1, 0], [0, 1], [1, 0])]
        for budget, count in ((0, 0), (STRIDES[0] - 1, 0), (STRIDES[0], 1),
                              (sum(STRIDES[:2]), 2)):
            with self.subTest(budget=budget):
                stats, _ = self.replay(route, budget)
                self.assertEqual(stats[-1]["hits"], 2 * count)
                self.assertEqual(stats[-1]["current_bytes"], sum(STRIDES[:count]))

    def test_eviction_does_not_forget_original_digest(self):
        tensors = triplet(0)
        gate = next(iter(tensors.values()))
        seen = set()

        def source(offset, size):
            if offset == gate.offset and offset in seen:
                return b"!" * size
            seen.add(offset)
            return payload(offset, size)

        with ExpertStream(tensors, mode="direct", read_range=source, memory_bytes=EXPERT,
                          memory_policy="adaptive", workers=1) as stream:
            for i in (0, 1):
                for name, stride in zip(tensors, STRIDES):
                    stream.load(name, [i], stride)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                stream.load(gate.name, [0], STRIDES[0])
            self.assertFalse(stream.pending)
            self.assertLessEqual(stream.stats()["peak_bytes"], EXPERT)

    def test_record_policy_is_opt_in_and_reports_process_peak(self):
        metrics = dict(peak_rss_bytes=321, peak_commit_bytes=456)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for policy in ("layers", "adaptive"):
                output = root / (policy + ".json")
                argv = ["record", str(root / "source"), "--cache", str(root / "cache"),
                        "--output", str(output), "--steps", "2"]
                if policy == "adaptive":
                    argv += ["--policy", policy]
                with (patch.object(sys, "argv", argv), patch.object(record, "RouteStore") as store,
                      patch.object(record, "collect") as collect, patch.object(record, "trace_stats", return_value={}),
                      patch("tools.qwen4.bench_experts.peak_memory", return_value=metrics),
                      patch("builtins.print")):
                    store.return_value.snapshot.return_value = dict(requests=0, download_bytes=0)
                    collect.return_value = dict(tokens=[0, 1], routes=[[], []], stream={"hits": 0})
                    record.main()
                self.assertEqual(collect.call_args.kwargs["policy"], policy)
                self.assertEqual(json.loads(output.read_bytes())["process"], metrics)
