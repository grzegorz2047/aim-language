"""Plan dwóch stanowisk. Weryfikuj wyniki oddzielnie od optymalizatora AIM."""

from itertools import product
import json
from pathlib import Path
from random import Random
import tempfile
import unittest

import numpy as np
import onnx
import onnxruntime as rt
from safetensors import safe_open
from safetensors.numpy import load

from examples.roadmap import balance
from aim_lang.planning.graph import (DEADLINE, EXACT, INFEASIBLE, LEARNED, LPT, MAX_JOBS, NONE,
                           OPTIMAL, PROPOSER, REPAIR, SLOTS, UNKNOWN, build_plan,
                           build_verifier, run_plan, verify_masks)


def record(jobs, deadline=65535):
    return np.array([len(jobs), *jobs, *([0] * (MAX_JOBS - len(jobs))),
                     deadline % 256, deadline // 256], np.uint8)


def session(graph, profile=None):
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    if profile:
        opts.enable_profiling = True
        opts.profile_file_prefix = str(profile)
        opts.graph_optimization_level = rt.GraphOptimizationLevel.ORT_DISABLE_ALL
    return rt.InferenceSession(graph, opts, providers=["CPUExecutionProvider"])


def proposal():
    return {PROPOSER: np.random.default_rng(42).integers(0, 256, (8, 24)).astype(np.float32)}


class PlannerGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.variants = {}
        for mode, proposed in (("fast", False), ("exact", False), ("reference", False),
                               ("fast", True), ("exact", True)):
            safe, graph = build_plan(mode=mode, proposal=proposal() if proposed else None)
            cls.variants[mode, proposed] = load(safe), session(graph)

    def both(self, raw, mode="exact", proposed=False):
        tensors, model = self.variants[mode, proposed]
        result = run_plan(tensors, raw)
        output = model.run(["output", "path", "status"], {"input": raw})
        for x, y, shape in zip(result, output, ((5,), (), ()), strict=True):
            self.assertEqual((x.shape, y.shape), (shape, shape))
            self.assertEqual((x.dtype, y.dtype), (np.int64, np.int64))
            self.assertTrue(np.array_equal(x, y), (raw, result, output))
        return result

    # 4.1. Długość, dopełnienie, aktywne czasy oraz termin.
    def test_bad_records_are_errors_and_never_schedule(self):
        for index, value in ((0, 25), (0, 255), (1, 0), (12, 0), (13, 1), (24, 255)):
            raw = record([3] * 12, 0)
            raw[index] = value
            for key in self.variants:
                out, path, status = self.both(raw, *key)
                self.assertEqual((out.tolist(), path, status), ([0] * 5, NONE, 1))
        tensors = self.variants["reference", False][0]
        for bad in (bytes(26), bytes(28), np.zeros(27, np.int8), np.zeros((1, 27), np.uint8)):
            with self.assertRaisesRegex(ValueError, "uint8"):
                run_plan(tensors, bad)

    # 4.2. Sprawdź najdłuższe czasy, niskie i wysokie bajty terminu, remisy oraz NWD.
    def test_bound_and_wide_integer_outputs(self):
        for key in self.variants:
            for jobs, target in (([], 0), ([255], 255), ([255] * 24, 3060),
                                 ([3, 3, 3], 6), ([250, 1, 1], 250), ([128] * 4, 256)):
                out, path, status = self.both(record(jobs, target), *key)
                self.assertEqual((out[0], out[4], status), (OPTIMAL, target, 0))
                self.assertEqual(balance.loads(jobs, int(out[1])), tuple(out[2:4]))
                if target:
                    out, path, status = self.both(record(jobs, target - 1), *key)
                    self.assertEqual((out.tolist(), path, status),
                                     ([INFEASIBLE, 0, 0, 0, 0], DEADLINE, 0))
        out, path, _ = self.both(record([3] * 4))
        self.assertEqual((path, out[1]), (LPT, 5))

    # 4.3. Budżet logiczny i ponowne użycie jednej sesji bez przenoszenia danych.
    def test_fixed_workspace_and_fresh_runs(self):
        self.assertEqual(SLOTS, 3061)
        for mode in ("exact", "reference"):
            for bad in (3060, -1, 3061.0, False):
                with self.assertRaisesRegex(ValueError, "3061"):
                    build_plan(mode=mode, budget=bad)
        self.assertNotIn("plan.slots", load(build_plan(mode="fast", budget=0)[0]))
        tensors = self.variants["reference", False][0]
        self.assertEqual(tensors["plan.slots"].size, SLOTS)
        for jobs in ([255] * 24, [], [2, 1], [1, 1] * 12, [], [3, 3, 4], [255] * 24):
            out, path, _ = self.both(record(jobs), "reference")
            self.assertEqual((path, out[1]), (EXACT, balance.exact(jobs)))
            self.assertEqual(run_plan(tensors, record(jobs).tobytes())[0].tolist(), out.tolist())

    # 4.4. Pełny przegląd podzbiorów, niezależny od programowania dynamicznego.
    def test_exact_cost_against_full_enumeration(self):
        rng = Random(91)
        cases = [jobs for n in range(5) for jobs in product((1, 2, 5), repeat=n)]
        cases.extend([rng.randint(1, 255) for _ in range(n)] for n in range(5, 13))
        for jobs in cases:
            total = sum(jobs)
            subsets = (sum(t for t, bit in zip(jobs, bits) if bit)
                       for bits in product((0, 1), repeat=len(jobs)))
            target = min(max(a, total - a) for a in subsets)
            for mode in ("exact", "reference"):
                out, _, status = self.both(record(jobs), mode)
                self.assertEqual((out[0], out[4], status), (OPTIMAL, target, 0), jobs)
                self.assertEqual(balance.loads(jobs, int(out[1])), tuple(out[2:4]))

    # 4.6. Suma i koszt pochodzą z rekordu, podpowiedź nie ma portu na rzekomy czas.
    def test_independent_verifier_rejects_bad_masks_deadlines_and_malformed_input(self):
        model = session(build_verifier())
        self.assertEqual([p.name for p in model.get_inputs()], ["input", "masks"])
        masks = np.array([3, 28, 0, 31, 32, -1, -(2**63), 2**63 - 1], np.int64)
        raw = record([3, 3, 2, 2, 2], 6)
        broken = raw.copy()
        broken[23] = 100
        for data in (raw, broken, record([3, 3, 2, 2, 2], 5), record([3, 3, 4])):
            expected = [data is raw] * 2 + [False] * 6
            answer, = model.run(None, {"input": data, "masks": masks})
            self.assertEqual(answer.tolist(), expected)
            self.assertEqual(verify_masks(data, masks).tolist(), expected)

    def test_order_and_post_repair_match_scalar_reference(self):
        for jobs in ([3, 3, 2, 2, 2], [4, 4, 5, 6, 8, 8], [1, 3, 3, 3, 5, 5]):
            row = balance.compare(jobs)
            out, path, _ = self.both(record(jobs), "fast")
            if row["lpt"]["minutes"] == row["lower_bound"]:
                self.assertEqual((path, out[1]), (LPT, row["lpt"]["mask"]))
            elif row["repair"]["minutes"] == row["lower_bound"]:
                self.assertEqual((path, out[1]), (REPAIR, row["repair"]["mask"]))
            else:
                self.assertEqual((path, out.tolist()), (NONE, [0] * 5))
        out, path, _ = self.both(record([1, 3, 3, 3, 5, 5]), "fast", True)
        self.assertEqual((out[0], out[-1], path), (OPTIMAL, 10, LEARNED))

    def test_reject_invalid_weights_or_control_changes(self):
        for bad in (np.zeros((7, 24), np.float32), np.zeros((8, 24), np.float64),
                    *[np.full((8, 24), v, np.float32) for v in (0.25, 256, -1, np.inf, np.nan)]):
            with self.assertRaisesRegex(ValueError, PROPOSER):
                build_plan(proposal={PROPOSER: bad})
        with self.assertRaisesRegex(ValueError, PROPOSER):
            build_plan(proposal={**proposal(), "plan.bits": np.array([1])})
        with self.assertRaisesRegex(ValueError, "reference"):
            build_plan(mode="reference", proposal=proposal())
        t = load(build_plan(proposal=proposal())[0])
        t["plan.bits"][0] = 2
        with self.assertRaisesRegex(ValueError, "stałe"):
            run_plan(t, record([1, 2]))

    # 4.7. Termin niewykonalny mimo osiągalnego dolnego ograniczenia czasu.
    def test_unknown_does_not_assert_infeasibility(self):
        for proposed in (False, True):
            for deadline in (5, 6, 65535):
                data = record([3, 3, 4], deadline)
                out, path, status = self.both(data, "fast", proposed)
                self.assertEqual((out.tolist(), path, status), ([UNKNOWN, 0, 0, 0, 0], NONE, 0))
                out, path, status = self.both(data, "exact", proposed)
                expected = ([INFEASIBLE, 0, 0, 0, 0] if deadline == 5 else [OPTIMAL, 4, 4, 6, 6])
                self.assertEqual((out.tolist(), path, status), (expected, EXACT, 0))

    def test_onnx_skips_expensive_branch_on_proof(self):
        graph = build_plan()[1]
        with tempfile.TemporaryDirectory() as tmp:
            for i, jobs in enumerate(([3, 3, 2, 2, 2], [3, 3, 4])):
                model = session(graph, Path(tmp) / str(i))
                model.run(None, {"input": record(jobs)})
                trace = json.loads(Path(model.end_profiling()).read_text("utf-8"))
                steps = [e for e in trace if "dp.step." in e["name"] and e["cat"] == "Node"]
                self.assertEqual(bool(steps), i == 1)

    def test_portable_formats_and_mixed_repeated_durations(self):
        rng = Random(10)
        for mode in ("fast", "exact", "reference"):
            weights = proposal() if mode != "reference" else None
            safe, graph = build_plan(mode=mode, proposal=weights)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "standalone.safetensors"
                path.write_bytes(safe)
                with safe_open(str(path), framework="numpy") as handle:
                    props = handle.metadata()
                self.assertEqual(props, {"aim.format": "5", "aim.kind": "plan", "aim.mode": mode})
            proto = onnx.load_model_from_string(graph)
            self.assertEqual({p.key: p.value for p in proto.metadata_props}, props)
            self.assertEqual([(s.domain, s.version) for s in proto.opset_import], [("", 17)])
            self.assertFalse(any(t.external_data for t in proto.graph.initializer))
            for _ in range(48):
                jobs = [rng.choice([4, 4, 17, 81, rng.randint(1, 255)]) for _ in range(24)]
                out, _, status = self.both(record(jobs), mode, weights is not None)
                self.assertEqual(status, 0)
                if out[0] == UNKNOWN:
                    self.assertEqual(mode, "fast")
                else:
                    self.assertEqual(out[0], OPTIMAL)
                    self.assertEqual(out[4], max(balance.loads(jobs, balance.exact(jobs))))
                    self.assertEqual(tuple(out[2:4]), balance.loads(jobs, int(out[1])))
