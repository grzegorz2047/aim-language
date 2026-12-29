"""Synthetic acquisition and replay for the two disjoint SmolLM2 series."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
from itertools import permutations
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests import test_bench_smol_pilot25 as fixture
from tests import test_smol_series_gpu25 as samples
from tests.test_compare_smol_reference25 import report as profile
from tools.qwen4 import bench_smol_series as series


def acquire(args, plan, index, arm, digest, change=None):
    """Keep the original pilot's identities and give each slot a separate clock."""
    entry = fixture.child(args, index, arm, digest)
    path = args.directory / f"{index:03d}.json"
    row = json.loads(path.read_bytes())
    del row["started_ns"], row["finished_ns"]
    offset = (index+1)*2000*samples.MS
    for key, ns in samples.WORKER.items():
        row[key] = ns if key == "ttft_ns" else offset+ns
    cold = row["runs"][0]
    cold["step_ns"][0] = row["ttft_ns"]
    cold["metrics"].update(ttft_ns=row["ttft_ns"], elapsed_ns=sum(cold["step_ns"]))
    gpu = samples.timing() if plan["protocol"]["phase"] == "timing" else samples.memory()
    gpu["pid"] = entry["pid"]
    if gpu["mode"] == "memory":
        gpu["samples"][3]["bytes"] += index
        gpu["peak_gpu_shared_bytes"] += index
    for key in ("start_ns", "end_ns"):
        gpu[key] += offset
    for sample in gpu["samples"]:
        sample["perf_counter_ns"] += offset
    entry.update(preflight_cpu=[[0, 0, 0], [90, 95, 5]], preflight_start_ns=offset-1000*samples.MS,
                 preflight_end_ns=offset, launched_ns=offset+samples.MS, exited_ns=offset+200*samples.MS,
                 gpu=gpu, returncode=0)
    if change:
        change(row, entry)
    path.write_text(json.dumps(row), encoding="utf-8")
    entry["report_sha256"] = series._hash(path)
    series.write_report(args.directory / f"{index:03d}.record.json", entry)
    return entry


class SeriesTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.native, self.candidate = self.root / "a.json", self.root / "c.json"
        self.native.write_text(json.dumps(profile("capture", steps=56)))
        data = profile("capture", steps=56)
        data.update(source_kind="external", layout=dict(sha256=series.pilot.CANDIDATE),
                    paired=dict(same_bits=True, matched_runs=13, control_sha256=series._hash(self.native)))
        self.candidate.write_text(json.dumps(data))
        self.enterContext(patch.object(series, "_runtime", return_value=fixture.RUNTIME))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))

    def smoke(self, mode, *, change=None, expected=0):
        directory = self.root / mode
        with (patch.object(series.pilot, "_power", return_value=fixture.POWER),
              patch.object(series.pilot, "_controller", return_value=fixture.CONTROLLER),
              patch.object(series.pilot, "_prompt", return_value=(None, None, [19556])),
              patch.object(series.ref, "pin"), patch.object(series.external, "verified"),
              patch.object(series, "_acquire", side_effect=lambda *a: acquire(*a, change=change)) as worker):
            code = series.main(["--directory", str(directory), "--phase", mode, "--smoke", "--length", "1",
                                "--model", "a", "--external", "c", "--tokenizer", "file",
                                "--native-profile", str(self.native), "--external-profile", str(self.candidate)])
        report = json.loads((directory / "result.json").read_bytes())
        self.assertEqual(code, expected, report.get("reason"))
        digest = series._hash(directory / "plan.json")
        self.assertEqual(report, series.review(directory, digest))
        self.assertEqual(worker.call_count, 3 if expected == 0 else 1)
        self.assertFalse(report["optimization_accepted"])
        return directory, digest, report

    def test_both_smokes_reproduce_but_cannot_be_combined(self):
        pairs = []
        for mode in ("timing", "memory"):
            directory, digest, report = self.smoke(mode)
            self.assertTrue(report["complete"] and report["same_bits"] and report["smoke"])
            self.assertEqual(report["phase"], mode)
            self.assertEqual(report["decision"], "inconclusive")
            self.assertEqual((report["process_count"], report["generation_count"]), (3, 21))
            self.assertNotIn("analysis", report)
            self.assertEqual(series.main(["--directory", str(directory), "--review", digest]), 0)
            self.assertEqual(len(report["metrics"]), 1)
            for i, details in enumerate(report["diagnostics"]):
                row = report["metrics"][0][details["arm"]]
                if mode == "timing":
                    self.assertNotIn("largest_sample_bytes", report)
                    self.assertEqual(set(row), set(series.inference.TIMING_ENDPOINTS))
                    self.assertEqual(row["gpu_shared_bytes"], 150)
                    self.assertEqual(row["startup_ns"], 100*samples.MS)
                    self.assertAlmostEqual(row["ttft_ns"], math.prod(1000+i*100+j for j in range(2, 7))**.2)
                    self.assertNotIn("coverage", details)
                else:
                    self.assertEqual(row, {"peak_gpu_shared_bytes": 210+i})
                    self.assertEqual(report["largest_sample_bytes"][details["arm"]], 210+i)
                    self.assertEqual(details["coverage"]["positive_by_half"], [1, 1])
                    self.assertEqual(details["max_gap_ns"], 25*samples.MS)
            pairs.append((directory, series._hash(directory / "result.json")))
        with self.assertRaises(ValueError):
            series.combine(*pairs)

    def test_changed_arm_worker_and_extra_or_missing_receipts_cannot_pass(self):
        directory, digest, _ = self.smoke("memory")

        def rejected():
            result = series.review(directory, digest)
            self.assertFalse(result["complete"] or result["optimization_accepted"])
            self.assertEqual(result["decision"], "inconclusive")
            self.assertTrue(result["reason"])

        record = directory / "001.record.json"
        raw = record.read_bytes()
        data = json.loads(raw)
        data["arm"] = "A" if data["arm"] != "A" else "A2"
        record.write_text(json.dumps(data))
        rejected()
        record.write_bytes(raw)
        path = directory / "002.json"
        raw = path.read_bytes()
        row = json.loads(raw)
        row["runs"][-1]["tokens"][-1] += 1
        path.write_text(json.dumps(row))
        rejected()  # A changed, unauthenticated file is not evidence of output drift.
        path.write_bytes(raw)
        for name in ("003.json", "999.record.json"):
            extra = directory / name
            extra.write_bytes(raw)
            rejected()
            extra.unlink()
        record.unlink()
        rejected()

    def test_usable_bit_mismatch_outweighs_sampling_failure_and_missing_later_workers(self):
        def drift(row, entry):
            row["runs"][-1]["logits_sha256"][-1] = "f"*64
            entry["gpu"]["errors"] = ["lost PDH"]
            entry["returncode"] = 1

        directory, digest, result = self.smoke("timing", change=drift, expected=1)
        self.assertFalse(result["same_bits"] or result["complete"])
        self.assertEqual(result["decision"], "fail")
        self.assertEqual(result["process_count"], 1)
        self.assertIn("logits_sha256", result["reason"])
        self.assertEqual(series.main(["--directory", str(directory), "--review", digest]), 1)

    def test_technical_failure_stops_without_an_extra_attempt(self):
        def failed(row, entry):
            entry["gpu"]["errors"] = ["lost PDH"]

        directory, digest, result = self.smoke("memory", change=failed, expected=2)
        self.assertFalse(result["complete"])
        self.assertEqual(result["decision"], "inconclusive")
        self.assertIn("lost PDH", result["reason"])
        self.assertTrue((directory / "000.record.json").exists())
        self.assertFalse((directory / "001.json").exists())
        self.assertEqual(series.main(["--directory", str(directory), "--review", digest]), 2)

    def test_changed_plan_even_with_updated_digest(self):
        directory, digest, _ = self.smoke("timing")
        path = directory / "plan.json"
        raw = path.read_bytes()
        for change in (dict(margin_percent=2), dict(order=[["A", "A", "C"]]), dict(steps=55),
                       dict(cpu_checks_max=301), dict(interval_ms=50), dict(smoke=1)):
            plan = json.loads(raw)
            plan["protocol"].update(change)
            path.write_text(json.dumps(plan))
            with self.subTest(change=change):
                self.assertFalse(series.review(directory, digest)["complete"])
                with self.assertRaises(ValueError):
                    series._read_plan(directory, series._hash(path))

    def test_worker_validation_rejects_reuse_short_wait_and_clock_errors(self):
        directory, _, _ = self.smoke("timing")
        plan = json.loads((directory / "plan.json").read_bytes())
        raw = (directory / "001.json").read_bytes()
        receipt = (directory / "001.record.json").read_bytes()
        changes = {
            "reused creation stamp": lambda r, e, stamps: stamps.add((r["pid"], r["created"])),
            "wrong creation stamp": lambda r, e, s: e.update(worker_created=r["created"]+1),
            "short preflight": lambda r, e, s: e.update(preflight_start_ns=e["preflight_end_ns"]-998999999),
            "changed power": lambda r, e, s: e["power_after"].update(ac=0),
            "missing generation": lambda r, e, s: r["runs"].pop(),
            "inconsistent TTFT": lambda r, e, s: r.update(ttft_ns=r["ttft_ns"]+1),
            "model hash overlaps session": lambda r, e, s: r.update(verification_ns=31*samples.MS),
            "impossible memory": lambda r, e, s: r["memory"].update(working_set_bytes=121),
            "memory data in timing": lambda r, e, s: e["gpu"].update(mode="memory"),
        }
        for reason, change in changes.items():
            row, entry, stamps = json.loads(raw), json.loads(receipt), set()
            change(row, entry, stamps)
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                series._validate(row, entry, plan, 1, set(), set(), stamps, 0)

    def test_combine_rejects_modified_result_even_when_rehashed(self):
        directory, _, _ = self.smoke("timing")
        path = directory / "result.json"
        original = series._hash(path)
        tampered = json.loads(path.read_bytes())
        tampered.update(smoke=False, decision="pass", optimization_accepted=True)
        tampered["metrics"][0]["C"]["ttft_ns"] = 1
        path.write_text(json.dumps(tampered))
        with self.assertRaisesRegex(ValueError, "digest"):
            series.combine((directory, original), (directory, original))
        forged = directory, series._hash(path)
        with self.assertRaises(ValueError):
            series.combine(forged, forged)

    def test_combination_requires_matching_independent_full_results(self):
        pairs, plans, reports = [], {}, {}
        for i, phase in enumerate(("timing", "memory")):
            directory = self.root / phase
            directory.mkdir()
            plans[directory] = dict(trial_id=f"{i:032x}", protocol=series.protocol(phase, 1, False, True),
                                    runtime=fixture.RUNTIME, controller=fixture.CONTROLLER, power=fixture.POWER,
                                    profiles={"A": "a"*64, "C": "c"*64}, prompt_ids=[19556])
            series.write_report(directory / "plan.json", plans[directory])
            reports[directory] = dict(phase=phase, complete=True, smoke=False, metrics=[], length=1,
                                      plan_sha256=series._hash(directory / "plan.json"))
            series.write_report(directory / "result.json", reports[directory])
            pairs.append((directory, series._hash(directory / "result.json")))
        with (patch.object(series, "review", side_effect=lambda d, _: reports[d]),
              patch.object(series, "_read_plan", side_effect=lambda d, _: plans[d]),
              patch.object(series.inference, "analyse") as analyse):
            for bad in ((pairs[0], pairs[0]), tuple(reversed(pairs))):
                with self.assertRaises(ValueError):
                    series.combine(*bad)
            memory = pairs[1][0]
            original = deepcopy(plans[memory])
            for field, value in (("profiles", {}), ("power", {}), ("runtime", {}), ("controller", {}),
                                 ("prompt_ids", [28]), ("trial_id", plans[pairs[0][0]]["trial_id"]),
                                 ("protocol", dict(original["protocol"], include_gls=False))):
                plans[memory] = dict(original, **{field: value})
                with self.subTest(field=field), self.assertRaises(ValueError):
                    series.combine(*pairs)
            analyse.assert_not_called()

    def test_combined_output_cannot_invalidate_inputs(self):
        for name in ("timing", "memory"):
            (self.root / name).mkdir()
        args = ["--timing-result", str(self.root / "timing"), "a"*64,
                "--memory-result", str(self.root / "memory"), "b"*64]
        with patch.object(series, "combine", return_value=dict(complete=True, decision="inconclusive")):
            for target in ("timing/999.record.json", "memory/999.json"):
                self.assertEqual(series.main(args+["--output", str(self.root / target)]), 2)
                self.assertFalse((self.root / target).exists())
            self.assertEqual(series.main(args+["--output", str(self.root / "combined.json")]), 0)


class SeriesProtocolTests(unittest.TestCase):
    def test_controller_retries_only_on_missing_response(self):
        for effects, count, error in (([OSError(), OSError(), fixture.CONTROLLER], 3, None),
                                      ([OSError()]*3, 3, OSError), ([ValueError()], 1, ValueError)):
            with (TemporaryDirectory() as tmp, patch.object(series, "sleep"),
                  patch.object(series.pilot, "_controller", side_effect=effects) as device):
                root = Path(tmp)
                if error:
                    with self.assertRaises(error):
                        series._finish_controller(root)
                    self.assertFalse((root/"controller-end.json").exists())
                else:
                    series._finish_controller(root)
                    self.assertEqual(json.loads((root/"controller-end.json").read_bytes()), fixture.CONTROLLER)
                self.assertEqual(device.call_count, count)
                self.assertEqual(len(list(root.glob("controller-error-*.json"))),
                                 sum(isinstance(e, OSError) for e in effects))

    def test_full_designs_and_smoke_prefix(self):
        for mode, count in (("timing", 330), ("memory", 24)):
            p = series.protocol(mode, 32, False, True)
            self.assertEqual(len(p["order"]), count)
            self.assertEqual(series.protocol(mode, 32, True, True)["order"], p["order"][:1])
            for i in range(0, count, 6):
                self.assertCountEqual(map(tuple, p["order"][i:i+6]), permutations(("A", "A2", "C")))
        for bad in (("peak", 32, False, True), ("timing", 201, False, True),
                    ("timing", True, False, True), ("memory", 1, 0, True), ("memory", 1, False, 1)):
            with self.assertRaises(ValueError):
                series.protocol(*bad)

    def test_preflight_honors_strict_cpu_limit_and_bounded_wait(self):
        self.assertEqual(series.WAIT, 300)
        counts = [[75*i, 100*i, 0] for i in range(300)]
        self.assertFalse(series._quiet(counts))
        counts.append([75*300+1, 100*300, 0])
        self.assertTrue(series._quiet(counts))
        self.assertFalse(series._quiet([[0, 100, 0], [100, 100, 0]]))
        for bad in (counts+[counts[-1]], [[0, 0, 0]], [[0, 0, 0], [90, 100, 0], [190, 200, 0]]):
            with self.assertRaises(ValueError):
                series._quiet(bad)

    def test_busy_cpu_stops_before_creating_a_worker_and_preserves_samples(self):
        counts = [[10*i, 100*i, 0] for i in range(4)]
        with (TemporaryDirectory() as tmp, patch.object(series, "WAIT", 3),
              patch.object(series.pilot, "_cpu", side_effect=counts), patch.object(series, "sleep") as pause,
              patch.object(series.workers, "supervised") as worker):
            args = SimpleNamespace(directory=Path(tmp), model="a", tokenizer="file")
            with self.assertRaisesRegex(ValueError, "No quiet interval"):
                series._acquire(args, {}, 0, "A", "a"*64)
            self.assertEqual(pause.call_count, 3)
            worker.assert_not_called()
            self.assertEqual(json.loads((Path(tmp)/"cpu-stop.json").read_bytes())["preflight_cpu"], counts)
