"""Synthetic SmolLM2 pilot receipts. No workers, hardware or tokenizer needed."""

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from itertools import permutations
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests.test_compare_smol_reference25 import report as profile
from tools.qwen4 import bench_smol_pilot as pilot


POWER = dict(ac=1, scheme="11111111-2222-3333-4444-555555555555")
CONTROLLER = dict(Name="Intel Arc", DriverVersion="1", PNPDeviceID="test")
RUNTIME = dict(ort="1.24.4", device=0, files={"pilot": "1"*64}, settings=pilot.ref.smol._settings(0, False))
RUNTIME["settings"]["session_config"]["ep.dml.enable_graph_capture"] = "1"


def generation(index, j):
    # Cold and warmup requests are intentionally slower than the timed runs.
    first = (80_000 if j < 2 else 1_000) + index*100 + j
    step = (50_000 if j < 2 else 10_000) + index*100 + j
    return dict(run_id=f"{index*10+j+1:032x}", prompt_ids=[19556], tokens=list(range(56)),
                logits_sha256=[f"{n+1:064x}" for n in range(56)], step_ns=[first]+[step]*55,
                metrics=dict(ttft_ns=first, elapsed_ns=first+55*step, decode_tokens_s=55e9/(55*step),
                             p50_step_ns=step, p95_step_ns=step))


def child(args, index, arm, digest):
    pid = 1000+index
    t = (index+1)*1_000_000_000
    memory = dict(private_bytes=100, peak_pagefile_bytes=130, working_set_bytes=90,
                  peak_working_set_bytes=120)
    row = dict(complete=True, index=index, pid=pid, created=t, runtime=RUNTIME, plan_sha256=digest,
               source="external" if arm == "C" else "native", source_sha256=pilot.ARMS[arm],
               started_ns=t+1_000_000, finished_ns=t+99_000_000, verification_ns=111,
               runs=[generation(index, j) for j in range(7)], memory=memory)
    path = args.directory / f"{index:03d}.json"
    path.write_text(json.dumps(row), encoding="utf-8")
    samples = [dict(perf_counter_ns=t+i*1_000_000, bytes=b)
               for i, b in zip((0, 1, 2, 50, 100), (None, 0, 100, 210, 170), strict=True)]
    gpu = pilot.gpu._report(pid, 25, t+1, t+99_999_999, samples, [])
    # A2 simulates a Windows venv launcher that starts a separate interpreter.
    return dict(index=index, arm=arm, pid=pid, launcher_pid=2000+index if arm == "A2" else pid,
                worker_ppid=2000+index if arm == "A2" else 123, launched_ns=t-1, exited_ns=t+100_000_001,
                cpu_after=[135, 175, 15], power_before=POWER, power_after=POWER,
                worker_created=t,
                gpu=gpu, report_sha256=pilot._hash(path))


class SyntheticPilot(unittest.TestCase):
    def simulate(self, *args, worker=child, counts=None, expected=0):
        with (patch.object(pilot, "_controller", return_value=CONTROLLER),
              patch.object(pilot, "_power", return_value=POWER),
              patch.object(pilot, "clock", side_effect=[i*1_000_000_000-2 for i in range(1, 37)]),
              patch.object(pilot, "_quiet", side_effect=counts, return_value=[[0, 0, 0], [90, 95, 5]]),
              patch.object(pilot.ref, "pin"), patch.object(pilot.external, "verified"),
              patch.object(pilot, "_prompt", return_value=(None, None, [19556])),
              patch.object(pilot, "_child", side_effect=worker), redirect_stdout(StringIO()), redirect_stderr(StringIO())):
            self.assertEqual(pilot.main(["--directory", str(self.directory), "--length", "1",
                                         "--model", "a", "--external", "c", "--tokenizer", "t", *args]), expected)
        self.digest = pilot._hash(self.directory / "plan.json")

    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory())) / "trial"
        self.enterContext(patch.object(pilot, "_runtime", return_value=RUNTIME))


class PilotStopTests(SyntheticPilot):
    def stopped(self, code, **options):
        self.simulate(expected=code, **options)
        result = json.loads((self.directory / "result.json").read_bytes())
        self.assertEqual(result, pilot.review(self.directory, self.digest))
        self.assertFalse(result["complete"] or result["optimization_accepted"])
        self.assertEqual(result["decision"], "fail" if code == 1 else "inconclusive")
        self.assertNotIn("metrics", result)
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(pilot.main(["--directory", str(self.directory), "--review", self.digest]), code)
        return result

    @staticmethod
    def changed(args, index, arm, digest):
        entry = child(args, index, arm, digest)
        path = args.directory / f"{index:03d}.json"
        row = json.loads(path.read_bytes())
        row["runs"][1]["logits_sha256"][-1] = "f"*64
        path.write_text(json.dumps(row), encoding="utf-8")
        entry["report_sha256"] = pilot._hash(path)
        return entry

    def test_cpu_stop_without_final_controller_preserves_drift(self):
        result = self.stopped(1, worker=self.changed, counts=[[[0, 0, 0], [90, 95, 5]], [[0, 0, 0], [75, 80, 20]]])
        self.assertFalse((self.directory / "controller-end.json").exists())
        self.assertTrue((self.directory / "cpu-stop.json").exists())
        self.assertFalse(result["same_bits"])
        self.assertEqual(result["process_count"], 1)

    def test_worker_crash_keeps_completed_receipts_and_ignores_unpaired_output(self):
        def crash(args, index, arm, digest):
            if index == 1:
                self.changed(args, index, arm, digest)
                raise RuntimeError("child exited")
            return child(args, index, arm, digest)
        result = self.stopped(2, worker=crash)
        self.assertEqual(result["process_count"], 1)
        self.assertIn("child exited", result["reason"])
        self.assertNotIn("same_bits", result)

    def test_worker_crash_does_not_mask_an_earlier_mismatch(self):
        def crash(*args):
            if args[1] == 1:
                raise BrokenPipeError()
            return self.changed(*args)
        result = self.stopped(1, worker=crash)
        self.assertFalse(result["same_bits"])
        self.assertTrue((self.directory / "worker-stop.json").exists())


class PilotReviewTests(SyntheticPilot):
    def setUp(self):
        super().setUp()
        self.simulate()
        self.raw = self.directory / "002.json"
        self.record = self.directory / "002.record.json"
        self.original = self.raw.read_bytes(), self.record.read_bytes()

    def rewrite(self, change):
        row, entry = map(json.loads, self.original)
        change(row, entry)
        self.raw.write_text(json.dumps(row), encoding="utf-8")
        entry["report_sha256"] = pilot._hash(self.raw)
        self.record.write_text(json.dumps(entry), encoding="utf-8")

    def invalid(self, digest=None):
        result = pilot.review(self.directory, digest or self.digest)
        self.assertFalse(result["complete"], result)
        self.assertFalse(result["optimization_accepted"])
        self.assertEqual(result["decision"], "inconclusive")
        self.assertTrue(result["reason"])

    def test_smoke_review_rebuilds_metrics_without_promoting(self):
        result = pilot.review(self.directory, self.digest)
        self.assertEqual(result, json.loads((self.directory / "result.json").read_bytes()))
        self.assertTrue(result["complete"] and result["same_bits"])
        self.assertEqual(result["decision"], "inconclusive")
        self.assertFalse(result["optimization_accepted"])
        self.assertNotIn("proposed_blocks", result)
        self.assertEqual((result["process_count"], result["generation_count"]), (3, 21))
        self.assertEqual(result["record_sha256"], [pilot._hash(self.directory / f"{i:03d}.record.json")
                                                   for i in range(3)])
        self.assertEqual(result["diagnostics"][0], dict(index=0, arm="A", cpu_percent=50,
                         model_verification_ns=111, startup_after_verification_ns=79889))
        a = result["metrics"][0]["A"]
        self.assertEqual(a, result["medians"]["A"])
        self.assertEqual(set(a), set(pilot.METRICS) | {"startup_ns", "startup_elapsed_ns"})
        self.assertEqual((a["startup_ns"], a["startup_elapsed_ns"]), (80_000, 2_830_000))
        self.assertEqual((a["ttft_ns"], a["p95_step_ns"]), (1004, 10004))
        self.assertEqual((a["gpu_shared_bytes"], a["peak_gpu_shared_bytes"]), (170, 210))
        self.assertIsNone(result["ratios"]["C_vs_A"]["ttft_ns"]["log_ratio_sd_percent"])

    def test_plan_and_environment_must_match_even_if_rehashed(self):
        self.invalid("a"*64)
        path = self.directory / "plan.json"
        original = path.read_bytes()
        for change in (lambda p: p["protocol"].update(order=[["C", "A2", "A"]]),
                       lambda p: p["protocol"].update(margin_percent=2),
                       lambda p: p["runtime"].update(ort="changed"),
                       lambda p: p["power"].update(ac=0), lambda p: p.update(prompt_ids=[28])):
            plan = json.loads(original)
            change(plan)
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                pilot._validate_plan(plan, CONTROLLER)
        (self.directory / "controller-end.json").write_text(json.dumps(dict(CONTROLLER, DriverVersion="2")))
        self.invalid()

    def test_v2_archive_requires_both_digests_and_full_reproduction(self):
        source = self.directory / "plan.json"
        result = self.directory / "result.json"
        plan = json.loads(source.read_bytes())
        report = json.loads(result.read_bytes())
        self.assertFalse(pilot.review(self.directory, self.digest, archived_result=pilot._hash(result))["complete"])
        files = dict.fromkeys(pilot.V2_FILES, "a"*64)
        old = dict(RUNTIME, files=files)
        plan.update(runtime=old)
        plan["protocol"]["schema"] = "smol-pilot-v2"
        source.write_text(json.dumps(plan))
        digest = report["plan_sha256"] = pilot._hash(source)
        for i in range(3):
            worker = self.directory / f"{i:03d}.json"
            receipt = self.directory / f"{i:03d}.record.json"
            row, entry = json.loads(worker.read_bytes()), json.loads(receipt.read_bytes())
            row.update(runtime=old, plan_sha256=digest)
            row.pop("created")
            entry.pop("worker_created")
            worker.write_text(json.dumps(row))
            entry.update(report_sha256=pilot._hash(worker))
            receipt.write_text(json.dumps(entry))
            report["record_sha256"][i] = pilot._hash(receipt)
        result.write_text(json.dumps(report))
        current = dict(RUNTIME, files=dict(files, **{"bench_smol_pilot.py": "b"*64}), numpy="2", onnx="1")
        with patch.object(pilot, "_runtime", return_value=current):
            self.assertFalse(pilot.review(self.directory, digest)["complete"])
            self.assertFalse(pilot.review(self.directory, digest, archived_result="c"*64)["complete"])
            self.assertEqual(pilot.review(self.directory, digest, archived_result=pilot._hash(result)), report)
            report["metrics"][0]["C"]["startup_ns"] += 1
            result.write_text(json.dumps(report))
            self.assertFalse(pilot.review(self.directory, digest, archived_result=pilot._hash(result))["complete"])

    def test_order_provenance_process_and_timing_checks(self):
        changes = {
            "wrong arm": lambda r, e: e.update(arm="A"),
            "wrong worker creation time": lambda r, e: e.update(worker_created=123),
            "late preflight": lambda r, e: e.update(preflight_cpu=[[0, 0, 0], [101, 105, 5]]),
            "late preflight clock": lambda r, e: e.update(preflight_end_ns=e["launched_ns"]+1),
            "old preflight": lambda r, e: e.update(preflight_end_ns=1),
            "late GPU counter": lambda r, e: e["gpu"]["samples"][2].update(
                perf_counter_ns=r["started_ns"] + r["runs"][0]["metrics"]["elapsed_ns"]),
            "wrong slot": lambda r, e: e.update(index=1),
            "float index": lambda r, e: e.update(index=2.0),
            "float worker index": lambda r, e: r.update(index=2.0),
            "float pid": lambda r, e: r.update(pid=1002.0),
            "float launcher": lambda r, e: e.update(launcher_pid=1002.0),
            "self parent": lambda r, e: e.update(worker_ppid=1002),
            "no launcher": lambda r, e: e.update(worker_ppid=0, launcher_pid=0),
            "unrelated pid": lambda r, e: e.update(launcher_pid=9000),
            "other worker": lambda r, e: r.update(pid=1234),
            "reused worker": lambda r, e: (r.update(pid=1000), e.update(pid=1000, launcher_pid=1000),
                                             e["gpu"].update(pid=1000)),
            "overlap": lambda r, e: e.update(launched_ns=2_001_000_000),
            "wrong plan": lambda r, e: r.update(plan_sha256="0"*64),
            "wrong model": lambda r, e: r.update(source_sha256=pilot.NATIVE),
            "wrong source": lambda r, e: r.update(source="native"),
            "runtime": lambda r, e: r["runtime"].update(device=1),
            "reported error": lambda r, e: r.update(error="failed"),
            "battery": lambda r, e: e["power_after"].update(ac=0),
            "bad cpu": lambda r, e: e.update(cpu_after=[100, 99, 2]),
            "busy before": lambda r, e: e.update(preflight_cpu=[[0, 0, 0], [75, 80, 20]]),
            "bad memory": lambda r, e: r["memory"].update(private_bytes=131),
            "missing run": lambda r, e: r["runs"].pop(),
            "prompt": lambda r, e: r["runs"][1].update(prompt_ids=[28]),
            "reused run": lambda r, e: r["runs"][1].update(run_id=generation(0, 0)["run_id"]),
            "cloned trace": lambda r, e: r.update(runs=[dict(generation(0, j), run_id=v["run_id"])
                                                         for j, v in enumerate(r["runs"])]),
            "impossible duration": lambda r, e: r.update(finished_ns=r["started_ns"]+1),
            "sha clock": lambda r, e: r.update(verification_ns=r["runs"][0]["step_ns"][0]),
            "forged aggregate": lambda r, e: r["runs"][2]["metrics"].update(ttft_ns=1),
        }
        for name, change in changes.items():
            with self.subTest(name=name):
                self.rewrite(change)
                self.invalid()

    def test_sampling_must_cover_all_generations_and_belong_to_worker(self):
        for key, value in (("start_ns", 3_001_000_001), ("end_ns", 3_098_999_999),
                           ("pid", 999), ("interval_ms", 26), ("peak_gpu_shared_bytes", 211),
                           ("samples", []), ("complete", False)):
            with self.subTest(key=key):
                self.rewrite(lambda r, e: e["gpu"].update({key: value}))
                self.invalid()

    def test_bits_and_tokens_are_failures_including_warmup_and_last_step(self):
        for where, field, value in (([0], "tokens", 42), ([1], "logits_sha256", "a"*64),
                                    ([6], "logits_sha256", "b"*64), (range(7), "logits_sha256", "c"*64)):
            def drift(row, entry):
                for j in where:
                    row["runs"][j][field][-1] = value
            with self.subTest(where=where):
                self.rewrite(drift)
                result = pilot.review(self.directory, self.digest)
                self.assertEqual(result["decision"], "fail")
                self.assertFalse(result["complete"] or result["same_bits"] or result["optimization_accepted"])
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(pilot.main(["--directory", str(self.directory), "--review", self.digest]), 1)

    def test_drift_precedes_bad_gpu_power_timing_and_missing_earlier_receipts(self):
        for error in (lambda r, e: e["gpu"].update(complete=False),
                      lambda r, e: e["power_after"].update(ac=0),
                      lambda r, e: r["runs"][0].update(step_ns=[]),
                      lambda r, e: (self.directory / "001.record.json").unlink()):
            def change(row, entry):
                error(row, entry)
                for run in row["runs"]:
                    run["tokens"][-1] = 123
            self.rewrite(change)
            self.assertEqual(pilot.review(self.directory, self.digest)["decision"], "fail")

    def test_untrusted_or_malformed_values_are_not_evidence_of_drift(self):
        for error in (lambda r, e: r.update(plan_sha256="b"*64),
                      lambda r, e: e.update(arm="A"),
                      lambda r, e: r["runs"][1].update(prompt_ids=[28]),
                      lambda r, e: r["runs"][1]["tokens"].__setitem__(0, True)):
            def change(row, entry):
                row["runs"][1]["tokens"][0] = 123
                error(row, entry)
            self.rewrite(change)
            self.invalid()

    def test_corruption_missing_or_extra_receipts_are_inconclusive(self):
        extra = self.directory / "003.record.json"
        extra.write_bytes(self.original[1])
        self.invalid()
        extra.unlink()
        self.raw.write_bytes(self.original[0]+b" ")
        self.invalid()
        self.raw.write_bytes(self.original[0])
        self.record.write_bytes(b"{")
        self.invalid()
        self.record.unlink()
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(pilot.main(["--directory", str(self.directory), "--review", self.digest]), 2)


class PilotProfileTests(SyntheticPilot):
    def test_pilot_needs_both_verified_profiles_and_never_approves(self):
        native, external = self.directory.parent / "a.json", self.directory.parent / "c.json"
        native.write_text(json.dumps(profile("capture", steps=56)))
        candidate = profile("capture", steps=56)
        candidate.update(source_kind="external", layout=dict(sha256=pilot.CANDIDATE),
                         paired=dict(same_bits=True, matched_runs=13, control_sha256=pilot._hash(native)))
        external.write_text(json.dumps(candidate))
        self.simulate("--purpose", "pilot", "--native-profile", str(native), "--external-profile", str(external))
        result = pilot.review(self.directory, self.digest)
        self.assertTrue(result["complete"] and result["same_bits"])
        self.assertEqual((len(result["metrics"]), result["process_count"], result["generation_count"]),
                         (12, 36, 252))
        self.assertFalse(result["optimization_accepted"])
        self.assertEqual(result["decision"], "inconclusive")
        self.assertIn("proposed_blocks", result)

        path = self.directory / "profile-C.json"
        path.write_bytes(path.read_bytes()+b" ")
        self.assertFalse(pilot.review(self.directory, self.digest)["complete"])
        plan = json.loads((self.directory / "plan.json").read_bytes())
        for error in ("cpu", "source", "control", "bits", "matched", "warmups"):
            altered = json.loads(external.read_bytes())
            if error == "cpu":
                altered["placement"]["cpu_compute"]["MatMul"] = 1
            elif error == "source":
                altered["layout"]["sha256"] = pilot.NATIVE
            elif error == "control":
                altered["paired"]["control_sha256"] = "0"*64
            elif error == "matched":
                altered["paired"]["matched_runs"] = 1
            elif error == "warmups":
                altered["first"] = 200
            else:
                case = altered["cases"][-1]
                for run in (case["warmup"], *case["runs"]):
                    run["logits_sha256"][-1] = "f"*64
            path.write_text(json.dumps(altered))
            plan["profiles"]["C"] = pilot._hash(path)
            with self.subTest(error=error), self.assertRaises(pilot.Drift if error == "bits" else ValueError):
                pilot._profiles(self.directory, plan)
        path.unlink()
        self.assertFalse(pilot.review(self.directory, self.digest)["complete"])


class PilotPlanningTests(unittest.TestCase):
    def test_quiet_preflight_waits_before_launch_and_never_cherry_picks(self):
        counts = [[0, 0, 0], [75, 80, 20], [155, 165, 35]]
        with patch.object(pilot, "_cpu", side_effect=counts), patch.object(pilot, "sleep"):
            self.assertEqual(pilot._quiet(), counts)
        self.assertTrue(pilot._ready(counts))
        self.assertFalse(pilot._ready(counts[:2]))
        with self.assertRaises(ValueError):
            pilot._ready(counts + [[235, 250, 50]])

    def test_balanced_reproducible_design_no_decision_mode(self):
        order = pilot._schedule("pilot")
        self.assertEqual(order, pilot._schedule("pilot"))
        self.assertEqual(Counter(map(tuple, order)), {p: 2 for p in permutations(("A", "A2", "C"))})
        with self.assertRaises(ValueError):
            pilot._schedule("decision")

    def test_size_uses_worst_log_ratio_and_counts_throughput_losses(self):
        rows = [{arm: dict(ttft_ns=100, decode_tokens_s=100) for arm in pilot.ARMS} for _ in range(12)]
        quiet = pilot._summary(rows)
        self.assertEqual(quiet["proposed_blocks"], 102)
        self.assertFalse(quiet["noise_too_high"])
        for row in rows[::2]:
            row["C"].update(ttft_ns=105, decode_tokens_s=80)
        result = pilot._summary(rows)
        worst_sd = 100*math.log(1.25)*math.sqrt(3/11)
        self.assertAlmostEqual(result["max_log_ratio_sd_percent"], worst_sd)
        self.assertEqual(result["proposed_blocks"], 6*math.ceil(14*worst_sd**2/6))
        self.assertTrue(result["noise_too_high"])
        self.assertEqual(result["medians"]["C"]["decode_tokens_s"], 90)
        for pair in ("C_vs_A", "C_vs_A2"):
            stats = result["ratios"][pair]
            self.assertEqual(stats["ttft_ns"]["max_cost_ratio"], 1.05)
            self.assertEqual(stats["decode_tokens_s"]["max_cost_ratio"], 1.25)
            self.assertEqual(stats["decode_tokens_s"]["over_115_percent"], 6)
            self.assertAlmostEqual(stats["decode_tokens_s"]["change_percent"], 100*(math.sqrt(.8)-1))

    def test_controls_count_in_both_directions(self):
        rows = [{arm: dict(ttft_ns=100) for arm in pilot.ARMS} for _ in range(12)]
        rows[0]["A"]["ttft_ns"], rows[0]["A2"]["ttft_ns"] = 110, 90
        result = pilot._summary(rows)
        self.assertAlmostEqual(result["max_log_ratio_sd_percent"], 100*math.log(110/90)/math.sqrt(12))
        self.assertEqual(result["ratios"]["A_vs_A2"]["ttft_ns"]["over_115_percent"], 1)
        self.assertEqual(result["ratios"]["A2_vs_A"]["ttft_ns"]["over_115_percent"], 0)
