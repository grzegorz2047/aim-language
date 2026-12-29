"""Exercise quick scheduling, replay and failure precedence without a GPU."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests import test_bench_smol_pilot25 as fixture
from tests.test_compare_smol_reference25 import report as profile
from tools.qwen4 import audit_smol_quick as position
from tools.qwen4 import bench_smol_quick as quick


def fake_worker(args, plan, index, digest, change=None):
    job = plan["protocol"]["jobs"][index]
    pid = 1234+index
    anchor = 3_000_000_000*(index+1)
    runs = []
    for r, arms in enumerate(quick._orders(job)):
        for arm in arms:
            i = len(runs)
            row = fixture.generation(index*10, i)
            start = anchor+4_000_000*i
            row.update(arm=arm, round_index=r-2, start_ns=start, end_ns=start+row["metrics"]["elapsed_ns"])
            runs.append(row)
    data = dict(index=index, pid=pid, created=anchor, runtime=fixture.RUNTIME,
                sources=quick.pilot.ARMS, creation=list(job["creation"]), plan_sha256=digest, runs=runs,
                available_bytes=[999, 888, 777])
    t = anchor+200_000_000
    samples = [dict(perf_counter_ns=t+i*25_000_000, bytes=123) for i in range(2)]
    entry = dict(index=index, launcher_pid=pid, worker_ppid=123, worker_created=anchor, pid=pid,
                 cpu=[[0, 0, 0], [90, 95, 5]], before_ns=anchor-1_000_000_002, ready_ns=anchor-2,
                 launched_ns=anchor-1, exited_ns=t+50_000_000, returncode=0,
                 power_before=fixture.POWER, power_after=fixture.POWER,
                 gpu=quick.gpu._timing_report(pid, t, t+30_000_000, samples, []))
    if change:
        change(data, entry)
    path = args.directory/f"{index:03d}.json"
    quick.write_report(path, data)
    entry["report_sha256"] = quick._hash(path)
    quick.write_report(args.directory/f"{index:03d}.record.json", entry)


class QuickTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.dest = self.root/"trial"
        self.a, self.c = self.root/"a.json", self.root/"c.json"
        self.a.write_text(json.dumps(profile("capture", steps=56)))
        data = profile("capture", steps=56)
        data.update(source_kind="external", layout=dict(sha256=quick.pilot.CANDIDATE),
                    paired=dict(same_bits=True, matched_runs=13, control_sha256=quick._hash(self.a)))
        self.c.write_text(json.dumps(data))
        self.enterContext(patch.object(quick, "_runtime", return_value=fixture.RUNTIME))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))

    def simulate(self, smoke=False, change=None, expected=0):
        with (patch.object(quick.pilot, "_power", return_value=fixture.POWER),
              patch.object(quick.pilot, "_controller", return_value=fixture.CONTROLLER),
              patch.object(quick.pilot, "_prompt", return_value=(None, None, [19556])),
              patch.object(quick.ref, "pin"), patch.object(quick.external, "verified"),
              patch.object(quick, "_acquire", side_effect=lambda *a: fake_worker(*a, change=change)) as worker):
            code = quick.main(["--directory", str(self.dest), "--length", "1",
                               "--model", "a", "--external", "c", "--tokenizer", "file",
                               "--native-profile", str(self.a), "--external-profile", str(self.c)]
                              + (["--smoke"] if smoke else []))
        report = json.loads((self.dest/"result.json").read_bytes())
        self.assertEqual(code, expected, report.get("reason"))
        self.digest = quick._hash(self.dest/"plan.json")
        self.assertEqual(report, quick.review(self.dest, self.digest))
        self.assertEqual(worker.call_count, 1 if smoke or change else 6)
        self.assertTrue(report["diagnostic_only"])
        self.assertFalse(report["optimization_accepted"])
        return report

    def test_six_workers_count_only_after_two_warmups(self):
        result = self.simulate()
        self.assertTrue(result["same_bits"] and result["complete"])
        self.assertEqual((result["generation_count"], result["measured_count"]), (252, 216))
        self.assertEqual(result["analysis"]["paired_rounds"], 72)
        self.assertLess(result["analysis"]["geomeans"]["A"]["ttft_ns"], 7000)
        self.assertFalse(quick.review(self.dest, "a"*64)["complete"])
        (self.dest/"003.json").write_text("{}")
        self.assertFalse(quick.review(self.dest, self.digest)["complete"])

    def test_smoke_checks_profiles_but_reports_no_estimate(self):
        result = self.simulate(smoke=True)
        self.assertNotIn("analysis", result)
        self.assertEqual((result["generation_count"], result["measured_count"]), (9, 3))
        with self.assertRaisesRegex(ValueError, "complete"):
            position.audit(self.dest, quick._hash(self.dest/"result.json"))

    def test_position_requires_replay_and_original_hash(self):
        self.simulate()
        digest = quick._hash(self.dest/"result.json")
        audit = position.audit(self.dest, digest)
        self.assertEqual(len(audit["processes"]), 6)
        self.assertTrue(audit["diagnostic_only"])
        self.assertFalse(audit["optimization_accepted"])
        with self.assertRaisesRegex(ValueError, "digest"):
            position.audit(self.dest, "a"*64)
        (self.dest/"002.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "complete"):
            position.audit(self.dest, digest)

    def test_creation_does_not_conflate_execution_or_include_warmups(self):
        rows = []
        for job in quick.stats.schedule():
            born = job["creation"]
            measured = [dict(arm=a, step_ns=[100_000]+[10_000_000*(1+born.index(a))]*55)
                        for order in job["rounds"] for a in order]
            rows.append(dict(creation=born, runs=[{}]*6+measured))
        data = position._describe(rows)
        self.assertAlmostEqual(data["by_creation"][0], 100)
        self.assertAlmostEqual(data["by_creation"][1], 50)
        self.assertAlmostEqual(data["third_vs_first_percent"], -200/3)
        self.assertEqual(data["decreasing_by_creation"], 6)
        for rate in data["by_execution"]:
            self.assertAlmostEqual(rate, 100/6**(1/3))
        for rates in data["by_arm_and_creation"].values():
            self.assertAlmostEqual(rates[2], 100/3)

    def test_warmup_drift_survives_resource_failure(self):
        def drift(data, entry):
            data["runs"][1]["logits_sha256"][-1] = "f"*64
            entry["gpu"]["errors"] = ["missing"]
            entry["returncode"] = 1
        result = self.simulate(change=drift, expected=1)
        self.assertFalse(result["same_bits"])
        self.assertIn("logits_sha256", result["reason"])

    def test_bad_round_not_replaced(self):
        result = self.simulate(change=lambda d, e: d["runs"][-1].update(round_index=0), expected=2)
        self.assertIn("round", result["reason"])

    def test_wrong_order_cannot_pass_even_after_new_report_hash(self):
        result = self.simulate(change=lambda d, e: d["creation"].reverse(), expected=2)
        self.assertIn("creation", result["reason"])

    def test_pdh_and_clock_must_follow_requests(self):
        result = self.simulate(change=lambda d, e: d["runs"][-1].update(end_ns=e["exited_ns"]), expected=2)
        self.assertIn("GPU", result["reason"])
