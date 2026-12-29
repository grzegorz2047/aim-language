"""Synthetic native DirectML runs and profile receipts, without a model."""

from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from tools.qwen4 import compare_smol_reference as audit


def report(mode, *, steps=4, original=False):
    capture = mode.endswith("capture")
    settings = audit._settings(0, False)
    if capture:
        settings["session_config"]["ep.dml.enable_graph_capture"] = "1"
    flags = []

    def run(n, first=1000, later=1000):
        return dict(run_id=uuid4().hex, prompt_ids=[19556]+[28]*(n-1), tokens=list(range(steps)),
                    logits_sha256=[f"{n+i:064x}" for i in range(steps)], step_ns=[first]+[later]*(steps-1),
                    metrics=dict(ttft_ns=first, p50_step_ns=later, p95_step_ns=later,
                                 elapsed_ns=first+(steps-1)*later, decode_tokens_s=1e9/later))

    cases = []
    for n in (1, 32, 200):
        flags.extend([True]*steps)
        if capture:
            flags.extend([n > 1]+[False]*(steps-1))
        runs = [run(n, 5 if mode == "fixed" else 10, cost if capture else 20)
                for cost in (99, 5, 6)]
        cases.append(dict(length=n, warmup=run(n), runs=runs,
                          medians={k: median(r["metrics"][k] for r in runs) for k in runs[0]["metrics"]}))
    count = sum(flags)+int(capture)
    placed = dict(heavy_on_gpu=True, gpu_every_step=True, cpu_compute={}, cpu_heavy={}, cpu_copies={},
                  cpu_shape={}, gpu_kernels_per_step=[1]*count, gpu_compute_or_fused_per_step=[1]*count,
                  gpu_ops={"DmlFusedNode_0": count})
    r = dict(complete=True, optimization_accepted=False, mode=mode, model_sha256=audit.MODEL,
             tokenizer_sha256=audit.TOKENIZER, provider=audit.gpu.PROVIDER, device=0, settings=settings,
             ort="1.24.4", capacity=256, fixed_kv=256 if mode.startswith("fixed") else None,
             capture_requested=capture, capture_verified=capture, steps=steps, repeats=3,
             first=32, first_request=run(32), placement=placed, cases=cases)
    if not original:
        r["stable_io"] = True
        counts = [int(f) for f in flags]
        if capture:
            counts[steps] = 1
        placed.update(node_counts=counts, controls=flags, runs_without_nodes=len(flags)-count)
    return r


def suite():
    return [report(m) for m in audit.probe.MODES]


class CompareReferenceTests(unittest.TestCase):
    def test_external_profile_and_native_cpu_io_cannot_be_substituted(self):
        baseline = report("capture")
        candidate = dict(report("capture"), source_kind="external", layout={"sha256": "a"*64})
        audit._screen(candidate, baseline, set(), False, external_sha256="a"*64)
        with self.assertRaises(ValueError):
            audit._screen(candidate, baseline, set(), False, external_sha256="b"*64)
        with self.assertRaises(ValueError):
            audit.compare(suite(), original=report("default"))

    def test_resident_candidate_requires_a_distinct_native_control(self):
        baseline = report("capture")
        candidate = dict(report("capture"), source_kind="resident-archive")
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"control.json"
            path.write_text(json.dumps(baseline), encoding="utf8")
            check = audit.probe.check_control(candidate, path)
            self.assertEqual(check["matched_runs"], 13)
            self.assertTrue(check["same_bits"])
            candidate["cases"][1]["runs"][-1]["logits_sha256"][0] = "f"*64
            with self.assertRaisesRegex(ValueError, "differs"):
                audit.probe.check_control(candidate, path)
            path.write_text(json.dumps(dict(baseline, source_kind="resident-archive")), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                audit.probe.check_control(candidate, path)
        controls = suite()
        controls[1]["source_kind"] = "resident-archive"
        with self.assertRaises(ValueError):
            audit.compare(controls)

    def test_warm_medians_per_endpoint_with_ties_and_optional_longer_control(self):
        series = suite()
        baseline = audit.compare(series)
        compared = audit.compare(series[::-1], original=report("default", steps=7, original=True))
        self.assertEqual(compared["rows"], baseline["rows"])
        self.assertEqual((compared["checked_runs"], baseline["checked_runs"]), (65, 52))
        self.assertFalse(compared["optimization_accepted"])
        for row in compared["rows"]:
            self.assertEqual(row["fastest"]["ttft_ns"], ["fixed"])
            self.assertEqual(row["fastest"]["decode_tokens_s"], ["capture", "fixed-capture"])
            self.assertEqual(row["decode_tokens_s_reference"], 1e9/6)
            self.assertNotIn("original", row["medians"])

    def test_reject_incomplete_configuration_and_false_replay_evidence(self):
        for key, bad in (("capture_verified", False), ("capture_requested", False), ("stable_io", False),
                         ("settings", {}), ("complete", False), ("error", None), ("model_sha256", "d"*64),
                         ("tokenizer_sha256", "?"), ("ort", "other"), ("fixed_kv", 256)):
            reports = suite()
            reports[2][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.compare(reports)
        for field in ("control", "recording", "missing", "compute"):
            reports = suite()
            p = reports[2]["placement"]
            if field == "control":
                p["controls"][0] = False
            elif field == "recording":
                p["node_counts"][4:6] = [0, 1]
            elif field == "missing":
                p["node_counts"][0] = 0
            else:
                p["cpu_compute"]["MatMul"] = 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.compare(reports)

    def test_reject_drift_in_cold_warm_repeated_and_original_runs(self):
        for part in ("cold", "warm", "timed", "original", "prefix"):
            reports = suite()
            source = report("default", steps=6, original=True)
            case = reports[1]["cases"][1]
            if part == "cold":
                reports[1]["first_request"]["tokens"][0] += 1
            elif part == "warm":
                case["warmup"]["prompt_ids"][-1] += 1
            elif part == "timed":
                case["runs"][-1]["logits_sha256"][-1] = "c"*64
            else:
                target = source if part == "original" else reports[3]
                other = target["cases"][-1]
                for run in (other["warmup"], *other["runs"]):
                    run["logits_sha256"][0] = "f"*64
            with self.subTest(part=part), self.assertRaises(ValueError):
                audit.compare(reports, original=source)

    def test_reject_reused_ids_and_fabricated_rates_or_medians(self):
        for field in ("id", "metrics", "medians"):
            reports = suite()
            case = reports[-1]["cases"][-1]
            if field == "id":
                case["warmup"]["run_id"] = reports[1]["first_request"]["run_id"]
            elif field == "metrics":
                case["runs"][1]["step_ns"][-1] += 1
            else:
                case["medians"]["decode_tokens_s"] *= 2
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.compare(reports)
        with self.assertRaises(ValueError):
            audit.compare(suite()[:-1])

    def test_memory_instrumentation_is_not_a_timing_reference(self):
        reports = suite()
        reports[1]["memory_stages"] = {}
        with self.assertRaises(ValueError):
            audit.compare(reports)

    def test_atomic_cli(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()):
            paths = [Path(tmp)/f"{i}.json" for i in range(5)]
            for path, data in zip(paths, [*suite(), report("default", original=True)], strict=True):
                path.write_text(json.dumps(data), "utf8")
            output = Path(tmp)/"result.json"
            args = [*map(str, paths[:4]), "--original", str(paths[4]), "--output", str(output)]
            self.assertEqual(audit.main(args), 0)
            saved = output.read_bytes()
            self.assertTrue(json.loads(saved)["original_checked"])
            self.assertEqual(audit.main(args), 2)
            self.assertEqual(output.read_bytes(), saved)
