"""Synthetic controls for independent and comparable ABBA blocks."""

from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tests.test_compare_smol_ram25 import reports, bf16_reports, d3d11_reports
from tools.qwen4 import compare_smol_blocks as audit


def blocks(factory=reports):
    source = []
    for a, b in (([4, 4], [2, 2]), ([1, 1], [2, 2]), ([4, 2], [1, 4])):
        for q in factory():
            start = 100 + 4_000_000_000 * len(source)
            q.update(run_id=f"{len(source):032x}", started_ns=start, finished_ns=start+3_000_000_000)
            for run in q["runs"]:
                run["step_ns"] = a if q["mode"] == "native" else b
            source.append(q)
    return source


class CompareBlocks(unittest.TestCase):
    def test_audit_every_block_before_aggregation(self):
        for bad in ("proof", "size", "error", "duration"):
            source = blocks(lambda: d3d11_reports(mapped=True, image_archive=True))
            audit.compare(source)
            for q in source:
                if q["mode"] == "native":
                    continue
                if bad == "proof":
                    q["layout"]["source"]["exact"] = False
                elif bad == "size":
                    q["layout"]["mapped"]["bytes"] = 1
                elif bad == "error":
                    q["error"] = None
                else:
                    q["runs"][-1]["step_ns"][1] = 3_000_000_000
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit.compare(source)

    def test_cli_rejects_excessive_json_depth(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()) as err:
            path, out = Path(tmp)/"bad.json", Path(tmp)/"out.json"
            path.write_text("["*5000 + "]"*5000, encoding="utf8")
            self.assertEqual(audit.main([str(path)]*8 + ["--output", str(out)]), 2)
            self.assertNotIn("Traceback", err.getvalue())
            self.assertFalse(out.exists())

    def test_pool_six_processes_and_sum_start_components_before_median(self):
        source = blocks()
        for i, index in enumerate((0, 3, 4, 7, 8, 11)):
            q = source[index]
            q["prepare_ns"] = 11 if i >= 4 else 2
            q["session_ns"] = 14 if 2 <= i < 4 else 3
            q["profiled"]["step_ns"][0] = 17 if i < 2 else 5
            q["memory"]["final"].update(private_bytes=[1, 100, 2, 200, 3, 300][i],
                                        gpu_local_bytes=10+i, gpu_nonlocal_bytes=0,
                                        working_set_bytes=1000+i)
        result = audit.compare(source)
        a, b = (result["per_process_medians"][arm] for arm in "AB")
        self.assertEqual((a["prepare_ns"], a["session_ns"], a["first_step_ns"]), (2, 3, 5))
        self.assertEqual(a["measured_start_ns"], 21)
        self.assertEqual(a["private_bytes"], 51.5)
        self.assertEqual(result["summary"]["private_bytes"]["A"]["median"], 101)
        self.assertEqual((a["gpu_local_bytes"], a["gpu_nonlocal_bytes"]), (12.5, 0))
        self.assertEqual((a["working_set_bytes"], b["gpu_shared_bytes"]), (1002.5, 120))
        self.assertEqual((b["private_bytes"], b["peak_pagefile_bytes"], b["peak_working_set_bytes"]),
                         (60, 70, 110))

    def test_process_medians_require_each_sample_in_the_arm(self):
        source = blocks()
        for q in source:
            q["memory"]["final"]["gpu_local_bytes"] = 100
        del source[7]["memory"]["final"]["gpu_local_bytes"]
        source[10]["memory"]["final"]["gpu_shared_bytes"] = None
        medians = audit.compare(source)["per_process_medians"]
        self.assertIsNone(medians["A"]["gpu_local_bytes"])
        self.assertIsNone(medians["B"]["gpu_shared_bytes"])
        self.assertEqual(medians["B"]["gpu_local_bytes"], 100)
        self.assertEqual(medians["A"]["gpu_shared_bytes"], 200)
        for bad in (-1, 1.5, False):
            source[2]["memory"]["final"]["gpu_nonlocal_bytes"] = bad
            with self.assertRaisesRegex(ValueError, "gpu_nonlocal_bytes"):
                audit.compare(source)

    def test_paired_percentages_and_both_speeds_required(self):
        result = audit.compare(blocks())
        self.assertEqual((result["blocks"], result["checked_runs"]), (3, 48))
        self.assertFalse(result["optimization_accepted"])
        speed = result["summary"]["tokens_s"]
        self.assertEqual(speed["change_percent"]["min"], -50)
        self.assertEqual(speed["change_percent"]["max"], 100)
        self.assertAlmostEqual(speed["change_percent"]["median"], 20)
        self.assertEqual(speed["non_regressing_blocks"], 2)
        self.assertEqual(result["summary"]["decode_tokens_s"]["non_regressing_blocks"], 1)
        self.assertEqual(result["blocks_without_slowdown"], 1)
        self.assertEqual(result["per_block"][2]["change_percent"]["decode_tokens_s"], -50)

    def test_missing_memory_pairs_and_zero_baseline(self):
        source = blocks()
        source[1]["memory"]["final"]["gpu_shared_bytes"] = None
        for i in (4, 7):
            source[i]["memory"]["final"]["gpu_shared_bytes"] = 0
        summary = audit.compare(source)["summary"]
        gpu = summary["gpu_shared_bytes"]
        self.assertEqual(gpu["delta_b_minus_a"]["n"], 2)
        self.assertEqual(gpu["non_regressing_blocks"], 1)
        self.assertEqual(gpu["change_percent"], dict(n=1, median=-40, min=-40, max=-40))
        self.assertEqual(summary["private_bytes"]["non_regressing_blocks"], 3)

    def test_reject_incomplete_reordered_reused_or_individually_bad_blocks(self):
        source = blocks()
        for bad in ([], source[:4], source[:-1], source[4:]+source[:4]):
            with self.assertRaises(ValueError):
                audit.compare(bad)
        source[10]["run_id"] = source[1]["run_id"]
        with self.assertRaises(ValueError):
            audit.compare(source)
        source = blocks()
        for overlap in (0, 1):
            source[3]["finished_ns"] = source[4]["started_ns"] + overlap
            with self.assertRaises(ValueError):
                audit.compare(source)
        source = blocks()
        source[7]["warmup"]["tokens"][0] += 1
        with self.assertRaises(ValueError):
            audit.compare(source)

    def test_reject_drift_even_when_each_block_is_internally_consistent(self):
        for key in ("device", "ort", "settings", "placement", "layout", "tokens", "logits_sha256", "gpu"):
            source = blocks(reports if key == "device" else bf16_reports)
            for q in source[4:8]:
                if key == "device":
                    q[key] = 1
                elif key == "ort":
                    q[key] = "other"
                elif key == "settings":
                    q[key]["execution_order"] = "PRIORITY_BASED"
                elif key == "placement":
                    q[key]["cpu_shape"] = {"Shape": 4}
                elif key in ("tokens", "logits_sha256"):
                    for run in [q["profiled"], q["warmup"], *q["runs"]]:
                        run[key][-1] = 123 if key == "tokens" else "0"*64
                elif q["mode"] == "bf16-head":
                    if key == "layout":
                        q[key]["graph_sha256"] = "1"*64
                    else:
                        q["layout"]["opencl"]["device"] = "Other GPU"
            audit.single.compare(source[4:8])
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.compare(source)

    def test_cli_requires_four_sources_per_block_and_a_new_output(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()):
            paths = []
            for q in blocks()[:8]:
                path = Path(tmp) / (q["run_id"]+".json")
                path.write_text(json.dumps(q), "utf8")
                paths.append(str(path))
            out = Path(tmp) / "summary.json"
            args = [*paths, "--output", str(out)]
            self.assertEqual(audit.main(args[1:]), 2)
            self.assertFalse(out.exists())
            self.assertEqual(audit.main(args), 0)
            saved = out.read_bytes()
            self.assertEqual(json.loads(saved)["blocks"], 2)
            self.assertEqual(audit.main(args), 2)
            self.assertEqual(out.read_bytes(), saved)
