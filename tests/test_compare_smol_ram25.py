"""Synthetic ABBA blocks. No inference or Windows memory counters."""

from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.qwen4 import compare_smol_ram as audit


def reports():
    def run(n):
        return dict(tokens=[28, 198], logits_sha256=["a"*64, "b"*64],
                    step_ns=[2_000_000*n, 1_000_000*n])

    block = []
    for i, mode in enumerate(("native", "shared", "shared", "native")):
        native = mode == "native"
        size = 100 if native else 60
        gpu = {"MatMul": 2, "Transpose": 2} if native else {"MatMul": 2}
        block.append(dict(
            mode=mode, archive=False, feed=False, post=False, run_id=f"{i:032x}", started_ns=100+i*10,
            finished_ns=105+i*10,
            steps=2, repeats=2, provider=audit.gpu.PROVIDER, device=0, prompt_id=19556, ort="1.24.4",
            settings={"fp32": True}, layout=dict(sha256=audit.MODEL if native else "c"*64),
            complete=True, same_logits=True, same_tokens=True, tokens_s=999,
            placement=dict(gpu_ops=gpu, cpu_shape={"Shape": 2} if native else {}, cpu_copies={},
                           cpu_compute={}, cpu_heavy={}, gpu_every_step=True, heavy_on_gpu=True,
                           gpu_kernels_per_step=[len(gpu)]*2, gpu_compute_or_fused_per_step=[1, 1]),
            prepare_ns=size+2*i, session_ns=2*size+4*i, profiled=run(500), warmup=run(200),
            runs=[run(i+1), run(i+2)],
            memory=dict(final=dict(private_bytes=size, peak_working_set_bytes=size+50,
                                   peak_pagefile_bytes=size+10, gpu_shared_bytes=2*size))))
    return block


def bf16_reports(archive=False):
    block = reports()
    for q in block[1:3]:
        source = dict(sha256=audit.MODEL)
        if archive:
            source.update(exact=True, archive_sha256="e"*64, restored_sha256=audit.MODEL)
        cl = dict(device="Arc", driver="1.2", platform="Intel", device_type="GPU",
                  kernel_sha256="f"*64)
        q.update(mode="bf16-head", archive=archive, opencl_calls=dict(lookup=8, project=8),
                 layout=dict(graph_sha256="c"*64, source=source, table_shape=[576, 49152],
                             table_bytes=56623104, table_sha256="d"*64, external_count=210, opencl=cl))
    return block


class CompareRam(unittest.TestCase):
    def test_require_separate_intervals_and_distinct_shared_graph(self):
        for end in (None, 99, 100, 110, 115, True):
            block = reports()
            block[0]["finished_ns"] = end
            with self.subTest(end=end), self.assertRaises(ValueError):
                audit.compare(block)
        block = reports()
        for run in block[1:3]:
            run["layout"]["sha256"] = audit.MODEL
        with self.assertRaises(ValueError):
            audit.compare(block)

    def test_d3d11_head_needs_its_own_gpu_evidence(self):
        block = bf16_reports()
        for run in block[1:3]:
            run["mode"] = "d3d11-head"
            run["d3d11_calls"] = run.pop("opencl_calls")
            run["layout"].pop("opencl")
            run["layout"]["d3d11"] = dict(device_type="GPU", device="Intel Arc", platform="Direct3D 11",
                                             dll_sha256="7"*64)
        self.assertEqual(audit.compare(block)["B"]["d3d11_calls_per_report"]["project"], 8)
        for run in block[1:3]:
            run["layout"]["d3d11"]["dll_sha256"] = "x"
        with self.assertRaises(ValueError):
            audit.compare(block)

    def test_bf16_head_with_and_without_archive_requires_both_calls_for_every_step(self):
        for archive in (False, True):
            block = bf16_reports(archive)
            arm = audit.compare(block)["B"]
            self.assertEqual(arm["mode"], "bf16-head")
            self.assertEqual(arm["opencl_calls_per_report"], {"lookup": 8, "project": 8})
        for bad in (None, {}, {"lookup": 8}, {"lookup": 8, "project": 4},
                    {"lookup": 6, "project": 8}, {"lookup": 8, "project": 9},
                    {"lookup": 8., "project": 8}, {"lookup": 8, "project": 8, "extra": 1}):
            block = bf16_reports()
            block[2]["opencl_calls"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit.compare(block)
        block = bf16_reports()
        del block[1]["opencl_calls"]
        with self.assertRaises(ValueError):
            audit.compare(block)

    def test_bf16_head_validates_even_identically_bad_metadata_in_both_reports(self):
        for path, value in (("post", True), ("feed", True), ("layout.table_shape", [49152, 576]),
                            ("layout.table_bytes", 113246208), ("layout.table_sha256", "z"*64),
                            ("layout.external_count", 211), ("layout.graph_sha256", "none"),
                            ("layout.opencl", None), ("layout.opencl.kernel_sha256", ""),
                            ("layout.opencl.device_type", "CPU"), ("layout.opencl.device", " "),
                            ("layout.opencl.driver", 1), ("layout.opencl.platform", None),
                            ("layout.source.sha256", "d"*64), ("layout.source.exact", False)):
            block = bf16_reports(archive=True)
            *keys, field = path.split(".")
            for q in block[1:3]:
                for k in keys:
                    q = q[k]
                q[field] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                audit.compare(block)
        block = bf16_reports()
        block[2]["layout"]["opencl"]["device"] = "Other GPU"
        with self.assertRaises(ValueError):
            audit.compare(block)
        block = bf16_reports()
        for q in block:
            q["device"] = 1
        with self.assertRaises(ValueError):
            audit.compare(block)

    def test_priority_execution_order_must_match_across_both_arms(self):
        block = reports()
        for q in block[1:3]:
            q["settings"]["execution_order"] = "PRIORITY_BASED"
        with self.assertRaises(ValueError):
            audit.compare(block)
        for q in (block[0], block[3]):
            q["settings"]["execution_order"] = "PRIORITY_BASED"
        self.assertEqual(audit.compare(block)["settings"]["execution_order"], "PRIORITY_BASED")

    def test_pool_only_measured_runs_and_separate_memory_gauges(self):
        result = audit.compare(reports())
        self.assertEqual(result["checked_runs"], 16)
        self.assertTrue(result["same_logits"] and result["same_tokens"])
        self.assertFalse(result["optimization_accepted"])
        a, b = result["A"], result["B"]
        self.assertEqual((a["prepare_ns"], b["session_ns"]), (103, 126))
        self.assertEqual(a["tokens_s"], 250)
        self.assertEqual(a["decode_tokens_s"], 375)
        self.assertAlmostEqual(b["tokens_s"], 2000/9)
        self.assertEqual((a["private_bytes"], b["peak_working_set_bytes"]), (100, 110))
        self.assertEqual((a["peak_pagefile_bytes"], b["gpu_shared_bytes"]), (110, 120))
        self.assertEqual(result["delta_b_minus_a"]["gpu_shared_bytes"], -80)
        self.assertEqual(result["change_percent"]["private_bytes"], -40)

    def test_missing_gpu_counter_is_never_zero_or_an_estimate(self):
        block = reports()
        block[1]["memory"]["final"]["gpu_shared_bytes"] = None
        result = audit.compare(block)
        for key in ("B", "delta_b_minus_a", "change_percent"):
            self.assertIsNone(result[key]["gpu_shared_bytes"])
        self.assertEqual(result["B"]["private_bytes"], 60)

    def test_require_the_same_pinned_source_graph_and_archive_within_resident_arm(self):
        block = reports()
        for q in block[1:3]:
            q.update(mode="half", archive=True, post=True, layout=dict(
                graph_sha256="e"*64, source=dict(sha256=audit.MODEL, exact=True,
                                                archive_sha256="d"*64, restored_sha256=audit.MODEL)))
        self.assertEqual(audit.compare(block)["B"]["mode"], "half")
        for q in block[1:3]:
            q["layout"]["source"]["restored_sha256"] = "f"*64
        with self.assertRaises(ValueError):
            audit.compare(block)

    def test_validate_profile_warmup_and_each_run_against_other_arm(self):
        for index in range(4):
            for key, bad in (("tokens", [28, 197]), ("logits_sha256", ["b"*64]*2),
                             ("step_ns", [False, 1]), ("step_ns", [1])):
                block = reports()
                q = block[1]
                [q["profiled"], q["warmup"], *q["runs"]][index][key] = bad
                with self.subTest(index=index, key=key), self.assertRaises(ValueError):
                    audit.compare(block)

    def test_reject_order_settings_placement_or_layout_drift(self):
        for key, bad in (("run_id", f"{1:032x}"), ("started_ns", 101), ("mode", "native"),
                         ("layout", {"sha256": "f"*64}), ("repeats", 1), ("steps", 10),
                         ("device", 1), ("ort", "other"), ("settings", {"fp32": False}),
                         ("prompt_id", 5), ("complete", False), ("same_logits", False),
                         ("post", True), ("session_ns", 0)):
            block = reports()
            block[2][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.compare(block)
        for key, bad in (("cpu_shape", {"Shape": 1}), ("gpu_ops", {"Gemm": 2}),
                         ("gpu_compute_or_fused_per_step", [1, 0]), ("gpu_every_step", False)):
            block = reports()
            block[2]["placement"][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.compare(block)
        block = reports()
        for q in block:
            q["placement"]["cpu_compute"] = {"MatMul": 2}
        with self.assertRaises(ValueError):
            audit.compare(block)

    def test_cli_writes_new_report_only_after_validation(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()):
            paths = [Path(tmp) / f"{i}.json" for i in range(4)]
            for path, report in zip(paths, reports()):
                path.write_text(json.dumps(report), "utf8")
            output = Path(tmp) / "result.json"
            args = [*map(str, paths), "--output", str(output)]
            self.assertEqual(audit.main([args[1], *args[1:]]), 2)
            self.assertFalse(output.exists())
            self.assertEqual(audit.main(args), 0)
            saved = output.read_bytes()
            self.assertEqual(json.loads(saved), audit.compare(reports()))
            self.assertEqual(audit.main(args), 2)
            self.assertEqual(output.read_bytes(), saved)
