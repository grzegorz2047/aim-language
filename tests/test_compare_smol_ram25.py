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
            mode=mode, archive=False, feed=False, post=False, run_id=f"{i:032x}",
            started_ns=100+i*4_000_000_000, finished_ns=100+i*4_000_000_000+3_000_000_000,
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


def d3d11_reports(*, archive=False, mapped=False, image_archive=False, prefetch=False):
    def series(n):
        return dict(first_calls=n, calls=n, calls_per_step=[n])

    block = bf16_reports(archive)
    for q in block[1:3]:
        q["mode"] = "d3d11-head"
        q["d3d11_calls"] = q.pop("opencl_calls")
        layout = q["layout"]
        layout.pop("opencl")
        layout["d3d11"] = dict(device_type="GPU", device="Intel Arc", platform="Direct3D 11",
                               dll_sha256="7"*64)
        q["placement"].update(gpu_ops={"MatMul": 420, "GroupQueryAttention": 60},
                              gpu_kernels_per_step=[240, 240], gpu_compute_or_fused_per_step=[240, 240])
        q["dispatch"] = dict(dml_ops=dict(MatMul=series(210), GroupQueryAttention=series(30)),
                             dml_groups=dict(head_matmul=series(0)))
        if mapped:
            q["reference_file_checked"] = False
            layout.update(matrix_count=211, fp32_matrix_bytes=537919488, external_bytes=424673280,
                          table_fp32_bytes=113246208, resident_bytes=481296384, scale_bytes=0,
                          compact_count=1, graph_bytes=2433564)
            if image_archive:
                layout["source"].update(archive_sha256="e"*64, restored_sha256=audit.MODEL, exact=True,
                                        raw_bytes=540345794, packed_bytes=186367444, blocks=575, matrices=211,
                                        matrix_bytes=537919488, max_matrix_bytes=113246208, model_bytes=2413217)
            layout["mapped"] = dict(sha256="8"*64, bytes=483733504, alignment=4096,
                                    payload_bytes=481296384, padding_bytes=2697 if image_archive else 3030)
        if prefetch:
            layout["d3d11"]["prefetch"] = True
            q["prefetch"] = dict(combined=8, hits=4, misses=4, mismatches=0)
    return block


class CompareRam(unittest.TestCase):
    def test_require_separate_intervals_and_distinct_shared_graph(self):
        for end in (None, 99, 100, 4_000_000_100, 4_000_000_105, True):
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
        block = d3d11_reports()
        self.assertEqual(audit.compare(block)["B"]["d3d11_calls_per_report"]["project"], 8)
        for run in block[1:3]:
            run["layout"]["d3d11"]["dll_sha256"] = "x"
        with self.assertRaises(ValueError):
            audit.compare(block)

    def test_prefetch_counts_all_runs_including_profile_and_warmup(self):
        for mapped in (False, True):
            block = d3d11_reports(mapped=mapped, prefetch=True)
            arm = audit.compare(block)["B"]
            self.assertEqual(arm["prefetch_per_report"], block[1]["prefetch"])
            self.assertEqual(arm["d3d11_calls_per_report"], dict(lookup=8, project=8))
        for bad in (dict(combined=7), dict(hits=5, misses=3), dict(hits=3, misses=5),
                    dict(misses=3), dict(mismatches=1), dict(mismatches=False), dict(hits=4.)):
            block = d3d11_reports(prefetch=True)
            block[2]["prefetch"].update(bad)
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "prefetch"):
                audit.compare(block)
        for enabled in (False, True):
            block = d3d11_reports(prefetch=enabled)
            if enabled:
                del block[1]["prefetch"]
            else:
                block[1]["prefetch"] = dict(combined=8, hits=4, misses=4, mismatches=0)
            with self.assertRaisesRegex(ValueError, "prefetch"):
                audit.compare(block)

    def test_mapped_d3d11_needs_digest_and_size_and_excludes_archive(self):
        self.assertIn("mapped", audit.compare(d3d11_reports(mapped=True))["B"]["layout"])
        self.assertTrue(audit.compare(d3d11_reports(archive=True, prefetch=True))["B"]["archive"])
        with self.assertRaisesRegex(ValueError, "mapped"):
            audit.compare(d3d11_reports(archive=True, mapped=True))
        for bad in (None, {}, dict(sha256="?", bytes=1), dict(sha256="1"*64, bytes=0),
                    dict(sha256="1"*64, bytes=True)):
            block = d3d11_reports()
            for q in block[1:3]:
                q["layout"]["mapped"] = bad
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "mapped"):
                audit.compare(block)

    def test_validate_entire_image_even_when_both_reports_share_the_same_bad_metadata(self):
        self.assertIn("mapped", audit.compare(d3d11_reports(mapped=True, image_archive=True))["B"]["layout"])
        for path, bad in (("source.exact", False), ("source.exact", 1), ("source.archived", True),
                          ("source.restored_sha256", "9"*64), ("source.archive_sha256", "?"),
                          ("source.blocks", 1), ("source.blocks", 65537), ("source.packed_bytes", 1),
                          ("source.matrix_bytes", 537919487), ("source.max_matrix_bytes", 1),
                          ("source.matrices", 210), ("source.raw_bytes", 540345795), ("source.model_bytes", 0),
                          ("external_bytes", 424673279), ("resident_bytes", 481296385),
                          ("scale_bytes", False), ("compact_count", True), ("graph_bytes", 2433563),
                          ("matrix_count", 210), ("fp32_matrix_bytes", 537919489),
                          ("mapped.bytes", 1), ("mapped.bytes", 483733505), ("mapped.payload_bytes", -5),
                          ("mapped.alignment", 1024), ("mapped.padding_bytes", 2698)):
            block = d3d11_reports(mapped=True, image_archive=True)
            for q in block[1:3]:
                m = q["layout"]
                *prefix, field = path.split(".")
                for k in prefix:
                    m = m[k]
                m[field] = bad
            with self.subTest(path=path, bad=bad), self.assertRaisesRegex(ValueError, "mapped"):
                audit.compare(block)
        for key in ("mapped", "source", "graph_bytes"):
            block = d3d11_reports(mapped=True)
            for q in block[1:3]:
                del q["layout"][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.compare(block)

    def test_reject_error_and_all_nonoverlapping_times_must_fit_process_lifetime(self):
        for error in (None, "", {"message": "failed"}):
            block = reports()
            block[0]["error"] = error
            with self.assertRaises(ValueError):
                audit.compare(block)
        for index in range(6):
            block = reports()
            q = block[-1]
            parts = (q["profiled"], q["warmup"], *q["runs"])
            total = q["prepare_ns"] + q["session_ns"] + sum(sum(r["step_ns"]) for r in parts)
            q["finished_ns"] = q["started_ns"] + total
            audit.compare(block)
            if index < 2:
                q[("prepare_ns", "session_ns")[index]] += 1
            else:
                parts[index-2]["step_ns"][1] += 1
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "duration"):
                audit.compare(block)

    def test_cli_deep_json_reports_error_without_traceback_or_publication(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()) as err:
            path, out = Path(tmp)/"bad.json", Path(tmp)/"out.json"
            path.write_text("["*5000 + "]"*5000, encoding="utf8")
            self.assertEqual(audit.main([str(path)]*4 + ["--output", str(out)]), 2)
            self.assertNotIn("Traceback", err.getvalue())
            self.assertFalse(out.exists())

    def test_d3d11_uses_only_transformer_body_in_directml_at_every_step(self):
        for key in ("MatMul", "GroupQueryAttention", "head_matmul"):
            block = d3d11_reports()
            section = "dml_ops" if key != "head_matmul" else "dml_groups"
            sample = block[1]["dispatch"][section][key]
            sample["first_calls"] += 1
            if key != "head_matmul":
                sample["calls"] -= 1
                sample["calls_per_step"][0] -= 1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                audit.compare(block)
        block = d3d11_reports()
        for q in block[1:3]:
            q["placement"].update(gpu_ops={"MatMul": 422, "GroupQueryAttention": 60},
                                  gpu_kernels_per_step=[241, 241], gpu_compute_or_fused_per_step=[241, 241])
        with self.assertRaisesRegex(ValueError, "placement"):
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
