"""Offline CPU checks of the isolated GGUF → FP32 expert probe."""

from contextlib import redirect_stderr
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from aim_lang.weights.gguf import Tensor
from tools.qwen4 import probe_expert_gpu as probe


def block(typ):
    # One uniform nibble pair and a repeating high-bit mask per block.
    scales = [1, 2, 3, 4, 17, 34, 51, 60]
    minima = [5, 6, 7, 8, 24, 35, 44, 58]
    a = [scales[i] | ((scales[i+4] >> 4) << 6) for i in range(4)]
    b = [minima[i] | ((minima[i+4] >> 4) << 6) for i in range(4)]
    c = [(scales[i] & 15) | ((minima[i] & 15) << 4) for i in range(4, 8)]
    raw = struct.pack("<ee", .125, .25) + bytes(a+b+c)
    if typ == 13:
        raw += bytes([0b10010110]) * 32
    raw += bytes([0xA3]) * 128
    expected = []
    for i, (scale, minimum) in enumerate(zip(scales, minima, strict=True)):
        code = 10 if i % 2 else 3
        if typ == 13 and i in (1, 2, 4, 7):
            code += 16
        expected.extend([.125 * scale * code - .25 * minimum] * 32)
    return raw, np.asarray(expected, dtype="f4")


class ExpertProbeTests(unittest.TestCase):
    def test_graph_optimization_level_cpu_and_directml_profile(self):
        blob = probe.graph({key: np.eye(2, dtype="f4") for key in probe.ROLES}, True)
        default = probe.ort.SessionOptions().graph_optimization_level
        disabled = probe.ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        for flag, level in ((False, default), (True, disabled)):
            with self.subTest(disable_optimizations=flag):
                s = probe._session(blob, None, disable_optimizations=flag)
                self.assertEqual(s.get_session_options().graph_optimization_level, level)
                with patch.object(probe.gpu, "session", side_effect=RuntimeError("mock only")) as create:
                    with self.assertRaisesRegex(RuntimeError, "mock only"):
                        probe._session(blob, 0, disable_optimizations=flag)
                    create.assert_called_once_with(blob, 0, None, disable_optimizations=flag)
                    create.reset_mock()
                    with TemporaryDirectory() as tmp, self.assertRaisesRegex(RuntimeError, "mock only"):
                        probe._profile(blob, 0, {}, Path(tmp), disable_optimizations=flag)
                    self.assertIs(create.call_args.kwargs["disable_optimizations"], flag)

    def test_profile_cleanup_preserves_session_error_in_report_directory(self):
        events = []

        class LockedDirectory(TemporaryDirectory):
            def cleanup(self):
                super().cleanup()
                events.append("cleanup")
                raise PermissionError(32, "WinError 32")

        def fail(blob, device, prefix, *, disable_optimizations):
            self.assertEqual(prefix.parent.parent, folder)
            prefix.write_bytes(b"partial trace")
            events.append("session")
            raise RuntimeError("ORT session failed")

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with patch.object(probe.gpu, "TemporaryDirectory", LockedDirectory), \
                    patch.object(probe, "_session", fail), self.assertRaisesRegex(RuntimeError, "ORT session failed"):
                probe._profile(b"", 0, {}, folder)
            self.assertEqual(events, ["session", "cleanup"])
            self.assertEqual(list(folder.iterdir()), [])

    def test_scales_minimum_high_bits_and_layout(self):
        for typ in (12, 13):
            raw, row = block(typ)
            part = dict(shape=[2, 256], typ=typ)
            actual = probe.dequantize(raw*2, part)
            self.assertTrue(probe._equal(actual, np.stack((row, row))))
            self.assertTrue(actual.flags.c_contiguous)
            with self.assertRaises(ValueError):
                probe.dequantize(raw, part)
            with self.assertRaises(ValueError):
                probe.dequantize(raw, dict(shape=[2, 128], typ=typ))
        self.assertFalse(probe._equal(np.zeros(2, "f4"), -np.zeros(2, "f4")))

    def test_confirmed_ranges_only(self):
        f = BytesIO(b"....data")
        allowed = {(4, 4)}
        with self.assertRaises(ValueError):
            probe.read_part(f, allowed, 0, 4)
        self.assertEqual(f.tell(), 0)
        self.assertEqual(probe.read_part(f, allowed, 4, 4), b"data")
        with self.assertRaises(ValueError):
            probe.read_part(BytesIO(b"x"), allowed, 4, 4)

    def test_trace_selects_first_router_id_and_needs_three_hashes(self):
        traces, active, tensors = [], [], {}
        stride = 4096 * 144
        for i, role in enumerate(probe.ROLES):
            name = f"blk.0.ffn_{role}_exps.weight"
            tensors[name] = Tensor(name, 12, (2048, 512, 16), i*16*stride, 16*stride)
            traces.append(dict(op="MUL_MAT_ID", source=name, indices=[9, 3], stride=stride))
            active.append([0, (i*16 + 9)*stride, stride, "a"*64])

        def metadata(path, digest):
            if path.name.startswith("events"):
                return json.dumps(traces).encode()
            return b"\n".join(json.dumps(row).encode() for row in active)

        with patch.object(probe.verify, "verify_files", return_value=tensors), \
                patch.object(probe, "_pinned", metadata):
            _, _, info = probe.source(Path("."))
            self.assertEqual(info["index"], 9)
            self.assertEqual(info["projections"]["down"]["offset"], (2*16 + 9)*stride)
            active[-1][0] = 1  # correct offset but wrong shard
            with self.assertRaises(ValueError):
                probe.source(Path("."))

    def test_two_graphs_match_explicit_swiglu(self):
        weights = {"gate": np.array([[1, 2, 3], [4, 1, 1]], "f4"),
                   "up": np.array([[3, 1, 4], [1, 2, 1]], "f4"),
                   "down": np.array([[1, 2], [3, 4], [1, -2]], "f4")}
        x = np.array([[.5], [2], [-1]], "f4")
        g = weights["gate"] @ x
        expected = weights["down"] @ (g / (1 + np.exp(-g)) * (weights["up"] @ x))
        results = []
        for embedded in (True, False):
            session = probe._session(probe.graph(weights, embedded), None)
            y, _ = probe.trial(session, x, "embedded" if embedded else "ready_fp32",
                               {}, {}, weights, {})
            np.testing.assert_allclose(y, expected, rtol=2e-6)
            results.append(y)
        self.assertTrue(probe._equal(*results))

    def test_all_eight_embedded_subsets_match_explicit_swiglu(self):
        weights = {"gate": np.array([[1, 2, 3], [4, 1, 1]], "f4"),
                   "up": np.array([[3, 1, 4], [1, 2, 1]], "f4"),
                   "down": np.array([[1, 2], [3, 4], [1, -2]], "f4")}
        x = np.array([[.5], [2], [-1]], "f4")
        g = weights["gate"] @ x
        expected = weights["down"] @ (g / (1 + np.exp(-g)) * (weights["up"] @ x))
        self.assertEqual(probe.graph(weights, ()), probe.graph(weights, False))
        self.assertEqual(probe.graph(weights, probe.ROLES), probe.graph(weights, True))
        for mask in range(8):
            embedded = tuple(k for i, k in enumerate(probe.ROLES) if mask & (1 << i))
            with self.subTest(embedded=embedded):
                blob = probe.graph(weights, embedded)
                session = probe._session(blob, None)
                feed = {"x": x, **{k: weights[k] for k in probe.ROLES if k not in embedded}}
                self.assertEqual([port.name for port in session.get_inputs()], list(feed))
                self.assertEqual([w.name for w in probe.onnx.load_model_from_string(blob).graph.initializer],
                                 list(embedded))
                y, = session.run(None, feed)
                np.testing.assert_allclose(y, expected, rtol=2e-6)

    def test_fp64_reference_matches_per_sample_swiglu(self):
        weights = {"gate": np.array([[1, 2, 3], [4, 1, 1]], "f4"),
                   "up": np.array([[3, 1, 4], [1, 2, 1]], "f4"),
                   "down": np.array([[1, 2], [3, 4], [1, -2]], "f4")}
        samples = np.array([[.5, 2, -1], [-.3, .1, -.4]], "f4")[:, :, None]
        expected = []
        for x in samples.astype("f8"):
            gate = weights["gate"] @ x
            expected.append(weights["down"] @ (gate / (1 + np.exp(-gate)) * (weights["up"] @ x)))
        result = probe.fp64_reference(weights, samples)
        self.assertEqual(result.shape, (2, 3, 1))
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_allclose(result, expected, rtol=1e-14)

    def test_fp64_errors_and_zero_reference(self):
        ref = np.array([3, 4], "f8").reshape(2, 1, 1)
        out = np.array([3, 2], "f4").reshape(ref.shape)
        errors = probe.fp64_errors(ref, out)
        self.assertEqual(errors, dict(max_abs=2., rms_error=np.sqrt(2.),
                                      rms_reference=np.sqrt(12.5), relative_rms=.4))
        errors = probe.fp64_errors(np.zeros_like(ref), ref.astype("f4"))
        self.assertEqual(errors, dict(max_abs=4., rms_error=np.sqrt(12.5),
                                      rms_reference=0., relative_rms=None))

    def test_hybrid_report_counts_independent_inputs_once(self):
        rng = np.random.default_rng(2505)
        weights = {k: rng.normal(size=(4, 4)).astype("f4") for k in probe.ROLES}
        samples = rng.uniform(-0.25, 0.25, (16, 4, 1)).astype("f4")
        with patch.object(probe, "_session", wraps=probe._session) as new_session:
            variants = probe.hybrid_checks(weights, samples, None, None)
        self.assertEqual(new_session.call_count, 10)
        self.assertEqual(len(variants), 8)
        self.assertEqual(len({v["graph_sha256"] for v in variants}), 8)
        self.assertEqual(variants[0]["different"], 0)
        self.assertEqual(variants[-1]["dynamic"], list(probe.ROLES))
        rms = np.sqrt(np.mean(probe.fp64_reference(weights, samples) ** 2))
        for i, variant in enumerate(variants):
            errors = variant["vs_fp64"]
            self.assertEqual(set(errors), {"max_abs", "rms_error", "rms_reference", "relative_rms"})
            self.assertAlmostEqual(errors["rms_reference"], rms)
            self.assertAlmostEqual(errors["relative_rms"], errors["rms_error"] / rms)
            self.assertLessEqual(errors["rms_error"], errors["max_abs"])
            if i in (0, 7):
                self.assertEqual(variant["repeat"], dict(different=0, output_sha256=variant["output_sha256"]))
            else:
                self.assertNotIn("repeat", variant)
            self.assertEqual(variant["compared"], samples.size)
            self.assertEqual(variant["fixed_weight_bytes"] + variant["input_weight_bytes"], 192)
            self.assertEqual(variant["different"] == 0,
                             variant["output_sha256"] == variants[0]["output_sha256"])
            self.assertIsNone(variant["kernels"])

    def test_hybrid_reports_fp64_errors_even_when_outputs_change(self):
        weights = {k: np.zeros((1, 1), "f4") for k in probe.ROLES}
        samples = np.ones((2, 1, 1), "f4")

        class Fake:
            def __init__(self, value):
                self.value = value

            def run(self, names, feed):
                return [feed["x"] * self.value]

        with patch.object(probe, "_session", side_effect=[Fake(i) for i in range(10)]):
            variants = probe.hybrid_checks(weights, samples, None, None)
        for i, variant in zip((0, 2, 3, 4, 5, 6, 7, 8), variants):
            self.assertEqual(variant["different"], samples.size if i else 0)
            self.assertEqual(variant["vs_fp64"], dict(max_abs=i, rms_error=i,
                                                      rms_reference=0., relative_rms=None))
        for variant, i in ((variants[0], 1), (variants[-1], 9)):
            self.assertEqual(variant["repeat"], dict(different=samples.size,
                                                     output_sha256=sha256(samples * i).hexdigest()))

    def test_trial_separates_load_dequant_and_verification(self):
        raw, row = block(12)
        weights = {k: row.reshape(1, -1) for k in probe.ROLES}
        original = {k: raw for k in probe.ROLES}
        info = {"projections": {k: dict(shape=[1, 256], typ=12) for k in probe.ROLES}}
        x = np.ones((1, 1), "f4")
        class Fake:
            def run(self, names, feed):
                return [feed["x"]]
        with patch.object(probe, "load", return_value=original), \
                patch.object(probe, "perf_counter_ns", side_effect=[1, 11, 51, 71, 91]):
            _, times = probe.trial(Fake(), x, "direct", {"direct": object()}, info,
                                   weights, original)
        self.assertEqual(times, dict(stream_ns=10, dequant_ns=40, ort_host_io_ns=20,
                                     total_ns=70, check_ns=20))
        with patch.object(probe, "load", return_value=original):
            with self.assertRaisesRegex(ValueError, "Changed projection"):
                probe.trial(Fake(), x, "direct", {"direct": object()}, info, weights,
                            {**original, "gate": b""})

    def test_resident_builds_once_and_rejects_changed_reference(self):
        raw, row = block(12)
        original = {k: raw * 256 for k in probe.ROLES}
        reference = {k: np.tile(row, (256, 1)) for k in probe.ROLES}
        info = {"projections": {k: dict(shape=[256, 256], typ=12) for k in probe.ROLES}}
        embedded = probe.graph(reference, True)
        with patch.object(probe, "ExpertStream") as create, \
                patch.object(probe, "load", return_value=original) as load, \
                patch.object(probe, "_session", wraps=probe._session) as new_session:
            s, setup = probe.build_resident(create, info, original, reference, embedded, None)
            self.assertEqual(setup["graph_sha256"], sha256(embedded).hexdigest())
            self.assertEqual(setup["fp32_weight_bytes"], 256*256*4*3)
            self.assertEqual(setup["setup_ns"], sum(setup[k+"_ns"] for k in
                              ("stream", "dequant", "build", "verify", "session")))
            x = np.full((256, 1), 0.001, "f4")
            for _ in range(3):
                result, t = probe.trial(s, x, "resident", {}, info, reference, original)
                self.assertTrue(np.isfinite(result).all())
                self.assertEqual((t["stream_ns"], t["dequant_ns"]), (0, 0))
            load.assert_called_once()
            new_session.assert_called_once()
            with self.assertRaisesRegex(ValueError, "identical"):
                probe.build_resident(create, info, original, reference, embedded+b"x", None)
            new_session.assert_called_once()

    def test_ulp_order_and_relative_errors_at_signed_zero(self):
        tiny = np.finfo(np.float32).smallest_subnormal
        one = np.float32(1)
        above = np.nextafter(one, np.float32(2))
        stats = {}
        ref = np.array([0., -0., 1., -1., -tiny], dtype="f4")
        out = np.array([-0., tiny, above, -above, tiny], dtype="f4")
        probe.update_errors(stats, ref, out)
        self.assertEqual(stats["max_ulp"], 2)
        self.assertEqual(stats["max_relative_nonzero"], 2)
        self.assertEqual(stats["max_absolute"], float(above - one))
        self.assertEqual(stats["nonzero_for_zero"], 1)
        probe.update_errors(stats, ref, ref)
        self.assertEqual(stats["max_ulp"], 2)
        self.assertEqual(stats["nonzero_for_zero"], 1)
        self.assertFalse(probe._equal(ref[:1], out[:1]))

    def test_stream_direct_and_memory_return_verified_bytes(self):
        data, allowed, tensors, parts, pins = BytesIO(), {}, {}, {}, {}
        for role, typ in zip(probe.ROLES, (12, 12, 13), strict=True):
            raw = block(typ)[0] * 4096
            name = f"blk.0.ffn_{role}_exps.weight"
            offset, n = data.tell(), len(raw)
            data.write(raw)
            tensors[name] = Tensor(name, typ, (2048, 512, 1), offset, n)
            allowed[offset, n] = pins[name, 0] = sha256(raw).hexdigest()
            parts[role] = dict(name=name, size=n)
        capacity = data.tell()
        def reader(offset, size):
            return probe.read_part(data, allowed, offset, size)
        for budget in (0, capacity):
            with probe.ExpertStream(tensors, mode="direct", memory_bytes=budget, workers=1,
                                    read_range=reader, digests=pins) as stream:
                info = dict(index=0, projections=parts)
                self.assertEqual(probe.load(stream, info), probe.load(stream, info))
                self.assertEqual(stream.stats()["hits"], 3 if budget else 0)
                self.assertEqual(stream.stats()["source_bytes"], capacity if budget else 2*capacity)

    def test_existing_report_stops_before_reading_sample(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe.json"
            path.write_bytes(b"keep")
            with redirect_stderr(StringIO()), patch.object(probe, "source") as load, \
                    self.assertRaises(SystemExit) as exc:
                probe.main([tmp, "--report", str(path)])
            self.assertEqual(exc.exception.code, 2)
            load.assert_not_called()
            self.assertEqual(path.read_bytes(), b"keep")
