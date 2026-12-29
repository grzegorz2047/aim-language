"""Synthetic generation and placement evidence. No ORT session or model file."""

from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from uuid import UUID

import numpy as np

from tools.qwen4 import probe_smol_generation as smol


def events(n):
    profile = []
    for i in range(n):
        profile.append(dict(cat="Session", name="model_run", ts=i * 100, dur=90))
        for j, (name, op, provider) in enumerate((
                ("/model/attn_mask_reformat/Gather", "Gather", smol.CPU),
                ("copy", "MemcpyFromHost", smol.CPU),
                ("projection", "MatMul", smol.gpu.PROVIDER))):
            profile.append(dict(cat="Node", name=name + "_kernel_time", ts=i * 100 + j * 10,
                                dur=5, args=dict(provider=provider, op_name=op)))
    return profile


class Fake:
    def __init__(self, trace=None, drift=False):
        self.trace, self.drift = trace, drift
        self.calls = 0

    def run(self, names, feed):
        pos = self.calls % 3
        if (names != ["logits"] + [f"present.{i}.{r}" for i in range(30) for r in ("key", "value")]
                or len(feed) != 63 or feed["position_ids"].tolist() != [[pos]]
                or feed["input_ids"].tolist() != [[(19556, 1, 2)[pos]]]
                or feed["attention_mask"].tolist() != [[1] * (pos+1)]):
            raise AssertionError("Unexpected token or attention state")
        for name in ("input_ids", "position_ids", "attention_mask"):
            if feed[name].dtype != np.int64:
                raise AssertionError("Wrong ID dtype")
        for i, key in enumerate(smol.STATE):
            cached = feed["past_key_values." + key]
            if cached.shape != (1, 3, pos, 64) or cached.dtype != np.float32 or not np.all(cached == i):
                raise AssertionError("Invalid incoming cache")
        logits = np.zeros((1, 1, smol.VOCAB), "f4")
        logits[0, 0, pos + 1] = 3.
        if self.drift and self.calls >= 6:
            logits[0, 0, 4] = -0.
        self.calls += 1
        return [logits] + [np.full((1, 3, pos + 1, 64), i, "f4") for i in range(60)]

    def end_profiling(self):
        path = self.trace.with_suffix(".json")
        path.write_text(json.dumps(events(self.calls)), encoding="utf-8")
        return str(path)


class GenerationTests(unittest.TestCase):
    def test_run_id_and_wall_clock_recorded_before_probe(self):
        starts = [1700000000000000000, 1700000000000000001]
        seen = []

        def fake_probe(*args, diagnostics, **kwargs):
            seen.append((diagnostics["run_id"], diagnostics["started_ns"]))
            return dict(same_tokens=True, same_logits=True, placement={"heavy_on_gpu": True})

        with tempfile.TemporaryDirectory() as tmp, patch.object(smol, "probe", fake_probe), \
                patch.object(smol.time, "time_ns", side_effect=starts):
            for i, start in enumerate(starts):
                path = Path(tmp) / f"report{i}.json"
                self.assertEqual(smol.main(["--model", "unused", "--output", str(path)]), 0)
                report = json.loads(path.read_text("utf8"))
                identifier = UUID(report["run_id"])
                self.assertEqual(identifier.version, 4)
                self.assertEqual((identifier.hex, start), seen[i])
                self.assertEqual(report["started_ns"], start)
        self.assertNotEqual(seen[0][0], seen[1][0])

    def test_write_failure_returns_two(self):
        data = dict(same_tokens=True, same_logits=True, placement={"heavy_on_gpu": True})
        with tempfile.TemporaryDirectory() as tmp, patch.object(smol, "probe", return_value=data), \
                patch.object(smol, "write_report", side_effect=FileExistsError("race")), \
                redirect_stderr(StringIO()) as errors:
            path = Path(tmp) / "generation.json"
            self.assertEqual(smol.main(["--model", "unused", "--output", str(path)]), 2)
            self.assertIn("race", errors.getvalue())

    def test_dml_buffers_are_distinct_per_role_and_identical_between_ports(self):
        sessions = Mock()
        bindings = [Mock() for _ in range(3)]
        sessions.io_binding.side_effect = bindings
        arrays = []
        def allocate(a, name, device):
            self.assertEqual((a.shape, a.dtype, name, device), ((1, 3, 3, 64), np.float32, "dml", 1))
            self.assertFalse(a.any())
            arrays.append(object())
            return arrays[-1]
        for i, binding in enumerate(bindings):
            out = np.zeros((1, 1, smol.VOCAB), "f4")
            out[0, 0, i+1] = 1
            binding.get_outputs.return_value = [Mock(numpy=Mock(return_value=out))]
        with patch.object(smol.ort.OrtValue, "ortvalue_from_numpy", side_effect=allocate):
            run = smol._generate(sessions, 19556, 3, shared_device=1)
        self.assertEqual(run["tokens"], [1, 2, 3])
        self.assertEqual(len(arrays), 60)
        for i, binding in enumerate(bindings):
            feed = dict(call.args for call in binding.bind_cpu_input.call_args_list)
            self.assertEqual(feed["input_ids"].tolist(), [[(19556, 1, 2)[i]]])
            self.assertEqual(feed["attention_mask"].tolist(), [[1] * (i+1) + [0] * (2-i)])
            for fn, key in [(binding.bind_ortvalue_input, "past_key_values."),
                            (binding.bind_ortvalue_output, "present.")]:
                self.assertEqual([call.args for call in fn.call_args_list],
                                 [(key + name, a) for name, a in zip(smol.STATE, arrays)])

    def test_full_prefix_uses_only_last_position(self):
        class Prefix:
            def run(inner, names, feed):
                length = feed["input_ids"].shape[1]
                self.assertEqual(feed["input_ids"].tolist(), [[19556, 1, 2][:length]])
                self.assertEqual(feed["position_ids"].tolist(), [list(range(length))])
                self.assertEqual(feed["past_key_values.0.key"].shape[2], 0)
                out = np.zeros((1, length, smol.VOCAB), "f4")
                out[0, :-1, 8] = 10
                out[0, -1, length] = 1
                return [out] + [np.zeros((1, 3, length, 64), "f4")] * 60
        run = smol._generate(Prefix(), 19556, 3, full_prefix=True)
        self.assertEqual(run["tokens"], [1, 2, 3])
        with self.assertRaises(ValueError):
            smol._generate(Prefix(), 19556, 3, full_prefix=True, shared_device=0)

    def test_wrong_archive_never_opens_session(self):
        tokenizer = b'{"model":{"vocab":{"Hello":19556}}}'
        with tempfile.TemporaryDirectory() as tmp, patch.object(smol, "_session") as session, \
                patch.object(smol, "_read", return_value=tokenizer):
            p = Path(tmp) / "bad.aimon"
            p.write_bytes(b"not an archive")
            with self.assertRaises(ValueError):
                smol.probe(p, 0, 3, Path(tmp), archive=p)
            session.assert_not_called()

    def invoke(self, drift=False):
        tokenizer = json.dumps(dict(model=dict(vocab={"Hello": 19556, "A": 1, "B": 2, "C": 3}))).encode()
        sessions = []

        def create(blob, device, profile=None, *, fp32=False, no_meta=False):
            self.assertEqual((blob, device), (b"model", 7))
            sessions.append(Fake(profile, drift))
            return sessions[-1]

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "new.json"
            args = ["--model", "unused/model.onnx", "--output", str(output), "--steps", "3", "--device", "7"]
            times = [0, 10] + [n for _ in range(4) for n in (0, 40, 100, 120, 200, 220)]
            with (patch.object(smol, "_session", side_effect=create),
                  patch.object(smol, "_read", side_effect=[tokenizer, b"model"]),
                  patch.object(smol, "perf_counter_ns", side_effect=times)):
                code = smol.main(args)
            self.assertEqual([s.calls for s in sessions], [3, 9])
            self.assertIsNone(sessions[-1].trace)
            return code, json.loads(output.read_text("utf8"))

    def test_reset_kv_warm_up_then_time_two_repeats(self):
        code, result = self.invoke()
        self.assertEqual(code, 0)
        self.assertTrue(result["complete"] and result["same_logits"] and result["same_tokens"])
        self.assertFalse(result["optimization_accepted"])
        self.assertEqual(result["tokens"], [1, 2, 3])
        self.assertEqual(result["vocab_pieces"], ["A", "B", "C"])
        self.assertEqual(len(result["runs"]), 2)
        self.assertEqual(result["tokens_s"], 3e9 / 80)
        self.assertEqual(result["decode_tokens_s"], 2e9 / 40)
        self.assertEqual(result["placement"]["cpu_shape"], {"Gather": 3})
        self.assertEqual(result["placement"]["cpu_copies"], {"MemcpyFromHost": 3})
        self.assertTrue(result["placement"]["heavy_on_gpu"])

    def test_token_stability_does_not_hide_logit_bit_changes(self):
        code, result = self.invoke(drift=True)
        self.assertEqual(code, 1)
        self.assertTrue(result["same_tokens"])
        self.assertFalse(result["same_logits"])
        self.assertNotEqual(result["runs"][0]["logits_sha256"], result["runs"][1]["logits_sha256"])

    def test_cpu_attention_and_missing_or_unproven_gpu_work(self):
        profile = events(2)
        profile[-1]["args"] = dict(provider=smol.CPU, op_name="GroupQueryAttention")
        result = smol._placement(profile, 2)
        self.assertFalse(result["heavy_on_gpu"])
        self.assertEqual(result["cpu_heavy"], {"GroupQueryAttention": 1})
        self.assertEqual(result["gpu_kernels_per_step"], [1, 0])
        profile[-1]["args"] = dict(provider=smol.gpu.PROVIDER, op_name="Shape")
        self.assertFalse(smol._placement(profile, 2)["heavy_on_gpu"])
        profile[-1]["args"]["provider"] = "unknown"
        for invalid in ([], events(1), profile):
            with self.assertRaises(RuntimeError):
                smol._placement(invalid, 2)

    def test_reject_bad_logits_and_kv_before_next_token(self):
        for index in (0, 1, 60):
            class Broken(Fake):
                def run(self, names, feed):
                    outputs = super().run(names, feed)
                    outputs[index].fill(np.inf)
                    return outputs

            broken = Broken()
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "pos=0.*dtype=float32.*infs="):
                smol._generate(broken, 19556, 3)
            self.assertEqual(broken.calls, 1)

    def test_fp32_placement_settings_and_failure_diagnostics(self):
        opts = smol._settings(2, True)
        with (patch.object(smol.ort, "get_available_providers", return_value=[smol.gpu.PROVIDER]),
              patch.object(smol.ort, "InferenceSession") as create):
            create.return_value.get_providers.return_value = [smol.gpu.PROVIDER, smol.CPU]
            smol._session(b"x", 2, fp32=True)
            settings = create.call_args.kwargs
            self.assertEqual(settings["providers"], [(smol.gpu.PROVIDER, opts["dml_options"]), smol.CPU])
            self.assertEqual(opts["dml_options"]["disable_metacommands"], "false")
            options = settings["sess_options"]
            self.assertEqual(options.graph_optimization_level, smol.ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
            self.assertEqual(options.get_session_config_entry("ep.dml.disable_graph_fusion"), "1")
            self.assertEqual(options.get_session_config_entry("ep.dml.enable_graph_capture"), "0")
        failure = smol._invalid("next-token logits", 2, np.array([3., np.inf, np.nan, -2.], "f4"))
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(StringIO()):
            output = Path(tmp) / "failed.json"
            with patch.object(smol, "probe", side_effect=failure):
                code = smol.main(["--model", "unused/model.onnx", "--output", str(output),
                                  "--device", "2", "--fp32"])
            report = json.loads(output.read_text("utf8"))
        self.assertEqual(code, 2)
        self.assertEqual(report["settings"], opts)
        self.assertIn("pos=2 shape=(4,) dtype=float32 nans=1 infs=1", report["error"]["message"])
        self.assertIn("min_finite=-2.0 max_finite=3.0", report["error"]["message"])

    def test_bad_pins_and_existing_report_block_execution(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(smol, "_session") as session:
            path = Path(tmp) / "small"
            path.write_bytes(b"abc")
            for size, digest in ((3, "0"*64), (4, sha256(b"abc").hexdigest())):
                with self.assertRaises(ValueError):
                    smol._read(path, size, digest)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                smol.main(["--model", "missing", "--output", str(path)])
            self.assertEqual(path.read_bytes(), b"abc")
            session.assert_not_called()
