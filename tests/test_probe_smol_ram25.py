"""SmolLM2 RAM probe with fake ORT bindings, counters and profile events."""

from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.qwen4 import probe_smol_ram as ram


class SmolRamTests(unittest.TestCase):
    def test_only_first_step_matrix_cast_dispatches(self):
        events = [dict(cat="Session", name="model_run", ts=0, dur=20)]
        for ts, op, name in [(12, "Cast", "aim/b.cast"), (4, "Cast", "aim/table.rows.cast"),
                             (8, "MatMul", "m"), (2, "Cast", "aim/a.cast"), (23, "Cast", "aim/other.cast")]:
            events.append(dict(cat="Node", name=name + "_kernel_time", ts=ts, dur=1,
                               args=dict(op_name=op, provider=ram.smol.gpu.PROVIDER)))
        data = ram.order(events)
        self.assertEqual((data["weight_casts"], data["before_first_matmul"]), (2, 1))
        self.assertEqual([x["matmuls_before"] for x in data["casts"]], [0, 1])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "tiny.onnx"
        self.model.write_bytes(b"synthetic graph")
        self.digest = sha256(self.model.read_bytes()).hexdigest()

    def argv(self, mode, path, *flags):
        return [mode, "--model", str(self.model), "--output", str(path), *flags]

    def invoke(self, *, feed=False, drift=None, cpu=False, priority=False):
        path = self.root / f"{feed}-{drift}-{cpu}.json"
        archive = self.root / "tiny.aimon"
        flags = ["--fp32", "--device", "2", "--steps", "2", "--repeats", "3",
                 "--archive", str(archive), "--post"]
        if feed:
            flags.append("--feed")
        if priority:
            flags.append("--priority")
        model = b"synthetic resident graph"
        weight = object()
        matrices = {"mat.resident": weight}
        options, session = Mock(), Mock()
        session.get_providers.return_value = [ram.smol.gpu.PROVIDER]
        bindings = []

        def bind():
            index = len(bindings)
            binding = Mock()
            bindings.append(binding)

            def outputs():
                position = binding.get_outputs.call_count - 1
                y = np.zeros((1, 1, 8), np.float32)
                y[0, 0, position + 1] = 2
                if drift == "warm_logits" and index == 1 and position == 1:
                    y[0, 0, 0] = -0.0
                if drift == "last_token" and index == 4 and position == 1:
                    y[0, 0, 7] = 3
                return [SimpleNamespace(numpy=lambda: y)]

            binding.get_outputs.side_effect = outputs
            return binding

        def finish():
            trace = Path(options.profile_file_prefix).with_suffix(".json")
            events = []
            for step in (0, 1):
                provider = ram.smol.CPU if cpu and step else ram.smol.gpu.PROVIDER
                events.append(dict(cat="Session", name="model_run", ts=step * 100, dur=50))
                events.append(dict(cat="Node", name="mat_kernel_time", ts=step * 100 + 5, dur=10,
                                   args=dict(op_name="MatMul", provider=provider)))
            trace.write_text(json.dumps(events), encoding="utf8")
            return str(trace)

        session.io_binding.side_effect = bind
        session.end_profiling.side_effect = finish
        samples = [dict(pid=123, private_bytes=i, gpu_shared_bytes=None) for i in range(7)]
        # Profile and warmup run at different speeds from the three measured runs.
        ticks = [t for ns in (900, 700, 100, 300, 200) for t in (0, ns, ns, 2 * ns)]
        with (patch.object(ram, "build", return_value=(model, matrices, {"count": 1})) as build,
              patch.object(ram, "snapshot", side_effect=samples) as snapshot,
              patch.object(ram, "clocks", side_effect=[10, 30, 40, 90]),
              patch.object(ram.gc, "collect"),
              patch.object(ram.smol, "STATE", ["0.key", "0.value"]),
              patch.object(ram.smol, "VOCAB", 8),
              patch.object(ram.smol, "perf_counter_ns", side_effect=ticks),
              patch.object(ram.ort, "SessionOptions", return_value=options),
              patch.object(ram.ort, "get_available_providers", return_value=[ram.smol.gpu.PROVIDER]),
              patch.object(ram.ort, "InferenceSession", return_value=session) as create,
              patch.object(ram.ort.OrtValue, "ortvalue_from_numpy", side_effect=lambda *a: object())):
            code = ram.main(self.argv("half", path, *flags))
        build.assert_called_once_with(self.model, "half", 2, archive=archive, external=not feed, post=True)
        create.assert_called_once()
        if priority:
            self.assertEqual(options.execution_order, ram.ort.ExecutionOrder.PRIORITY_BASED)
        else:
            self.assertNotIn("execution_order", vars(options))
        self.assertEqual(create.call_args.args[0], model)
        session.end_profiling.assert_called_once_with()
        self.assertEqual(len(bindings), 5)
        self.assertEqual(snapshot.call_count, 7)
        if feed:
            options.add_external_initializers.assert_not_called()
        else:
            options.add_external_initializers.assert_called_once_with(["mat.resident"], [weight])
        for binding in bindings:
            calls = [c.args for c in binding.bind_ortvalue_input.call_args_list if c.args[0] == "mat.resident"]
            self.assertEqual(calls, [("mat.resident", weight)] if feed else [])
        return code, json.loads(path.read_text("utf8"))

    def test_priority_dispatch_is_explicit_in_session_and_comparison_settings(self):
        code, result = self.invoke(priority=True)
        self.assertEqual(code, 0)
        self.assertEqual(result["settings"]["execution_order"], "PRIORITY_BASED")

    def test_external_initializers_and_feed_are_mutually_exclusive(self):
        for feed in (False, True):
            with self.subTest(feed=feed):
                code, result = self.invoke(feed=feed)
                self.assertEqual(code, 0)
                self.assertTrue(result["complete"] and result["same_logits"] and result["same_tokens"])
                self.assertFalse(result["optimization_accepted"])
                self.assertIs(result["feed"], feed)
                self.assertNotIn("execution_order", result["settings"])
                self.assertTrue(result["post"] and result["archive"])
                self.assertEqual((result["prepare_ns"], result["session_ns"]), (20, 50))
                self.assertEqual((result["tokens_s"], result["decode_tokens_s"]), (5e6, 5e6))
                self.assertEqual(len(result["runs"]), 3)
                names = ["start", "prepared", "session", "first", "warm", "final"]
                self.assertEqual([result["memory"][k]["private_bytes"] for k in names], list(range(1, 7)))
                self.assertIsNone(result["memory"]["final"]["gpu_shared_bytes"])

    def test_drift_in_warmup_or_last_repeat_and_cpu_work_return_one(self):
        for drift, cpu, tokens, logits in (("warm_logits", False, True, False),
                                            ("last_token", False, False, False),
                                            (None, True, True, True)):
            with self.subTest(drift=drift, cpu=cpu):
                code, result = self.invoke(drift=drift, cpu=cpu)
                self.assertEqual(code, 1)
                self.assertTrue(result["complete"])
                self.assertFalse(result["optimization_accepted"])
                self.assertEqual((result["same_tokens"], result["same_logits"]), (tokens, logits))
                self.assertIs(result["placement"]["heavy_on_gpu"], not cpu)

    def test_invalid_cli_combinations_and_existing_report_stop_before_probe(self):
        path = self.root / "new.json"
        cases = [("shared",), ("shared", "--sha256", ram.smol.MODEL), ("native", "--sha256", self.digest),
                 ("bound", "--sha256", self.digest), ("bf16-head", "--feed"), ("bf16-head", "--post"),
                 ("d3d11-head",), ("d3d11-head", "--dll", "file.dll"), ("native", "--dll", "file.dll"),
                 ("half", "--steps", "1"), ("half", "--steps", "65"), ("mlp", "--repeats", "0"),
                 ("half", "--repeats", "11"), ("projections", "--device", "-1")]
        for flag in (("--post",), ("--feed",), ("--archive", "example")):
            cases.extend([("native", *flag), ("shared", "--sha256", self.digest, *flag)])
        with patch.object(ram, "probe") as probe, redirect_stderr(StringIO()):
            for mode, *flags in cases:
                with self.subTest(mode=mode, flags=flags), self.assertRaises(SystemExit) as exc:
                    ram.main(self.argv(mode, path, *flags))
                self.assertEqual(exc.exception.code, 2)
            path.write_bytes(b"preserve")
            with self.assertRaises(SystemExit):
                ram.main(self.argv("native", path))
            self.assertEqual(path.read_bytes(), b"preserve")
            probe.assert_not_called()

    def test_wrong_native_or_shared_hash_fails_before_session(self):
        for mode, flags in (("native", []), ("shared", ["--sha256", "0" * 64])):
            path = self.root / f"{mode}.json"
            with (self.subTest(mode=mode), patch.object(ram, "snapshot", return_value={}),
                  patch.object(ram.smol, "_session") as session, redirect_stderr(StringIO())):
                self.assertEqual(ram.main(self.argv(mode, path, *flags)), 2)
                session.assert_not_called()
                data = json.loads(path.read_text("utf8"))
                self.assertFalse(data["complete"] or data["optimization_accepted"])
                self.assertIn("SHA-256", data["error"]["message"])
        args = SimpleNamespace(mode="shared", model=self.model, sha256=self.digest)
        self.assertEqual(ram.prepare(args), (str(self.model), {}, {"sha256": self.digest}))
        args.mode = "native"
        with patch.object(ram, "pin") as pin:
            self.assertEqual(ram.prepare(args), (str(self.model), {}, {"sha256": ram.smol.MODEL}))
            pin.assert_called_once_with(self.model)

    def test_write_failure_overrides_success_with_code_two(self):
        def success(args, report):
            report.update(complete=True, placement={"heavy_on_gpu": True}, same_tokens=True, same_logits=True)

        path = self.root / "failed.json"
        with (patch.object(ram, "probe", success), patch.object(ram, "write_report", side_effect=OSError("disk full")),
              redirect_stderr(StringIO()) as errors):
            self.assertEqual(ram.main(self.argv("native", path)), 2)
        self.assertIn("disk full", errors.getvalue())
        self.assertFalse(path.exists())
