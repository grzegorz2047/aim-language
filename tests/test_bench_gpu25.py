"""Kontrole obu trybów pomiaru DirectML bez wymagania karty graficznej na CI."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from itertools import count
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import onnx
from onnx import TensorProto as T, helper
import onnxruntime as ort

from tools import bench_onnx_gpu25 as bench


def write_fixture(directory):
    """Mały graf z dynamiczną długością wejścia i stanem przekazywanym między krokami."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    port = helper.make_tensor_value_info
    graph = helper.make_graph([
        helper.make_node("Add", ["x", "past"], ["scores"]),
        helper.make_node("ReduceMean", ["scores"], ["present"], axes=[0], keepdims=1),
    ], "state", [port("x", T.FLOAT, ["N", 4]), port("past", T.FLOAT, [1, 4])],
        [port("scores", T.FLOAT, ["N", 4]), port("present", T.FLOAT, [1, 4])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    path = directory / "original.onnx"
    onnx.save(model, path)
    steps = [directory / f"{name}.npz" for name in ("prefill", "decode1", "decode2")]
    np.savez(steps[0], x=np.arange(12, dtype=np.float32).reshape(3, 4),
             past=np.array([[1, -2, 0, 3]], dtype=np.float32))
    np.savez(steps[1], x=np.array([[-1, 2, 3, 4]], dtype=np.float32))
    np.savez(steps[2], x=np.array([[7, 0, -1, 1]], dtype=np.float32))
    return path, steps


def cpu_session(blob, device=0, profile=None):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    if profile is not None:
        opt.enable_profiling = True
        opt.profile_file_prefix = str(profile)
    return ort.InferenceSession(blob, opt, providers=["CPUExecutionProvider"], read_config_from_model=False)


class SequenceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path, self.steps = write_fixture(tmp.name)
        self.model = path
        self.feeds, self.links, _ = bench._read_steps(self.steps, ["present=past"])
        self.s = cpu_session(path.read_bytes())

    def test_dynamic_input_state_reset_and_all_outputs(self):
        bench._interface(self.s, self.feeds, self.links)
        ticks = iter([1, 11, 99, 102, 150, 155])
        calls = []
        fingerprint = bench._fingerprint
        def clock():
            calls.append("clock")
            return next(ticks)
        def signature(value):
            calls.append("hash")
            return fingerprint(value)
        with patch.object(bench, "perf_counter_ns", clock), patch.object(bench, "_fingerprint", signature):
            first, times = bench._sequence(self.s, self.feeds, self.links)
        self.assertEqual(calls, ["clock", "clock", "hash", "hash"] * 3)
        self.assertEqual(times, (10, 8))
        again, _ = bench._sequence(self.s, self.feeds, self.links, first)
        self.assertEqual(first, again)
        self.assertEqual([row["scores"]["shape"] for row in first], [[3, 4], [1, 4], [1, 4]])
        for row, vector in zip(first, [[5, 3, 6, 10], [4, 5, 9, 14], [11, 5, 8, 15]], strict=True):
            self.assertEqual(row["present"], bench._fingerprint(np.array([vector], np.float32)))
        np.testing.assert_array_equal(self.feeds[0]["past"], [[1, -2, 0, 3]])

    def test_two_independent_states_and_corrupt_last_state(self):
        # Zmiana samego stanu w ostatnim kroku nie wpływa już na pozostałe wyjścia.
        inputs = [dict(x=1, a=np.array([1]), b=np.array([2])), dict(x=2), dict(x=3)]
        state = {"new_a": "a", "new_b": "b"}
        def run(_, feed):
            return [feed["a"] + feed["b"], feed["a"] + feed["x"], feed["b"] * 2]
        outputs = [SimpleNamespace(name=name) for name in ("scores", "new_a", "new_b")]
        s = SimpleNamespace(get_outputs=lambda: outputs, run=run)
        original, _ = bench._sequence(s, inputs, state)
        def wrong(names, feed):
            result = run(names, feed)
            if feed["x"] == 3:
                result[-1][0] ^= 1
            return result
        s.run = wrong
        with self.assertRaisesRegex(ValueError, "Krok 2.*new_b"):
            bench._sequence(s, inputs, state, original)

    def test_state_names_required_only_in_prefill(self):
        for invalid in (["present"], ["present="], ["=past"], ["a=b=c"],
                        ["a=b", "a=c"], ["a=c", "b=c"], []):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                bench._read_steps(self.steps, invalid)
        with self.assertRaises(ValueError):
            bench._read_steps(self.steps[:1], ["present=past"])
        for state in ({"missing": "past"}, {"present": "other"}):
            with self.subTest(state=state), self.assertRaises(ValueError):
                bench._interface(self.s, self.feeds, state)
        for steps in (self.feeds[1:], self.feeds[:1]*2):
            with self.assertRaisesRegex(ValueError, "past"):
                bench._interface(self.s, steps, self.links)

    def test_pickle_nonfinite_and_non_archive_rejected(self):
        for item in (np.array([object()]), np.array([np.inf]), np.array([np.nan])):
            np.savez(self.steps[2], x=item)
            with self.assertRaises(ValueError):
                bench._read_steps(self.steps, ["present=past"])
        with self.steps[2].open("wb") as file:
            np.save(file, np.zeros(2))
        with self.assertRaisesRegex(ValueError, "NPZ"):
            bench._read_steps(self.steps, ["present=past"])

    def test_output_signature(self):
        sig = bench._fingerprint
        zero = np.zeros(1, np.float32)
        for other in (-zero, zero.reshape(()), zero.view(np.int32)):
            self.assertNotEqual(sig(zero), sig(other))
        with self.assertRaises(ValueError):
            sig(np.array([np.nan]))

    def test_actual_cpu_profile_never_accepted(self):
        with patch.object(bench, "session", cpu_session), self.assertRaisesRegex(RuntimeError, "GPU"):
            bench.benchmark_sequence([self.model]*2, 0, self.steps, ["present=past"])
        with patch.object(ort, "get_available_providers", return_value=["CPUExecutionProvider"]):
            with self.assertRaisesRegex(RuntimeError, "DirectML"):
                bench.session(self.model.read_bytes(), 0)

    def test_external_data_rejected_before_first_session_in_both_modes(self):
        external = onnx.TensorProto(name="w", data_type=T.FLOAT, dims=[1], data_location=T.EXTERNAL)
        external.external_data.add(key="location", value="weights.bin")
        path = self.model.with_name("external.onnx")
        for location in ("initializer", "attribute", "sparse", "nested"):
            graph = onnx.load(self.model)
            if location == "initializer":
                graph.graph.initializer.append(external)
            elif location == "attribute":
                graph.graph.node.append(helper.make_node("Constant", [], ["w"], value=external))
            elif location == "sparse":
                graph.graph.sparse_initializer.add().values.CopyFrom(external)
            else:
                graph.graph.node[0].attribute.add(name="nested").g.initializer.append(external)
            path.write_bytes(graph.SerializeToString())
            with self.subTest(location=location), patch.object(bench, "session") as session:
                with self.assertRaisesRegex(ValueError, "external_data"):
                    bench.benchmark([self.model, path], 0)
                with self.assertRaisesRegex(ValueError, "external_data"):
                    bench.benchmark_sequence([path, self.model], 0, self.steps, ["present=past"])
                session.assert_not_called()


class TimingTests(unittest.TestCase):
    def test_profile_and_timing_sessions_disable_model_config(self):
        with patch.object(ort, "get_available_providers", return_value=[bench.PROVIDER]), \
                patch.object(ort, "InferenceSession") as create:
            create.return_value.get_providers.return_value = [bench.PROVIDER]
            for profile in (None, "trace"):
                bench.session(b"", 0, profile)
                self.assertIs(create.call_args.kwargs["read_config_from_model"], False)

    def test_static_measure_hashes_after_each_interval_and_checks_shape_and_dtype(self):
        value = np.zeros(2, dtype=np.float32)
        expected = bench._fingerprint(value)
        calls = []
        ticks = iter([1, 11, 80, 84])
        def clock():
            calls.append("clock")
            return next(ticks)
        def run(_, feed):
            calls.append("run")
            return [value]
        def fingerprint(y):
            calls.append("hash")
            self.assertIs(y, value)
            return expected
        s = SimpleNamespace(run=run)
        with patch.object(bench, "perf_counter_ns", clock), patch.object(bench, "_fingerprint", fingerprint):
            self.assertEqual(bench.measure(s, [{}, {}], [expected, expected]), 7)
        self.assertEqual(calls, ["clock", "run", "clock", "hash"] * 2)
        for wrong in (value.view(np.int32), value.reshape(1, 2)):
            s.run = Mock(return_value=[wrong])
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "Próbka 0"):
                bench.measure(s, [{}], [expected])

    def test_static_detects_single_bit_flip_after_warmup_and_first_measured_batch(self):
        value = np.ones(1, dtype=np.float32)
        changed = value.copy()
        changed.view(np.uint32)[0] ^= 1
        def checked(blob, device, inputs):
            if not inputs:
                inputs.extend([value] * 16)
            return "x", [bench._fingerprint(value)] * len(inputs), ["test"]
        stable = Mock()
        stable.run.return_value = [value]
        unstable = Mock()
        unstable.run.side_effect = [[value]] * 33 + [[changed]]
        with patch.object(bench, "_models", return_value=[b"", b""]), \
                patch.object(bench, "checked", checked), \
                patch.object(bench, "session", side_effect=[stable, unstable]), \
                self.assertRaisesRegex(ValueError, "Próbka 1, niezgodne bity"):
            bench.benchmark([None, None], 0)
        self.assertEqual(unstable.run.call_count, 34)

    def test_constructor_traceback_releases_profile_before_directory_cleanup(self):
        events = []

        class Profile:
            def __init__(self, path):
                self.file = path.open("wb")

            def __del__(self):
                self.file.close()
                events.append("closed")

        def native(prefix):
            handle = Profile(prefix)
            handle.file.write(b"trace")
            raise RuntimeError("native")

        def failed_session(blob, device, prefix):
            try:
                native(prefix)
            except RuntimeError as exc:
                raise RuntimeError("ORT session failed") from exc

        class Directory(TemporaryDirectory):
            def cleanup(self):
                events.append("cleanup")
                super().cleanup()

        with patch.object(bench, "session", failed_session), patch.object(bench, "TemporaryDirectory", Directory):
            for fn, args in ((bench.checked, ([],)), (bench._checked_sequence, ([], {}))):
                events.clear()
                with self.assertRaisesRegex(RuntimeError, "ORT session failed"):
                    fn(b"", 0, *args)
                self.assertEqual(events, ["closed", "cleanup"])

    def test_locked_profile_never_hides_original_error(self):
        class LockedDirectory(TemporaryDirectory):
            def cleanup(self):
                super().cleanup()
                raise PermissionError(32, "WinError 32")

        with patch.object(bench, "TemporaryDirectory", LockedDirectory), \
                patch.object(bench, "session", side_effect=RuntimeError("missing operator")):
            with self.assertRaisesRegex(RuntimeError, "missing operator"):
                bench.checked(b"", 0, [])
        # Bez błędu wykonawcy błąd usuwania pliku pozostaje widoczny.
        with patch.object(bench, "TemporaryDirectory", LockedDirectory), self.assertRaises(PermissionError):
            with bench._profile_directory():
                pass

    def test_proof_for_every_step_and_no_mixed_profile(self):
        def run(start):
            return dict(cat="Session", name="model_run", ts=start, dur=10)
        def node(start, ep=bench.PROVIDER):
            return dict(cat="Node", name="add_kernel_time", ts=start, dur=1, args={"provider": ep})
        events = [run(10), node(11), run(30), node(32)]
        self.assertEqual(bench._gpu_kernels(events, 2), ["add_kernel_time"])
        for invalid in ([], events[:-1], events[:-2], events + [node(33, "CPUExecutionProvider")]):
            with self.assertRaisesRegex(RuntimeError, "GPU"):
                bench._gpu_kernels(invalid, 2)

    def test_mixed_series_and_mixed_phases_fail_gate(self):
        fast = bench._phase([[100, 54], [100, 90], [100, 87]])
        self.assertEqual(fast["ratio"], .87)
        slow = bench._phase([[1_000_000, 1_000_001]])
        equal = bench._phase([[100, 100]])
        good = dict(prefill=equal, decode=fast)
        bad = dict(prefill=slow, decode=slow)
        self.assertEqual(bench._status([good]*4), "pass")
        self.assertEqual(bench._status([bad]*4), "slower")
        for mixed in (bad, dict(prefill=slow, decode=fast), dict(prefill=fast, decode=slow)):
            self.assertEqual(bench._status([mixed]*4), "slower")
            self.assertEqual(bench._status([good]*3 + [mixed]), "inconclusive")

    def test_multi_guide_rebuilds_the_example_graph(self):
        from aim_lang.net.multi import read_multi, translate_multi

        guide = Path(__file__).resolve().parents[1] / "docs" / "multi-net-25.md"
        body = guide.read_text("utf8").split("```aim-net\n", 1)[1].split("\n```", 1)[0]
        with TemporaryDirectory() as folder:
            path, _ = write_fixture(folder)
            source = path.with_suffix(".aim")
            files, _ = translate_multi(path, source)
            for name, data in files.items():
                name.write_bytes(data)
            header = source.read_text("utf8").split("\nnet ", 1)[0]
            model, _ = read_multi(header + "\n" + body, source)
            self.assertEqual(model.SerializeToString(), path.read_bytes())

    def test_static_profile_closed_even_on_failure(self):
        x = SimpleNamespace(type="tensor(float)", shape=[4], name="x")
        for fail in ("inputs", "run"):
            mock = Mock()
            mock.get_inputs.return_value = [x]
            method = mock.get_inputs if fail == "inputs" else mock.run
            method.side_effect = ValueError("próba przerwana")
            with self.subTest(fail=fail), patch.object(bench, "session", return_value=mock):
                with self.assertRaisesRegex(ValueError, "próba przerwana"):
                    bench.checked(b"", 0, [])
                mock.end_profiling.assert_called_once_with()


class BenchmarkCliTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.report = self.directory / "run.json"
        self.source, self.steps = write_fixture(self.directory)
        self.candidate = self.directory / "candidate.onnx"
        self.candidate.write_bytes(self.source.read_bytes())
        self.argv = [str(self.source), str(self.candidate), "--report", str(self.report)]
        self.sequence = ["--steps", *map(str, self.steps), "--state", "present=past"]

    def test_identical_sequence_retains_all_timings_but_cannot_pass(self):
        # Równe czasy deterministycznego zegara spełniają sam warunek czasowy.
        with patch.object(bench, "session", cpu_session), patch.object(bench, "_gpu_kernels",
                return_value=["test"]), patch.object(bench, "perf_counter_ns", count(0, 100).__next__), \
                redirect_stdout(StringIO()):
            code = bench.main(self.argv + self.sequence)
        self.assertEqual(code, 1)
        data = json.loads(self.report.read_text("utf8"))
        self.assertEqual((data["status"], data["timing_status"]), ("identical", "pass"))
        self.assertIs(data["enable_mem_pattern"], False)
        self.assertEqual(len(data["series"]), 4)
        for row in data["series"]:
            self.assertEqual(row["prefill"]["pairs_ns"], [[100, 100]] * 16)
            self.assertEqual(row["decode"]["pairs_ns"], [[200, 200]] * 16)

    def test_static_identical_and_distinct_models(self):
        port = helper.make_tensor_value_info
        graph = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "static",
                                  [port("x", T.FLOAT, [4])], [port("y", T.FLOAT, [4])])
        m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
        onnx.save(m, self.source)
        for same in (True, False):
            if not same:
                m.graph.node[0].output[0] = "mid"
                m.graph.node.append(helper.make_node("Identity", ["mid"], ["y"]))
            onnx.save(m, self.candidate)
            with self.subTest(same=same), patch.object(bench, "session", cpu_session), \
                    patch.object(bench, "_gpu_kernels", return_value=["test"]), \
                    patch.object(bench, "perf_counter_ns", count(0, 100).__next__), \
                    patch.object(bench, "_fingerprint", wraps=bench._fingerprint) as fingerprint, \
                    redirect_stdout(StringIO()):
                self.assertEqual(bench.main(self.argv), 1 if same else 0)
                # Dwa profile, potem dla obu sesji każda rozgrzewka i każde wywołanie.
                self.assertEqual(fingerprint.call_count, 16 * (2 + 4 * (2 + 16 * 2)))
                data = json.loads(self.report.read_text("utf8"))
                for series in data["series"]:
                    self.assertEqual(series["pairs_ns"], [[100, 100]] * 16)
                self.assertEqual(data["status"], "identical" if same else "pass")
                self.assertEqual(data["timing_status"], "pass")
                self.assertIs(data["enable_mem_pattern"], False)
                self.report.unlink()

    def test_producer_and_nested_docs_only_are_identical(self):
        model = onnx.load(self.source)
        model.domain = "example.new"
        model.graph.name = "renamed"
        model.graph.node[0].name = "sum"
        model.metadata_props.add(key="author", value="AIM")
        model.graph.metadata_props.add(key="version", value="1.2")
        model.graph.node[0].metadata_props.add(key="description", value="other")
        model.producer_name = "other"
        model.producer_version = "999"
        model.model_version = 12
        model.doc_string = "different release"
        model.graph.doc_string = "different description"
        model.graph.input[0].doc_string = "comment"
        model.graph.node[1].attribute[0].doc_string = "axes"
        model.graph.node[0].doc_string = "addition"
        onnx.save(model, self.candidate)
        with patch.object(bench, "session", cpu_session), patch.object(bench, "_gpu_kernels",
                return_value=["test"]), patch.object(bench, "perf_counter_ns", count(0, 100).__next__), \
                redirect_stdout(StringIO()):
            code = bench.main(self.argv + self.sequence)
        data = json.loads(self.report.read_text("utf8"))
        self.assertEqual((code, data["status"], data["timing_status"]), (1, "identical", "pass"))
        self.assertIs(data["read_config_from_model"], False)
        a, b = data["files"]
        self.assertNotEqual(a["sha256"], b["sha256"])
        key = "model_sha256_without_descriptions"
        self.assertEqual(a[key], b[key])
        model.opset_import[0].version += 1
        self.assertNotEqual(bench._model_digest(model.SerializeToString()), a[key])

    def test_metadata_only_never_passes_or_counts_as_identical(self):
        model = onnx.load(self.source)
        model.metadata_props.add(key="future_runtime_hint", value="1")
        onnx.save(model, self.candidate)
        with patch.object(bench, "session", cpu_session), patch.object(bench, "_gpu_kernels",
                return_value=["test"]), patch.object(bench, "perf_counter_ns", count(0, 100).__next__), \
                redirect_stdout(StringIO()):
            code = bench.main(self.argv + self.sequence)
        data = json.loads(self.report.read_text("utf8"))
        self.assertEqual((code, data["status"], data["timing_status"]), (1, "inconclusive", "pass"))
        self.assertEqual(data["status_reason"], "metadata_only")
        a, b = data["files"]
        self.assertNotEqual(a["model_sha256_without_descriptions"], b["model_sha256_without_descriptions"])
        self.assertEqual(a["model_sha256_without_metadata"], b["model_sha256_without_metadata"])

    def test_runtime_keys_preserved_even_next_to_descriptions_and_inside_subgraphs(self):
        for key in ("ort_config", "tuning_results", "unknown"):
            model = onnx.load(self.source)
            nested = model.graph.node[0].attribute.add(name="body").g
            nested.name = "first"
            node = nested.node.add(name="node", op_type="Identity")
            owner = node if key == "unknown" else model
            owner.metadata_props.add(key="description", value="note")
            prop = owner.metadata_props.add(key=key, value="a")
            original = model.SerializeToString()
            nested.name = "second"
            node.name = "renamed"
            del owner.metadata_props[0]
            self.assertEqual(bench._model_digest(original), bench._model_digest(model.SerializeToString()))
            prop.value = "b"
            candidate = model.SerializeToString()
            with self.subTest(key=key):
                self.assertNotEqual(bench._model_digest(original), bench._model_digest(candidate))
                result = bench._report([self.source, self.candidate], [original, candidate], 0, [[], []], [], "pass")
                self.assertEqual(result["status"], "inconclusive")
                self.assertEqual(result["status_reason"], "metadata_only")

    def test_digest_keeps_operator_domain_ports_attributes_functions_and_tensor_bits(self):
        model = onnx.load(self.source)
        model.graph.initializer.add(name="w", data_type=T.FLOAT, dims=[1], raw_data=bytes(4))
        model.functions.add(name="example", domain="local")
        original = model.SerializeToString()
        expected = bench._model_digest(original)
        for name, obj, field, value in (
                ("domain", model.graph.node[0], "domain", "custom"),
                ("port", model.graph.input[0], "name", "renamed"),
                ("attribute", model.graph.node[1].attribute[0], "name", "other"),
                ("function", model.functions[0], "name", "renamed"),
                ("function domain", model.functions[0], "domain", "other"),
                ("tensor", model.graph.initializer[0], "name", "renamed"),
                ("signed zero", model.graph.initializer[0], "raw_data", bytes.fromhex("00000080"))):
            with self.subTest(name=name):
                before = getattr(obj, field)
                present = obj.HasField(field)
                setattr(obj, field, value)
                self.assertNotEqual(expected, bench._model_digest(model.SerializeToString()))
                if present:
                    setattr(obj, field, before)
                else:
                    obj.ClearField(field)

    def test_missing_dependencies_exit_two_only_as_cli(self):
        command = [sys.executable, "-B", "-I", "-S"]
        failed = subprocess.run(command + [bench.__file__, *self.argv], capture_output=True, timeout=15)
        self.assertEqual(failed.returncode, 2, failed.stderr)
        self.assertIn(b"numpy", failed.stderr)
        self.assertNotIn(b"Traceback", failed.stderr)
        probe = ("import runpy, sys\ntry: runpy.run_path(sys.argv[1])\n"
                 "except ModuleNotFoundError as e: assert e.name == 'numpy'\n"
                 "else: raise AssertionError('missing import error')")
        imported = subprocess.run(command + ["-c", probe, bench.__file__], capture_output=True, timeout=15)
        self.assertEqual(imported.returncode, 0, imported.stderr)
        self.assertFalse(self.report.exists())

    def test_existing_report_rejected_before_benchmark(self):
        self.report.write_text("zachowaj", "utf8")
        for options in ([], self.sequence):
            with patch.object(bench, "_models") as load, redirect_stderr(StringIO()) as errors:
                self.assertEqual(bench.main(self.argv + options), 2)
                load.assert_not_called()
                self.assertIn("już istnieje", errors.getvalue())
                self.assertEqual(self.report.read_text("utf8"), "zachowaj")

    def test_cli_and_runtime_errors_have_separate_exit_code(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as failure:
            bench.main(self.argv + ["--state", "present=past"])
        self.assertEqual(failure.exception.code, 2)
        with patch.object(bench, "session", side_effect=RuntimeError("brak GPU")), \
                redirect_stderr(StringIO()) as errors:
            self.assertEqual(bench.main(self.argv), 2)
            self.assertIn("brak GPU", errors.getvalue())
            self.assertNotIn("Traceback", errors.getvalue())
        self.assertFalse(self.report.exists())
