"""Reference screen controls with simulated DML allocations, clocks and traces."""

from contextlib import nullcontext
from hashlib import sha256
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.qwen4 import probe_smol_reference as ref


class Buffer:
    """A fixed device address with explicit host transfers."""

    def __init__(self, source):
        self.data = source.copy()

    def update_inplace(self, source):
        if source.shape != self.data.shape or source.dtype != self.data.dtype:
            raise AssertionError("Incompatible device update")
        np.copyto(self.data, source)

    def numpy(self):
        return self.data.copy()


class Binding:
    def __init__(self):
        self.inputs = {}
        self.outputs = {}

    def bind_ortvalue_input(self, name, value):
        self.inputs[name] = value

    def bind_ortvalue_output(self, name, value):
        self.outputs[name] = value


class Session:
    def __init__(self):
        self.history = []

    def io_binding(self):
        return Binding()

    def run_with_iobinding(self, binding, options):
        feed, targets = binding.inputs, binding.outputs
        ids = feed["input_ids"].data
        scores = targets["logits"].data
        scores.fill(0)
        scores[0, :-1, 0] = 100.  # Only the last prefill position may decide.
        scores[0, -1, int(ids[0, -1]) + 1] = 1.
        past = [feed["past_key_values." + n] for n in ref.smol.STATE]
        before = [float(a.data.flat[0]) for a in past]
        for i, name in enumerate(ref.smol.STATE):
            if past[i] is not targets["present." + name]:
                raise AssertionError("KV input and output are not the same allocation")
            past[i].data.fill(i + 1)
        self.history.append(dict(
            binding=binding, graph=options.get_run_config_entry("gpu_graph_id"), before=before,
            addresses=tuple(b.data.ctypes.data for b in (*feed.values(), targets["logits"])),
            ids=ids.tolist(), positions=feed["position_ids"].data.tolist(),
            mask=feed["attention_mask"].data.tolist(), digest=sha256(scores).hexdigest(),
        ))


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.session = Session()
        self.tokenizer = Mock()
        self.tokenizer.encode.side_effect = lambda text, **kw: SimpleNamespace(ids=[int(x) for x in text.split()])
        self.decoded = []

        def decode(tokens, *, skip_special_tokens):
            self.assertFalse(skip_special_tokens)
            self.decoded.append(list(tokens))
            return "text"

        def allocate(data, device, index):
            self.assertEqual((device, index), ("dml", 0))
            return Buffer(data)

        self.tokenizer.decode.side_effect = decode
        for p in (patch.object(ref, "CAPACITY", 6),
                  patch.multiple(ref.smol, VOCAB=17, STATE=["0.key", "0.value", "1.key", "1.value"]),
                  patch.object(ref.smol.ort.OrtValue, "ortvalue_from_numpy", allocate)):
            p.start()
            self.addCleanup(p.stop)
        self.io = ref.StableIO(self.session, ref.CAPACITY)

    def test_native_and_external_digests_are_timed_before_loading(self):
        for native in (True, False):
            args = SimpleNamespace(model="native" if native else None, external=None if native else "staged",
                                   external_sha256="f" * 64, tokenizer="file")
            report = dict(scope="")
            with (self.subTest(native=native),
                  patch.dict("sys.modules", tokenizers=SimpleNamespace(Tokenizer=Mock())),
                  patch.object(ref.time, "perf_counter_ns", side_effect=[10, 53]),
                  patch.object(ref, "pin") as pin,
                  patch("tools.qwen4.smol_external_dml.verified", return_value=nullcontext(("model", {}))) as verify,
                  patch.object(ref.smol, "_read", side_effect=ValueError("after verification")),
                  self.assertRaisesRegex(ValueError, "after verification")):
                ref.measure(args, report)
            self.assertEqual(report["model_verification_ns"], 43)
            self.assertEqual(pin.called, native)
            self.assertEqual(verify.called, not native)

    def test_memory_diagnostics_stop_after_first_decode_and_are_opt_in(self):
        stages = {}
        with patch.object(ref, "snapshot", side_effect=lambda: len(self.session.history)) as sample:
            ref.generate(self.session, self.tokenizer, "3 5", 2, 4, io=self.io, stages=stages)
            ref.generate(self.session, self.tokenizer, "3 5", 2, 4, io=self.io)
        self.assertEqual(stages, {"prefill": 1, "first_decode": 2})
        self.assertEqual(sample.call_count, 2)

    def test_prefill_once_greedy_masks_full_hashes_and_decode_before_clock(self):
        ticks = iter([50, 80, 100, 170])
        order = []

        def clock():
            order.append(len(self.decoded))
            return next(ticks)

        with patch.object(ref.time, "perf_counter_ns", clock):
            run = ref.generate(self.session, self.tokenizer, "3 5 7", 3, 4, start=10, io=self.io)
        history = self.session.history
        self.assertEqual([r["ids"] for r in history], [[[3, 5, 7]], [[8]], [[9]], [[10]]])
        self.assertEqual([r["positions"] for r in history], [[[0, 1, 2]], [[3]], [[4]], [[5]]])
        self.assertEqual([r["mask"] for r in history], [[[1]*n + [0]*(6-n)] for n in range(3, 7)])
        self.assertEqual([r["graph"] for r in history], ["-1", "0", "0", "0"])
        self.assertEqual(run["tokens"], [8, 9, 10, 11])
        self.assertEqual(run["prompt_ids"], [3, 5, 7])
        self.assertEqual(run["logits_sha256"], [r["digest"] for r in history])
        self.assertEqual(self.decoded, [run["tokens"][:i] for i in range(1, 5)])
        self.assertEqual(order, [1, 2, 3, 4])
        self.assertEqual(run["step_ns"], [40, 30, 20, 70])
        self.assertEqual(run["metrics"], dict(ttft_ns=40, elapsed_ns=160, decode_tokens_s=3e9/120,
                                              p50_step_ns=30, p95_step_ns=70))

    def test_reuse_every_single_token_address_and_zero_all_kv_in_place(self):
        run = ref.generate(self.session, self.tokenizer, "1 5", 2, 3, io=self.io)
        cache = list(self.io.cache)
        self.assertEqual(len({entry.data.ctypes.data for entry in cache}), len(ref.smol.STATE))
        self.io.control = True
        other = ref.generate(self.session, self.tokenizer, "1 5", 2, 3, io=self.io)
        self.assertEqual(ref.identity(other), ref.identity(run))
        self.io.control = False
        ref.generate(self.session, self.tokenizer, "9", 1, 2, io=self.io)
        h = self.session.history
        self.assertEqual([r["graph"] for r in h], ["-1", "0", "0", "-1", "-1", "-1", "0", "0"])
        self.assertEqual([r["before"] for r in h], [[0.]*4, [1., 2., 3., 4.], [1., 2., 3., 4.]]*2
                         + [[0.]*4, [1., 2., 3., 4.]])
        single = [r for r in h if len(r["ids"][0]) == 1]
        self.assertTrue(all(r["binding"] is single[0]["binding"] for r in single))
        self.assertEqual(len(set(r["addresses"] for r in single)), 1)
        self.assertEqual(len(set(single[0]["addresses"])), 3 + len(cache) + 1)
        self.assertEqual(h[6]["ids"], [[9]])
        self.assertEqual(h[6]["positions"], [[0]])
        self.assertEqual(h[6]["mask"], [[1, 0, 0, 0, 0, 0]])
        self.io.reset()
        self.assertEqual(self.io.cache, cache)
        self.assertTrue(all(not entry.data.any() for entry in cache))

    def test_missing_or_changed_input_never_reuses_captured_data(self):
        ref.generate(self.session, self.tokenizer, "1 5", 2, 3, io=self.io)
        feed = {k: v.data.copy() for k, v in self.io.decode[1].items()}
        bad = dict(feed)
        del bad["position_ids"]
        for case in (bad, dict(feed, input_ids=feed["input_ids"].astype("i4")),
                     dict(feed, attention_mask=feed["attention_mask"].T)):
            with self.assertRaises(ValueError):
                self.io.step(case)
        self.assertEqual(len(self.session.history), 3)

    def test_unstable_host_output_prefill_nan_and_bad_shapes_are_rejected(self):
        single = np.zeros((1, 1, 17), "f4")
        single[0, 0, 3] = 2.
        prefill = np.repeat(single, 2, axis=1)
        prefill[0, 0, 0] = np.nan
        for prompt, length, outputs, error in (
            ("7", 1, [single, single.view()], "aliased"),
            ("7 8", 2, [prefill, single], "prefill"),
            ("7 8", 2, [single], "logits"),
            ("7", 1, [single.astype("f8")], "logits"),
            ("7", 1, [np.zeros_like(single)], "scores"),
        ):
            io = Mock()
            io.step.side_effect = outputs
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                ref.generate(self.session, self.tokenizer, prompt, length, 2, io=io)

    def test_invalid_length_or_capacity_never_touches_kv(self):
        for prompt, length, steps in (("", 0, 2), ("1", 2, 2), ("1 2", 2, 6), ("1", 1, 1)):
            with self.assertRaises(ValueError):
                ref.generate(self.session, self.tokenizer, prompt, length, steps, io=self.io)
        self.assertIsNone(self.io.cache)

    def test_nonpositive_step_time_is_not_a_valid_measurement(self):
        with patch.object(ref.time, "perf_counter_ns", side_effect=[100, 150, 150]):
            with self.assertRaisesRegex(ValueError, "timing"):
                ref.generate(self.session, self.tokenizer, "1 5", 2, 2, io=self.io)

    def test_plain_io_uses_one_binding_with_fresh_kv_for_each_request(self):
        calls = []

        def plain(session, feed, cache, *, binding):
            calls.append((binding, cache))
            y = np.zeros((1, feed["input_ids"].size, ref.smol.VOCAB), "f4")
            y[0, :-1, 0] = 100.
            y[0, -1, int(feed["input_ids"][0, -1]) + 1] = 1.
            return y

        stable = ref.generate(self.session, self.tokenizer, "2 4", 2, 3, io=self.io)
        with patch.object(ref.smol, "_shared_step", plain):
            for _ in range(2):
                run = ref.generate(self.session, self.tokenizer, "2 4", 2, 3)
                self.assertEqual(ref.identity(run), ref.identity(stable))
        for start in (0, 3):
            for j in (1, 2):
                self.assertIs(calls[start][0], calls[start+j][0])
                self.assertIs(calls[start][1], calls[start+j][1])
        self.assertIsNot(calls[0][0], calls[3][0])
        self.assertTrue(set(calls[0][1]).isdisjoint(calls[3][1]))


def _events(counts):
    trace = []
    for i, count in enumerate(counts):
        start = i * 100
        trace.append(dict(cat="Session", name="model_run", ts=start, dur=90))
        for j in range(count):
            trace.append(dict(cat="Node", name=f"projection{j}_kernel_time", ts=start + 2 + 5*j, dur=2,
                              args=dict(provider=ref.smol.gpu.PROVIDER, op_name="MatMul")))
    return trace


class AuditTests(unittest.TestCase):
    def test_negative_or_nonfinite_intervals_cannot_hide_orphan_kernels(self):
        for index, values in ((1, {"ts": 91, "dur": -3}), (0, {"ts": -1}),
                              (0, {"dur": float("inf")}), (1, {"ts": float("nan")})):
            trace = _events([1])
            trace[index].update(values)
            with self.subTest(values=values), self.assertRaises(ValueError):
                ref.audit_profile(trace, [True])

    def test_record_once_then_replay_with_controls_between_replays(self):
        counts = [2, 2, 0, 2, 0]
        controls = [True, False, False, True, False]
        report = ref.audit_profile(_events(counts)[::-1], controls)
        self.assertEqual(report["node_counts"], counts)
        self.assertEqual(report["controls"], controls)
        self.assertEqual(report["runs_without_nodes"], 2)
        self.assertEqual(report["gpu_ops"], {"MatMul": 6})
        self.assertTrue(ref.replay_observed(report))

    def test_capture_request_alone_incomplete_replays_or_controls_are_not_evidence(self):
        for counts, controls in (
            ([1, 1, 1, 1], [True, False, False, False]),
            ([1, 0, 0, 0], [True, False, False, False]),
            ([1, 1, 0], [True, False, False]),
            ([1, 0, 0], [False, False, False]),
            ([0, 1, 0, 0], [True, False, False, False]),
            ([1, 1, 0, 1, 0], [True, False, False, False, False]),
        ):
            self.assertFalse(ref.replay_observed(dict(node_counts=counts, controls=controls)))

    def test_missing_control_extra_kernel_overlapping_runs_and_cpu_compute_fail(self):
        cpu = _events([1, 1])
        cpu[1]["args"]["provider"] = ref.smol.CPU
        overlap = _events([1, 1])
        overlap[0]["dur"] = 110
        orphan = _events([1, 1])
        orphan.append(dict(orphan[1], ts=300))
        for trace in (_events([1]), _events([0, 1]), _events([1, 1, 1]), cpu, overlap, orphan):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                ref.audit_profile(trace, [True, False])
