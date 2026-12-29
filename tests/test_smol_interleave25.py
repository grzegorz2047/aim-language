"""Deterministic timing and per-prompt correctness controls. No model or GPU."""

from hashlib import sha256
from itertools import permutations
import unittest

from tools.qwen4.probe_smol_interleave import benchmark


_ORDER = "AB" + "ABBABAAB"
_PROMPTS = (7, 11)
# Times in ms. The two warmups are deliberately extreme. The four measured
# totals are 300/500/700/1100 for A and 200/400/600/1000 for B.
_TIMES = (
    (9000, 9000, 9000), (1, 1, 1),
    (100, 100, 100), (500, 300, 200), (200, 150, 50), (300, 300, 100),
    (100, 50, 50), (500, 400, 200), (200, 100, 200), (300, 200, 100),
)


def _run(prompt, i):
    scale = 2 if prompt == _PROMPTS[1] and _ORDER[i] == "B" else 1
    return dict(tokens=[prompt + j for j in (1, 2, 3)],
                logits_sha256=[sha256(f"{prompt}/{j}".encode()).hexdigest() for j in range(3)],
                step_ns=[ms * scale * 1_000_000 for ms in _TIMES[i]])


class InterleaveTests(unittest.TestCase):
    def test_three_balances_permutations_and_excludes_all_three_warmups(self):
        calls = []

        def run(arm, prompt, steps):
            i = len(calls) % 21
            calls.append((arm, prompt, steps))
            sample = _run(prompt, 0)
            # C ties A on decode for the first prompt. On the second it
            # improves total throughput but loses decode throughput.
            times = {"A": (6, 2, 2), "B": (2, 1, 1), "C": (4, 2, 2) if prompt == 7 else (1, 3, 3)}
            factor = 9000 if i < 3 else i // 3
            sample["step_ns"] = [t * factor * 1_000_000 for t in times[arm]]
            return sample

        result = benchmark(run, _PROMPTS, 3, three=True)
        order = result["order"]
        self.assertEqual(order[:3], "ABC")
        self.assertCountEqual([order[i:i+3] for i in range(3, len(order), 3)],
                              ["".join(p) for p in permutations("ABC")])
        self.assertEqual(calls, [(arm, p, 3) for p in _PROMPTS for arm in order])
        self.assertEqual((result["warmup_runs_per_prompt"], result["checked_runs"]), (3, 42))
        self.assertEqual((result["without_slowdown"], result["C_without_slowdown"]), (2, 1))
        self.assertFalse(result["optimization_accepted"])
        # Median of the rates for six rounds with time multipliers 1..6.
        rate = 1000 * (1/3 + 1/4) / 2
        for row, total, decode in zip(result["rows"], (8, 7), (4, 6), strict=True):
            self.assertEqual(len(row["step_ns"]), 21)
            for key, n, a, b, c in (("tokens_s", 3, 10, 4, total),
                                    ("decode_tokens_s", 2, 4, 2, decode)):
                self.assertAlmostEqual(row["C"][key], n * rate / c)
                self.assertAlmostEqual(row["C_vs_A"][key], 100 * (a/c - 1))
                self.assertAlmostEqual(row["C_vs_B"][key], 100 * (b/c - 1))

    def test_three_rejects_logit_drift_in_every_c_run_including_warmup(self):
        for drift in range(7):
            seen = 0

            def run(arm, prompt, steps):
                nonlocal seen
                sample = _run(prompt, 0)
                if arm == "C":
                    if seen == drift:
                        sample["logits_sha256"][-1] = sha256(b"changed C logits").hexdigest()
                    seen += 1
                return sample

            with self.subTest(c_run=drift), self.assertRaisesRegex(ValueError, "logit bits"):
                benchmark(run, [7], 3, three=True)

    def test_order_per_prompt_oracle_and_median_of_four_warm_throughputs(self):
        calls = []

        def run(arm, prompt, steps):
            i = len(calls) % 10
            calls.append((arm, prompt, steps))
            return _run(prompt, i)

        result = benchmark(run, list(_PROMPTS), 3)
        self.assertEqual(calls, [(arm, p, 3) for p in _PROMPTS for arm in _ORDER])
        self.assertEqual(result["checked_runs"], 20)
        self.assertEqual(result["order"], _ORDER)
        self.assertEqual(result["warmup_runs_per_prompt"], 2)
        self.assertEqual(result["without_slowdown"], 1)
        self.assertTrue(result["same_logits"] and result["same_tokens"])
        self.assertFalse(result["optimization_accepted"])
        self.assertEqual([r["prompt_id"] for r in result["rows"]], list(_PROMPTS))
        for prompt, row in zip(_PROMPTS, result["rows"], strict=True):
            reference = _run(prompt, 0)
            self.assertEqual(row["tokens"], reference["tokens"])
            self.assertEqual(row["logits_sha256"], reference["logits_sha256"])
            self.assertEqual(row["step_ns"], [_run(prompt, i)["step_ns"] for i in range(10)])
            # Average the two central rates, not the two central durations.
            scale = 1 if prompt == _PROMPTS[0] else 2
            for metric, a, b in (
                ("tokens_s", (3000/500 + 3000/700)/2, (3000/400 + 3000/600)/2/scale),
                ("decode_tokens_s", (2000/300 + 2000/400)/2, (2000/200 + 2000/300)/2/scale),
            ):
                with self.subTest(prompt=prompt, metric=metric):
                    self.assertAlmostEqual(row["A"][metric], a)
                    self.assertAlmostEqual(row["B"][metric], b)
                    self.assertAlmostEqual(row["change_percent"][metric], 100 * (b/a - 1))

    def test_every_run_must_match_tokens_and_logit_bits_even_during_warmup(self):
        for field, drift in (("tokens", 42), ("logits_sha256", sha256(b"drift").hexdigest())):
            for index in range(10):
                with self.subTest(field=field, run=index, arm=_ORDER[index]):
                    self._reject_one(field, index, drift)

    def test_nonpositive_times_cannot_enter_either_arm(self):
        for index in range(10):
            for bad in (0, -1, True, 1.5):
                with self.subTest(run=index, bad=bad):
                    self._reject_one("step_ns", index, bad)

    def test_bad_requests_fail_before_running_and_bad_results_cannot_be_references(self):
        for prompts, steps in (([], 3), ([1, 1], 3), ([True], 3), ([-1], 3),
                               ([49152], 3), ([3], 1), ([3], 65)):
            with self.subTest(prompts=prompts, steps=steps), self.assertRaises(ValueError):
                benchmark(lambda *args: self.fail("Unexpected run"), prompts, steps)
        for field, values in (("tokens", [1, 2]), ("tokens", [1, 2, -1]),
                              ("step_ns", [1, 2]), ("logits_sha256", ["x" * 64] * 3)):
            sample = _run(7, 0)
            sample[field] = values
            with self.subTest(field=field, values=values), self.assertRaises(ValueError):
                benchmark(lambda *args: sample, [7], 3)

    def _reject_one(self, field, index, bad):
        sequence = iter(range(10))

        def run(arm, prompt, steps):
            i = next(sequence)
            sample = _run(prompt, i)
            if i == index:
                sample[field][1] = bad
            return sample

        with self.assertRaises(ValueError):
            benchmark(run, [_PROMPTS[0]], 3)
