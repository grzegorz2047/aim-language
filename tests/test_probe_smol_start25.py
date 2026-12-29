"""Cold-start host clocks and synthetic receipts without GPU or worker launches."""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from itertools import accumulate, permutations
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tests.test_compare_smol_reference25 import report as profile
from tests.test_smol_reference25 import Buffer, Session
from tools.qwen4 import probe_smol_start as start


POWER = dict(ac=1, scheme="test")
EXPECTED = ([19556], [0, 1], [f"{i:064x}" for i in (1, 2)])


def receipt(slot, arm):
    t, scale = (slot+1)*2000, slot+1
    first, second = 10*scale, 5*scale
    run = dict(run_id=f"{slot+1:032x}", prompt_ids=[19556], tokens=[0, 1], logits_sha256=EXPECTED[2].copy(),
               step_ns=[first, second], metrics=dict(ttft_ns=first, elapsed_ns=first+second,
               decode_tokens_s=1e9/second, p50_step_ns=second, p95_step_ns=second))
    return dict(slot=slot, arm=arm, source_sha256=start.pilot.ARMS[arm], pid=slot+100, created=slot+500,
                launched_ns=t-1, start_ns=t, end_ns=t+first+second+1, exited_ns=t+first+second+2,
                edges_ns=[t+i*scale for i in range(1, 15) if i != 10], run=run,
                power_before=POWER.copy(), power_after=POWER.copy(),
                preflight_end_ns=t-2, cpu_before=[90, 100, 0], cpu_after=[135, 180, 10],
                preflight_cpu=[[0, 0, 0], [90, 100, 0]])


class WorkerClockTests(unittest.TestCase):
    def test_worker_times_one_verification_and_two_bound_steps(self):
        for arm in ("A", "C"):
            with self.subTest(arm=arm):
                self.worker(arm)

    def worker(self, arm):
        native = arm == "A"
        args = SimpleNamespace(model="native" if native else None, external=None if native else "staged",
                               length=32, tokenizer="file")
        # All 15 phases have different durations. Tick 16 follows the logit hashes.
        ticks = list(accumulate([100, *range(1, 17)]))
        clock = Mock(side_effect=ticks)
        session, tokenizer, factory = Session(), Mock(), Mock()
        ids = [3]*31+[5]
        tokenizer.encode.return_value = SimpleNamespace(ids=ids)
        factory.from_str.return_value = tokenizer
        layout = dict(sha256=start.pilot.CANDIDATE)
        out = StringIO()
        with (patch.dict("sys.modules", tokenizers=SimpleNamespace(Tokenizer=factory)),
              patch.object(start.pilot, "_prompt", return_value=(b"{}", "prompt", ids)),
              patch.object(start.workers, "process_created", return_value=123),
              patch("builtins.input", return_value="start"), redirect_stdout(out),
              patch.object(start, "clock", clock),
              patch.object(start.ref, "time", SimpleNamespace(perf_counter_ns=clock)),
              patch.object(start.ref, "pin") as pin,
              patch.object(start.external, "verified", return_value=nullcontext(("external", layout))) as verify,
              patch.object(start.ref, "CAPACITY", 33),
              patch.multiple(start.ref.smol, VOCAB=17, STATE=["0.key", "0.value"]),
              patch.object(start.ref.smol, "_session", return_value=session) as create,
              patch.object(start.ref.StableIO, "_gpu", staticmethod(Buffer))):
            start._worker(args)
        if native:
            pin.assert_called_once_with("native")
            verify.assert_not_called()
        else:
            verify.assert_called_once_with("staged", start.pilot.CANDIDATE)
            pin.assert_not_called()
        create.assert_called_once_with("native" if native else "external", 0, capture=True)
        factory.from_str.assert_called_once_with("{}")
        ready, row = map(json.loads, out.getvalue().splitlines())
        self.assertEqual(ready["created"], 123)
        self.assertEqual(row["pid"], ready["pid"])
        self.assertEqual(row["source_sha256"], start.pilot.ARMS[arm])
        self.assertEqual(clock.call_count, 17)
        self.assertEqual((row["start_ns"], row["end_ns"]), (ticks[0], ticks[16]))
        self.assertEqual(row["edges_ns"], ticks[1:10]+ticks[11:15])
        self.assertEqual([r["graph"] for r in session.history], ["-1", "0"])
        self.assertEqual(row["run"]["tokens"], [6, 7])
        self.assertEqual(row["run"]["logits_sha256"], [r["digest"] for r in session.history])
        self.assertEqual(row["run"]["step_ns"], [55, 65])
        phases = start._phases(row)
        self.assertEqual(phases["first"], dict(verify=1, tokenizer=2, session=3, encode=4, reset_kv=5,
                                               prepare=6, bind=7, submit=8, readback=9, select_text=10))
        self.assertEqual(phases["second"], dict(prepare=11, bind=12, submit=13, readback=14, select_text=15))
        self.assertEqual([sum(phases[s].values()) for s in ("first", "second")], row["run"]["step_ns"])
        self.assertEqual(sum(sum(v.values()) for v in phases.values()), row["run"]["metrics"]["elapsed_ns"])


class CheckTests(unittest.TestCase):
    def rows(self):
        return [receipt(i, arm) for i, arm in enumerate(start._order())]

    def test_all_six_orders_once_and_separate_arm_medians(self):
        order = start._order()
        self.assertEqual(order, start._order())
        self.assertCountEqual([tuple(order[i:i+3]) for i in range(0, len(order), 3)],
                              permutations(("A", "A2", "C")))
        result = start._check(self.rows(), EXPECTED, 1, POWER)
        self.assertTrue(result["same_bits"])
        for arm in ("A", "A2", "C"):
            scales = [i+1 for i, a in enumerate(order) if a == arm]
            values = result["processes"][arm]
            self.assertEqual(len(values), 6)
            self.assertEqual([v["ttft_ns"] for v in values], [10*s for s in scales])
            self.assertTrue(all(v["cpu_percent"] == 50 for v in values))
            summary = result["medians"][arm]
            self.assertEqual(summary["ttft_ns"], 10*median(scales))
            self.assertEqual(summary["first"]["verify"], median(scales))
            self.assertEqual(summary["second"]["readback"], median(scales))

    def test_missing_extra_or_impossible_edges(self):
        for edges in ([], [1]*14, [1]*13, [1.0]*13, [0]*13, [3, 2]+[3]*11,
                      [1]*8+[11]*5, [1]*9+[9]*4, [1]*9+[11]*3+[16]):
            row = receipt(0, "A")
            row["edges_ns"] = [row["start_ns"]+v for v in edges]
            with self.subTest(edges=edges), self.assertRaises(ValueError):
                start._phases(row)

    def test_control_plan_interval_and_guard_against_pooling(self):
        order = start._order(True)
        self.assertEqual(len(order), 72)
        self.assertCountEqual([tuple(order[i:i+2]) for i in range(0, 72, 2)],
                              [("A", "A2"), ("A2", "A")]*18)
        rows = [receipt(i, arm) for i, arm in enumerate(order)]
        result = start._check(rows, EXPECTED, 1, POWER, controls=True)
        self.assertEqual(set(result["processes"]), {"A", "A2"})
        a = [{"ttft_ns": 100}]*36
        for b, detected, within in (([100]*36, False, True), ([102]*36, True, False),
                                    ([90, 110]*18, False, False)):
            paired = start._paired({"A": a, "A2": [{"ttft_ns": t} for t in b]})
            self.assertEqual(paired["difference_detected"], detected)
            self.assertEqual(paired["within_one_percent_both_directions"], within)
        with self.assertRaises(ValueError):
            start._check(rows[:-2], EXPECTED, 1, POWER, controls=True)

    def test_invalid_cpu_interval_never_counts_as_quiet(self):
        samples = [[90, 100, 0], [89, 99, 0]]
        self.assertFalse(start._ready(samples))
        self.assertTrue(start._ready([*samples, [179, 199, 0]]))
        self.assertIsNone(start._cpu_percent(*samples))
        with self.assertRaises(ValueError):
            start._ready([[1, 2, 3], [0, 0]])

    def test_reject_incomplete_repeated_wrong_model_or_changed_profile(self):
        cases = {
            "missing process": lambda rows: rows.pop(),
            "extra process": lambda rows: rows.append(rows[0]),
            "wrong arm": lambda rows: rows[0].update(arm=rows[1]["arm"]),
            "slot": lambda rows: rows[0].update(slot=1),
            "boolean slot": lambda rows: rows[0].update(slot=False),
            "wrong model": lambda rows: rows[0].update(source_sha256="a"*64),
            "repeat pid and creation": lambda rows: rows[1].update(pid=100, created=500),
            "repeat run": lambda rows: rows[1]["run"].update(run_id=rows[0]["run"]["run_id"]),
            "bad run id": lambda rows: rows[0]["run"].update(run_id="invalid"),
            "different prompt": lambda rows: rows[0]["run"].update(prompt_ids=[28]),
            "different token": lambda rows: rows[-1]["run"].update(tokens=[0, 4]),
            "different bits": lambda rows: rows[-1]["run"]["logits_sha256"].reverse(),
            "forged TTFT": lambda rows: rows[0]["run"]["metrics"].update(ttft_ns=11),
            "busy CPU": lambda rows: rows[0].update(preflight_cpu=[[0, 0, 0], [75, 100, 0]]),
            "late preflight": lambda rows: rows[0].update(preflight_cpu=[[0, 0, 0], [111, 120, 0]]),
            "power": lambda rows: rows[0]["power_after"].update(ac=0),
        }
        for name, change in cases.items():
            rows = self.rows()
            change(rows)
            with self.subTest(name=name), self.assertRaises(ValueError):
                start._check(rows, EXPECTED, 1, POWER)

    def test_process_ranges_and_nonoverlapping_clocks(self):
        for key, value in (("pid", True), ("pid", 0), ("pid", 1 << 32), ("created", 0),
                           ("created", 1 << 64), ("created", 501.0), ("launched_ns", 1017),
                           ("launched_ns", 1999.0), ("start_ns", 1998), ("end_ns", 2029),
                           ("end_ns", 2031.0), ("exited_ns", 2030), ("exited_ns", 2032.0)):
            rows = self.rows()
            rows[1][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                start._check(rows, EXPECTED, 1, POWER)

    def test_cli_validates_profiles_and_preserves_receipts_without_activation(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            root = Path(tmp)
            a, c = root/"a.json", root/"c.json"
            original, candidate = profile("capture", steps=56), profile("capture", steps=56)
            a.write_text(json.dumps(original))
            candidate.update(source_kind="external", layout=dict(sha256=start.pilot.CANDIDATE),
                             paired=dict(same_bits=True, matched_runs=13, control_sha256=start.pilot._hash(a)))
            runtime = {k: original[k] for k in ("ort", "settings")}
            for drift in (False, True):
                if drift:
                    case = candidate["cases"][0]
                    for run in (case["warmup"], *case["runs"]):
                        run["logits_sha256"][-1] = "f"*64
                c.write_text(json.dumps(candidate))
                directory = root / ("drift" if drift else "valid")
                with (self.subTest(drift=drift), patch.object(start.ref, "pin"),
                      patch.object(start.external, "verified"),
                      patch.object(start.pilot, "_runtime", return_value=runtime),
                      patch.object(start.pilot, "_controller", return_value={"Name": "Intel Arc"}),
                      patch.object(start.pilot, "_power", return_value=POWER),
                      patch.object(start.pilot, "_prompt", return_value=(None, None, [19556])),
                      patch.object(start, "_observe", side_effect=lambda _, i, arm: receipt(i, arm)) as observe):
                    code = start.main(["--directory", str(directory), "--length", "1", "--model", "a",
                                       "--external", "c", "--tokenizer", "file",
                                       "--native-profile", str(a), "--external-profile", str(c)])
                    result = json.loads((directory/"result.json").read_bytes())
                    self.assertFalse(result["optimization_accepted"])
                    self.assertEqual(result["complete"], not drift)
                    self.assertEqual(code, 2 if drift else 0)
                    self.assertEqual(observe.call_count, 0 if drift else 18)
                    if not drift:
                        self.assertEqual(result["plan_sha256"], start.pilot._hash(directory/"plan.json"))
                        self.assertEqual(result["reports"], [start.pilot._hash(directory/f"{i:02d}.json")
                                                            for i in range(18)])
