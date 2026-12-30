"""Synthetic CPU traces only. No weights, inference or timings."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.qwen4 import qwen32_compare as q


class Qwen32CompareTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "próba"
        self.pin = q.example(self.root)
        self.paths = [self.root / (name + ".json") for name in ("plan", "reference", "candidate")]
        self.plan, self.ref, self.aim = [json.loads(p.read_bytes()) for p in self.paths]

    def compare(self):
        return q.compare(*self.paths, self.pin)

    def save(self):
        raw = json.dumps(self.plan).encode()
        self.paths[0].write_bytes(raw)
        self.pin = sha256(raw).hexdigest()
        for path, obj in zip(self.paths[1:], (self.ref, self.aim)):
            obj["plan_sha256"] = self.pin
            path.write_text(json.dumps(obj), encoding="utf-8")

    def cli(self):
        out = StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            rc = q.main(["check", *map(str, self.paths), "--plan-sha256", self.pin])
        return rc, json.loads(out.getvalue())

    def test_example_does_not_claim_kv_or_speed(self):
        rc, data = self.cli()
        self.assertEqual(rc, 3)
        self.assertEqual(data["limitations"], ["synthetic", "short-or-incomplete-suite", "logits-only"])
        self.assertEqual(data["steps"], 2)
        self.assertEqual(data["kv_compared"], 0)
        self.assertFalse(data["performance_evaluated"])
        with self.assertRaises(FileExistsError):
            q.example(self.root)

    def test_change_plan_or_repeat_json_key(self):
        self.paths[0].write_bytes(self.paths[0].read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "plan SHA"):
            self.compare()
        self.save()
        self.paths[1].write_bytes(b'{"role":"aim",' + self.paths[1].read_bytes()[1:])
        rc, data = self.cli()
        self.assertEqual(rc, 2)
        self.assertIn("duplicate JSON", data["error"])

    def test_both_runs_must_be_bound_even_if_identical(self):
        for run in (self.ref, self.aim):
            run["config"]["threads"] += 1
        self.save()
        with self.assertRaisesRegex(ValueError, "configuration"):
            self.compare()
        self.plan["config"]["threads"] += 1
        self.aim["build"]["executable_sha256"] = "a"*64
        self.save()
        with self.assertRaisesRegex(ValueError, "version"):
            self.compare()

    def test_reject_wrong_model_and_invalid_plan(self):
        for key, value in [("gguf_sha256", "0"*64), ("index_sha256", "b"*64),
                           ("llama_revision", "fd36a77cf"), ("backend", "sycl"),
                           ("threads", True), ("context", 512), ("ubatch", 257)]:
            plan = deepcopy(self.plan)
            plan["config"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                q.validate_plan(plan)
        for key, value in [("steps", True), ("steps", 255), ("steps", 0), ("prompt_ids", []),
                           ("prompt_ids", [q.VOCAB]), ("prompt_ids", [False])]:
            plan = deepcopy(self.plan)
            plan["cases"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                q.validate_plan(plan)
        self.plan["cases"] *= 2
        with self.assertRaisesRegex(ValueError, "case ID"):
            q.validate_plan(self.plan)

    def test_reject_changed_prompts_order_and_coverage(self):
        valid = deepcopy(self.aim)
        for path, value in [
            (["synthetic"], False), (["role"], "llama.cpp"), (["cases"], []),
            (["cases", 0, "id"], "other"), (["cases", 0, "prompt_ids"], [True, 2]),
            (["cases", 0, "prompt"], "Proba"), (["cases", 0, "reset"], 1),
            (["cases", 0, "steps"], []), (["cases", 0, "steps", 0, "token"], 3.0),
            (["cases", 0, "steps", 1, "active"], 2), (["cases", 0, "steps", 0, "kv_sha256"], ""),
            (["cases", 0, "steps", 0, "logits_sha256"], "a"*63), (["fast"], True),
        ]:
            self.aim = deepcopy(valid)
            obj = self.aim
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value
            self.save()
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.compare()

    def test_either_missing_kv_is_incomplete_and_present_kv_is_checked(self):
        for run in (self.ref, self.aim):
            run["cases"][0]["steps"][1]["kv_sha256"] = "a"*64
        self.ref["cases"][0]["steps"][0]["kv_sha256"] = "b"*64
        self.save()
        self.assertIn("partial-kv", self.compare()["limitations"])
        self.assertEqual(self.compare()["kv_compared"], 1)
        self.aim["cases"][0]["steps"][1]["kv_sha256"] = "c"*64
        self.save()
        diff = self.compare()["first_difference"]
        self.assertEqual((diff["case"], diff["field"], diff["phase"], diff["step"]),
                         ("synthetic-1", "kv_sha256", "decode", 1))

    def test_first_logit_and_token_difference(self):
        steps = self.aim["cases"][0]["steps"]
        steps[0]["logits_sha256"] = "a"*64
        steps[1]["token"] = 777
        self.save()
        rc, report = self.cli()
        self.assertEqual(rc, 1)
        diff = report["first_difference"]
        self.assertEqual((diff["field"], diff["phase"], diff["step"]), ("logits_sha256", "prefill", 0))
        steps[0]["logits_sha256"] = self.ref["cases"][0]["steps"][0]["logits_sha256"]
        self.save()
        self.assertEqual(self.compare()["first_difference"]["field"], "token")

    def test_signed_zero_located_in_optional_operator_trace(self):
        for run, value in ((self.ref, "00000000"), (self.aim, "00000080")):
            run["cases"][0]["steps"][1]["trace"] = [
                dict(layer=8, op="ffn.down", f32le="0000803f" + value)]
        self.save()
        diff = self.compare()["first_difference"]
        self.assertEqual((diff["step"], diff["layer"], diff["op"], diff["index"]), (1, 8, "ffn.down", 1))
        self.assertEqual(diff["candidate"], "00000080")
        self.aim["cases"][0]["steps"][1]["trace"][0]["layer"] = 7
        self.save()
        with self.assertRaisesRegex(ValueError, "layouts"):
            self.compare()

    def test_full_length_synthetic_remains_synthetic(self):
        self.plan["cases"].clear()
        for run in (self.ref, self.aim):
            run["cases"].clear()
        lengths = dict.fromkeys(q.LENGTHS, 1)
        lengths.update(q.LONG)
        for n, steps in lengths.items():
            prompt = dict(id=f"synthetic-{n}", prompt="x"*n, prompt_ids=[1]*n)
            self.plan["cases"].append(dict(**prompt, steps=steps))
            records = [dict(token=3, active=n+i, logits_sha256="1"*64, kv_sha256="2"*64, trace=[])
                       for i in range(steps)]
            for run in (self.ref, self.aim):
                run["cases"].append(dict(**prompt, reset=True, steps=records))
        self.save()
        self.assertEqual(self.compare()["limitations"], ["synthetic"])
        for obj in (self.plan, self.ref, self.aim):
            obj["config"]["llama_revision"] = "fd36a77cf" + "0"*31
        self.save()
        self.assertEqual(self.compare()["limitations"], ["synthetic", "alternate-reference"])
