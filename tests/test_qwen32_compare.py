"""Synthetic CPU traces only. No weights, inference or timings."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from struct import pack_into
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
        self.assertEqual(data["limitations"], ["synthetic", "short-or-incomplete-suite", "no-reference-repeat", "logits-only"])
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
        rows = self.aim["cases"][0]["prefill_rows"]
        rows[-1]["logits_sha256"] = steps[0]["logits_sha256"] = "a"*64
        steps[1]["token"] = 777
        self.save()
        rc, report = self.cli()
        self.assertEqual(rc, 1)
        diff = report["first_difference"]
        self.assertEqual((diff["field"], diff["phase"], diff["row"]), ("logits_sha256", "prefill", 1))
        rows[-1]["logits_sha256"] = steps[0]["logits_sha256"] = self.ref["cases"][0]["steps"][0]["logits_sha256"]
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
            chunks = [[n] if n <= 128 else [128, n-128]]
            prompt = dict(id=f"synthetic-{n}", prompt="x"*n, prompt_ids=[1]*n, prefill_chunks=chunks)
            paths = ["synthetic"] * (len(chunks[0]) + steps - 1)
            self.plan["cases"].append(dict(**prompt, kernels=dict.fromkeys(q.ROLES, paths), steps=steps))
            rows = [dict(row=i, argmax=3, logits_sha256="1"*64) for i in range(n)]
            records = [dict(token=3, active=n+i, phase="decode" if i else "prefill", input_token=3 if i else None,
                            logits_sha256="1"*64, kv_sha256="2"*64, trace=[]) for i in range(steps)]
            for run in (self.ref, self.aim):
                run["cases"].append(dict(**prompt, kernels=paths, reset=True, steps=records, prefill_rows=rows))
        self.save()
        self.assertEqual(self.compare()["limitations"], ["synthetic", "no-reference-repeat"])
        for obj in (self.plan, self.ref, self.aim):
            obj["config"]["llama_revision"] = "fd36a77cf" + "0"*31
        self.save()
        self.assertEqual(self.compare()["limitations"], ["synthetic", "alternate-reference", "no-reference-repeat"])

    def test_prefill_lengths_keep_separate_row_fingerprints_and_argmax(self):
        for obj in (self.plan, self.ref, self.aim):
            obj["cases"].clear()
        for n in (7, 8, 9):
            c = dict(id=f"p{n}", prompt="x"*n, prompt_ids=[1]*n, prefill_chunks=[[n]])
            paths = ["synthetic-small" if n < 8 else "synthetic-big"]
            self.plan["cases"].append(dict(**c, steps=0, kernels=dict.fromkeys(q.ROLES, paths)))
            for run in (self.ref, self.aim):
                rows = [dict(row=i, argmax=i, logits_sha256="a"*64) for i in range(n)]
                if n >= 8:
                    rows[4].update(argmax=99, logits_sha256="b"*64)
                run["cases"].append(dict(**c, reset=True, prefill_rows=rows, kernels=paths, steps=[]))
        self.save()
        data = self.compare()
        self.assertEqual((data["steps"], data["prefill_rows"], data["first_difference"]), (0, 24, None))
        self.assertIn("prefill-only-cases", data["limitations"])
        self.assertIn("prefix-dependent-reference", data["limitations"])
        diff = data["prefix_difference"]
        self.assertEqual((diff["left_case"], diff["right_case"], diff["row"]), ("p7", "p8", 4))
        self.assertEqual(data["prefix_argmax_difference"]["left"], 4)
        # Copying the fifth prefill row from a shorter case is a mismatch even if the final row agrees.
        self.aim["cases"][1]["prefill_rows"][4] = self.aim["cases"][0]["prefill_rows"][4]
        self.save()
        diff = self.compare()["first_difference"]
        self.assertEqual((diff["case"], diff["phase"], diff["row"], diff["argmax"]),
                         ("p8", "prefill", 4, [99, 4]))

    def test_reject_actual_splitting_and_dispatch_change(self):
        case = self.aim["cases"][0]
        case["prefill_chunks"] = [[1, 1]]
        self.save()
        with self.assertRaisesRegex(ValueError, "prefill_chunks"):
            self.compare()
        case["prefill_chunks"] = [[2]]
        case["kernels"][0] = "other"
        self.save()
        with self.assertRaisesRegex(ValueError, "kernel sequence"):
            self.compare()
        for chunks in ([], [[0, 2]], [[True, 1]], [[3]], [[1]]):
            self.plan["cases"][0]["prefill_chunks"] = chunks
            with self.subTest(chunks=chunks), self.assertRaisesRegex(ValueError, "prefill_chunks"):
                q.validate_plan(self.plan)
        self.plan["cases"][0]["prefill_chunks"] = [[2]]
        self.plan["config"]["ubatch"] = 1
        with self.assertRaisesRegex(ValueError, "prefill_chunks"):
            q.validate_plan(self.plan)

    def test_reject_sampling_prefill_rows_as_generated_tokens(self):
        valid = deepcopy(self.aim)
        for key, value, i in (("phase", "decode", 0), ("input_token", 1, 0), ("token", 2, 0),
                              ("phase", "prefill", 1), ("input_token", 2, 1)):
            self.aim = deepcopy(valid)
            self.aim["cases"][0]["steps"][i][key] = value
            self.save()
            with self.subTest(key=key, i=i), self.assertRaises(ValueError):
                self.compare()
        self.aim = valid
        self.aim["cases"][0]["prefill_rows"].pop()
        self.save()
        with self.assertRaisesRegex(ValueError, "prefill rows"):
            self.compare()

    def test_independent_repeat_and_unstable_control(self):
        p, a, b = self.paths
        repeat = self.root / "repeat.json"
        with self.assertRaisesRegex(ValueError, "run_id"):
            q.compare(p, a, a, self.pin, aa=True)
        control = q.compare(p, a, repeat, self.pin, aa=True)
        self.assertEqual(control["comparison"], "A/A")
        self.assertIsNone(control["first_difference"])
        checked = q.compare(p, a, b, self.pin, repeat_path=repeat)
        self.assertNotIn("no-reference-repeat", checked["limitations"])
        self.assertIn("incomplete-reference-kv", checked["limitations"])
        record = json.loads(repeat.read_bytes())
        record["cases"][0]["prefill_rows"][0]["logits_sha256"] = "0"*64
        repeat.write_text(json.dumps(record), encoding="utf-8")
        data = q.compare(p, a, b, self.pin, repeat_path=repeat)
        self.assertEqual(data["status"], "unstable-reference")
        self.assertEqual(data["control"]["first_difference"]["row"], 0)
        self.assertEqual(q.compare(p, a, repeat, self.pin, aa=True)["status"], "unstable-reference")

    def test_aa_without_candidate_build_and_reject_same_executable_in_ac(self):
        self.plan["shared_operators"] = True
        self.save()
        self.assertIn("shared-operators", self.compare()["limitations"])
        self.plan["builds"]["aim"] = self.plan["builds"]["llama.cpp"]
        self.save()
        with self.assertRaisesRegex(ValueError, "distinct executables"):
            self.compare()
        del self.plan["builds"]["aim"], self.plan["cases"][0]["kernels"]["aim"]
        self.aim = deepcopy(self.ref)
        self.aim["run_id"] = "another-reference"
        self.save()
        self.assertEqual(q.compare(*self.paths, self.pin, aa=True)["comparison"], "A/A")
        with self.assertRaisesRegex(ValueError, "AIM build"):
            self.compare()

    def test_prefill_hashes_stream_reused_buffer_and_validate_width(self):
        row = bytearray(q.VOCAB * 4)
        pack_into("<ff", row, 12, 1.0, 1.0)
        first = sha256(row).hexdigest()

        def feed():
            yield row
            pack_into("<f", row, -4, 2.0)
            yield row

        self.assertEqual(q.fingerprint_rows(feed()), [
            dict(row=0, argmax=3, logits_sha256=first),
            dict(row=1, argmax=q.VOCAB - 1, logits_sha256=sha256(row).hexdigest())])
        pack_into("<f", row, 0, float("nan"))
        for invalid in ([], [b""], [row], [row[:-4]]):
            with self.assertRaises(ValueError):
                q.fingerprint_rows(invalid)

    def test_prefix_comparison_stops_at_divergent_id_and_separates_argmax(self):
        def case(name, ids, hashes, winners):
            return dict(id=name, prompt_ids=ids, prefill_rows=[
                dict(row=i, argmax=w, logits_sha256=h*64)
                for i, (h, w) in enumerate(zip(hashes, winners))])

        a = case("a", [1, 2, 3], "aaa", [10, 20, 30])
        b = case("b", [1, 9, 3], "abb", [10, 99, 99])
        self.assertEqual(q.prefix_differences([a, b]), (None, None))
        c = case("c", [1, 2, 3, 4], "bbbb", [10, 20, 80, 90])
        first, argmax = q.prefix_differences([a, b, c])
        self.assertEqual((first["left_case"], first["right_case"], first["row"]), ("a", "c", 0))
        self.assertEqual((argmax["row"], argmax["left"], argmax["right"]), (2, 30, 80))

    def test_same_prefix_difference_on_both_sides_is_a_limitation(self):
        for obj in (self.plan, self.ref, self.aim):
            case = deepcopy(obj["cases"][0])
            case["id"] = "synthetic-2"
            if obj is not self.plan:
                case["prefill_rows"][0]["logits_sha256"] = "f"*64
            obj["cases"].append(case)
        self.save()
        repeat = deepcopy(self.ref)
        repeat["run_id"] = "another-reference"
        path = self.root / "repeat.json"
        path.write_text(json.dumps(repeat), encoding="utf-8")
        for data in (q.compare(*self.paths, self.pin, repeat_path=path),
                     q.compare(*self.paths[:2], path, self.pin, aa=True)):
            self.assertEqual(data["status"], "preliminary")
            self.assertIn("prefix-dependent-reference", data["limitations"])
            self.assertEqual(data["prefix_difference"]["row"], 0)
            self.assertIsNone(data["prefix_argmax_difference"])
            self.assertIsNone(data["first_difference"])
