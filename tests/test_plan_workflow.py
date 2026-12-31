"""AIM 4.1, 4.5, 4.7, 4.8 and 5.0. Exercise the public language and CLI."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from safetensors.numpy import load, save

from aim_lang.core.audit import audit
from aim_lang.frames.program import metadata, ort_session
from aim_lang.planning.planner import (certifies_lower_bound, encode_jobs, improve_plan, inspect_plan,
                     parse_plan, plan_jobs)
from aim_lang.planning.graph import PROPOSER
from tools.package_aim import build


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples/planning"


class PlanWorkflow(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cli = self.root / "aim.pyz"
        build(self.cli)

    def invoke(self, *args, rc=0, data=None):
        proc = subprocess.run([sys.executable, "-I", self.cli, *args], cwd=self.root, input=data,
                              capture_output=True, timeout=60)
        self.assertEqual(proc.returncode, rc, (proc.stdout, proc.stderr))
        self.assertNotIn(b"Traceback", proc.stderr)
        if rc:
            self.assertFalse(proc.stdout)
        return proc.stdout

    def test_syntax_and_fixed_budget(self):
        src = (DEMO / "shop.aim").read_text("utf8")
        checked = parse_plan("# polskie nazwy\n" + src.replace("shop", "oddział"), DEMO)
        self.assertEqual([checked.name, checked.budget, checked.mode], ["oddział", 3061, "exact"])
        for old, new in (("24", "25"), ("machines 2", "machines 3"), ("3061", "3060"),
                         ("exact", "reference"), ("exact", "lpt"), ("makespan", "income"),
                         ("safetensors", "onnx"), ("}", "} print 1")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                parse_plan(src.replace(old, new))
        for jobs, deadline in (([True], 1), ([0], 1), ([256], 1), ([1]*25, None),
                               ([], -1), ([1], 65535), ([2], 2.5)):
            with self.assertRaises(ValueError):
                encode_jobs(jobs, deadline)
        self.assertEqual(encode_jobs([1], 300), bytes([1, 1]) + bytes(23) + bytes([44, 1]))

    def test_masks_and_independent_graph(self):
        jobs = [3, 3, 2, 2, 2]
        masks = [3, 28, 0, 1, -1, 32]
        expected = [True, True, False, False, False, False]
        self.assertEqual(certifies_lower_bound(jobs, masks), expected)
        self.assertFalse(certifies_lower_bound([3, 3, 4], [4], 6)[0])
        session = ort_session((DEMO / "verify.onnx").read_bytes())
        result, = session.run(None, {"input": np.frombuffer(encode_jobs(jobs), np.uint8),
                                    "masks": np.array(masks, np.int64)})
        self.assertEqual(result.tolist(), expected)

    def test_compile_train_and_run_without_source_or_data(self):
        for name in ("fit.aim", "train.csv", "valid.csv"):
            shutil.copyfile(DEMO / name, self.root / name)
        self.invoke("check", "fit.aim", "--target", "plan")
        self.assertFalse((self.root / "fit.onnx").exists())
        self.invoke("train", "fit.aim")
        w = load((self.root / "fit.proposer.safetensors").read_bytes())[PROPOSER]
        np.testing.assert_array_equal(w, load((DEMO / "proposer.safetensors").read_bytes())[PROPOSER])
        self.invoke("build", "fit.aim")
        for name in ("fit.aim", "train.csv", "valid.csv", "fit.proposer.safetensors"):
            (self.root / name).unlink()
        for ext in (".onnx", ".safetensors"):
            info = json.loads(self.invoke("inspect", "fit"+ext, "--json"))
            self.assertEqual((info["proposals"], info["table_bytes"]), (8, 24488))
            result = json.loads(self.invoke("run", "fit"+ext, "--jobs", "1", "3", "3", "3", "5", "5", "--json"))
            self.assertEqual((result["path"], result["minutes"]), ("LEARNED", 10))
            self.assertEqual(result["jobs_a"] + result["jobs_b"], list(range(6)))

    def test_verify_raw_record_and_user_errors(self):
        args = ("--jobs", "3", "3", "4", "--deadline", "5", "--json")
        for name, verdict in (("shop", "INFEASIBLE"), ("fast", "UNKNOWN")):
            text = self.invoke("verify", DEMO / (name+".aim"), *args)
            self.assertEqual(json.loads(text)["verdict"], verdict)
            raw = self.invoke("run", DEMO / (name+".onnx"), "--stdin", "--json",
                              data=encode_jobs([3, 3, 4], 5))
            self.assertEqual(json.loads(raw), json.loads(text))
        for flags in (("--jobs", "0"), ("--deadline", "5"), ("--bytes", "1"), ("--jobs", "256"),
                      ("--rows-json", "--jobs"), ("--jobs", "--chunk-size", "2")):
            self.invoke("run", DEMO / "shop.onnx", *flags, rc=1)
        self.invoke("run", DEMO / "fast.safetensors", "--stdin", rc=1, data=bytes([25])+bytes(26))
        self.invoke("verify", ROOT / "examples/hello.aim", "--jobs", "2", rc=1)
        self.invoke("build", DEMO / "shop.aim", "-O", rc=1)
        self.assertEqual(json.loads(self.invoke("run", DEMO/"shop.onnx", "--jobs", "--json"))["minutes"], 0)

    def test_check_disjoint_groups_and_input_collision(self):
        for name in ("fit.aim", "shop.aim", "proposer.safetensors"):
            shutil.copyfile(DEMO / name, self.root / name)
        (self.root/"train.csv").write_text("1,2,3\n", "ascii")
        (self.root/"valid.csv").write_text("3,1,2\n", "ascii")
        self.invoke("check", "fit.aim", rc=1)
        source = self.root / "proposer.aim"
        (self.root / "shop.aim").rename(source)
        before = (self.root / "proposer.safetensors").read_bytes()
        self.invoke("build", source, rc=1)
        self.assertEqual((self.root / "proposer.safetensors").read_bytes(), before)

    def test_promote_requires_strict_improvement_and_preserves_original(self):
        for ext in (".safetensors", ".onnx"):
            path = DEMO / ("starter" + ext)
            original = path.read_bytes()
            updated = self.root / ("new" + ext)
            report = json.loads(self.invoke("improve-plan", path, DEMO / "proposer.safetensors",
                                            "--validate", DEMO / "valid.csv", "-o", updated, "--json"))
            self.assertEqual((report["before"], report["after"], report["regressions"]), (154, 245, []))
            self.assertEqual(path.read_bytes(), original)
            control = json.loads(self.invoke("audit", path, updated, "--model", "proposer",
                                             "--require-change", "--json"))
            self.assertEqual(control["changed_tensors"], [PROPOSER])
            self.assertFalse(audit(path, updated, name="other")["ok"])
            self.assertFalse(audit(path, path, name="proposer", require_change=True)["ok"])
            with self.assertRaisesRegex(ValueError, "Regresja"):
                improve_plan(updated, DEMO / "initial.safetensors", DEMO / "valid.csv")
            with self.assertRaisesRegex(ValueError, "Brak dodatkowych"):
                improve_plan(updated, DEMO / "proposer.safetensors", DEMO / "valid.csv")
            self.assertFalse(updated.with_suffix(".updated"+ext).exists())
            with self.assertRaises(ValueError):
                improve_plan(path, DEMO / "proposer.safetensors", DEMO / "valid.csv", updated)

    def test_validation_cannot_reuse_training_groups(self):
        val = self.root / "check.csv"
        out = self.root / "up.onnx"
        train = DEMO / "train.csv"
        args = (DEMO / "starter.onnx", DEMO / "proposer.safetensors", val, out)
        val.write_bytes(train.read_bytes())
        with self.assertRaisesRegex(ValueError, "kopią"):
            improve_plan(*args)
        row = train.read_text().splitlines()[0]
        val.write_text(",".join(reversed(row.split(","))) + "\n","ascii")
        with self.assertRaisesRegex(ValueError, "grupy"):
            improve_plan(*args)
        self.assertFalse(out.exists())
        for data, target in [(train, out), (val, out), (val, self.root / "absent/out.onnx")]:
            proc = subprocess.run([sys.executable, "-I", self.cli, "improve-plan", args[0], args[1],
                                   "--validate", data, "-o", target, "--json"],
                                  capture_output=True, timeout=30)
            self.assertEqual(proc.returncode, 1)
            error = json.loads(proc.stdout)
            self.assertFalse(error["ok"])
            self.assertNotIn(".aim-", error["error"])
        bad = np.zeros((8, 24), np.float32)
        bad[1, 1] = -0.0
        from aim_lang.planning.training import load_proposer
        with self.assertRaises(ValueError):
            load_proposer(save({PROPOSER: bad}))
        first = "1,3,3,3,5,5\n"
        val.write_text(first * 3, "ascii")
        raw = load((DEMO / "proposer.safetensors").read_bytes())
        empty_meta = self.root / "other.safetensors"
        empty_meta.write_bytes(save(raw))
        with self.assertRaisesRegex(ValueError, "minimum"):
            improve_plan(args[0], empty_meta, val, out)
        val.write_text(first * 3 + "3,3,4\n", "ascii")
        stats = improve_plan(args[0], empty_meta, val, out, min_groups=2)
        self.assertEqual((stats["rows"], stats["groups"], len(stats["warnings"])), (4, 2, 2))

    def test_explicit_budget_accepts_only_positive_net_change(self):
        val = self.root / "sample.csv"
        val.write_text("1,3,3,3,5,5\n2,3,4\n4,3,7\n", "ascii")
        from aim_lang.planning.training import _dataset
        from aim_lang.planning.planner import RejectedUpdate
        data = _dataset(val)
        args = DEMO / "starter.safetensors", DEMO / "proposer.safetensors", val, self.root / "new.safetensors"
        def score(ids):
            return dict(sha256=data.digest, confirmed_rows=ids, confirmed=len(ids), rows=3, groups=3)
        with patch("aim_lang.planning.planner.score_proposer", side_effect=[score([1]), score([2, 3])]):
            with self.assertRaises(RejectedUpdate) as caught:
                improve_plan(*args, min_groups=3)
            self.assertEqual(caught.exception.details["regressions"], [1])
            self.assertFalse(args[3].exists())
        with patch("aim_lang.planning.planner.score_proposer", side_effect=[score([1]), score([2])]):
            with self.assertRaisesRegex(ValueError, "Brak dodatkowych"):
                improve_plan(*args, min_groups=3, max_regressions=1)
        with patch("aim_lang.planning.planner.score_proposer", side_effect=[score([1]), score([2, 3])]):
            stats = improve_plan(*args, min_groups=3, max_regressions=1)
            self.assertEqual(stats["regressions"], [1])
            self.assertTrue(stats["audit"]["ok"])
        self.assertTrue(args[3].exists())

    def test_training_split_ignores_units_and_order(self):
        from aim_lang.planning.training import train_proposer
        a, b = self.root / "a.csv", self.root / "b.csv"
        a.write_text("3,3,2,2,2\n", "ascii")
        b.write_text("4,6,6,4,4\n", "ascii")
        with self.assertRaisesRegex(ValueError, "grupy"):
            train_proposer(a, b)

    def test_mutated_verifier_is_rejected_even_before_validation(self):
        for ext in (".safetensors", ".onnx"):
            original = DEMO / ("shop" + ext)
            raw = original.read_bytes()
            other = self.root / ("invalid" + ext)
            if ext == ".safetensors":
                tensors = load(raw)
                tensors["plan.bits"] = tensors["plan.bits"].copy()
                tensors["plan.bits"][0] = 2
                raw = save(tensors, metadata=metadata(raw, ext))
            else:
                model = onnx.load_model_from_string(raw)
                node = next(n for n in model.graph.node if n.op_type == "If")
                node.attribute[0].g.node[0].op_type = "Identity"
                node.attribute[0].g.name = "edited"
                raw = model.SerializeToString()
            other.write_bytes(raw)
            self.assertFalse(audit(original, other, name="proposer")["ok"])
            with self.assertRaises(ValueError):
                inspect_plan(raw, ext)
            with patch("aim_lang.planning.planner.score_proposer", side_effect=AssertionError):
                with self.assertRaises(ValueError):
                    improve_plan(other, DEMO / "initial.safetensors", DEMO / "valid.csv")
            self.assertFalse(other.with_suffix(".updated"+ext).exists())


class Conformance50(unittest.TestCase):
    def test_fifteen_portable_records(self):
        cases = json.loads((ROOT / "conformance/cases-5.0.json").read_text("utf8"))
        self.assertEqual(len(cases), 15)
        self.assertEqual({c["verdict"] for c in cases}, {"INFEASIBLE", "UNKNOWN", "OPTIMAL"})
        for name in ("shop", "fast", "direct"):
            source = (DEMO / (name+".aim")).read_text("utf8")
            safe, graph = parse_plan(source, DEMO).compile()
            left = load(safe)
            right = load((DEMO / (name+".safetensors")).read_bytes())
            sessions = [ort_session(raw) for raw in (graph, (DEMO / (name+".onnx")).read_bytes())]
            for case in cases:
                if case["source"] != name:
                    continue
                jobs, end = case["jobs"], case["deadline"]
                for tensors in (left, right):
                    value = plan_jobs(tensors, jobs, end)
                    self.assertEqual(dict(source=name, **{k: value[k] for k in case if k != "source"}), case)
                record = np.frombuffer(encode_jobs(jobs, end), np.uint8)
                for session in sessions:
                    values, path, status = session.run(None, {"input": record})
                    label = ["UNKNOWN", "OPTIMAL", "INFEASIBLE"][values[0]]
                    route = ["NONE", "DEADLINE", "LPT", "REPAIR", "LEARNED", "EXACT"][path.item()]
                    self.assertEqual([label, *values[1:], route, status.item()],
                                     [case[k] for k in ("verdict", "mask", "a", "b", "minutes", "path", "status")])
