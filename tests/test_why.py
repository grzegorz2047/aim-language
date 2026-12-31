"""Wyjaśnienia decide wobec bezpośredniego przeliczenia kandydatów w Pythonie."""
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from aim_lang.records.why import conditions, explain, text
from aim_lang.core.contracts import save_tensors

ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "examples/decisions/crate.aim"
HEAD = "record R { a: u8 b: u8 check: u8 v: [u8; 4] p: [u8; 4] }\n"
WIDTH = 11


def decide(check, source="0..16", ready="", goal="maximize m", head=HEAD):
    end = "infeasible" if source.startswith("0") else "unknown"
    return f"{head}decide r: R {{ propose m from {source} {ready} check {check} {goal} else {end} }}"


class WhyTests(unittest.TestCase):
    def test_random_rules_match_direct_counting(self):
        rng = random.Random(5)
        terms = [("m", "m"), ("r.a", "r[0]"), ("r.b", "r[1]"), ("r.check", "r[2]"), ("r.v[1] * m", "r[4]*m"),
                 ("sum(i in 0..4, r.v[i] * bit(m, i))", "sum(r[3+i]*(m>>i&1) for i in range(4))"), ("7", "7")]
        signs = {"<=": lambda a, b: a-b, "<": lambda a, b: a-b+1, ">=": lambda a, b: b-a,
                 ">": lambda a, b: b-a+1, "==": lambda a, b: abs(a-b)}
        rows = np.random.default_rng(5).integers(0, 9, (12, WIDTH), np.uint8)
        blocked = 0
        for _ in range(25):
            rule = [(rng.choice(terms), rng.choice(list(signs)), rng.choice(terms)) for _ in range(rng.randint(1, 4))]
            source = rng.choice(["0..16", "0..1", "r.p limit 3"])
            report = explain(decide(" && ".join(f"{a[0]} {op} {b[0]}" for a, op, b in rule), source), rows)
            for item, r in zip(report, rows.tolist(), strict=True):
                choices = range(int(source[3:])) if source[0] == "0" else r[7:10]
                gaps = [[signs[op](eval(a[1], {"r": r, "m": m}), eval(b[1], {"r": r, "m": m}))
                         for a, op, b in rule] for m in choices]
                bad = [[gap > 0 for gap in row] for row in gaps]
                if not all(map(any, bad)):
                    self.assertEqual(item["reason"], "found")
                    continue
                self.assertEqual(item["reason"], "check")
                for i, entry in enumerate(item["conditions"]):
                    alone = [j for j, row in enumerate(bad) if row[i] and sum(row) == 1]
                    usable = alone or [j for j, row in enumerate(bad) if row[i]]
                    self.assertEqual(entry["passed"], sum(not row[i] for row in bad))
                    self.assertEqual(entry["blocked_alone"], len(alone))
                    blocked += len(alone)
                    if usable:
                        best = min(usable, key=lambda j: gaps[j][i])
                        self.assertEqual((entry["closest"], entry["missing"], entry["other_conditions_met"]),
                                         (choices[best], gaps[best][i], bool(alone)))
                    else:
                        self.assertNotIn("closest", entry)
        self.assertGreater(blocked, 20)

    def test_conditions_follow_the_source(self):
        for check, expected in (
                ("m > 3 && m < 2", ["m > 3", "m < 2"]),
                ("m > 3 && m < 2 || m == 1", ["m > 3 && m < 2 || m == 1"]),
                ("(m > 3 && m < 2) && r.check == 1", ["(m > 3 && m < 2)", "r.check == 1"]),
                ("m > 3 # uwaga && nic\n && m < 2 # koniec\n", ["m > 3", "m < 2"]),
                ("m > 3 && m < 2;", ["m > 3", "m < 2"])):
            with self.subTest(check=check):
                self.assertEqual([name for name, _ in conditions(decide(check))], expected)
                self.assertEqual(len(explain(decide(check), np.zeros((2, WIDTH), np.uint8))), 2)

    def test_spacing_does_not_change_the_report(self):
        rows = np.zeros((2, WIDTH), np.uint8)
        rows[1] = 3
        for goal in ("maximize", "minimize"):
            for tight, loose in ((f"check(m>20)&&m<1 {goal}(m)", f"check (m>20) && m<1 {goal} m"),
                                 (f"check m>20 {goal}(m)", f"check m>20 {goal} m"),
                                 (f"check(m>20)&&(m<1);{goal}(m);", f"check (m>20) && (m<1); {goal} m;"),
                                 (f"check!(m<=20)&&!(m>=1){goal}(m)", f"check !(m<=20) && !(m>=1) {goal} m")):
                reports = [explain(f"{HEAD}decide r: R {{ propose m from 0..16 {rule} else infeasible }}", rows)
                           for rule in (tight, loose)]
                for report in reports:
                    self.assertEqual([item["reason"] for item in report], ["check", "check"])
                    for item in report:
                        for entry in item["conditions"]:
                            entry["condition"] = entry["condition"].replace(" ", "")
                with self.subTest(rule=tight):
                    self.assertEqual(*reports)

    def test_exact_report_for_a_function(self):
        head = HEAD + "immutable fn twice(x: u8) -> u16 { return x * 2 }\n"
        report = explain(decide("twice(m) > 40 && m < 100", head=head), np.zeros((1, WIDTH), np.uint8))[0]
        self.assertEqual([c["condition"] for c in report["conditions"]], ["twice(m) > 40", "m < 100"])
        self.assertEqual(report["conditions"][0], dict(condition="twice(m) > 40", passed=0, blocked_alone=16,
                         undefined=0, closest=15, other_conditions_met=True, missing=11))
        self.assertEqual(report["conditions"][1]["passed"], 16)
        self.assertNotIn("closest", report["conditions"][1])

    def test_require_arithmetic_and_guarded_division(self):
        rows = np.zeros((2, WIDTH), np.uint8)
        rows[1, 0] = 5
        refused = explain(decide("m > 99", ready="require r.a > 0"), rows)
        self.assertEqual([r["reason"] for r in refused], ["require", "check"])
        failed = explain(decide("10 / r.a > 99"), rows)
        self.assertEqual([r["reason"] for r in failed], ["arithmetic", "check"])
        guarded = explain(decide("r.a != 0 && 10 / r.a > 99"), rows)
        first, second = guarded[0]["conditions"]
        self.assertEqual((first["passed"], first["blocked_alone"]), (0, 0))
        self.assertEqual((second["passed"], second["undefined"]), (0, 16))
        self.assertNotIn("missing", second)
        self.assertIn("nie da się obliczyć dla 16", text(guarded))

    def test_model_proposals_and_unknown(self):
        with tempfile.TemporaryDirectory() as folder:
            weight = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], np.float32)
            (Path(folder) / "n.safetensors").write_bytes(
                save_tensors({"weight": weight, "bias": np.zeros(3, np.float32)}, {}))
            head = HEAD + 'model net from "n.safetensors"\n'
            rows = np.array([[0, 0, 0, 1, 9, 5, 0, 0, 0, 0, 0]], np.uint8)
            item, = explain(decide("m == 0", "top(net(r.v), 2)", head=head), rows, folder)
        self.assertEqual((item["verdict"], item["candidates"]), ("UNKNOWN", 2))
        self.assertEqual((item["conditions"][0]["closest"], item["conditions"][0]["missing"]), (1, 1))

    def test_legal_names_and_maximum_expression_depth(self):
        for row, alias, ready in (("r","check",""), ("r","maximize",""), ("r","minimize",""),
                                  ("maximize","m",""), ("check","m","require check.a > 0")):
            with self.subTest(row=row, alias=alias):
                source = (f"record R {{ a:u8 }} decide {row}:R {{ propose {alias} from 0..4 "
                          f"{ready} check {alias} > {row}.a maximize {alias} else infeasible }}")
                report, = explain(source, np.array([[7]], np.uint8))
                self.assertEqual(report["conditions"][0]["missing"], 5)
        condition = "(" * 63 + "m > r.a" + ")" * 63
        row = np.full((1, WIDTH), 25, np.uint8)
        report, = explain(decide(condition), row)
        self.assertEqual(report["conditions"][0]["missing"], 11)

    def test_main_command(self):
        def run(*args):
            return subprocess.run([sys.executable, "-B", ROOT/"aim.py", "why", CRATE, *args],
                                  capture_output=True, timeout=60)
        row = CRATE.with_suffix(".csv").read_text("utf8").splitlines()[1].split(",")
        result = run("--bytes", *row, "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)[0]["conditions"][3]["missing"], 1)
        self.assertEqual(run("--by", *row).returncode, 2)
        self.assertEqual(run("--bytes", *row, *row).returncode, 1)

    def test_command(self):
        def run(*args):
            return subprocess.run([sys.executable, "-B", "-m", "aim_lang.records.why", *args], cwd=ROOT,
                                  capture_output=True, timeout=60)
        p = run(CRATE, "--rows", CRATE.with_suffix(".csv"), "--json")
        self.assertEqual(p.returncode, 0, p.stderr)
        report = json.loads(p.stdout)
        self.assertEqual([r["reason"] for r in report], ["found", "check"])
        self.assertEqual(report[1]["conditions"][3]["missing"], 1)
        self.assertIn("różnica 1", run(CRATE, "--rows", CRATE.with_suffix(".csv")).stdout.decode("utf-8"))
        for args in ((CRATE, "--bytes", "1"), (ROOT / "examples/decisions/order.aim", "--bytes", "1"),
                     (ROOT / "brak.aim", "--bytes", "1")):
            p = run(*args)
            self.assertEqual((p.returncode, p.stdout), (1, b""))
            self.assertNotIn(b"Traceback", p.stderr)


if __name__ == "__main__":
    unittest.main()
