"""Rebuild a synthetic pilot and audit its aggregation without launching workers."""

from contextlib import redirect_stderr
from io import StringIO
from itertools import permutations
import json
import math
import unittest
from unittest.mock import patch

from tests.test_bench_smol_pilot25 import SyntheticPilot, generation
from tests.test_compare_smol_reference25 import report as profile
from tools.qwen4 import audit_smol_method as audit


class DesignTests(unittest.TestCase):
    def test_schedule_balances_every_pack_and_replays_its_seed(self):
        order = audit.schedule(250608)
        self.assertEqual(order, audit.schedule(250608))
        self.assertNotEqual(order, audit.schedule(250609))
        self.assertEqual(len(order), 55)
        self.assertGreater(len({str(pack) for pack in order}), 1)
        for pack in order:
            self.assertCountEqual(map(tuple, pack), permutations(("A", "A2", "C")))
        for invalid in (-1, True, 1.0, None):
            with self.subTest(seed=invalid), self.assertRaises(ValueError):
                audit.schedule(invalid)

    def test_describe_preserves_speed_units_but_counts_higher_costs(self):
        rows = [{a: dict.fromkeys(audit.stats.ENDPOINTS, 100) for a in ("A", "A2", "C")} for _ in range(2)]
        rows[0]["C"].update(ttft_ns=125, decode_tokens_s=80)
        result = audit._describe(rows)
        self.assertEqual(set(result), {"A2_vs_A", "C_vs_A", "C_vs_A2"})
        for key, ratio in (("ttft_ns", 1.25), ("decode_tokens_s", .8)):
            data = result["C_vs_A"][key]
            self.assertAlmostEqual(data["change_percent"], 100*(math.sqrt(ratio)-1))
            self.assertAlmostEqual(data["log_ratio_sd_percent"], 100*abs(math.log(ratio))/math.sqrt(2))
            self.assertEqual(data["worst_cost_ratio"], 1.25)
            self.assertEqual(data["over_115_percent"], 1)

    def test_stress_distinguishes_missed_clustered_and_severe_stalls(self):
        cases = audit.stress()
        self.assertEqual(cases["steady_slower"]["state"], "outside")
        self.assertTrue(cases["steady_faster"]["conditional_iid"])
        self.assertFalse(cases["steady_faster"]["conditional_packs"])
        self.assertAlmostEqual(cases["steady_equal"]["mean_loss_percent"], 0)
        rare = cases["unseen_rare_stall"]
        self.assertEqual(rare["events"]["k_proc"], 0)
        self.assertAlmostEqual(rare["mean_loss_percent"], .9)
        self.assertEqual(rare["state"], "inside")
        self.assertFalse(rare["conditional_iid"])
        small = cases["two_sub_double"]
        self.assertEqual(small["events"]["at_least_double"], 0)
        self.assertAlmostEqual(small["mean_loss_percent"], 100*(1.9**(2/330)-1))
        self.assertFalse(small["conditional_iid"])
        for name, packs, clustered in (("cluster_inside", 1, True), ("cluster_across", 2, True),
                                       ("isolated", 2, False)):
            self.assertEqual(cases[name]["events"]["k_batch"], packs)
            self.assertEqual(cases[name]["events"]["clustered"], clustered)
            self.assertEqual(cases[name]["conditional_iid"], not clustered)
        self.assertEqual(cases["one_double"]["events"]["at_least_double"], 1)
        self.assertEqual(cases["above_bound"]["events"]["above_assumed_max"], 1)
        self.assertEqual(cases["many_stalls"]["events"]["positions"], list(range(41)))
        self.assertEqual(cases["many_stalls"]["independent_processes"]["hits"], 41)


class PilotAuditTests(SyntheticPilot):
    def full_pilot(self):
        a, c = self.directory.parent / "a.json", self.directory.parent / "c.json"
        a.write_text(json.dumps(profile("capture", steps=56)))
        candidate = profile("capture", steps=56)
        candidate.update(source_kind="external", layout=dict(sha256=audit.pilot.CANDIDATE),
                         paired=dict(same_bits=True, matched_runs=13, control_sha256=audit.pilot._hash(a)))
        c.write_text(json.dumps(candidate))
        self.simulate("--purpose", "pilot", "--native-profile", str(a), "--external-profile", str(c))

    def test_regroup_by_recorded_arm_and_only_five_warm_runs(self):
        self.full_pilot()
        original, revised = audit.regroup(self.directory, self.digest)
        self.assertEqual(len(original), 12)
        self.assertEqual(len(revised), 12)
        plan = json.loads((self.directory / "plan.json").read_bytes())
        for i, arms in enumerate(plan["protocol"]["order"]):
            for pos, arm in enumerate(arms):
                index = 3*i+pos
                before, after = original[i][arm], revised[i][arm]
                self.assertEqual(set(after), set(audit.stats.ENDPOINTS))
                warm = [generation(index, j)["metrics"] for j in range(2, 7)]
                for key in ("ttft_ns", "elapsed_ns", "decode_tokens_s"):
                    self.assertEqual(before[key], warm[2][key])
                    self.assertAlmostEqual(after[key], math.prod(r[key] for r in warm)**.2, places=7)
                for key in set(before)-{"ttft_ns", "elapsed_ns", "decode_tokens_s"}:
                    self.assertEqual(after[key], before[key])

    def test_recheck_digests_even_if_data_changed_after_pilot_validation(self):
        self.full_pilot()
        verified = audit.pilot.review(self.directory, self.digest)
        archived = audit.pilot._hash(self.directory / "result.json")
        with patch.object(audit.pilot, "review", return_value=verified) as review:
            audit.regroup(self.directory, self.digest, archived)
            review.assert_called_once_with(self.directory, self.digest, archived_result=archived)
            for name in ("plan.json", "000.record.json", "000.json"):
                path = self.directory / name
                raw = path.read_bytes()
                path.write_bytes(raw+b" ")
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Receipt changed"):
                    audit.regroup(self.directory, self.digest)
                path.write_bytes(raw)

    def test_cli_separates_pilot_from_schedule_and_never_promotes_or_overwrites(self):
        self.full_pilot()
        target = self.directory / "audit.json"
        args = ["--directory", str(self.directory), "--plan-sha256", self.digest,
                "--seed", "99", "--output", str(target)]
        self.assertEqual(audit.main(args), 0)
        raw = target.read_bytes()
        report = json.loads(raw)
        self.assertEqual(report["decision"], "inconclusive")
        self.assertFalse(report["optimization_accepted"])
        self.assertEqual(report["plan_sha256"], self.digest)
        self.assertEqual(report["observed_triplets"], 12)
        self.assertEqual(report["proposed_order"], dict(seed=99, packs=audit.schedule(99)))
        self.assertNotEqual(report["observed"]["pilot"], report["observed"]["revised"])
        self.assertFalse(report["counterexamples"]["optimization_accepted"])
        simulation = report["synthetic_series"]
        self.assertEqual((simulation["triplets"], simulation["comparison_count"]), (330, 52))
        self.assertEqual(simulation["decision"], "inconclusive")
        self.assertFalse(simulation["optimization_accepted"])
        self.assertFalse(simulation["conditional_iid"])
        self.assertEqual(simulation["example"]["events"]["positions"], [5, 7])
        self.assertTrue(simulation["example"]["events"]["clustered"])
        with redirect_stderr(StringIO()):
            unsafe = self.directory / "036.record.json"
            self.assertEqual(audit.main(args[:-1]+[str(unsafe)]), 2)
            self.assertFalse(unsafe.exists())
            self.assertEqual(audit.main(args), 2)
            self.assertEqual(target.read_bytes(), raw)
            (self.directory / "035.record.json").unlink()
            missing = self.directory / "incomplete.json"
            self.assertEqual(audit.main(args[:-1]+[str(missing)]), 2)
            self.assertFalse(missing.exists())

    def test_complete_smoke_cannot_be_substituted_for_a_pilot(self):
        self.simulate()
        with self.assertRaisesRegex(ValueError, "full 12-triplet pilot"):
            audit.regroup(self.directory, self.digest)
