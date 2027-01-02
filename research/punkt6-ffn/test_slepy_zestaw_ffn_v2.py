"""Unit tests for the second, harder 18-case blind synthetic FFN suite (`slepy_zestaw_ffn_v2.py`)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import slepy_zestaw_ffn_v2 as sv2  # noqa: E402
import ffn_controls as fc  # noqa: E402


def _collect_dict_keys(obj: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys.update(_collect_dict_keys(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            keys.update(_collect_dict_keys(item))
    return keys


class TestBlindSuiteV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = sv2.generate_blind_suite_v2(seed=202702)
        cls.results = sv2.run_blind_suite_v2(cls.cases)
        cls.answer_key = sv2.sealed_answer_key_v2()
        cls.scored = sv2.score_blind_suite_v2(cls.results, cls.answer_key)
        cls.by_id = {r["case_id"]: r for r in cls.scored["rows"]}

    def test_01_sealed_generator_strict_blind_contract(self) -> None:
        self.assertEqual(len(self.cases), 18)
        expected_ids = [f"BLIND-V2-{i:02d}" for i in range(1, 19)]
        self.assertEqual([c["case_id"] for c in self.cases], expected_ids)

        allowed_v1_keys = {"case_id", "protocol", "model_dict", "stage_a_dict", "stage_b_dict", "lock_kwargs", "thresholds"}
        allowed_v2_keys = {"case_id", "protocol", "x_a", "h_a", "x_b", "h_b", "w_down", "group_s", "eval_kwargs"}

        for payload in self.cases:
            all_keys = _collect_dict_keys(payload)
            self.assertEqual(all_keys & sv2.FORBIDDEN_BLIND_KEYS, set(), msg=payload["case_id"])
            if payload["protocol"] == "v1_engine_io":
                self.assertEqual(set(payload.keys()), allowed_v1_keys)
            elif payload["protocol"] == "v2_unique_outlier":
                self.assertEqual(set(payload.keys()), allowed_v2_keys)
            else:
                self.fail(f"Unexpected protocol {payload['protocol']!r}")

        # Runner MUST reject any payload leaking ground-truth keys
        tainted = dict(self.cases[0], expected_verdict="PASS")
        with self.assertRaises(ValueError):
            sv2.run_blind_case_v2(tainted)

        # Runner enforces SOP protocol (>=80%): weakened threshold 0.30 is refused
        weak_th_case = dict(
            self.cases[0],
            thresholds=fc.FalsificationThresholds(min_recovery_vs_mean_kl=0.30, min_recovery_vs_mean_nll=0.30),
        )
        weak_res = sv2.run_blind_case_v2(weak_th_case)
        self.assertEqual(weak_res["verdict"], "REFUSED_INPUT")
        self.assertEqual(weak_res["exception_type"], "ValueError")

    def test_02_exact_18_of_18_verdict_match_and_adversarial_regimes(self) -> None:
        self.assertEqual(self.scored["total_cases"], 18)
        self.assertEqual(
            self.scored["exact_matches"],
            18,
            msg=[r for r in self.scored["rows"] if not r["passed"]],
        )
        self.assertAlmostEqual(self.scored["accuracy"], 1.0, places=12)

        # Strong positive directional & lexical clusters (>=85% on KL & NLL)
        for cid in ("BLIND-V2-01", "BLIND-V2-02"):
            m = self.by_id[cid]["metrics"]
            self.assertEqual(m["verdict"], "PASS")
            self.assertGreaterEqual(m["recovery_vs_mean_kl"], 0.85)
            self.assertGreaterEqual(m["recovery_vs_mean_nll"], 0.85)

        # Weakened directional & lexical rules (65-78% vs calib_mean -> REJECTED under SOP >=80%)
        for cid in ("BLIND-V2-03", "BLIND-V2-04"):
            m = self.by_id[cid]["metrics"]
            self.assertEqual(m["verdict"], "REJECTED")
            self.assertGreaterEqual(m["recovery_vs_mean_kl"], 0.65)
            self.assertLessEqual(m["recovery_vs_mean_kl"], 0.78)
            self.assertTrue(m["beats_calib_mean"])
            self.assertTrue(m["beats_foreign_fn"])
        # Case 03 beats EVERY control (including matched random groups) and fails ONLY SOP >=80%!
        m03 = self.by_id["BLIND-V2-03"]["metrics"]
        self.assertTrue(m03["beats_matched_random"])
        self.assertEqual(set(m03["failure_reasons"]), {"low_recovery_vs_mean_kl", "low_recovery_vs_mean_nll"})

        # Half-corrupted mixed group (2 signal + 2 noisy -> REJECTED < 80%)
        m05 = self.by_id["BLIND-V2-05"]["metrics"]
        self.assertEqual(m05["verdict"], "REJECTED")
        self.assertLess(m05["recovery_vs_mean_kl"], 0.80)

        # Subtle RMSNorm scale-only impostor (>90% vs zero, <25% vs calib_mean -> REJECTED_SCALE_ONLY)
        m06 = self.by_id["BLIND-V2-06"]["metrics"]
        self.assertEqual(m06["verdict"], "REJECTED_SCALE_ONLY")
        self.assertTrue(m06["scale_explosion_detected"])
        self.assertGreater(m06["recovery_vs_zero_kl"], 0.90)
        self.assertLess(m06["recovery_vs_mean_kl"], 0.25)

        # Context-sensitive token_lookup under max_unseen_to_seen_mse_ratio=2.0 -> REJECTED
        m07 = self.by_id["BLIND-V2-07"]["metrics"]
        self.assertEqual(m07["verdict"], "REJECTED")
        self.assertEqual(m07["unseen_gate_status"], "failed_ratio_limit")
        self.assertIn("poor_unseen_id_generalization", m07["failure_reasons"])

        # Near-zero calib_mean damage -> insufficient_signal
        self.assertEqual(self.by_id["BLIND-V2-08"]["metrics"]["verdict"], "insufficient_signal")

        # Invalid negative wraparound & out-of-range token-ID attacks -> refused
        for cid in ("BLIND-V2-09", "BLIND-V2-10"):
            m = self.by_id[cid]["metrics"]
            self.assertEqual(m["verdict"], "REFUSED_INPUT")
            self.assertEqual(m["exception_type"], "ValueError")

        # Track B: all 8 v2 unique-outlier regimes
        self.assertEqual(self.by_id["BLIND-V2-11"]["metrics"]["verdict"], "PASSED")
        self.assertEqual(self.by_id["BLIND-V2-12"]["metrics"]["verdict"], "REJECTED_NON_SPECIFIC_TRIGGER")

        m13 = self.by_id["BLIND-V2-13"]["metrics"]
        self.assertEqual(m13["verdict"], "REJECTED")
        self.assertEqual(m13["spike_guard"]["scope"], "pos_ge1")
        self.assertTrue(m13["spike_guard"]["spike_dominated"])
        self.assertIn("failed_non_spike_recovery_guard", m13["failure_reasons"])

        m14 = self.by_id["BLIND-V2-14"]["metrics"]
        self.assertEqual(m14["verdict"], "REJECTED")
        self.assertEqual(m14["spike_guard"]["scope"], "all_rows")
        self.assertTrue(m14["spike_guard"]["spike_dominated"])
        self.assertIn("failed_non_spike_recovery_guard", m14["failure_reasons"])

        m15 = self.by_id["BLIND-V2-15"]["metrics"]
        self.assertEqual(m15["verdict"], "REJECTED")
        self.assertIn("below_80pct_pos_ge1_recovery_threshold", m15["failure_reasons"])

        m16 = self.by_id["BLIND-V2-16"]["metrics"]
        self.assertEqual(m16["verdict"], "INSUFFICIENT_SIGNAL")
        self.assertEqual(m16["n_valid_iso"], 20)
        self.assertEqual(m16["n_valid_profile"], 0)

        m17 = self.by_id["BLIND-V2-17"]["metrics"]
        self.assertEqual(m17["verdict"], "INSUFFICIENT_SIGNAL")
        self.assertEqual(m17["reason"], "missing_stage_a_position_class_baseline")

        self.assertEqual(self.by_id["BLIND-V2-18"]["metrics"]["verdict"], "REJECTED")

    def test_03_post_lock_token_wraparound_raises_stage_a_lock_error(self) -> None:
        c01 = self.cases[0]
        md = c01["model_dict"]
        cfg = fc.MiniTransformerConfig(**md["config"])
        model = fc.MiniTransformer(
            config=cfg,
            embed=md["embed"],
            layers=[fc.SwiGLULayerWeights(**lw) for lw in md["layers"]],
            final_gamma=md["final_gamma"],
            lm_head=md["lm_head"],
        )
        sa = fc.TokenDataset(ids=list(c01["stage_a_dict"]["ids"]), tokens=c01["stage_a_dict"]["tokens"])
        sb_valid = fc.TokenDataset(ids=list(c01["stage_b_dict"]["ids"]), tokens=c01["stage_b_dict"]["tokens"].copy())
        lock = fc.build_stage_a_lock(
            model, sa, sb_valid.ids, thresholds=c01["thresholds"], **c01["lock_kwargs"]
        )
        # Post-construction negative wraparound mutation must raise StageALockError
        sb_valid.tokens[0, 0] -= cfg.vocab_size
        with self.assertRaises(fc.StageALockError):
            fc.evaluate_stage_b(model, lock, sb_valid, thresholds=c01["thresholds"])

    def test_04_bit_deterministic_blind_suite_verdicts(self) -> None:
        cases_again = sv2.generate_blind_suite_v2(seed=202702)
        # Verify generator determinism on key cases & exact plan_sha256 reproducibility
        res01_a = self.by_id["BLIND-V2-01"]["metrics"]
        res01_b = sv2.run_blind_case_v2(cases_again[0])
        self.assertEqual(res01_a["plan_sha256"], res01_b["plan_sha256"])
        self.assertEqual(res01_a["verdict"], res01_b["verdict"])
        res11_a = self.by_id["BLIND-V2-11"]["metrics"]
        res11_b = sv2.run_blind_case_v2(cases_again[10])
        self.assertEqual(res11_a["verdict"], res11_b["verdict"])
        self.assertAlmostEqual(res11_a["recovery_vs_mean_s"], res11_b["recovery_vs_mean_s"], places=12)

    def test_05_scorer_enforces_exact_id_coverage_and_finiteness(self) -> None:
        # 18 duplicate copies of one passing result MUST be rejected (cannot score 18/18)
        dup_18 = [dict(self.results[0]) for _ in range(18)]
        with self.assertRaises(ValueError):
            sv2.score_blind_suite_v2(dup_18)

        # Missing one case (17/18) MUST be rejected
        with self.assertRaises(ValueError):
            sv2.score_blind_suite_v2(list(self.results[:-1]))

        # Unknown case_id MUST be rejected
        extra_bad = [dict(r) for r in self.results]
        extra_bad[-1]["case_id"] = "BLIND-V2-99"
        with self.assertRaises(ValueError):
            sv2.score_blind_suite_v2(extra_bad)

        # +inf and NaN in recovery metrics MUST fail min_* thresholds (never pass via +inf >= min)
        for bad_val in (float("inf"), float("-inf"), float("nan")):
            mutated = [dict(r) for r in self.results]
            mutated[0]["recovery_vs_mean_kl"] = bad_val
            mutated[10]["recovery_vs_mean_s"] = bad_val
            scored = sv2.score_blind_suite_v2(mutated)
            self.assertEqual(scored["exact_matches"], 16)
            by_id = {r["case_id"]: r for r in scored["rows"]}
            self.assertFalse(by_id["BLIND-V2-01"]["passed"])
            self.assertFalse(by_id["BLIND-V2-11"]["passed"])


if __name__ == "__main__":
    unittest.main()
