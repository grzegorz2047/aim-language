r"""Comprehensive unittest suite for the pre-registered 480 x 5 = 2,400-pair
synthetic protocol & sealed-holdout evaluator (`protokol_2400_par.py`).

100% synthetic in-memory data only. Zero real models, zero real held 432-text data.

Run with (Windows PowerShell 5.1):
  $env:PYTHONDONTWRITEBYTECODE='1'
  PYTHONDONTWRITEBYTECODE=1 python -I -B -m unittest discover -s research/protokol-360m-2400 -p "test_*.py" -v
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from statistics import NormalDist
import subprocess
import sys
import unittest

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import protokol_2400_par as proto  # noqa: E402


def _fast_config(**overrides: object) -> proto.ProtocolConfig:
    """Standard pre-registered config with faster bootstrap draws for multi-test runs
    (retains exact 32 x 15 x 5 = 2,400 grid, 432 holdout, and exact decision thresholds).
    """
    defaults = {
        "bootstrap_draws_stage_a": 1000,
        "bootstrap_draws_stage_v": 2000,
        "bootstrap_draws_holdout": 2000,
    }
    defaults.update(overrides)
    return proto.ProtocolConfig(**defaults)  # type: ignore[arg-type]


class TestMathAndGate0Primitives(unittest.TestCase):
    """Exact verification of pure-Python Student-t math, IEEE-754 ULP, and real cross-process Gate 0."""

    def test_grid_dimensions_and_invariants(self) -> None:
        cfg = proto.ProtocolConfig()
        self.assertEqual(cfg.n_layers, 32)
        self.assertEqual(cfg.n_heads_per_layer, 15)
        self.assertEqual(cfg.n_heads, 480)
        self.assertEqual(len(cfg.rule_families), 5)
        self.assertEqual(cfg.n_total_pairs, 2400)
        self.assertEqual(cfg.max_selected_pairs, 1)
        self.assertEqual(cfg.holdout_n_docs, 432)
        # Attempting to relax max_selected_pairs > 1 must fail!
        with self.assertRaises(ValueError):
            proto.ProtocolConfig(max_selected_pairs=2)
        with self.assertRaises(ValueError):
            proto.ProtocolConfig(max_selected_pairs=0)

    def test_student_t_exact_analytical_identities(self) -> None:
        # df = 1 (Cauchy): exact one-sided quantile is cot(pi * alpha)
        for alpha in (0.1, 0.025, 0.005, 1e-4):
            exact = 1.0 / math.tan(math.pi * alpha)
            got = proto.student_t_crit_one_sided(1, alpha)
            self.assertAlmostEqual(got, exact, delta=exact * 1e-10)
            self.assertAlmostEqual(proto.student_t_sf(exact, 1), alpha, delta=1e-12)

        # df = 2: exact one-sided quantile is (1 - 2*alpha) / sqrt(2 * alpha * (1 - alpha))
        for alpha in (0.1, 0.025, 0.001, 1e-5):
            exact = (1.0 - 2.0 * alpha) / math.sqrt(2.0 * alpha * (1.0 - alpha))
            got = proto.student_t_crit_one_sided(2, alpha)
            self.assertAlmostEqual(got, exact, delta=exact * 1e-10)
            self.assertAlmostEqual(proto.student_t_sf(exact, 2), alpha, delta=1e-12)

        # Large df approaches standard Normal
        z_bonf = NormalDist().inv_cdf(1.0 - 0.05 / 2400.0)
        t_large = proto.student_t_crit_one_sided(100_000, 0.05 / 2400.0)
        self.assertAlmostEqual(t_large, z_bonf, delta=1e-3)

    def test_ieee754_ulp_distance_exactness(self) -> None:
        # Identical arrays & +0.0 vs -0.0 -> 0 ULP
        a = np.array([0.0, -0.0, 1.0, -2.5], dtype=np.float64)
        b = np.array([-0.0, 0.0, 1.0, -2.5], dtype=np.float64)
        self.assertEqual(proto.max_ulp_distance(a, b), 0)

        # Exact 1 ULP and 5 ULP shifts on float64 and float32
        for dt in (np.float32, np.float64):
            base = np.array([1.25, -3.5, 0.0], dtype=dt)
            shifted_1 = base.copy()
            shifted_1[0] = np.nextafter(shifted_1[0], dt(np.inf))
            self.assertEqual(proto.max_ulp_distance(base, shifted_1), 1)

            shifted_5 = base.copy()
            v = shifted_5[1]
            for _ in range(5):
                v = np.nextafter(v, dt(-np.inf))
            shifted_5[1] = v
            self.assertEqual(proto.max_ulp_distance(base, shifted_5), 5)

            # Sign crossing across 0.0: +min_subnormal vs -min_subnormal is exactly 2 ULP
            pos_sub = np.array([np.nextafter(dt(0.0), dt(1.0))], dtype=dt)
            neg_sub = np.array([np.nextafter(dt(0.0), dt(-1.0))], dtype=dt)
            self.assertEqual(proto.max_ulp_distance(pos_sub, neg_sub), 2)
            self.assertEqual(proto.max_ulp_distance(np.array([dt(0.0)], dtype=dt), neg_sub), 1)

        # Non-finite values rejected
        with self.assertRaises(ValueError):
            proto.max_ulp_distance(np.array([np.nan]), np.array([0.0]))

    def test_real_cross_process_gate0_repeatability(self) -> None:
        """Spawn two genuinely fresh isolated Python (-I -B) subprocesses and verify 0 ULP."""
        cfg = _fast_config()
        runs = proto.run_cross_process_repeatability_probe(seed=20270360, n_runs=2)
        g0 = proto.evaluate_gate0_repeatability(runs, cfg)
        self.assertTrue(g0["passed"])
        self.assertEqual(g0["max_ulp"], 0)
        self.assertEqual(g0["max_abs_diff"], 0.0)
        self.assertEqual(g0["run_digests"][0], g0["run_digests"][1])


class TestAllSevenProtocolRegimes(unittest.TestCase):
    """All 7 required full-scale 480 x 5 = 2,400-pair verification regimes."""

    # ------------------------------------------------------------------
    # Regime 1: pure_2400_null across 5 independent seeds
    # ------------------------------------------------------------------
    def test_regime1_pure_2400_null_5_seeds(self) -> None:
        cfg = _fast_config()
        seeds = [101, 102, 103, 104, 105]
        false_selections = 0
        for s in seeds:
            world = proto.generate_synthetic_world(seed=s, planted=[], config=cfg)
            res = proto.run_protocol_2400(
                config=cfg,
                repeatability_runs=world["repeatability_runs"],
                split_a=world["split_a"],
                split_v=world["split_v"],
                holdout_vault=world["vault"],
                rule_params_sha256=world["rule_params_sha256"],
                calib_doc_ids=world["calib_doc_ids"],
            )
            self.assertTrue(res["gate0_passed"], f"seed={s}")
            self.assertEqual(res["stage_a"]["n_pairs_screened"], 2400)
            self.assertEqual(len(res["selected_pairs"]), 0, f"False selection on null seed={s}")
            self.assertFalse(res["holdout_opened"], f"Holdout opened on null seed={s}")
            self.assertEqual(res["opened_count"], 0)
            self.assertEqual(world["vault"].opened_count, 0)
            self.assertEqual(res["verdict"], proto.VERDICT_INCONCLUSIVE)
            self.assertEqual(res["verdict_detail"], proto.DETAIL_NO_CANDIDATE)
            if len(res["selected_pairs"]) > 0 or res["holdout_opened"]:
                false_selections += 1
        self.assertEqual(false_selections, 0)

    # ------------------------------------------------------------------
    # Regime 2: insufficient_precision (noisy calib_mean damage & wide recovery CI)
    # ------------------------------------------------------------------
    def test_regime2a_insufficient_precision_noisy_damage(self) -> None:
        cfg = _fast_config()
        spec = proto.PlantedPairSpec(
            layer=14,
            head=7,
            rule_family="R1_BOS_CURR_PREFIX",
            damage_mean=0.030,
            damage_sd=0.220,  # huge damage variance -> CI straddles 0
            recovery_target=0.88,
            rule_sd=0.004,
            zero_damage_mean=0.35,
            foreign_loss_mean=0.040,
            simpler_loss_mean=0.025,
        )
        world = proto.generate_synthetic_world(seed=201, planted=[spec], config=cfg)
        res = proto.run_protocol_2400(
            config=cfg,
            repeatability_runs=world["repeatability_runs"],
            split_a=world["split_a"],
            split_v=world["split_v"],
            holdout_vault=world["vault"],
            rule_params_sha256=world["rule_params_sha256"],
            calib_doc_ids=world["calib_doc_ids"],
        )
        self.assertTrue(res["gate0_passed"])
        self.assertEqual(res["selected_pairs"], [])
        self.assertFalse(res["holdout_opened"])
        self.assertEqual(world["vault"].opened_count, 0)
        self.assertEqual(res["verdict"], proto.VERDICT_INCONCLUSIVE)
        self.assertEqual(res["verdict_detail"], proto.DETAIL_INSUFFICIENT_PRECISION)

    def test_regime2b_insufficient_precision_wide_recovery_ci_straddling_80pct(self) -> None:
        cfg = _fast_config()
        spec = proto.PlantedPairSpec(
            layer=19,
            head=3,
            rule_family="R4_INDUCTION_MATCH",
            damage_mean=0.040,
            damage_sd=0.004,
            recovery_target=0.83,
            rule_sd=0.002,          # passes Stage A screening
            stage_v_rule_sd=0.038,  # wide Stage V CI straddling 0.80 & width > 0.15
            zero_damage_mean=0.30,
            foreign_loss_mean=0.040,
            simpler_loss_mean=0.024,
        )
        world = proto.generate_synthetic_world(seed=202, planted=[spec], config=cfg)
        res = proto.run_protocol_2400(
            config=cfg,
            repeatability_runs=world["repeatability_runs"],
            split_a=world["split_a"],
            split_v=world["split_v"],
            holdout_vault=world["vault"],
            rule_params_sha256=world["rule_params_sha256"],
            calib_doc_ids=world["calib_doc_ids"],
        )
        self.assertTrue(res["gate0_passed"])
        self.assertGreaterEqual(res["stage_a"]["diagnostics"]["n_pairs_shortlisted"], 1)
        self.assertEqual(res["stage_v"]["status"], "insufficient_precision")
        self.assertGreaterEqual(res["stage_v"]["n_imprecise"], 1)
        self.assertEqual(res["selected_pairs"], [])
        self.assertFalse(res["holdout_opened"])
        self.assertEqual(world["vault"].opened_count, 0)
        self.assertEqual(res["verdict"], proto.VERDICT_INCONCLUSIVE)
        self.assertEqual(res["verdict_detail"], proto.DETAIL_INSUFFICIENT_PRECISION)

    def test_regime2c_insufficient_precision_stage_a_wide_recovery_ci(self) -> None:
        """Wide recovery CI on BOTH Stage A and Stage V -> still diagnosed as insufficient precision."""
        cfg = _fast_config()
        spec = proto.PlantedPairSpec(
            layer=8,
            head=5,
            rule_family="R3_PREV_TOKEN_COPY",
            damage_mean=0.040,
            damage_sd=0.004,
            recovery_target=0.83,
            rule_sd=0.036,  # noisy already on Stage A
            zero_damage_mean=0.35,
            foreign_loss_mean=0.045,
            simpler_loss_mean=0.030,
        )
        world = proto.generate_synthetic_world(seed=203, planted=[spec], config=cfg)
        res = proto.run_protocol_2400(
            config=cfg,
            repeatability_runs=world["repeatability_runs"],
            split_a=world["split_a"],
            split_v=world["split_v"],
            holdout_vault=world["vault"],
            rule_params_sha256=world["rule_params_sha256"],
            calib_doc_ids=world["calib_doc_ids"],
        )
        self.assertFalse(res["holdout_opened"])
        self.assertEqual(world["vault"].opened_count, 0)
        self.assertEqual(res["verdict"], proto.VERDICT_INCONCLUSIVE)
        self.assertEqual(res["verdict_detail"], proto.DETAIL_INSUFFICIENT_PRECISION)

    # ------------------------------------------------------------------
    # Regime 3: repeatability_gate_failed (halts before Stage A & V)
    # ------------------------------------------------------------------
    def test_regime3_repeatability_gate_failed_halts_before_selection(self) -> None:
        cfg = _fast_config()
        planted_true = proto.PlantedPairSpec(
            layer=16,
            head=0,
            rule_family="R4_INDUCTION_MATCH",
            damage_mean=0.050,
            damage_sd=0.004,
            recovery_target=0.92,
            rule_sd=0.002,
        )
        world = proto.generate_synthetic_world(
            seed=301, planted=[planted_true], inject_repeatability_ulp=1, config=cfg
        )
        res = proto.run_protocol_2400(
            config=cfg,
            repeatability_runs=world["repeatability_runs"],
            split_a=world["split_a"],
            split_v=world["split_v"],
            holdout_vault=world["vault"],
            rule_params_sha256=world["rule_params_sha256"],
            calib_doc_ids=world["calib_doc_ids"],
        )
        self.assertFalse(res["gate0_passed"])
        self.assertEqual(res["gate0"]["max_ulp"], 1)
        self.assertIsNone(res["stage_a"])
        self.assertIsNone(res["stage_v"])
        self.assertEqual(res["selected_pairs"], [])
        self.assertFalse(res["holdout_opened"])
        self.assertEqual(res["opened_count"], 0)
        self.assertEqual(world["vault"].opened_count, 0)
        self.assertEqual(res["verdict"], proto.VERDICT_INCONCLUSIVE)
        self.assertEqual(res["verdict_detail"], proto.DETAIL_GATE0_FAILED)

        # Also verify direct strict_refusal=True on vault raises HoldoutRefusedError without opening
        lock_g0_fail = proto.mint_protocol_lock(
            config=cfg,
            gate0_report=res["gate0"],
            stage_a_report=None,
            stage_v_report=None,
            rule_params_sha256=None,
        )
        with self.assertRaises(proto.HoldoutRefusedError):
            world["vault"].open_and_evaluate(lock_g0_fail, None, strict_refusal=True)
        self.assertEqual(world["vault"].opened_count, 0)

    # ------------------------------------------------------------------
    # Regime 4: scale_or_simpler_rule_decoy
    # ------------------------------------------------------------------
    def test_regime4_scale_or_simpler_rule_decoy_rejected(self) -> None:
        cfg = _fast_config()
        decoys = [
            # Decoy A: recovers 95% vs zero (0.50 -> 0.025), yet WORSE than calib_mean (0.020)!
            proto.PlantedPairSpec(
                layer=6,
                head=8,
                rule_family="R1_BOS_CURR_PREFIX",
                damage_mean=0.020,
                damage_sd=0.003,
                recovery_target=-0.25,
                rule_sd=0.002,
                zero_damage_mean=0.500,
                foreign_loss_mean=0.040,
                simpler_loss_mean=0.035,
            ),
            # Decoy B: recovers 91% vs calib_mean, beats zero & foreign, FAILS simpler nested sub-rule!
            proto.PlantedPairSpec(
                layer=11,
                head=4,
                rule_family="R2_LOCAL_WINDOW_EXP",
                damage_mean=0.045,
                damage_sd=0.004,
                recovery_target=0.91,
                rule_sd=0.002,
                zero_damage_mean=0.350,
                foreign_loss_mean=0.035,
                simpler_loss_mean=0.0020,
            ),
            # Decoy C: recovers 90% vs calib_mean, beats zero & simpler, FAILS foreign_head_rule!
            proto.PlantedPairSpec(
                layer=22,
                head=11,
                rule_family="R5_SPARSE_TOPK_ANCHOR",
                damage_mean=0.040,
                damage_sd=0.004,
                recovery_target=0.90,
                rule_sd=0.002,
                zero_damage_mean=0.320,
                foreign_loss_mean=0.0020,
                simpler_loss_mean=0.022,
            ),
        ]
        world = proto.generate_synthetic_world(seed=401, planted=decoys, config=cfg)

        # Sanity-check Decoy A indeed has ~95% rec_vs_zero!
        h_a, r_a = proto.triple_to_indices((6, 8, "R1_BOS_CURR_PREFIX"))
        ev_decoy_a = proto.evaluate_single_pair_bootstrap(
            world["split_a"].extract_pair_vectors(h_a, r_a),
            cfg,
            draws=500,
            alpha=0.05,
            seed=42,
            pair_triple=(6, 8, "R1_BOS_CURR_PREFIX"),
            stage_label="SanityDecoyA",
        )
        self.assertGreater(ev_decoy_a["gate2_recovery"]["diagnostic_rec_vs_zero"], 0.93)
        self.assertLess(ev_decoy_a["gate2_recovery"]["rec_vs_mean"], 0.0)
        self.assertEqual(ev_decoy_a["gate3_controls"]["per_control_status"]["vs_calib_mean"], "fail")

        # Sanity-check Decoy B indeed passes Gate 1 & Gate 2 yet fails simpler_subrule!
        h_b, r_b = proto.triple_to_indices((11, 4, "R2_LOCAL_WINDOW_EXP"))
        ev_decoy_b = proto.evaluate_single_pair_bootstrap(
            world["split_a"].extract_pair_vectors(h_b, r_b),
            cfg,
            draws=500,
            alpha=0.05,
            seed=43,
            pair_triple=(11, 4, "R2_LOCAL_WINDOW_EXP"),
            stage_label="SanityDecoyB",
        )
        self.assertEqual(ev_decoy_b["gate1_damage"]["status"], "pass")
        self.assertEqual(ev_decoy_b["gate2_recovery"]["status"], "pass")
        self.assertEqual(ev_decoy_b["gate3_controls"]["per_control_status"]["vs_simpler"], "fail")
        self.assertEqual(ev_decoy_b["overall_status"], "fail")

        # Full 2,400-pair run rejects ALL decoys and never opens vault
        res = proto.run_protocol_2400(
            config=cfg,
            repeatability_runs=world["repeatability_runs"],
            split_a=world["split_a"],
            split_v=world["split_v"],
            holdout_vault=world["vault"],
            rule_params_sha256=world["rule_params_sha256"],
            calib_doc_ids=world["calib_doc_ids"],
        )
        self.assertTrue(res["gate0_passed"])
        self.assertGreaterEqual(res["stage_a"]["diagnostics"]["n_pairs_beating_zero_80pct_only"], 1)
        self.assertGreaterEqual(
            res["stage_a"]["diagnostics"]["n_pairs_point_g1_g2_failing_g3_controls"], 2
        )
        self.assertEqual(res["selected_pairs"], [])
        self.assertFalse(res["holdout_opened"])
        self.assertEqual(world["vault"].opened_count, 0)
        self.assertEqual(res["verdict"], proto.VERDICT_INCONCLUSIVE)

    # ------------------------------------------------------------------
    # Regime 5: one_true_pair_among_2399_nulls + permanent single-open vault
    # ------------------------------------------------------------------
    def test_regime5_one_true_pair_among_2399_nulls_and_single_open_seal(self) -> None:
        cfg = _fast_config()
        planted = proto.PlantedPairSpec(
            layer=16,
            head=0,
            rule_family="R4_INDUCTION_MATCH",
            damage_mean=0.048,
            damage_sd=0.005,
            recovery_target=0.91,
            rule_sd=0.002,
            zero_damage_mean=0.32,
            foreign_loss_mean=0.034,
            simpler_loss_mean=0.020,
        )
        world = proto.generate_synthetic_world(seed=501, planted=[planted], config=cfg)
        res = proto.run_protocol_2400(
            config=cfg,
            repeatability_runs=world["repeatability_runs"],
            split_a=world["split_a"],
            split_v=world["split_v"],
            holdout_vault=world["vault"],
            rule_params_sha256=world["rule_params_sha256"],
            calib_doc_ids=world["calib_doc_ids"],
        )
        self.assertTrue(res["gate0_passed"])
        self.assertEqual(len(res["selected_pairs"]), 1)
        self.assertEqual(res["selected_pairs"][0], [16, 0, "R4_INDUCTION_MATCH"])
        self.assertEqual(len(res["lock"]["lock_sha256"]), 64)
        self.assertTrue(res["holdout_opened"])
        self.assertEqual(res["opened_count"], 1)
        self.assertEqual(world["vault"].opened_count, 1)
        self.assertTrue(world["vault"].is_permanently_sealed)
        self.assertEqual(res["verdict"], proto.VERDICT_PASSED_SINGLE_PAIR)
        self.assertEqual(res["generalization_scope"], proto.GENERALIZATION_SCOPE_SINGLE_PAIR)

        # Verify 432-doc holdout evaluation passed all 3 gates
        h_ev = res["gate4"]["holdout_evaluation"]
        self.assertEqual(h_ev["n_docs"], 432)
        self.assertEqual(h_ev["gate1_damage"]["status"], "pass")
        self.assertEqual(h_ev["gate2_recovery"]["status"], "pass")
        self.assertEqual(h_ev["gate3_controls"]["status"], "pass")

        # Attempting a SECOND opening MUST raise HoldoutVaultAlreadyOpenedError
        reconstructed_lock = proto.ProtocolLock(
            protocol_version=res["lock"]["protocol_version"],
            config_dict=res["lock"]["config_dict"],
            config_sha256=res["lock"]["config_sha256"],
            gate0_passed=res["lock"]["gate0_passed"],
            gate0_digest=res["lock"]["gate0_digest"],
            stage_a_digest=res["lock"]["stage_a_digest"],
            stage_v_passed=res["lock"]["stage_v_passed"],
            precision_sufficient=res["lock"]["precision_sufficient"],
            stage_v_digest=res["lock"]["stage_v_digest"],
            selected_pair=tuple(res["lock"]["selected_pair"]),  # type: ignore[arg-type]
            rule_params_sha256=res["lock"]["rule_params_sha256"],
            lock_sha256=res["lock"]["lock_sha256"],
        )
        with self.assertRaises(proto.HoldoutVaultAlreadyOpenedError):
            world["vault"].open_and_evaluate(reconstructed_lock, res["stage_v"])
        self.assertEqual(world["vault"].opened_count, 1)

        # Verify full result is strictly JSON-serializable without NaN/Inf
        serialized = json.dumps(res, allow_nan=False)
        self.assertIsInstance(json.loads(serialized), dict)

    # ------------------------------------------------------------------
    # Regime 6: two_competing_true_pairs -> strictly selects <= 1
    # ------------------------------------------------------------------
    def test_regime6_two_competing_true_pairs_strictly_selects_one(self) -> None:
        cfg = _fast_config()
        competing = [
            proto.PlantedPairSpec(
                layer=6,
                head=8,
                rule_family="R1_BOS_CURR_PREFIX",
                damage_mean=0.040,
                damage_sd=0.004,
                recovery_target=0.88,
                rule_sd=0.002,
                zero_damage_mean=0.28,
                foreign_loss_mean=0.030,
                simpler_loss_mean=0.018,
            ),
            proto.PlantedPairSpec(
                layer=21,
                head=12,
                rule_family="R4_INDUCTION_MATCH",
                damage_mean=0.062,
                damage_sd=0.004,
                recovery_target=0.93,
                rule_sd=0.002,
                zero_damage_mean=0.35,
                foreign_loss_mean=0.045,
                simpler_loss_mean=0.028,
            ),
        ]
        world = proto.generate_synthetic_world(seed=601, planted=competing, config=cfg)
        res = proto.run_protocol_2400(
            config=cfg,
            repeatability_runs=world["repeatability_runs"],
            split_a=world["split_a"],
            split_v=world["split_v"],
            holdout_vault=world["vault"],
            rule_params_sha256=world["rule_params_sha256"],
            calib_doc_ids=world["calib_doc_ids"],
        )
        # Both passed Stage V, yet strictly <= 1 pair selected!
        self.assertEqual(res["stage_v"]["n_passing_before_top1_cap"], 2)
        self.assertEqual(len(res["selected_pairs"]), 1)
        self.assertEqual(res["selected_pairs"][0], [21, 12, "R4_INDUCTION_MATCH"])
        self.assertEqual(res["stage_v"]["runner_up_candidates"], [[6, 8, "R1_BOS_CURR_PREFIX"]])
        self.assertTrue(res["holdout_opened"])
        self.assertEqual(res["opened_count"], 1)
        self.assertEqual(res["verdict"], proto.VERDICT_PASSED_SINGLE_PAIR)
        self.assertEqual(res["generalization_scope"], proto.GENERALIZATION_SCOPE_SINGLE_PAIR)

    def test_regime6b_exact_tie_break_deterministic_lexicographical(self) -> None:
        """If two passing pairs have identical Stage-V margins, tie-break deterministically picks lower (layer, head, rule_idx)."""
        cfg = _fast_config()
        base_pair = proto.PlantedPairSpec(
            layer=5, head=2, rule_family="R2_LOCAL_WINDOW_EXP",
            damage_mean=0.050, damage_sd=0.0, recovery_target=0.92, rule_sd=0.0,
            zero_damage_mean=0.30, zero_sd=0.0,
            foreign_loss_mean=0.030, foreign_sd=0.0,
            simpler_loss_mean=0.020, simpler_sd=0.0,
        )
        twin_pair = proto.PlantedPairSpec(
            layer=25, head=10, rule_family="R5_SPARSE_TOPK_ANCHOR",
            damage_mean=0.050, damage_sd=0.0, recovery_target=0.92, rule_sd=0.0,
            zero_damage_mean=0.30, zero_sd=0.0,
            foreign_loss_mean=0.030, foreign_sd=0.0,
            simpler_loss_mean=0.020, simpler_sd=0.0,
        )
        world = proto.generate_synthetic_world(seed=602, planted=[twin_pair, base_pair], config=cfg)
        res = proto.run_protocol_2400(
            config=cfg,
            repeatability_runs=world["repeatability_runs"],
            split_a=world["split_a"],
            split_v=world["split_v"],
            holdout_vault=world["vault"],
            rule_params_sha256=world["rule_params_sha256"],
            calib_doc_ids=world["calib_doc_ids"],
        )
        self.assertEqual(res["stage_v"]["n_passing_before_top1_cap"], 2)
        self.assertEqual(len(res["selected_pairs"]), 1)
        self.assertEqual(res["selected_pairs"][0], [5, 2, "R2_LOCAL_WINDOW_EXP"])
        self.assertEqual(res["stage_v"]["runner_up_candidates"], [[25, 10, "R5_SPARSE_TOPK_ANCHOR"]])

    # ------------------------------------------------------------------
    # Regime 7: lock_tampering (raises ProtocolLockError BEFORE opening vault)
    # ------------------------------------------------------------------
    def test_regime7_lock_tampering_all_vectors_blocked_before_opening(self) -> None:
        cfg = _fast_config()
        planted = proto.PlantedPairSpec(
            layer=16,
            head=0,
            rule_family="R4_INDUCTION_MATCH",
            damage_mean=0.048,
            damage_sd=0.005,
            recovery_target=0.91,
            rule_sd=0.002,
            zero_damage_mean=0.32,
            foreign_loss_mean=0.034,
            simpler_loss_mean=0.020,
        )
        world = proto.generate_synthetic_world(seed=701, planted=[planted], config=cfg)
        g0 = proto.evaluate_gate0_repeatability(world["repeatability_runs"], cfg)
        sa = proto.run_stage_a_screening(world["split_a"], cfg)
        sv = proto.run_stage_v_validation(world["split_v"], sa, cfg)
        valid_lock = proto.mint_protocol_lock(
            config=cfg,
            gate0_report=g0,
            stage_a_report=sa,
            stage_v_report=sv,
            rule_params_sha256=world["rule_params_sha256"],
        )
        vault = world["vault"]

        def clone_lock(src: proto.ProtocolLock) -> proto.ProtocolLock:
            return proto.ProtocolLock(
                protocol_version=src.protocol_version,
                config_dict=dict(src.config_dict),
                config_sha256=src.config_sha256,
                gate0_passed=src.gate0_passed,
                gate0_digest=src.gate0_digest,
                stage_a_digest=src.stage_a_digest,
                stage_v_passed=src.stage_v_passed,
                precision_sufficient=src.precision_sufficient,
                stage_v_digest=src.stage_v_digest,
                selected_pair=src.selected_pair,
                rule_params_sha256=src.rule_params_sha256,
                lock_sha256=src.lock_sha256,
            )

        # Vector 7a: Mutate selected_pair without recomputing hash
        t_pair = clone_lock(valid_lock)
        t_pair.selected_pair = (0, 0, "R1_BOS_CURR_PREFIX")
        with self.assertRaises(proto.ProtocolLockError):
            vault.open_and_evaluate(t_pair, sv)
        self.assertEqual(vault.opened_count, 0)

        # Vector 7b: Mutate selected_pair AND recompute lock_sha256 (forged lock vs Stage-V report)
        t_pair_rehash = clone_lock(valid_lock)
        t_pair_rehash.selected_pair = (1, 1, "R2_LOCAL_WINDOW_EXP")
        t_pair_rehash.lock_sha256 = proto.sha256_canonical(t_pair_rehash.payload_dict())
        with self.assertRaises(proto.ProtocolLockError):
            vault.open_and_evaluate(t_pair_rehash, sv)
        self.assertEqual(vault.opened_count, 0)

        # Vector 7c: Mutate min_recovery threshold (0.80 -> 0.50) AND recompute config_sha256 + lock_sha256
        t_thresh = clone_lock(valid_lock)
        t_thresh.config_dict["min_recovery"] = 0.50
        t_thresh.config_sha256 = proto.sha256_canonical(t_thresh.config_dict)
        t_thresh.lock_sha256 = proto.sha256_canonical(t_thresh.payload_dict())
        with self.assertRaises(proto.ProtocolLockError):
            vault.open_and_evaluate(t_thresh, sv)
        self.assertEqual(vault.opened_count, 0)

        # Vector 7d: Mutate tau_damage threshold (0.005 -> 0.0001) without recomputing
        t_tau = clone_lock(valid_lock)
        t_tau.config_dict["tau_damage"] = 0.0001
        with self.assertRaises(proto.ProtocolLockError):
            vault.open_and_evaluate(t_tau, sv)
        self.assertEqual(vault.opened_count, 0)

        # Vector 7e: Tamper Stage-V report selected_pairs after lock minting
        tampered_sv = dict(sv)
        tampered_sv["selected_pairs"] = [[0, 0, "R1_BOS_CURR_PREFIX"]]
        with self.assertRaises(proto.ProtocolLockError):
            vault.open_and_evaluate(valid_lock, tampered_sv)
        self.assertEqual(vault.opened_count, 0)

        # Vector 7f: Forge a lock claiming stage_v_passed=True over a failed/imprecise Stage-V report
        forged_sv = {k: v for k, v in sv.items() if k != "digest_sha256"}
        forged_sv["status"] = "insufficient_precision"
        forged_sv["precision_sufficient"] = False
        forged_sv["digest_sha256"] = proto.sha256_canonical(forged_sv)
        t_forged_pass = clone_lock(valid_lock)
        t_forged_pass.stage_v_digest = forged_sv["digest_sha256"]
        t_forged_pass.lock_sha256 = proto.sha256_canonical(t_forged_pass.payload_dict())
        with self.assertRaises(proto.ProtocolLockError):
            vault.open_and_evaluate(t_forged_pass, forged_sv)
        self.assertEqual(vault.opened_count, 0)

        # After 6 blocked tampering attempts, vault is STILL intact and opens ONCE with genuine lock
        legit = vault.open_and_evaluate(valid_lock, sv)
        self.assertTrue(legit["holdout_opened"])
        self.assertEqual(vault.opened_count, 1)
        self.assertEqual(legit["verdict"], proto.VERDICT_PASSED_SINGLE_PAIR)


class TestHoldoutNonReplicationAndSafety(unittest.TestCase):
    """Additional edge-case verification: holdout rejection permanent seal & -O safety."""

    def test_holdout_non_replication_rejects_and_seals_permanently(self) -> None:
        """If a pair passes Stage A & V but fails on the 432-doc holdout, verdict is
        REJECTED_ON_HOLDOUT and the vault permanently seals (no retry allowed!).
        """
        cfg = _fast_config()
        overfit_spec = proto.PlantedPairSpec(
            layer=12,
            head=9,
            rule_family="R1_BOS_CURR_PREFIX",
            damage_mean=0.048,
            damage_sd=0.005,
            recovery_target=0.91,          # strong on Stage A & V
            holdout_recovery_target=0.45,  # collapses on 432-doc holdout!
            rule_sd=0.002,
            zero_damage_mean=0.32,
            foreign_loss_mean=0.034,
            simpler_loss_mean=0.020,
        )
        world = proto.generate_synthetic_world(seed=801, planted=[overfit_spec], config=cfg)
        res = proto.run_protocol_2400(
            config=cfg,
            repeatability_runs=world["repeatability_runs"],
            split_a=world["split_a"],
            split_v=world["split_v"],
            holdout_vault=world["vault"],
            rule_params_sha256=world["rule_params_sha256"],
            calib_doc_ids=world["calib_doc_ids"],
        )
        self.assertTrue(res["holdout_opened"])
        self.assertEqual(res["opened_count"], 1)
        self.assertEqual(res["verdict"], proto.VERDICT_REJECTED_ON_HOLDOUT)
        self.assertEqual(res["generalization_scope"], proto.GENERALIZATION_SCOPE_SINGLE_PAIR)

        # Permanently sealed against any retry!
        lock_obj = proto.ProtocolLock(
            protocol_version=res["lock"]["protocol_version"],
            config_dict=res["lock"]["config_dict"],
            config_sha256=res["lock"]["config_sha256"],
            gate0_passed=res["lock"]["gate0_passed"],
            gate0_digest=res["lock"]["gate0_digest"],
            stage_a_digest=res["lock"]["stage_a_digest"],
            stage_v_passed=res["lock"]["stage_v_passed"],
            precision_sufficient=res["lock"]["precision_sufficient"],
            stage_v_digest=res["lock"]["stage_v_digest"],
            selected_pair=tuple(res["lock"]["selected_pair"]),  # type: ignore[arg-type]
            rule_params_sha256=res["lock"]["rule_params_sha256"],
            lock_sha256=res["lock"]["lock_sha256"],
        )
        with self.assertRaises(proto.HoldoutVaultAlreadyOpenedError):
            world["vault"].open_and_evaluate(lock_obj, res["stage_v"])

    def test_validation_safe_under_python_O_flag(self) -> None:
        """All invariant checks must remain active even under `python -I -B -O`."""
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        code = (
            f"import sys; sys.path.insert(0, {str(THIS_DIR)!r}); "
            "import protokol_2400_par as p; "
            "ok = False\n"
            "try:\n"
            "    p.ProtocolConfig(max_selected_pairs=2)\n"
            "except ValueError:\n"
            "    ok = True\n"
            "assert not __debug__\n"
            "if not ok: raise SystemExit(2)\n"
            "print('OK_O_FLAG')"
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-B", "-O", "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        self.assertIn("OK_O_FLAG", proc.stdout)

    def test_split_doc_id_and_payload_disjointness_enforced_across_c_a_v_h(self) -> None:
        """Overlapping doc_ids across C/A/V/Holdout or reused NLL arrays raise ProtocolLockError."""
        cfg = _fast_config()
        world = proto.generate_synthetic_world(seed=901, planted=[], config=cfg)
        sa = world["split_a"]
        sv = world["split_v"]
        vault = world["vault"]
        sha_c = world["rule_params_sha256"]
        c_ids = world["calib_doc_ids"]

        # 1. Exact reuse A == V
        with self.assertRaises(proto.ProtocolLockError):
            proto.run_protocol_2400(
                config=cfg,
                repeatability_runs=world["repeatability_runs"],
                split_a=sa,
                split_v=sa,
                holdout_vault=vault,
                rule_params_sha256=sha_c,
                calib_doc_ids=c_ids,
            )
        self.assertEqual(vault.opened_count, 0)

        # 2. Distinct split_name/doc_ids on V, yet identical underlying NLL arrays copied from A
        sv_copied = proto.SplitNLLTensor(
            split_name="StageV_Copied",
            n_docs=sa.n_docs,
            domains=sa.domains,
            base=sa.base.copy(),
            calib_mean=sa.calib_mean.copy(),
            zero=sa.zero.copy(),
            rule=sa.rule.copy(),
            foreign_rule=sa.foreign_rule.copy(),
            simpler_subrule=sa.simpler_subrule.copy(),
            doc_ids=tuple(f"FakeV:doc_{i:04d}" for i in range(sa.n_docs)),
        )
        with self.assertRaises(proto.ProtocolLockError):
            proto.run_protocol_2400(
                config=cfg,
                repeatability_runs=world["repeatability_runs"],
                split_a=sa,
                split_v=sv_copied,
                holdout_vault=vault,
                rule_params_sha256=sha_c,
                calib_doc_ids=c_ids,
            )
        self.assertEqual(vault.opened_count, 0)

        # 3. Single shared doc_id between Stage C and Stage A
        c_overlap = (sa.doc_ids[0],) + c_ids[1:]
        with self.assertRaises(proto.ProtocolLockError):
            proto.run_protocol_2400(
                config=cfg,
                repeatability_runs=world["repeatability_runs"],
                split_a=sa,
                split_v=sv,
                holdout_vault=vault,
                rule_params_sha256=sha_c,
                calib_doc_ids=c_overlap,
            )
        self.assertEqual(vault.opened_count, 0)

        # 4. Single shared doc_id between Stage A and Stage V
        sv_overlap_a = proto.SplitNLLTensor(
            split_name=sv.split_name,
            n_docs=sv.n_docs,
            domains=sv.domains,
            base=sv.base,
            calib_mean=sv.calib_mean,
            zero=sv.zero,
            rule=sv.rule,
            foreign_rule=sv.foreign_rule,
            simpler_subrule=sv.simpler_subrule,
            doc_ids=(sa.doc_ids[-1],) + sv.doc_ids[1:],
        )
        with self.assertRaises(proto.ProtocolLockError):
            proto.run_protocol_2400(
                config=cfg,
                repeatability_runs=world["repeatability_runs"],
                split_a=sa,
                split_v=sv_overlap_a,
                holdout_vault=vault,
                rule_params_sha256=sha_c,
                calib_doc_ids=c_ids,
            )
        self.assertEqual(vault.opened_count, 0)

        # 5. Single shared doc_id between Stage V and Holdout432
        sv_overlap_h = proto.SplitNLLTensor(
            split_name=sv.split_name,
            n_docs=sv.n_docs,
            domains=sv.domains,
            base=sv.base,
            calib_mean=sv.calib_mean,
            zero=sv.zero,
            rule=sv.rule,
            foreign_rule=sv.foreign_rule,
            simpler_subrule=sv.simpler_subrule,
            doc_ids=(vault.doc_ids[0],) + sv.doc_ids[1:],
        )
        with self.assertRaises(proto.ProtocolLockError):
            proto.run_protocol_2400(
                config=cfg,
                repeatability_runs=world["repeatability_runs"],
                split_a=sa,
                split_v=sv_overlap_h,
                holdout_vault=vault,
                rule_params_sha256=sha_c,
                calib_doc_ids=c_ids,
            )
        self.assertEqual(vault.opened_count, 0)

        # 6. Duplicate doc_ids inside a single SplitNLLTensor rejected at construction
        with self.assertRaises(ValueError):
            proto.SplitNLLTensor(
                split_name="DupSplit",
                n_docs=sv.n_docs,
                domains=sv.domains,
                base=sv.base,
                calib_mean=sv.calib_mean,
                zero=sv.zero,
                rule=sv.rule,
                foreign_rule=sv.foreign_rule,
                simpler_subrule=sv.simpler_subrule,
                doc_ids=("dup_id",) * sv.n_docs,
            )

    def test_missing_or_malformed_stage_c_rule_params_sha256_rejected_before_stage_a(self) -> None:
        """Missing or malformed pre-committed Stage-C digest must raise ProtocolLockError."""
        cfg = _fast_config()
        world = proto.generate_synthetic_world(seed=902, planted=[], config=cfg)
        for bad_digest in (None, "", "abc123", "A" * 64, "g" * 64, "0" * 63):
            with self.assertRaises(proto.ProtocolLockError):
                proto.run_protocol_2400(
                    config=cfg,
                    repeatability_runs=world["repeatability_runs"],
                    split_a=world["split_a"],
                    split_v=world["split_v"],
                    holdout_vault=world["vault"],
                    rule_params_sha256=bad_digest,  # type: ignore[arg-type]
                    calib_doc_ids=world["calib_doc_ids"],
                )
            self.assertEqual(world["vault"].opened_count, 0)

    def test_stage_a_unequal_single_domain_variance_fwer_bound_df47(self) -> None:
        """Under single-domain normal variance sigma=(1,0,0), T ~ t_{47}; df=47 bounds FWER <= 0.05."""
        cfg = _fast_config()
        n_d = 48
        n_docs = 3 * n_d
        alpha_pair = cfg.alpha_stage_a_fwer / cfg.n_total_pairs

        # Exact Behrens-Fisher worst-case check: under sigma=(1,0,0), T follows t_{47}
        t_crit_47 = proto.student_t_crit_one_sided(n_d - 1, alpha_pair)
        t_crit_141 = proto.student_t_crit_one_sided(n_docs - 3, alpha_pair)
        tail_at_47 = proto.student_t_sf(t_crit_47, n_d - 1)
        tail_at_141_under_t47 = proto.student_t_sf(t_crit_141, n_d - 1)
        self.assertAlmostEqual(tail_at_47, alpha_pair, places=12)
        self.assertGreater(tail_at_141_under_t47, 2.5 * alpha_pair)

        # Multi-seed 2,400-pair null simulation with variance concentrated ONLY in domain 0
        for seed in (911, 912, 913):
            rng = np.random.Generator(np.random.PCG64(seed))
            base = np.full(n_docs, 2.5, dtype=np.float64)
            # True calib_mean damage > 0 on all heads, but 100% of rule noise lives in domain 0
            dmg = np.full((n_docs, proto.N_HEADS), 0.05, dtype=np.float64)
            dmg[:n_d, :] += rng.normal(0.0, 0.002, size=(n_d, proto.N_HEADS))
            calib_mean = base[:, None] + dmg
            zero = np.full((n_docs, proto.N_HEADS), 2.8, dtype=np.float64)

            # Null recovery slack = 0 in expectation (rule_loss = 0.2 * dmg + zero-mean noise in dom 0 only)
            noise_dom0 = np.zeros((n_docs, proto.N_HEADS, proto.N_RULE_FAMILIES), dtype=np.float64)
            noise_dom0[:n_d, :, :] = rng.normal(0.0, 0.02, size=(n_d, proto.N_HEADS, proto.N_RULE_FAMILIES))
            rule = np.maximum(0.01, base[:, None, None] + 0.20 * dmg[:, :, None] + noise_dom0)
            foreign = np.maximum(0.01, rule + 0.05)
            simpler = np.maximum(0.01, rule + 0.05)

            split_a = proto.SplitNLLTensor(
                split_name=f"StageA_UnequalVar_{seed}",
                n_docs=n_docs,
                domains=proto.DOMAINS,
                base=base,
                calib_mean=calib_mean,
                zero=zero,
                rule=rule,
                foreign_rule=foreign,
                simpler_subrule=simpler,
                doc_ids=tuple(f"StageA_UnequalVar_{seed}:doc_{i:04d}" for i in range(n_docs)),
            )
            sa = proto.run_stage_a_screening(split_a, cfg)
            self.assertEqual(sa["df"], n_d - 1)
            self.assertEqual(sa["df_equal_var_reference"], n_docs - 3)
            self.assertAlmostEqual(sa["t_crit_pair_bonferroni"], t_crit_47, places=12)
            # Welch-Satterthwaite effective df collapses to ~47 under single-domain variance
            self.assertLess(sa["diagnostics"]["min_df_welch_satterthwaite_slack"], 50.0)
            self.assertEqual(sa["diagnostics"]["n_pairs_passing_fwer_raw"], 0)

    def test_split_nll_tensor_requires_explicit_valid_doc_ids(self) -> None:
        """SplitNLLTensor never auto-generates doc_ids; missing/None/str/bytes/bad-length rejected."""
        cfg = _fast_config()
        world = proto.generate_synthetic_world(seed=903, planted=[], config=cfg)
        sv = world["split_v"]
        common_kwargs = {
            "split_name": "ExplicitDocIdsCheck",
            "n_docs": sv.n_docs,
            "domains": sv.domains,
            "base": sv.base,
            "calib_mean": sv.calib_mean,
            "zero": sv.zero,
            "rule": sv.rule,
            "foreign_rule": sv.foreign_rule,
            "simpler_subrule": sv.simpler_subrule,
        }

        # 1. Missing doc_ids argument raises TypeError (no silent auto-generation!)
        with self.assertRaises(TypeError):
            proto.SplitNLLTensor(**common_kwargs)  # type: ignore[call-arg]

        # 2. None, empty tuple, bare str/bytes of length n_docs, short sequence, blank/non-str elements
        bad_doc_ids_cases: list[object] = [
            None,
            (),
            "".join(chr(0x0100 + i) for i in range(sv.n_docs)),  # bare str of n_docs unique chars
            bytes(range(sv.n_docs)),                              # bare bytes of length n_docs
            sv.doc_ids[:-1],                                      # length n_docs - 1
            ("",) + sv.doc_ids[1:],                               # empty str entry
            ("   ",) + sv.doc_ids[1:],                            # whitespace-only entry
            (123,) + sv.doc_ids[1:],                              # non-str entry
        ]
        for bad_ids in bad_doc_ids_cases:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for doc_ids={type(bad_ids).__name__}"):
                proto.SplitNLLTensor(**common_kwargs, doc_ids=bad_ids)  # type: ignore[arg-type]

        # 3. Explicit list[str] of n_docs unique non-empty strings is accepted & normalized to tuple
        explicit_list = [f"CustomSplit:doc_{i:04d}" for i in range(sv.n_docs)]
        ok_split = proto.SplitNLLTensor(**common_kwargs, doc_ids=explicit_list)  # type: ignore[arg-type]
        self.assertIsInstance(ok_split.doc_ids, tuple)
        self.assertEqual(ok_split.doc_ids, tuple(explicit_list))

    def test_calib_doc_ids_mandatory_and_strictly_validated_before_gate0(self) -> None:
        """calib_doc_ids is mandatory before Gate 0: rejects None, bare 96-char str, len!=96, dups."""
        cfg = _fast_config()
        world = proto.generate_synthetic_world(
            seed=904, planted=[], inject_repeatability_ulp=1, config=cfg
        )
        c_ids = world["calib_doc_ids"]
        self.assertEqual(len(c_ids), proto.STAGE_C_N_DOCS)
        self.assertEqual(proto.STAGE_C_N_DOCS, 96)

        # Even with a failing Gate-0 repeatability probe, calib_doc_ids check runs BEFORE Gate 0
        # and raises ProtocolLockError!
        with self.assertRaises(proto.ProtocolLockError):
            proto.run_protocol_2400(
                config=cfg,
                repeatability_runs=world["repeatability_runs"],
                split_a=world["split_a"],
                split_v=world["split_v"],
                holdout_vault=world["vault"],
                rule_params_sha256=world["rule_params_sha256"],
            )
        self.assertEqual(world["vault"].opened_count, 0)

        # Bare 96-character str of 96 distinct non-whitespace characters
        bare_96_str = "".join(chr(0x0100 + i) for i in range(proto.STAGE_C_N_DOCS))
        self.assertEqual(len(bare_96_str), 96)
        self.assertEqual(len(set(bare_96_str)), 96)

        # Bare 96-byte bytes object of 96 distinct bytes
        bare_96_bytes = bytes(range(proto.STAGE_C_N_DOCS))

        invalid_calib_cases: list[tuple[str, object]] = [
            ("None", None),
            ("bare_96_str", bare_96_str),
            ("bare_96_bytes", bare_96_bytes),
            ("incomplete_len_95", c_ids[:95]),
            ("oversized_len_97", c_ids + ("StageC:extra_0096",)),
            ("empty_tuple", ()),
            ("empty_str_element", ("",) + c_ids[1:]),
            ("whitespace_str_element", ("   ",) + c_ids[1:]),
            ("non_str_element", (999,) + c_ids[1:]),
            ("internal_duplicate", (c_ids[0], c_ids[0]) + c_ids[2:]),
            ("non_sequence_set", set(c_ids)),
        ]
        for label, bad_calib in invalid_calib_cases:
            with self.assertRaises(proto.ProtocolLockError, msg=f"case={label}"):
                proto.run_protocol_2400(
                    config=cfg,
                    repeatability_runs=world["repeatability_runs"],
                    split_a=world["split_a"],
                    split_v=world["split_v"],
                    holdout_vault=world["vault"],
                    rule_params_sha256=world["rule_params_sha256"],
                    calib_doc_ids=bad_calib,  # type: ignore[arg-type]
                )
            self.assertEqual(world["vault"].opened_count, 0, msg=f"case={label}")

    def test_single_repeated_doc_id_between_stage_a_and_row_permuted_stage_v_rejected(self) -> None:
        """Row-permuted Stage V differs in whole-array SHA-256 yet single shared doc_id raises ProtocolLockError."""
        cfg = _fast_config()
        world = proto.generate_synthetic_world(seed=905, planted=[], config=cfg)
        sa = world["split_a"]
        sv = world["split_v"]
        vault = world["vault"]
        c_ids = world["calib_doc_ids"]

        # Permute rows of Stage A (cyclic shift by 1) so whole-array hashes strictly differ!
        perm = np.roll(np.arange(sa.n_docs), 1)
        sv_permuted_overlap = proto.SplitNLLTensor(
            split_name="StageV_RowPermuted",
            n_docs=sa.n_docs,
            domains=sa.domains,
            base=sa.base[perm].copy(),
            calib_mean=sa.calib_mean[perm].copy(),
            zero=sa.zero[perm].copy(),
            rule=sa.rule[perm].copy(),
            foreign_rule=sa.foreign_rule[perm].copy(),
            simpler_subrule=sa.simpler_subrule[perm].copy(),
            # Only ONE single repeated doc_id from Stage A (all other 143 IDs are fresh Stage V IDs)
            doc_ids=(sa.doc_ids[0],) + tuple(f"StageV_Perm:doc_{i:04d}" for i in range(1, sa.n_docs)),
        )
        # Verify whole-array hashes truly differ (cannot rely on array_content_sha256 alone!)
        self.assertNotEqual(sa.array_content_sha256(), sv_permuted_overlap.array_content_sha256())
        self.assertNotEqual(sa.content_sha256(), sv_permuted_overlap.content_sha256())
        self.assertEqual(len(set(sa.doc_ids) & set(sv_permuted_overlap.doc_ids)), 1)

        with self.assertRaises(proto.ProtocolLockError):
            proto.run_protocol_2400(
                config=cfg,
                repeatability_runs=world["repeatability_runs"],
                split_a=sa,
                split_v=sv_permuted_overlap,
                holdout_vault=vault,
                rule_params_sha256=world["rule_params_sha256"],
                calib_doc_ids=c_ids,
            )
        self.assertEqual(vault.opened_count, 0)

        # Also verify remaining pairwise overlaps: StageC∩StageV, StageC∩Holdout, StageA∩Holdout
        with self.assertRaises(proto.ProtocolLockError):
            proto.run_protocol_2400(
                config=cfg,
                repeatability_runs=world["repeatability_runs"],
                split_a=sa,
                split_v=sv,
                holdout_vault=vault,
                rule_params_sha256=world["rule_params_sha256"],
                calib_doc_ids=(sv.doc_ids[0],) + c_ids[1:],
            )
        with self.assertRaises(proto.ProtocolLockError):
            proto.run_protocol_2400(
                config=cfg,
                repeatability_runs=world["repeatability_runs"],
                split_a=sa,
                split_v=sv,
                holdout_vault=vault,
                rule_params_sha256=world["rule_params_sha256"],
                calib_doc_ids=(vault.doc_ids[0],) + c_ids[1:],
            )
        sa_overlap_h = proto.SplitNLLTensor(
            split_name=sa.split_name,
            n_docs=sa.n_docs,
            domains=sa.domains,
            base=sa.base,
            calib_mean=sa.calib_mean,
            zero=sa.zero,
            rule=sa.rule,
            foreign_rule=sa.foreign_rule,
            simpler_subrule=sa.simpler_subrule,
            doc_ids=(vault.doc_ids[-1],) + sa.doc_ids[1:],
        )
        with self.assertRaises(proto.ProtocolLockError):
            proto.run_protocol_2400(
                config=cfg,
                repeatability_runs=world["repeatability_runs"],
                split_a=sa_overlap_h,
                split_v=sv,
                holdout_vault=vault,
                rule_params_sha256=world["rule_params_sha256"],
                calib_doc_ids=c_ids,
            )
        self.assertEqual(vault.opened_count, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
