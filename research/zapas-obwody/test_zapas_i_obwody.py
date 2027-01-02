"""Comprehensive unit tests for zapas_i_obwody_synth.py (Track 3)."""

from __future__ import annotations

import unittest
import numpy as np

import zapas_i_obwody_synth as z


class TestFP64EngineAndJacobian(unittest.TestCase):
    def _numerical_directional_derivative(
        self,
        model: z.SyntheticTransformer,
        x_in: np.ndarray,
        clean: z.ForwardCache,
        comp_name: str,
        direction: np.ndarray,
        freeze_rmsnorm: bool,
        eps: float = 1e-6,
    ) -> np.ndarray:
        """Centered finite difference d(logits)/d(alpha) for u_m -> u_m + alpha * direction."""
        layer_str, part = comp_name.split(".")
        l_idx = int(layer_str[1:])
        if part.startswith("H"):
            # Perturb residual right after layer attention -> pre_L{l}.MLP
            hook_key = f"pre_L{l_idx}.MLP"
        else:
            # Perturb residual right after layer MLP -> pre_L{l+1}.Attn (or final)
            if l_idx + 1 < model.n_layers:
                hook_key = f"pre_L{l_idx + 1}.Attn"
            else:
                hook_key = None

        if hook_key is not None:
            c_plus = model.forward(
                x_in,
                freeze_rmsnorm=freeze_rmsnorm,
                clean_cache=clean,
                residual_perturb={hook_key: +eps * direction},
                count_pass=False,
            )
            c_minus = model.forward(
                x_in,
                freeze_rmsnorm=freeze_rmsnorm,
                clean_cache=clean,
                residual_perturb={hook_key: -eps * direction},
                count_pass=False,
            )
            return (c_plus.logits - c_minus.logits) / (2.0 * eps)

        # Final MLP output -> directly perturbs pre_final_x
        def _final_logits(alpha: float) -> np.ndarray:
            xf = clean.pre_final_x + alpha * direction
            if freeze_rmsnorm:
                r = clean.rms["final_rms"]
            else:
                r = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + model.rms_eps)
            return (xf / r)[:, -1, :] @ model.w_u.T

        return (_final_logits(+eps) - _final_logits(-eps)) / (2.0 * eps)

    def test_analytical_jacobian_matches_finite_differences(self) -> None:
        model, x_in, _, _ = z.build_unified_multicircuit_network(seed=20270300)
        clean = model.forward(x_in, count_pass=False)
        rng = np.random.default_rng(12345)

        for freeze_rms in (False, True):
            jacs = model.backward_logit_jacobians(
                clean, freeze_rmsnorm=freeze_rms, count_pass=False
            )
            for comp in ("L0.H1", "L0.MLP", "L1.H2", "L2.H0", "L3.MLP", "L4.MLP"):
                direction = rng.standard_normal(x_in.shape)
                num_deriv = self._numerical_directional_derivative(
                    model, x_in, clean, comp, direction, freeze_rmsnorm=freeze_rms
                )
                ana_deriv = np.einsum("bvtd,btd->bv", jacs[comp], direction)
                denom = max(float(np.linalg.norm(num_deriv)), 1e-12)
                rel_err = float(np.linalg.norm(ana_deriv - num_deriv) / denom)
                self.assertLess(
                    rel_err,
                    1e-7,
                    f"Jacobian mismatch for {comp} (freeze_rmsnorm={freeze_rms}): rel_err={rel_err}",
                )

    def test_decomposition_identity_i_equals_p_plus_r(self) -> None:
        model, x_in, _, _ = z.build_unified_multicircuit_network(seed=20270301)
        clean = model.forward(x_in, count_pass=False)
        for src, dst in (("L1.H1", "L3.MLP"), ("L2.H0", "L4.MLP"), ("L1.H2", "L1.H3"), ("L0.MLP", "L3.MLP")):
            for freeze_rms in (False, True):
                dec = z.compute_pair_decomposition(
                    model, x_in, clean, src=src, dst=dst, freeze_rmsnorm=freeze_rms
                )
                self.assertAlmostEqual(dec["I"], dec["P"] + dec["R"], places=12)
                # Explicit formula check: f00 - f10 - f01 + f11
                expected_i = dec["f00"] - dec["f10"] - dec["f01"] + dec["f11"]
                self.assertAlmostEqual(dec["I"], expected_i, places=12)

    def test_exact_forward_pass_counts(self) -> None:
        model, x_in, _, _ = z.build_unified_multicircuit_network(seed=20270302)
        r_l2 = z.run_algo_write_l2_norm(model, x_in)
        r_kl = z.run_algo_naive_single_kl(model, x_in)
        r_pf = z.run_algo_frozen_scale_p_filter(model, x_in)
        r_ts = z.run_algo_two_stage_p_plus_jacobian_cosine(model, x_in, k_verify=6)
        r_or = z.run_oracle_bruteforce_ipr(model, x_in)

        self.assertEqual(r_l2.forward_passes, 1)
        self.assertEqual(r_l2.backward_passes, 0)
        self.assertEqual(r_kl.forward_passes, 26)
        self.assertEqual(r_pf.forward_passes, 26)
        self.assertLessEqual(r_ts.forward_passes, 38)
        self.assertGreaterEqual(r_ts.forward_passes, 32)
        self.assertEqual(r_ts.backward_passes, 1)
        # 1 clean + 25 single + 300 f11 + 270 causal f10_freeze_D = 596
        self.assertEqual(r_or.forward_passes, 596)

    def test_bit_exact_determinism(self) -> None:
        res1 = z.evaluate_unified_multicircuit(seed=20270305, run_oracle=False)
        res2 = z.evaluate_unified_multicircuit(seed=20270305, run_oracle=False)
        self.assertEqual(res1, res2)


class TestPlantedArchetypes(unittest.TestCase):
    def test_archetype_a_rmsnorm_scale_decoy(self) -> None:
        res = z.evaluate_archetype_rmsnorm_decoy(seed=20270300)
        self.assertGreaterEqual(res["kl_normal"], 0.50)
        self.assertLessEqual(res["p_frozen"], 0.01)
        self.assertGreaterEqual(res["rho_scale"], 0.98)
        self.assertLessEqual(res["max_abs_I_frozen"], 0.01)
        # Naive and L2 norm fall for decoy; frozen_scale_p_filter and two_stage reject it
        self.assertEqual(res["algorithms"]["naive_single_kl"]["top1_decoy_false_selection"], 1.0)
        self.assertEqual(res["algorithms"]["write_l2_norm"]["top1_decoy_false_selection"], 1.0)
        self.assertEqual(res["algorithms"]["frozen_scale_p_filter"]["top1_decoy_false_selection"], 0.0)
        self.assertEqual(res["algorithms"]["two_stage_p_plus_jacobian_cosine"]["top1_decoy_false_selection"], 0.0)

    def test_archetype_b_dormant_hydra_backup(self) -> None:
        res = z.evaluate_archetype_dormant_hydra(seed=20270300)
        dec = res["decomp_normal"]
        self.assertLessEqual(dec["f10"], 0.15)
        self.assertLessEqual(dec["f01"], 0.02)
        self.assertGreaterEqual(dec["f11"], 0.80)
        self.assertGreaterEqual(dec["R"], 0.70)
        self.assertGreaterEqual(res["active_share_R_over_I"], 0.85)
        self.assertLess(res["dormant_norm_clean"], 0.15 * res["awake_norm_ablate"])

        # Only two_stage finds the dormant Hydra at Top-1!
        self.assertEqual(res["algorithms"]["two_stage_p_plus_jacobian_cosine"]["top1_hit"], 1.0)
        self.assertEqual(res["algorithms"]["two_stage_p_plus_jacobian_cosine"]["top1_decoy_false_selection"], 0.0)
        self.assertEqual(res["algorithms"]["naive_single_kl"]["top1_hit"], 0.0)
        self.assertEqual(res["algorithms"]["write_l2_norm"]["top1_hit"], 0.0)
        self.assertEqual(res["algorithms"]["frozen_scale_p_filter"]["top1_hit"], 0.0)

    def test_archetype_c_anti_canceling_pair(self) -> None:
        res = z.evaluate_archetype_anti_canceling(seed=20270300)
        dec = res["decomp_normal"]
        self.assertLessEqual(res["write_cos"], -0.95)
        self.assertLessEqual(res["reader_q_cos"], -0.95)
        self.assertGreaterEqual(dec["f10"], 0.50)
        self.assertGreaterEqual(dec["f01"], 0.50)
        self.assertLess(dec["cancel_ratio"], 0.15)
        self.assertLess(dec["I"], -0.80)
        self.assertGreaterEqual(res["mediation_drop"], 0.85)
        # Positive constructive control
        self.assertGreaterEqual(res["constructive_write_cos"], 0.90)
        self.assertGreater(res["constructive_cancel_ratio"], 1.00)
        # Two-stage finds anti-canceling pair at Top-1 without falling for decoy
        self.assertEqual(res["algorithms"]["two_stage_p_plus_jacobian_cosine"]["top1_hit"], 1.0)
        self.assertEqual(res["algorithms"]["two_stage_p_plus_jacobian_cosine"]["top1_decoy_false_selection"], 0.0)

    def test_archetype_d_selective_universal_and_hybrid_inconclusive(self) -> None:
        sel = z.evaluate_late_mlp_variant(seed=20270300, variant="selective")
        uni = z.evaluate_late_mlp_variant(seed=20270300, variant="universal")
        hyb = z.evaluate_late_mlp_variant(seed=20270300, variant="hybrid_50_50")

        for r in (sel, uni, hyb):
            self.assertLess(r["max_rel_l2_norm_diff"], 1e-12)
            self.assertLess(r["normal_rmsnorm"]["baseline_kl_rel_diff"], 0.10)
            self.assertLess(r["frozen_rmsnorm"]["baseline_kl_rel_diff"], 1e-9)

        for mode in ("normal_rmsnorm", "frozen_rmsnorm"):
            self.assertEqual(sel[mode]["verdict"], "selective_subspace_repair")
            self.assertGreaterEqual(sel[mode]["s_sel"], 0.50)
            self.assertLessEqual(sel[mode]["rho_sel"], 0.25)

            self.assertEqual(uni[mode]["verdict"], "universal_sharpening")
            self.assertLessEqual(abs(uni[mode]["s_sel"]), 0.15)
            self.assertGreaterEqual(uni[mode]["rho_sel"], 0.80)

            # Calibration check: hybrid MLP must trigger 'nierozstrzygnięte'
            self.assertEqual(hyb[mode]["verdict"], "nierozstrzygnięte")

    def test_unified_multicircuit_two_stage_matches_oracle(self) -> None:
        res = z.evaluate_unified_multicircuit(seed=20270300, run_oracle=True)
        ts = res["algorithms"]["two_stage_p_plus_jacobian_cosine"]
        orc = res["algorithms"]["bruteforce_oracle_ipr"]
        fp = res["algorithms"]["frozen_scale_p_filter"]
        nk = res["algorithms"]["naive_single_kl"]
        wl = res["algorithms"]["write_l2_norm"]

        self.assertEqual(orc["top3_recall"], 1.0)
        self.assertEqual(ts["top1_hit"], 1.0)
        self.assertEqual(ts["top3_recall"], 1.0)
        self.assertEqual(ts["top1_decoy_false_selection"], 0.0)
        self.assertLessEqual(ts["forward_passes"], 38.0)
        # Speedup > 15x vs O(M^2) oracle
        self.assertGreater(orc["forward_passes"] / ts["forward_passes"], 15.0)
        # Frozen-P alone misses the 2 dormant/selective active backups
        self.assertLessEqual(fp["top3_recall"], 0.50)
        self.assertEqual(fp["top1_decoy_false_selection"], 0.0)
        # Naive and write-norm get trapped by RMSNorm decoys
        self.assertEqual(nk["top1_decoy_false_selection"], 1.0)
        self.assertEqual(wl["top1_decoy_false_selection"], 1.0)

    def test_anti_canceling_attention_hijack_and_recovery(self) -> None:
        model, x_in, _, meta = z.build_archetype_anti_canceling(seed=20270303)
        reader = meta["reader_head"]
        clean = model.forward(x_in, count_pass=False)
        c_a = model.forward(x_in, ablate=["L1.H2"], count_pass=False)
        c_b = model.forward(x_in, ablate=["L1.H3"], count_pass=False)
        c_ab = model.forward(x_in, ablate=["L1.H2", "L1.H3"], count_pass=False)

        # Clean & joint attend predominantly to safe pos 0; singles hijack to pos 2 (H2 off) and pos 1 (H3 off)
        attn_clean_pos0 = float(np.mean(clean.head_attn[reader][:, -1, 0]))
        attn_ab_pos0 = float(np.mean(c_ab.head_attn[reader][:, -1, 0]))
        attn_a_pos2 = float(np.mean(c_a.head_attn[reader][:, -1, 2]))
        attn_b_pos1 = float(np.mean(c_b.head_attn[reader][:, -1, 1]))
        self.assertGreater(attn_clean_pos0, 0.70)
        self.assertGreater(attn_ab_pos0, 0.70)
        self.assertGreater(attn_a_pos2, 0.90)
        self.assertGreater(attn_b_pos1, 0.90)

    def test_fisher_cov_and_selectivity_classifier_branches(self) -> None:
        probs = np.array([[0.5, 0.3, 0.2], [0.2, 0.7, 0.1]], dtype=np.float64)
        v = np.array([[1.0, -0.5, 0.2], [0.3, 0.8, -1.1]], dtype=np.float64)
        cov_same, cos_same = z.fisher_cov_and_cos(probs, v, v)
        cov_opp, cos_opp = z.fisher_cov_and_cos(probs, v, -v)
        cov_const, cos_const = z.fisher_cov_and_cos(probs, v, np.ones_like(v) * 5.0)
        self.assertGreater(cov_same, 0.0)
        self.assertAlmostEqual(cos_same, 1.0, places=12)
        self.assertAlmostEqual(cov_opp, -cov_same, places=12)
        self.assertAlmostEqual(cos_opp, -1.0, places=12)
        self.assertAlmostEqual(cov_const, 0.0, places=12)
        self.assertAlmostEqual(cos_const, 0.0, places=12)

        # Classifier branches
        self.assertEqual(
            z.classify_late_mlp_selectivity(0.90, 0.05, 0.85, 0.055),
            "selective_subspace_repair",
        )
        self.assertEqual(
            z.classify_late_mlp_selectivity(0.90, 0.88, 0.02, 0.978),
            "universal_sharpening",
        )
        # Ambiguous band (0.15, 0.50) -> nierozstrzygnięte
        self.assertEqual(
            z.classify_late_mlp_selectivity(0.90, 0.55, 0.35, 0.611),
            "nierozstrzygnięte",
        )
        # Weak recovery (< 0.30) -> nierozstrzygnięte
        self.assertEqual(
            z.classify_late_mlp_selectivity(0.15, 0.01, 0.14, 0.067),
            "nierozstrzygnięte",
        )


if __name__ == "__main__":
    unittest.main()
