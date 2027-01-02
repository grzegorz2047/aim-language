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

    def test_cli_main_writes_lf_utf8_bytes_and_reports_exact_byte_count(self) -> None:
        import contextlib
        import hashlib
        import io
        import json
        import sys
        import tempfile
        from pathlib import Path
        from unittest import mock

        sample = {"verdicts": {"Q1a_decoy_resistance": "NIEROZSTRZYGNIĘTE"}, "note": "zażółć"}
        expected_str = json.dumps(sample, indent=2, ensure_ascii=False)
        expected_bytes = expected_str.encode("utf-8")
        self.assertGreater(len(expected_bytes), len(expected_str))

        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "out.json"
            buf = io.StringIO()
            with mock.patch.object(z, "run_full_benchmark", return_value=sample), \
                 mock.patch.object(sys, "argv", ["zapas_i_obwody_synth.py", "--output", str(out_path)]), \
                 contextlib.redirect_stdout(buf):
                z.main()
            raw = out_path.read_bytes()
            self.assertNotIn(b"\r", raw)
            self.assertEqual(raw, expected_bytes)
            digest = hashlib.sha256(raw).hexdigest()
            self.assertIn(f"({len(expected_bytes)} bytes, SHA-256={digest})", buf.getvalue())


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

    def test_streaming_two_stage_heap_matches_full_stage1_and_bounds_output(self) -> None:
        model, x_in, _, _ = z.build_unified_multicircuit_network(seed=20270300)
        k_ver = 6
        res = z.run_algo_two_stage_p_plus_jacobian_cosine(model, x_in, k_verify=k_ver)
        self.assertLessEqual(len(res.ranked_pairs), k_ver)
        self.assertLessEqual(len(res.pair_scores), k_ver)
        self.assertEqual(len(res.stage1_top_pairs), k_ver)

        # Independently compute brute-force O(M^2) Stage-1 scores and verify bit-identical top-k shortlist
        clean = model.forward(x_in, count_pass=False)
        jacs = model.backward_logit_jacobians(clean, freeze_rmsnorm=True)
        cdz = {m: np.einsum("bvtd,btd->bv", jacs[m], clean.comp_outputs[m]) for m in model.names}
        p_frz = {}
        react = {}
        for idx_s, src in enumerate(model.names):
            c_s = model.forward(x_in, ablate=[src], freeze_rmsnorm=True, clean_cache=clean, count_pass=False)
            p_frz[src] = z.kl_divergence(clean.logits, c_s.logits)
            for dst in model.names[idx_s + 1 :]:
                if z.component_stage(dst) > z.component_stage(src):
                    react[(src, dst)] = c_s.comp_outputs[dst] - clean.comp_outputs[dst]
        full_s1 = {}
        for a, b in z.all_candidate_pairs(model.names):
            sh = 0.0
            if (a, b) in react:
                drz = np.einsum("bvtd,btd->bv", jacs[b], react[(a, b)])
                cov, cos_f = z.fisher_cov_and_cos(clean.probs, cdz[a], drz)
                if cov > 0.0 and cos_f > 0.0:
                    sh = cov * cos_f
            wc = z.cosine_sim(clean.comp_outputs[a][:, -1, :], clean.comp_outputs[b][:, -1, :])
            sa = (wc * wc) * min(p_frz[a], p_frz[b]) if wc < 0.0 else 0.0
            full_s1[(a, b)] = max(sh, sa)
        expected_shortlist = sorted(full_s1.keys(), key=lambda p: (-full_s1[p], p))[:k_ver]
        self.assertEqual(res.stage1_top_pairs, expected_shortlist)

    def test_preregistered_verdict_q1a_wilson_ci_and_q1b_disjoint_8x_guards(self) -> None:
        def _stat(mean: float, lo: float, hi: float, mx: float | None = None) -> dict:
            return {"mean": mean, "ci95_low": lo, "ci95_high": hi, "max": mean if mx is None else mx}

        def _wstat(rate: float, lo: float, hi: float) -> dict:
            return {"rate": rate, "ci95_low": lo, "ci95_high": hi}

        def _make_summary(safe_hi: float = 0.037, fp_hi: float = 0.3333, ts_lo: float = 1.0, oracle_fwd: float = 596.0) -> dict:
            alg_a = {
                "naive_single_kl": {"top1_decoy_wilson": _wstat(1.0, 0.886, 1.0)},
                "write_l2_norm": {"top1_decoy_wilson": _wstat(1.0, 0.886, 1.0)},
                "frozen_scale_p_filter": {"top1_decoy_wilson": _wstat(0.0, 0.0, safe_hi)},
                "two_stage_p_plus_jacobian_cosine": {"top1_decoy_wilson": _wstat(0.0, 0.0, safe_hi)},
            }
            alg_u = {
                "naive_single_kl": {"top1_decoy_wilson": _wstat(0.967, 0.833, 0.994)},
                "write_l2_norm": {"top1_decoy_wilson": _wstat(1.0, 0.886, 1.0)},
                "frozen_scale_p_filter": {
                    "top1_decoy_wilson": _wstat(0.0, 0.0, safe_hi),
                    "top3_recall": _stat(0.3333, 0.3333, fp_hi),
                },
                "two_stage_p_plus_jacobian_cosine": {
                    "top1_decoy_wilson": _wstat(0.0, 0.0, safe_hi),
                    "top1_hit": _stat(1.0, 0.886, 1.0),
                    "top3_recall": _stat(1.0, ts_lo, 1.0),
                    "forward_passes": _stat(36.67, 36.5, 36.8, mx=37.0),
                },
                "bruteforce_oracle_ipr": {"forward_passes": _stat(oracle_fwd, oracle_fwd, oracle_fwd, mx=oracle_fwd)},
            }
            sel_block = {
                "rec_targeted": _stat(0.997, 0.995, 0.999),
                "rec_rand_orth": _stat(0.0, 0.0, 0.0),
                "s_sel": _stat(0.997, 0.996, 0.998),
                "rho_sel": _stat(0.0, 0.0, 0.0),
                "baseline_kl_rel_diff": _stat(0.01, 0.0, 0.02, mx=0.02),
            }
            uni_block = {
                "rec_targeted": _stat(0.996, 0.994, 0.998),
                "rec_rand_orth": _stat(0.995, 0.993, 0.997),
                "s_sel": _stat(0.001, 0.0, 0.002),
                "rho_sel": _stat(0.999, 0.998, 1.0),
                "baseline_kl_rel_diff": _stat(0.01, 0.0, 0.02, mx=0.02),
            }
            hyb_block = {"verdict_counts": {"selective_subspace_repair": 0, "universal_sharpening": 0, "nierozstrzygnięte": 30}}
            return {
                "config": {"n_seeds": 30},
                "archetype_a_rmsnorm_scale_decoy": {
                    "kl_normal": _stat(9.4, 9.2, 9.6),
                    "p_frozen": _stat(1e-16, 0.0, 1e-15),
                    "rho_scale": _stat(1.0, 1.0, 1.0),
                    "max_abs_I_frozen": _stat(1e-15, 0.0, 1e-14),
                    "algorithms": alg_a,
                },
                "archetype_b_dormant_hydra_backup": {
                    "R_normal": _stat(2.08, 2.05, 2.10),
                    "active_share_R_over_I": _stat(1.0, 0.99, 1.01),
                    "algorithms": {"two_stage_p_plus_jacobian_cosine": {"top1_hit": _stat(1.0, 0.886, 1.0)}},
                },
                "archetype_c_anti_canceling_pair": {
                    "write_cos": _stat(-0.99, -0.995, -0.99),
                    "reader_q_cos": _stat(-1.0, -1.0, -1.0),
                    "kl_single_a": _stat(2.17, 2.0, 2.3),
                    "kl_single_b": _stat(2.18, 2.0, 2.3),
                    "cancel_ratio": _stat(1e-5, 0.0, 2e-5),
                    "I_normal": _stat(-4.36, -4.6, -4.1),
                    "mediation_drop": _stat(1.0, 0.999, 1.0),
                    "constructive_write_cos": _stat(0.996, 0.99, 1.0),
                    "constructive_cancel_ratio": _stat(1.84, 1.8, 1.9),
                },
                "archetype_d_late_mlp": {
                    "selective": {"max_rel_l2_norm_diff": 1e-15, "normal_rmsnorm": sel_block, "frozen_rmsnorm": sel_block},
                    "universal": {"max_rel_l2_norm_diff": 1e-15, "normal_rmsnorm": uni_block, "frozen_rmsnorm": uni_block},
                    "hybrid_50_50": {"normal_rmsnorm": hyb_block, "frozen_rmsnorm": hyb_block},
                },
                "unified_multicircuit_benchmark": {
                    "algorithms": alg_u,
                    "paired_diff_top3_two_stage_minus_frozen_p": _stat(0.6667, 0.6667, 0.6667),
                    "speedup_vs_oracle_fwd": oracle_fwd / 36.67,
                },
            }

        # (1) At N=30, 0/30 has Wilson 95% CI upper bound 0.1135 > 0.05 -> Q1a MUST be NIEROZSTRZYGNIĘTE!
        v_n30 = z.evaluate_preregistered_verdicts(_make_summary(safe_hi=0.1135))
        self.assertEqual(v_n30["Q1a_decoy_resistance"], "NIEROZSTRZYGNIĘTE")
        self.assertEqual(v_n30["Q1b_two_stage_om_recall"], "POTWIERDZONE")

        # (2) When all 8 cells (4 methods x 2 datasets) clear Wilson 95% CIs -> Q1a is POTWIERDZONE
        v_ok = z.evaluate_preregistered_verdicts(_make_summary(safe_hi=0.037))
        self.assertEqual(v_ok["Q1a_decoy_resistance"], "POTWIERDZONE")

        # (3) Violation in a previously omitted method x dataset cell (e.g. a['two_stage'] or u['write_l2_norm'])
        s_bad_a = _make_summary(safe_hi=0.037)
        s_bad_a["archetype_a_rmsnorm_scale_decoy"]["algorithms"]["two_stage_p_plus_jacobian_cosine"]["top1_decoy_wilson"] = _wstat(0.10, 0.04, 0.22)
        self.assertEqual(z.evaluate_preregistered_verdicts(s_bad_a)["Q1a_decoy_resistance"], "NIEROZSTRZYGNIĘTE")
        s_bad_u = _make_summary(safe_hi=0.037)
        s_bad_u["unified_multicircuit_benchmark"]["algorithms"]["write_l2_norm"]["top1_decoy_wilson"] = _wstat(0.10, 0.03, 0.18)
        self.assertEqual(z.evaluate_preregistered_verdicts(s_bad_u)["Q1a_decoy_resistance"], "OBALONE")

        # (4) Q1a refutation requires the ENTIRE 95% Wilson CI to clear 0.20
        #     (6/30 rate=0.20 has CI ~[0.0951, 0.3731] straddling 0.20 -> NIEROZSTRZYGNIĘTE;
        #      boundary equality ci95_low == 0.20 / ci95_high == 0.20 counts as OBALONE)
        w_6_30 = z.wilson_ci(6, 30)
        self.assertAlmostEqual(w_6_30["rate"], 0.20, places=12)
        self.assertLess(w_6_30["ci95_low"], 0.20)
        self.assertGreater(w_6_30["ci95_high"], 0.20)

        # Safe method (two_stage): 6/30 -> NIEROZSTRZYGNIĘTE, 13/30 -> OBALONE, ci95_low == 0.20 -> OBALONE
        s_safe_straddle = _make_summary(safe_hi=0.037)
        s_safe_straddle["unified_multicircuit_benchmark"]["algorithms"]["two_stage_p_plus_jacobian_cosine"][
            "top1_decoy_wilson"
        ] = w_6_30
        self.assertEqual(
            z.evaluate_preregistered_verdicts(s_safe_straddle)["Q1a_decoy_resistance"],
            "NIEROZSTRZYGNIĘTE",
        )
        w_13_30 = z.wilson_ci(13, 30)
        self.assertGreaterEqual(w_13_30["ci95_low"], 0.20)
        s_safe_refute = _make_summary(safe_hi=0.037)
        s_safe_refute["unified_multicircuit_benchmark"]["algorithms"]["two_stage_p_plus_jacobian_cosine"][
            "top1_decoy_wilson"
        ] = w_13_30
        self.assertEqual(
            z.evaluate_preregistered_verdicts(s_safe_refute)["Q1a_decoy_resistance"],
            "OBALONE",
        )
        s_safe_eq = _make_summary(safe_hi=0.037)
        s_safe_eq["archetype_a_rmsnorm_scale_decoy"]["algorithms"]["two_stage_p_plus_jacobian_cosine"][
            "top1_decoy_wilson"
        ] = _wstat(0.35, 0.20, 0.50)
        self.assertEqual(
            z.evaluate_preregistered_verdicts(s_safe_eq)["Q1a_decoy_resistance"],
            "OBALONE",
        )

        # Naive method (write_l2_norm): 6/30 -> NIEROZSTRZYGNIĘTE, 1/30 -> OBALONE, ci95_high == 0.20 -> OBALONE
        s_naive_straddle = _make_summary(safe_hi=0.037)
        s_naive_straddle["unified_multicircuit_benchmark"]["algorithms"]["write_l2_norm"][
            "top1_decoy_wilson"
        ] = w_6_30
        self.assertEqual(
            z.evaluate_preregistered_verdicts(s_naive_straddle)["Q1a_decoy_resistance"],
            "NIEROZSTRZYGNIĘTE",
        )
        w_1_30 = z.wilson_ci(1, 30)
        self.assertLessEqual(w_1_30["ci95_high"], 0.20)
        s_naive_refute = _make_summary(safe_hi=0.037)
        s_naive_refute["unified_multicircuit_benchmark"]["algorithms"]["write_l2_norm"][
            "top1_decoy_wilson"
        ] = w_1_30
        self.assertEqual(
            z.evaluate_preregistered_verdicts(s_naive_refute)["Q1a_decoy_resistance"],
            "OBALONE",
        )
        s_naive_eq = _make_summary(safe_hi=0.037)
        s_naive_eq["archetype_a_rmsnorm_scale_decoy"]["algorithms"]["write_l2_norm"][
            "top1_decoy_wilson"
        ] = _wstat(0.08, 0.02, 0.20)
        self.assertEqual(
            z.evaluate_preregistered_verdicts(s_naive_eq)["Q1a_decoy_resistance"],
            "OBALONE",
        )

        # (5) Q1b rejects overlapping top3_recall 95% CIs and rejects forward-pass ratio < 8x
        s_overlap = _make_summary(safe_hi=0.037, fp_hi=0.92, ts_lo=0.90)
        self.assertEqual(z.evaluate_preregistered_verdicts(s_overlap)["Q1b_two_stage_om_recall"], "NIEROZSTRZYGNIĘTE")
        s_slow = _make_summary(safe_hi=0.037, oracle_fwd=250.0)  # 250 / 36.67 = 6.8x < 8x
        self.assertEqual(z.evaluate_preregistered_verdicts(s_slow)["Q1b_two_stage_om_recall"], "NIEROZSTRZYGNIĘTE")


if __name__ == "__main__":
    unittest.main()
