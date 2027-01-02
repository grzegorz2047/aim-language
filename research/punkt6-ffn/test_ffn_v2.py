"""Integration & unit tests for Wave-2 `punkt6_v2` (real `origin/main` `aim_lang`, `.aimdata`, ORT 1.32.0)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

V2_DIR = Path(__file__).resolve().parent
REPO_ROOT = V2_DIR.parents[1]
for p in (V2_DIR, REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import ffn_aim_proto as proto  # noqa: E402
import ffn_net_exporter as exp1  # noqa: E402
import ffn_v2_controls as ctrl2  # noqa: E402
import ffn_v2_exporter as exp2  # noqa: E402


class TestRealAimLangAndORT(unittest.TestCase):
    def test_all_seven_rule_kinds_compile_multi_aimdata_and_run_ort(self) -> None:
        rng = np.random.default_rng(2028)
        d, H, T = 16, 48, 4
        layer = proto.SwiGLULayer.random(d, H, seed=2028, dtype=np.float32)
        wg, wu, wd = exp1.weights_from_proto_layer(layer)
        S = [1, 5, 9, 13, 19, 25, 31, 41]
        comp, _ = layer.partition(S)
        x = rng.standard_normal((T, d)).astype(np.float32)
        y_sc_ref = comp.forward(x, dtype=np.float32)
        pos = np.array([0, 1, 2, 3], dtype=np.int64)
        toks = np.array([12, 3, 99, 7], dtype=np.int64)

        pw2 = exp2.fit_piecewise_rank2(rng.standard_normal((200, d)), rng.standard_normal((200, d)), rank=2)
        pw4 = exp2.fit_piecewise_4way_2gate(rng.standard_normal((200, d)), rng.standard_normal((200, d)), rank=1)
        rules = {
            "constant": {"family": "constant_mean", "mu": rng.standard_normal(d) * 0.1},
            "token_table": {
                "family": "token_lookup",
                "vocab_size": 100,
                "table_tokens": [12, 3, 7],
                "table_vecs": rng.standard_normal((3, d)) * 0.2,
                "default_vec": rng.standard_normal(d) * 0.05,
            },
            "rank1_linear": {
                "family": "rank1_linear",
                "w": rng.standard_normal(d) * 0.2,
                "v": rng.standard_normal(d) * 0.2,
                "b": rng.standard_normal(d) * 0.05,
                "c": 0.25,
            },
            "piecewise_2way": {
                "family": "threshold_rank1",
                "u": rng.standard_normal(d),
                "tau": 0.1,
                "mu_lo": rng.standard_normal(d) * 0.05,
                "mu_hi": rng.standard_normal(d) * 0.1,
                "x_hi_mean": rng.standard_normal(d) * 0.1,
                "w_hi": rng.standard_normal(d) * 0.2,
                "v_hi": rng.standard_normal(d) * 0.2,
            },
            "pos0_beacon_const": {
                "family": "pos0_beacon_branch",
                "c_0": rng.standard_normal(d) * 5.0,
                "c_rest": rng.standard_normal(d) * 0.05,
            },
            "pos0_beacon_affine": {
                "family": "pos0_beacon_branch",
                "c_0": rng.standard_normal(d) * 5.0,
                "c_rest": rng.standard_normal(d) * 0.05,
                "w_0": rng.standard_normal(d) * 0.2,
                "v_0": rng.standard_normal(d) * 0.2,
            },
            "piecewise_rank2": pw2,
            "piecewise_4way_2gate": pw4,
        }

        with tempfile.TemporaryDirectory() as td:
            for label, rule in rules.items():
                out = exp2.compile_and_export_multi(
                    td, name=f"v2_{label}", w_gate=wg, w_up=wu, w_down=wd,
                    group_s=S, rule=rule, seq_len=T,
                )
                self.assertTrue((Path(td) / out["aimdata_file"]).exists())
                self.assertTrue((Path(td) / out["onnx_file"]).exists())
                self.assertTrue(out["multi_report"]["weights_verified"])
                self.assertEqual(len(out["aimdata_sha256"]), 64)

                y_s_ref = exp2.eval_v2_rule(rule, x, pos=pos, tok_ids=toks, dtype=np.float32)
                if label == "token_table":
                    # Raw vocabulary token IDs (including OOV 99) mapped directly inside ONNX graph!
                    feeds: dict[str, np.ndarray] = {"x": x, "tok_id": toks}
                elif "pos0_beacon" in label:
                    feeds = {"x": x, "pos": pos}
                else:
                    feeds = {"x": x}
                # Verify on-disk LF-exact UTF-8 bytes match manifest SHA-256
                disk_multi = (Path(td) / out["multi_aim_file"]).read_bytes()
                self.assertNotIn(b"\r\n", disk_multi)
                self.assertEqual(exp2._sha256(disk_multi), out["multi_aim_sha256"])
                y_tot_ref = (y_sc_ref + y_s_ref).astype(np.float32)

                for opt in (False, True):
                    res = exp2.run_ort_and_compare(
                        out["onnx_model"], feeds, [y_tot_ref, y_sc_ref, y_s_ref], optimize=opt,
                    )
                    for m in res["metrics"]:
                        self.assertLess(m["rel_l2"], 1e-5, msg=(label, opt, m))
                        self.assertLess(m["max_abs"], 1e-4, msg=(label, opt, m))

                if label == "token_table":
                    # Verify negative and huge OOV raw token IDs route cleanly to fallback row 0 in ORT
                    oov_toks = np.array([-5, 999999, 12, 0], dtype=np.int64)
                    y_s_oov = exp2.eval_v2_rule(rule, x, tok_ids=oov_toks, dtype=np.float32)
                    res_oov = exp2.run_ort_and_compare(
                        out["onnx_model"],
                        {"x": x, "tok_id": oov_toks},
                        [(y_sc_ref + y_s_oov).astype(np.float32), y_sc_ref, y_s_oov],
                        optimize=True,
                    )
                    self.assertEqual(res_oov["metrics"][2]["max_ulp"], 0)

                # Also verify compensated split sum error stays tiny
                comp_eval = exp1.compensated_split_eval_f32(x, wg, wu, wd, S, y_s_ref)
                self.assertIn("neumaier_pair_exact", comp_eval["metrics_vs_fp64_full"])

    def test_real_origin_main_if_nets_compile_and_execute_ort(self) -> None:
        rng = np.random.default_rng(77)
        d = 16
        # 1) pos0_beacon_branch via real origin/main `if pos_f32 == zero_f32`
        c0 = rng.standard_normal(d).astype(np.float32) * 10.0
        crest = rng.standard_normal(d).astype(np.float32) * 0.1
        pos0_rule = {"family": "pos0_beacon_branch", "c_0": c0, "c_rest": crest}

        # 2) piecewise_rank2 via real origin/main `if gate_score > gate_tau`
        X = rng.standard_normal((160, d))
        u_true = rng.standard_normal(d)
        u_true /= np.linalg.norm(u_true)
        tau_true = float(np.quantile(X @ u_true, 0.5))
        hi = X @ u_true > tau_true
        Y = np.zeros((160, d))
        V_hi = rng.standard_normal((d, 2))
        U_hi = rng.standard_normal((2, d))
        V_lo = rng.standard_normal((d, 2)) * 0.2
        U_lo = rng.standard_normal((2, d)) * 0.2
        Y[hi] = (X[hi] @ V_hi) @ U_hi + 0.5
        Y[~hi] = (X[~hi] @ V_lo) @ U_lo - 0.3
        pw2_rule = exp2.fit_piecewise_rank2(X, Y, u_fixed=u_true, quantiles=(0.5,), rank=2, ridge=1e-10)
        np.testing.assert_allclose(
            exp2.eval_v2_rule(pw2_rule, X, dtype=np.float64), Y, rtol=1e-6, atol=1e-6,
        )

        with tempfile.TemporaryDirectory() as td:
            res_p0 = exp2.compile_and_export_if_net(td, name="if_pos0", rule=pos0_rule)
            for pos_val, expected in ((0.0, c0), (1.0, crest), (7.0, crest)):
                out = exp2.run_ort_and_compare(
                    res_p0["onnx_model"],
                    {"pos_f32": np.array([pos_val], dtype=np.float32)},
                    [expected.reshape(1, d)],
                )
                self.assertEqual(out["metrics"][0]["max_ulp"], 0)
                self.assertEqual(out["metrics"][0]["max_abs"], 0.0)

            res_pw = exp2.compile_and_export_if_net(td, name="if_pw2", rule=pw2_rule)
            hi_idx = int(np.nonzero(hi)[0][0])
            lo_idx = int(np.nonzero(~hi)[0][0])
            for idx in (hi_idx, lo_idx):
                xr = X[idx : idx + 1].astype(np.float32)
                er = exp2.eval_v2_rule(pw2_rule, xr, dtype=np.float32)
                out = exp2.run_ort_and_compare(res_pw["onnx_model"], {"x": xr}, [er])
                self.assertLess(out["metrics"][0]["max_abs"], 1e-4)
                self.assertLess(out["metrics"][0]["rel_l2"], 1e-5)

    def test_v2_byte_budgets_smollm2_135m(self) -> None:
        d, H = 576, 1536
        b_p0 = exp2.v2_rule_byte_budget(d, H, {"family": "pos0_beacon_branch", "c_0": np.zeros(d), "c_rest": np.zeros(d)}, dtype="bf16")
        self.assertEqual(b_p0["payload_bytes"], 2 * d * 2)
        self.assertEqual(b_p0["k_min"], 1)  # 2304 + 256 = 2560 < 3456!

        pw2_dummy = {"family": "piecewise_rank2", "rank": 2, "v_lo": np.zeros((d, 2))}
        b_pw2 = exp2.v2_rule_byte_budget(d, H, pw2_dummy, dtype="bf16")
        self.assertEqual(b_pw2["payload_bytes"], 11 * d * 2 + 4)  # (3 + 4*2)*d*2 + 4
        self.assertEqual(b_pw2["k_min"], 4)  # (12676 + 256) // 3456 + 1 = 4

        pw4_dummy = {"family": "piecewise_4way_2gate", "rank": 1, "regions": {"00": {"v": np.zeros((d, 1))}}}
        b_pw4 = exp2.v2_rule_byte_budget(d, H, pw4_dummy, dtype="bf16")
        self.assertEqual(b_pw4["payload_bytes"], 14 * d * 2 + 8)
        self.assertEqual(b_pw4["k_min"], 5)

        t1_dummy = {"family": "threshold_rank1"}
        b_t1 = exp2.v2_rule_byte_budget(d, H, t1_dummy, dtype="bf16")
        self.assertEqual(b_t1["payload_bytes"], 5 * d * 2 + 8)
        self.assertEqual(b_t1["total_added_bytes"], 6024)
        self.assertEqual(b_t1["k_min"], 2)

    def test_v2_exporter_negative_guards_and_no_orphans(self) -> None:
        rng = np.random.default_rng(88)
        d, H = 8, 16
        wg = rng.standard_normal((d, H))
        wu = rng.standard_normal((d, H))
        wd = rng.standard_normal((d, H))
        const_rule = {"family": "constant", "mu": np.zeros(d)}

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1) Affine pos0_beacon_branch MUST be rejected by compile_and_export_if_net (never drop w_0/v_0)
            aff_pos0 = {
                "family": "pos0_beacon_branch",
                "c_0": np.ones(d), "c_rest": np.zeros(d),
                "w_0": np.ones(d), "v_0": np.ones(d),
            }
            with self.assertRaises(ValueError):
                exp2.compile_and_export_if_net(td, name="bad_aff", rule=aff_pos0)
            self.assertEqual(list(td_p.iterdir()), [])

            # 2) Mismatched weight shapes rejected with zero orphan files
            with self.assertRaises(ValueError):
                exp2.compile_and_export_multi(
                    td, name="bad_shape", w_gate=wg, w_up=wu[:, :-1], w_down=wd, group_s=[0, 1], rule=const_rule
                )
            self.assertEqual(list(td_p.iterdir()), [])

            # 3) Non-finite and float32-overflow (1e39) weights/rules rejected with zero orphan files
            for bad_val in (float("nan"), float("inf"), 1e39):
                wg_bad = wg.copy()
                wg_bad[0, 5] = bad_val
                with self.assertRaises(ValueError, msg=repr(bad_val)):
                    exp2.compile_and_export_multi(
                        td, name="bad_num", w_gate=wg_bad, w_up=wu, w_down=wd, group_s=[0, 1], rule=const_rule
                    )
                with self.assertRaises(ValueError, msg=repr(bad_val)):
                    exp2.compile_and_export_if_net(
                        td, name="bad_if_num",
                        rule={"family": "pos0_beacon_branch", "c_0": np.full(d, bad_val), "c_rest": np.zeros(d)},
                    )
            self.assertEqual(list(td_p.iterdir()), [])

            # 4) overwrite=False rejects duplicate export, overwrite=True succeeds
            exp2.compile_and_export_multi(
                td, name="dup_ok", w_gate=wg, w_up=wu, w_down=wd, group_s=[0, 1], rule=const_rule
            )
            with self.assertRaises(FileExistsError):
                exp2.compile_and_export_multi(
                    td, name="dup_ok", w_gate=wg, w_up=wu, w_down=wd, group_s=[0, 1], rule=const_rule, overwrite=False
                )
            exp2.compile_and_export_multi(
                td, name="dup_ok", w_gate=wg, w_up=wu, w_down=wd, group_s=[0, 1], rule=const_rule, overwrite=True
            )


class TestIsoEnergyUniqueOutlierControls(unittest.TestCase):
    def test_unique_directional_outlier_passes_and_null_rejects(self) -> None:
        rng = np.random.default_rng(3210)
        d, H, k = 16, 128, 4
        n_a, n_b = 400, 300
        Xa = rng.standard_normal((n_a, d))
        Xb = rng.standard_normal((n_b, d))
        # Background isotropic random SwiGLU activations (rms ~ 1)
        layer = proto.SwiGLULayer.random(d, H, seed=3210, dtype=np.float64)
        Ha = layer.hidden(Xa, dtype=np.float64)
        Hb = layer.hidden(Xb, dtype=np.float64)
        Wd = layer.down.copy()  # (d, H)
        S = [0, 1, 2, 3]

        # 1) Plant UNIQUE rms~100 rank-1/2 directional gated outlier on S (no classical +-15% match exists!)
        u_true = rng.standard_normal(d)
        u_true /= np.linalg.norm(u_true)
        v1 = rng.standard_normal(d)
        v1 /= np.linalg.norm(v1)
        v2 = rng.standard_normal(d)
        v2 /= np.linalg.norm(v2)
        w1 = rng.standard_normal(d)
        w2 = rng.standard_normal(d)
        # Override S's writes to exact high-energy gated signal (100x background!)
        Wd_sig = Wd.copy()
        Wd_sig[:, S] = 0.0
        Wd_sig[:, 0] = w1 * 100.0
        Wd_sig[:, 1] = w2 * 100.0
        Ha_sig = Ha.copy()
        Hb_sig = Hb.copy()
        for X_cur, H_cur in ((Xa, Ha_sig), (Xb, Hb_sig)):
            gate_on = (X_cur @ u_true > 0.0).astype(np.float64)
            H_cur[:, 0] = gate_on * (X_cur @ v1)
            H_cur[:, 1] = gate_on * (X_cur @ v2)
            H_cur[:, 2] = 0.0
            H_cur[:, 3] = 0.0

        def fit_pw2(X, Y, u_fixed):
            return exp2.fit_piecewise_rank2(X, Y, u_fixed=u_fixed, quantiles=(0.35, 0.5, 0.65), rank=2, ridge=1e-6)

        def eval_pw2(rule, X):
            return exp2.eval_v2_rule(rule, X, dtype=np.float64)

        res_pass = ctrl2.evaluate_unique_outlier_controls(
            Xa, Ha_sig, Xb, Hb_sig, Wd_sig, S, fit_pw2, eval_pw2,
            n_iso_groups=20, n_rand_triggers=20, min_recovery_vs_mean=0.80, seed=42,
        )
        self.assertEqual(res_pass["verdict"], "PASSED", msg=res_pass)
        self.assertGreaterEqual(res_pass["recovery_vs_mean_s"], 0.80)
        self.assertEqual(res_pass["iso_energy_controls"]["n_valid"], 20)
        self.assertTrue(res_pass["iso_energy_controls"]["local_r2_scale_invariant"])
        self.assertEqual(res_pass["profile_matched_controls"]["n_valid"], 20)
        self.assertTrue(res_pass["checks"]["beats_profile_matched"])
        self.assertGreater(res_pass["s_concentration"]["n_eff"], 0.5)
        self.assertTrue(res_pass["iso_energy_controls"]["pairwise_disjoint"])
        self.assertEqual(res_pass["random_trigger_controls"]["n_valid"], 20)

        # 2) Unique rms~100 ISOTROPIC RANDOM SwiGLU outlier (just scaled by 100x) -> REJECTED!
        Wd_null = Wd.copy()
        Wd_null[:, S] *= 100.0
        res_null = ctrl2.evaluate_unique_outlier_controls(
            Xa, Ha, Xb, Hb, Wd_null, S, fit_pw2, eval_pw2,
            n_iso_groups=20, n_rand_triggers=20, min_recovery_vs_mean=0.80, seed=42,
        )
        self.assertNotEqual(res_null["verdict"], "PASSED", msg=res_null)
        self.assertEqual(res_null["iso_energy_controls"]["n_valid"], 20)
        self.assertEqual(res_null["random_trigger_controls"]["n_valid"], 20)

        # 3) Global LINEAR rank-2 outlier (no gate specificity) -> REJECTED_NON_SPECIFIC_TRIGGER!
        Wd_lin = Wd.copy()
        Wd_lin[:, S] = 0.0
        Wd_lin[:, 0] = w1 * 100.0
        Wd_lin[:, 1] = w2 * 100.0
        Ha_lin = Ha.copy()
        Hb_lin = Hb.copy()
        for X_cur, H_cur in ((Xa, Ha_lin), (Xb, Hb_lin)):
            H_cur[:, 0] = X_cur @ v1
            H_cur[:, 1] = X_cur @ v2
            H_cur[:, 2] = 0.0
            H_cur[:, 3] = 0.0
        res_lin = ctrl2.evaluate_unique_outlier_controls(
            Xa, Ha_lin, Xb, Hb_lin, Wd_lin, S, fit_pw2, eval_pw2,
            n_iso_groups=20, n_rand_triggers=20, min_recovery_vs_mean=0.80, seed=42,
        )
        self.assertEqual(res_lin["verdict"], "REJECTED_NON_SPECIFIC_TRIGGER", msg=res_lin)

    def test_v2_controls_rejects_pos0_spike_plus_noise_invalid_indices_and_dead_pool(self) -> None:
        rng = np.random.default_rng(7711)
        d, H = 12, 96
        n_a, n_b = 320, 320  # 10 seqs x 32 positions
        pos_a = np.tile(np.arange(32, dtype=np.int64), 10)
        pos_b = np.tile(np.arange(32, dtype=np.int64), 10)
        Xa = rng.standard_normal((n_a, d))
        Xb = rng.standard_normal((n_b, d))
        # Make pos==0 separable in x[:, 0]
        Xa[pos_a == 0, 0] = 8.0
        Xb[pos_b == 0, 0] = 8.0

        layer = proto.SwiGLULayer.random(d, H, seed=7711, dtype=np.float64)
        Ha = layer.hidden(Xa, dtype=np.float64)
        Hb = layer.hidden(Xb, dtype=np.float64)
        Wd = layer.down.copy()
        S = [0, 1, 2, 3]

        # Plant huge pos==0 spike (norm ~1000) + pure unrecoverable random noise on pos>=1
        Ha_sp = Ha.copy()
        Hb_sp = Hb.copy()
        Ha_sp[:, 0] = np.where(pos_a == 0, 1000.0, rng.standard_normal(n_a))
        Hb_sp[:, 0] = np.where(pos_b == 0, 1000.0, rng.standard_normal(n_b))
        Ha_sp[:, 1:4] = 0.0
        Hb_sp[:, 1:4] = 0.0

        def fit_pw2(X, Y, u_fixed):
            return exp2.fit_piecewise_rank2(X, Y, u_fixed=u_fixed, quantiles=(0.5, 0.9, 0.95), rank=2, ridge=1e-4)

        def eval_pw2(rule, X):
            return exp2.eval_v2_rule(rule, X, dtype=np.float64)

        # 1a) With explicit pos_a/pos_b: MUST be REJECTED (pos>=1 noise fails separate pos>=1 gate!)
        res_with_pos = ctrl2.evaluate_unique_outlier_controls(
            Xa, Ha_sp, Xb, Hb_sp, Wd, S, fit_pw2, eval_pw2,
            n_iso_groups=20, n_rand_triggers=20, pos_a=pos_a, pos_b=pos_b, seed=7,
        )
        self.assertEqual(res_with_pos["verdict"], "REJECTED", msg=res_with_pos)
        self.assertFalse(res_with_pos["checks"]["pos_ge1_recovery_ok"])

        # 1b) Even WITHOUT pos_a/pos_b: spike-dominance guard MUST catch and REJECT!
        res_no_pos = ctrl2.evaluate_unique_outlier_controls(
            Xa, Ha_sp, Xb, Hb_sp, Wd, S, fit_pw2, eval_pw2,
            n_iso_groups=20, n_rand_triggers=20, seed=7,
        )
        self.assertEqual(res_no_pos["verdict"], "REJECTED", msg=res_no_pos)
        self.assertTrue(res_no_pos["spike_guard"]["spike_dominated"])
        self.assertFalse(res_no_pos["checks"]["non_spike_recovery_ok"])

        # 2) Invalid group_s indices MUST raise ValueError
        for bad_s in ([-1, 0], [1, 1], [H], [True], [1.5], [], list(range(H))):
            with self.assertRaises(ValueError, msg=repr(bad_s)):
                ctrl2.evaluate_unique_outlier_controls(
                    Xa, Ha, Xb, Hb, Wd, bad_s, fit_pw2, eval_pw2, n_iso_groups=4, n_rand_triggers=4,
                )

        # 3) Mostly dead background pool (<20 valid controls) -> INSUFFICIENT_SIGNAL
        Ha_dead = Ha.copy()
        Ha_dead[:, 4:] = 0.0
        Ha_dead[:, 4:12] = Ha[:, 4:12]  # only 8 alive background neurons -> cannot yield 20 valid k=4 controls
        res_dead = ctrl2.evaluate_unique_outlier_controls(
            Xa, Ha_dead, Xb, Hb, Wd, S, fit_pw2, eval_pw2, n_iso_groups=20, n_rand_triggers=5, seed=7,
        )
        self.assertEqual(res_dead["verdict"], "INSUFFICIENT_SIGNAL")
        self.assertEqual(res_dead["reason"], "insufficient_valid_controls")

    def test_baseline_class_split_and_profile_matched_spectrum_regressions(self) -> None:
        # 1) Exact _build_baseline counterexample: Stage A has 2x1000 on pos==0 and 7x(-1,+1)
        #    on pos>=1 (pooled mean = 125.0, pos>=1 mean = 0.0), while Stage B has ONLY pos>=1
        #    (12 rows of alternating -1/+1). pred=0 MUST yield recovery == 0.0, NEVER 0.999936.
        pos_a = np.array([0, 0] + [1] * 14, dtype=np.int64)
        y_a = np.array([1000.0, 1000.0] + [-1.0, 1.0] * 7, dtype=np.float64).reshape(-1, 1)
        pos_b = np.ones(12, dtype=np.int64)
        y_b = np.array([-1.0, 1.0] * 6, dtype=np.float64).reshape(-1, 1)

        y_base, mu_rest = ctrl2._build_baseline(y_a, len(y_b), pos_a, pos_b, True)
        self.assertIsNotNone(y_base)
        self.assertIsNotNone(mu_rest)
        np.testing.assert_allclose(y_base, 0.0, atol=1e-12)
        np.testing.assert_allclose(mu_rest, 0.0, atol=1e-12)
        rec0 = ctrl2._mse_recovery(y_b, np.zeros_like(y_b), y_base)
        self.assertAlmostEqual(rec0, 0.0, places=12)

        # Full evaluate_unique_outlier_controls with pos_b strictly pos>=1 and zero-predicting fit
        rng = np.random.default_rng(4401)
        d, H = 8, 44
        Xa = rng.standard_normal((16, d))
        Xb = rng.standard_normal((12, d))
        Ha = rng.standard_normal((16, H))
        Hb = rng.standard_normal((12, H))
        Wd = np.eye(d, H, dtype=np.float64)
        Wd[:, 0] = 1.0
        Wd[:, 1:] = rng.standard_normal((d, H - 1)) * 0.25
        Ha[:, 0] = y_a[:, 0]
        Hb[:, 0] = y_b[:, 0]
        Ha[:, 1] = 0.0
        Hb[:, 1] = 0.0

        def fit_zero(_X, _Y, _u):
            return {"kind": "zero"}

        def eval_zero(_rule, X):
            return np.zeros_like(X, dtype=np.float64)

        res_ge1_only = ctrl2.evaluate_unique_outlier_controls(
            Xa, Ha, Xb, Hb, Wd, [0, 1], fit_zero, eval_zero,
            n_iso_groups=4, n_rand_triggers=4, pos_a=pos_a, pos_b=pos_b, separate_pos0=True, seed=3,
        )
        self.assertEqual(res_ge1_only["verdict"], "REJECTED", msg=res_ge1_only)
        self.assertAlmostEqual(res_ge1_only["recovery_vs_mean_s"], 0.0, places=12)
        self.assertAlmostEqual(res_ge1_only["recovery_vs_mean_s_pos_ge1"], 0.0, places=12)

        # 2) Missing Stage-A reference class for a class present in Stage B -> INSUFFICIENT_SIGNAL
        pos_a_no0 = np.ones(16, dtype=np.int64)
        pos_b_has0 = np.array([0] + [1] * 11, dtype=np.int64)
        yb_miss, mr_miss = ctrl2._build_baseline(y_a, len(y_b), pos_a_no0, pos_b_has0, True)
        self.assertIsNone(yb_miss)
        self.assertIsNone(mr_miss)
        res_miss = ctrl2.evaluate_unique_outlier_controls(
            Xa, Ha, Xb, Hb, Wd, [0, 1], fit_zero, eval_zero,
            n_iso_groups=4, n_rand_triggers=4, pos_a=pos_a_no0, pos_b=pos_b_has0, separate_pos0=True, seed=3,
        )
        self.assertEqual(res_miss["verdict"], "INSUFFICIENT_SIGNAL")
        self.assertEqual(res_miss["reason"], "missing_stage_a_position_class_baseline")

        # Providing only one of pos_a / pos_b when separate_pos0=True raises ValueError
        with self.assertRaises(ValueError):
            ctrl2.evaluate_unique_outlier_controls(
                Xa, Ha, Xb, Hb, Wd, [0, 1], fit_zero, eval_zero,
                n_iso_groups=4, n_rand_triggers=4, pos_a=pos_a, pos_b=None, separate_pos0=True,
            )

        # 3) Profile-matched spectrum regression: S has exact equal-norm orthogonal columns
        #    RMS=(1, 1) (N_eff=2), while each of the 4 sampled disjoint k=2 control groups has
        #    exact 1 active + 1 dead neuron RMS=(1, 0) (N_eff=1).
        #    Such controls MUST enter iso_energy_controls (n_valid_iso=4) yet MUST NOT enter
        #    profile_matched_controls (n_valid_profile=0) -> INSUFFICIENT_SIGNAL.
        n_p = 64
        d_p, H_p = 6, 42
        Xp_a = rng.standard_normal((n_p, d_p))
        Xp_b = rng.standard_normal((n_p, d_p))
        Wd_p = np.zeros((d_p, H_p), dtype=np.float64)
        Wd_p[0, :] = np.sqrt(d_p)
        Wd_p[0, 1] = 0.0
        Wd_p[1, 1] = np.sqrt(d_p)
        Hp_a = np.zeros((n_p, H_p), dtype=np.float64)
        Hp_b = np.zeros((n_p, H_p), dtype=np.float64)
        # S = [0, 1] has two active orthogonal neurons with equal RMS=1 (N_eff == 2.0)
        sig1_a = np.where(np.arange(n_p) % 2 == 0, 1.0, -1.0)
        sig2_a = np.where((np.arange(n_p) // 2) % 2 == 0, 1.0, -1.0)
        Hp_a[:, 0] = sig1_a
        Hp_a[:, 1] = sig2_a
        Hp_b[:, 0] = sig1_a
        Hp_b[:, 1] = sig2_a
        s_prof_exact = ctrl2._neuron_energy_profile(Hp_a, Wd_p, [0, 1])
        np.testing.assert_allclose(s_prof_exact["sorted_rms"], [1.0, 1.0], rtol=1e-12, atol=1e-12)
        self.assertAlmostEqual(s_prof_exact["n_eff"], 2.0, places=12)

        # Activate exactly one neuron per sampled k=2 control pair -> RMS=(1, 0), N_eff=1
        sampled_groups, _ = ctrl2.sample_iso_energy_groups(H_p, [0, 1], n_iso_groups=4, seed=5)
        for grp in sampled_groups:
            Hp_a[:, grp[0]] = sig1_a
            Hp_b[:, grp[0]] = sig1_a

        res_partial_spec = ctrl2.evaluate_unique_outlier_controls(
            Xp_a, Hp_a, Xp_b, Hp_b, Wd_p, [0, 1], fit_zero, eval_zero,
            n_iso_groups=4, n_rand_triggers=4, seed=5,
        )
        self.assertEqual(res_partial_spec["verdict"], "INSUFFICIENT_SIGNAL")
        self.assertEqual(res_partial_spec["reason"], "insufficient_valid_controls")
        self.assertEqual(res_partial_spec["n_valid_iso"], 4)
        self.assertEqual(res_partial_spec["n_valid_profile"], 0)

        # Also verify when all background neurons ARE active (k=2), matched_n_eff_mean == s N_eff
        Hp_a_full = Hp_a.copy()
        Hp_b_full = Hp_b.copy()
        Hp_a_full[:, 2:] = rng.standard_normal((n_p, H_p - 2))
        Hp_b_full[:, 2:] = rng.standard_normal((n_p, H_p - 2))
        res_full_spec = ctrl2.evaluate_unique_outlier_controls(
            Xp_a, Hp_a_full, Xp_b, Hp_b_full, Wd_p, [0, 1], fit_zero, eval_zero,
            n_iso_groups=4, n_rand_triggers=4, seed=5,
        )
        self.assertEqual(res_full_spec["profile_matched_controls"]["n_valid"], 4)
        self.assertAlmostEqual(
            res_full_spec["profile_matched_controls"]["matched_n_eff_mean"],
            res_full_spec["s_concentration"]["n_eff"],
            places=6,
        )

    def test_low_amplitude_neff_and_pos_ge1_spike_guard_regressions(self) -> None:
        # 1) Scale-invariant N_eff: RMS = 8e-7 (e^2 = 4.1e-25 < 1e-24) MUST give N_eff == 2.0
        signs = np.tile([1.0, -1.0], 32)
        h_small = 8e-7 * np.column_stack([signs, signs])
        prof_small = ctrl2._neuron_energy_profile(h_small, np.ones((1, 2), dtype=np.float64), [0, 1])
        np.testing.assert_allclose(prof_small["sorted_rms"], [8e-7, 8e-7], rtol=1e-12, atol=0.0)
        self.assertAlmostEqual(prof_small["n_eff"], 2.0, places=12)
        self.assertAlmostEqual(prof_small["top1_share"], 0.5, places=12)

        # 2) pos==1 mega-spike (20xT32) + noise elsewhere: MUST be REJECTED BOTH without
        #    positions (scope="all_rows") AND with positions supplied (scope="pos_ge1")!
        rng = np.random.default_rng(42)
        length, spike = 32, 1
        n, d, width = 20 * length, 8, 42
        positions = np.arange(n, dtype=np.int64) % length
        at_spike = positions == spike

        def _make_batch():
            x = rng.standard_normal((n, d))
            x[at_spike, 0] = 8.0
            h = rng.standard_normal((n, width))
            h[at_spike, 0] = 1000.0
            h[:, 1] = 0.0
            return x, h

        def _pred_step(rule, x):
            high = (x @ rule["direction"]) > rule["threshold"]
            return np.where(high[:, None], rule["above"], rule["below"])

        def _fit_step(x, y, direction):
            if direction is None:
                direction = (x - x.mean(0)).T @ (y[:, 0] - y[:, 0].mean())
                direction = direction / np.linalg.norm(direction)
            scores = x @ direction
            cands = []
            for q in (1.0 / length, 1.0 - 1.0 / length):
                thr = float(np.quantile(scores, q))
                hi = scores > thr
                rule = {"direction": direction, "threshold": thr, "above": y[hi].mean(0), "below": y[~hi].mean(0)}
                cands.append((float(np.mean((_pred_step(rule, x) - y) ** 2)), rule))
            return min(cands, key=lambda pair: pair[0])[1]

        xa, ha = _make_batch()
        xb, hb = _make_batch()
        down = rng.standard_normal((d, width))
        down[:, 0] = 1.0

        res_no_pos = ctrl2.evaluate_unique_outlier_controls(
            xa, ha, xb, hb, down, [0, 1], _fit_step, _pred_step, seed=0,
        )
        self.assertEqual(res_no_pos["verdict"], "REJECTED", msg=res_no_pos)
        self.assertEqual(res_no_pos["spike_guard"]["scope"], "all_rows")
        self.assertEqual(res_no_pos["spike_guard"]["status"], "enforced_triggered")
        self.assertTrue(res_no_pos["checks"]["spike_guard_enforced"])
        self.assertFalse(res_no_pos["checks"]["non_spike_recovery_ok"])
        self.assertIn("failed_non_spike_recovery_guard", res_no_pos["failure_reasons"])

        res_with_pos = ctrl2.evaluate_unique_outlier_controls(
            xa, ha, xb, hb, down, [0, 1], _fit_step, _pred_step,
            pos_a=positions, pos_b=positions, seed=0,
        )
        self.assertEqual(res_with_pos["verdict"], "REJECTED", msg=res_with_pos)
        self.assertEqual(res_with_pos["spike_guard"]["scope"], "pos_ge1")
        self.assertEqual(res_with_pos["spike_guard"]["status"], "enforced_triggered")
        self.assertTrue(res_with_pos["checks"]["spike_guard_enforced"])
        self.assertFalse(res_with_pos["checks"]["non_spike_recovery_ok"])
        self.assertIn("failed_non_spike_recovery_guard", res_with_pos["failure_reasons"])

        # 3) Short subset (n < 20) explicitly flags spike_guard as skipped_insufficient_rows
        sg_short = ctrl2._spike_dominance_check(xa[:12], xb[:12], np.zeros_like(xb[:12]), scope="all_rows")
        self.assertFalse(sg_short["enforced"])
        self.assertEqual(sg_short["status"], "skipped_insufficient_rows")

    def test_t20_pos1_boundary_and_weak_secondary_spike_regressions(self) -> None:
        # 1) T=20 pos==1 spike + noise AND T=32 pos==1 with 19x1000 + 1x50 weak spike:
        #    MUST be REJECTED both WITHOUT positions (median-centered top-5% trim) AND WITH
        #    positions (all_rows + pos_ge1 + Stage-A dominant-position exclusion guard).
        for length, weak in ((20, False), (32, True)):
            n, d, width = 20 * length, 8, 42
            rng = np.random.default_rng(42)
            pos = np.arange(n, dtype=np.int64) % length
            spike = pos == 1

            def _batch():
                x = rng.standard_normal((n, d))
                x[spike, 0] = 8.0
                if weak:
                    x[spike, 1] = 1.0
                    x[1, 1] = 0.05
                h = rng.standard_normal((n, width))
                h[spike, 0] = 1000.0 * x[spike, 1] if weak else 1000.0
                h[:, 1] = 0.0
                return x, h

            def _pred(rule, x):
                direction, threshold, above, below = rule
                high = (x @ direction) > threshold
                return np.where(high[:, None], x[:, 1, None] * above if weak else above, below)

            def _fit(x, y, direction):
                if direction is None:
                    direction = (x - x.mean(0)).T @ (y[:, 0] - y[:, 0].mean())
                    direction /= np.linalg.norm(direction)
                scores = x @ direction
                cands = []
                for q in (1.0 / length, 1.0 - 1.0 / length):
                    thr = float(np.quantile(scores, q, method="midpoint" if weak else "linear"))
                    hi = scores > thr
                    if weak:
                        feat = x[hi, 1]
                        above = (feat @ y[hi]) / (feat @ feat)
                    else:
                        above = y[hi].mean(0)
                    rule = (direction, thr, above, y[~hi].mean(0))
                    cands.append((float(np.mean((_pred(rule, x) - y) ** 2)), rule))
                return min(cands, key=lambda pair: pair[0])[1]

            xa, ha = _batch()
            xb, hb = _batch()
            down = rng.standard_normal((d, width))
            down[:, 0] = 1.0

            res_no_pos = ctrl2.evaluate_unique_outlier_controls(
                xa, ha, xb, hb, down, [0, 1], _fit, _pred, seed=0,
            )
            self.assertEqual(res_no_pos["verdict"], "REJECTED", msg=(length, weak, False, res_no_pos))
            self.assertEqual(res_no_pos["claim_scope"], "retained_rows_after_top5pct_trim_only")
            self.assertFalse(res_no_pos["checks"]["non_spike_recovery_ok"])
            self.assertGreater(res_no_pos["spike_guard"]["n_trimmed_b"], 0)

            res_with_pos = ctrl2.evaluate_unique_outlier_controls(
                xa, ha, xb, hb, down, [0, 1], _fit, _pred, pos_a=pos, pos_b=pos, seed=0,
            )
            self.assertEqual(res_with_pos["verdict"], "REJECTED", msg=(length, weak, True, res_with_pos))
            self.assertEqual(res_with_pos["claim_scope"], "position_stratified_pos0_and_stage_a_dominant_pos")
            self.assertTrue(res_with_pos["dominant_pos_guard"]["triggered"])
            self.assertEqual(res_with_pos["dominant_pos_guard"]["stage_a_dominant_pos"], 1)
            self.assertFalse(res_with_pos["checks"]["dominant_pos_exclusion_ok"])
            self.assertIn("failed_dominant_pos_exclusion_guard", res_with_pos["failure_reasons"])

        # 2) Genuine content rule across ALL pos>=1 positions (even alongside a pos==0 spike!)
        #    MUST still PASS with positions supplied (dominant_pos_guard not falsely triggered).
        rng2 = np.random.default_rng(7799)
        d2, H2, n2 = 16, 128, 400
        pos2 = np.arange(n2, dtype=np.int64) % 20
        Xa2 = rng2.standard_normal((n2, d2))
        Xb2 = rng2.standard_normal((n2, d2))
        layer2 = proto.SwiGLULayer.random(d2, H2, seed=7799, dtype=np.float64)
        Ha2 = layer2.hidden(Xa2, dtype=np.float64)
        Hb2 = layer2.hidden(Xb2, dtype=np.float64)
        Wd2 = layer2.down.copy()
        Wd2[:, :4] = 0.0
        u_t = rng2.standard_normal(d2)
        u_t /= np.linalg.norm(u_t)
        v1 = rng2.standard_normal(d2)
        v1 /= np.linalg.norm(v1)
        v2 = rng2.standard_normal(d2)
        v2 /= np.linalg.norm(v2)
        Wd2[:, 0] = rng2.standard_normal(d2) * 100.0
        Wd2[:, 1] = rng2.standard_normal(d2) * 100.0
        for X_c, H_c in ((Xa2, Ha2), (Xb2, Hb2)):
            g_on = (X_c @ u_t > 0.0).astype(np.float64)
            H_c[:, 0] = g_on * (X_c @ v1)
            H_c[:, 1] = g_on * (X_c @ v2)
            H_c[:, 2:4] = 0.0

        def _fit_pw2(X, Y, u_fixed):
            return exp2.fit_piecewise_rank2(X, Y, u_fixed=u_fixed, quantiles=(0.35, 0.5, 0.65), rank=2, ridge=1e-6)

        def _eval_pw2(rule, X):
            return exp2.eval_v2_rule(rule, X, dtype=np.float64)

        res_genuine = ctrl2.evaluate_unique_outlier_controls(
            Xa2, Ha2, Xb2, Hb2, Wd2, [0, 1, 2, 3], _fit_pw2, _eval_pw2,
            pos_a=pos2, pos_b=pos2, seed=42,
        )
        self.assertEqual(res_genuine["verdict"], "PASSED", msg=res_genuine)
        self.assertFalse(res_genuine["dominant_pos_guard"]["triggered"])
        self.assertTrue(res_genuine["checks"]["dominant_pos_exclusion_ok"])


if __name__ == "__main__":
    unittest.main()
