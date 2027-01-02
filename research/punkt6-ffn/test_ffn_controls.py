"""Deterministic unit tests & synthetic canaries for Punkt 6 FFN harness.

Run with:
    python -B -m unittest -v test_ffn_controls.py
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
import unittest

import numpy as np

THIS_DIR = str(Path(__file__).resolve().parent)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from ffn_controls import (
    FalsificationThresholds,
    MiniTransformer,
    MiniTransformerConfig,
    StageALockError,
    TokenDataset,
    build_stage_a_lock,
    collect_stage_a_activations,
    evaluate_stage_b,
    fit_gate_only_threshold,
    forward_sequence,
    init_random_transformer,
    sample_matched_random_groups,
    verify_stage_a_lock,
)


def _make_dataset(prefix: str, n_seqs: int, seq_len: int, vocab_size: int, seed: int) -> TokenDataset:
    rng = np.random.default_rng(seed)
    ids = [f"{prefix}_{i:03d}" for i in range(n_seqs)]
    tokens = rng.integers(0, vocab_size, size=(n_seqs, seq_len), dtype=np.int64)
    return TokenDataset(ids=ids, tokens=tokens)


def _unit(vec: np.ndarray) -> np.ndarray:
    return vec / np.linalg.norm(vec)


def _plant_directional_cluster(
    model: MiniTransformer,
    group: list[int],
    *,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
    gate_scale: float = 4.0,
    up_scale: float = 2.0,
    down_scale: float = 1.6,
    noise: float = 0.02,
    layer: int = 0,
    seed: int = 100,
) -> None:
    """Plant a sharp directional threshold-gated rank-1 cluster in SwiGLU MLP."""
    rng = np.random.default_rng(seed)
    lw = model.layers[layer]
    d = model.config.d_model
    u = _unit(u_dir)
    v = _unit(v_dir)
    for j in group:
        lw.w_gate[:, j] = gate_scale * u + rng.normal(0.0, noise, size=d)
        lw.w_up[:, j] = up_scale * u + rng.normal(0.0, noise, size=d)
        lw.w_down[:, j] = down_scale * v + rng.normal(0.0, noise, size=d)


def _build_canary1_directional(seed: int = 42):
    """Canary 1a: planted true directional gated rank-1 cluster with matched background."""
    cfg = MiniTransformerConfig(vocab_size=32, d_model=24, d_ff=64, n_layers=3, n_heads=2)
    model = init_random_transformer(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)

    u_true = _unit(rng.normal(size=cfg.d_model))
    v_true = _unit(rng.normal(size=cfg.d_model))
    # Ensure planted cluster output visibly drives logits through LM head
    s_true = [0, 1, 2, 3]
    _plant_directional_cluster(
        model, s_true, u_dir=u_true, v_dir=v_true,
        gate_scale=4.5, up_scale=2.2, down_scale=1.1, noise=0.01, seed=seed + 2,
    )

    # Plant an orthogonal donor cluster S' (different rule!) so foreign_fn is realistic
    u_donor = _unit(rng.normal(size=cfg.d_model))
    u_donor = _unit(u_donor - np.dot(u_donor, u_true) * u_true)
    v_donor = _unit(rng.normal(size=cfg.d_model))
    v_donor = _unit(v_donor - np.dot(v_donor, v_true) * v_true)
    s_donor = [4, 5, 6, 7]
    _plant_directional_cluster(
        model, s_donor, u_dir=u_donor, v_dir=v_donor,
        gate_scale=4.0, up_scale=2.0, down_scale=0.9, noise=0.02, seed=seed + 3,
    )

    # Scale background neurons so random groups R_1..R_M genuinely match S_true's
    # Stage-A group L2 write energy and firing rate while remaining incoherent/non-rank-1.
    lw = model.layers[0]
    for j in range(8, cfg.d_ff):
        lw.w_gate[:, j] *= 3.5
        lw.w_up[:, j] *= 2.0
        lw.w_down[:, j] *= 10.5

    stage_a = _make_dataset("A", n_seqs=60, seq_len=12, vocab_size=cfg.vocab_size, seed=seed + 10)
    stage_b = _make_dataset("B", n_seqs=60, seq_len=12, vocab_size=cfg.vocab_size, seed=seed + 20)
    return model, stage_a, stage_b, s_true, s_donor


def _build_canary1b_token_lexical(seed: int = 77):
    """Canary 1b: planted L0.MLP token-triggered lexical cluster (Family A)."""
    cfg = MiniTransformerConfig(vocab_size=24, d_model=24, d_ff=64, n_layers=3, n_heads=2)
    model = init_random_transformer(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)

    # Dedicate a clean subspace direction in embeddings for 3 trigger tokens (0, 1, 2)
    trigger_tokens = [0, 1, 2]
    u_tok = np.zeros(cfg.d_model, dtype=np.float64)
    u_tok[0] = 1.0
    model.embed[:, 0] *= 0.05  # non-trigger tokens have ~0 projection on axis 0
    for ti, tok in enumerate(trigger_tokens):
        model.embed[tok, 0] = 3.5 + 0.5 * ti  # positive, distinct magnitudes

    # Make L0 attention weak on axis 0 so trigger stays strong (but NOT zero,
    # so (same token ID, changed preceding context) spread is nonzero & measurable!)
    model.layers[0].w_o *= 0.25

    v_tok = _unit(rng.normal(size=cfg.d_model))
    s_true = [0, 1, 2, 3]
    _plant_directional_cluster(
        model, s_true, u_dir=u_tok, v_dir=v_tok,
        gate_scale=4.0, up_scale=2.2, down_scale=0.35, noise=0.01, seed=seed + 2,
    )
    # Make L1 & L2 gentle residuals and calibrate lm_head[:, 5] so clean model predicts
    # token 5 after trigger tokens 0/1/2 without overconfidence (strictly beating zero(S)!)
    for ell in (1, 2):
        model.layers[ell].w_o *= 0.10
        model.layers[ell].w_down *= 0.10
    model.lm_head *= 0.35
    model.lm_head[:, 5] = 1.2 * v_tok

    # Background neurons with matching firing rate (~0.53) & group L2 energy (~29)
    # Using small |u| suppresses negative-tail silu(g)*u below fire_threshold=0.05,
    # naturally yielding ~0.50 firing rate without artificial biases.
    lw = model.layers[0]
    for j in range(4, cfg.d_ff):
        lw.w_gate[:, j] = rng.normal(0.0, 0.25, size=cfg.d_model)
        lw.w_up[:, j] = rng.normal(0.0, 0.12, size=cfg.d_model)
        lw.w_down[:, j] = rng.normal(0.0, 5.5, size=cfg.d_model)

    stage_a = _make_dataset("A", n_seqs=60, seq_len=12, vocab_size=cfg.vocab_size, seed=seed + 10)
    # Include an unseen token ID (tok=23 never in Stage A) in Stage B to verify unseen_id audit
    stage_a.tokens[stage_a.tokens == 23] = 22
    stage_b = _make_dataset("B", n_seqs=60, seq_len=12, vocab_size=cfg.vocab_size, seed=seed + 20)
    # Guarantee trigger tokens predict token 5 on both Stage A and Stage B
    for ds, sd in ((stage_a, seed + 30), (stage_b, seed + 40)):
        rr = np.random.default_rng(sd)
        for i in range(ds.tokens.shape[0]):
            for t in range(ds.tokens.shape[1] - 1):
                if ds.tokens[i, t] in (0, 1, 2):
                    ds.tokens[i, t + 1] = 5
    # Guarantee trigger token 0 appears across multiple distinct preceding contexts in Stage B
    for i in range(12):
        stage_b.tokens[i, 5] = 0
        stage_b.tokens[i, 2] = (i % 7) + 4  # varied preceding context
    return model, stage_a, stage_b, s_true


def _build_canary3_rmsnorm_trap(seed: int = 123):
    """Canary 3: RMSNorm scale-explosion trap.

    Group S_trap = [0,1,2,3] writes:
      - a HUGE constant DC component along axis 0 (so zero(S_trap) collapses
        residual RMS and blows up downstream RMSNorm inv_rms_ratio > 1.5x!),
      - PLUS a varying task-critical signal along v_sig driven by axis 1.
    """
    cfg = MiniTransformerConfig(vocab_size=32, d_model=24, d_ff=64, n_layers=3, n_heads=2)
    model = init_random_transformer(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)

    # Give axes 4..23 multi-dimensional random variance so background neurons R_1..R_4
    # are genuinely high-rank (NOT trivially recoverable by a 1D rank-1 rule!), while
    # axis 0 stays constant positive DC and axis 1 carries the task-critical signal.
    model.embed *= 0.25
    extra = rng.normal(0.0, 0.70, size=(cfg.vocab_size, cfg.d_model - 4))
    # Constant per-token norm on extra axes keeps DC trap jitter small (pure DC + rank-1 mechanism)
    extra = extra * (2.6 / np.linalg.norm(extra, axis=1, keepdims=True))
    model.embed[:, 4:] = extra
    model.embed[:, 0] = 3.8
    model.embed[:, 1] = rng.normal(0.0, 1.5, size=cfg.vocab_size)
    model.layers[0].w_o *= 0.1  # keep axis 0 & 1 crisp at L0.MLP input

    u_dc = np.zeros(cfg.d_model, dtype=np.float64)
    u_dc[0] = 1.0
    v_dc = np.zeros(cfg.d_model, dtype=np.float64)
    v_dc[2] = 1.0  # large DC residual vector

    u_sig = np.zeros(cfg.d_model, dtype=np.float64)
    u_sig[1] = 1.0
    v_sig = _unit(rng.normal(size=cfg.d_model))
    v_sig[0] = 0.0
    v_sig[2] = 0.0
    v_sig = _unit(v_sig)

    lw = model.layers[0]
    # Neurons 0, 1: huge constant DC write (causes zero(S) RMSNorm explosion > 1.5x)
    for j in (0, 1):
        lw.w_gate[:, j] = 2.5 * u_dc
        lw.w_up[:, j] = 2.5 * u_dc
        lw.w_down[:, j] = 4.0 * v_dc
    # Neurons 2, 3: varying task-critical mechanism on top of DC write
    for j in (2, 3):
        lw.w_gate[:, j] = 3.5 * u_sig
        lw.w_up[:, j] = 2.5 * u_sig
        lw.w_down[:, j] = 2.2 * v_sig

    # Make downstream layers strongly responsive to v_sig (and moderate on rest)
    model.layers[1].w_o *= 0.5
    model.lm_head *= 1.5

    # Make L1 & L2 gentle residuals so L0's v_sig reaches lm_head coherently
    # (clean NLL genuinely beats both zero(S_trap) and calib_mean(S_trap)!)
    model.embed[:, 3] = 0.2
    for ell in (1, 2):
        model.layers[ell].w_o *= 0.25
        model.layers[ell].w_down *= 0.25
    model.lm_head *= 1.5

    # Background neurons (4..23): arranged in opposing DC pairs whose means cancel,
    # with independent random (gate, up) directions across axes 4..23 so R_1..R_4 are high-rank!
    for j in range(4, 24, 2):
        w_g = rng.normal(0.0, 0.90, size=cfg.d_model)
        w_g[0] = 0.45
        w_g[1] = 0.0
        lw.w_gate[:, j] = w_g
        w_g2 = rng.normal(0.0, 0.90, size=cfg.d_model)
        w_g2[0] = 0.45
        w_g2[1] = 0.0
        lw.w_gate[:, j + 1] = w_g2
        w_u = rng.normal(0.0, 0.95, size=cfg.d_model)
        w_u[0] = 0.0
        w_u[1] = 0.0
        lw.w_up[:, j] = w_u
        w_u2 = rng.normal(0.0, 0.95, size=cfg.d_model)
        w_u2[0] = 0.0
        w_u2[1] = 0.0
        lw.w_up[:, j + 1] = w_u2
        w_d = rng.normal(0.0, 40.0, size=cfg.d_model)
        w_d[2] = 0.0
        lw.w_down[:, j] = w_d
        lw.w_down[:, j + 1] = -w_d
    # Keep rest small so aggregate residual RMS is dominated by S_trap
    for j in range(24, cfg.d_ff):
        lw.w_down[:, j] *= 0.05

    # S_trap's massive DC write (0, 1) + dominant varying task-critical mechanism (2, 3)
    lw.w_down[:, 0] = 18.0 * v_dc
    lw.w_down[:, 1] = 18.0 * v_dc
    lw.w_down[:, 2] = 13.0 * v_sig
    lw.w_down[:, 3] = 13.0 * v_sig
    s_trap = [0, 1, 2, 3]
    s_donor = [24, 25, 26, 27]
    # Add a coherent correlation in lm_head for axis 1 / v_sig so clean NLL beats ablated NLL
    for tok in range(cfg.vocab_size):
        sign_t = 1.0 if (model.embed[tok, 1] >= 0) else -1.0
        model.lm_head[:, tok] += 1.2 * sign_t * v_sig

    stage_a = _make_dataset("A", n_seqs=60, seq_len=12, vocab_size=cfg.vocab_size, seed=seed + 10)
    stage_b = _make_dataset("B", n_seqs=60, seq_len=12, vocab_size=cfg.vocab_size, seed=seed + 20)
    # Plant a mild token-transition correlation driven by axis-1 tokens (identical rule in A & B)
    pos_toks = np.where(model.embed[:, 1] >= 0)[0]
    neg_toks = np.where(model.embed[:, 1] < 0)[0]
    for ds, sd in ((stage_a, seed + 30), (stage_b, seed + 40)):
        rr = np.random.default_rng(sd)
        for i in range(ds.tokens.shape[0]):
            for t in range(ds.tokens.shape[1] - 1):
                if rr.random() < 0.75:
                    src = ds.tokens[i, t]
                    ds.tokens[i, t + 1] = int(rr.choice(pos_toks if model.embed[src, 1] >= 0 else neg_toks))
    return model, stage_a, stage_b, s_trap, s_donor


def _build_canary4_opposite_sign_up(seed: int = 211):
    """Canary 4: identical positive gate(x) with opposite-sign up(x)!

    A gate-only threshold rule (`if u_gate^T x > tau: mu_hi else: mu_lo`)
    cannot distinguish +up(x) from -up(x) and collapses to ~0 mean -> REJECTED.
    Full `threshold_rank1` tracks the product sign/amplitude -> PASS.
    """
    cfg = MiniTransformerConfig(vocab_size=32, d_model=24, d_ff=64, n_layers=3, n_heads=2)
    model = init_random_transformer(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)

    # Make axis 0 positive on ALL tokens (so gate(x) = silu(scale * x_0) > 0 everywhere!),
    # while axis 1 is +2 on half the tokens and -2 on the other half (opposite-sign up(x)!).
    model.embed *= 0.25
    model.embed[:, 0] = 2.0
    for tok in range(cfg.vocab_size):
        model.embed[tok, 1] = 2.2 if (tok % 2 == 0) else -2.2
    model.layers[0].w_o *= 0.1

    u_gate = np.zeros(cfg.d_model, dtype=np.float64)
    u_gate[0] = 1.0
    u_up = np.zeros(cfg.d_model, dtype=np.float64)
    u_up[1] = 1.0
    v_out = _unit(rng.normal(size=cfg.d_model))
    v_out[0] = 0.0
    v_out[1] = 0.0
    v_out = _unit(v_out)

    s_sign = [0, 1, 2, 3]
    lw = model.layers[0]
    for j in s_sign:
        lw.w_gate[:, j] = 3.0 * u_gate
        lw.w_up[:, j] = 2.5 * u_up
        lw.w_down[:, j] = 1.8 * v_out

    # Matched random background (incoherent directions, similar energy & firing rate)
    for j in range(4, cfg.d_ff):
        lw.w_gate[:, j] = rng.normal(0.0, 0.5, size=cfg.d_model)
        lw.w_gate[0, j] = 2.0
        lw.w_up[:, j] = rng.normal(0.0, 1.0, size=cfg.d_model)
        lw.w_down[:, j] = rng.normal(0.0, 2.6, size=cfg.d_model)

    stage_a = _make_dataset("A", n_seqs=60, seq_len=12, vocab_size=cfg.vocab_size, seed=seed + 10)
    stage_b = _make_dataset("B", n_seqs=60, seq_len=12, vocab_size=cfg.vocab_size, seed=seed + 20)
    return model, stage_a, stage_b, s_sign, u_gate


class TestFFNControlsHarness(unittest.TestCase):
    def test_canary1a_planted_directional_cluster_passes(self):
        model, stage_a, stage_b, s_true, _ = _build_canary1_directional(seed=42)
        lock = build_stage_a_lock(
            model,
            stage_a,
            stage_b.ids,
            target_layer=0,
            group_size=4,
            family="threshold_rank1",
            discovery_mode="rank1_write",
            num_controls=4,
            l2_rel_tol=0.40,
            fire_rel_tol=0.40,
            primary_metric="kl",
            seed=7,
        )
        # Stage-A discovery should recover the planted cluster
        self.assertEqual(lock["group_s"], s_true)
        self.assertEqual(lock["matched_controls"]["status"], "matched")
        self.assertEqual(lock["matched_controls"]["found_controls"], 4)

        report = evaluate_stage_b(model, lock, stage_b)
        self.assertEqual(report["verdict"], "PASS", msg=f"failure_reasons={report['failure_reasons']}, rec={report['recovery']}, rand={report['matched_random_summary']}")
        self.assertTrue(report["checks"]["beats_zero"])
        self.assertTrue(report["checks"]["beats_calib_mean"])
        self.assertTrue(report["checks"]["beats_foreign_fn"])
        self.assertTrue(report["checks"]["beats_matched_random"])
        self.assertTrue(report["checks"]["replay_ok"])
        self.assertTrue(report["checks"]["pr_closure_ok"])
        self.assertGreater(report["recovery"]["vs_mean_kl"], 0.5)
        self.assertGreater(report["recovery"]["vs_zero_kl"], 0.5)
        self.assertEqual(report["metadata"]["foreign_fn_applied_on"], "recipient_x_norm_post_down")
        # 3-way split check: exact FP64 summation-order drift should be tiny
        self.assertLess(report["split_check"]["orig_vs_split_mean_kl"], 1e-12)
        self.assertEqual(len(report["paired_per_doc_kl"]["aim_fn"]), len(stage_b.ids))
        # P/R algebraic closure holds to machine precision
        for arm, pr in report["pr_decomposition"].items():
            self.assertTrue(pr["closure_ok"], msg=f"P/R closure failed for {arm}")
            self.assertTrue(pr["replay_ok"], msg=f"replay failed for {arm}")

    def test_canary1b_token_lexical_cluster_and_context_audit(self):
        model, stage_a, stage_b, s_true = _build_canary1b_token_lexical(seed=77)
        lock = build_stage_a_lock(
            model,
            stage_a,
            stage_b.ids,
            target_layer=0,
            group_size=4,
            family="token_lookup",
            discovery_mode="token_triggered",
            num_controls=4,
            l2_rel_tol=0.45,
            fire_rel_tol=0.45,
            max_lookup_entries=4,
            seed=9,
        )
        self.assertEqual(lock["group_s"], s_true)
        self.assertEqual(lock["matched_controls"]["status"], "matched")

        report = evaluate_stage_b(model, lock, stage_b)
        self.assertEqual(report["verdict"], "PASS", msg=f"reasons={report['failure_reasons']}, rec={report['recovery']}, rand={report['matched_random_summary']}")
        # Context stratification audit populated (same token ID, changed preceding context!)
        ctx = report["token_context_audit"]
        self.assertGreater(ctx["n_ids_with_changed_context"], 0)
        self.assertGreater(ctx["mean_same_id_diff_ctx_l2_spread"], 0.0)
        self.assertIsNotNone(ctx["seen_id_mse"])
        self.assertIsNotNone(ctx["unseen_id_mse"])
        self.assertGreater(ctx["n_stage_b_positions_unseen_id"], 0)

    def test_canary2_isotropic_random_null_zero_false_positives(self):
        cfg = MiniTransformerConfig(vocab_size=32, d_model=24, d_ff=64, n_layers=3, n_heads=2)
        false_positives = 0
        for seed in (10, 11, 12, 13, 14):
            model = init_random_transformer(cfg, seed=seed)
            stage_a = _make_dataset("A", n_seqs=50, seq_len=12, vocab_size=cfg.vocab_size, seed=seed + 100)
            stage_b = _make_dataset("B", n_seqs=50, seq_len=12, vocab_size=cfg.vocab_size, seed=seed + 200)
            lock = build_stage_a_lock(
                model,
                stage_a,
                stage_b.ids,
                target_layer=0,
                group_size=4,
                family="threshold_rank1",
                discovery_mode="coactivation",
                num_controls=4,
                l2_rel_tol=0.45,
                fire_rel_tol=0.45,
                seed=seed,
            )
            self.assertEqual(lock["matched_controls"]["status"], "matched")
            report = evaluate_stage_b(model, lock, stage_b)
            self.assertTrue(report["checks"]["replay_ok"])
            self.assertTrue(report["checks"]["pr_closure_ok"])
            if report["verdict"] == "PASS":
                false_positives += 1
        self.assertEqual(false_positives, 0)

    def test_canary3_rmsnorm_trap_distinguishes_scale_only_from_mechanism(self):
        model, stage_a, stage_b, s_trap, s_donor = _build_canary3_rmsnorm_trap(seed=123)

        # Compute Stage-A mean vector to build the scale-only impostor rule
        acts = collect_stage_a_activations(model, stage_a, target_layer=0)
        lw = model.layers[0]
        y_trap_a = acts["h"][:, s_trap] @ lw.w_down[:, s_trap].T
        mu_trap = np.mean(y_trap_a, axis=0)
        impostor_rule = {"family": "constant_mean", "mu": mu_trap}

        # Canary 3a: scale-only impostor -> MUST be REJECTED_SCALE_ONLY
        lock_imp = build_stage_a_lock(
            model,
            stage_a,
            stage_b.ids,
            target_layer=0,
            group_size=4,
            family="threshold_rank1",
            num_controls=4,
            l2_rel_tol=0.50,
            fire_rel_tol=0.50,
            forced_group_s=s_trap,
            forced_donor_s=s_donor,
            aim_params_override=impostor_rule,
            seed=1,
        )
        rep_imp = evaluate_stage_b(model, lock_imp, stage_b)
        self.assertGreater(rep_imp["target_evals"]["zero"]["rmsnorm"]["downstream_inv_rms_ratio_max"], 1.5)
        self.assertTrue(rep_imp["checks"]["scale_explosion_detected"])
        self.assertLess(rep_imp["target_evals"]["calib_mean"]["rmsnorm"]["downstream_inv_rms_ratio_max"], 1.2)
        # Deceptively high apparent recovery vs zero(S) purely from scale preservation!
        self.assertGreater(rep_imp["recovery"]["calib_mean_vs_zero_kl"], 0.5)
        self.assertGreater(rep_imp["recovery"]["vs_zero_kl"], 0.5)
        # Yet near-zero mechanism recovery beyond calib_mean (tiny difference is pos0 vs pooled mean)!
        self.assertLess(abs(rep_imp["recovery"]["vs_mean_kl"]), 0.02)
        self.assertFalse(rep_imp["checks"]["mechanism_beyond_scale"])
        self.assertEqual(rep_imp["verdict"], "REJECTED_SCALE_ONLY")
        # P/R decomposition confirms zero(S) has much larger RMSNorm scale shift than calib_mean(S)
        shift_zero = abs(rep_imp["pr_decomposition"]["zero"]["scale_shift_loss"])
        shift_mean = abs(rep_imp["pr_decomposition"]["calib_mean"]["scale_shift_loss"])
        self.assertGreater(shift_zero, shift_mean)

        # Canary 3b: true fitted mechanism on top of the SAME scale trap -> PASS
        # (pre-committing primary_metric="kl" before Stage B)
        lock_true = build_stage_a_lock(
            model,
            stage_a,
            stage_b.ids,
            target_layer=0,
            group_size=4,
            family="threshold_rank1",
            num_controls=4,
            l2_rel_tol=0.50,
            fire_rel_tol=0.50,
            primary_metric="kl",
            forced_group_s=s_trap,
            forced_donor_s=s_donor,
            seed=1,
        )
        rep_true = evaluate_stage_b(model, lock_true, stage_b)
        self.assertTrue(rep_true["checks"]["scale_explosion_detected"])
        self.assertGreater(rep_true["target_evals"]["zero"]["rmsnorm"]["downstream_inv_rms_ratio_max"], 1.5)
        self.assertLess(rep_true["target_evals"]["aim_fn"]["rmsnorm"]["downstream_inv_rms_ratio_max"], 1.2)
        self.assertTrue(rep_true["checks"]["mechanism_beyond_scale"])
        self.assertGreater(rep_true["recovery"]["vs_mean_kl"], 0.5)
        self.assertEqual(rep_true["verdict"], "PASS", msg=f"reasons={rep_true['failure_reasons']}, rec={rep_true['recovery']}, rand={rep_true['matched_random_summary']}")

    def test_canary4_opposite_sign_up_rejects_gate_only_passes_full(self):
        model, stage_a, stage_b, s_sign, u_gate = _build_canary4_opposite_sign_up(seed=211)
        acts = collect_stage_a_activations(model, stage_a, target_layer=0)
        y_s_a = acts["h"][:, s_sign] @ model.layers[0].w_down[:, s_sign].T
        gate_only_rule = fit_gate_only_threshold(acts["tokens"], acts["x_norm"], y_s_a, u_gate=u_gate)

        # Naive gate-only threshold misses opposite-sign up(x) -> MUST be REJECTED
        lock_gate = build_stage_a_lock(
            model,
            stage_a,
            stage_b.ids,
            target_layer=0,
            group_size=4,
            family="threshold_rank1",
            num_controls=4,
            l2_rel_tol=0.50,
            fire_rel_tol=0.50,
            forced_group_s=s_sign,
            forced_donor_s=[4, 5, 6, 7],
            aim_params_override=gate_only_rule,
            seed=3,
        )
        rep_gate = evaluate_stage_b(model, lock_gate, stage_b)
        self.assertNotEqual(rep_gate["verdict"], "PASS")
        self.assertFalse(rep_gate["checks"]["mechanism_beyond_scale"])
        self.assertLess(rep_gate["recovery"]["vs_mean_kl"], 0.25)

        # Full threshold_rank1 captures up(x) sign & amplitude -> PASS
        lock_full = build_stage_a_lock(
            model,
            stage_a,
            stage_b.ids,
            target_layer=0,
            group_size=4,
            family="threshold_rank1",
            num_controls=4,
            l2_rel_tol=0.50,
            fire_rel_tol=0.50,
            forced_group_s=s_sign,
            forced_donor_s=[4, 5, 6, 7],
            seed=3,
        )
        rep_full = evaluate_stage_b(model, lock_full, stage_b)
        self.assertEqual(rep_full["verdict"], "PASS", msg=f"reasons={rep_full['failure_reasons']}, rec={rep_full['recovery']}, rand={rep_full['matched_random_summary']}")
        self.assertGreater(rep_full["recovery"]["vs_mean_kl"], 0.7)

    def test_insufficient_matched_controls_small_pool_and_tight_tol(self):
        # Case A: tiny hidden width -> fewer than M*k disjoint neurons available
        cfg_tiny = MiniTransformerConfig(vocab_size=16, d_model=16, d_ff=12, n_layers=3, n_heads=2)
        model_tiny = init_random_transformer(cfg_tiny, seed=5)
        stage_a = _make_dataset("A", n_seqs=20, seq_len=8, vocab_size=16, seed=6)
        stage_b = _make_dataset("B", n_seqs=20, seq_len=8, vocab_size=16, seed=7)
        lock_tiny = build_stage_a_lock(
            model_tiny,
            stage_a,
            stage_b.ids,
            target_layer=0,
            group_size=3,
            num_controls=4,
            forced_group_s=[0, 1, 2],
            forced_donor_s=[3, 4, 5],
            seed=1,
        )
        self.assertEqual(lock_tiny["matched_controls"]["status"], "insufficient_matched_controls")
        self.assertEqual(lock_tiny["matched_controls"]["reason"], "insufficient_disjoint_neurons")
        rep_tiny = evaluate_stage_b(model_tiny, lock_tiny, stage_b)
        self.assertEqual(rep_tiny["verdict"], "insufficient_matched_controls")

        # Case B: huge outlier neuron group -> zero activity matches within tight tolerance
        cfg = MiniTransformerConfig(vocab_size=16, d_model=16, d_ff=40, n_layers=3, n_heads=2)
        model = init_random_transformer(cfg, seed=8)
        for j in (0, 1, 2, 3):
            model.layers[0].w_down[:, j] *= 50.0
        acts = collect_stage_a_activations(model, stage_a, target_layer=0)
        res = sample_matched_random_groups(
            acts,
            model.layers[0].w_down,
            [0, 1, 2, 3],
            num_controls=4,
            l2_rel_tol=0.05,
            fire_rel_tol=0.05,
            max_attempts_per_control=50,
            seed=2,
        )
        self.assertEqual(res["status"], "insufficient_matched_controls")
        self.assertIn("no_activity_match_within_tolerance", res["reason"])

    def test_stage_a_lock_prevents_leakage_and_tampering(self):
        model, stage_a, stage_b, s_true, s_donor = _build_canary1_directional(seed=42)

        # Overlapping Stage-A and Stage-B IDs must raise StageALockError
        with self.assertRaises(StageALockError):
            build_stage_a_lock(
                model,
                stage_a,
                [stage_a.ids[0], "B_fresh_1"],
                target_layer=0,
                group_size=4,
            )

        lock = build_stage_a_lock(
            model,
            stage_a,
            stage_b.ids,
            target_layer=0,
            group_size=4,
            forced_group_s=s_true,
            forced_donor_s=s_donor,
            l2_rel_tol=0.45,
            fire_rel_tol=0.45,
            seed=4,
        )
        verify_stage_a_lock(lock, model=model, stage_a=stage_a, stage_b=stage_b)

        # Tampering frozen params breaks params_sha256
        bad_params = copy.deepcopy(lock)
        bad_params["frozen_params"]["calib_mean_s"] = bad_params["frozen_params"]["calib_mean_s"] + 1e-6
        with self.assertRaises(StageALockError):
            verify_stage_a_lock(bad_params, model=model, stage_b=stage_b)

        # Tampering model weights after lock breaks model_sha256
        bad_model = copy.deepcopy(model)
        bad_model.layers[0].w_down[0, 0] += 1e-7
        with self.assertRaises(StageALockError):
            evaluate_stage_b(bad_model, lock, stage_b)

        # Swapping held-out Stage-B set after lock is rejected
        stage_b_swapped = _make_dataset("C", n_seqs=len(stage_b.ids), seq_len=12, vocab_size=32, seed=999)
        with self.assertRaises(StageALockError):
            evaluate_stage_b(model, lock, stage_b_swapped)

        # Tampering stage_a_ids to overlap stage_b_ids (even after re-hash impossible) fails
        bad_group = copy.deepcopy(lock)
        bad_group["donor_s"][0] = bad_group["group_s"][0]
        with self.assertRaises(StageALockError):
            verify_stage_a_lock(bad_group)

    def test_foreign_composite_centered_norm_matching_exact(self):
        """Regression for #24: foreign_composite must subtract trigger_mu so centered RMS matches exactly."""
        from ffn_controls import _build_norm_matched_foreign_controls, apply_rule

        # 1) Synthetic huge DC offset probe (mu=[10, 0, ...])
        rng = np.random.default_rng(7)
        n, d = 120, 12
        toks = rng.integers(0, 8, size=n, dtype=np.int64)
        x = rng.normal(size=(n, d))
        mu_big = np.zeros(d, dtype=np.float64)
        mu_big[0] = 10.0
        mu_d = np.zeros(d, dtype=np.float64)
        mu_d[0] = 15.0
        v_s = _unit(rng.normal(size=d))
        v_d = _unit(rng.normal(size=d))
        v_d = _unit(v_d - np.dot(v_d, v_s) * v_s)
        y_s = mu_big[None, :] + np.outer(rng.normal(0.0, 0.5, size=n), v_s)
        y_d = mu_d[None, :] + np.outer(rng.normal(0.0, 0.5, size=n), v_d)
        rule_s = {"family": "threshold_rank1", "u": v_s, "tau": 0.0,
                  "mu_lo": mu_big - 0.3 * v_s, "mu_hi": mu_big + 0.3 * v_s,
                  "x_hi_mean": np.zeros(d), "w_hi": 0.2 * v_s, "v_hi": v_s}
        rule_d = {"family": "threshold_rank1", "u": v_d, "tau": 0.0,
                  "mu_lo": mu_d - 0.4 * v_d, "mu_hi": mu_d + 0.4 * v_d,
                  "x_hi_mean": np.zeros(d), "w_hi": 0.25 * v_d, "v_hi": v_d}
        wt, wd = _build_norm_matched_foreign_controls(toks, x, y_s, mu_big, y_d, rule_s, rule_d)
        target_rms = wt["stage_a_target_rms"]
        for name, rule in (("wrong_trigger", wt), ("wrong_direction", wd)):
            out = apply_rule(rule, toks, x) - mu_big[None, :]
            actual_rms = float(np.sqrt(np.mean(np.sum(out ** 2, axis=1))))
            self.assertAlmostEqual(
                actual_rms / target_rms, 1.0, places=9,
                msg=f"{name} centered RMS ratio {actual_rms / target_rms}",
            )

        # 2) Real Canary 3b lock check (previously 4.27x!)
        m3, sa3, sb3, s_trap, s_don = _build_canary3_rmsnorm_trap(123)
        lk3 = build_stage_a_lock(
            m3, sa3, sb3.ids, target_layer=0, group_size=4, num_controls=4,
            l2_rel_tol=0.50, fire_rel_tol=0.50, primary_metric="kl",
            forced_group_s=s_trap, forced_donor_s=s_don, seed=1,
        )
        acts3 = collect_stage_a_activations(m3, sa3, 0)
        mu_s3 = lk3["frozen_params"]["calib_mean_s"]
        for key in ("foreign_wrong_trigger", "foreign_wrong_direction"):
            rule = lk3["frozen_params"][key]
            out = apply_rule(rule, acts3["tokens"], acts3["x_norm"]) - mu_s3[None, :]
            actual_rms = float(np.sqrt(np.mean(np.sum(out ** 2, axis=1))))
            tgt = rule["stage_a_target_rms"]
            self.assertAlmostEqual(actual_rms / tgt, 1.0, places=9, msg=f"Canary 3b {key}")

    def test_primary_metric_nll_and_random_fits_lock_validation(self):
        """Regression for #24: primary_metric='nll' honors NLL-only gates and lock verifies random_fits."""
        model, stage_a, stage_b, s_true, s_donor = _build_canary1_directional(seed=42)
        lock_nll = build_stage_a_lock(
            model, stage_a, stage_b.ids, target_layer=0, group_size=4,
            family="threshold_rank1", discovery_mode="rank1_write",
            num_controls=4, l2_rel_tol=0.40, fire_rel_tol=0.40,
            primary_metric="nll", seed=7,
        )
        rep = evaluate_stage_b(model, lock_nll, stage_b)
        self.assertEqual(rep["metadata"]["primary_metric"], "nll")
        for r in rep["failure_reasons"]:
            self.assertNotIn("_kl", r)

        # Canary 3a with primary_metric="nll": still REJECTED_SCALE_ONLY strictly via NLL gates
        m3, sa3, sb3, s_trap, s_don = _build_canary3_rmsnorm_trap(123)
        acts3 = collect_stage_a_activations(m3, sa3, 0)
        mu_trap = np.mean(acts3["h"][:, s_trap] @ m3.layers[0].w_down[:, s_trap].T, axis=0)
        lock_imp_nll = build_stage_a_lock(
            m3, sa3, sb3.ids, target_layer=0, group_size=4,
            num_controls=4, l2_rel_tol=0.50, fire_rel_tol=0.50,
            primary_metric="nll", forced_group_s=s_trap, forced_donor_s=s_don,
            aim_params_override={"family": "constant_mean", "mu": mu_trap}, seed=1,
        )
        rep_imp_nll = evaluate_stage_b(m3, lock_imp_nll, sb3)
        self.assertEqual(rep_imp_nll["verdict"], "REJECTED_SCALE_ONLY")
        for r in rep_imp_nll["failure_reasons"]:
            self.assertNotIn("_kl", r)

        # Verify random_fits count/neurons consistency check inside verify_stage_a_lock
        from ffn_controls import canonical_sha256
        bad_rf = copy.deepcopy(lock_nll)
        bad_rf["frozen_params"]["random_fits"].pop()
        bad_rf["params_sha256"] = canonical_sha256(bad_rf["frozen_params"])
        body = {k: v for k, v in bad_rf.items() if k != "plan_sha256"}
        bad_rf["plan_sha256"] = canonical_sha256(body)
        with self.assertRaises(StageALockError):
            verify_stage_a_lock(bad_rf)

    def test_claude_aim_controls_pos0_foreign_pair_and_blind_schema(self):
        from ffn_controls import ENGINE_IO_SCHEMA, PROTOCOL_THRESHOLDS_80, run_blind_suite_case

        model, stage_a, stage_b, s_true, s_donor = _build_canary1_directional(seed=42)
        self.assertEqual(ENGINE_IO_SCHEMA["version"], "punkt6-ffn-io-1.2")
        self.assertIn("foreign_wrong_trigger", ENGINE_IO_SCHEMA["controls"])
        self.assertIn("foreign_wrong_direction", ENGINE_IO_SCHEMA["controls"])

        # Build pure dict payloads matching ENGINE_IO_SCHEMA (zero class imports needed)
        model_dict = {
            "config": dict(
                vocab_size=model.config.vocab_size,
                d_model=model.config.d_model,
                d_ff=model.config.d_ff,
                n_layers=model.config.n_layers,
                n_heads=model.config.n_heads,
                rms_eps=model.config.rms_eps,
            ),
            "embed": model.embed,
            "final_gamma": model.final_gamma,
            "lm_head": model.lm_head,
            "layers": [
                {
                    "gamma_attn": lw.gamma_attn, "w_q": lw.w_q, "w_k": lw.w_k,
                    "w_v": lw.w_v, "w_o": lw.w_o, "gamma_mlp": lw.gamma_mlp,
                    "w_gate": lw.w_gate, "w_up": lw.w_up, "w_down": lw.w_down,
                }
                for lw in model.layers
            ],
        }
        # Blind mode MUST reject thresholds=None
        with self.assertRaises(ValueError):
            run_blind_suite_case(
                model_dict,
                {"ids": stage_a.ids, "tokens": stage_a.tokens},
                {"ids": stage_b.ids, "tokens": stage_b.tokens},
                lock_kwargs=dict(
                    target_layer=0, group_size=4, family="threshold_rank1",
                    discovery_mode="rank1_write", num_controls=4,
                    l2_rel_tol=0.40, fire_rel_tol=0.40, seed=7,
                ),
                thresholds=None,
            )

        lock, rep = run_blind_suite_case(
            model_dict,
            {"ids": stage_a.ids, "tokens": stage_a.tokens},
            {"ids": stage_b.ids, "tokens": stage_b.tokens},
            lock_kwargs=dict(
                target_layer=0, group_size=4, family="threshold_rank1",
                discovery_mode="rank1_write", num_controls=4,
                l2_rel_tol=0.40, fire_rel_tol=0.40, separate_pos0_calib=True,
                primary_metric="kl", seed=7,
            ),
            thresholds=PROTOCOL_THRESHOLDS_80,
        )
        self.assertEqual(lock["thresholds"]["min_recovery_vs_mean_kl"], 0.80)
        self.assertEqual(lock["thresholds"]["min_recovery_vs_mean_nll"], 0.80)
        self.assertTrue(lock["separate_pos0_calib"])
        self.assertTrue(lock["random_fit_same_budget"])
        self.assertIn("calib_mean_s_pos0", lock["frozen_params"])
        self.assertIn("foreign_wrong_trigger", rep["target_evals"])
        self.assertIn("foreign_wrong_direction", rep["target_evals"])
        self.assertTrue(rep["checks"]["beats_foreign_wrong_trigger"])
        self.assertTrue(rep["checks"]["beats_foreign_wrong_direction"])
        self.assertEqual(rep["verdict"], "PASS")

    def test_locked_thresholds_and_content_dedup_across_splits(self):
        """Regression for #30: thresholds are SHA-locked and duplicate token rows are blocked."""
        from ffn_controls import PROTOCOL_THRESHOLDS_80

        model, stage_a, stage_b, s_true, s_donor = _build_canary1_directional(seed=42)
        lock = build_stage_a_lock(
            model, stage_a, stage_b.ids,
            target_layer=0, group_size=4, family="threshold_rank1",
            discovery_mode="rank1_write", num_controls=4,
            l2_rel_tol=0.40, fire_rel_tol=0.40,
            thresholds=PROTOCOL_THRESHOLDS_80, seed=7,
        )
        # 1) Caller passing different thresholds at Stage B must raise StageALockError
        with self.assertRaises(StageALockError):
            evaluate_stage_b(
                model, lock, stage_b,
                thresholds=FalsificationThresholds(min_recovery_vs_mean_kl=0.10, min_recovery_vs_mean_nll=0.10),
            )
        # 2) Mutating lock['thresholds'] breaks plan_sha256
        bad_th_lock = copy.deepcopy(lock)
        bad_th_lock["thresholds"]["min_recovery_vs_mean_kl"] = 0.10
        with self.assertRaises(StageALockError):
            verify_stage_a_lock(bad_th_lock, model=model, stage_b=stage_b)

        # 3) Duplicate token row within a single dataset raises ValueError
        dup_tokens = stage_a.tokens.copy()
        dup_tokens[1] = dup_tokens[0]
        with self.assertRaises(ValueError):
            TokenDataset(ids=list(stage_a.ids), tokens=dup_tokens)

        # 4) Identical token row across Stage A ("a_0") and Stage B ("b_0") under distinct IDs
        # must raise StageALockError at verify_stage_a_lock / evaluate_stage_b!
        stage_b_leak_tokens = stage_b.tokens.copy()
        stage_b_leak_tokens[0] = stage_a.tokens[0].copy()
        stage_a_named = TokenDataset(ids=[f"a_{i}" for i in range(len(stage_a.ids))], tokens=stage_a.tokens.copy())
        stage_b_named = TokenDataset(ids=[f"b_{i}" for i in range(len(stage_b.ids))], tokens=stage_b_leak_tokens)
        lock_leak = build_stage_a_lock(
            model, stage_a_named, stage_b_named.ids,
            target_layer=0, group_size=4, forced_group_s=s_true, forced_donor_s=s_donor,
            l2_rel_tol=0.45, fire_rel_tol=0.45, num_controls=4, seed=4,
        )
        with self.assertRaises(StageALockError):
            verify_stage_a_lock(lock_leak, model=model, stage_b=stage_b_named)
        with self.assertRaises(StageALockError):
            evaluate_stage_b(model, lock_leak, stage_b_named)

        # 5) All 4 positive canaries pass under PROTOCOL_THRESHOLDS_80 explicitly
        for builder, kw in (
            (lambda: _build_canary1_directional(42)[:3], dict(discovery_mode="rank1_write", family="threshold_rank1", l2_rel_tol=0.40, fire_rel_tol=0.40, seed=7, primary_metric="kl")),
            (lambda: _build_canary1b_token_lexical(77)[:3], dict(discovery_mode="token_triggered", family="token_lookup", l2_rel_tol=0.45, fire_rel_tol=0.45, max_lookup_entries=4, seed=9, primary_metric="both")),
            (lambda: _build_canary3_rmsnorm_trap(123)[:3], dict(family="threshold_rank1", l2_rel_tol=0.50, fire_rel_tol=0.50, forced_group_s=[0, 1, 2, 3], forced_donor_s=[24, 25, 26, 27], seed=1, primary_metric="kl")),
            (lambda: _build_canary4_opposite_sign_up(211)[:3], dict(family="threshold_rank1", l2_rel_tol=0.50, fire_rel_tol=0.50, forced_group_s=[0, 1, 2, 3], forced_donor_s=[4, 5, 6, 7], seed=3, primary_metric="both")),
        ):
            m, sa, sb = builder()
            lk = build_stage_a_lock(m, sa, sb.ids, target_layer=0, group_size=4, num_controls=4, thresholds=PROTOCOL_THRESHOLDS_80, **kw)
            rp = evaluate_stage_b(m, lk, sb, thresholds=PROTOCOL_THRESHOLDS_80)
            self.assertEqual(rp["verdict"], "PASS", msg=f"kw={kw}, reasons={rp['failure_reasons']}, rec={rp['recovery']}")

    def test_rev3161_regressions(self):
        """Regression tests: collinear donor, uniform R_m max, seq[:-1] dedup, out_of_table vs OOV, SOP flag."""
        from ffn_controls import (
            _build_norm_matched_foreign_controls,
            assert_sop_thresholds,
            context_sha256,
            run_blind_suite_case,
        )

        # 1) Collinear donor v_d = v_s = e1: read axis stays e1, write dir orthogonalized
        rng = np.random.default_rng(101)
        n, d = 100, 8
        toks = rng.integers(0, 6, size=n, dtype=np.int64)
        x = rng.normal(size=(n, d))
        e1 = np.zeros(d, dtype=np.float64)
        e1[0] = 1.0
        sig_s = rng.normal(0.0, 1.0, size=n)
        sig_d = np.where(x[:, 1] > 0, 1.0, -1.0)
        y_s = np.outer(sig_s, e1)
        y_d = np.outer(sig_d, e1)
        rule_s = {"family": "threshold_rank1", "u": e1, "tau": 0.0,
                  "mu_lo": -0.5 * e1, "mu_hi": 0.5 * e1,
                  "x_hi_mean": np.zeros(d), "w_hi": 0.2 * e1, "v_hi": e1}
        rule_d = {"family": "threshold_rank1", "u": np.eye(d)[1], "tau": 0.0,
                  "mu_lo": -e1, "mu_hi": e1,
                  "x_hi_mean": np.zeros(d), "w_hi": np.zeros(d), "v_hi": e1}
        wt, wd = _build_norm_matched_foreign_controls(toks, x, y_s, np.mean(y_s, axis=0), y_d, rule_s, rule_d)
        self.assertTrue(wt["donor_read_write_orthogonalized"])
        self.assertAlmostEqual(abs(float(np.dot(wt["trigger_proj"], e1))), 1.0, places=12)
        self.assertLess(abs(float(np.dot(wd["out_dir"], e1))), 1e-12)
        self.assertAlmostEqual(wt["read_write_cos"], 0.0, places=12)
        self.assertFalse(wt["degraded_to_mean"])
        self.assertFalse(wd["degraded_to_mean"])
        self.assertIn("stage_a_f_s_rms", wt)

        # Constant zero-variance donor explicitly flagged degraded_to_mean=True
        rule_const = {"family": "constant_mean", "mu": np.zeros(d, dtype=np.float64)}
        wt_deg, _ = _build_norm_matched_foreign_controls(
            toks, x, y_s, np.mean(y_s, axis=0), np.zeros((n, d)), rule_s, rule_const
        )
        self.assertTrue(wt_deg["degraded_to_mean"])
        self.assertEqual(wt_deg["scale_factor"], 0.0)

        # 2) Context deduplication (seq[:-1]): [7,8,9] vs [7,8,10] share identical KL context!
        row_a = np.array([7, 8, 9], dtype=np.int64)
        row_b = np.array([7, 8, 10], dtype=np.int64)
        self.assertEqual(context_sha256(row_a), context_sha256(row_b))
        with self.assertRaises(ValueError):
            TokenDataset(ids=["x0", "x1"], tokens=np.stack([row_a, row_b], axis=0))

        model, stage_a, stage_b, s_true, s_donor = _build_canary1_directional(seed=42)
        sa_ctx = stage_a.tokens.copy()
        sa_ctx[0, :-1] = stage_b.tokens[0, :-1]
        sa_ctx[0, -1] = (stage_b.tokens[0, -1] + 1) % model.config.vocab_size
        self.assertFalse(np.array_equal(sa_ctx[0], stage_b.tokens[0]))
        ds_a_ctx = TokenDataset(ids=list(stage_a.ids), tokens=sa_ctx)
        lk_ctx = build_stage_a_lock(
            model, ds_a_ctx, stage_b.ids, target_layer=0, group_size=4,
            forced_group_s=s_true, forced_donor_s=s_donor,
            l2_rel_tol=0.45, fire_rel_tol=0.45, num_controls=4, seed=4,
        )
        with self.assertRaises(StageALockError):
            verify_stage_a_lock(lk_ctx, model=model, stage_b=stage_b)

        # 3) Separate out_of_table vs unseen_in_stage_a in Canary 1b token_context_audit
        m1b, sa1b, sb1b, _ = _build_canary1b_token_lexical(77)
        lk1b = build_stage_a_lock(
            m1b, sa1b, sb1b.ids, target_layer=0, group_size=4,
            family="token_lookup", discovery_mode="token_triggered",
            num_controls=4, l2_rel_tol=0.45, fire_rel_tol=0.45,
            max_lookup_entries=4, seed=9,
        )
        rp1b = evaluate_stage_b(m1b, lk1b, sb1b)
        ctx = rp1b["token_context_audit"]
        self.assertGreater(ctx["n_stage_b_positions_out_of_table_but_seen_in_stage_a"], 0)
        self.assertGreater(ctx["n_stage_b_positions_unseen_in_stage_a"], 0)
        self.assertGreater(ctx["n_stage_b_positions_out_of_table"], ctx["n_stage_b_positions_unseen_in_stage_a"])
        self.assertIsNotNone(ctx["in_table_mse"])
        self.assertIsNotNone(ctx["out_of_table_mse"])
        self.assertIsNotNone(ctx["unseen_in_stage_a_mse"])
        self.assertNotIn(23, lk1b["stage_a_unique_token_ids"])

        # 4) Non-negative per-token NLL fidelity recovery eliminates signed cancellation >100% bugs:
        # Canary 1a now passes cleanly under default primary_metric="both" with 4/4 valid controls and rec <= 1.0!
        lk_both = build_stage_a_lock(
            model, stage_a, stage_b.ids, target_layer=0, group_size=4,
            family="threshold_rank1", discovery_mode="rank1_write",
            num_controls=4, l2_rel_tol=0.40, fire_rel_tol=0.40,
            primary_metric="both", seed=7,
        )
        rp_both = evaluate_stage_b(model, lk_both, stage_b)
        self.assertEqual(rp_both["verdict"], "PASS", msg=rp_both["failure_reasons"])
        self.assertEqual(rp_both["matched_random_summary"]["n_valid_controls_nll"], 4)
        self.assertLessEqual(rp_both["recovery"]["vs_mean_nll"], 1.0)
        self.assertGreater(
            rp_both["recovery"]["vs_mean_nll"],
            rp_both["matched_random_summary"]["max_recovery_vs_mean_nll"],
        )

        # 5) SOP protocol check enforces ALL SOP threshold fields
        for bad_th in (
            FalsificationThresholds(min_recovery_vs_mean_kl=0.30, min_recovery_vs_mean_nll=0.80),
            FalsificationThresholds(min_recovery_vs_mean_kl=0.80, min_recovery_vs_mean_nll=0.80, min_recovery_vs_zero_kl=0.10),
            FalsificationThresholds(min_recovery_vs_mean_kl=0.80, min_recovery_vs_mean_nll=0.80, require_controls_matched=False),
            FalsificationThresholds(min_recovery_vs_mean_kl=0.80, min_recovery_vs_mean_nll=0.80, min_random_recovery_margin=0.0),
            FalsificationThresholds(min_recovery_vs_mean_kl=0.80, min_recovery_vs_mean_nll=0.80, replay_tol=1e-3),
            FalsificationThresholds(min_recovery_vs_mean_kl=0.80, min_recovery_vs_mean_nll=0.80, min_mean_deficit_kl=0.0),
        ):
            with self.assertRaises(ValueError, msg=repr(bad_th)):
                assert_sop_thresholds(bad_th)
        assert_sop_thresholds(FalsificationThresholds(min_recovery_vs_mean_kl=0.80, min_recovery_vs_mean_nll=0.80))
        model_dict = {
            "config": dict(
                vocab_size=model.config.vocab_size, d_model=model.config.d_model,
                d_ff=model.config.d_ff, n_layers=model.config.n_layers,
                n_heads=model.config.n_heads, rms_eps=model.config.rms_eps,
            ),
            "embed": model.embed, "final_gamma": model.final_gamma, "lm_head": model.lm_head,
            "layers": [
                {"gamma_attn": lw.gamma_attn, "w_q": lw.w_q, "w_k": lw.w_k,
                 "w_v": lw.w_v, "w_o": lw.w_o, "gamma_mlp": lw.gamma_mlp,
                 "w_gate": lw.w_gate, "w_up": lw.w_up, "w_down": lw.w_down}
                for lw in model.layers
            ],
        }
        with self.assertRaises(ValueError):
            run_blind_suite_case(
                model_dict, {"ids": stage_a.ids, "tokens": stage_a.tokens},
                {"ids": stage_b.ids, "tokens": stage_b.tokens},
                thresholds=FalsificationThresholds(min_recovery_vs_mean_kl=0.30, min_recovery_vs_mean_nll=0.30),
                enforce_sop_protocol=True,
            )

    def test_insufficient_signal_when_calib_mean_causes_no_damage(self):
        cfg = MiniTransformerConfig(vocab_size=16, d_model=16, d_ff=48, n_layers=3, n_heads=2)
        model = init_random_transformer(cfg, seed=31)
        # Zero out group S=[0,1,2,3] write vectors so calib_mean(S) causes ~0 damage
        # (give tiny nonzero norm so discovery/matching math stays well-defined)
        model.layers[0].w_down[:, :4] *= 1e-6
        model.layers[0].w_down[:, 4:] *= 1e-6
        stage_a = _make_dataset("A", n_seqs=24, seq_len=8, vocab_size=16, seed=32)
        stage_b = _make_dataset("B", n_seqs=24, seq_len=8, vocab_size=16, seed=33)
        lock = build_stage_a_lock(
            model, stage_a, stage_b.ids,
            target_layer=0, group_size=4, forced_group_s=[0, 1, 2, 3],
            forced_donor_s=[4, 5, 6, 7], l2_rel_tol=0.60, fire_rel_tol=0.60,
            num_controls=4, seed=1,
        )
        rep = evaluate_stage_b(model, lock, stage_b)
        self.assertEqual(rep["verdict"], "insufficient_signal")
        self.assertEqual(rep["metadata"]["verdict_pl"], "nierozstrzygnięte")
        self.assertFalse(rep["checks"]["measurable_deficit_beyond_mean"])

    def test_causal_prefix_leak_override_provenance_and_unseen_gate(self):
        from ffn_controls import PROTOCOL_THRESHOLDS_80

        model, stage_a, stage_b, s_true, s_donor = _build_canary1_directional(seed=42)

        # 1) Shared 5-token causal prefix between Stage A and Stage B with different endings -> StageALockError
        sb_pref = stage_b.tokens.copy()
        sb_pref[0, :5] = stage_a.tokens[0, :5]
        sb_pref[0, 5:] = (stage_a.tokens[0, 5:] + 3) % model.config.vocab_size
        ds_b_pref = TokenDataset(ids=list(stage_b.ids), tokens=sb_pref)
        lk_pref = build_stage_a_lock(
            model, stage_a, ds_b_pref.ids, target_layer=0, group_size=4,
            forced_group_s=s_true, forced_donor_s=s_donor,
            l2_rel_tol=0.45, fire_rel_tol=0.45, num_controls=4, seed=4,
        )
        with self.assertRaises(StageALockError):
            verify_stage_a_lock(lk_pref, model=model, stage_b=ds_b_pref)

        # 2) Override rule provenance: passing a fitted rule via aim_params_override -> PASS_OVERRIDE (not PASS)
        lk_fit = build_stage_a_lock(
            model, stage_a, stage_b.ids, target_layer=0, group_size=4,
            family="threshold_rank1", discovery_mode="rank1_write",
            num_controls=4, l2_rel_tol=0.40, fire_rel_tol=0.40, primary_metric="both", seed=7,
        )
        lk_ovr = build_stage_a_lock(
            model, stage_a, stage_b.ids, target_layer=0, group_size=4,
            family="threshold_rank1", discovery_mode="rank1_write",
            num_controls=4, l2_rel_tol=0.40, fire_rel_tol=0.40, primary_metric="both",
            aim_params_override=lk_fit["frozen_params"]["aim_params_s"], seed=7,
        )
        self.assertEqual(lk_ovr["aim_params_source"], "override")
        self.assertFalse(lk_ovr["random_fit_same_budget"])
        rp_ovr = evaluate_stage_b(model, lk_ovr, stage_b)
        self.assertEqual(rp_ovr["verdict"], "PASS_OVERRIDE")
        self.assertEqual(rp_ovr["metadata"]["aim_params_source"], "override")

        # 3) Explicit unseen_id generalization gate catches huge unseen-vs-seen MSE ratio
        m1b, sa1b, sb1b, _ = _build_canary1b_token_lexical(77)
        th_unseen = FalsificationThresholds(
            min_recovery_vs_mean_kl=0.80,
            min_recovery_vs_mean_nll=0.80,
            max_unseen_to_seen_mse_ratio=0.001,  # impossible tightness -> must trigger gate!
        )
        lk_un = build_stage_a_lock(
            m1b, sa1b, sb1b.ids, target_layer=0, group_size=4,
            family="token_lookup", discovery_mode="token_triggered",
            num_controls=4, l2_rel_tol=0.45, fire_rel_tol=0.45,
            max_lookup_entries=4, thresholds=th_unseen, seed=9,
        )
        rp_un = evaluate_stage_b(m1b, lk_un, sb1b, thresholds=th_unseen)
        self.assertIn("poor_unseen_id_generalization", rp_un["failure_reasons"])
        self.assertFalse(rp_un["checks"]["unseen_id_generalization_ok"])
        self.assertNotEqual(rp_un["verdict"], "PASS")

        # 4) Requiring all M random controls valid: if min_valid_random_controls > valid count -> insufficient_signal
        th_strict_m = FalsificationThresholds(
            min_recovery_vs_mean_kl=0.80,
            min_recovery_vs_mean_nll=0.80,
            min_valid_random_controls=5,  # > num_controls=4 -> must return insufficient_signal!
        )
        lk_sm = build_stage_a_lock(
            model, stage_a, stage_b.ids, target_layer=0, group_size=4,
            family="threshold_rank1", discovery_mode="rank1_write",
            num_controls=4, l2_rel_tol=0.40, fire_rel_tol=0.40,
            thresholds=th_strict_m, seed=7,
        )
        rp_sm = evaluate_stage_b(model, lk_sm, stage_b, thresholds=th_strict_m)
        self.assertEqual(rp_sm["verdict"], "insufficient_signal")
        self.assertIn("insufficient_valid_random_controls", rp_sm["failure_reasons"])

    def test_sop_pool_unseen_ratio_division_free_and_index_bounds_regressions(self):
        import copy
        import math
        from dataclasses import replace
        from ffn_controls import (
            PROTOCOL_THRESHOLDS_80,
            assert_sop_thresholds,
            canonical_sha256,
            collect_stage_a_activations,
            run_blind_suite_case,
        )

        # 1) Division-free unseen/seen ratio gate: seen_mse ~= 1e-14, unseen_mse ~= 1.0, limit = 2.0
        #    MUST fail (NOT silently pass because seen_mse <= 1e-12!).
        cfg = MiniTransformerConfig(vocab_size=24, d_model=16, d_ff=48, n_layers=2, n_heads=2)
        m_lex = init_random_transformer(cfg, seed=91)
        # Zero L0 attention so L0.MLP input depends purely on token_id (zero context noise)
        m_lex.layers[0].w_q[:] = 0.0
        m_lex.layers[0].w_k[:] = 0.0
        m_lex.layers[0].w_v[:] = 0.0
        m_lex.layers[0].w_o[:] = 0.0
        # Amplify S=[0,1,2,3] write vectors so unseen tokens have ~1.0 MSE vs zero default
        m_lex.layers[0].w_down[:, :4] *= 3.0

        rng = np.random.default_rng(92)
        # Stage A: only tokens 0..11 (20 unique sequences of length 8)
        toks_a = rng.integers(0, 12, size=(20, 8), dtype=np.int64)
        # Ensure all 0..11 appear in Stage A
        toks_a[0, :8] = np.arange(0, 8, dtype=np.int64)
        toks_a[1, :4] = np.arange(8, 12, dtype=np.int64)
        sa_lex = TokenDataset(ids=[f"A_{i:02d}" for i in range(20)], tokens=toks_a)

        # Stage B: mix of seen tokens (0..11) and unseen tokens (12..23), disjoint from Stage A
        toks_b = rng.integers(0, 24, size=(16, 8), dtype=np.int64)
        toks_b[:, 0] = rng.integers(12, 24, size=16, dtype=np.int64)  # guarantees unseen tokens & disjoint prefixes
        toks_b[:, 1] = rng.integers(0, 12, size=16, dtype=np.int64)   # guarantees seen tokens
        sb_lex = TokenDataset(ids=[f"B_{i:02d}" for i in range(16)], tokens=toks_b)

        acts_a = collect_stage_a_activations(m_lex, sa_lex, target_layer=0)
        y_s_a = acts_a["h"][:, :4] @ m_lex.layers[0].w_down[:, :4].T
        seen_toks = list(range(12))
        table_vecs = np.zeros((12, cfg.d_model), dtype=np.float64)
        for ti, tok in enumerate(seen_toks):
            vec = np.mean(y_s_a[acts_a["tokens"] == tok], axis=0)
            # Perturb by 1e-7 * sqrt(d_model) on coord 0 -> exact seen_mse == 1e-14!
            vec[0] += 1e-7 * math.sqrt(cfg.d_model)
            table_vecs[ti] = vec
        lookup_override = {
            "family": "token_lookup",
            "vocab_size": cfg.vocab_size,
            "table_tokens": seen_toks,
            "table_vecs": table_vecs,
            "default_vec": np.zeros(cfg.d_model, dtype=np.float64),
            "stage_a_mse": 1e-14,
        }
        th_ratio2 = replace(PROTOCOL_THRESHOLDS_80, max_unseen_to_seen_mse_ratio=2.0)
        lk_lex = build_stage_a_lock(
            m_lex, sa_lex, sb_lex.ids,
            target_layer=0, group_size=4, family="token_lookup",
            forced_group_s=[0, 1, 2, 3], forced_donor_s=[4, 5, 6, 7],
            num_controls=4, l2_rel_tol=5.0, fire_rel_tol=5.0,
            thresholds=th_ratio2, aim_params_override=lookup_override, seed=3,
        )
        rep_lex = evaluate_stage_b(m_lex, lk_lex, sb_lex, thresholds=th_ratio2)
        seen_mse = rep_lex["token_context_audit"]["seen_in_stage_a_mse"]
        unseen_mse = rep_lex["token_context_audit"]["unseen_in_stage_a_mse"]
        self.assertIsNotNone(seen_mse)
        self.assertIsNotNone(unseen_mse)
        self.assertLess(seen_mse, 1e-12)
        self.assertGreater(unseen_mse, 0.05)
        self.assertFalse(rep_lex["checks"]["unseen_id_generalization_ok"])
        self.assertEqual(rep_lex["checks"]["unseen_gate_status"], "failed_ratio_limit")
        self.assertEqual(rep_lex["token_context_audit"]["unseen_gate_status"], "failed_ratio_limit")
        self.assertIn("poor_unseen_id_generalization", rep_lex["failure_reasons"])
        self.assertEqual(rep_lex["verdict"], "REJECTED")

        # 2) Missing unseen tokens in Stage B when max_unseen_to_seen_mse_ratio is active
        #    MUST report missing data explicitly and return insufficient_signal (NOT PASS!).
        model, stage_a, stage_b, s_true, s_donor = _build_canary1_directional(seed=42)
        lk_miss_unseen = build_stage_a_lock(
            model, stage_a, stage_b.ids,
            target_layer=0, group_size=4, family="threshold_rank1",
            discovery_mode="rank1_write", num_controls=4,
            l2_rel_tol=0.40, fire_rel_tol=0.40, primary_metric="both",
            thresholds=th_ratio2, seed=7,
        )
        rep_miss_unseen = evaluate_stage_b(model, lk_miss_unseen, stage_b, thresholds=th_ratio2)
        self.assertEqual(rep_miss_unseen["token_context_audit"]["n_stage_b_positions_unseen_in_stage_a"], 0)
        self.assertEqual(rep_miss_unseen["checks"]["unseen_gate_status"], "missing_seen_or_unseen_data")
        self.assertFalse(rep_miss_unseen["checks"]["unseen_id_generalization_ok"])
        self.assertIn("missing_unseen_or_seen_data_for_ratio_gate", rep_miss_unseen["failure_reasons"])
        self.assertEqual(rep_miss_unseen["verdict"], "insufficient_signal")

        # 3) assert_sop_thresholds MUST reject weakening min_valid_random_controls=1
        th_weak_pool = replace(PROTOCOL_THRESHOLDS_80, min_valid_random_controls=1)
        with self.assertRaises(ValueError):
            assert_sop_thresholds(th_weak_pool)
        with self.assertRaises(ValueError):
            assert_sop_thresholds(th_weak_pool, expected_num_controls=4)
        # Full pool (None or >= expected_num_controls) is accepted
        assert_sop_thresholds(PROTOCOL_THRESHOLDS_80)
        assert_sop_thresholds(replace(PROTOCOL_THRESHOLDS_80, min_valid_random_controls=4), expected_num_controls=4)

        model_dict = {
            "config": dict(
                vocab_size=model.config.vocab_size, d_model=model.config.d_model,
                d_ff=model.config.d_ff, n_layers=model.config.n_layers,
                n_heads=model.config.n_heads, rms_eps=model.config.rms_eps,
            ),
            "embed": model.embed, "final_gamma": model.final_gamma, "lm_head": model.lm_head,
            "layers": [
                {"gamma_attn": lw.gamma_attn, "w_q": lw.w_q, "w_k": lw.w_k,
                 "w_v": lw.w_v, "w_o": lw.w_o, "gamma_mlp": lw.gamma_mlp,
                 "w_gate": lw.w_gate, "w_up": lw.w_up, "w_down": lw.w_down}
                for lw in model.layers
            ],
        }
        with self.assertRaises(ValueError):
            run_blind_suite_case(
                model_dict,
                {"ids": stage_a.ids, "tokens": stage_a.tokens},
                {"ids": stage_b.ids, "tokens": stage_b.tokens},
                lock_kwargs={"num_controls": 4},
                thresholds=th_weak_pool,
                enforce_sop_protocol=True,
            )

        # 4) Out-of-range / negative wraparound neuron indices (-1 aliasing H-1, >= H, bool)
        #    MUST be rejected BEFORE disjointness checks in both build_stage_a_lock and verify_stage_a_lock.
        H = model.config.d_ff
        for bad_donor in ([-1, 5, 6, 7], [H, 5, 6, 7], [True, 5, 6, 7]):
            with self.assertRaises(ValueError, msg=repr(bad_donor)):
                build_stage_a_lock(
                    model, stage_a, stage_b.ids,
                    target_layer=0, group_size=4,
                    forced_group_s=[H - 1, 0, 1, 2],
                    forced_donor_s=bad_donor,
                    num_controls=4, l2_rel_tol=0.60, fire_rel_tol=0.60, seed=1,
                )
        with self.assertRaises(ValueError):
            build_stage_a_lock(
                model, stage_a, stage_b.ids,
                target_layer=0, group_size=4,
                forced_group_s=[True, 1, 2, 3],
                num_controls=4, l2_rel_tol=0.60, fire_rel_tol=0.60, seed=1,
            )

        # Tampered lock with negative / >= H donor_s (even with recomputed SHA-256) -> StageALockError
        base_lock = build_stage_a_lock(
            model, stage_a, stage_b.ids,
            target_layer=0, group_size=4,
            forced_group_s=s_true, forced_donor_s=s_donor,
            num_controls=4, l2_rel_tol=0.45, fire_rel_tol=0.45, seed=4,
        )
        for bad_donor in ([-1, s_donor[1], s_donor[2], s_donor[3]], [H, s_donor[1], s_donor[2], s_donor[3]]):
            tamp = copy.deepcopy(base_lock)
            tamp["donor_s"] = bad_donor
            body = {k: v for k, v in tamp.items() if k != "plan_sha256"}
            tamp["plan_sha256"] = canonical_sha256(body)
            with self.assertRaises(StageALockError, msg=repr(bad_donor)):
                verify_stage_a_lock(tamp, model=model)
            if bad_donor[0] < 0:
                with self.assertRaises(StageALockError):
                    verify_stage_a_lock(tamp)

    def test_token_domain_bounds_and_lock_enum_schema_regressions(self):
        from dataclasses import asdict, replace
        from ffn_controls import (
            PROTOCOL_THRESHOLDS_80,
            canonical_sha256,
            forward_sequence,
            run_blind_suite_case,
        )

        # 1) Token-ID domain guard: negative wraparound (-vocab_size), out-of-range (>= vocab_size),
        #    bool, and float token IDs MUST be rejected BEFORE casting, hashing, embedding, or scoring.
        model, stage_a, stage_b, *_ = _build_canary1_directional(seed=42)
        v_sz = model.config.vocab_size
        th = replace(PROTOCOL_THRESHOLDS_80, max_unseen_to_seen_mse_ratio=2.0)
        kw = dict(
            target_layer=0, group_size=4, family="threshold_rank1",
            discovery_mode="rank1_write", num_controls=4,
            l2_rel_tol=0.40, fire_rel_tol=0.40, primary_metric="both", seed=7,
        )

        # Shifted copy of first 6 rows of Stage A by -vocab_size (same NumPy embed vectors!)
        tok_neg = stage_a.tokens[:6].copy()
        tok_neg[:, 0] -= v_sz
        self.assertTrue(np.array_equal(model.embed[stage_a.tokens[:6]], model.embed[tok_neg]))
        with self.assertRaises(ValueError):
            TokenDataset(ids=list(stage_b.ids[:6]), tokens=tok_neg)
        with self.assertRaises(ValueError):
            run_blind_suite_case(
                asdict(model), asdict(stage_a), {"ids": list(stage_b.ids[:6]), "tokens": tok_neg},
                lock_kwargs=kw, thresholds=th, enforce_sop_protocol=True,
            )

        # Positive out-of-range (>= vocab_size), bool, and float tokens
        tok_hi = stage_b.tokens[:6].copy()
        tok_hi[0, 0] = v_sz
        tok_bool = np.zeros((6, stage_b.tokens.shape[1]), dtype=bool)
        tok_float = stage_b.tokens[:6].astype(np.float64)
        for bad_tok in (tok_bool, tok_float):
            with self.assertRaises(ValueError):
                TokenDataset(ids=list(stage_b.ids[:6]), tokens=bad_tok)
            with self.assertRaises(ValueError):
                run_blind_suite_case(
                    asdict(model), asdict(stage_a), {"ids": list(stage_b.ids[:6]), "tokens": bad_tok},
                    lock_kwargs=kw, thresholds=th, enforce_sop_protocol=True,
                )
        with self.assertRaises(ValueError):
            run_blind_suite_case(
                asdict(model), asdict(stage_a), {"ids": list(stage_b.ids[:6]), "tokens": tok_hi},
                lock_kwargs=kw, thresholds=th, enforce_sop_protocol=True,
            )
        # Standalone stages: build_stage_a_lock, verify_stage_a_lock, evaluate_stage_b, forward_sequence
        ds_hi = TokenDataset(ids=list(stage_b.ids[:6]), tokens=tok_hi)
        with self.assertRaises(ValueError):
            build_stage_a_lock(model, ds_hi, list(stage_a.ids[:6]), **kw)
        with self.assertRaises(ValueError):
            forward_sequence(model, tok_neg[0])
        with self.assertRaises(ValueError):
            forward_sequence(model, tok_hi[0])
        valid_lock = build_stage_a_lock(model, stage_a, list(stage_b.ids[:6]), **kw)
        with self.assertRaises(StageALockError):
            verify_stage_a_lock(valid_lock, model=model, stage_b=ds_hi)
        with self.assertRaises(StageALockError):
            evaluate_stage_b(model, valid_lock, ds_hi, thresholds=th)
        # Even if TokenDataset.tokens is mutated after construction to hold negative IDs:
        mutated_ds = TokenDataset(ids=list(stage_b.ids[:6]), tokens=stage_b.tokens[:6].copy())
        mutated_ds.tokens[:, 0] -= v_sz
        with self.assertRaises(StageALockError):
            verify_stage_a_lock(valid_lock, model=model, stage_b=mutated_ds)
        with self.assertRaises(StageALockError):
            evaluate_stage_b(model, valid_lock, mutated_ds, thresholds=th)

        # 2) Lock enum validation: re-hashed plan with primary_metric="KL" (wrong case) or invalid
        #    family / discovery_mode MUST raise StageALockError before Stage B (NEVER vacuous PASS!).
        cfg_s = MiniTransformerConfig(vocab_size=16, d_model=8, d_ff=16, n_layers=2, n_heads=2)
        m_s = init_random_transformer(cfg_s, seed=10)
        ds_a = _make_dataset("A", 6, 6, 16, 110)
        ds_b = _make_dataset("B", 6, 6, 16, 210)
        plan = build_stage_a_lock(
            m_s, ds_a, ds_b.ids, target_layer=0, group_size=2,
            family="threshold_rank1", discovery_mode="coactivation",
            num_controls=2, l2_rel_tol=1.0, fire_rel_tol=1.0, seed=10,
        )
        for valid_pm in ("both", "kl", "nll"):
            flds = {k: v for k, v in plan.items() if k != "plan_sha256"}
            flds["primary_metric"] = valid_pm
            trial_ok = dict(flds, plan_sha256=canonical_sha256(flds))
            rep_ok = evaluate_stage_b(m_s, trial_ok, ds_b)
            self.assertEqual(rep_ok["verdict"], "REJECTED")

        for field_name, bad_val in (
            ("primary_metric", "KL"),
            ("primary_metric", ""),
            ("family", "UNKNOWN"),
            ("discovery_mode", "UNKNOWN"),
        ):
            flds = {k: v for k, v in plan.items() if k != "plan_sha256"}
            flds[field_name] = bad_val
            bad_plan = dict(flds, plan_sha256=canonical_sha256(flds))
            with self.assertRaises(StageALockError, msg=f"{field_name}={bad_val!r}"):
                verify_stage_a_lock(bad_plan, model=m_s)
            with self.assertRaises(StageALockError, msg=f"{field_name}={bad_val!r}"):
                evaluate_stage_b(m_s, bad_plan, ds_b)

    def test_stage_a_prefix_index_and_nested_rule_validator_regressions(self):
        from copy import deepcopy
        from ffn_controls import canonical_sha256, causal_prefix_sha256s

        cfg = MiniTransformerConfig(vocab_size=16, d_model=8, d_ff=16, n_layers=2, n_heads=2)
        model = init_random_transformer(cfg, seed=10)

        def _rehash(plan: dict) -> dict:
            plan["params_sha256"] = canonical_sha256(plan["frozen_params"])
            body = {k: v for k, v in plan.items() if k != "plan_sha256"}
            plan["plan_sha256"] = canonical_sha256(body)
            return plan

        # 1) Incomplete stage_a_prefix_sha256 (11/12) and tampered stage_a_unique_token_ids
        #    MUST be rejected when stage_a is supplied to verify_stage_a_lock!
        a = _make_dataset("A", 6, 7, 16, 110)
        b = _make_dataset("B", 6, 7, 16, 210)
        b.tokens[0, :5] = a.tokens[0, :5]
        b.tokens[0, 5] = (a.tokens[0, 5] + 1) % 16
        complete = build_stage_a_lock(
            model, a, b.ids, family="token_lookup", group_size=2,
            num_controls=2, l2_rel_tol=1.0, fire_rel_tol=1.0, seed=10,
        )
        with self.assertRaises(StageALockError):
            verify_stage_a_lock(complete, model=model, stage_a=a, stage_b=b)

        incomplete = deepcopy(complete)
        incomplete["stage_a_prefix_sha256"].remove(causal_prefix_sha256s(a.tokens[0])[0])
        _rehash(incomplete)
        with self.assertRaises(StageALockError):
            verify_stage_a_lock(incomplete, model=model, stage_a=a, stage_b=b)

        bad_tok_ids = deepcopy(complete)
        bad_tok_ids["stage_a_unique_token_ids"] = bad_tok_ids["stage_a_unique_token_ids"][1:]
        _rehash(bad_tok_ids)
        with self.assertRaises(StageALockError):
            verify_stage_a_lock(bad_tok_ids, model=model, stage_a=a)

        # 2) Nested foreign_wrong_trigger.trigger_rule.table_tokens[0] = -1 and duplicate
        #    table_tokens in aim_params_s MUST be rejected by BOTH builder and lock verifier!
        a2 = _make_dataset("A", 6, 6, 16, 110)
        b2 = _make_dataset("B", 6, 6, 16, 210)
        ctrl = build_stage_a_lock(
            model, a2, b2.ids, family="token_lookup", group_size=2,
            num_controls=2, l2_rel_tol=1.0, fire_rel_tol=1.0, seed=10,
        )
        nested_neg = deepcopy(ctrl)
        nested_neg["frozen_params"]["foreign_wrong_trigger"]["trigger_rule"]["table_tokens"][0] = -1
        _rehash(nested_neg)
        with self.assertRaises(StageALockError):
            verify_stage_a_lock(nested_neg, model=model, stage_a=a2, stage_b=b2)
        with self.assertRaises(StageALockError):
            evaluate_stage_b(model, nested_neg, b2)

        dup_rule = deepcopy(ctrl["frozen_params"]["aim_params_s"])
        dup_rule["table_tokens"][1] = dup_rule["table_tokens"][0]
        with self.assertRaises(ValueError):
            build_stage_a_lock(
                model, a2, b2.ids, family="token_lookup", group_size=2,
                num_controls=2, l2_rel_tol=1.0, fire_rel_tol=1.0,
                aim_params_override=dup_rule, seed=10,
            )
        dup_plan = deepcopy(ctrl)
        dup_plan["frozen_params"]["aim_params_s"] = dup_rule
        _rehash(dup_plan)
        with self.assertRaises(StageALockError):
            verify_stage_a_lock(dup_plan, model=model, stage_a=a2, stage_b=b2)
        with self.assertRaises(StageALockError):
            evaluate_stage_b(model, dup_plan, b2)


if __name__ == "__main__":
    unittest.main()
