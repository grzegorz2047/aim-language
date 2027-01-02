"""Unit tests for ffn_aim_proto.py (synthetic SwiGLU layers only)."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import types
import unittest

import numpy as np

# Ensure local scratch module and read-only aim_lang parser are importable.
THIS_DIR = Path(__file__).resolve().parent
AIM_REPO = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(AIM_REPO) not in sys.path:
    sys.path.insert(0, str(AIM_REPO))

from aim_lang.net.syntax import parse_net as parse_net_base  # noqa: E402
import ffn_aim_proto as proto  # noqa: E402


def _load_net_warunek_syntax() -> types.ModuleType:
    """Return aim_lang.net.syntax directly (origin/main already includes PR #25 `if`)."""
    import aim_lang.net.syntax as mod
    return mod


NET_WARUNEK = _load_net_warunek_syntax()
parse_net_warunek = NET_WARUNEK.parse_net
IfNode = NET_WARUNEK.If


def _eval_aim_family_b(source: str, weights: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Minimal NumPy evaluator checking emitted Family-B AIM net AST matches Python."""
    net = parse_net_warunek(source)
    env: dict[str, np.ndarray] = dict(weights)
    env[net.input.name] = x.astype(np.float32)

    def run_step(step, scope):
        if isinstance(step, IfNode):
            left = scope[step.args[0]]
            right = scope[step.args[1]]
            op = step.op
            if op == ">":
                cond = bool(np.all(left > right))
            elif op == ">=":
                cond = bool(np.all(left >= right))
            elif op == "<":
                cond = bool(np.all(left < right))
            elif op == "<=":
                cond = bool(np.all(left <= right))
            else:
                cond = bool(np.all(left == right))
            branch = step.then if cond else step.other
            bscope = dict(scope)
            last = None
            for inner in branch:
                last = run_step(inner, bscope)
                if inner.output:
                    bscope[inner.output] = last
            scope[step.output] = last
            return last
        if step.op == "matmul":
            val = scope[step.args[0]] @ scope[step.args[1]]
        elif step.op == "add":
            val = scope[step.args[0]] + scope[step.args[1]]
        elif step.op == "mul":
            val = scope[step.args[0]] * scope[step.args[1]]
        elif step.op == "relu":
            val = np.maximum(np.float32(0.0), scope[step.args[0]])
        elif step.op == "reducemax":
            axes = tuple(step.attrs["axes"])
            keepdims = bool(step.attrs.get("keepdims", 1))
            val = np.max(scope[step.args[0]], axis=axes, keepdims=keepdims)
        elif step.op == "vector_f32":
            val = np.asarray(step.attrs["values"], dtype=np.float32)
        elif step.op == "identity":
            val = scope[step.args[0]]
        else:
            raise AssertionError(f"Unexpected op in Family B AST: {step.op!r}")
        if step.output:
            scope[step.output] = val.astype(np.float32)
        return val.astype(np.float32)

    for s in net.steps:
        run_step(s, env)
    out_spec = net.outputs[0] if hasattr(net, "outputs") else net.output
    return env[out_spec.name]


class TestSwiGLUPartition(unittest.TestCase):
    def test_exact_partition_and_drift_across_sizes(self) -> None:
        configs = [(16, 32, 2), (24, 64, 8), (32, 96, 12), (64, 128, 16)]
        for idx, (d, H, k) in enumerate(configs):
            rng = np.random.default_rng(100 + idx)
            layer = proto.SwiGLULayer.random(d, H, seed=idx, dtype=np.float64)
            group = rng.choice(H, size=k, replace=False)
            x = rng.standard_normal((20, d))

            comp, grp = layer.partition(group)
            self.assertEqual(grp.k, k)
            self.assertEqual(comp.k, H - k)
            self.assertEqual(set(comp.indices).intersection(set(grp.indices)), set())
            self.assertEqual(set(comp.indices).union(set(grp.indices)), set(range(H)))

            report = proto.measure_partition_drift(layer, group, x)
            self.assertEqual(report.group_size, k)
            self.assertEqual(report.n_samples, 20)
            # FP64 exactness
            self.assertLess(report.fp64_split_rel_l2, 1e-13)
            # FP32 summation-order drift is real-valued, tiny, and bounded
            self.assertLess(report.fp32_split_rel_l2, 1e-5)
            self.assertGreater(report.fp32_split_min_cos, 0.999999)
            self.assertGreaterEqual(report.fp32_split_max_ulp, 0)
            # Non-negative precision vs FP64 reference
            self.assertLess(report.fp32_orig_vs_fp64_max_abs, 1e-4)
            self.assertLess(report.fp32_split_vs_fp64_max_abs, 1e-4)

            # Single 1D vector parity
            y_full = layer.forward(x[0], dtype=np.float64)
            y_split = comp.forward(x[0], dtype=np.float64) + grp.forward(x[0], dtype=np.float64)
            np.testing.assert_allclose(y_split, y_full, rtol=1e-12, atol=1e-12)

            # Helper partition_with_replacement reproduces split identically
            y_rep = proto.partition_with_replacement(layer, group, x, grp.forward(x, dtype=np.float64), dtype=np.float64)
            np.testing.assert_allclose(y_rep, layer.forward(x, dtype=np.float64), rtol=1e-12, atol=1e-12)

    def test_empty_and_full_group_edge_cases(self) -> None:
        layer = proto.SwiGLULayer.random(16, 32, seed=7, dtype=np.float64)
        x = np.random.default_rng(7).standard_normal((5, 16))

        comp_all, grp_empty = layer.partition([])
        self.assertEqual(grp_empty.k, 0)
        self.assertEqual(comp_all.k, 32)
        np.testing.assert_array_equal(grp_empty.forward(x, dtype=np.float64), np.zeros_like(x))
        np.testing.assert_allclose(comp_all.forward(x, dtype=np.float64), layer.forward(x, dtype=np.float64), rtol=1e-13, atol=1e-13)

        comp_empty, grp_all = layer.partition(list(range(32)))
        self.assertEqual(comp_empty.k, 0)
        self.assertEqual(grp_all.k, 32)
        np.testing.assert_allclose(grp_all.forward(x, dtype=np.float64), layer.forward(x, dtype=np.float64), rtol=1e-13, atol=1e-13)

    def test_invalid_group_indices_rejected(self) -> None:
        layer = proto.SwiGLULayer.random(16, 32, seed=3)
        with self.assertRaises(ValueError):
            layer.partition([1, 1, 2])
        with self.assertRaises(ValueError):
            layer.partition([-1, 0])
        with self.assertRaises(ValueError):
            layer.partition([32])
        # Non-integer / boolean indices must be rejected BEFORE int() truncation
        for bad in ([1.9], np.array([1.9]), [True], [False, 1], ["1"], [1, 2.0], np.array([1, 2.5], dtype=object)):
            with self.assertRaises(ValueError, msg=repr(bad)):
                layer.partition(bad)  # type: ignore[arg-type]

    def test_ascii_identifiers_enforced(self) -> None:
        """AIM net identifiers must be ASCII [A-Za-z_][A-Za-z0-9_]*."""
        u = np.ones(4, dtype=np.float64)
        base = np.zeros(4, dtype=np.float64)
        gate = proto.DirectionalGateReplacement(u=u, tau=0.0, baseline=base, mode="constant", b_out=base)
        for bad_name in ("sieć", "funkcja_ą", "źródło", "1bad", "", "net", "return", "a-b"):
            with self.assertRaises(ValueError, msg=repr(bad_name)):
                gate.emit_aim_net(name=bad_name)
        tok = proto.TokenLookupReplacement(token_ids=[1], d=4, baseline=base, table=np.zeros((2, 4)))
        with self.assertRaises(ValueError):
            tok.emit_aim_net(name="łukasz")
        mul = proto.BranchlessGateReplacement(g_vec=u, v_vec=u, w_out=u, baseline=base)
        with self.assertRaises(ValueError):
            mul.emit_aim_net(name="żółć")

    def test_swiglu_sign_symmetry(self) -> None:
        """(-up, -down) is an exact symmetry; (-gate) is NOT because SiLU is asymmetric."""
        layer = proto.SwiGLULayer.random(32, 64, seed=42, dtype=np.float64)
        x = np.random.default_rng(42).standard_normal((12, 32))
        S = [0, 3, 7, 15, 31, 63]

        flipped = layer.sign_flip_up_down(S)
        np.testing.assert_allclose(
            flipped.forward(x, dtype=np.float64),
            layer.forward(x, dtype=np.float64),
            rtol=1e-13,
            atol=1e-13,
        )

        # Flipping gate[S] alone (or gate[S] + down[:,S]) breaks equality because SiLU(-z) != -SiLU(z)
        gate_neg = layer.gate.copy()
        gate_neg[S] = -gate_neg[S]
        asym = proto.SwiGLULayer(gate=gate_neg, up=layer.up.copy(), down=layer.down.copy())
        diff = np.linalg.norm(asym.forward(x, dtype=np.float64) - layer.forward(x, dtype=np.float64))
        self.assertGreater(diff, 1e-2)

    def test_fp32_drift_detects_non_zero_summation_order_diff(self) -> None:
        # Larger H=128 with wide magnitude dynamic range exposes FP32 associativity drift.
        rng = np.random.default_rng(999)
        layer = proto.SwiGLULayer.random(32, 128, seed=999, dtype=np.float32)
        x = (rng.standard_normal((32, 32)) * 3.0).astype(np.float32)
        group = np.arange(0, 128, 8)  # non-contiguous k=16
        report = proto.measure_partition_drift(layer, group, x)
        self.assertGreater(report.fp32_split_max_ulp, 0)
        self.assertGreater(report.fp32_split_max_abs, 0.0)
        self.assertLess(report.fp32_split_rel_l2, 1e-5)

    def test_three_way_split_comparison(self) -> None:
        rng = np.random.default_rng(123)
        layer = proto.SwiGLULayer.random(32, 128, seed=123, dtype=np.float32)
        x = (rng.standard_normal((24, 32)) * 2.0).astype(np.float32)
        S = list(range(0, 16))
        _, grp = layer.partition(S)
        y_exact = grp.forward(x, dtype=np.float32)

        # Exact replacement: rep_vs_split == 0 while rep_vs_orig == orig_vs_split
        r_exact = proto.compare_three_way(layer, S, x, y_exact, dtype=np.float32)
        self.assertEqual(r_exact.rep_vs_split.max_abs, 0.0)
        self.assertEqual(r_exact.rep_vs_split.max_ulp, 0)
        self.assertEqual(r_exact.rep_vs_orig.max_abs, r_exact.orig_vs_split.max_abs)

        # Perturbed replacement: rep_vs_split isolates perturbation cleanly
        noise = (rng.standard_normal((24, 32)) * 1e-2).astype(np.float32)
        r_noisy = proto.compare_three_way(layer, S, x, y_exact + noise, dtype=np.float32)
        self.assertGreater(r_noisy.rep_vs_split.rms, 1e-3)
        self.assertGreater(r_noisy.rep_vs_orig.rms, 10.0 * r_noisy.orig_vs_split.rms)
        self.assertGreater(r_noisy.f_S_error.rms, 1e-3)

        # Verify BOTH MLP_S and MLP_{S^c} individually against independent slices of full h and down
        # (catches any off-by-one slice shift like S=0..15 -> 1..16)
        comp, grp = layer.partition(S)
        h_full = layer.hidden(x, dtype=np.float32)
        down32 = layer.down.astype(np.float32)
        s_arr = np.asarray(S, dtype=np.int64)
        c_arr = np.setdiff1d(np.arange(layer.H, dtype=np.int64), s_arr)
        # FP32 BLAS tiling between (B, d)@(d, k) and (B, d)@(d, H) can differ by ~1e-6; FP64 matches to ~1e-12.
        np.testing.assert_allclose(grp.forward(x, dtype=np.float32), h_full[:, s_arr] @ down32[:, s_arr].T, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(comp.forward(x, dtype=np.float32), h_full[:, c_arr] @ down32[:, c_arr].T, rtol=1e-4, atol=1e-5)
        h_full64 = layer.hidden(x.astype(np.float64), dtype=np.float64)
        np.testing.assert_allclose(
            grp.forward(x.astype(np.float64), dtype=np.float64),
            h_full64[:, s_arr] @ layer.down[:, s_arr].astype(np.float64).T,
            rtol=1e-12, atol=1e-12,
        )
        np.testing.assert_allclose(
            comp.forward(x.astype(np.float64), dtype=np.float64),
            h_full64[:, c_arr] @ layer.down[:, c_arr].astype(np.float64).T,
            rtol=1e-12, atol=1e-12,
        )
        shifted_S = np.arange(1, 17, dtype=np.int64)
        _, grp_shifted = layer.partition(shifted_S)
        self.assertGreater(float(np.linalg.norm(grp_shifted.forward(x, dtype=np.float32) - grp.forward(x, dtype=np.float32))), 1e-2)

        # Single-h split_only_down_drift matches direct single-h formula
        y_down_split = (h_full[:, c_arr] @ down32[:, c_arr].T) + (h_full[:, s_arr] @ down32[:, s_arr].T)
        y_orig = h_full @ down32.T
        expected_down_err = float(np.max(np.abs(y_down_split.astype(np.float64) - y_orig.astype(np.float64))))
        self.assertEqual(r_exact.split_only_down_drift.max_abs, expected_down_err)

    def test_fp32_absorption_and_zero_ref_rel_l2(self) -> None:
        """Standalone f_S_error catches 2^24 + 1 == 2^24 + 0 and zero-ref rel_l2 is inf."""
        d, H = 4, 4
        gate = np.zeros((H, d), dtype=np.float32)
        up = np.zeros((H, d), dtype=np.float32)
        down = np.zeros((d, H), dtype=np.float32)
        # Neuron 0 in S^c emits exactly 2^24 = 16777216.0 on coordinate 0
        # For x = [1, 0, 0, 0]: g=40 -> SiLU(40)=40, up=2^24/40 => h_0 = 2^24
        gate[0, 0] = np.float32(40.0)
        up[0, 0] = np.float32(float(2**24) / 40.0)
        down[0, 0] = np.float32(1.0)
        layer = proto.SwiGLULayer(gate=gate, up=up, down=down)
        x = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        S = [1, 2, 3]  # all zero neurons -> MLP_S(x) = 0
        f_bad = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

        rep = proto.compare_three_way(layer, S, x, f_bad, dtype=np.float32)
        # Verify FP32 absorption actually occurred post-addition
        self.assertEqual(np.float32(2**24) + np.float32(1.0), np.float32(2**24))
        self.assertEqual(rep.rep_vs_split.max_abs, 0.0)
        self.assertEqual(rep.rep_vs_orig.max_abs, 0.0)
        # Yet pre-addition f_S_error MUST catch the 1.0 error and report rel_l2 = inf on zero MLP_S!
        self.assertEqual(rep.f_S_error.max_abs, 1.0)
        self.assertTrue(math.isinf(rep.f_S_error.rel_l2))

        # Exact zero-vs-zero gives rel_l2 = 0.0
        f_zero = np.zeros_like(f_bad)
        rep_zero = proto.compare_three_way(layer, S, x, f_zero, dtype=np.float32)
        self.assertEqual(rep_zero.f_S_error.max_abs, 0.0)
        self.assertEqual(rep_zero.f_S_error.rel_l2, 0.0)

        # Also check measure_partition_drift zero-reference behavior
        zero_layer = proto.SwiGLULayer(
            gate=np.zeros((H, d), dtype=np.float32),
            up=np.zeros((H, d), dtype=np.float32),
            down=np.zeros((d, H), dtype=np.float32),
        )
        dr = proto.measure_partition_drift(zero_layer, S, x)
        self.assertEqual(dr.fp32_split_rel_l2, 0.0)
        self.assertEqual(dr.fp64_split_rel_l2, 0.0)

    def test_row_min_cos_token_fallback_and_gate_op_edge_cases(self) -> None:
        # 1) _row_min_cos: 0 vs 0 -> 1.0, 0 vs nonzero -> 0.0, NaN/Inf -> ValueError
        self.assertEqual(proto._row_min_cos(np.zeros((2, 4)), np.zeros((2, 4))), 1.0)
        self.assertEqual(proto._row_min_cos(np.zeros((1, 4)), np.array([[1.0, 0.0, 0.0, 0.0]])), 0.0)
        self.assertEqual(proto._row_min_cos(np.array([[1.0, 0.0], [0.0, 0.0]]), np.array([[1.0, 0.0], [0.0, 1.0]])), 0.0)
        with self.assertRaises(ValueError):
            proto._row_min_cos(np.array([[np.nan, 1.0]]), np.array([[1.0, 1.0]]))
        with self.assertRaises(ValueError):
            proto._row_min_cos(np.array([[1.0, 1.0]]), np.array([[np.inf, 1.0]]))

        # 2) TokenLookupReplacement.fit when all calibration tokens are selected -> unseen fallback = ys.mean(axis=0)
        tids = np.array([10, 20, 10, 20], dtype=np.int64)
        ys = np.array([[2.0, 4.0], [4.0, 6.0], [2.0, 4.0], [4.0, 6.0]], dtype=np.float64)
        tok_all = proto.TokenLookupReplacement.fit(tids, ys, selected_ids=None)
        np.testing.assert_allclose(tok_all(np.array([999], dtype=np.int64), dtype=np.float64), np.array([[3.0, 5.0]]))

        # 3) DirectionalGateReplacement.fit respects op="<=" on small discrete data & degenerate constant projections
        X_disc = np.array([[-1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        Y_disc = np.array([[5.0, 5.0], [5.0, 5.0], [1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
        g_le = proto.DirectionalGateReplacement.fit(X_disc, Y_disc, u=np.array([1.0, 0.0]), mode="constant", op="<=")
        np.testing.assert_allclose(g_le(X_disc, dtype=np.float64), Y_disc, atol=1e-12)
        X_const = np.ones((4, 2), dtype=np.float64)
        g_deg = proto.DirectionalGateReplacement.fit(X_const, Y_disc, u=np.array([1.0, 0.0]), mode="constant", op="<=")
        np.testing.assert_allclose(g_deg(X_const, dtype=np.float64), np.broadcast_to(Y_disc.mean(axis=0), (4, 2)), atol=1e-12)

    def test_build_token_lookup_mapper_and_validation(self) -> None:
        mapped = proto.build_token_lookup_mapper(
            raw_ids=np.array([[10, 99, 20], [30, 10, 0]], dtype=np.int64),
            table_tokens=[10, 20, 30],
            fallback_idx=0,
        )
        np.testing.assert_array_equal(mapped, np.array([[1, 0, 2], [3, 1, 0]], dtype=np.int64))
        # Non-zero fallback_idx skips fallback cleanly without collision
        mapped2 = proto.build_token_lookup_mapper([10, 99, 20, 30], [10, 20, 30], fallback_idx=2)
        np.testing.assert_array_equal(mapped2, np.array([0, 2, 1, 3], dtype=np.int64))
        with self.assertRaises(ValueError):
            proto.build_token_lookup_mapper([1.5], [1, 2])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            proto.build_token_lookup_mapper([1], [1, True])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            proto.build_token_lookup_mapper([1], [1, 1])

    def test_identical_gate_opposite_up_canary(self) -> None:
        """Gate-only threshold cannot distinguish identical gate(x) with opposite-sign up(x)."""
        d, H = 16, 32
        layer = proto.SwiGLULayer.random(d, H, seed=55, dtype=np.float64)
        # Plant a clean SwiGLU neuron 0 with orthogonal gate and up directions
        g_dir = np.zeros(d, dtype=np.float64)
        g_dir[0] = 2.0
        u_dir = np.zeros(d, dtype=np.float64)
        u_dir[1] = 1.5
        w_down = np.zeros(d, dtype=np.float64)
        w_down[2] = 1.0
        gate = layer.gate.copy()
        up = layer.up.copy()
        down = layer.down.copy()
        gate[0] = g_dir
        up[0] = u_dir
        down[:, 0] = w_down
        layer = proto.SwiGLULayer(gate=gate, up=up, down=down)
        _, grp = layer.partition([0])

        # x_pos and x_neg have IDENTICAL gate(x)=2.0 but OPPOSITE up(x)=+1.5 vs -1.5
        x_pos = np.zeros(d, dtype=np.float64)
        x_pos[0] = 1.0
        x_pos[1] = 1.0
        x_neg = x_pos.copy()
        x_neg[1] = -1.0

        y_pos = grp.forward(x_pos, dtype=np.float64)
        y_neg = grp.forward(x_neg, dtype=np.float64)
        self.assertAlmostEqual(float(gate[0] @ x_pos), float(gate[0] @ x_neg), places=12)
        np.testing.assert_allclose(y_neg, -y_pos, rtol=1e-12, atol=1e-12)
        self.assertGreater(float(np.linalg.norm(y_pos)), 1.0)

        # Constant gate-only replacement fires identically on both -> fails catastrophically on one side
        gate_const = proto.DirectionalGateReplacement(
            u=g_dir / np.linalg.norm(g_dir),
            tau=0.5,
            baseline=np.zeros(d),
            mode="constant",
            b_out=y_pos,
        )
        X_pair = np.stack([x_pos, x_neg], axis=0)
        Y_pair = np.stack([y_pos, y_neg], axis=0)
        err_const = float(np.linalg.norm(gate_const(X_pair, dtype=np.float64) - Y_pair))
        self.assertGreater(err_const, 1.5 * float(np.linalg.norm(y_pos)))

        # Rank-1 gate reading up(x) in active branch captures the exact sign flip
        silu_val = float(2.0 / (1.0 + math.exp(-2.0)))
        gate_r1 = proto.DirectionalGateReplacement(
            u=g_dir / np.linalg.norm(g_dir),
            tau=0.5,
            baseline=np.zeros(d),
            mode="rank1",
            v_in=u_dir * silu_val,
            c_in=0.0,
            w_out=w_down,
            b_out=np.zeros(d),
        )
        np.testing.assert_allclose(gate_r1(X_pair, dtype=np.float64), Y_pair, rtol=1e-12, atol=1e-12)


class TestFamilyATokenLookup(unittest.TestCase):
    def test_full_and_low_rank_fit_and_parse(self) -> None:
        rng = np.random.default_rng(11)
        d, m, r = 32, 16, 4
        vocab = 200
        selected = rng.choice(vocab, size=m, replace=False)

        # Plant a rank-4 lexical table over selected tokens + constant baseline elsewhere
        true_baseline = rng.standard_normal(d) * 0.1
        true_u = rng.standard_normal((m, r))
        true_v = rng.standard_normal((r, d))
        id_to_vec = {int(tid): true_baseline + true_u[i] @ true_v for i, tid in enumerate(selected)}

        tids = np.concatenate([selected, rng.integers(0, vocab, size=400)])
        y = np.stack([id_to_vec.get(int(t), true_baseline) for t in tids], axis=0)

        full = proto.TokenLookupReplacement.fit(tids, y, selected_ids=selected, rank=None)
        lr = proto.TokenLookupReplacement.fit(tids, y, selected_ids=selected, rank=r)

        # Verify numerical recovery on selected and unseen tokens
        unseen = np.array([t for t in range(vocab) if t not in set(selected.tolist())][:5])
        np.testing.assert_allclose(full(unseen, dtype=np.float64), np.broadcast_to(true_baseline, (5, d)), atol=1e-12)
        np.testing.assert_allclose(lr(unseen, dtype=np.float64), np.broadcast_to(true_baseline, (5, d)), atol=1e-12)

        y_sel = np.stack([id_to_vec[int(t)] for t in selected], axis=0)
        np.testing.assert_allclose(full(selected, dtype=np.float64), y_sel, atol=1e-12)
        np.testing.assert_allclose(lr(selected, dtype=np.float64), y_sel, atol=1e-11)

        # Rank-1 truncation loses precision vs exact rank-4
        lr1 = proto.TokenLookupReplacement.fit(tids, y, selected_ids=selected, rank=1)
        err_r1 = float(np.linalg.norm(lr1(selected, dtype=np.float64) - y_sel))
        err_r4 = float(np.linalg.norm(lr(selected, dtype=np.float64) - y_sel))
        self.assertGreater(err_r1, err_r4 * 100.0 + 1e-3)

        # Both base `net` AND `net-warunek` parsers accept emitted Family A programs
        for model, name in ((full, "ffn_tok_full"), (lr, "ffn_tok_lr")):
            src = model.emit_aim_net(name=name)
            ast_base = parse_net_base(src)
            ast_warunek = parse_net_warunek(src)
            self.assertEqual(ast_base.name, name)
            self.assertEqual(ast_warunek.name, name)
            self.assertEqual((ast_base.outputs[0] if hasattr(ast_base, "outputs") else ast_base.output).shape, (1, d))
            self.assertEqual(ast_base.input.dtype, "i64")
            self.assertEqual(ast_base.steps[0].op, "gather")


class TestFamilyBDirectionalGate(unittest.TestCase):
    def test_fit_recovers_planted_rank1_gate_and_parses(self) -> None:
        rng = np.random.default_rng(2026)
        d = 24
        u_true = rng.standard_normal(d)
        u_true /= np.linalg.norm(u_true)
        tau_true = 0.25
        v_true = rng.standard_normal(d)
        c_true = 0.7
        w_true = rng.standard_normal(d)
        w_true /= np.linalg.norm(w_true)
        b_out_true = rng.standard_normal(d) * 0.2
        base_true = rng.standard_normal(d) * 0.05

        X = rng.standard_normal((1200, d))
        scores = X @ u_true
        mask = scores > tau_true
        Y = np.broadcast_to(base_true, (1200, d)).copy()
        Y[mask] = (X[mask] @ v_true + c_true)[:, None] * w_true[None, :] + b_out_true[None, :]

        # Oracle direction u fit recovers exact rank-1 gate
        gate_oracle = proto.DirectionalGateReplacement.fit(X, Y, u=u_true, tau=tau_true, mode="rank1", ridge=1e-12)
        pred_oracle = gate_oracle(X, dtype=np.float64)
        np.testing.assert_allclose(pred_oracle, Y, rtol=1e-8, atol=1e-8)

        # Unknown direction discovery fit still captures strong variance reduction
        gate_auto = proto.DirectionalGateReplacement.fit(X, Y, mode="rank1")
        mse_null = float(np.mean((Y - Y.mean(axis=0)) ** 2))
        mse_auto = float(np.mean((Y - gate_auto(X, dtype=np.float64)) ** 2))
        self.assertLess(mse_auto, 0.25 * mse_null)

        # Emitted AIM source parses with net-warunek and evaluates identically to Python
        src = gate_oracle.emit_aim_net(name="ffn_gate_r1")
        ast = parse_net_warunek(src)
        self.assertEqual(ast.name, "ffn_gate_r1")
        self.assertTrue(any(isinstance(s, IfNode) for s in ast.steps))
        # Emitted AIM source parses natively on origin/main (PR #25 `if`)
        ast_main = parse_net_base(src)
        self.assertTrue(any(isinstance(s, IfNode) for s in ast_main.steps))

        # Verify no constants (vector_f32 / constant) inside either branch
        for s in ast.steps:
            if isinstance(s, IfNode):
                for br in (s.then, s.other):
                    for inner in br:
                        self.assertNotIn(inner.op, ("vector_f32", "constant"))

        # Numerical equivalence on active and inactive samples
        weights = {
            "u_gate": gate_oracle.u.astype(np.float32).reshape(d, 1),
            "v_in": gate_oracle.v_in.astype(np.float32).reshape(d, 1),
            "w_out": gate_oracle.w_out.astype(np.float32).reshape(1, d),
            "b_out": gate_oracle.b_out.astype(np.float32).reshape(1, d),
            "baseline": gate_oracle.baseline.astype(np.float32).reshape(1, d),
        }
        act_idx = int(np.nonzero(mask)[0][0])
        inact_idx = int(np.nonzero(~mask)[0][0])
        for idx in (act_idx, inact_idx):
            x_row = X[idx : idx + 1].astype(np.float32)
            y_py = gate_oracle(x_row, dtype=np.float32)
            y_ast = _eval_aim_family_b(src, weights, x_row)
            np.testing.assert_allclose(y_ast, y_py, rtol=1e-6, atol=1e-6)

    def test_affine_and_constant_modes_and_compare_ops(self) -> None:
        rng = np.random.default_rng(77)
        d, r = 16, 3
        X = rng.standard_normal((300, d))
        u = rng.standard_normal(d)
        u /= np.linalg.norm(u)
        A = rng.standard_normal((d, r))
        B = rng.standard_normal((r, d))
        b_out = rng.standard_normal(d) * 0.1
        base = rng.standard_normal(d) * 0.05
        mask = X @ u >= 0.1
        Y = np.broadcast_to(base, (300, d)).copy()
        Y[mask] = (X[mask] @ A) @ B + b_out[None, :]

        aff = proto.DirectionalGateReplacement.fit(X, Y, u=u, tau=0.1, mode="affine", rank=r, op=">=", ridge=1e-12)
        np.testing.assert_allclose(aff(X, dtype=np.float64), Y, rtol=1e-8, atol=1e-8)

        src_aff = aff.emit_aim_net(name="ffn_gate_aff")
        ast_aff = parse_net_warunek(src_aff)
        self.assertTrue(any(isinstance(s, IfNode) and s.op == ">=" for s in ast_aff.steps))

        weights_aff = {
            "u_gate": aff.u.astype(np.float32).reshape(d, 1),
            "a_proj": aff.a_proj.astype(np.float32),
            "b_proj": aff.b_proj.astype(np.float32),
            "b_out": aff.b_out.astype(np.float32).reshape(1, d),
            "baseline": aff.baseline.astype(np.float32).reshape(1, d),
        }
        for idx in (int(np.nonzero(mask)[0][0]), int(np.nonzero(~mask)[0][0])):
            x_row = X[idx : idx + 1].astype(np.float32)
            np.testing.assert_allclose(_eval_aim_family_b(src_aff, weights_aff, x_row), aff(x_row, dtype=np.float32), rtol=1e-5, atol=1e-5)

        for cmp_op in proto.VALID_COMPARE_OPS:
            cst = proto.DirectionalGateReplacement(
                u=u, tau=0.0, baseline=base, mode="constant", op=cmp_op, b_out=b_out
            )
            src_cst = cst.emit_aim_net(name="ffn_gate_cst")
            ast_cst = parse_net_warunek(src_cst)
            if_steps = [s for s in ast_cst.steps if isinstance(s, IfNode)]
            self.assertEqual(len(if_steps), 1)
            self.assertEqual(if_steps[0].op, cmp_op)

    def test_threshold_rank1_fp32_all_three_sides(self) -> None:
        """Verify exact FP32 threshold routing on score > tau, score == tau, score < tau."""
        d = 8
        u = np.zeros(d, dtype=np.float64)
        u[0] = 1.0
        v_in = np.zeros(d, dtype=np.float64)
        v_in[1] = 2.0
        w_out = np.ones(d, dtype=np.float64)
        b_out = np.full(d, 0.5, dtype=np.float64)
        base = np.full(d, -1.0, dtype=np.float64)
        tau = 0.25

        x_lt = np.zeros((1, d), dtype=np.float32)
        x_lt[0, 0] = np.float32(0.125)
        x_lt[0, 1] = np.float32(1.0)
        x_eq = np.zeros((1, d), dtype=np.float32)
        x_eq[0, 0] = np.float32(0.25)
        x_eq[0, 1] = np.float32(1.0)
        x_gt = np.zeros((1, d), dtype=np.float32)
        x_gt[0, 0] = np.float32(0.5)
        x_gt[0, 1] = np.float32(1.0)
        expected_then = np.full((1, d), 2.5, dtype=np.float32)  # (1*2 + 0)*1 + 0.5
        expected_else = np.full((1, d), -1.0, dtype=np.float32)

        truth_table = {
            ">":  (False, False, True),
            ">=": (False, True,  True),
            "<":  (True,  False, False),
            "<=": (True,  True,  False),
            "==": (False, True,  False),
        }
        weights = {
            "u_gate": u.astype(np.float32).reshape(d, 1),
            "v_in": v_in.astype(np.float32).reshape(d, 1),
            "w_out": w_out.astype(np.float32).reshape(1, d),
            "b_out": b_out.astype(np.float32).reshape(1, d),
            "baseline": base.astype(np.float32).reshape(1, d),
        }
        for cmp_op, flags in truth_table.items():
            gate = proto.DirectionalGateReplacement(
                u=u, tau=tau, baseline=base, mode="rank1", op=cmp_op,
                v_in=v_in, c_in=0.0, w_out=w_out, b_out=b_out,
            )
            src = gate.emit_aim_net(name="ffn_thr_eq")
            for x_row, take_then in zip((x_lt, x_eq, x_gt), flags, strict=True):
                exp = expected_then if take_then else expected_else
                np.testing.assert_array_equal(gate(x_row, dtype=np.float32), exp)
                np.testing.assert_array_equal(_eval_aim_family_b(src, weights, x_row), exp)


class TestByteAccounting(unittest.TestCase):
    def test_exact_bytes_removed_formula(self) -> None:
        # Bias-free SwiGLU: 3 * k * d * elem_bytes
        self.assertEqual(proto.bytes_removed(576, 1, "bf16"), 3 * 576 * 2)
        self.assertEqual(proto.bytes_removed(576, 4, "fp32"), 3 * 4 * 576 * 4)
        self.assertEqual(proto.bytes_removed(960, 3, "bf16"), 3 * 3 * 960 * 2)
        self.assertEqual(proto.bytes_removed(576, 1, "int4"), 864)
        # With bias: + 2 * k * elem_bytes
        self.assertEqual(proto.bytes_removed(576, 2, "bf16", include_bias=True), (3 * 2 * 576 + 4) * 2)

    def test_protocol_alignment_fixed_256b_header(self) -> None:
        """Cross-check exact k_min values against SURVEY_AND_PROTOCOL.md (B_hdr=256 B)."""
        hdr_256 = {
            "safetensors_header_bytes_per_tensor": 0,
            "onnx_node_bytes": 0,
            "onnx_init_bytes_per_tensor": 0,
            "onnx_if_overhead_bytes": 0,
            "fixed_overhead_bytes": 256,
        }
        # Target B: 4d+1 FP32 parameters + 256 B header
        for model, d, H, exp_added in (
            ("SmolLM2-135M", 576, 1536, 9476),
            ("SmolLM2-360M", 960, 2560, 15620),
        ):
            res_bf16 = proto.min_profitable_k(
                d, H, "directional_gate_rank1",
                {"d": d, "param_dtype": "fp32", "include_bias": False, "include_baseline": True, "include_c_in": False},
                dtype="bf16", headers=hdr_256,
            )
            self.assertEqual(res_bf16["bytes_added"].total_bytes, exp_added, msg=model)
            self.assertEqual(res_bf16["k_min"], 3, msg=model)

            res_fp32 = proto.min_profitable_k(
                d, H, "directional_gate_rank1",
                {"d": d, "param_dtype": "fp32", "include_bias": False, "include_baseline": True, "include_c_in": False},
                dtype="fp32", headers=hdr_256,
            )
            self.assertEqual(res_fp32["k_min"], 2, msg=model)

            res_int4 = proto.min_profitable_k(
                d, H, "directional_gate_rank1",
                {"d": d, "param_dtype": "fp32", "include_bias": False, "include_baseline": True, "include_c_in": False},
                dtype="int4", headers=hdr_256,
            )
            self.assertEqual(res_int4["k_min"], 11, msg=model)

        # Target A: SmolLM2-135M, m=64 full & low-rank r=4, bf16
        a_lr = proto.min_profitable_k(
            576, 1536, "token_lookup_low_rank",
            {"m": 64, "d": 576, "rank": 4, "table_dtype": "bf16", "index_mode": "sparse_ids", "id_bytes": 4},
            dtype="bf16", headers=hdr_256,
        )
        self.assertEqual(a_lr["k_min"], 2)

        a_full = proto.min_profitable_k(
            576, 1536, "token_lookup",
            {"m": 64, "d": 576, "table_dtype": "bf16", "index_mode": "sparse_ids", "id_bytes": 4},
            dtype="bf16", headers=hdr_256,
        )
        self.assertEqual(a_full["k_min"], 22)

    def test_smollm2_default_header_table_strict_inequality(self) -> None:
        for dt in ("bf16", "fp32"):
            rows = proto.smollm2_breakeven_table(dtype=dt)
            self.assertEqual(len(rows), 18)
            for row in rows:
                k = row["k_min"]
                d = row["d"]
                added = row["bytes_added"].total_bytes
                self.assertGreater(proto.bytes_removed(d, k, dt), added)
                if k > 0:
                    self.assertLessEqual(proto.bytes_removed(d, k - 1, dt), added)
                self.assertTrue(row["feasible"])

    def test_dense_map_vs_sparse_ids_and_node_counts(self) -> None:
        b_sparse = proto.bytes_added(
            "token_lookup_low_rank",
            {"m": 64, "d": 576, "rank": 4, "table_dtype": "bf16", "index_mode": "sparse_ids", "id_bytes": 4},
        )
        b_dense = proto.bytes_added(
            "token_lookup_low_rank",
            {"m": 64, "d": 576, "rank": 4, "table_dtype": "bf16", "index_mode": "dense_map", "id_bytes": 1, "vocab_size": 49152},
        )
        self.assertEqual(b_sparse.index_bytes, 64 * 4)
        self.assertEqual(b_dense.index_bytes, 49152)
        self.assertGreater(b_dense.total_bytes, b_sparse.total_bytes)

        # Rank1 with bias + c_in: exact node count matches emit_aim_net (+1 merge add)
        b_r1 = proto.bytes_added("directional_gate_rank1", {"d": 576, "param_dtype": "bf16"})
        self.assertEqual(b_r1.details["num_nodes"], 11)
        # Without bias/c_in
        b_r1_min = proto.bytes_added(
            "directional_gate_rank1",
            {"d": 576, "param_dtype": "bf16", "include_bias": False, "include_c_in": False},
        )
        self.assertEqual(b_r1_min.details["num_nodes"], 8)
        self.assertEqual(b_r1_min.details["vec_elems"], 4 * 576)

        # Custom family round-trip
        b_custom = proto.bytes_added("custom", {"num_params": 100, "param_dtype": "fp32", "index_bytes": 16, "num_tensors": 1, "num_nodes": 2})
        self.assertEqual(b_custom.payload_bytes, 400)
        self.assertEqual(b_custom.index_bytes, 16)

    def test_branchless_mul_gate_byte_accounting(self) -> None:
        b = proto.bytes_added("branchless_mul_gate", {"d": 576, "param_dtype": "bf16"})
        self.assertEqual(b.details["has_if"], 0)
        self.assertEqual(b.details["num_tensors"], 4)
        self.assertEqual(b.details["num_nodes"], 11)
        self.assertEqual(b.payload_bytes, 4 * 576 * 2 + 8)
        b_noshift = proto.bytes_added(
            "branchless_mul_gate",
            {"d": 576, "param_dtype": "fp32", "include_baseline": False, "include_shifts": False},
        )
        self.assertEqual(b_noshift.details["num_tensors"], 3)
        self.assertEqual(b_noshift.details["num_nodes"], 6)
        self.assertEqual(b_noshift.payload_bytes, 3 * 576 * 4)


class TestBranchlessMulGateV1(unittest.TestCase):
    def test_token_parallel_fit_parse_and_opposite_up(self) -> None:
        rng = np.random.default_rng(3145)
        d = 20
        g_true = rng.standard_normal(d)
        g_true /= np.linalg.norm(g_true)
        v_true = rng.standard_normal(d)
        w_true = rng.standard_normal(d)
        w_true /= np.linalg.norm(w_true)
        base_true = rng.standard_normal(d) * 0.05
        c_g_true, c_v_true = 0.2, -0.1

        X = rng.standard_normal((800, d))
        coeff = np.maximum(0.0, X @ g_true + c_g_true) * (X @ v_true + c_v_true)
        Y = coeff[:, None] * w_true[None, :] + base_true[None, :]

        # ALS recovers planted branchless multiplicative gate cleanly (given baseline)
        model = proto.BranchlessGateReplacement.fit(X, Y, baseline=base_true, g_init=g_true, c_g_init=c_g_true, n_iters=25)
        pred = model(X, dtype=np.float64)
        np.testing.assert_allclose(pred, Y, rtol=1e-4, atol=1e-4)

        # Identical gate(x) with opposite-sign up(x) (exact model)
        exact = proto.BranchlessGateReplacement(
            g_vec=g_true, v_vec=v_true, w_out=w_true, baseline=np.zeros(d), c_g=0.0, c_v=0.0
        )
        # Construct x_pos, x_neg with same g^T x = 1.0 and exact opposite v^T x
        v_orth = v_true - (np.dot(v_true, g_true)) * g_true
        v_orth /= np.linalg.norm(v_orth)
        x_zero_up = g_true - (np.dot(g_true, v_true) / np.dot(v_orth, v_true)) * v_orth
        x_pos = x_zero_up + v_orth
        x_neg = x_zero_up - v_orth
        self.assertAlmostEqual(float(x_pos @ g_true), float(x_neg @ g_true), places=12)
        self.assertAlmostEqual(float(x_pos @ v_true), -float(x_neg @ v_true), places=12)
        np.testing.assert_allclose(exact(x_neg, dtype=np.float64), -exact(x_pos, dtype=np.float64), rtol=1e-12, atol=1e-12)

        # 3D (B, T, d) token-parallel parity vs 1D
        X_3d = rng.standard_normal((3, 5, d))
        y_3d = exact(X_3d, dtype=np.float64)
        self.assertEqual(y_3d.shape, (3, 5, d))
        np.testing.assert_allclose(y_3d[1, 3], exact(X_3d[1, 3], dtype=np.float64), rtol=1e-13, atol=1e-13)

        # Emitted base `net` source parses with BOTH base net and net-warunek, zero `If` nodes
        src = model.emit_aim_net(name="ffn_mul_v1", seq_len=8)
        ast_base = parse_net_base(src)
        ast_w = parse_net_warunek(src)
        self.assertEqual(ast_base.input.shape, (8, d))
        self.assertEqual((ast_base.outputs[0] if hasattr(ast_base, "outputs") else ast_base.output).shape, (8, d))
        self.assertFalse(any(isinstance(s, IfNode) for s in ast_w.steps))

        weights = {
            "g_vec": model.g_vec.astype(np.float32).reshape(d, 1),
            "v_vec": model.v_vec.astype(np.float32).reshape(d, 1),
            "w_out": model.w_out.astype(np.float32).reshape(1, d),
            "baseline": model.baseline.astype(np.float32).reshape(1, d),
        }
        x_seq = X[:8].astype(np.float32)
        np.testing.assert_allclose(_eval_aim_family_b(src, weights, x_seq), model(x_seq, dtype=np.float32), rtol=1e-5, atol=1e-5)

    def test_down_kept_and_linear_cost_breakeven(self) -> None:
        # down_kept=True removes only gate[S] + up[S] => 2 * k * d * b_w
        self.assertEqual(proto.bytes_removed(576, 3, "bf16", down_kept=True), 2 * 3 * 576 * 2)
        hdr_256 = {
            "safetensors_header_bytes_per_tensor": 0,
            "onnx_node_bytes": 0,
            "onnx_init_bytes_per_tensor": 0,
            "onnx_if_overhead_bytes": 0,
            "fixed_overhead_bytes": 256,
        }
        # Fixed F = 9476 B (4d+1 FP32 + 256 B on d=576 BF16):
        # down_kept=False -> 3*576*2 = 3456 B/neuron -> k_min = floor(9476/3456) + 1 = 3
        # down_kept=True  -> 2*576*2 = 2304 B/neuron -> k_min = floor(9476/2304) + 1 = 5
        r_dk = proto.min_profitable_k(
            576, 1536, "directional_gate_rank1",
            {"d": 576, "param_dtype": "fp32", "include_bias": False, "include_baseline": True, "include_c_in": False},
            dtype="bf16", headers=hdr_256, down_kept=True,
        )
        self.assertEqual(r_dk["bytes_per_neuron"], 2304)
        self.assertEqual(r_dk["k_min"], 5)
        self.assertGreater(r_dk["net_savings_bytes_at_k_min"], 0)

        # Linear cost c=1456 B/neuron => net_per_neuron = 3456 - 1456 = 2000 B/neuron
        # k_min = floor(9476 / 2000) + 1 = 4 + 1 = 5
        r_lin = proto.min_profitable_k(
            576, 1536, "directional_gate_rank1",
            {"d": 576, "param_dtype": "fp32", "include_bias": False, "include_baseline": True, "include_c_in": False},
            dtype="bf16", headers=hdr_256, linear_cost_per_neuron_bytes=1456,
        )
        self.assertEqual(r_lin["net_per_neuron_bytes"], 2000.0)
        self.assertEqual(r_lin["k_min"], 5)
        self.assertGreater(r_lin["net_savings_bytes_at_k_min"], 0)
        # Verify gross vs net saving distinction (for 135M BF16 k=3: net = 892 / 5308416 ~ 0.017%)
        r_135 = proto.min_profitable_k(
            576, 1536, "directional_gate_rank1",
            {"d": 576, "param_dtype": "fp32", "include_bias": False, "include_baseline": True, "include_c_in": False},
            dtype="bf16", headers=hdr_256,
        )
        self.assertEqual(r_135["net_savings_bytes_at_k_min"], 892)
        self.assertLess(r_135["net_layer_saving_fraction"], 0.0002)
        self.assertAlmostEqual(r_135["gross_neuron_fraction_of_H"], 3 / 1536, places=12)

        # Unprofitable linear cost c >= 3*d*b_w => explicit infeasible
        r_bad = proto.min_profitable_k(
            576, 1536, "directional_gate_rank1",
            {"d": 576, "param_dtype": "fp32", "include_bias": False, "include_baseline": True, "include_c_in": False},
            dtype="bf16", headers=hdr_256, linear_cost_per_neuron_bytes=3456,
        )
        self.assertFalse(r_bad["feasible"])
        self.assertIsNone(r_bad["k_min"])
        self.assertEqual(r_bad["reason"], "non_positive_net_saving_per_neuron")

    def test_exact_fraction_linear_cost_boundary(self) -> None:
        """Regression test for non-dyadic decimal c boundaries (verifier #13)."""
        zero_hdr = {k: 0 for k in proto.DEFAULT_HEADERS}
        for num_params, c_val in ((3, 3455.7), (4, 3455.6), (8, 3455.2)):
            r_strict = proto.min_profitable_k(
                576, 1536, "custom",
                {"num_params": num_params, "param_dtype": "i8", "num_tensors": 0, "num_nodes": 0},
                dtype="bf16", headers=zero_hdr, linear_cost_per_neuron_bytes=c_val, require_strict=True,
            )
            self.assertEqual(r_strict["k_min"], 11, msg=(num_params, c_val))
            self.assertGreater(r_strict["net_savings_bytes_at_k_min"], 0.0, msg=(num_params, c_val))

            r_eq = proto.min_profitable_k(
                576, 1536, "custom",
                {"num_params": num_params, "param_dtype": "i8", "num_tensors": 0, "num_nodes": 0},
                dtype="bf16", headers=zero_hdr, linear_cost_per_neuron_bytes=c_val, require_strict=False,
            )
            self.assertEqual(r_eq["k_min"], 10, msg=(num_params, c_val))
            self.assertEqual(r_eq["net_savings_bytes_at_k_min"], 0.0, msg=(num_params, c_val))


if __name__ == "__main__":
    unittest.main()
