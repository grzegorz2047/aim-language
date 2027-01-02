"""Unit tests, hardening checks, and serialized byte audit for standalone `hybrid_block_exporter.py`."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import onnxruntime as ort

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import hybrid_block_exporter as hbe  # noqa: E402


class TestHybridBlockExporter(unittest.TestCase):
    def setUp(self) -> None:
        self.d = 24
        self.H = 48
        self.n_heads = 6
        self.n_kv = 2  # GQA group size 3, d_h = 4
        self.d_h = self.d // self.n_heads
        self.T = 6
        self.rng = np.random.default_rng(202701)
        self.weights = hbe.make_synthetic_block_weights(self.d, self.H, self.n_heads, self.n_kv, seed=202701)
        self.x = (self.rng.standard_normal((self.T, self.d)) * 0.5).astype(np.float32)
        self.pos = np.arange(self.T, dtype=np.int64)
        self.mask = hbe.make_causal_mask(self.T)

    def _assert_artifacts_clean(self, meta: dict) -> None:
        self.assertTrue(meta["weights_verified"])
        aim_bytes = Path(meta["aim_path"]).read_bytes()
        self.assertNotIn(b"\r\n", aim_bytes)
        self.assertEqual(hashlib.sha256(aim_bytes).hexdigest(), meta["aim_source_sha256"])
        # Strict .safetensors round-trip validation
        hdr, tensors = hbe.read_safetensors(meta["safetensors_path"])
        self.assertEqual(hdr["__metadata__"]["storage_dtype"], meta["storage_dtype"])
        self.assertGreater(len(tensors), 0)
        for t_dt, _ in tensors.values():
            if t_dt not in ("I64", "I32"):
                self.assertEqual(t_dt, meta["storage_dtype"])

    def _assert_ort_matches_ref(self, meta: dict, ref: dict[str, np.ndarray], tol: float = 3e-5) -> None:
        self._assert_artifacts_clean(meta)
        for opt in (ort.GraphOptimizationLevel.ORT_ENABLE_ALL, ort.GraphOptimizationLevel.ORT_DISABLE_ALL):
            got = hbe.run_ort_block(meta["onnx_path"], self.x, self.pos, self.mask, opt_level=opt)
            for key in ("y_out", "attn_out", "ffn_out"):
                err = float(np.max(np.abs(got[key] - ref[key])))
                self.assertLess(err, tol, msg=f"Mismatch on {key} ({meta['storage_dtype']}, {opt}): max_abs={err}")

    def test_01_baseline_block_parity_f32_and_bf16(self) -> None:
        for dt in ("F32", "BF16"):
            with tempfile.TemporaryDirectory() as td:
                meta = hbe.compile_hybrid_block(
                    td,
                    name=f"base_{dt.lower()}",
                    weights=self.weights,
                    seq_len=self.T,
                    n_heads=self.n_heads,
                    n_kv=self.n_kv,
                    storage_dtype=dt,
                )
                ref = hbe.eval_block_reference(
                    self.weights,
                    self.x,
                    pos=self.pos,
                    causal_mask=self.mask,
                    n_heads=self.n_heads,
                    n_kv=self.n_kv,
                    weight_dtype=dt,
                )
                self._assert_ort_matches_ref(meta, ref)
                self.assertEqual(meta["q_heads_kept"], self.n_heads)
                self.assertEqual(meta["o_slots_kept"], self.n_heads)

    def test_02_active_pos0_bias_f32_and_bf16(self) -> None:
        m2 = self.rng.standard_normal(self.d).astype(np.float32) * 0.2
        m5 = self.rng.standard_normal(self.d).astype(np.float32) * 0.2
        for dt in ("F32", "BF16"):
            with tempfile.TemporaryDirectory() as td:
                meta = hbe.compile_hybrid_block(
                    td,
                    name=f"const_{dt.lower()}",
                    weights=self.weights,
                    seq_len=self.T,
                    n_heads=self.n_heads,
                    n_kv=self.n_kv,
                    const_heads={2: m2, 5: m5},
                    storage_dtype=dt,
                )
                ref = hbe.eval_block_reference(
                    self.weights,
                    self.x,
                    pos=self.pos,
                    causal_mask=self.mask,
                    n_heads=self.n_heads,
                    n_kv=self.n_kv,
                    const_heads={2: m2, 5: m5},
                    weight_dtype=dt,
                )
                self._assert_ort_matches_ref(meta, ref)
                self.assertEqual(meta["q_heads_kept"], self.n_heads - 2)
                self.assertEqual(meta["o_slots_kept"], self.n_heads - 2)

    def test_03_sparse_prev_selector_and_differential_gqa(self) -> None:
        w = {k: v.copy() for k, v in self.weights.items()}
        lam = 0.75
        o_h3 = w["w_o"][3 * self.d_h : 4 * self.d_h, :].copy()
        w["w_o"][4 * self.d_h : 5 * self.d_h, :] = (-lam * o_h3).astype(np.float32)

        # Differential GQA exact parity with unmodified full baseline
        ref_full = hbe.eval_block_reference(
            w, self.x, pos=self.pos, causal_mask=self.mask, n_heads=self.n_heads, n_kv=self.n_kv
        )
        with tempfile.TemporaryDirectory() as td:
            meta_diff = hbe.compile_hybrid_block(
                td,
                name="diff_blk",
                weights=w,
                seq_len=self.T,
                n_heads=self.n_heads,
                n_kv=self.n_kv,
                diff_pairs=[{"h1": 3, "h2": 4, "lam": lam, "o_diff": o_h3}],
            )
            self._assert_ort_matches_ref(meta_diff, ref_full)
            self.assertEqual(meta_diff["o_slots_kept"], self.n_heads - 1)

        # Sparse prev selector isolates lag-1 and pos0 == pos1 identity
        w_iso = {k: v.copy() for k, v in self.weights.items()}
        for h in range(self.n_heads):
            if h != 1:
                w_iso["w_o"][h * self.d_h : (h + 1) * self.d_h, :] = 0.0
        with tempfile.TemporaryDirectory() as td:
            meta_prev = hbe.compile_hybrid_block(
                td,
                name="prev_blk",
                weights=w_iso,
                seq_len=self.T,
                n_heads=self.n_heads,
                n_kv=self.n_kv,
                prev_heads=[1],
            )
            ref_prev = hbe.eval_block_reference(
                w_iso, self.x, pos=self.pos, causal_mask=self.mask,
                n_heads=self.n_heads, n_kv=self.n_kv, prev_heads=[1],
            )
            self._assert_ort_matches_ref(meta_prev, ref_prev)
            got = hbe.run_ort_block(meta_prev["onnx_path"], self.x, self.pos, self.mask)
            self.assertLess(float(np.max(np.abs(got["attn_out"][0] - got["attn_out"][1]))), 1e-6)
            self.assertGreater(float(np.linalg.norm(got["attn_out"][2] - got["attn_out"][1])), 1e-4)

    def test_04_multilayer_hybrid_stack_f32_and_bf16_and_determinism(self) -> None:
        """Compile a 4-layer Attention+FFN hybrid stack (active_pos0 + pos0_beacon + piecewise_rank2 + diff_gqa)."""
        w0 = hbe.make_synthetic_block_weights(self.d, self.H, self.n_heads, self.n_kv, seed=101)
        w1 = hbe.make_synthetic_block_weights(self.d, self.H, self.n_heads, self.n_kv, seed=102)
        w2 = hbe.make_synthetic_block_weights(self.d, self.H, self.n_heads, self.n_kv, seed=103)
        w3 = hbe.make_synthetic_block_weights(self.d, self.H, self.n_heads, self.n_kv, seed=104)

        layers_spec = [
            {
                "weights": w0,
                "const_heads": {5: self.rng.standard_normal(self.d).astype(np.float32) * 0.15},
            },
            {
                "weights": w1,
                "prev_heads": [1],
                "ffn_group_s": list(range(8)),
                "ffn_rule": {
                    "family": "pos0_beacon_branch",
                    "c_0": self.rng.standard_normal(self.d).astype(np.float32) * 0.8,
                    "c_rest": self.rng.standard_normal(self.d).astype(np.float32) * 0.05,
                },
            },
            {
                "weights": w2,
                "ffn_group_s": list(range(12)),
                "ffn_rule": {
                    "family": "piecewise_rank2",
                    "u": self.rng.standard_normal(self.d).astype(np.float32),
                    "tau": 0.05,
                    "c_lo": self.rng.standard_normal(self.d).astype(np.float32) * 0.1,
                    "v_lo": self.rng.standard_normal((self.d, 2)).astype(np.float32) * 0.1,
                    "u_lo": self.rng.standard_normal((2, self.d)).astype(np.float32) * 0.1,
                    "c_hi": self.rng.standard_normal(self.d).astype(np.float32) * 0.1,
                    "v_hi": self.rng.standard_normal((self.d, 2)).astype(np.float32) * 0.1,
                    "u_hi": self.rng.standard_normal((2, self.d)).astype(np.float32) * 0.1,
                },
            },
            {
                "weights": w3,
                "const_heads": {2: self.rng.standard_normal(self.d).astype(np.float32) * 0.1},
                "diff_pairs": [{
                    "h1": 3,
                    "h2": 4,
                    "lam": 0.85,
                    "o_diff": w3["w_o"][3 * self.d_h : 4 * self.d_h, :].copy(),
                    "c_pair": self.rng.standard_normal(self.d).astype(np.float32) * 0.05,
                }],
                "ffn_group_s": [0, 2, 4, 6],
                "ffn_rule": {
                    "family": "pos0_beacon_branch",
                    "c_0": self.rng.standard_normal(self.d).astype(np.float32) * 0.5,
                    "c_rest": self.rng.standard_normal(self.d).astype(np.float32) * 0.02,
                    "w_0": self.rng.standard_normal(self.d).astype(np.float32) * 0.1,
                    "v_0": self.rng.standard_normal(self.d).astype(np.float32) * 0.1,
                },
            },
        ]

        for dt in ("F32", "BF16"):
            ref = hbe.eval_stack_reference(
                layers_spec,
                self.x,
                pos=self.pos,
                causal_mask=self.mask,
                n_heads=self.n_heads,
                n_kv=self.n_kv,
                weight_dtype=dt,
            )
            with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
                m1 = hbe.compile_hybrid_stack(
                    td1,
                    name=f"stack4_{dt.lower()}",
                    layers_spec=layers_spec,
                    seq_len=self.T,
                    n_heads=self.n_heads,
                    n_kv=self.n_kv,
                    storage_dtype=dt,
                )
                m2 = hbe.compile_hybrid_stack(
                    td2,
                    name=f"stack4_{dt.lower()}",
                    layers_spec=layers_spec,
                    seq_len=self.T,
                    n_heads=self.n_heads,
                    n_kv=self.n_kv,
                    storage_dtype=dt,
                )
                self._assert_ort_matches_ref(m1, ref, tol=5e-5)
                self.assertEqual(m1["n_layers"], 4)
                self.assertEqual(m1["q_heads_kept"], [5, 5, 6, 5])
                self.assertEqual(m1["o_slots_kept"], [5, 6, 6, 4])
                # Bit-exact determinism across independent runs
                self.assertEqual(m1["safetensors_sha256"], m2["safetensors_sha256"])
                self.assertEqual(m1["aimdata_sha256"], m2["aimdata_sha256"])
                self.assertEqual(m1["aim_source_sha256"], m2["aim_source_sha256"])
                self.assertEqual(m1["onnx_sha256"], m2["onnx_sha256"])

    def test_05_bf16_rne_tie_to_even_and_post_cast_finiteness_zero_orphans(self) -> None:
        # Exact IEEE-754 RNE tie-to-even checks for BF16:
        # 1.0 + 2^-8 (exact midpoint between 0x3F80 (even) and 0x3F81 (odd)) -> rounds to even 0x3F80
        # 1.0 + 2^-7 + 2^-8 (midpoint between 0x3F81 (odd) and 0x3F82 (even)) -> rounds to even 0x3F82
        v_even_tie = np.array([1.0 + 2.0 ** -8], dtype=np.float32)
        v_odd_tie = np.array([1.0 + 2.0 ** -7 + 2.0 ** -8], dtype=np.float32)
        self.assertEqual(int(hbe.f32_to_bf16_bits(v_even_tie)[0]), 0x3F80)
        self.assertEqual(int(hbe.f32_to_bf16_bits(v_odd_tie)[0]), 0x3F82)

        # Post-cast finiteness: NaN, +Inf, -Inf, 1e39 (FP32 overflow) rejected with ZERO orphan files
        with tempfile.TemporaryDirectory() as td:
            out_sub = Path(td) / "must_stay_empty"
            for bad_val in (float("nan"), float("inf"), float("-inf"), 1e39):
                w_bad = {k: v.copy() for k, v in self.weights.items()}
                w_bad["w_gate"] = w_bad["w_gate"].astype(np.float64)
                w_bad["w_gate"][0, 0] = bad_val
                for dt in ("F32", "BF16"):
                    with self.assertRaises(ValueError, msg=(bad_val, dt)):
                        hbe.compile_hybrid_block(
                            out_sub,
                            name="bad_w",
                            weights=w_bad,
                            seq_len=self.T,
                            n_heads=self.n_heads,
                            n_kv=self.n_kv,
                            storage_dtype=dt,
                        )
                # Also reject non-finite / 1e39 inside surgical rule & const_heads
                with self.assertRaises(ValueError, msg=("const", bad_val)):
                    hbe.compile_hybrid_block(
                        out_sub,
                        name="bad_const",
                        weights=self.weights,
                        seq_len=self.T,
                        n_heads=self.n_heads,
                        n_kv=self.n_kv,
                        const_heads={0: np.full(self.d, bad_val, dtype=np.float64)},
                    )
                with self.assertRaises(ValueError, msg=("ffn_rule", bad_val)):
                    hbe.compile_hybrid_block(
                        out_sub,
                        name="bad_ffn",
                        weights=self.weights,
                        seq_len=self.T,
                        n_heads=self.n_heads,
                        n_kv=self.n_kv,
                        ffn_group_s=[0, 1],
                        ffn_rule={
                            "family": "pos0_beacon_branch",
                            "c_0": np.full(self.d, bad_val, dtype=np.float64),
                            "c_rest": np.zeros(self.d, dtype=np.float64),
                        },
                    )
            # BF16-specific RNE overflow: 3.398e38 is finite in FP32, overflows to +Inf in BF16!
            w_bf16_ovf = {k: v.copy() for k, v in self.weights.items()}
            w_bf16_ovf["w_up"][0, 0] = np.float32(3.398e38)
            with self.assertRaises(ValueError):
                hbe.compile_hybrid_block(
                    out_sub,
                    name="bf16_ovf",
                    weights=w_bf16_ovf,
                    seq_len=self.T,
                    n_heads=self.n_heads,
                    n_kv=self.n_kv,
                    storage_dtype="BF16",
                )
            # Zero orphan files or directories created
            self.assertFalse(out_sub.exists())

    def test_06_overwrite_false_and_input_validation_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # First export succeeds
            m1 = hbe.compile_hybrid_block(
                td, name="guarded_blk", weights=self.weights,
                seq_len=self.T, n_heads=self.n_heads, n_kv=self.n_kv, overwrite=False,
            )
            orig_onnx = Path(m1["onnx_path"]).read_bytes()
            # Second export with overwrite=False MUST raise FileExistsError and preserve existing files
            with self.assertRaises(FileExistsError):
                hbe.compile_hybrid_block(
                    td, name="guarded_blk", weights=self.weights,
                    seq_len=self.T, n_heads=self.n_heads, n_kv=self.n_kv, overwrite=False,
                )
            self.assertEqual(Path(m1["onnx_path"]).read_bytes(), orig_onnx)
            # overwrite=True succeeds cleanly
            m2 = hbe.compile_hybrid_block(
                td, name="guarded_blk", weights=self.weights,
                seq_len=self.T, n_heads=self.n_heads, n_kv=self.n_kv, overwrite=True,
            )
            self.assertEqual(m1["onnx_sha256"], m2["onnx_sha256"])

        # Structural negative guards leave zero orphan files
        with tempfile.TemporaryDirectory() as td:
            sub = Path(td) / "clean"
            # Reserved identifier / bad name
            for bad_name in ("net", "bad name", "123abc", ""):
                with self.assertRaises(ValueError):
                    hbe.compile_hybrid_block(
                        sub, name=bad_name, weights=self.weights,
                        seq_len=self.T, n_heads=self.n_heads, n_kv=self.n_kv,
                    )
            # Negative / out-of-range / bool head indices & cross-KV-group diff_pairs
            with self.assertRaises(ValueError):
                hbe.compile_hybrid_block(
                    sub, name="neg_head", weights=self.weights,
                    seq_len=self.T, n_heads=self.n_heads, n_kv=self.n_kv, prev_heads=[-1],
                )
            with self.assertRaises(ValueError):
                hbe.compile_hybrid_block(
                    sub, name="cross_kv", weights=self.weights,
                    seq_len=self.T, n_heads=self.n_heads, n_kv=self.n_kv,
                    diff_pairs=[{"h1": 2, "h2": 3, "lam": 0.5, "o_diff": np.zeros((self.d_h, self.d))}],
                )
            # Overlapping head assignments
            with self.assertRaises(ValueError):
                hbe.compile_hybrid_block(
                    sub, name="overlap_h", weights=self.weights,
                    seq_len=self.T, n_heads=self.n_heads, n_kv=self.n_kv,
                    const_heads={1: np.zeros(self.d)}, prev_heads=[1],
                )
            # Invalid ffn_group_s
            for bad_s in ([-1, 0], [0, 0], [self.H], list(range(self.H))):
                with self.assertRaises(ValueError):
                    hbe.compile_hybrid_block(
                        sub, name="bad_s", weights=self.weights,
                        seq_len=self.T, n_heads=self.n_heads, n_kv=self.n_kv,
                        ffn_group_s=bad_s, ffn_rule={"family": "constant", "mu": np.zeros(self.d)},
                    )
            self.assertFalse(sub.exists())

    def test_07_exact_serialized_byte_audit_smollm2_scale_bf16_and_f32(self) -> None:
        """Exact physical `.safetensors` + `.onnx` byte deltas on synthetic SmolLM2-135M dims."""
        with tempfile.TemporaryDirectory() as td:
            audit_bf16 = hbe.audit_serialized_bytes_smollm2_scale(td, storage_dtype="BF16")
            audit_f32 = hbe.audit_serialized_bytes_smollm2_scale(td, storage_dtype="F32")

            # Every single layer matches closed-form analytical payload delta to the EXACT byte (0 B diff!)
            for audit in (audit_bf16, audit_f32):
                self.assertTrue(audit["S3_total"]["all_analytical_exact"])
                self.assertTrue(audit["S_expanded_total"]["all_analytical_exact"])
                self.assertEqual(
                    audit["S3_total"]["delta_safetensors_payload_bytes"],
                    audit["S3_total"]["analytical_payload_delta_bytes"],
                )
                self.assertEqual(
                    audit["S_expanded_total"]["delta_safetensors_payload_bytes"],
                    audit["S_expanded_total"]["analytical_payload_delta_bytes"],
                )

            # Exact 2x FP32-vs-BF16 raw payload ratio
            self.assertEqual(
                audit_f32["S3_total"]["delta_safetensors_payload_bytes"],
                2 * audit_bf16["S3_total"]["delta_safetensors_payload_bytes"],
            )
            self.assertEqual(
                audit_f32["S_expanded_total"]["delta_safetensors_payload_bytes"],
                2 * audit_bf16["S_expanded_total"]["delta_safetensors_payload_bytes"],
            )

            # Physical serialized net byte savings check (BF16 S3 > 588 KB, S_expanded > 955 KB)
            s3_b = audit_bf16["S3_total"]
            exp_b = audit_bf16["S_expanded_total"]
            self.assertGreater(s3_b["delta_safetensors_bytes"], 588_000)
            self.assertGreater(s3_b["delta_safetensors_plus_graph_bytes"], 588_000)
            self.assertGreater(s3_b["delta_onnx_bytes"], 588_000)
            self.assertGreater(exp_b["delta_safetensors_bytes"], 955_000)
            self.assertGreater(exp_b["delta_onnx_bytes"], 955_000)
            self.assertGreater(audit_f32["S3_total"]["delta_onnx_bytes"], 1_175_000)

    def test_08_causal_where_neg_inf_prefix_invariance_under_huge_logits(self) -> None:
        """Finite logits spanning [-2.5e9, +2.5e9] must keep prefix outputs bit-identical under suffix edits."""
        seq_len = 8
        prefix_k = 4
        d, H, n_heads, n_kv = 16, 32, 4, 2
        d_h = d // n_heads
        rng = np.random.default_rng(20270801)

        def _make_huge_layer(seed: int, with_diff: bool) -> dict:
            r = np.random.default_rng(seed)
            w = hbe.make_synthetic_block_weights(d=d, H=H, n_heads=n_heads, n_kv=n_kv, seed=seed)
            # Deterministic huge-logit construction: align dim 0 of rms1_w, W_Q, W_K so that
            # on row i=1 allowed keys (j=0,1) yield ~-2.5e9 and future keys (j=2,3) yield ~+2.5e9
            # in the very same row (breaking any additive -1e9 mask!).
            w["rms1_w"] = np.ones(d, dtype=np.float32)
            w["w_q"] = np.zeros((d, n_heads * d_h), dtype=np.float32)
            w["w_k"] = np.zeros((d, n_kv * d_h), dtype=np.float32)
            # sqrt(d_h) = sqrt(8) ~= 2.828427; rms_norm(e_0 * sqrt(d)) -> e_0 * sqrt(d) (norm = 1, entry 0 = sqrt(d)=4)
            # With q_val = 2.5e4 * sqrt(d_h) / 4 and k_val = 2.5e4 / 4 * 4 = ... simpler: scale directly
            q_scale = np.float32(5.0e4 * np.sqrt(d_h) / d)
            k_scale = np.float32(5.0e4 / d)
            for h_i in range(n_heads):
                w["w_q"][0, h_i * d_h] = q_scale
            for kv_i in range(n_kv):
                w["w_k"][0, kv_i * d_h] = k_scale
            diff_pairs = []
            if with_diff:
                diff_pairs = [{
                    "h1": 0,
                    "h2": 1,
                    "lam": 0.5,
                    "o_diff": r.normal(0.0, 0.05, size=(d_h, d)).astype(np.float32),
                    "c_pair": None,
                }]
            return {
                "weights": w,
                "diff_pairs": diff_pairs,
            }

        # Deterministic inputs: positions 0,1 have x[:,0] = -1 (so rms_norm[:,0] = -sqrt(d)),
        # except query row i=1 has x[1,0] = +1? Wait: if x[0,0]=-1, x[1,0]=-1, x[2:,0]=+1, then
        # for row 1 with q = -1? No: put q along dim 1 (+1 on row 1) and k along dim 0 (-1 on j<=1, +1 on j>=2)!
        x_a = np.zeros((seq_len, d), dtype=np.float32)
        x_a[:, 2:] = rng.normal(0.0, 0.05, size=(seq_len, d - 2)).astype(np.float32)
        x_a[:prefix_k, 0] = -1.0   # allowed keys j=0,1 -> negative
        x_a[prefix_k:, 0] = 1.0    # future keys j=2,3,4,5 -> positive
        x_a[:, 1] = 1.0            # all query rows positive along dim 1
        x_b = x_a.copy()
        # Wildly perturb suffix positions [prefix_k:] (including values and future keys)
        x_b[prefix_k:, 0] = 10.0
        x_b[prefix_k:, 2:] = -50.0 * x_a[prefix_k:, 2:] + rng.normal(0.0, 20.0, size=(seq_len - prefix_k, d - 2)).astype(np.float32)
        pos = np.arange(seq_len, dtype=np.int64)
        mask = hbe.make_causal_mask(seq_len)
        zero_mask = np.zeros((seq_len, seq_len), dtype=np.float32)
        self.assertTrue(np.all(np.isneginf(mask[np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)])))

        for dtype in ("F32", "BF16"):
            layers_spec = [_make_huge_layer(801, with_diff=False), _make_huge_layer(802, with_diff=True)]
            # Re-bind W_Q to read dim 1 (positive) and W_K to read dim 0 (-1 on allowed, +1 on future)
            for lspec in layers_spec:
                w = lspec["weights"]
                w["w_q"][:, :] = np.float32(0.0)
                w["w_k"][:, :] = np.float32(0.0)
                for h_i in range(n_heads):
                    w["w_q"][1, h_i * d_h] = np.float32(2.5e4)
                for kv_i in range(n_kv):
                    w["w_k"][0, kv_i * d_h] = np.float32(2.5e4)
                if dtype == "BF16":
                    # Ensure exact BF16-representable values still produce ~+/-2.5e9
                    w["w_q"] = hbe.bf16_bits_to_f32(hbe.f32_to_bf16_bits(w["w_q"]))
                    w["w_k"] = hbe.bf16_bits_to_f32(hbe.f32_to_bf16_bits(w["w_k"]))

            # Verify deterministically in the VERY SAME ROW (row prefix_k - 1):
            # allowed keys (j < prefix_k) <= -2.0e9 AND future keys (j >= prefix_k) >= +2.0e9
            q0 = hbe._rms_norm_np(x_a, layers_spec[0]["weights"]["rms1_w"]) @ layers_spec[0]["weights"]["w_q"][:, :d_h]
            k0 = hbe._rms_norm_np(x_a, layers_spec[0]["weights"]["rms1_w"]) @ layers_spec[0]["weights"]["w_k"][:, :d_h]
            raw_logits = (q0 @ k0.T) / np.float32(np.sqrt(d_h))
            self.assertTrue(np.all(np.isfinite(raw_logits)))
            row_chk = prefix_k - 1
            self.assertTrue(bool(np.all(raw_logits[row_chk, :prefix_k] < -2.0e9)))
            self.assertTrue(bool(np.all(raw_logits[row_chk, prefix_k:] > 2.0e9)))

            with tempfile.TemporaryDirectory() as td:
                res = hbe.compile_hybrid_stack(
                    td,
                    name=f"huge_causal_{dtype.lower()}",
                    layers_spec=layers_spec,
                    seq_len=seq_len,
                    n_heads=n_heads,
                    n_kv=n_kv,
                    storage_dtype=dtype,
                )
                ort_a = hbe.run_ort_block(res["onnx_path"], x_a, pos, mask)
                ort_b = hbe.run_ort_block(res["onnx_path"], x_b, pos, mask)
                np_a = hbe.eval_stack_reference(
                    layers_spec, x_a, pos=pos, causal_mask=mask, n_heads=n_heads, n_kv=n_kv, weight_dtype=dtype
                )
                np_b = hbe.eval_stack_reference(
                    layers_spec, x_b, pos=pos, causal_mask=mask, n_heads=n_heads, n_kv=n_kv, weight_dtype=dtype
                )

                # All-zeros causal_mask MUST stay strictly causal in BOTH ORT and NumPy (F32 & BF16)
                ort_a_zm = hbe.run_ort_block(res["onnx_path"], x_a, pos, zero_mask)
                ort_b_zm = hbe.run_ort_block(res["onnx_path"], x_b, pos, zero_mask)
                np_a_zm = hbe.eval_stack_reference(
                    layers_spec, x_a, pos=pos, causal_mask=zero_mask, n_heads=n_heads, n_kv=n_kv, weight_dtype=dtype
                )
                np_b_zm = hbe.eval_stack_reference(
                    layers_spec, x_b, pos=pos, causal_mask=zero_mask, n_heads=n_heads, n_kv=n_kv, weight_dtype=dtype
                )

                for out_k in ("y_out", "attn_out", "ffn_out"):
                    self.assertTrue(np.all(np.isfinite(ort_a[out_k])))
                    self.assertTrue(np.all(np.isfinite(ort_b[out_k])))
                    self.assertTrue(np.array_equal(ort_a[out_k][:prefix_k], ort_b[out_k][:prefix_k]))
                    self.assertTrue(np.array_equal(ort_a_zm[out_k][:prefix_k], ort_b_zm[out_k][:prefix_k]))
                    self.assertTrue(np.array_equal(ort_a[out_k][:prefix_k], ort_a_zm[out_k][:prefix_k]))
                    self.assertTrue(np.array_equal(np_a[out_k][:prefix_k], np_b[out_k][:prefix_k]))
                    self.assertTrue(np.array_equal(np_a_zm[out_k][:prefix_k], np_b_zm[out_k][:prefix_k]))
                    max_diff = float(np.max(np.abs(ort_a[out_k][:prefix_k] - np_a[out_k][:prefix_k])))
                    self.assertLess(max_diff, 5e-5)

                # Explicit refusal contract for an all-(-inf) row in BOTH ORT and NumPy
                all_neg_mask = np.full((seq_len, seq_len), -1.0, dtype=np.float32)
                with self.assertRaises(ValueError):
                    hbe.run_ort_block(res["onnx_path"], x_a, pos, all_neg_mask)
                with self.assertRaises(ValueError):
                    hbe.eval_stack_reference(
                        layers_spec, x_a, pos=pos, causal_mask=all_neg_mask, n_heads=n_heads, n_kv=n_kv, weight_dtype=dtype
                    )

        with self.assertRaises(ValueError):
            hbe._softmax_np(np.array([[-np.inf, -np.inf], [0.0, -np.inf]], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
