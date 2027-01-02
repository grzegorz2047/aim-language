"""Comprehensive unittest suite for ffn_attn_bridge.py (Track D Wave 2)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import ffn_attn_bridge as fab
import attn_proportions as ap

CODEX_DEBUGGER_ROOT = Path(os.environ.get("AIM_DEBUGGER_ROOT", "").strip() or "__missing_optional_archive__")


class TestMathIdentities(unittest.TestCase):
    def test_triangle_norm_ratio_bounds_and_stewart_identity(self) -> None:
        rng = np.random.default_rng(3206)
        for _ in range(200):
            a0 = float(rng.uniform(0.05, 0.999))
            ov0 = rng.normal(size=32) * float(rng.choice([0.02, 0.3, 1.5, 4.0]))
            r_vec = rng.normal(size=32) * float(rng.uniform(0.1, 2.0))
            oz = a0 * ov0 + r_vec
            norm_oz = float(np.linalg.norm(oz))
            rho_o = float(np.linalg.norm(ov0)) / norm_oz
            rel_first = float(np.linalg.norm(ov0 - oz)) / norm_oz

            lo, hi = fab.triangle_norm_ratio_bounds(rel_first)
            self.assertLessEqual(lo, rho_o + 1e-12)
            self.assertLessEqual(rho_o, hi + 1e-12)

            actual_non0_share = float(np.dot(r_vec, r_vec)) / (norm_oz * norm_oz)
            stewart_share = fab.stewart_non0_energy_share(a0, rho_o, rel_first)
            self.assertAlmostEqual(stewart_share, actual_non0_share, places=12)

        with self.assertRaises(ValueError):
            fab.triangle_norm_ratio_bounds(-0.1)
        with self.assertRaises(ValueError):
            fab.stewart_non0_energy_share(1.5, 1.0, 0.5)

    def test_synthetic_30layer_bridge_classify_and_shuffled_csv(self) -> None:
        # 1) Shuffled CSV indexing by head identifier L{l}.H{h} (and duplicate/missing rejection)
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "pilot_shuffled.csv"
            rows = []
            for L in range(fab.N_LAYERS):
                for h in range(fab.HEADS_PER_LAYER):
                    dom = "first" if (L >= 12 and h == 0) else "lag1"
                    rows.append((f"L{L}.H{h}", f"0.80 * {dom} + 0.20 * self"))
            # Write in reversed order
            lines = ["glowica,regula_B"] + [f"{g},{r}" for g, r in reversed(rows)]
            csv_p.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
            parsed = fab._parse_strongest_b_component(csv_p)
            self.assertEqual(len(parsed), 270)
            self.assertEqual(parsed[0], "lag1")
            self.assertEqual(parsed[12 * 9 + 0], "first")
            self.assertEqual(parsed[12 * 9 + 1], "lag1")

            # Duplicate head rejected
            dup_p = Path(td) / "dup.csv"
            dup_lines = ["glowica,regula_B", "L0.H0,1.0 * first", "L0.H0,1.0 * lag1"]
            dup_p.write_bytes(("\n".join(dup_lines) + "\n").encode("utf-8"))
            with self.assertRaises(ValueError):
                fab._parse_strongest_b_component(dup_p)

        # 2) Pure-synthetic 30-layer x 9-head bundle exercises build_30layer_bridge & classify_270_heads
        sparsity = []
        for L in range(fab.N_LAYERS):
            is_mega = 12 <= L <= 27
            sparsity.append({
                "pre_mlp_resid_norm": {"pos0_mean": 20000.0 if is_mega else 150.0, "pos_ge1_mean": 100.0},
                "mlp_write_norm": {"pos0_mean": 20000.0 if L == 11 else 50.0, "pos_ge1_mean": 30.0},
                "post_rmsnorm_x_norm": {"pos0_mean": 0.12 if is_mega else 1.5, "pos_ge1_mean": 1.0},
                "pre_mlp_inv_rms": {"pos0_mean": 1e-4 if is_mega else 1e-2},
            })
        first_mass = np.full((270, 6), 0.10, dtype=np.float64)
        first_after_o = np.full((270, 6), 0.90, dtype=np.float64)
        strongest_before_o = np.full((270, 6), 0.50, dtype=np.float64)
        fits = np.full((270, 6, 5, 6), 0.60, dtype=np.float64)
        wins = np.zeros((270, 6, 4), dtype=np.int64)
        min_k = np.full((270, 6), 8, dtype=np.int64)

        # Bucket 1: active_pos0_bias -> L18.H8 (1 head)
        first_mass[18 * 9 + 8] = 0.99
        first_after_o[18 * 9 + 8] = 0.05
        # Bucket 2: early_v_subspace_rescue -> L0.H0, L1.H0 (2 heads)
        fits[0, :, 0, 5] = 0.10
        fits[9, :, 0, 5] = 0.10
        # Bucket 3: sparse_lag_pointer -> L16.H0 (1 head)
        fits[16 * 9 + 0, :, 0, 4] = 0.12
        # Bucket 4: noop_pos0_beacon_sink -> L18.H6, L23.H0 (2 heads)
        first_mass[18 * 9 + 6] = 0.85
        first_mass[23 * 9 + 0] = 0.85
        # Remaining 264 heads -> contextual_open

        bundle = {
            "report": {"all_layers_sparsity": sparsity},
            "first_mass": first_mass,
            "first_after_o": first_after_o,
            "strongest_before_o": strongest_before_o,
            "strongest_b_name": ["first" if i >= 12 * 9 else "lag1" for i in range(270)],
            "fits": fits,
            "wins": wins,
            "min_k_dyn": min_k,
        }
        bridge = fab.build_30layer_bridge(bundle)
        self.assertEqual(len(bridge["layers"]), 30)
        self.assertEqual(bridge["layers"][11]["phase"], "mega_beacon_writer")
        cls = fab.classify_270_heads(bundle)
        self.assertEqual(cls["total"], 270)
        self.assertEqual(cls["counts"], {
            fab.BUCKET_ACTIVE_BIAS: 1,
            fab.BUCKET_EARLY_V_RESCUE: 2,
            fab.BUCKET_SPARSE_LAG: 1,
            fab.BUCKET_NOOP_SINK: 2,
            fab.BUCKET_CONTEXTUAL_OPEN: 264,
        })


class TestReal30LayerBridgeAndBuckets(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.archives_present = all(
            p.exists()
            for p in (
                fab.DEFAULT_REPORT_PATH,
                fab.DEFAULT_ADDRESSES_PATH,
                fab.DEFAULT_DYNAMIC_PATH,
                fab.DEFAULT_LIMITS_PATH,
                fab.DEFAULT_CONTRASTS_PATH,
                fab.DEFAULT_PILOT_CSV_PATH,
            )
        )
        if cls.archives_present:
            cls.bundle = fab.load_archive_bundle()
            cls.bridge = fab.build_30layer_bridge(cls.bundle)
            cls.classification = fab.classify_270_heads(cls.bundle)

    def test_30layer_bridge_reproduces_beacon_landmarks_and_correlations(self) -> None:
        if not self.archives_present:
            self.skipTest("Read-only archives not present")

        # Verify pinned SHA-256 digests of primary archives
        self.assertEqual(
            self.bundle["hashes"]["addresses"],
            "90937082eec8c289b0d497e39e098b4d448c5531b342f74463371dec808438e2",
        )
        self.assertEqual(
            self.bundle["hashes"]["dynamic"],
            "d5c2a7e36cd3bb9c63a0961df51bb58f5159477d8837244ba4acde45c6012842",
        )
        self.assertEqual(
            self.bundle["hashes"]["limits"],
            "3d3590f2d7d4641f0f4284c7ef4be4db0e03a6044daf54b395869408d4891da3",
        )

        layers = self.bridge["layers"]
        self.assertEqual(len(layers), 30)
        lm = self.bridge["landmarks"]

        # Confirm transition jump: L11 0.28% -> L12 42.28%, L28 64.99% -> L29 49.77%
        self.assertAlmostEqual(lm["L11_first_attn_mean"], 0.0028, places=4)
        self.assertAlmostEqual(lm["L12_first_attn_mean"], 0.4228, places=3)
        self.assertAlmostEqual(lm["L28_first_attn_mean"], 0.6499, places=4)
        self.assertAlmostEqual(lm["L29_first_attn_mean"], 0.4977, places=4)

        # Confirm FFN L11 -> L28 beacon norms from REPORT.json
        self.assertAlmostEqual(lm["L11_resid_pos0"], 165.9, places=1)
        self.assertAlmostEqual(lm["L11_mlp_pos0"], 24428.0, places=0)
        self.assertAlmostEqual(lm["L12_resid_pos0"], 24446.0, places=0)
        self.assertAlmostEqual(lm["L28_mlp_pos0"], 15606.0, places=0)
        self.assertAlmostEqual(lm["L29_resid_pos0"], 8846.5, places=1)

        # Confirm RMSNorm pos0 collapse across L11 -> L12 -> L23
        self.assertGreater(lm["L11_post_rms_ratio"], 1.5)
        self.assertLess(lm["L12_post_rms_ratio"], 0.15)
        self.assertLess(lm["L23_post_rms_ratio"], 0.15)
        # And sudden jump back at L28-L29 to fire the cancellers
        self.assertGreater(layers[28]["post_rms_ratio"], 2.0)
        self.assertGreater(layers[29]["post_rms_ratio"], 3.0)

        # Confirm Mini-Beacon #1 (L02 writer -> L03..L08 plateau -> L09 canceller)
        self.assertGreater(layers[2]["mlp_pos0"], 500.0)
        for L in range(3, 9):
            self.assertGreater(layers[L]["resid_pos0"], 750.0)
            self.assertGreater(layers[L]["first_attn_mean"], 0.15)
        self.assertGreater(layers[9]["mlp_pos0"], 500.0)
        self.assertLess(layers[10]["resid_pos0"], 200.0)
        self.assertLess(layers[10]["first_attn_mean"], 0.04)

        # Confirm post-O triangle lower-bound collapse L11 -> L12 -> L23
        self.assertGreater(lm["L11_post_o_rho_lo_med"], 1.5)
        self.assertLess(lm["L12_post_o_rho_lo_med"], 0.35)
        self.assertLess(lm["L23_post_o_rho_lo_med"], 0.05)

        # Confirm L18.H6 (no-op sink) vs L18.H8 (constant bias)
        self.assertGreater(lm["L18_H6"]["first_attn_mean"], 0.88)
        self.assertGreater(lm["L18_H6"]["first_after_o_med"], 1.0)
        self.assertGreater(lm["L18_H6"]["base_a2o_max"], 0.60)
        self.assertGreater(lm["L18_H8"]["first_attn_mean"], 0.999)
        self.assertLess(lm["L18_H8"]["first_after_o_range"][1], 0.035)
        self.assertLess(lm["L18_H8"]["base_a2o_max"], 0.02)

        # Strong positive correlation between beacon log-norm and j=0 attention mass
        self.assertGreater(self.bridge["correlations"]["r_log_resid_pos0_vs_first_attn"], 0.85)
        self.assertGreater(self.bridge["correlations"]["r_log_resid_ratio_vs_first_attn"], 0.80)

    def test_270_head_buckets_partition_and_landmarks(self) -> None:
        if not self.archives_present:
            self.skipTest("Read-only archives not present")

        cls = self.classification
        self.assertEqual(cls["total"], 270)
        self.assertEqual(sum(cls["counts"].values()), 270)
        # Verify disjointness
        all_listed = [h for lst in cls["by_bucket"].values() for h in lst]
        self.assertEqual(len(all_listed), 270)
        self.assertEqual(len(set(all_listed)), 270)

        # Exact expected bucket counts & landmark memberships
        self.assertEqual(
            cls["counts"],
            {
                fab.BUCKET_ACTIVE_BIAS: 3,
                fab.BUCKET_NOOP_SINK: 97,
                fab.BUCKET_EARLY_V_RESCUE: 9,
                fab.BUCKET_SPARSE_LAG: 33,
                fab.BUCKET_CONTEXTUAL_OPEN: 128,
            },
        )
        self.assertEqual(cls["by_bucket"][fab.BUCKET_ACTIVE_BIAS], ["L18.H8", "L24.H6", "L24.H8"])
        self.assertEqual(cls["diagnostics"]["sink_min_layer"], 12)
        self.assertEqual(cls["diagnostics"]["sink_max_layer"], 29)
        self.assertIn("L18.H6", cls["by_bucket"][fab.BUCKET_NOOP_SINK])
        self.assertIn("L23.H0", cls["by_bucket"][fab.BUCKET_NOOP_SINK])

        for h_name in ("L0.H6", "L0.H7", "L0.H8", "L1.H3", "L1.H4", "L1.H5"):
            self.assertIn(h_name, cls["by_bucket"][fab.BUCKET_EARLY_V_RESCUE])
        for h_name in ("L16.H0", "L13.H2", "L11.H0", "L13.H4", "L20.H1"):
            self.assertIn(h_name, cls["by_bucket"][fab.BUCKET_SPARSE_LAG])
        self.assertEqual(
            cls["diagnostics"]["older_lag5_7_winners"],
            ["L11.H0", "L13.H2", "L13.H4", "L20.H1"],
        )
        self.assertEqual(cls["diagnostics"]["punct_20of20_winners"], ["L27.H3", "L28.H7"])
        for h in range(9):
            self.assertIn(f"L4.H{h}", cls["by_bucket"][fab.BUCKET_CONTEXTUAL_OPEN])


class TestInteropAdapterAndPostOExtension(unittest.TestCase):
    def test_exact_adapter_matches_codex_address_cells(self) -> None:
        if not CODEX_DEBUGGER_ROOT.exists():
            self.skipTest("Codex netdbg not present")
        if str(CODEX_DEBUGGER_ROOT) not in sys.path:
            sys.path.insert(0, str(CODEX_DEBUGGER_ROOT))
        from netdbg.address_cells import block_sums

        # 1. Test on all 4 Wave-1 synthetic groups (core, variants, adversarial, gram_twins)
        suite = ap.build_synthetic_diagnostic_suite()
        geom = suite["geometry"]
        for gname, gres in suite["groups"].items():
            att_qth = gres["attention"]
            diag = gres["diagnostic"]
            our_cells = fab.diagnostic_to_address_cells(diag)
            codex_cells = block_sums(geom.masks, np.transpose(att_qth, (2, 0, 1)), 64)
            np.testing.assert_allclose(our_cells, codex_cells, atol=2e-5, rtol=1e-5)

            # Bit-exact FP64 packing round-trip (48 B per 3-head group)
            raw_cells = fab.pack_address_cells_fp64(our_cells)
            self.assertEqual(len(raw_cells), 48)
            np.testing.assert_array_equal(fab.unpack_address_cells_fp64(raw_cells, 3), our_cells)

        # Verify address_cells resolves Class I vs non-Class-I, while leaving Class II vs III unresolved
        core_att = suite["groups"]["core"]["attention"]
        core_cells = fab.diagnostic_to_address_cells(suite["groups"]["core"]["diagnostic"])
        core_energy = np.sum(core_att * core_att, axis=(0, 1))
        cell_sum = fab.address_cells_to_class1_summary(core_cells, core_energy)
        self.assertEqual(cell_sum[0]["class_from_cells_only"], "CLASS_I")
        self.assertEqual(cell_sum[1]["class_from_cells_only"], "UNRESOLVED_II_OR_III")
        self.assertEqual(cell_sum[2]["class_from_cells_only"], "UNRESOLVED_II_OR_III")

        # 2. Test on 15 random collision-heavy synthetic groups
        rng = np.random.default_rng(6565)
        for _ in range(15):
            ids = rng.integers(0, 14, size=80)
            marks = rng.random(80) < 0.22
            g = ap.VennGeometry(ids, marks, start=64)
            A = np.zeros((16, 80, 3), dtype=np.float64)
            for row, q in enumerate(range(64, 80)):
                for h in range(3):
                    w = rng.exponential(size=q + 1) ** (h + 1)
                    A[row, : q + 1, h] = w / w.sum()
            diag = ap.compute_group_diagnostic(g, A)
            our_c = fab.diagnostic_to_address_cells(diag)
            codex_c = block_sums(g.masks, np.transpose(A, (2, 0, 1)), 64)
            np.testing.assert_allclose(our_c, codex_c, atol=2e-5, rtol=1e-5)

    def test_post_o_v0_extension_byte_budget_roundtrip_and_crc(self) -> None:
        twins = fab.build_synthetic_l18_g2_twins()
        for rec in twins["post_o_records"]:
            raw = rec.pack_binary()
            self.assertEqual(len(raw), fab.POV0_RECORD_BYTES)
            self.assertLessEqual(len(raw), 64)  # strict <= 64 B/head budget!
            dec = fab.PostOV0HeadRecord.unpack_binary(raw)
            self.assertEqual(dec.layer, rec.layer)
            self.assertEqual(dec.head, rec.head)
            self.assertEqual(dec.flags, rec.flags)
            self.assertEqual(dec.role, rec.role)
            self.assertAlmostEqual(dec.ov0_over_rms_oz, rec.ov0_over_rms_oz, places=5)
            self.assertAlmostEqual(dec.first_post_o_rel_l2, rec.first_post_o_rel_l2, places=5)

            # Corrupt one byte -> CRC32 rejection
            bad = bytearray(raw)
            bad[12] ^= 0x55
            with self.assertRaisesRegex(ValueError, "CRC32"):
                fab.PostOV0HeadRecord.unpack_binary(bytes(bad))

        # Joint bundle: 1,180 B + 3 * 52 B = 1,336 B (<< 4 KiB)
        joint = twins["joint_bytes"]
        self.assertEqual(len(joint), 1180 + 3 * 52)
        self.assertLess(len(joint), 4096)
        dec_diag, dec_recs = fab.unpack_joint_group_diagnostic(joint, n_heads=3)
        np.testing.assert_array_equal(dec_diag.metrics, twins["diagnostic"].metrics)
        self.assertEqual([r.role for r in dec_recs], [r.role for r in twins["post_o_records"]])

    def test_synthetic_l18_g2_twins_sink_vs_bias_separation(self) -> None:
        twins = fab.build_synthetic_l18_g2_twins()
        r_sink, r_bias, r_oproj = twins["post_o_records"]
        diag = twins["diagnostic"]
        cells = twins["cells_adapter"]

        # Shared tiny V_0 norm across all 3 heads in the synthetic KV group
        for r in (r_sink, r_bias, r_oproj):
            self.assertAlmostEqual(r.v0_over_rms_vq, 0.02, places=3)
            # Exact triangle bounds & Stewart identity hold on every twin
            lo, hi = fab.triangle_norm_ratio_bounds(r.first_post_o_rel_l2)
            self.assertLessEqual(lo, r.ov0_over_rms_oz + 1e-6)
            self.assertLessEqual(r.ov0_over_rms_oz, hi + 1e-6)
            stewart = fab.stewart_non0_energy_share(
                r.first_attn_mean, r.ov0_over_rms_oz, r.first_post_o_rel_l2
            )
            self.assertAlmostEqual(math.sqrt(max(0.0, stewart)), r.non0_post_o_rel_rms, places=5)

        # Twin 0 (L18.H6-type): No-op beacon sink
        self.assertEqual(r_sink.role, "NOOP_POS0_SINK")
        self.assertAlmostEqual(r_sink.first_attn_mean, 0.89, places=4)
        self.assertLess(r_sink.ov0_over_rms_oz, 0.25)
        self.assertGreater(r_sink.first_post_o_rel_l2, 0.90)
        self.assertGreater(r_sink.non0_post_o_rel_rms, 0.90)
        self.assertGreater(r_sink.attn_to_o_rel_l2, 0.90)

        # Twin 1 (L18.H8-type): Active constant pos0 bias
        self.assertEqual(r_bias.role, "ACTIVE_POS0_BIAS")
        self.assertAlmostEqual(r_bias.first_attn_mean, 0.9999, places=4)
        self.assertAlmostEqual(r_bias.ov0_over_rms_oz, 1.0, places=2)
        self.assertLess(r_bias.first_post_o_rel_l2, 0.02)
        self.assertLess(r_bias.non0_post_o_rel_rms, 0.02)
        self.assertGreater(r_bias.cos_ov0_mean_oz, 0.999)

        # Twin 2 (O-projected bias): BIT-IDENTICAL attention diagnostic & address_cells to Twin 0,
        # yet cleanly separated as ACTIVE_POS0_BIAS by our 52 B post-O extension!
        np.testing.assert_array_equal(diag.metrics[0], diag.metrics[2])
        np.testing.assert_array_equal(cells[0], cells[2])
        self.assertEqual(r_oproj.role, "ACTIVE_POS0_BIAS")
        self.assertLess(r_oproj.first_post_o_rel_l2, 0.15)
        self.assertLess(r_oproj.non0_post_o_rel_rms, 0.02)
        self.assertGreater(r_oproj.cos_ov0_mean_oz, 0.999)


if __name__ == "__main__":
    unittest.main()
