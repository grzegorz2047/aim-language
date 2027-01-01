"""Comprehensive unittest suite for attn_proportions.py and pilot address archive audit."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import unittest

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import attn_proportions as ap

def _opt_path(env_name: str) -> Path:
    val = os.environ.get(env_name, "").strip()
    return Path(val) if val else Path("__missing_optional_archive__")

ADDRESSES_JSON = _opt_path("AIM_ADDRESSES_JSON")
LIMITS_JSON = _opt_path("AIM_LIMITS_JSON")
ROUTES_JSON = _opt_path("AIM_ROUTES_JSON")
CODEX_DEBUGGER_ROOT = _opt_path("AIM_DEBUGGER_ROOT")


def _rowwise_explicit_topk(rows: list[np.ndarray], k: int) -> tuple[float, float, float, float]:
    """Exact row-wise top-k mass, unconstrained L2, and simplex/sum-1 L2."""
    energy = sum(float(np.dot(r, r)) for r in rows)
    mass_sum = 0.0
    free_sq = 0.0
    norm_sq = 0.0
    for r in rows:
        idx = np.argsort(r)[-k:]
        p = float(np.sum(r[idx]))
        mass_sum += p
        pred = np.zeros_like(r)
        pred[idx] = r[idx]
        free_sq += float(np.sum((r - pred) ** 2))
        pred[idx] += (1.0 - p) / len(idx)
        norm_sq += float(np.sum((r - pred) ** 2))
    return energy, mass_sum / len(rows), math.sqrt(free_sq / energy), math.sqrt(norm_sq / energy)


class TestPart1aTopKBounds(unittest.TestCase):
    def test_two_level_topk_bound_exact_and_attained(self) -> None:
        rng = np.random.default_rng(101)
        for L_q in (65, 72, 80):
            for k in (1, 2, 3, 4, 8):
                for c_q in np.linspace(1.0 / L_q, 1.0, 9):
                    f_val = float(ap.two_level_topk_bound(c_q, L_q, k))
                    row = ap.construct_two_level_row(L_q, k, float(c_q))
                    self.assertTrue(np.all(row >= -1e-15))
                    self.assertAlmostEqual(float(np.sum(row)), 1.0, places=13)
                    self.assertAlmostEqual(float(np.dot(row, row)), float(c_q), places=13)
                    actual_topk = float(np.sort(row)[-k:].sum())
                    self.assertAlmostEqual(actual_topk, f_val, places=13)
        # Random Dirichlet rows must never exceed f_q(c_q)
        for _ in range(200):
            L_q = int(rng.integers(65, 81))
            k = int(rng.choice([1, 2, 3, 4, 8]))
            alpha = float(rng.choice([0.05, 0.3, 1.0, 5.0]))
            row = rng.dirichlet(np.full(L_q, alpha))
            c_q = float(np.dot(row, row))
            m_k = float(np.sort(row)[-k:].sum())
            self.assertLessEqual(m_k, float(ap.two_level_topk_bound(c_q, L_q, k)) + 1e-13)

    def test_waterfilling_exact_uniform_and_heterogeneous(self) -> None:
        lengths = ap.DEFAULT_LENGTHS
        R = float(np.sum(1.0 / lengths))
        # Uniform row sums: water-filling must match closed-form and KKT equal-slope optimality
        for k in (1, 2, 3, 4, 8):
            sat = float(np.sum(1.0 / np.minimum(k, lengths)))
            for frac in (0.05, 0.35, 0.85, 1.0, 1.2):
                E = R + frac * (sat - R)
                if E > 16.0:
                    continue
                wf = ap.topk_mass_waterfilling(E, lengths=lengths, k=k)
                self.assertAlmostEqual(float(np.sum(wf["c_opt"])), E, places=12)
                self.assertIsNotNone(wf["closed_form_mean"])
                self.assertAlmostEqual(wf["mean_mass_upper"], wf["closed_form_mean"], places=12)
                if frac < 1.0:
                    # Verify KKT equal derivative f_q'(c_q) == lambda on every active row
                    alpha = (k * (lengths - k)) / lengths
                    slopes = 0.5 * np.sqrt(alpha / (wf["c_opt"] - 1.0 / lengths))
                    np.testing.assert_allclose(slopes, wf["lambda"], rtol=1e-9, atol=1e-9)

        # Heterogeneous row_sums + active c_upper cap: water-filling must strictly beat equal split
        row_sums = np.linspace(0.7, 1.3, 16)
        c_upper = np.minimum(row_sums * row_sums, np.where(np.arange(16) < 4, 0.15, 1.5))
        E_het = 2.4
        wf_het = ap.topk_mass_waterfilling(E_het, lengths=lengths, k=3, row_sums=row_sums, c_upper=c_upper)
        self.assertAlmostEqual(float(np.sum(wf_het["c_opt"])), E_het, places=11)
        self.assertTrue(np.all(wf_het["c_opt"] <= c_upper + 1e-12))
        # Compare against a valid uniform-excess allocation
        c_min = (row_sums * row_sums) / lengths
        c_naive = c_min + (c_upper - c_min) * ((E_het - float(np.sum(c_min))) / float(np.sum(c_upper - c_min)))
        naive_mass = float(np.mean(ap.two_level_topk_bound(c_naive, lengths, 3, row_sum=row_sums)))
        self.assertGreater(wf_het["mean_mass_upper"], naive_mass + 1e-4)

    def test_counterexample_1a_energy_saturation(self) -> None:
        for k in (1, 2, 3, 4, 8):
            thr = 16.0 / k
            for E in (thr, min(16.0, thr + 0.5)):
                ce = ap.counterexample_1a_energy_saturation(k=k, energy=E)
                A = ce["attention"]
                self.assertEqual(A.shape, (16, 80))
                self.assertLessEqual(ce["max_row_nnz"], k)
                np.testing.assert_allclose(A.sum(axis=1), 1.0, atol=1e-13)
                # Verify causal mask (no future mass)
                for row, q in enumerate(range(64, 80)):
                    self.assertTrue(np.all(A[row, q + 1 :] == 0.0))
                self.assertAlmostEqual(ce["measured_energy"], E, places=12)
                self.assertAlmostEqual(ce["mean_topk_mass"], 1.0, places=13)
                self.assertEqual(ce["bounds"]["free_l2_lower"], 0.0)
                self.assertEqual(ce["bounds"]["normalized_l2_lower"], 0.0)
                self.assertAlmostEqual(ce["bounds"]["mass_upper"], 1.0, places=13)

    def test_counterexample_1b_mk_vs_kcq_and_corrected_bound(self) -> None:
        for k in (2, 3, 4, 8):
            ce = ap.counterexample_1b_mk_vs_kcq(k=k, L_q=65, spike=0.7)
            # Refutes m_k >= k * c_q on BOTH strictly positive (m_k < 1) and 1-hot rows
            self.assertLess(ce["m_k"], 1.0)
            self.assertGreater(ce["false_lhs_k_times_cq"], ce["m_k"] + 0.1)
            self.assertGreater(ce["onehot_k_times_cq"], ce["onehot_mk"])
            # Corrected bounds hold and finite bound is attained by our witness row
            self.assertLessEqual(ce["c_q"], ce["corrected_universal_upper_cq"] + 1e-14)
            self.assertLessEqual(ce["c_q"], ce["corrected_exact_finite_upper_cq"] + 1e-14)
            self.assertGreaterEqual(ce["m_k"], ce["corrected_lower_mk"] - 1e-14)

        # Verify universal and exact finite upper bounds across 500 random Dirichlet rows
        rng = np.random.default_rng(102)
        for _ in range(500):
            L_q = int(rng.integers(10, 81))
            k = int(rng.integers(1, min(10, L_q)))
            row = rng.dirichlet(np.full(L_q, float(rng.choice([0.05, 0.2, 1.0, 4.0]))))
            c_q = float(np.dot(row, row))
            m_k = float(np.sort(row)[-k:].sum())
            res = ap.max_energy_given_topk_mass(m_k, L_q, k)
            self.assertLessEqual(c_q, res["exact_finite_upper"] + 1e-12)
            self.assertLessEqual(res["exact_finite_upper"], res["universal_upper"] + 1e-12)
            # Verify attaining_row actually achieves exact_finite_upper with top-k mass m_k
            att = res["attaining_row"]
            self.assertTrue(np.all(att >= -1e-14))
            self.assertAlmostEqual(float(np.sum(att)), 1.0, places=12)
            self.assertAlmostEqual(float(np.sort(att)[-k:].sum()), m_k, places=12)
            self.assertAlmostEqual(float(np.dot(att, att)), res["exact_finite_upper"], places=12)

    def test_topk_l2_bounds_free_vs_simplex_and_monotonicity(self) -> None:
        rng = np.random.default_rng(103)
        lengths = ap.DEFAULT_LENGTHS
        for row_tol in (0.0, 2e-6):
            for _ in range(40):
                k = int(rng.choice([1, 2, 3, 4, 8]))
                alpha = float(rng.choice([0.1, 0.5, 2.0, 10.0]))
                rows = [
                    rng.dirichlet(np.full(int(L), alpha)) * rng.uniform(1.0 - row_tol, 1.0 + row_tol)
                    for L in lengths
                ]
                energy, mass, free_l2, norm_l2 = _rowwise_explicit_topk(rows, k)
                b = ap.topk_l2_lower_bounds(energy, lengths, k, row_tol=row_tol)
                self.assertGreaterEqual(b["mass_upper"] + 1e-12, mass)
                self.assertGreaterEqual(b["cauchy_mass_upper"] + 1e-12, b["mass_upper"])
                self.assertLessEqual(b["free_l2_lower"], free_l2 + 1e-12)
                self.assertLessEqual(b["normalized_l2_lower"], norm_l2 + 1e-12)
                self.assertLessEqual(b["free_l2_lower"], b["normalized_l2_lower"] + 1e-12)
        # Check min_necessary_k consistency: free_k <= normalized_k
        for E in (0.3, 1.0, 2.5, 4.0, 10.0):
            k_free = ap.min_necessary_k(E, lengths, mode="free")
            k_norm = ap.min_necessary_k(E, lengths, mode="normalized")
            self.assertLessEqual(k_free, k_norm)


class TestPart1bVennAtomLP(unittest.TestCase):
    def test_venn_geometry_and_w57_identity(self) -> None:
        rng = np.random.default_rng(201)
        ids = rng.integers(0, 15, size=80)
        marks = rng.random(80) < 0.2
        geom = ap.VennGeometry(ids, marks, start=64)
        A = np.zeros((16, 80), dtype=np.float64)
        for row, q in enumerate(range(64, 80)):
            w = rng.exponential(size=q + 1)
            A[row, : q + 1] = w / w.sum()
        g_vec, _ = geom.gram_moments_from_attention(A)
        ub = ap.union_mass_bounds(geom, g_vec, row_tol=0.0, gram_tol=0.0)
        # Verify exact W_57 identity directly on positions {q-7, q-6, q-5}
        direct_w57 = sum(float(np.sum(A[row, q - 7 : q - 4])) for row, q in enumerate(range(64, 80)))
        self.assertAlmostEqual(ub["W_57"], direct_w57, places=13)
        # Verify exact base mass (first + window8)
        direct_base = sum(float(A[row, 0] + np.sum(A[row, q - 7 : q + 1])) for row, q in enumerate(range(64, 80)))
        self.assertAlmostEqual(ub["M_base_total"], direct_base, places=13)

    def test_collision_aware_union_mass_bounds_and_codex_tightening(self) -> None:
        # Case 1: all 3 flags collide at first (distinct IDs, no marks) => zero width
        geom0 = ap.VennGeometry(np.arange(80), np.zeros(80, dtype=bool), start=64)
        A0 = np.zeros((16, 80), dtype=np.float64)
        A0[:, 0] = 0.6
        for row, q in enumerate(range(64, 80)):
            A0[row, q - 10] = 0.4
        g0, _ = geom0.gram_moments_from_attention(A0)
        ub0 = ap.union_mass_bounds(geom0, g0)
        self.assertAlmostEqual(ub0["M_min"], 0.6, places=12)
        self.assertAlmostEqual(ub0["M_max"], 0.6, places=12)
        self.assertGreater(ub0["M_loose"], 0.99)  # loose sum wildly overcounts colliding flags!

        # Case 2: 3 distinct distant flag positions outside base => exact 1.0 lower bound
        ids2 = np.arange(80, dtype=np.int64)
        ids2[64:] = np.arange(4, 36, 2)
        marks2 = np.arange(80) == 38
        geom2 = ap.VennGeometry(ids2, marks2, start=64)
        A2 = np.zeros((16, 80), dtype=np.float64)
        for row in range(16):
            A2[row, ids2[64 + row]] = 0.4
            A2[row, ids2[64 + row] + 1] = 0.3
            A2[row, 38] = 0.3
        g2, _ = geom2.gram_moments_from_attention(A2)
        ub2 = ap.union_mass_bounds(geom2, g2)
        self.assertAlmostEqual(ub2["M_min"], 1.0, places=11)
        self.assertAlmostEqual(ub2["M_max"], 1.0, places=11)

        # Case 3: Compare with Codex AddressSet on flag-heavy collisions (optional external debugger)
    def test_codex_address_set_tightening(self) -> None:
        if not CODEX_DEBUGGER_ROOT.exists():
            self.skipTest("Codex netdbg not present")
        if str(CODEX_DEBUGGER_ROOT) not in sys.path:
            sys.path.insert(0, str(CODEX_DEBUGGER_ROOT))
        from netdbg.address_bounds import AddressSet
        from netdbg.observed_qr import Reduction

        rng = np.random.default_rng(777)
        max_tightening = 0.0
        for _ in range(15):
            ids = rng.integers(0, 12, size=80)
            marks = rng.random(80) < 0.25
            geom = ap.VennGeometry(ids, marks, start=64)
            aset = AddressSet(ids, marks, start=64)
            A = np.zeros((16, 80, 3), dtype=np.float64)
            for i in range(16):
                for h in range(3):
                    p = rng.dirichlet(np.ones(4))
                    for k_idx, name in enumerate(("repeat", "after", "punct")):
                        pos = int(np.argmax(geom.masks[i, :, ap.NAME_TO_IDX[name]]))
                        A[i, pos, h] += p[k_idx]
                    A[i, geom.R_positions[i][0], h] += p[3]
            rx, ry, _ = Reduction().add(
                geom.masks.reshape(-1, 12), A.reshape(-1, 3), np.zeros((1280, 3))
            ).matrices()
            codex = aset.measure(rx, ry)
            for h in range(3):
                g_vec, _ = geom.gram_moments_from_attention(A[:, :, h])
                ub = ap.union_mass_bounds(geom, g_vec, row_tol=2e-6, gram_tol=1e-9)
                true_cov = float(np.mean(np.sum(A[:, :, h] * geom.union, axis=1)))
                self.assertLessEqual(ub["M_min"], true_cov + 1e-8)
                self.assertGreaterEqual(ub["M_max"], true_cov - 1e-8)
                self.assertGreaterEqual(ub["M_min"], codex["coverage_lower"][h] - 1e-7)
                self.assertLessEqual(ub["M_max"], codex["coverage_upper"][h] + 1e-7)
                self.assertLessEqual(ub["M_max"], ub["M_loose"] + 1e-9)
                w_codex = codex["coverage_upper"][h] - codex["coverage_lower"][h]
                w_ours = ub["M_max"] - ub["M_min"]
                max_tightening = max(max_tightening, float(w_codex - w_ours))
        self.assertGreater(max_tightening, 0.05)


class TestPart1cVertexDynamicBounds(unittest.TestCase):
    def test_exact_dynamic_12read_matches_rowwise_lstsq(self) -> None:
        rng = np.random.default_rng(301)
        ids = rng.integers(0, 14, size=80)
        marks = rng.random(80) < 0.2
        geom = ap.VennGeometry(ids, marks, start=64)
        A = np.zeros((16, 80), dtype=np.float64)
        for row, q in enumerate(range(64, 80)):
            w = rng.exponential(size=q + 1) ** 2
            A[row, : q + 1] = w / w.sum()
        exact = ap.exact_dynamic_12read_error(geom, A)
        lstsq_sq = 0.0
        for row in range(16):
            X_q = geom.masks[row]
            a_q = A[row]
            w_q = np.linalg.lstsq(X_q, a_q, rcond=1e-12)[0]
            lstsq_sq += float(np.sum((a_q - X_q @ w_q) ** 2))
        self.assertAlmostEqual(exact["dynamic_l2_sq"], lstsq_sq, places=13)
        self.assertAlmostEqual(exact["dynamic_rel_l2"], math.sqrt(lstsq_sq / exact["energy"]), places=13)

    def test_nonfinite_and_noncausal_attention_rejected(self) -> None:
        geom = ap.VennGeometry(np.arange(80), np.zeros(80, dtype=bool), start=64)
        A = np.zeros((16, 80), dtype=np.float64)
        A[:, 0] = 1.0
        # Future token leakage at row 0 (q=64 -> col 65 is future!)
        A_future = A.copy()
        A_future[0, 65] = 0.05
        A_future[0, 0] = 0.95
        with self.assertRaises(ValueError):
            ap.exact_dynamic_12read_error(geom, A_future)
        A_grp_future = np.stack([A, A_future, A], axis=2)
        with self.assertRaises(ValueError):
            ap.compute_group_diagnostic(geom, A_grp_future)

        # Non-finite values rejected
        for bad in (float("nan"), float("inf")):
            A_bad = A.copy()
            A_bad[0, 0] = bad
            with self.assertRaises(ValueError):
                ap.exact_dynamic_12read_error(geom, A_bad)
            with self.assertRaises(ValueError):
                ap.compute_group_diagnostic(geom, np.stack([A_bad, A, A], axis=2))

    def test_counterexample_3a_alternating_first_vs_flat(self) -> None:
        ce = ap.counterexample_3a_alternating_first_vs_flat()
        self.assertGreater(ce["static_rel_l2"], 0.70)
        self.assertLess(ce["exact_dynamic_rel_l2"], 1e-14)
        self.assertEqual(ce["archive_dynamic_rel_l2_lower"], 0.0)

    def test_counterexample_3b_averaging_4x_underestimation(self) -> None:
        ce = ap.counterexample_3b_averaging_4x_underestimation()
        self.assertAlmostEqual(ce["W_57"], 4.0, places=13)
        self.assertAlmostEqual(ce["vertex_B_energy"], 4.0 / 3.0, places=13)
        self.assertAlmostEqual(ce["averaged_B_energy"], 1.0 / 3.0, places=13)
        self.assertAlmostEqual(ce["underestimation_ratio"], 4.0, places=13)
        self.assertLess(ce["exact_dynamic_rel_l2"], 1e-14)
        self.assertEqual(ce["archive_vertex_rel_l2_lower"], 0.0)
        # Averaging yields a false inflated >80% L2 lower bound on a 0%-error head!
        self.assertGreater(ce["false_inflated_rel_l2_lower"], 0.80)

    def test_dynamic_l2_lower_bound_soundness_and_detection(self) -> None:
        rng = np.random.default_rng(302)
        for trial in range(20):
            ids = rng.integers(0, 18, size=80)
            marks = rng.random(80) < 0.18
            geom = ap.VennGeometry(ids, marks, start=64)
            # Test 3 regimes: sharp outside pointer, diffuse random, and within-12-reads
            for mode in ("outside_spike", "diffuse", "inside_12"):
                A = np.zeros((16, 80), dtype=np.float64)
                for row, q in enumerate(range(64, 80)):
                    if mode == "outside_spike":
                        A[row, geom.R_positions[row][0]] = 0.92
                        A[row, 0] = 0.08
                    elif mode == "diffuse":
                        w = rng.exponential(size=q + 1) ** 2
                        A[row, : q + 1] = w / w.sum()
                    else:
                        A[row, geom.S_positions[row][0]] = 0.5
                        A[row, geom.R_positions[row]] = 0.5 / geom.R_positions[row].size
                exact = ap.exact_dynamic_12read_error(geom, A)
                g_vec, E = geom.gram_moments_from_attention(A)
                res = ap.dynamic_12read_l2_lower_bound(geom, g_vec, E, row_tol=2e-6, gram_tol=1e-9)
                self.assertLessEqual(res["phi_primal"], res["phi_upper"] + 1e-8)
                self.assertLessEqual(res["rel_l2_lower"], exact["dynamic_rel_l2"] + 1e-9)
                if mode == "outside_spike":
                    self.assertGreater(res["rel_l2_lower"], 0.70)
                if mode == "inside_12":
                    self.assertLess(exact["dynamic_rel_l2"], 1e-13)
                    self.assertEqual(res["rel_l2_lower"], 0.0)


class TestPart1dCompactDiagnostic(unittest.TestCase):
    def test_diagnostic_byte_sizes_strictly_under_4kib_and_roundtrip(self) -> None:
        suite = ap.build_synthetic_diagnostic_suite()
        for name, gres in suite["groups"].items():
            diag = gres["diagnostic"]
            raw_bin = diag.pack_binary()
            raw_json = diag.to_compact_json()
            self.assertEqual(len(raw_bin), 1180)
            self.assertLess(len(raw_bin), 4096)
            self.assertLess(len(raw_json), 4096)

            # Bit-exact binary round-trip
            dec_bin = ap.GroupPositionDiagnostic.unpack_binary(raw_bin)
            self.assertEqual(dec_bin.start_q, diag.start_q)
            np.testing.assert_array_equal(dec_bin.static_rel_l2, diag.static_rel_l2)
            np.testing.assert_array_equal(dec_bin.metrics, diag.metrics)

            # CRC32 corruption detection
            corrupted = bytearray(raw_bin)
            corrupted[20] ^= 0xFF
            with self.assertRaisesRegex(ValueError, "CRC32"):
                ap.GroupPositionDiagnostic.unpack_binary(bytes(corrupted))

            # Compact JSON round-trip fidelity
            dec_json = ap.GroupPositionDiagnostic.from_compact_json(raw_json)
            np.testing.assert_allclose(dec_json.static_rel_l2, diag.static_rel_l2, atol=1e-5)
            np.testing.assert_allclose(dec_json.metrics, diag.metrics, atol=1e-5)

        # Worst-case dense random FP32 payload must still serialize < 4096 bytes in JSON
        rng = np.random.default_rng(404)
        dense = ap.GroupPositionDiagnostic(
            start_q=64,
            static_rel_l2=rng.uniform(0.11111, 0.99999, size=3).astype(np.float32),
            metrics=rng.uniform(0.11111, 0.99999, size=(3, 16, 6)).astype(np.float32),
        )
        self.assertEqual(len(dense.pack_binary()), 1180)
        self.assertLess(len(dense.to_compact_json()), 4096)

    def test_diagnostic_classifies_all_classes_and_adversarial_mixtures(self) -> None:
        suite = ap.build_synthetic_diagnostic_suite()
        groups = suite["groups"]

        # Core group: Class I dynamic, Class II 1-ptr, Class III exp decay
        c_core = groups["core"]["classifications"]
        self.assertEqual((c_core[0]["label"], c_core[0]["sublabel"]), ("CLASS_I", "CLASS_I_DYNAMIC"))
        self.assertEqual((c_core[1]["label"], c_core[1]["sublabel"]), ("CLASS_II", "CLASS_II_1PTR"))
        self.assertEqual((c_core[2]["label"], c_core[2]["sublabel"]), ("CLASS_III", "CLASS_III_DIFFUSE"))

        # Variants group: Class I static, Class II 3-ptr (incl B_q), Class III half-prefix step
        c_var = groups["variants"]["classifications"]
        self.assertEqual((c_var[0]["label"], c_var[0]["sublabel"]), ("CLASS_I", "CLASS_I_STATIC"))
        self.assertEqual((c_var[1]["label"], c_var[1]["sublabel"]), ("CLASS_II", "CLASS_II_MULTIPTR"))
        self.assertGreater(c_var[1]["rel_l2_1"], 0.20)
        self.assertLess(c_var[1]["rel_l2_3"], 1e-6)
        self.assertEqual((c_var[2]["label"], c_var[2]["sublabel"]), ("CLASS_III", "CLASS_III_DIFFUSE"))

        # Adversarial mixtures:
        c_adv = groups["adversarial"]["classifications"]
        # H0: 8 Class I + 8 Class II queries
        self.assertEqual((c_adv[0]["label"], c_adv[0]["sublabel"]), ("CLASS_II", "CLASS_II_MIXED_WITH_I"))
        self.assertEqual(c_adv[0]["query_counts"]["Q_I"], 8)
        self.assertEqual(c_adv[0]["query_counts"]["Q_II"], 8)
        # H1: within-row spike + half-prefix diffuse
        self.assertEqual((c_adv[1]["label"], c_adv[1]["sublabel"]), ("MIXED_II_III", "MIXED_WITHIN_ROW"))
        self.assertGreater(c_adv[1]["rel_l2_3"], 0.20)
        self.assertGreater(c_adv[1]["top3_res_capture"], 0.70)
        # H2: 4 high-energy Class II spikes + 12 diffuse Class III queries
        # Global rel_l2_3 < 0.20 would fool a pooled classifier, yet per-position catches MIXED_QUERY_ALT!
        self.assertLess(c_adv[2]["rel_l2_3"], 0.20)
        self.assertEqual((c_adv[2]["label"], c_adv[2]["sublabel"]), ("MIXED_II_III", "MIXED_QUERY_ALT"))
        self.assertEqual(c_adv[2]["query_counts"]["Q_II"], 4)
        self.assertEqual(c_adv[2]["query_counts"]["Q_III"], 12)

        # Gram-identical twins (Codex check_address_ambiguity Y1 vs Y2)
        c_twins = groups["gram_twins"]["classifications"]
        geom = suite["geometry"]
        att_twins = groups["gram_twins"]["attention"]
        g0, e0 = geom.gram_moments_from_attention(att_twins[:, :, 0])
        g1, e1 = geom.gram_moments_from_attention(att_twins[:, :, 1])
        np.testing.assert_allclose(g0, g1, atol=1e-14, rtol=0.0)
        self.assertAlmostEqual(e0, e1, places=14)
        # Identical pooled Gram + energy, cleanly separated by our diagnostic!
        self.assertEqual((c_twins[0]["label"], c_twins[0]["sublabel"]), ("CLASS_I", "CLASS_I_DYNAMIC"))
        self.assertEqual((c_twins[1]["label"], c_twins[1]["sublabel"]), ("CLASS_II", "CLASS_II_1PTR"))
        self.assertEqual((c_twins[2]["label"], c_twins[2]["sublabel"]), ("CLASS_I", "CLASS_I_STATIC"))


class TestPart2Ana3181Audit(unittest.TestCase):
    def test_ana3181_independent_audit(self) -> None:
        if not ADDRESSES_JSON.exists():
            self.skipTest("Archive addresses.json not present")
        res = ap.audit_ana3181(
            ADDRESSES_JSON,
            LIMITS_JSON if LIMITS_JSON.exists() else None,
            ROUTES_JSON if ROUTES_JSON.exists() else None,
        )
        self.assertTrue(res["sha256_matches_pin"])
        self.assertEqual(res["sha256"], ap.ANA3181_ADDRESSES_SHA256)

        # All k in {1, 2, 3, 4, 8} independently match addresses.json to < 1e-13
        expected_norm = {1: 262, 2: 197, 3: 155, 4: 108, 8: 41}
        expected_free = {1: 82, 2: 59, 3: 41, 4: 33, 8: 16}
        expected_mass = {1: 259, 2: 192, 3: 144, 4: 97, 8: 36}
        for k in (1, 2, 3, 4, 8):
            ka = res["k_audit"][k]
            self.assertLess(ka["max_diff_mass"], 1e-13)
            self.assertLess(ka["max_diff_cauchy"], 1e-13)
            self.assertLess(ka["max_diff_free"], 1e-13)
            self.assertLess(ka["max_diff_norm"], 1e-13)
            self.assertEqual(ka["our_norm_rejected"], expected_norm[k])
            self.assertEqual(ka["our_free_rejected"], expected_free[k])
            self.assertEqual(ka["our_mass_rejected"], expected_mass[k])
            # Counterexample 1a confirmation on real data: 0 pairs with E >= 16/k excluded!
            self.assertEqual(ka["pairs_highE_failing_norm"], 0)

        # L4 & pl3 claims verified
        l4 = res["l4_summary"]
        self.assertEqual(l4["rejected_all_docs"], 9)
        self.assertEqual(l4["rejected_pl3"], 9)
        self.assertEqual(l4["rejected_without_pl3"], 5)
        self.assertEqual(l4["rejected_without_pl3_heads"], ["L4.H3", "L4.H4", "L4.H5", "L4.H7", "L4.H8"])
        self.assertEqual(l4["cov_hi_below_80_pairs"], 54)
        self.assertLess(l4["cov_hi_max_across_all_54_pairs"], 0.80)

        pl3 = res["pl3_summary"]
        self.assertEqual(pl3["total_rejected"], 43)
        self.assertEqual(pl3["rejected_on_pl3"], 41)
        self.assertEqual(pl3["rejected_only_on_pl3"], 20)
        self.assertEqual(pl3["rejected_without_pl3"], 23)
        self.assertEqual(pl3["rejected_per_doc"], {"pl1": 19, "en1": 0, "pl2": 5, "en2": 7, "pl3": 41, "en3": 1})

        # Cross-checks with limits.json and routes.json
        if "limits" in res["cross_check"]:
            self.assertTrue(res["cross_check"]["limits"]["witnessed_heads_match"])
            self.assertGreaterEqual(res["cross_check"]["limits"]["static_witness_vs_limits_ind_min_diff"], 0.0)
            self.assertGreater(res["cross_check"]["limits"]["l4_att_ind_min"], 0.94)
            self.assertGreater(res["cross_check"]["limits"]["l4_out_ind_min"], 0.64)
        if "routes" in res["cross_check"]:
            self.assertEqual(res["cross_check"]["routes"]["original_B_heads_below_20"], 4)
            self.assertEqual(res["cross_check"]["routes"]["unlimited_gain_heads_below_20"], 4)


if __name__ == "__main__":
    unittest.main()
