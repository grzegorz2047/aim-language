"""Unit and real-subprocess integration tests for Track 4 repeatability diagnostic harness.

Run with:
    PYTHONDONTWRITEBYTECODE=1 python -I -B -m unittest discover -s research/powtarzalnosc-procesow -p "test_*.py" -v
"""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
import tempfile
import unittest

# Support isolated mode (`python -I -B`) without writing any bytecode
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import numpy as np  # noqa: E402

import badaj_powtarzalnosc as harness  # noqa: E402


class TestUlpAndLocalization(unittest.TestCase):
    """Exact IEEE-754 ULP, raw-bit equality, and first-divergent-layer localization tests."""

    def test_max_ulp_exact_steps_and_zero_crossing(self) -> None:
        base = np.array([1.0, -2.5, 0.0, 123.456], dtype=np.float32)
        self.assertEqual(harness.max_ulp_diff_f32(base, base.copy()), 0)

        # +1 ULP on element 0
        plus1 = base.copy()
        plus1[0] = np.nextafter(plus1[0], np.float32(np.inf))
        self.assertEqual(harness.max_ulp_diff_f32(base, plus1), 1)

        # +3 ULP on negative element 1
        plus3 = base.copy()
        v = plus3[1]
        for _ in range(3):
            v = np.nextafter(v, np.float32(-np.inf))
        plus3[1] = v
        self.assertEqual(harness.max_ulp_diff_f32(base, plus3), 3)

        # Subnormal crossing from -min_subnormal to +min_subnormal = 2 ULP
        neg_tiny = np.array([np.nextafter(np.float32(0.0), np.float32(-1.0))], dtype=np.float32)
        pos_tiny = np.array([np.nextafter(np.float32(0.0), np.float32(1.0))], dtype=np.float32)
        self.assertEqual(harness.max_ulp_diff_f32(neg_tiny, pos_tiny), 2)

    def test_signed_zero_caught_by_bitwise_check(self) -> None:
        a = np.array([1.0, np.float32(0.0), 2.0], dtype=np.float32)
        b = np.array([1.0, np.float32(-0.0), 2.0], dtype=np.float32)
        loc = harness.locate_first_divergent_layer({"layer_0": a}, {"layer_0": b})
        layer_idx, name, max_ulp, max_abs, first_idx, bit_eq = loc
        self.assertEqual(layer_idx, 0)
        self.assertEqual(name, "layer_0")
        self.assertEqual(max_ulp, 0)
        self.assertEqual(max_abs, 0.0)
        self.assertEqual(first_idx, 1)
        self.assertFalse(bit_eq)

    def test_locate_all_identical_returns_exact_6tuple(self) -> None:
        trace = {
            "block_precision_mask": np.array([1, 0, 0, 1], dtype=np.int64),
            "layer_0": np.ones((2, 4), dtype=np.float32),
            "layer_1": np.full((2, 4), 2.0, dtype=np.float32),
            "layer_2": np.full((2, 4), 3.0, dtype=np.float32),
            "layer_3": np.full((2, 4), 4.0, dtype=np.float32),
            "logits": np.full((2, 6), 5.0, dtype=np.float32),
        }
        loc = harness.locate_first_divergent_layer(trace, {k: v.copy() for k, v in trace.items()})
        self.assertEqual(tuple(loc), (None, None, 0, 0.0, None, True))

    def test_locate_stops_at_earliest_divergent_stage(self) -> None:
        base_trace = {
            "block_precision_mask": np.array([1, 0, 0, 1], dtype=np.int64),
            "layer_0": np.ones((2, 4), dtype=np.float32),
            "layer_1": np.full((2, 4), 2.0, dtype=np.float32),
            "layer_2": np.full((2, 4), 3.0, dtype=np.float32),
            "layer_3": np.full((2, 4), 4.0, dtype=np.float32),
            "logits": np.full((2, 6), 5.0, dtype=np.float32),
        }
        expected_indices = {
            "block_precision_mask": -1,
            "layer_0": 0,
            "layer_1": 1,
            "layer_2": 2,
            "layer_3": 3,
            "logits": 4,
        }
        ordered_keys = list(base_trace.keys())
        for pos, target_key in enumerate(ordered_keys):
            cand = {k: v.copy() for k, v in base_trace.items()}
            # Perturb target_key AND all downstream tensors to ensure earliest is returned
            for later_key in ordered_keys[pos:]:
                if cand[later_key].dtype == np.int64:
                    cand[later_key][1] = 1 - cand[later_key][1]
                else:
                    flat = cand[later_key].ravel()
                    flat[2] = np.nextafter(flat[2], np.float32(np.inf))
            loc = harness.locate_first_divergent_layer(base_trace, cand)
            self.assertEqual(loc.layer_idx, expected_indices[target_key])
            self.assertEqual(loc.tensor_name, target_key)
            self.assertFalse(loc.bitwise_identical)
            if target_key == "block_precision_mask":
                self.assertIsNone(loc.max_ulp_f32)
                self.assertEqual(loc.first_flat_index, 1)
            else:
                self.assertEqual(loc.max_ulp_f32, 1)
                self.assertEqual(loc.first_flat_index, 2)

    def test_locate_accepts_sequence_and_handles_nan_and_name_mismatch(self) -> None:
        a = [("layer_0", np.array([1.0, 2.0], dtype=np.float32))]
        b = [("layer_0", np.array([1.0, np.nan], dtype=np.float32))]
        loc = harness.locate_first_divergent_layer(a, b)
        self.assertEqual(loc.layer_idx, 0)
        self.assertEqual(loc.tensor_name, "layer_0")
        self.assertIsNone(loc.max_ulp_f32)
        self.assertEqual(loc.first_flat_index, 1)
        self.assertFalse(loc.bitwise_identical)

        with self.assertRaises(ValueError):
            harness.locate_first_divergent_layer(
                [("layer_0", np.zeros(2, dtype=np.float32))],
                [("layer_1", np.zeros(2, dtype=np.float32))],
            )


class TestProtocolRulesAndSelector(unittest.TestCase):
    """Tests for canonical selector, 'nierozstrzygnięte' rule, and verdict logic."""

    @staticmethod
    def _make_ort_configs(
        overrides: dict[str, dict[str, object]] | None = None,
    ) -> dict[str, dict[str, object]]:
        configs: dict[str, dict[str, object]] = {
            key: {"cross_process_all_bit_exact": True, "intra_process_all_bit_exact": True}
            for key in sorted(harness.EXPECTED_ORT_CONFIG_KEYS)
        }
        if overrides:
            for key, val in overrides.items():
                configs[key] = dict(val)
        return configs

    @staticmethod
    def _make_cross_config_pairs(
        divergent_pair: str | None = None,
        override_value: dict[str, object] | None = None,
    ) -> list[dict[str, object]]:
        pairs: list[dict[str, object]] = []
        for pair_name in sorted(harness.EXPECTED_CROSS_CONFIG_PAIRS):
            bit_eq: object = False if pair_name == divergent_pair else True
            if override_value and pair_name in override_value:
                bit_eq = override_value[pair_name]
            pairs.append({
                "pair": pair_name,
                "first_divergent_net": {"bitwise_identical": bit_eq},
            })
        return pairs

    @staticmethod
    def _make_passing_faults() -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
        fault_a_ok = {
            "cross_process_comparisons": [{
                "first_divergent_full": {"layer_idx": -1, "tensor_name": "block_precision_mask", "bitwise_identical": False},
                "first_divergent_net": {"layer_idx": 0, "tensor_name": "layer_0", "bitwise_identical": False},
                "per_layer": [{"tensor_name": "logits", "texts_diverged": 3}],
            }]
        }
        fault_b_ok = {
            "k_processes": 1,
            "intra_process_cold_vs_warm_divergent_procs": 1,
            "intra_process_warm_vs_warm_divergent_procs": 0,
            "workers": [{
                "intra_process_call1_vs_later": [{
                    "first_divergent_full": {"layer_idx": 2, "tensor_name": "layer_2"},
                    "first_divergent_net": {"layer_idx": 2, "tensor_name": "layer_2"},
                }]
            }],
        }
        fault_c_ok = {
            "k_processes": 1,
            "cross_process_comparisons": [{
                "first_divergent_full": {"layer_idx": 1, "tensor_name": "layer_1"},
                "first_divergent_net": {"layer_idx": 1, "tensor_name": "layer_1", "max_ulp_f32": 2},
                "per_layer": [
                    {"tensor_name": "layer_0", "bitwise_identical": True},
                    {"tensor_name": "logits", "bitwise_identical": False},
                ],
            }]
        }
        return fault_a_ok, fault_b_ok, fault_c_ok

    def test_canonical_selector_ignores_dict_key_order(self) -> None:
        scores_a = {"L0_block": 0.50, "L1_block": 0.50, "L2_block": 0.15, "L3_block": 0.92}
        scores_b = {"L1_block": 0.50, "L2_block": 0.15, "L0_block": 0.50, "L3_block": 0.92}
        ra = harness.select_precision_blocks(scores_a, budget=2, fault_mode="clean")
        rb = harness.select_precision_blocks(scores_b, budget=2, fault_mode="clean")
        self.assertEqual(ra["selected_blocks"], ["L3_block", "L0_block"])
        self.assertEqual(rb["selected_blocks"], ["L3_block", "L0_block"])
        self.assertTrue(np.array_equal(ra["block_hi_prec"], np.array([1, 0, 0, 1], dtype=np.int64)))

    def test_inconclusive_rule_enforces_fixed_budget(self) -> None:
        res_inc = harness.evaluate_inconclusive_budget_check(
            observed_divergences=0, trials_executed=12, trial_budget_k=12
        )
        self.assertEqual(res_inc["status"], "nierozstrzygnięte")
        self.assertFalse(res_inc["reproduced"])

        res_rep = harness.evaluate_inconclusive_budget_check(
            observed_divergences=3, trials_executed=12, trial_budget_k=12
        )
        self.assertEqual(res_rep["status"], "ROZBIEZNOSC_ODTWORZONA")
        self.assertTrue(res_rep["reproduced"])

        with self.assertRaises(ValueError):
            harness.evaluate_inconclusive_budget_check(
                observed_divergences=0, trials_executed=13, trial_budget_k=12
            )

    def test_protocol_verdict_all_four_branches(self) -> None:
        clean_ok = {"cross_process_all_bit_exact": True, "intra_process_all_bit_exact": True}
        clean_bad = {"cross_process_all_bit_exact": False, "intra_process_all_bit_exact": True}
        ort_ok = {
            "configs": self._make_ort_configs(),
            "cross_config_pairs": self._make_cross_config_pairs(),
        }
        ort_drift = {
            "configs": self._make_ort_configs(),
            "cross_config_pairs": self._make_cross_config_pairs(
                divergent_pair="C1_1t_noopt_vs_C4_4t_opt"
            ),
        }
        fault_a_ok, fault_b_ok, fault_c_ok = self._make_passing_faults()
        fault_c_bad = {
            "k_processes": 1,
            "cross_process_comparisons": [{
                "first_divergent_full": {"layer_idx": 1, "tensor_name": "layer_1"},
                "first_divergent_net": {"layer_idx": 1, "tensor_name": "layer_1", "max_ulp_f32": 99},
                "per_layer": [
                    {"tensor_name": "layer_0", "bitwise_identical": True},
                    {"tensor_name": "logits", "bitwise_identical": False},
                ],
            }]
        }

        v1 = harness.evaluate_protocol_verdict(
            clean_isolated=clean_ok, clean_hashseed=clean_ok, ort_matrix=ort_ok,
            fault_a=fault_a_ok, fault_b=fault_b_ok, fault_c=fault_c_ok,
        )
        self.assertEqual(v1["synthetic_runtime_verdict"], "POTWIERDZONO_BIT_EXACT")
        self.assertEqual(v1["historical_roadmap_line77_verdict"], "nierozstrzygnięte")

        v2 = harness.evaluate_protocol_verdict(
            clean_isolated=clean_bad, clean_hashseed=clean_ok, ort_matrix=ort_ok,
            fault_a=fault_a_ok, fault_b=fault_b_ok, fault_c=fault_c_ok,
        )
        self.assertEqual(v2["synthetic_runtime_verdict"], "ROZBIEZNOSC_ODTWORZONA")
        self.assertEqual(v2["historical_roadmap_line77_verdict"], "HIPOTEZA_RUNTIME_POTWIERDZONA_SYNTETYCZNIE")

        v3 = harness.evaluate_protocol_verdict(
            clean_isolated=clean_ok, clean_hashseed=clean_ok, ort_matrix=ort_drift,
            fault_a=fault_a_ok, fault_b=fault_b_ok, fault_c=fault_c_ok,
        )
        self.assertEqual(
            v3["synthetic_runtime_verdict"],
            "BIT_EXACT_W_RAMACH_KONFIGURACJI_DRYF_MIEDZY_KONFIGURACJAMI",
        )
        self.assertEqual(v3["historical_roadmap_line77_verdict"], "nierozstrzygnięte")

        v4 = harness.evaluate_protocol_verdict(
            clean_isolated=clean_ok, clean_hashseed=clean_ok, ort_matrix=ort_ok,
            fault_a=fault_a_ok, fault_b=fault_b_ok, fault_c=fault_c_bad,
        )
        self.assertEqual(v4["synthetic_runtime_verdict"], "AWARIA_NARZEDZIA_DIAGNOSTYCZNEGO")
        self.assertEqual(v4["fault_injector_accuracy"]["passed_count"], 2)

    def test_protocol_verdict_rejects_internal_ort_config_repeatability_drift(self) -> None:
        """Within-config ORT drift (e.g. 2nd repetition of C4_4t_opt) must block POTWIERDZONO_BIT_EXACT."""
        clean_ok = {"cross_process_all_bit_exact": True, "intra_process_all_bit_exact": True}
        fault_a_ok, fault_b_ok, fault_c_ok = self._make_passing_faults()

        # Case 1: traces[0] matches across configs, but C4_4t_opt drifted on 2nd process
        ort_cross_proc_drift = {
            "configs": self._make_ort_configs(
                {"C4_4t_opt": {"cross_process_all_bit_exact": False, "intra_process_all_bit_exact": True}}
            ),
            "cross_config_pairs": self._make_cross_config_pairs(),
        }
        v_cp = harness.evaluate_protocol_verdict(
            clean_isolated=clean_ok, clean_hashseed=clean_ok, ort_matrix=ort_cross_proc_drift,
            fault_a=fault_a_ok, fault_b=fault_b_ok, fault_c=fault_c_ok,
        )
        self.assertFalse(v_cp["ort_per_config_internal_bit_exact"])
        self.assertEqual(v_cp["synthetic_runtime_verdict"], "ROZBIEZNOSC_ODTWORZONA")

        # Case 2: C4_4t_opt drifted across warm calls inside one process
        ort_intra_proc_drift = {
            "configs": self._make_ort_configs(
                {"C4_4t_opt": {"cross_process_all_bit_exact": True, "intra_process_all_bit_exact": False}}
            ),
            "cross_config_pairs": self._make_cross_config_pairs(),
        }
        v_ip = harness.evaluate_protocol_verdict(
            clean_isolated=clean_ok, clean_hashseed=clean_ok, ort_matrix=ort_intra_proc_drift,
            fault_a=fault_a_ok, fault_b=fault_b_ok, fault_c=fault_c_ok,
        )
        self.assertFalse(v_ip["ort_per_config_internal_bit_exact"])
        self.assertEqual(v_ip["synthetic_runtime_verdict"], "ROZBIEZNOSC_ODTWORZONA")

    def test_protocol_verdict_raises_value_error_on_malformed_schema_or_non_bools(self) -> None:
        """Malformed ORT configs/pairs or non-bool flags ('false', 0, 1, None) raise ValueError."""
        clean_ok = {"cross_process_all_bit_exact": True, "intra_process_all_bit_exact": True}
        fault_a_ok, fault_b_ok, fault_c_ok = self._make_passing_faults()
        valid_ort = {
            "configs": self._make_ort_configs(),
            "cross_config_pairs": self._make_cross_config_pairs(),
        }

        # 1. Empty configs={} must raise ValueError (not fall into ROZBIEZNOSC_ODTWORZONA)
        with self.assertRaises(ValueError):
            harness.evaluate_protocol_verdict(
                clean_isolated=clean_ok,
                clean_hashseed=clean_ok,
                ort_matrix={"configs": {}, "cross_config_pairs": self._make_cross_config_pairs()},
                fault_a=fault_a_ok,
                fault_b=fault_b_ok,
                fault_c=fault_c_ok,
            )

        # 2. Partial configs (3 of 4) and extra unexpected config key raise ValueError
        partial_configs = self._make_ort_configs()
        partial_configs.pop("C4_4t_opt")
        with self.assertRaises(ValueError):
            harness.evaluate_protocol_verdict(
                clean_isolated=clean_ok,
                clean_hashseed=clean_ok,
                ort_matrix={"configs": partial_configs, "cross_config_pairs": self._make_cross_config_pairs()},
                fault_a=fault_a_ok,
                fault_b=fault_b_ok,
                fault_c=fault_c_ok,
            )
        extra_configs = self._make_ort_configs()
        extra_configs["C5_extra"] = {"cross_process_all_bit_exact": True, "intra_process_all_bit_exact": True}
        with self.assertRaises(ValueError):
            harness.evaluate_protocol_verdict(
                clean_isolated=clean_ok,
                clean_hashseed=clean_ok,
                ort_matrix={"configs": extra_configs, "cross_config_pairs": self._make_cross_config_pairs()},
                fault_a=fault_a_ok,
                fault_b=fault_b_ok,
                fault_c=fault_c_ok,
            )

        # 3. Missing, empty, short, string, duplicate, or unknown cross_config_pairs raise ValueError
        valid_pairs = self._make_cross_config_pairs()
        dup_pairs = list(valid_pairs[:4]) + [dict(valid_pairs[0])]
        unknown_pairs = list(valid_pairs[:4]) + [
            {"pair": "C1_1t_noopt_vs_C9_unknown", "first_divergent_net": {"bitwise_identical": True}}
        ]
        bad_pair_matrices: list[tuple[str, dict[str, object]]] = [
            ("missing_key", {"configs": self._make_ort_configs()}),
            ("none_pairs", {"configs": self._make_ort_configs(), "cross_config_pairs": None}),
            ("empty_pairs", {"configs": self._make_ort_configs(), "cross_config_pairs": []}),
            ("short_4_pairs", {"configs": self._make_ort_configs(), "cross_config_pairs": valid_pairs[:4]}),
            ("bare_5char_str", {"configs": self._make_ort_configs(), "cross_config_pairs": "abcde"}),
            ("duplicate_pair", {"configs": self._make_ort_configs(), "cross_config_pairs": dup_pairs}),
            ("unknown_pair", {"configs": self._make_ort_configs(), "cross_config_pairs": unknown_pairs}),
        ]
        for label, bad_ort in bad_pair_matrices:
            with self.assertRaises(ValueError, msg=f"case={label}"):
                harness.evaluate_protocol_verdict(
                    clean_isolated=clean_ok,
                    clean_hashseed=clean_ok,
                    ort_matrix=bad_ort,
                    fault_a=fault_a_ok,
                    fault_b=fault_b_ok,
                    fault_c=fault_c_ok,
                )

        # 4. Strict bool enforcement: string "false"/"true", int 0/1, None all raise ValueError
        for bad_val in ("false", "true", 0, 1, None):
            # In clean_isolated (also verify eager check when first flag is False)
            with self.assertRaises(ValueError, msg=f"clean_iso cross={bad_val!r}"):
                harness.evaluate_protocol_verdict(
                    clean_isolated={"cross_process_all_bit_exact": bad_val, "intra_process_all_bit_exact": True},
                    clean_hashseed=clean_ok,
                    ort_matrix=valid_ort,
                    fault_a=fault_a_ok,
                    fault_b=fault_b_ok,
                    fault_c=fault_c_ok,
                )
            with self.assertRaises(ValueError, msg=f"clean_iso intra={bad_val!r}"):
                harness.evaluate_protocol_verdict(
                    clean_isolated={"cross_process_all_bit_exact": False, "intra_process_all_bit_exact": bad_val},
                    clean_hashseed=clean_ok,
                    ort_matrix=valid_ort,
                    fault_a=fault_a_ok,
                    fault_b=fault_b_ok,
                    fault_c=fault_c_ok,
                )
            # In clean_hashseed
            with self.assertRaises(ValueError, msg=f"clean_hs intra={bad_val!r}"):
                harness.evaluate_protocol_verdict(
                    clean_isolated=clean_ok,
                    clean_hashseed={"cross_process_all_bit_exact": True, "intra_process_all_bit_exact": bad_val},
                    ort_matrix=valid_ort,
                    fault_a=fault_a_ok,
                    fault_b=fault_b_ok,
                    fault_c=fault_c_ok,
                )
            # In ort_matrix['configs'] (with C1 False so short-circuit cannot hide C4's bad value!)
            with self.assertRaises(ValueError, msg=f"ort_cfg={bad_val!r}"):
                harness.evaluate_protocol_verdict(
                    clean_isolated=clean_ok,
                    clean_hashseed=clean_ok,
                    ort_matrix={
                        "configs": self._make_ort_configs({
                            "C1_1t_noopt": {"cross_process_all_bit_exact": False, "intra_process_all_bit_exact": True},
                            "C4_4t_opt": {"cross_process_all_bit_exact": True, "intra_process_all_bit_exact": bad_val},
                        }),
                        "cross_config_pairs": self._make_cross_config_pairs(),
                    },
                    fault_a=fault_a_ok,
                    fault_b=fault_b_ok,
                    fault_c=fault_c_ok,
                )
            # In ort_matrix['cross_config_pairs'] (with earlier pair False so short-circuit cannot hide it!)
            with self.assertRaises(ValueError, msg=f"ort_pair={bad_val!r}"):
                harness.evaluate_protocol_verdict(
                    clean_isolated=clean_ok,
                    clean_hashseed=clean_ok,
                    ort_matrix={
                        "configs": self._make_ort_configs(),
                        "cross_config_pairs": self._make_cross_config_pairs(
                            divergent_pair="C1_1t_noopt_vs_C2_1t_opt",
                            override_value={"C3_4t_noopt_vs_C4_4t_opt": bad_val},
                        ),
                    },
                    fault_a=fault_a_ok,
                    fault_b=fault_b_ok,
                    fault_c=fault_c_ok,
                )


class TestAimMultiAndSubprocessHarness(unittest.TestCase):
    """End-to-end tests using real `aim_lang.net.multi.read_multi`, ORT CPU, and fresh OS processes."""

    tmp_dir: Path
    assets: dict

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="aim_powtarzalnosc_"))
        cls.assets = harness.build_synthetic_assets(cls.tmp_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.tmp_dir.exists():
            shutil.rmtree(cls.tmp_dir)

    def test_read_multi_compiles_both_variants_with_shared_aimdata(self) -> None:
        canon_path = Path(self.assets["canon_aim_path"])
        reord_path = Path(self.assets["reordered_aim_path"])
        m_canon, rep_canon = harness.read_multi(canon_path.read_text(encoding="utf-8"), canon_path, inspect=False)
        m_reord, rep_reord = harness.read_multi(reord_path.read_text(encoding="utf-8"), reord_path, inspect=False)

        self.assertEqual([o.name for o in m_canon.graph.output], list(harness.NETWORK_OUTPUT_NAMES))
        self.assertEqual([o.name for o in m_reord.graph.output], list(harness.NETWORK_OUTPUT_NAMES))
        self.assertEqual(rep_canon["nodes"], rep_reord["nodes"])
        self.assertIn(self.assets["aimdata_sha256"], canon_path.read_text(encoding="utf-8"))
        self.assertIn(self.assets["aimdata_sha256"], reord_path.read_text(encoding="utf-8"))

        # Tampered sha256 must be rejected by real `read_multi`
        bad_src = canon_path.read_text(encoding="utf-8").replace(
            self.assets["aimdata_sha256"], "0" * 64
        )
        with self.assertRaises(ValueError):
            harness.read_multi(bad_src, canon_path, inspect=False)

    def test_clean_cross_process_and_cold_vs_warm_zero_ulp(self) -> None:
        canon_aim = Path(self.assets["canon_aim_path"])
        input_x = Path(self.assets["input_x_path"])

        # 3 fresh strict `-I -B` subprocesses, 4 sequential calls each
        suite_iso, traces_iso = harness.run_multiprocess_suite(
            suite_name="test_clean_iso",
            aim_path=canon_aim,
            input_x_path=input_x,
            k_processes=3,
            num_calls=4,
            isolation_mode="strict_I",
            fault_mode="clean",
            intra_op_threads=1,
            inter_op_threads=1,
            opt_level="DISABLE_ALL",
        )
        self.assertEqual(suite_iso["unique_os_pids"], 3)
        self.assertTrue(suite_iso["cross_process_all_bit_exact"])
        self.assertTrue(suite_iso["intra_process_all_bit_exact"])
        self.assertEqual(suite_iso["cross_process_max_ulp_f32"], 0)
        self.assertTrue(all(w["python_flags"]["isolated"] for w in suite_iso["workers"]))
        self.assertTrue(all(w["python_flags"]["dont_write_bytecode"] for w in suite_iso["workers"]))

        # 3 fresh `-s -P -B` subprocesses with PYTHONHASHSEED=0, 1, 2 and ORT_ENABLE_ALL
        suite_hs, traces_hs = harness.run_multiprocess_suite(
            suite_name="test_clean_hashseed",
            aim_path=canon_aim,
            input_x_path=input_x,
            k_processes=3,
            num_calls=4,
            isolation_mode="hashseed_sPB",
            fault_mode="clean",
            intra_op_threads=1,
            inter_op_threads=1,
            opt_level="ENABLE_ALL",
            reference_trace=traces_iso[0],
        )
        self.assertEqual(suite_hs["unique_os_pids"], 3)
        self.assertEqual(suite_hs["unique_hash_probe_L0"], 3)
        self.assertTrue(suite_hs["cross_process_all_bit_exact"])
        self.assertTrue(suite_hs["intra_process_all_bit_exact"])
        self.assertEqual(suite_hs["cross_process_max_ulp_f32"], 0)
        self.assertEqual(len(traces_hs), 3)

    def test_ort_thread_and_opt_configs_in_fresh_subprocesses(self) -> None:
        canon_aim = Path(self.assets["canon_aim_path"])
        input_x = Path(self.assets["input_x_path"])
        w1 = harness.spawn_worker_subprocess(
            aim_path=canon_aim,
            input_x_path=input_x,
            hash_seed=0,
            isolation_mode="strict_I",
            num_calls=4,
            intra_op_threads=1,
            inter_op_threads=1,
            opt_level="DISABLE_ALL",
        )
        w4 = harness.spawn_worker_subprocess(
            aim_path=canon_aim,
            input_x_path=input_x,
            hash_seed=1,
            isolation_mode="strict_I",
            num_calls=4,
            intra_op_threads=4,
            inter_op_threads=1,
            opt_level="ENABLE_ALL",
        )
        self.assertNotEqual(w1["pid"], w4["pid"])
        self.assertEqual(w1["ort_config"]["intra_op_threads"], 1)
        self.assertEqual(w4["ort_config"]["intra_op_threads"], 4)
        self.assertEqual(w1["ort_config"]["opt_level"], "DISABLE_ALL")
        self.assertEqual(w4["ort_config"]["opt_level"], "ENABLE_ALL")
        # Both intra-process sequences must be bit-exact
        self.assertTrue(all(c["first_divergent_full"]["bitwise_identical"] for c in w1["intra_process_call1_vs_later"]))
        self.assertTrue(all(c["first_divergent_full"]["bitwise_identical"] for c in w4["intra_process_call1_vs_later"]))

    def test_fault_a_unseeded_set_tiebreak_localized_across_hashseeds(self) -> None:
        canon_aim = Path(self.assets["canon_aim_path"])
        input_x = Path(self.assets["input_x_path"])
        w_ref = harness.spawn_worker_subprocess(
            aim_path=canon_aim,
            input_x_path=input_x,
            hash_seed=1,
            isolation_mode="hashseed_sPB",
            num_calls=2,
            fault_mode="clean",
        )
        ref_trace = harness._decode_trace(w_ref["call1_tensors"])

        # PYTHONHASHSEED=0 vs PYTHONHASHSEED=1 deterministically flips L0_block vs L1_block tie-break
        w_s0 = harness.spawn_worker_subprocess(
            aim_path=canon_aim,
            input_x_path=input_x,
            hash_seed=0,
            isolation_mode="hashseed_sPB",
            num_calls=2,
            fault_mode="unseeded_set_tiebreak",
        )
        w_s1 = harness.spawn_worker_subprocess(
            aim_path=canon_aim,
            input_x_path=input_x,
            hash_seed=1,
            isolation_mode="hashseed_sPB",
            num_calls=2,
            fault_mode="unseeded_set_tiebreak",
        )
        self.assertNotEqual(w_s0["selector"]["selected_blocks"], w_s1["selector"]["selected_blocks"])
        t0 = harness._decode_trace(w_s0["call1_tensors"])
        t1 = harness._decode_trace(w_s1["call1_tensors"])

        loc_full = harness.locate_first_divergent_layer(t0, t1)
        loc_net = harness.locate_first_divergent_layer(harness._net_only(t0), harness._net_only(t1))
        self.assertEqual(loc_full.layer_idx, -1)
        self.assertEqual(loc_full.tensor_name, "block_precision_mask")
        self.assertFalse(loc_full.bitwise_identical)
        self.assertEqual(loc_net.layer_idx, 0)
        self.assertEqual(loc_net.tensor_name, "layer_0")
        self.assertFalse(loc_net.bitwise_identical)

        diffs = harness.summarize_trace_diffs(t0, t1)
        logits_row = next(r for r in diffs if r["tensor_name"] == "logits")
        self.assertEqual(logits_row["texts_diverged"], harness.BATCH_TEXTS)
        # Ensure one of the two matches clean canonical reference and the other diverges from it
        self.assertTrue(
            harness.locate_first_divergent_layer(ref_trace, t1).bitwise_identical
            or harness.locate_first_divergent_layer(ref_trace, t0).bitwise_identical
        )

    def test_fault_b_stateful_first_call_drift_localized_at_layer_2(self) -> None:
        canon_aim = Path(self.assets["canon_aim_path"])
        input_x = Path(self.assets["input_x_path"])
        w = harness.spawn_worker_subprocess(
            aim_path=canon_aim,
            input_x_path=input_x,
            hash_seed=0,
            isolation_mode="strict_I",
            num_calls=4,
            fault_mode="stateful_first_call_drift",
        )
        # Call #1 vs #2, #3, #4 must all localize strictly to layer_2
        for comp in w["intra_process_call1_vs_later"]:
            self.assertEqual(comp["first_divergent_full"]["layer_idx"], 2)
            self.assertEqual(comp["first_divergent_full"]["tensor_name"], "layer_2")
            self.assertFalse(comp["first_divergent_full"]["bitwise_identical"])
            per_layer = {r["tensor_name"]: r for r in comp["per_layer"]}
            self.assertTrue(per_layer["block_precision_mask"]["bitwise_identical"])
            self.assertTrue(per_layer["layer_0"]["bitwise_identical"])
            self.assertTrue(per_layer["layer_1"]["bitwise_identical"])
            self.assertFalse(per_layer["layer_2"]["bitwise_identical"])
            self.assertFalse(per_layer["layer_3"]["bitwise_identical"])
            self.assertFalse(per_layer["logits"]["bitwise_identical"])
        # Calls #2, #3, #4 must be bit-exact with each other
        for warm in w["intra_process_warm_vs_warm"]:
            self.assertTrue(warm["first_divergent_full"]["bitwise_identical"])

    def test_fault_c_reordered_reduction_1_to_4_ulp_at_layer_1(self) -> None:
        canon_aim = Path(self.assets["canon_aim_path"])
        reord_aim = Path(self.assets["reordered_aim_path"])
        input_x = Path(self.assets["input_x_path"])

        for opt_level in ("DISABLE_ALL", "ENABLE_ALL"):
            w_ref = harness.spawn_worker_subprocess(
                aim_path=canon_aim,
                input_x_path=input_x,
                hash_seed=0,
                isolation_mode="strict_I",
                num_calls=2,
                fault_mode="clean",
                opt_level=opt_level,
            )
            w_cand = harness.spawn_worker_subprocess(
                aim_path=reord_aim,
                input_x_path=input_x,
                hash_seed=1,
                isolation_mode="strict_I",
                num_calls=2,
                fault_mode="reordered_reduction_ulp_drift",
                opt_level=opt_level,
            )
            t_ref = harness._decode_trace(w_ref["call1_tensors"])
            t_cand = harness._decode_trace(w_cand["call1_tensors"])

            loc = harness.locate_first_divergent_layer(t_ref, t_cand)
            self.assertEqual(loc.layer_idx, 1, f"Failed for opt_level={opt_level}")
            self.assertEqual(loc.tensor_name, "layer_1")
            self.assertFalse(loc.bitwise_identical)
            self.assertIsInstance(loc.max_ulp_f32, int)
            self.assertGreaterEqual(loc.max_ulp_f32, 1)
            self.assertLessEqual(loc.max_ulp_f32, 4)

            per_layer = {r["tensor_name"]: r for r in harness.summarize_trace_diffs(t_ref, t_cand)}
            self.assertTrue(per_layer["layer_0"]["bitwise_identical"])
            self.assertEqual(per_layer["layer_0"]["max_ulp_f32"], 0)
            self.assertFalse(per_layer["layer_2"]["bitwise_identical"])
            self.assertFalse(per_layer["layer_3"]["bitwise_identical"])
            self.assertFalse(per_layer["logits"]["bitwise_identical"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
