"""Unit tests for ffn_net_exporter.py (pure-Python safetensors, real .aimdata, build_net, read_multi, ORT)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
AIM_REPO = THIS_DIR.parents[1]
for p in (THIS_DIR, AIM_REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aim_lang.net.build import build_net  # noqa: E402
from aim_lang.net.multi import read_multi  # noqa: E402
from aim_lang.net.syntax import If as IfNode, parse_net  # noqa: E402
import ffn_aim_proto as proto  # noqa: E402
import ffn_controls as controls  # noqa: E402
import ffn_net_exporter as exp  # noqa: E402
import ffn_v2_exporter as exp2  # noqa: E402


def _disk_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestSafetensorsPurePython(unittest.TestCase):
    def test_roundtrip_f32_bf16_i64_and_determinism(self) -> None:
        rng = np.random.default_rng(7)
        a_f32 = rng.standard_normal((5, 7)).astype(np.float32)
        b_f32 = np.array([0.0, -0.0, 1.0, 1.5, 3.1415927, np.inf, -np.inf, np.nan], dtype=np.float32)
        b_bf16 = exp.f32_to_bf16_bits(b_f32)
        ids = np.array([10, 42, 99], dtype=np.int64)

        b1, sha1, hdr1 = exp.serialize_safetensors(
            {"z_ids": ("I64", ids), "a_mat": ("F32", a_f32), "b_vec": ("BF16", b_f32)},
            metadata={"k": "3", "d": "7"},
        )
        b2, sha2, _ = exp.serialize_safetensors(
            {"a_mat": ("F32", a_f32), "b_vec": ("BF16", b_bf16), "z_ids": ("I64", ids)},
            metadata={"d": "7", "k": "3"},
        )
        self.assertEqual(b1, b2)
        self.assertEqual(sha1, sha2)
        hdr_len = struct.unpack_from("<Q", b1, 0)[0]
        self.assertEqual(hdr_len % 8, 0)

        hdr_read, decoded = exp.read_safetensors(b1)
        self.assertEqual(hdr_read["__metadata__"], {"d": "7", "k": "3"})
        self.assertEqual(list(hdr1.keys()), ["__metadata__", "a_mat", "b_vec", "z_ids"])
        np.testing.assert_array_equal(decoded["a_mat"][1], a_f32)
        np.testing.assert_array_equal(decoded["b_vec"][1], b_bf16)
        np.testing.assert_array_equal(decoded["z_ids"][1], ids)

        b_dec = exp.bf16_bits_to_f32(decoded["b_vec"][1])
        self.assertEqual(np.signbit(b_dec[0]), False)
        self.assertEqual(np.signbit(b_dec[1]), True)
        self.assertTrue(np.isposinf(b_dec[5]))
        self.assertTrue(np.isneginf(b_dec[6]))
        self.assertTrue(np.isnan(b_dec[7]))

        tie_even = np.float32(1.0 + 2.0**-8)
        tie_odd = np.float32(1.0 + 2.0**-7 + 2.0**-8)
        self.assertEqual(exp.bf16_bits_to_f32(exp.f32_to_bf16_bits(np.array([tie_even])))[0], np.float32(1.0))
        self.assertEqual(
            exp.bf16_bits_to_f32(exp.f32_to_bf16_bits(np.array([tie_odd])))[0],
            np.float32(1.0 + 2.0**-6),
        )

    def test_corrupt_safetensors_rejected(self) -> None:
        blob, _, _ = exp.serialize_safetensors({"x": ("F32", np.zeros((2, 2), dtype=np.float32))})
        with self.assertRaises(ValueError):
            exp.read_safetensors(blob[:4])
        with self.assertRaises(ValueError):
            exp.read_safetensors(blob[:-1])
        with self.assertRaises(ValueError):
            exp.read_safetensors(blob + b"\x00")
        bad_hdr = json.dumps({
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
        }).encode("utf-8")
        with self.assertRaises(ValueError):
            exp.read_safetensors(struct.pack("<Q", len(bad_hdr)) + bad_hdr + b"\x00" * 16)


class TestMapperAndValidation(unittest.TestCase):
    def test_sorted_token_mapper_and_oov(self) -> None:
        mapper = exp.SortedTokenMapper(sorted_ids=[5, 10, 42], fallback_idx=0, vocab_size=100)
        got = mapper.map_ids(np.array([[5, 99, 42], [-1, 10, 0]], dtype=np.int64))
        np.testing.assert_array_equal(got, np.array([[1, 0, 3], [0, 2, 0]], dtype=np.int64))
        with self.assertRaises(ValueError):
            mapper.map_ids([100], reject_oov=True)
        with self.assertRaises(ValueError):
            mapper.map_ids([-1], reject_oov=True)
        m2 = exp.SortedTokenMapper(sorted_ids=[5, 10, 42], fallback_idx=2)
        np.testing.assert_array_equal(m2.map_ids([5, 10, 99, 42]), np.array([0, 1, 2, 3], dtype=np.int64))
        for bad in ([10, 5], [5, 5], [1.5], [True]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                exp.SortedTokenMapper(sorted_ids=bad)  # type: ignore[arg-type]

    def test_export_rejects_bad_group_negative_delta_nonfinite_and_overwrite(self) -> None:
        rng = np.random.default_rng(1)
        d, H = 8, 16
        wg = rng.standard_normal((d, H))
        wu = rng.standard_normal((d, H))
        wd = rng.standard_normal((d, H))
        rule = {"family": "constant", "mu": np.zeros(d)}
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for bad_s in ([3, 1], [2, 2], [1.9], [True], [16]):
                with self.assertRaises(ValueError, msg=repr(bad_s)):
                    exp.export_hybrid_bundle(
                        td, name="bad", w_gate=wg, w_up=wu, w_down=wd, group_s=bad_s, rule=rule,
                        allow_negative_byte_delta=True,
                    )
            with self.assertRaises(ValueError):
                exp.export_hybrid_bundle(
                    td, name="sieć", w_gate=wg, w_up=wu, w_down=wd, group_s=[0, 1], rule=rule,
                    allow_negative_byte_delta=True,
                )
            pw_rule = {
                "family": "piecewise_2way",
                "u": np.ones(d), "tau": 0.0,
                "mu_lo": np.zeros(d), "mu_hi": np.zeros(d),
                "w_hi": np.ones(d), "v_hi": np.ones(d), "c_hi": 0.0,
            }
            with self.assertRaises(ValueError):
                exp.export_hybrid_bundle(
                    td, name="neg_delta", w_gate=wg, w_up=wu, w_down=wd, group_s=[0], rule=pw_rule,
                    allow_negative_byte_delta=False,
                )
            # Non-finite and float32-overflow (1e39) values MUST be rejected with zero orphan files
            for bad_val in (float("nan"), float("inf"), 1e39):
                wg_bad = wg.copy()
                wg_bad[0, 3] = bad_val
                with self.assertRaises(ValueError, msg=repr(bad_val)):
                    exp.export_hybrid_bundle(
                        td, name="bad_val", w_gate=wg_bad, w_up=wu, w_down=wd, group_s=[0, 1], rule=rule,
                        allow_negative_byte_delta=True,
                    )
                with self.assertRaises(ValueError, msg=repr(bad_val)):
                    exp.export_hybrid_bundle(
                        td, name="bad_rule", w_gate=wg, w_up=wu, w_down=wd, group_s=[0, 1],
                        rule={"family": "constant", "mu": np.full(d, bad_val)},
                        allow_negative_byte_delta=True,
                    )
            self.assertEqual(list(td_p.iterdir()), [])

            # overwrite=False prevents clobbering existing files
            exp.export_hybrid_bundle(
                td, name="once", w_gate=wg, w_up=wu, w_down=wd, group_s=[0, 1], rule=rule,
                allow_negative_byte_delta=True,
            )
            with self.assertRaises(FileExistsError):
                exp.export_hybrid_bundle(
                    td, name="once", w_gate=wg, w_up=wu, w_down=wd, group_s=[0, 1], rule=rule,
                    allow_negative_byte_delta=True, overwrite=False,
                )
            exp.export_hybrid_bundle(
                td, name="once", w_gate=wg, w_up=wu, w_down=wd, group_s=[0, 1], rule=rule,
                allow_negative_byte_delta=True, overwrite=True,
            )


class TestExportsRealCompileAndORT(unittest.TestCase):
    def test_all_four_rule_kinds_build_net_read_multi_and_ort(self) -> None:
        rng = np.random.default_rng(2027)
        d, H = 16, 48
        proto_layer = proto.SwiGLULayer.random(d, H, seed=2027, dtype=np.float64)
        wg, wu, wd = exp.weights_from_proto_layer(proto_layer)
        S = [1, 4, 7, 11, 15, 22, 31, 40]
        comp, _ = proto_layer.partition(S)
        x4 = rng.standard_normal((4, d)).astype(np.float32)
        x1 = x4[:1]
        toks4 = np.array([12, 99, -7, 3], dtype=np.int64)  # includes both positive and negative OOV IDs!
        y_sc1 = comp.forward(x1, dtype=np.float32)
        y_sc4 = comp.forward(x4, dtype=np.float32)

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
                "c": 0.35,
            },
            "piecewise_2way": {
                "family": "threshold_rank1",
                "u": rng.standard_normal(d),
                "tau": 0.15,
                "mu_lo": rng.standard_normal(d) * 0.05,
                "mu_hi": rng.standard_normal(d) * 0.1,
                "x_hi_mean": rng.standard_normal(d) * 0.1,
                "w_hi": rng.standard_normal(d) * 0.2,
                "v_hi": rng.standard_normal(d) * 0.2,
            },
        }

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for kind, raw_rule in rules.items():
                name = f"hyb_{kind}"
                manifest = exp.export_hybrid_bundle(
                    td, name=name, w_gate=wg, w_up=wu, w_down=wd,
                    group_s=S, rule=raw_rule, storage_dtype="F32", seq_len=1,
                    allow_negative_byte_delta=False,
                )
                self.assertGreater(manifest["bytes"]["actual_file_savings_bytes"], 0, msg=kind)
                self.assertEqual(manifest["bytes"]["removed_payload_bytes"], proto.bytes_removed(d, len(S), "fp32"))

                # 1) Verify on-disk bytes are LF-exact and match EVERY SHA-256 in manifest!
                for fname, expected_sha in manifest["sha256"].items():
                    if fname == "orig_safetensors":
                        continue
                    fp = td_p / fname
                    self.assertTrue(fp.exists(), msg=fname)
                    self.assertEqual(_disk_sha256(fp), expected_sha, msg=fname)
                    if fname.endswith((".aim", ".json")):
                        self.assertNotIn(b"\r\n", fp.read_bytes(), msg=fname)

                # 2) Compile standard `.aim` with REAL `aim_lang.net.build.build_net` & run in ORT!
                aim_src = (td_p / manifest["aim_file"]).read_text(encoding="utf-8")
                ast = parse_net(aim_src)
                if kind == "piecewise_2way":
                    self.assertTrue(any(isinstance(s, IfNode) for s in ast.steps))
                    with self.assertRaises(ValueError):
                        exp.export_hybrid_bundle(
                            td, name=f"{name}_bad_seq4", w_gate=wg, w_up=wu, w_down=wd,
                            group_s=S, rule=raw_rule, storage_dtype="F32", seq_len=4,
                            allow_negative_byte_delta=True,
                        )
                st_name = manifest["lookup_safetensors_file"] or f"{name}.safetensors"
                onnx_net = build_net(ast, {st_name: (td_p / st_name).read_bytes()})

                norm_kind, norm_rule = exp._normalize_rule(raw_rule, d)
                y_s1 = exp.eval_normalized_rule(norm_kind, norm_rule, x1, tok_ids=toks4[:1], dtype=np.float32)
                if kind == "token_table":
                    mapper = exp.SortedTokenMapper(sorted_ids=norm_rule["sorted_ids"], fallback_idx=0)
                    ort_net = exp2.run_ort_and_compare(onnx_net, {"tok_idx": mapper.map_ids(toks4[:1])}, [y_s1])
                else:
                    ort_net = exp2.run_ort_and_compare(onnx_net, {"x": x1}, [(y_sc1 + y_s1).astype(np.float32)])
                self.assertLess(ort_net["metrics"][0]["rel_l2"], 1e-5, msg=(kind, ort_net["metrics"]))

                # 3) Compile `.multi.aim` + REAL `.aimdata` with REAL `aim_lang.net.multi.read_multi` & run in ORT!
                multi_path = td_p / manifest["multi_aim_file"]
                onnx_multi, multi_rep = read_multi(multi_path.read_text(encoding="utf-8"), multi_path)
                self.assertTrue(multi_rep["weights_verified"])
                feeds1 = {"x": x1, "tok_id": toks4[:1]} if kind == "token_table" else {"x": x1}
                ort_m1 = exp2.run_ort_and_compare(
                    onnx_multi, feeds1, [(y_sc1 + y_s1).astype(np.float32), y_sc1, y_s1]
                )
                for m in ort_m1["metrics"]:
                    self.assertLess(m["rel_l2"], 1e-5, msg=(kind, m))

                # 4) seq_len=4 multi-token export (verifies `Expand` for `constant` and raw OOV `tok_id` for `token_table`)
                if kind != "piecewise_2way":
                    man4 = exp.export_hybrid_bundle(
                        td, name=f"{name}_s4", w_gate=wg, w_up=wu, w_down=wd,
                        group_s=S, rule=raw_rule, storage_dtype="F32", seq_len=4,
                        allow_negative_byte_delta=True,
                    )
                    mp4 = td_p / man4["multi_aim_file"]
                    onnx_m4, rep4 = read_multi(mp4.read_text(encoding="utf-8"), mp4)
                    self.assertTrue(rep4["weights_verified"])
                    y_s4 = exp.eval_normalized_rule(norm_kind, norm_rule, x4, tok_ids=toks4, dtype=np.float32)
                    feeds4 = {"x": x4, "tok_id": toks4} if kind == "token_table" else {"x": x4}
                    ort_m4 = exp2.run_ort_and_compare(
                        onnx_m4, feeds4, [(y_sc4 + y_s4).astype(np.float32), y_sc4, y_s4]
                    )
                    self.assertEqual(ort_m4["metrics"][2]["shape"], [4, d])
                    self.assertLess(ort_m4["metrics"][2]["rel_l2"], 1e-5)

                # 5) BF16 export: omits incompatible `.aim`, emits native BF16 `.safetensors` + `.aimdata` + `.multi.aim`
                bf_man = exp.export_hybrid_bundle(
                    td, name=f"{name}_bf16", w_gate=wg, w_up=wu, w_down=wd,
                    group_s=S, rule=raw_rule, storage_dtype="BF16", seq_len=4,
                    allow_negative_byte_delta=True,
                )
                self.assertIsNone(bf_man["aim_file"])
                self.assertFalse((td_p / f"{name}_bf16.aim").exists())
                self.assertEqual(bf_man["bytes"]["removed_payload_bytes"], proto.bytes_removed(d, len(S), "bf16"))
                _, bf_tensors = exp.read_safetensors(td_p / f"{name}_bf16.safetensors")
                self.assertEqual(bf_tensors["gate_sc"][0], "BF16")
                self.assertEqual(bf_tensors["gate_sc"][1].dtype, np.uint16)
                mp_bf = td_p / bf_man["multi_aim_file"]
                onnx_bf, rep_bf = read_multi(mp_bf.read_text(encoding="utf-8"), mp_bf)
                self.assertTrue(rep_bf["weights_verified"])
                y_s4 = exp.eval_normalized_rule(norm_kind, norm_rule, x4, tok_ids=toks4, dtype=np.float32)
                feeds_bf = {"x": x4, "tok_id": toks4} if kind == "token_table" else {"x": x4}
                ort_bf = exp2.run_ort_and_compare(
                    onnx_bf, feeds_bf, [(y_sc4 + y_s4).astype(np.float32), y_sc4, y_s4]
                )
                # BF16 has ~7-bit mantissa (~0.8% quantization tolerance)
                self.assertLess(ort_bf["metrics"][0]["rel_l2"], 2e-2, msg=(kind, "bf16", ort_bf["metrics"]))

    def test_export_from_real_punkt6_lock_1_3(self) -> None:
        cfg = controls.MiniTransformerConfig(vocab_size=32, d_model=16, d_ff=48, n_layers=3, n_heads=2)
        model = controls.init_random_transformer(cfg, seed=17)
        rng = np.random.default_rng(17)
        toks_all = np.stack([rng.choice(32, size=8, replace=False) for _ in range(16)], axis=0).astype(np.int64)
        stage_a = controls.TokenDataset(ids=[f"a_{i}" for i in range(8)], tokens=toks_all[:8])
        stage_b_ids = [f"b_{i}" for i in range(8)]
        lock = controls.build_stage_a_lock(
            model, stage_a, stage_b_ids,
            target_layer=1, group_size=4, family="threshold_rank1", discovery_mode="coactivation",
            primary_metric="kl", thresholds=controls.PROTOCOL_THRESHOLDS_80,
            num_controls=2, seed=17,
        )
        self.assertEqual(lock["format"], "punkt6-ffn-lock 1.3")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            manifest = exp.export_from_lock(
                td, lock, model, name="canary1_l1", storage_dtype="F32", allow_negative_byte_delta=True,
            )
            self.assertEqual(manifest["lock_sha256"], lock["plan_sha256"])
            self.assertEqual(manifest["rule_kind"], "piecewise_2way")
            aim_src = (td_p / "canary1_l1.aim").read_text(encoding="utf-8")
            ast = parse_net(aim_src)
            self.assertEqual(ast.weights_sha256, manifest["sha256"]["canary1_l1.safetensors"])
            onnx_net = build_net(ast, {"canary1_l1.safetensors": (td_p / "canary1_l1.safetensors").read_bytes()})
            self.assertGreater(len(onnx_net.graph.node), 0)
            mp = td_p / "canary1_l1.multi.aim"
            _, rep = read_multi(mp.read_text(encoding="utf-8"), mp)
            self.assertTrue(rep["weights_verified"])

            bad_lock = dict(lock)
            bad_lock["group_s"] = [0, 1, 2, 3]
            with self.assertRaises(ValueError):
                exp.export_from_lock(td, bad_lock, model, name="tampered", allow_negative_byte_delta=True)
            other_model = controls.init_random_transformer(cfg, seed=99)
            with self.assertRaises(ValueError):
                exp.export_from_lock(td, lock, other_model, name="mismatch", allow_negative_byte_delta=True)


class TestCompensatedSplitSummation(unittest.TestCase):
    def test_twosum_exact_and_compensated_eval(self) -> None:
        a = np.array([float(2**24)], dtype=np.float32)
        b = np.array([1.0], dtype=np.float32)
        s, e = exp.two_sum_f32(a, b)
        self.assertEqual(s[0], np.float32(2**24))
        self.assertEqual(e[0], np.float32(1.0))

        rng = np.random.default_rng(515)
        d, H = 24, 96
        layer = proto.SwiGLULayer.random(d, H, seed=515, dtype=np.float32)
        wg, wu, wd = exp.weights_from_proto_layer(layer)
        S = list(range(0, H, 12))
        x = (rng.standard_normal((16, d)) * 3.0).astype(np.float32)
        _, grp = layer.partition(S)
        f_exact = grp.forward(x, dtype=np.float32)

        res = exp.compensated_split_eval_f32(x, wg, wu, wd, S, f_exact)
        m = res["metrics_vs_fp64_full"]
        self.assertLess(m["naive_split_f32"]["rel_l2"], 1e-5)
        self.assertLess(m["neumaier_split_f32"]["rel_l2"], 1e-5)
        self.assertLessEqual(
            m["neumaier_pair_exact"]["rms"],
            m["naive_split_f32"]["rms"] * 1.05 + 1e-12,
        )
        self.assertGreaterEqual(res["twosum_max_abs_err_term"], 0.0)


if __name__ == "__main__":
    unittest.main()
