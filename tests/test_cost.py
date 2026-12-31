"""Testy etapów 7.5 (pakiet oceny) i 7.6 (model kosztu i obliczenia całkowite)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from safetensors.numpy import load as st_load

from aim_lang.tools import cost
from aim_lang.tools.cost_eval import build_pack, save_pack, verify_pack
from aim_lang.tools.cost_int import (
    analyze_model,
    build_integer_onnx,
    optimize_integer,
    prove_classifier,
)
from aim_lang.records.extensions import Artifact, compile_pair
from aim_lang.core.contracts import Contract, save_tensors
from aim_lang.frames.program import FrameProgram, metadata, ort_session
from aim_lang.core.models import export_classifier


ROOT = Path(__file__).resolve().parents[1]
LAB7 = ROOT / "examples" / "lab7"
COST_DIR = ROOT / "examples" / "cost"


def _make_record_fixture(
    folder: Path,
    weights_layers: list[tuple[np.ndarray, np.ndarray]],
    *,
    width: int = 4,
    emit_expr: str = "emit clf(r.x)",
) -> tuple[Path, Path, Path]:
    """Skompiluj mały program record z podanymi wagami klasyfikatora."""
    features = [f"f{i}" for i in range(width)]
    classes = [f"c{i}" for i in range(weights_layers[-1][0].shape[0])]
    contract = Contract(tuple(features), tuple(classes))
    safe_w, _ = export_classifier(weights_layers, contract)
    w_path = folder / "clf.safetensors"
    w_path.write_bytes(safe_w)
    src = (
        f"record R {{ x: [u8; {width}] }}\n"
        'model clf from "clf.safetensors"\n'
        "frame r: R output 1 {\n"
        f"    {emit_expr}\n"
        "}\n"
    )
    src_path = folder / "prog.aim"
    src_path.write_text(src, encoding="utf-8")
    st_bytes, onnx_bytes = compile_pair(src, folder)
    st_path = folder / "prog.safetensors"
    onnx_path = folder / "prog.onnx"
    st_path.write_bytes(st_bytes)
    onnx_path.write_bytes(onnx_bytes)
    return src_path, st_path, onnx_path


class CostEvalPackTests(unittest.TestCase):
    def test_ogonek_pack_passes(self) -> None:
        report = verify_pack(COST_DIR / "ogonek_pack.json")
        self.assertTrue(report["ok"], report)
        s = report["summary"]
        self.assertEqual(s["missing_files"], 0)
        self.assertEqual(s["version_mismatches"], 0)
        self.assertEqual(s["common_bugs"], 0)
        self.assertEqual(s["executor_mismatches"], 0)
        self.assertEqual(s["cases_total"], 12)
        self.assertEqual(s["cases_passed"], 12)
        rc = cost.main(["check", str(COST_DIR / "ogonek_pack.json")])
        self.assertEqual(rc, 0)

    def test_detects_version_change_and_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            src = t / "p.aim"
            src.write_text("record R { x: u8 }\nframe r: R output 1 { emit r.x }\n", encoding="utf-8")
            st_b, ox_b = compile_pair(src.read_text("utf-8"), t)
            st_p, ox_p = t / "p.safetensors", t / "p.onnx"
            st_p.write_bytes(st_b)
            ox_p.write_bytes(ox_b)
            ds = t / "data.txt"
            ds.write_text("abc\n", encoding="utf-8")
            pack = build_pack(
                name="ver-test",
                seed=1,
                preparation={"note": "test"},
                artifacts={"source": src, "model_safetensors": st_p, "model_onnx": ox_p, "datasets": [ds]},
                cases=[{
                    "id": "echo-42",
                    "origin": "manual",
                    "description": "Echo 42",
                    "input_bytes": [42],
                    "expected_bytes": [42],
                    "expected_status": 0,
                }],
                base_dir=t,
            )
            pack_path = save_pack(t / "pack.json", pack)
            self.assertTrue(verify_pack(pack_path)["ok"])

            # Zmiana zawartości źródła i danych.
            src.write_text("record R { x: u8 }\n# zmienione\nframe r: R output 1 { emit r.x }\n", encoding="utf-8")
            ds.write_text("abcd\n", encoding="utf-8")
            rep_ver = verify_pack(pack_path)
            self.assertFalse(rep_ver["ok"])
            self.assertEqual(rep_ver["summary"]["version_mismatches"], 2)
            self.assertEqual(cost.main(["check", str(pack_path)]), 1)

            # Brak pliku źródłowego.
            src.unlink()
            rep_miss = verify_pack(pack_path)
            self.assertFalse(rep_miss["ok"])
            self.assertEqual(rep_miss["summary"]["missing_files"], 1)
            self.assertEqual(cost.main(["check", str(pack_path)]), 1)

    def test_detects_common_bug_in_both_executors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # Program zwraca x + 1, ale ręczny przypadek kontrolny oczekuje x (wspólny błąd obu wykonawców).
            code = "record R { x: u8 }\nframe r: R output 1 { emit (r.x + 1) % 256 }\n"
            src = t / "bug.aim"
            src.write_text(code, encoding="utf-8")
            st_b, ox_b = compile_pair(code, t)
            st_p, ox_p = t / "bug.safetensors", t / "bug.onnx"
            st_p.write_bytes(st_b)
            ox_p.write_bytes(ox_b)
            pack = build_pack(
                name="common-bug",
                seed=7,
                preparation={"note": "Ręcznie oczekiwana wartość identyczna z wejściem."},
                artifacts={"source": src, "model_safetensors": st_p, "model_onnx": ox_p},
                cases=[{
                    "id": "expect-identity",
                    "origin": "manual",
                    "description": "Powinno zwrócić 10.",
                    "input_bytes": [10],
                    "expected_bytes": [10],
                    "expected_status": 0,
                }],
                base_dir=t,
            )
            pack_path = save_pack(t / "pack.json", pack)
            rep = verify_pack(pack_path)
            self.assertFalse(rep["ok"])
            self.assertEqual(rep["summary"]["common_bugs"], 1)
            self.assertEqual(rep["case_results"][0]["kind"], "common_bug")
            self.assertEqual(rep["case_results"][0]["safetensors"]["bytes"], [11])
            self.assertEqual(rep["case_results"][0]["onnx"]["bytes"], [11])

    def test_detects_executor_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            code_a = "record R { x: u8 }\nframe r: R output 1 { emit r.x }\n"
            code_b = "record R { x: u8 }\nframe r: R output 1 { emit (r.x + 2) % 256 }\n"
            src = t / "m.aim"
            src.write_text(code_a, encoding="utf-8")
            st_b, _ = compile_pair(code_a, t)
            _, ox_b = compile_pair(code_b, t)
            st_p, ox_p = t / "m.safetensors", t / "m.onnx"
            st_p.write_bytes(st_b)
            ox_p.write_bytes(ox_b)
            pack = build_pack(
                name="mismatch",
                seed=3,
                preparation={"note": "Celowo różne ONNX."},
                artifacts={"source": src, "model_safetensors": st_p, "model_onnx": ox_p},
                cases=[{
                    "id": "case-5",
                    "origin": "manual",
                    "description": "Oczekiwano 5.",
                    "input_bytes": [5],
                    "expected_bytes": [5],
                    "expected_status": 0,
                }],
                base_dir=t,
            )
            rep = verify_pack(save_pack(t / "pack.json", pack))
            self.assertFalse(rep["ok"])
            self.assertEqual(rep["summary"]["executor_mismatches"], 1)
            self.assertEqual(rep["case_results"][0]["kind"], "executor_mismatch")

    def test_rejects_non_manual_case_and_missing_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            src = t / "a.aim"
            src.write_text("record R { x: u8 }\nframe r: R output 1 { emit r.x }\n", encoding="utf-8")
            st_b, ox_b = compile_pair(src.read_text("utf-8"), t)
            st_p, ox_p = t / "a.safetensors", t / "a.onnx"
            st_p.write_bytes(st_b)
            ox_p.write_bytes(ox_b)
            with self.assertRaises(ValueError):
                build_pack(
                    name="bad",
                    seed=1,
                    preparation={"note": "x"},
                    artifacts={"source": src, "model_safetensors": st_p, "model_onnx": ox_p},
                    cases=[{
                        "id": "auto",
                        "origin": "generated",
                        "description": "Auto",
                        "input_bytes": [1],
                        "expected_bytes": [1],
                    }],
                )
            with self.assertRaises(ValueError):
                build_pack(
                    name="bad-seed",
                    seed=True,  # type: ignore[arg-type]
                    preparation={"note": "x"},
                    artifacts={"source": src, "model_safetensors": st_p, "model_onnx": ox_p},
                    cases=[{
                        "id": "ok",
                        "origin": "manual",
                        "description": "Manual",
                        "input_bytes": [1],
                        "expected_bytes": [1],
                    }],
                )


class CostAnalysisAndIntegerTests(unittest.TestCase):
    def test_real_models_eligibility(self) -> None:
        marks_u8 = analyze_model(LAB7 / "marks.safetensors", input_max=255)
        self.assertTrue(marks_u8["classifiers"][0]["proof"]["eligible"])
        self.assertEqual(marks_u8["classifiers"][0]["proof"]["mode"], "exact_i32")

        marks_bin = analyze_model(LAB7 / "marks.safetensors", input_max=1)
        self.assertTrue(marks_bin["classifiers"][0]["proof"]["eligible"])
        self.assertEqual(marks_bin["classifiers"][0]["proof"]["mode"], "exact_i8_f32")

        marks_onnx = analyze_model(LAB7 / "marks.onnx", input_max=255)
        self.assertEqual(marks_onnx["classifiers"][0]["proof"]["mode"], "exact_i32")

        notes = analyze_model(ROOT / "examples" / "lab6" / "notes.safetensors")
        self.assertFalse(notes["classifiers"][0]["proof"]["eligible"])
        self.assertIn("ułamkowe", notes["classifiers"][0]["proof"]["reason"])

        mosaic = analyze_model(ROOT / "examples" / "lab5" / "mosaic.safetensors")
        self.assertFalse(mosaic["classifiers"][0]["proof"]["eligible"])
        self.assertIn("int8", mosaic["classifiers"][0]["proof"]["reason"])

    def test_tie_and_one_point_margin(self) -> None:
        w = np.array([[10, 0], [10, 1], [9, 0]], dtype=np.float32)
        b = np.array([0, 0, 0], dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            _, st_p, ox_p = _make_record_fixture(Path(tmp), [(w, b)], width=2)
            int_bytes, meta = build_integer_onnx(st_p, input_max=255, semantics="aim")
            self.assertEqual(meta["modes"], ["exact_i8_f32"])
            # [10, 0]: klasy mają [100, 100, 90] -> remis wygrywa 0
            # [10, 1]: klasy mają [100, 101, 90] -> przewaga 1 punktu daje 1
            rows = np.array([[10, 0], [10, 1], [0, 0], [255, 0], [255, 1]], dtype=np.uint8)
            st_out = FrameProgram.open(st_p).run(rows)
            ox_out = tuple(ort_session(ox_p.read_bytes()).run(["output", "length", "status"], {"input": rows}))
            in_out = tuple(ort_session(int_bytes).run(["output", "length", "status"], {"input": rows}))
            for a, c in zip(st_out, in_out, strict=True):
                np.testing.assert_array_equal(a, c)
            for a, c in zip(ox_out, in_out, strict=True):
                np.testing.assert_array_equal(a, c)
            self.assertEqual(in_out[0][:, 0].tolist(), [0, 1, 0, 0, 1])

    def test_precision_boundary_above_2_pow_24(self) -> None:
        # Klasa 0: 100 * 167_772 + 16 = 16_777_216 (2^24)
        # Klasa 1: 100 * 167_772 + 17 = 16_777_217 (2^24 + 1 — gubione w float32!)
        w0 = np.array([[100, 100], [100, 100]], dtype=np.float32)
        b0 = np.array([0, 0], dtype=np.float32)
        w1 = np.array([[167772, 0], [167772, 0], [0, 0]], dtype=np.float32)
        b1 = np.array([16, 17, 0], dtype=np.float32)
        row = np.array([[1, 0]], dtype=np.uint8)
        # Przy x=[1,0], L0=[100, 100] -> L1=[16_777_216, 16_777_217, 0]
        # W float32 obie klasy mają 16_777_216.0 -> ArgMax daje 0!
        # W int32 (semantics="exact-int") klasa 1 wygrywa -> 1!
        with tempfile.TemporaryDirectory() as tmp:
            _, st_p, ox_p = _make_record_fixture(Path(tmp), [(w0, b0), (w1, b1)], width=2)
            # Dowód dla input_max=1: L0 max=200 <= 2^24, L1 max=33_554_417 > 2^24 -> exact_i32
            proof = prove_classifier([(w0, b0), (w1, b1)], input_max=1, semantics="aim")
            self.assertTrue(proof["eligible"])
            self.assertEqual(proof["mode"], "exact_i32")

            int_aim, _ = build_integer_onnx(st_p, input_max=1, semantics="aim")
            int_exact, _ = build_integer_onnx(st_p, input_max=1, semantics="exact-int")

            st_y = int(FrameProgram.open(st_p).run(row)[0][0, 0])
            ox_y = int(ort_session(ox_p.read_bytes()).run(["output", "length", "status"], {"input": row})[0][0, 0])
            in_aim_y = int(ort_session(int_aim).run(["output", "length", "status"], {"input": row})[0][0, 0])
            in_exact_y = int(ort_session(int_exact).run(["output", "length", "status"], {"input": row})[0][0, 0])

            # Zgodność semantyki AIM (w obu float32 zaokrągla 2^24+1 do 2^24 -> 0).
            self.assertEqual(st_y, 0)
            self.assertEqual(ox_y, 0)
            self.assertEqual(in_aim_y, 0)
            # W trybie exact-int wygrywa klasa 1 (dokładna przewaga 1 punktu).
            self.assertEqual(in_exact_y, 1)

    def test_int32_overflow_rejected(self) -> None:
        w = np.array([[100, 100]], dtype=np.float32)
        b = np.array([2**31 - 1], dtype=np.float32)
        # 2**31 - 1 + 255*200 przekracza int32.
        proof = prove_classifier([(w, b)], input_max=255, semantics="aim")
        self.assertFalse(proof["eligible"])
        self.assertEqual(proof["mode"], "none")
        self.assertIn("int32", proof["reason"])

    def test_ogonek_integer_onnx_artifact_and_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            out_path = t / "marks.int.onnx"
            # Nierealny próg przyspieszenia musi zostawić oryginał i nie tworzyć pliku.
            rejected = optimize_integer(
                LAB7 / "marks.safetensors",
                LAB7 / "marks.onnx",
                batches=(64, 256),
                trials=5,
                warmup=2,
                min_speedup=1000.0,
                output=out_path,
            )
            self.assertFalse(rejected["accepted"])
            self.assertEqual(rejected["selected"], "original")
            self.assertFalse(out_path.exists())

            # Realny próg na oknach audit.txt powinien zaakceptować exact_i32.
            from examples.lab7 import ogonek

            rows = ogonek.records(ogonek.plain((LAB7 / "audit.txt").read_text(encoding="utf-8")))
            accepted = optimize_integer(
                LAB7 / "marks.safetensors",
                LAB7 / "marks.onnx",
                batches=(128, 2048),
                trials=7,
                warmup=2,
                min_speedup=1.05,
                input_max=255,
                semantics="aim",
                output=out_path,
                rows=rows,
            )
            self.assertTrue(accepted["accepted"], accepted)
            self.assertEqual(accepted["selected"], "integer")
            self.assertTrue(out_path.is_file())
            self.assertLess(accepted["int_bytes"], accepted["orig_bytes"])

            # Otwiera się przez standardowe API Artifact i zachowuje metadane AIM.
            art = Artifact.open(out_path)
            self.assertEqual(art.kind, "record")
            self.assertEqual(art.width, 243)
            self.assertIn("aim.cost.integer", metadata(out_path.read_bytes(), ".onnx"))

            # Zgodność na wszystkich 790 oknach audit + losowe u8[0..255] + skrajne.
            rng = np.random.default_rng(123)
            mixed = np.vstack([
                rows,
                np.zeros((1, 243), dtype=np.uint8),
                np.full((1, 243), 255, dtype=np.uint8),
                rng.integers(0, 256, (128, 243), dtype=np.uint8),
            ])
            st = FrameProgram.open(LAB7 / "marks.safetensors")
            ox = FrameProgram.open(LAB7 / "marks.onnx")
            for a, b, c in zip(st.run(mixed), ox.run(mixed), art.run(mixed), strict=True):
                np.testing.assert_array_equal(a, c)
                np.testing.assert_array_equal(b, c)

    def test_cli_pack_check_report_integer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # report --json
            rc = cost.main(["report", str(LAB7 / "marks.safetensors"), "--json"])
            self.assertEqual(rc, 0)
            # integer na notes.safetensors (ułamkowe) -> rc=0, selected=original, bez pliku
            no_file = t / "notes.int.onnx"
            rc = cost.main([
                "integer",
                str(ROOT / "examples" / "lab6" / "notes.safetensors"),
                str(ROOT / "examples" / "lab6" / "notes.onnx"),
                "-o", str(no_file),
                "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertFalse(no_file.exists())

            # pack + check + ochrona przed nadpisaniem
            prep = t / "prep.json"
            cases = t / "cases.json"
            prep.write_text(json.dumps({"note": "cli"}), encoding="utf-8")
            cases.write_text(json.dumps([{
                "id": "zazolc-2",
                "origin": "manual",
                "description": "ż",
                "one_hot_indices": {"indices": [26, 26, 25, 0, 25, 14, 11, 2, 26], "alphabet_size": 27},
                "expected_bytes": [1],
                "expected_status": 0,
            }]), encoding="utf-8")
            out_pack = t / "cli_pack.json"
            self.assertEqual(cost.main([
                "pack",
                "--name", "cli-test",
                "--seed", "7",
                "--source", str(LAB7 / "marks.aim"),
                "--safetensors", str(LAB7 / "marks.safetensors"),
                "--onnx", str(LAB7 / "marks.onnx"),
                "--prep-json", str(prep),
                "--cases-json", str(cases),
                "-o", str(out_pack),
                "--json",
            ]), 0)
            self.assertEqual(cost.main(["check", str(out_pack)]), 0)
            # Nadpisanie musi się nie powieść.
            self.assertEqual(cost.main([
                "pack",
                "--name", "cli-test",
                "--seed", "7",
                "--source", str(LAB7 / "marks.aim"),
                "--safetensors", str(LAB7 / "marks.safetensors"),
                "--onnx", str(LAB7 / "marks.onnx"),
                "--prep-json", str(prep),
                "--cases-json", str(cases),
                "-o", str(out_pack),
            ]), 1)

    def test_cost_json_has_no_absolute_paths_and_crlf_reproducible(self) -> None:
        import re

        abs_re = re.compile(r"[A-Za-z]:[/\\]")
        for name in ("ogonek_pack.json", "ogonek_report.json"):
            text = (COST_DIR / name).read_text(encoding="utf-8")
            self.assertEqual(abs_re.findall(text), [], f"Znaleziono bezwzględne ścieżki w {name}")
        pack_data = json.loads((COST_DIR / "ogonek_pack.json").read_text(encoding="utf-8"))
        self.assertEqual(pack_data["artifacts"]["source"]["path"], "../lab7/marks.aim")
        self.assertEqual(pack_data["artifacts"]["source"]["hash_mode"], "text-lf")
        self.assertEqual(pack_data["artifacts"]["model_onnx"]["hash_mode"], "raw")

        # Sprawdź, że zmiana LF -> CRLF w pliku tekstowym nie łamie weryfikacji, a zmiana treści tak.
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            src = t / "p.aim"
            src.write_bytes(b"record R { x: u8 }\nframe r: R output 1 { emit r.x }\n")
            st_b, ox_b = compile_pair(src.read_text("utf-8"), t)
            st_p, ox_p = t / "p.safetensors", t / "p.onnx"
            st_p.write_bytes(st_b)
            ox_p.write_bytes(ox_b)
            ds = t / "data.txt"
            ds.write_bytes(b"wiersz1\nwiersz2\n")
            pack = build_pack(
                name="eol-test",
                seed=1,
                preparation={"note": "lf/crlf"},
                artifacts={"source": src, "model_safetensors": st_p, "model_onnx": ox_p, "datasets": [ds]},
                cases=[{
                    "id": "echo-1",
                    "origin": "manual",
                    "description": "Echo 1",
                    "input_bytes": [1],
                    "expected_bytes": [1],
                    "expected_status": 0,
                }],
                base_dir=t,
            )
            pack_path = save_pack(t / "pack.json", pack)
            self.assertTrue(verify_pack(pack_path)["ok"])
            # Zamień LF -> CRLF w obu plikach tekstowych.
            src.write_bytes(src.read_bytes().replace(b"\n", b"\r\n"))
            ds.write_bytes(ds.read_bytes().replace(b"\n", b"\r\n"))
            self.assertTrue(verify_pack(pack_path)["ok"])
            # Realna zmiana bajtu treści musi zostać wykryta.
            ds.write_bytes(b"wiersz1\r\nwiersz3\r\n")
            rep = verify_pack(pack_path)
            self.assertFalse(rep["ok"])
            self.assertEqual(rep["summary"]["version_mismatches"], 1)

    def test_integer_onnx_matches_ort_disable_all(self) -> None:
        import onnxruntime as ort
        from examples.lab7 import ogonek

        int_bytes, _ = build_integer_onnx(LAB7 / "marks.safetensors", input_max=255, semantics="aim")
        rows = ogonek.records(ogonek.plain((LAB7 / "audit.txt").read_text(encoding="utf-8")))
        opts_no_opt = ort.SessionOptions()
        opts_no_opt.intra_op_num_threads = opts_no_opt.inter_op_num_threads = 1
        opts_no_opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess_no_opt = ort.InferenceSession(int_bytes, opts_no_opt, providers=["CPUExecutionProvider"])
        sess_def = ort_session(int_bytes)
        out_def = sess_def.run(["output", "length", "status"], {"input": rows})
        out_no = sess_no_opt.run(["output", "length", "status"], {"input": rows})
        for a, b in zip(out_def, out_no, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_490_1_rejects_wrong_format_and_role_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            st_copy = t / "fake.onnx"
            shutil.copyfile(LAB7 / "marks.safetensors", st_copy)
            # 1) Próba wpisania .safetensors jako model_onnx (bezpośrednio) musi zawieść w build_pack.
            with self.assertRaises(ValueError):
                build_pack(
                    name="bad-ext",
                    seed=1,
                    preparation={"note": "x"},
                    artifacts={
                        "source": LAB7 / "marks.aim",
                        "model_safetensors": LAB7 / "marks.safetensors",
                        "model_onnx": LAB7 / "marks.safetensors",
                    },
                    cases=[{
                        "id": "c1",
                        "origin": "manual",
                        "description": "d",
                        "one_hot_indices": {"indices": [26]*9, "alphabet_size": 27},
                        "expected_bytes": [0],
                    }],
                    base_dir=t,
                )
            # 2) Plik SafeTensors przemianowany na .onnx musi zawieść podczas weryfikacji (błąd ładowania ONNX).
            pack_renamed = build_pack(
                name="renamed-st",
                seed=1,
                preparation={"note": "x"},
                artifacts={
                    "source": LAB7 / "marks.aim",
                    "model_safetensors": LAB7 / "marks.safetensors",
                    "model_onnx": st_copy,
                },
                cases=[{
                    "id": "c1",
                    "origin": "manual",
                    "description": "d",
                    "one_hot_indices": {"indices": [26]*9, "alphabet_size": 27},
                    "expected_bytes": [0],
                }],
                base_dir=t,
            )
            rep_renamed = verify_pack(save_pack(t / "renamed.json", pack_renamed))
            self.assertFalse(rep_renamed["ok"])
            self.assertEqual(rep_renamed["summary"]["cases_passed"], 0)
            self.assertEqual(rep_renamed["summary"]["execution_errors"], 1)

            # 3) Kolizja roli 'model_onnx' w datasets musi zostać odrzucona przez build_pack i verify_pack.
            with self.assertRaises(ValueError):
                build_pack(
                    name="role-collision",
                    seed=1,
                    preparation={"note": "x"},
                    artifacts={
                        "source": LAB7 / "marks.aim",
                        "model_safetensors": LAB7 / "marks.safetensors",
                        "model_onnx": LAB7 / "marks.onnx",
                        "datasets": [{"path": LAB7 / "marks.safetensors", "role": "model_onnx"}],
                    },
                    cases=[{
                        "id": "c1",
                        "origin": "manual",
                        "description": "d",
                        "one_hot_indices": {"indices": [26]*9, "alphabet_size": 27},
                        "expected_bytes": [0],
                    }],
                    base_dir=t,
                )
            valid_pack = build_pack(
                name="valid-then-tamper",
                seed=1,
                preparation={"note": "x"},
                artifacts={
                    "source": LAB7 / "marks.aim",
                    "model_safetensors": LAB7 / "marks.safetensors",
                    "model_onnx": LAB7 / "marks.onnx",
                    "datasets": [{"path": LAB7 / "audit.txt", "role": "audit_text"}],
                },
                cases=[{
                    "id": "c1",
                    "origin": "manual",
                    "description": "d",
                    "one_hot_indices": {"indices": [26]*9, "alphabet_size": 27},
                    "expected_bytes": [0],
                }],
                base_dir=t,
            )
            # Ręczna podmiana roli w pliku JSON na 'model_onnx'.
            valid_pack["artifacts"]["datasets"][0]["role"] = "model_onnx"
            tampered_path = save_pack(t / "tampered_role.json", valid_pack)
            with self.assertRaises(ValueError):
                verify_pack(tampered_path)

    def test_490_2_counterexamples_partial_sums_precision_and_overflow(self) -> None:
        from aim_lang.frames.compiler import compile_frames

        def make_frame(folder: Path, layers: list[tuple[np.ndarray, np.ndarray]], precision: str) -> tuple[Path, Path]:
            n_classes = layers[-1][0].shape[0]
            contract = Contract(("x0",), tuple(f"c{i}" for i in range(n_classes)))
            safe_w, _ = export_classifier(layers, contract)
            (folder / "m.safetensors").write_bytes(safe_w)
            src = 'model m from "m.safetensors"\nframe x: [u8; 1] output 1 { print m(x) }\n'
            st_b, ox_b = compile_frames(src, folder, precision=precision)
            st_p = folder / f"p_{precision}.safetensors"
            ox_p = folder / f"p_{precision}.onnx"
            st_p.write_bytes(st_b)
            ox_p.write_bytes(ox_b)
            return st_p, ox_p

        x = np.array([[1]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # Kontrprzykład 1: f64, W0=[[1]], b0=[4096], W1=[[0],[4097]], b1=[0,-16785408]
            # Przed biasem: 4097 * 4097 = 16_785_409 > 2^24! Nie wolno użyć exact_i8_f32.
            l1 = [
                (np.array([[1]], np.float32), np.array([4096], np.float32)),
                (np.array([[0], [4097]], np.float32), np.array([0, -16785408], np.float32)),
            ]
            st1, ox1 = make_frame(t, l1, "f64")
            proof1 = prove_classifier(l1, input_max=255, semantics="aim", precision="f64")
            self.assertTrue(proof1["eligible"])
            self.assertEqual(proof1["mode"], "exact_i32")
            int1, _ = build_integer_onnx(st1, input_max=255, semantics="aim")
            y_st = int(FrameProgram.open(st1).run(x)[0][0, 0])
            y_ox = int(ort_session(ox1.read_bytes()).run(["output", "length", "status"], {"input": x})[0][0, 0])
            y_in = int(ort_session(int1).run(["output", "length", "status"], {"input": x})[0][0, 0])
            self.assertEqual((y_st, y_ox, y_in), (ord("1"), ord("1"), ord("1")))

            # Kontrprzykład 2: f32, W0=[[127]], b0=[3970], ta sama L1 -> musi być odrzucone.
            l2 = [
                (np.array([[127]], np.float32), np.array([3970], np.float32)),
                (np.array([[0], [4097]], np.float32), np.array([0, -16785408], np.float32)),
            ]
            st2, ox2 = make_frame(t, l2, "f32")
            proof2 = prove_classifier(l2, input_max=255, semantics="aim", precision="f32")
            self.assertFalse(proof2["eligible"])
            with self.assertRaises(ValueError):
                build_integer_onnx(st2, input_max=255, semantics="aim")
            opt2 = optimize_integer(st2, ox2, batches=(2, 4), trials=2, warmup=1, input_max=255, semantics="aim")
            self.assertFalse(opt2["accepted"])
            self.assertEqual(opt2["selected"], "original")

            # Kontrprzykład 3: f64, W0=[[0]], b0=[1], W1=[[0],[4294967808],[0]], b1=[0,-4294967296,-33554432]
            # Wagi wykraczają poza int32 -> odrzucone bez żadnego RuntimeWarning.
            l3 = [
                (np.array([[0]], np.float32), np.array([1], np.float32)),
                (
                    np.array([[0], [4294967808], [0]], np.float32),
                    np.array([0, -4294967296, -33554432], np.float32),
                ),
            ]
            st3, ox3 = make_frame(t, l3, "f64")
            proof3 = prove_classifier(l3, input_max=255, semantics="aim", precision="f64")
            self.assertFalse(proof3["eligible"])
            self.assertIn("int32", proof3["reason"])
            with self.assertRaises(ValueError):
                build_integer_onnx(st3, input_max=255, semantics="aim")
            opt3 = optimize_integer(st3, ox3, batches=(2, 4), trials=2, warmup=1, input_max=255, semantics="aim")
            self.assertFalse(opt3["accepted"])
            self.assertEqual(opt3["selected"], "original")

    def test_490_3_and_490_4_exact_int_oracle_and_timers_and_largest_batch(self) -> None:
        w0 = np.array([[100, 100], [100, 100]], dtype=np.float32)
        b0 = np.array([0, 0], dtype=np.float32)
        w1 = np.array([[167772, 0], [167772, 0], [0, 0]], dtype=np.float32)
        b1 = np.array([16, 17, 0], dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # 1) Plan z dwoma slotami (output 2) nie może cicho przejść _verify_exact_oracle.
            _, st_multi, ox_multi = _make_record_fixture(t, [(w0, b0), (w1, b1)], width=2)
            src_multi = (
                "record R { x: [u8; 2] }\n"
                'model clf from "clf.safetensors"\n'
                "frame r: R output 2 { emit clf(r.x) emit 0 }\n"
            )
            st_b, ox_b = compile_pair(src_multi, t)
            st_multi.write_bytes(st_b)
            ox_multi.write_bytes(ox_b)
            res_multi = optimize_integer(
                st_multi, ox_multi, batches=(2, 4), trials=3, warmup=1,
                input_max=1, semantics="exact-int", min_speedup=0.0,
            )
            self.assertFalse(res_multi["accepted"])
            self.assertEqual(res_multi["selected"], "original")
            self.assertIn("exact-int", res_multi["reason"])

            # 2) Bezpośredni plan 1-slotowy w exact-int ma rzeczywiste (>0) czasy ładowania
            #    oraz używa max(batch) dla warunku p95 niezależnie od kolejności batches.
            _, st_ok, ox_ok = _make_record_fixture(t, [(w0, b0), (w1, b1)], width=2)
            res_ok = optimize_integer(
                st_ok, ox_ok, batches=(8, 2), trials=5, warmup=1,
                input_max=1, semantics="exact-int", min_speedup=0.0,
            )
            self.assertGreater(res_ok["load_safetensors_ms"], 0.0)
            self.assertGreater(res_ok["load_orig_onnx_ms"], 0.0)
            self.assertGreater(res_ok["load_int_onnx_ms"], 0.0)
            self.assertEqual([b["batch"] for b in res_ok["batches"]], [8, 2])

    def test_532_1_exact_int_rejects_mismatched_originals_and_unrounded_gate_and_input_max(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # 1) Obcy ONNX (emit 2) sparowany z marks.safetensors musi być odrzucony nawet w exact-int.
            foreign_src = "record T { x: [u8; 243] }\nframe r: T output 1 { emit 2 }\n"
            _, foreign_onnx = compile_pair(foreign_src, t)
            foreign_path = t / "foreign.onnx"
            foreign_path.write_bytes(foreign_onnx)
            zeros = np.zeros((4, 243), dtype=np.uint8)
            fake_perf = {
                "orig_bytes": len(foreign_onnx),
                "int_bytes": 22000,
                "load_safetensors_ms": 1.0,
                "load_orig_onnx_ms": 1.0,
                "load_int_onnx_ms": 1.0,
                "peak_process_bytes": 1000,
                "batches": [
                    {"batch": 2, "trials": 3, "orig_p50_us": 20.0, "orig_p95_us": 24.0,
                     "int_p50_us": 10.0, "int_p95_us": 20.0, "speedup_p50": 2.0, "speedup_p95": 1.2},
                    {"batch": 4, "trials": 3, "orig_p50_us": 40.0, "orig_p95_us": 48.0,
                     "int_p50_us": 20.0, "int_p95_us": 40.0, "speedup_p50": 2.0, "speedup_p95": 1.2},
                ],
            }
            with patch("aim_lang.tools.cost_int.measure_pair", return_value=fake_perf):
                res = optimize_integer(
                    LAB7 / "marks.safetensors",
                    foreign_path,
                    batches=(2, 4),
                    trials=3,
                    warmup=1,
                    input_max=255,
                    semantics="exact-int",
                    rows=zeros,
                )
            self.assertFalse(res["accepted"])
            self.assertEqual(res["selected"], "original")
            self.assertIn("SafeTensors", res["reason"])
            self.assertIn("ONNX oryg", res["reason"])

            # 2) Niezaokrąglony stosunek 0.9996 (zaokrągla się do 1.000) nie może przejść bramki p95.
            edge_perf = dict(fake_perf, batches=[
                {"batch": 2, "trials": 3, "orig_p50_us": 20.0, "orig_p95_us": 24.0,
                 "int_p50_us": 10.0, "int_p95_us": 20.0,
                 "speedup_p50": 2.0, "speedup_p95": 1.2,
                 "_raw_speedup_p50": 2.0, "_raw_speedup_p95": 1.2},
                {"batch": 4, "trials": 3, "orig_p50_us": 40.0, "orig_p95_us": 99.96,
                 "int_p50_us": 20.0, "int_p95_us": 100.0,
                 "speedup_p50": 2.0, "speedup_p95": 1.0,
                 "_raw_speedup_p50": 2.0, "_raw_speedup_p95": 0.9996},
            ])
            with patch("aim_lang.tools.cost_int.measure_pair", return_value=edge_perf):
                res_edge = optimize_integer(
                    LAB7 / "marks.safetensors",
                    LAB7 / "marks.onnx",
                    batches=(2, 4),
                    trials=3,
                    warmup=1,
                    input_max=255,
                    semantics="aim",
                    rows=zeros,
                )
            self.assertFalse(res_edge["accepted"])
            self.assertEqual(res_edge["selected"], "original")
            # Wewnętrzne pola _raw_* nie mogą wyciec do raportu.
            self.assertNotIn("_raw_speedup_p95", res_edge["batches"][0])

            # 3) Wiersze przekraczające input_max muszą zostać odrzucone.
            over_rows = np.full((2, 243), 2, dtype=np.uint8)
            with self.assertRaises(ValueError):
                optimize_integer(
                    LAB7 / "marks.safetensors",
                    LAB7 / "marks.onnx",
                    batches=(2, 4),
                    trials=2,
                    warmup=1,
                    input_max=1,
                    rows=over_rows,
                )


if __name__ == "__main__":
    unittest.main()
