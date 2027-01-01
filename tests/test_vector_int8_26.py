import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from aim_lang.frames.compiler import compile_frames
from aim_lang.frames.program import FrameProgram
from aim_lang.records.extensions import compile_pair
from aim_lang.tools.page import create
from aim_lang.tools.wasm import compile_plan, exact
from tests.test_pack import open_pages


NODE_WASM = r"""
const fs = require("node:fs");
const wasmBytes = fs.readFileSync(process.argv[1]);
const payload = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes)).exports;
const mem = new Uint8Array(inst.memory.buffer);
const out = [];
for (const row of payload.rows) {
  mem.fill(0, 0, payload.spec.input);
  mem.fill(0, payload.spec.at, payload.spec.at + payload.spec.output);
  mem.set(row, 0);
  const code = inst.run();
  const len = code & 65535;
  const status = code >>> 16;
  out.push({
    bytes: Array.from(mem.slice(payload.spec.at, payload.spec.at + payload.spec.output)),
    len,
    status,
  });
}
process.stdout.write(JSON.stringify(out));
"""


def run_wasm_rows(plan, networks, rows: np.ndarray):
    module, spec = compile_plan(plan, networks)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "m.wasm").write_bytes(module)
        (d / "in.json").write_text(
            json.dumps({"spec": spec, "rows": rows.tolist()}),
            encoding="utf-8",
        )
        done = subprocess.run(
            [shutil.which("node"), "-e", NODE_WASM, str(d / "m.wasm"), str(d / "in.json")],
            capture_output=True,
            encoding="utf-8",
            timeout=30,
            check=True,
        )
    parsed = json.loads(done.stdout)
    out = np.array([r["bytes"] for r in parsed], dtype=np.uint8)
    length = np.array([r["len"] for r in parsed], dtype=np.int64)
    status = np.array([r["status"] for r in parsed], dtype=np.uint8)
    return out, length, status


def utf8_fixed(text: str, size: int) -> list[int]:
    raw = text.encode("utf-8")[:size]
    return list(raw) + [0] * (size - len(raw))


class VectorAndInt8Tests(unittest.TestCase):
    def test_int8_trained_frame_packs_to_exact_wasm_html(self):
        csv_rows = [
            "x0,x1,x2,x3,label",
            "60,2,1,0,0",
            "58,4,0,1,0",
            "2,62,1,0,1",
            "1,59,3,0,1",
            "0,1,61,2,2",
            "2,0,57,3,2",
        ]
        source = """
model classifier {
    input 4
    hidden 6 relu
    output 3
}
train classifier from "samples.csv" {
    epochs 250
    learning_rate 0.4
    seed 17
    weights int8
}
frame x: [u8; 4] output 8 {
    print classifier(x[0], x[1], x[2], x[3])
    print ","
    print margin(classifier(x[0], x[1], x[2], x[3]))
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "samples.csv").write_text("\n".join(csv_rows) + "\n", encoding="utf-8")
            (d / "model.aim").write_text(source, encoding="utf-8")
            st_raw, ox_raw = compile_frames(source, d)
            st_prog = FrameProgram(st_raw, ".safetensors")
            ox_prog = FrameProgram(ox_raw, ".onnx")
            for layers in st_prog.networks.values():
                self.assertTrue(exact(layers, "f64"))

            rows = np.array(
                [
                    [60, 2, 1, 0],
                    [1, 60, 2, 0],
                    [1, 0, 60, 2],
                    [0, 0, 0, 0],
                ],
                dtype=np.uint8,
            )
            st_res = st_prog.run(rows)
            ox_res = ox_prog.run(rows)
            wm_res = run_wasm_rows(st_prog.plan, st_prog.networks, rows)
            for a, b in zip(st_res, ox_res):
                np.testing.assert_array_equal(a, b)
            for a, b in zip(st_res, wm_res):
                np.testing.assert_array_equal(a, b)
            texts = [bytes(st_res[0][k, :st_res[1][k]]).decode("ascii") for k in range(3)]
            for k, text in enumerate(texts):
                cls_str, margin_str = text.split(",")
                self.assertEqual(int(cls_str), k)
                self.assertGreater(int(margin_str), 50)

            report = create(d / "model.aim", d / "model.html", title="Int8 Classifier")
            self.assertGreater(report["checks"], 200)
            opened = open_pages(d / "model.html")
            self.assertEqual(opened[0]["ready"], 256)

    def test_utf8_vector_primitives_and_record_text_ngrams_parity(self):
        csv_rows = [
            "text,label",
            '"cześć jak się masz",0',
            '"dzień dobry witaj",0',
            '"no mówię coś innego",1',
            '"zmieńmy temat na inny",1',
            '"nie będę tego robić",2',
            '"nie chcę teraz odpowiadać",2',
        ]
        source = """
record TurnInput {
    transcript: [u8; 48],
    last_tts: [u8; 48]
}
model intents {
    input 32
    hidden 12 relu
    output 3
}
train intents from "dialogue.csv" {
    epochs 400
    learning_rate 0.6
    seed 42
    weights int8
    text_ngrams 32
}
frame t: TurnInput output 52 {
    let cleaned = trim_prefix(t.transcript, t.last_tts)
    let ov = overlap(cleaned, t.last_tts)
    let feats = ngrams(cleaned, 32)
    emit ov
    emit intents(feats)
    emit margin(intents(feats))
    emit cleaned[0]
    for i in 0..48 {
        emit cleaned[i]
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "dialogue.csv").write_text("\n".join(csv_rows) + "\n", encoding="utf-8")
            (d / "dialogue.aim").write_text(source, encoding="utf-8")
            st_raw, ox_raw = compile_pair(source, d)
            st_prog = FrameProgram(st_raw, ".safetensors")
            ox_prog = FrameProgram(ox_raw, ".onnx")

            cases = [
                utf8_fixed("gdy twój głos No mówię coś innego", 48)
                + utf8_fixed("Gdy twój głos zabrzmi, przerywam.", 48),
                utf8_fixed("gdy twój głos zabrzmi", 48)
                + utf8_fixed("Gdy twój głos zabrzmi, przerywam.", 48),
                utf8_fixed("nie będę tego robić", 48) + utf8_fixed("", 48),
                utf8_fixed("", 48) + utf8_fixed("", 48),
                utf8_fixed("dzień dobry witaj", 48)
                + utf8_fixed("Opowiadam o zupełnie innym zagadnieniu.", 48),
            ]
            rows = np.array(cases, dtype=np.uint8)
            st_out, st_len, st_stat = st_prog.run(rows)
            ox_out, ox_len, ox_stat = ox_prog.run(rows)
            wm_out, wm_len, wm_stat = run_wasm_rows(st_prog.plan, st_prog.networks, rows)

            np.testing.assert_array_equal(st_out, ox_out)
            np.testing.assert_array_equal(st_len, ox_len)
            np.testing.assert_array_equal(st_stat, ox_stat)
            np.testing.assert_array_equal(st_out, wm_out)
            np.testing.assert_array_equal(st_len, wm_len)
            np.testing.assert_array_equal(st_stat, wm_stat)

            cleaned_1 = bytes(st_out[0, 4:]).rstrip(b"\x00").decode("utf-8")
            self.assertEqual(cleaned_1, "No mówię coś innego")
            self.assertLess(int(st_out[0, 0]), 40)
            self.assertEqual(int(st_out[0, 1]), 1)
            self.assertEqual(int(st_out[0, 3]), ord("N"))

            cleaned_2 = bytes(st_out[1, 4:]).rstrip(b"\x00").decode("utf-8")
            self.assertEqual(cleaned_2, "")

            self.assertEqual(int(st_out[2, 1]), 2)
            self.assertGreater(int(st_out[2, 2]), 40)

            create(d / "dialogue.aim", d / "dialogue.html", title="Dialogue Test")
            opened = open_pages(d / "dialogue.html")
            self.assertEqual(opened[0]["ready"], 256)

    def test_multilayer_int8_preserves_unscaled_score_and_accuracy(self):
        rng = np.random.default_rng(2027)
        centers = np.array(
            [
                [210, 20, 15, 30, 10, 40],
                [25, 205, 30, 15, 40, 15],
                [15, 30, 215, 25, 20, 35],
                [30, 15, 25, 200, 195, 20],
            ],
            dtype=np.float64,
        )
        labels = rng.integers(0, 4, size=600)
        noisy = np.clip(
            np.rint(centers[labels] + rng.normal(0.0, 78.0, size=(600, 6))),
            0,
            255,
        ).astype(np.uint8)
        csv_lines = ["f0,f1,f2,f3,f4,f5,label"] + [
            ",".join([*(str(int(v)) for v in row), str(int(lbl))])
            for row, lbl in zip(noisy, labels)
        ]

        def build_source(weight_mode: str, use_margin: bool) -> str:
            body = (
                "let cls = deep(x)\n    let sc = margin(deep(x))"
                if use_margin
                else "let (cls, sc) = deep(x)"
            )
            return f"""
model deep {{
    input 6
    hidden 24 relu
    hidden 20 relu
    hidden 16 relu
    output 4
}}
train deep from "multi.csv" {{
    epochs 180
    learning_rate 0.25
    seed 19
    weights {weight_mode}
}}
frame x: [u8; 6] output 8 {{
    {body}
    print cls
    print ","
    print sc
}}
"""

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "multi.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

            st_f32, _ = compile_frames(build_source("f32", False), d)
            st_i8, ox_i8 = compile_frames(build_source("int8", False), d)
            p_f32 = FrameProgram(st_f32, ".safetensors")
            p_i8 = FrameProgram(st_i8, ".safetensors")
            p_ox = FrameProgram(ox_i8, ".onnx")

            for layers in p_i8.networks.values():
                self.assertTrue(exact(layers, "f64"))

            res_f32 = p_f32.run(noisy)
            res_i8 = p_i8.run(noisy)
            res_ox = p_ox.run(noisy)
            for a, b in zip(res_i8, res_ox):
                np.testing.assert_array_equal(a, b)

            def parse_preds(res):
                preds, scores = [], []
                for k in range(len(noisy)):
                    txt = bytes(res[0][k, :res[1][k]]).decode("ascii")
                    c_s, s_s = txt.split(",")
                    preds.append(int(c_s))
                    scores.append(int(s_s))
                return np.array(preds), np.array(scores)

            pred_f32, score_f32 = parse_preds(res_f32)
            pred_i8, score_i8 = parse_preds(res_i8)

            acc_f32 = int((pred_f32 == labels).sum())
            acc_i8 = int((pred_i8 == labels).sum())
            self.assertGreater(acc_f32, 400)
            self.assertGreaterEqual(acc_i8, acc_f32 - 20)
            self.assertLessEqual(float(np.abs(score_f32 - score_i8).mean()), 4.0)

            wrong_mask = pred_i8 != labels
            self.assertGreater(int(wrong_mask.sum()), 10)
            self.assertLess(float(score_i8[wrong_mask].mean()), 90.0)
            self.assertTrue(bool((score_i8[wrong_mask] < 95).any()))

            # Also verify Wasm packing with int8 weights (1 byte per weight) and margin parity.
            st_m, ox_m = compile_frames(build_source("int8", True), d)
            pm_st = FrameProgram(st_m, ".safetensors")
            pm_ox = FrameProgram(ox_m, ".onnx")
            wm_mod, _ = compile_plan(pm_st.plan, pm_st.networks)
            # Four f32 matrices of sizes 24x6 + 20x24 + 16x20 + 4x16 = 1008 weights => < 2.5 KB in int8 vs > 4 KB in f32
            self.assertLess(len(wm_mod), 3400)
            sample_rows = noisy[:32]
            for a, b in zip(pm_st.run(sample_rows), pm_ox.run(sample_rows)):
                np.testing.assert_array_equal(a, b)
            for a, b in zip(pm_st.run(sample_rows), run_wasm_rows(pm_st.plan, pm_st.networks, sample_rows)):
                np.testing.assert_array_equal(a, b)

    def test_probe_and_agree_on_computed_vectors_ignore_record_prefix(self):
        from aim_lang.core.models import export_classifier

        w = np.array([[3, -1, 0, 0, 0, 0, 0, 0], [-2, 4, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
        b = np.array([1, 2], dtype=np.float32)
        safe_adapter, _ = export_classifier(((w, b),))

        source = """
record Item {
    poison: [u8; 8],
    speech: [u8; 8],
    echo: [u8; 8]
}
adapter lin from "lin.safetensors" policy suggest
frame r: Item output 4 {
    let cleaned = trim_prefix(r.speech, r.echo)
    let p = probe lin(cleaned)
    let g = agree(cleaned)
    emit p.first
    emit (p.top_feat % 256)
    emit g.state
    emit g.value
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "lin.safetensors").write_bytes(safe_adapter)
            st_raw, ox_raw = compile_pair(source, d)
            st_prog = FrameProgram(st_raw, ".safetensors")
            ox_prog = FrameProgram(ox_raw, ".onnx")

            row1 = [200, 1, 1, 1, 1, 1, 1, 1] + [1, 50, 0, 0, 0, 0, 0, 0] + [99, 99, 99, 99, 0, 0, 0, 0]
            row2 = [1, 200, 0, 0, 0, 0, 0, 0] + [9, 9, 9, 9, 9, 9, 9, 9] + [99, 99, 99, 99, 0, 0, 0, 0]
            rows = np.array([row1, row2], dtype=np.uint8)

            st_res = st_prog.run(rows)
            ox_res = ox_prog.run(rows)
            wm_res = run_wasm_rows(st_prog.plan, st_prog.networks, rows)
            for a, b_arr in zip(st_res, ox_res):
                np.testing.assert_array_equal(a, b_arr)
            for a, b_arr in zip(st_res, wm_res):
                np.testing.assert_array_equal(a, b_arr)

            # row1: poison has [200, 1] -> class 0, but cleaned has [1, 50] -> score0 = -46, score1 = 200 => class 1, top_feat = 1!
            self.assertEqual(int(st_res[0][0, 0]), 1)
            self.assertEqual(int(st_res[0][0, 1]), 1)
            # row2: poison has conflict (1 vs 200 vs 0), but cleaned is all 9s => agree.state == 1 (unanimous), agree.value == 9!
            self.assertEqual(int(st_res[0][1, 2]), 1)
            self.assertEqual(int(st_res[0][1, 3]), 9)

    def test_constant_index_in_at_and_ngrams_never_collides_with_learned_nodes(self):
        from aim_lang.core.models import export_classifier

        w = np.array([[1, 0], [0, 1]], dtype=np.float32)
        b = np.array([0, 0], dtype=np.float32)
        safe_cls, _ = export_classifier(((w, b),))

        # Call model m first so early node IDs (around 4..14) enter self.learned,
        # then pass cleaned[k] and ngrams(..., k)[0] for colliding k into an immutable fn!
        checks = "\n    ".join(
            [f"let c{k} = clamp_byte(cleaned[{k}])" for k in range(16)]
            + [f"let n{bkt} = clamp_byte(ngrams(r.a, {bkt})[0])" for bkt in range(8, 17)]
        )
        source = f"""
record Pair {{
    a: [u8; 16],
    b: [u8; 16]
}}
model m from "m.safetensors"
immutable fn clamp_byte(x: u8) -> u8 {{
    return x
}}
frame r: Pair output 3 {{
    let pred = m(r.a[0], r.a[1])
    let cleaned = trim_prefix(r.a, r.b)
    {checks}
    emit pred
    emit c5
    emit n8
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "m.safetensors").write_bytes(safe_cls)
            st_raw, ox_raw = compile_pair(source, d)
            rows = np.zeros((2, 32), dtype=np.uint8)
            rows[0, :5] = [10, 90, 65, 66, 67]
            st_prog = FrameProgram(st_raw, ".safetensors")
            ox_prog = FrameProgram(ox_raw, ".onnx")
            for a, b_arr in zip(st_prog.run(rows), ox_prog.run(rows)):
                np.testing.assert_array_equal(a, b_arr)

    def test_decide_supports_overlap_trim_prefix_ngrams_and_at(self):
        import onnxruntime as ort
        from aim_lang.records.decisions import run_decision

        source = """
record TurnChoice {
    heard: [u8; 24],
    spoken: [u8; 24],
    threshold: u8
}
decide r: TurnChoice {
    propose action from 0..3
    check (action == 0 && overlap(trim_prefix(r.heard, r.spoken), r.spoken) >= r.threshold) || (action == 1 && trim_prefix(r.heard, r.spoken)[0] > 0 && overlap(trim_prefix(r.heard, r.spoken), r.spoken) < r.threshold) || (action == 2 && trim_prefix(r.heard, r.spoken)[0] == 0)
    maximize action * 10 + ngrams(trim_prefix(r.heard, r.spoken), 8)[0]
    else infeasible
}
"""
        st_raw, ox_raw = compile_pair(source, ".")
        rows = np.array(
            [
                utf8_fixed("echo słowo dalej mówię", 24) + utf8_fixed("echo słowo", 24) + [50],
                utf8_fixed("echo słowo", 24) + utf8_fixed("echo słowo", 24) + [50],
                utf8_fixed("echo słowo powtórzone", 24) + utf8_fixed("echo słowo powtórzone", 24) + [50],
            ],
            dtype=np.uint8,
        )
        st_out, st_status = run_decision(st_raw, rows)
        sess = ort.InferenceSession(ox_raw, providers=["CPUExecutionProvider"])
        ox_out, ox_status = sess.run(None, {"input": rows})
        np.testing.assert_array_equal(st_out, ox_out)
        np.testing.assert_array_equal(st_status, ox_status)
        self.assertEqual(int(st_out[0, 1]), 1)
        self.assertGreaterEqual(int(st_out[0, 2]), 10)
        self.assertEqual(int(st_out[1, 1]), 2)
        self.assertEqual(int(st_out[1, 2]), 20)
        self.assertEqual(int(st_out[2, 1]), 2)


if __name__ == "__main__":
    unittest.main()
