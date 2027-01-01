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


if __name__ == "__main__":
    unittest.main()
