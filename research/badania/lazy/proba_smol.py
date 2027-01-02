"""SmolLM2-135M na CPU: ten sam model z wagami w środku i obok, z trzema sposobami kontroli.

python proba_smol.py MODEL.onnx KATALOG
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
import onnx
from onnx import TensorProto as T
import onnxruntime as ort

from proba import memory

MODES = ("w_srodku", "obok", "obok_bez_przepakowania", "obok_skrot_calosci",
         "obok_skroty_wag", "obok_skroty_wag_4_watki")
IDS = [1, 9690, 198, 2683, 359, 253, 5356, 5646]  # Dowolne poprawne identyfikatory.


def prepare(source, root):
    root.mkdir(parents=True, exist_ok=True)
    m = onnx.load(source)
    ranges, at = [], 0
    with open(root / "wagi.bin", "wb") as f:
        for t in m.graph.initializer:
            if len(t.raw_data) < 1024:
                continue
            at = (at + 4095) & -4096
            f.seek(at)
            f.write(t.raw_data)
            size = len(t.raw_data)
            ranges.append([at, size, sha256(t.raw_data).hexdigest()])
            t.ClearField("raw_data")
            t.data_location = T.EXTERNAL
            for key, value in (("location", "wagi.bin"), ("offset", at), ("length", size)):
                t.external_data.add(key=key, value=str(value))
            at += size
    onnx.save(m, root / "model.onnx")
    whole = sha256()
    with open(root / "wagi.bin", "rb") as f:
        while part := f.read(1 << 20):
            whole.update(part)
    (root / "skroty.json").write_text(json.dumps({"calosc": whole.hexdigest(), "wagi": ranges}))


def child(source, root, mode):
    digests = json.loads((root / "skroty.json").read_text())
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    if mode == "obok_bez_przepakowania":
        options.add_session_config_entry("session.disable_prepacking", "1")
    base, start = memory(), time.perf_counter()
    raw = None
    if "skrot" in mode:
        raw = np.memmap(root / "wagi.bin", mode="r", dtype="u1")
        if mode == "obok_skrot_calosci":
            ok = sha256(raw).hexdigest() == digests["calosc"]
        else:
            check = lambda r: sha256(raw[r[0]:r[0] + r[1]]).hexdigest() == r[2]
            with ThreadPoolExecutor(4 if mode.endswith("watki") else 1) as pool:
                ok = all(pool.map(check, digests["wagi"]))
        if not ok:
            raise ValueError("Zmieniona waga")
    checked = time.perf_counter()
    s = ort.InferenceSession(str(source if mode == "w_srodku" else root / "model.onnx"), options,
                             providers=["CPUExecutionProvider"])
    opened = time.perf_counter()
    n, feed = len(IDS), {}
    for p in s.get_inputs():
        if p.name == "input_ids":
            feed[p.name] = np.array([IDS], "i8")
        elif p.name == "attention_mask":
            feed[p.name] = np.ones((1, n), "i8")
        elif p.name == "position_ids":
            feed[p.name] = np.arange(n, dtype="i8")[None]
        else:
            shape = [d if isinstance(d, int) else 1 if i == 0 else 0 for i, d in enumerate(p.shape)]
            feed[p.name] = np.zeros(shape, "f4")
    y = s.run(["logits"], feed)[0]
    done = time.perf_counter()
    s.run(["logits"], feed)
    again = time.perf_counter()
    m = memory()
    print(json.dumps({"kontrola_ms": 1e3 * (checked - start), "otwarcie_ms": 1e3 * (opened - checked),
                      "pierwszy_wynik_ms": 1e3 * (done - start), "kolejny_ms": 1e3 * (again - done),
                      "prywatna_MiB": (m.private - base.private) / 2**20,
                      "szczyt_prywatnej_MiB": (m.peak_pagefile - base.pagefile) / 2**20,
                      "robocza_MiB": (m.ws - base.ws) / 2**20,
                      "wynik": sha256(y).hexdigest()[:12], "token": int(y[0, -1].argmax()),
                      "max": float(y[0, -1].max())}))


def main(source, root, repeats=3):
    if not (root / "skroty.json").exists():
        prepare(source, root)
    rows = {m: [] for m in MODES}
    for r in range(repeats):
        for mode in (MODES if r % 2 == 0 else MODES[::-1]):
            p = subprocess.run([sys.executable, "-B", __file__, str(source), str(root), mode],
                               capture_output=True, text=True, encoding="utf-8", timeout=100)
            if p.returncode:
                raise RuntimeError(mode + p.stderr[-800:])
            rows[mode].append(json.loads(p.stdout))
    report = {}
    for mode, results in rows.items():
        report[mode] = {k: round(statistics.median(x[k] for x in results), 3 if k == "max" else 1)
                        for k in results[0] if k not in ("wynik", "token")}
        report[mode]["zakres_pierwszego_ms"] = [round(f(x["pierwszy_wynik_ms"] for x in results)) for f in (min, max)]
        report[mode]["wyniki"] = sorted({x["wynik"] for x in results})
        report[mode]["tokeny"] = sorted({x["token"] for x in results})
        print(mode, report[mode])
    Path(__file__).with_name("wyniki_smol.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), "utf-8")


if __name__ == "__main__":
    if len(sys.argv) == 4:
        child(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
