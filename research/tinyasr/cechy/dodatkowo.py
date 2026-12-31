"""Sprawdzenia dodane po poznaniu wyniku. Nie zmieniają kryteriów z KRYTERIA.md.

Użycie: python dodatkowo.py MODEL.onnx KATALOG WYNIK.json   (KATALOG pochodzi z przygotuj.py)
"""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from przygotuj import END, PROGRAM, aim, must
from sprawdz import HERE, changed, difference, nudge, run, session, signals

source, folder, out = map(Path, sys.argv[1:])
folder, inputs = folder.resolve(), signals()
b, c = onnx.load(folder / "b.onnx"), onnx.load(folder / f"{PROGRAM}.onnx")
expected = run(c, inputs, False, 1)

# 1. Cały oryginalny model z dodatkowym wyjściem zamiast wyciętego fragmentu.
full = onnx.load(source)
full.graph.output.append(helper.make_tensor_value_info(END, TensorProto.FLOAT, None))
whole = {}
for optimize in (False, True):
    work = session(full, optimize, 4)
    # Pozostałe wejście to numer języka. Nie wpływa na cechy dźwięku.
    feeds = {v.name: np.zeros([d.dim_value or 1 for d in v.type.tensor_type.shape.dim], np.int64)
             for v in full.graph.input if v.name != "input_values"}
    got = [work.run([END], {"input_values": x, **feeds})[0] for x in inputs.values()]
    whole["z optymalizacją" if optimize else "bez optymalizacji"] = difference(got, expected, inputs)

# 2. Samodzielny pakiet AIM uruchomiony poleceniem aim run.
chosen = ["cisza", "impuls w próbce 0", "ton 440 Hz, 0,5", "prostokąt 3000 Hz, ±1", "szum 1e-06, ziarno 1", "szum 0.01, ziarno 3", "szum 0.3, ziarno 10", "szum 0.3, ziarno 16"]
by_name, ran = dict(zip(inputs, expected)), []
with tempfile.TemporaryDirectory() as temporary:
    for name in chosen:
        file = Path(temporary) / "sygnal.json"
        file.write_text(json.dumps(inputs[name].tolist()))
        done = must(aim(HERE.parents[2], "run", folder / f"{PROGRAM}.safetensors", "--tensor", f"@{file}", "--json"))
        ran.append(np.asarray(json.loads(done["out"])["output"], np.float32))
package = difference(ran, [by_name[k] for k in chosen], chosen)

# 3. Dlaczego część zmian pojedynczych wag nie zmienia wyniku.
bands = numpy_helper.to_array(next(t for t in b.graph.initializer if t.name == "pasma_melowe"))
unused = np.flatnonzero(~bands.any(axis=1))
rng, missed = np.random.default_rng(17), []
for _ in range(100):
    pick = int(rng.integers(512)), int(rng.integers(400))
    if not difference(expected, run(changed(b, "filtry", nudge(*pick)), inputs, False, 1), inputs)["signals"]:
        missed.append(pick)
silent = [p for p in missed if p[0] % 256 in unused]
result = dict(full_model=dict(nodes=len(full.graph.node), **whole), aim_run=dict(tried=chosen, **package),
              single_weights=dict(tried=100, undetected=len(missed), in_unused_filters=len(silent), lost_in_rounding=len(missed) - len(silent),
                                  unused_tones=unused.tolist(), unused_filters=2 * len(unused)))
out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False))
