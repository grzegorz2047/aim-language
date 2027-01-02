"""Czy model w NumPy liczy to samo co ONNX Runtime na ciągu pełnej długości. Tylko losowe słowa, bez tekstów i bez oceny podpowiedzi.

python sprawdz_narzedzie.py WAGI KATALOG_MODELU {numpy|ort} WYNIK.npz
"""
from pathlib import Path
import sys
import time

import numpy as np

import model as M
import zapis as Z

wagi, folder, co, wynik = sys.argv[1:]
y = np.random.default_rng(77).choice(M.words(Path(folder) / "tokenizer.json"), Z.N)
ids = np.concatenate([[0], y[:-1]])[None]
start = time.perf_counter()
if co == "numpy":
    m = M.Model(wagi)
    start = time.perf_counter()
    x = Z.stan(m, y)
    s = np.concatenate([a.astype(np.float32) for _, a in Z.kawalki(m, x)])
else:
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    r = ort.InferenceSession(str(Path(folder) / "onnx/model.onnx"), opt, providers=["CPUExecutionProvider"])
    feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "position_ids": np.arange(Z.N)[None]}
    feed = {i.name: feed[i.name] if i.name in feed else np.zeros((1, 3, 0, 64), "f") for i in r.get_inputs()}
    start = time.perf_counter()
    s = r.run(["logits"], feed)[0][0]
czas = time.perf_counter() - start
s = s.astype(np.float64)
top = s.max(-1, keepdims=True)
nll = np.log(np.exp(s - top).sum(-1)) + top[:, 0] - s[np.arange(Z.N), y]
np.savez(wynik, nll=nll, top=s.argmax(-1), probka=s[::64])
print(co, f"{czas:.1f} s")
