"""Kontrola przed pomiarem: wagi, zgodność z ONNX Runtime i znany zysk na ciągach roboczych."""
import sys, time
from pathlib import Path
import numpy as np
import model as M
onnx_path, tok, folder = sys.argv[1:4]
assert Path(onnx_path).stat().st_size == M.ONNX_SIZE
if not (Path(folder) / "model.embed_tokens.npy").exists():
    print("wagi z niezerową dolną połową bitów (0 = dokładne BF16):", M.export(onnx_path, folder))
m = M.Model(folder); w = M.words(tok); ids = M.repeated(w, 1)
print("słów", len(w), "ziarno 1:", M.digest(ids), "ziarno 2:", M.digest(M.repeated(w, 2)))
t = time.time(); r = M.score(m, m.W, ids); print("czas", round(time.time() - t, 1), "s")
print("błąd 1. połowa, 2. połowa, trafienia:", r.mean(0), "zysk G", (r[:, 0] - r[:, 1]).mean())
for keep in (M.keep_heads(M.CIRCUIT), M.keep_parts(range(16, 19), M.ATT), M.keep_parts(range(16, 25), M.ATT)):
    W, kept = M.damaged(m, 4, keep=keep); print("chronionych wag", kept)
if len(sys.argv) > 4:
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = 2
    s = ort.InferenceSession(onnx_path, o, providers=["CPUExecutionProvider"])
    x = ids[:1]; f = {"input_ids": x, "attention_mask": np.ones_like(x), "position_ids": np.arange(x.shape[1])[None]}
    f = {k: v.astype(np.int64) for k, v in f.items() if k in {i.name for i in s.get_inputs()}}
    for i in s.get_inputs():
        if i.name.startswith("past"): f[i.name] = np.zeros((1, M.KV, 0, M.DH), np.float32)
    a = s.run(["logits"], f)[0]; b = M.logits(m, M.run(m, m.W, x))
    print("największa różnica z ONNX Runtime:", float(np.abs(a - b).max()), "te same najlepsze tokeny:", bool((a.argmax(-1) == b.argmax(-1)).all()))
