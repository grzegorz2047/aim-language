"""Niezależna kontrola po wyniku: te same ściśnięte wagi wstawione do pliku ONNX i policzone przez ONNX Runtime."""
from pathlib import Path
import sys
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
import model as M
import pomiar as X
source, tok, folder, results, tmp, *names = sys.argv[1:]
model = M.Model(folder); ids = M.repeated(M.words(tok), 1).astype(np.int64)
opt = ort.SessionOptions(); opt.intra_op_num_threads = 4
for name in names:
    W, _ = X.weights(model, name)
    m = onnx.load(source); place = {t.name: t for t in m.graph.initializer}
    for l in range(M.L):
        for p, part in M.PARTS.items():
            t = place[f"model.layers.{l}.{part}.MatMul.weight"]
            t.CopyFrom(numpy_helper.from_array(np.ascontiguousarray(W[l][p].T), t.name))
    onnx.save(m, tmp); del m, place, W
    s = ort.InferenceSession(tmp, opt, providers=["CPUExecutionProvider"]); out = []
    for a in range(0, len(ids), 4):
        x = ids[a:a + 4]; feed = {"input_ids": x, "attention_mask": np.ones_like(x), "position_ids": np.tile(np.arange(x.shape[1]), (len(x), 1))}
        have = {i.name for i in s.get_inputs()}; feed = {k: v for k, v in feed.items() if k in have}
        feed.update({n: np.zeros((len(x), M.KV, 0, M.DH), np.float32) for n in have if n.startswith("past")})
        y = s.run(["logits"], feed)[0][:, 1:-1].astype(np.float64); y -= y.max(-1, keepdims=True)
        nll = np.log(np.exp(y).sum(-1)) - np.take_along_axis(y, x[:, 2:, None], -1)[..., 0]
        out.append(np.stack([nll[:, :31].mean(1), nll[:, 32:].mean(1)], 1))
    r, mine = np.concatenate(out), np.load(f"{results}/{name}.npz")["wynik"][:, :2]
    print(f"{name:8} ORT G {(r[:, 0] - r[:, 1]).mean():.5f}  NumPy G {(mine[:, 0] - mine[:, 1]).mean():.5f}  największa różnica błędu ciągu {np.abs(r - mine).max():.2e}", flush=True)
    del s; Path(tmp).unlink()
