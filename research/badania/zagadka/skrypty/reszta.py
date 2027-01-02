from proba_sucha import *
from wspolne import _Work
import json
# 1. stan miejsca 0 mozna podejrzec przez Batch.attention
class Rec(Batch):
    def attention(self, l, x):
        self.seen[l] = x[:, 0].copy(); return super().attention(l, x)
m = net(0); ids = rows(sequences(100, 4), "0"); cl = Batch(m).clean(ids); r = Rec(m); r.seen = {}
r.run(cl, {P("L0.H2"): None}); print("warstwy ze stanem miejsca 0:", sorted(r.seen), "roznica w L2", float(abs(r.seen[2] - cl.resid[2][:, 0]).max()))
# 2. proba 3: czy 'nastepne' mierzy tez miejsce 0
w = _Work(Causes(m), [[0, 5, 6, 7]], "zdania", "nastepne", "zero", (), -1, None, 1, None, lambda: False); print("nastepne mierzy miejsca", w.positions)
from netdbg import causes; print("zdan w REFERENCE:", len(causes.REFERENCE))
# 3. fakt 4
d = json.load(open("<brudnopis>/zapas/research/debugger/checks/wynik-18-8-surowy.json", encoding="utf8"))
def find(x, k="", out=None):
    out = {} if out is None else out
    if isinstance(x, dict):
        for a, b in x.items(): find(b, k + "/" + str(a), out)
    elif isinstance(x, list) and len(x) == 256: out[k] = x
    return out
f = find(d); ks = [k for k in f if "bez_zmian" in k or "L18.H6/" in k and "bez zmian" in k]; print(ks)
for k in ks:
    if k.endswith("bez_zmian"): a = np.array(f[k]); print(k, a.mean(), a.min(), a.max())
loss = np.array(next(f[k] for k in ks if k.endswith("bez_zmian") and "logit" not in k))
for k in f:
    if "uwaga" in k and "bez zmian" in k and "L18.H6" in k: print(k, round(float(np.corrcoef(loss, f[k])[0, 1]), 3))
