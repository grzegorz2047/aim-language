"""The real configuration on a small random network of 30 layers and 9 heads: shapes, finite numbers, report, size of the raw file, unchanged clean arrays."""
import sys; sys.path.insert(0, "research/debugger")
import numpy as np, json, time
import zagadka as z, zagadka5 as s
from losowa_siec import rnd, V
kept, real = [], z.Batch.clean
def clean(b, ids, see=None):
    c = real(b, ids); kept.append((c, [[a.copy() for a in g] for g in (c.resid, c.mid, c.z, c.mlp)], c.last.copy())); return c
z.Batch.clean = clean
m = rnd(neurons=450, size=.05); rng = np.random.default_rng(0); w = np.stack([rng.permutation(np.arange(2, V))[:6] for _ in range(7)]); cfg = dict(s.SMOL, block=4); t = time.time(); count, run = [0], s.run
def counted(*a, **k): count[0] += 1; return run(*a, **k)
s.run = counted
out, chk = s.measure(m, w, cfg, lambda *_: None); r = s.judge(out, cfg); json.dumps(s.safe(r), allow_nan=False); s.report(r, chk, cfg); s.table(out)
print("clean arrays unchanged", all(np.array_equal(c.last, l) and all(np.array_equal(a, b) for g, k in zip((c.resid, c.mid, c.z, c.mlp), q) for a, b in zip(g, k)) for c, q, l in kept))
print("conditions", sum("lead" in x for x in out.values()), "runs in a block", count[0] / 2, "+ 2 clean counted as 4; forecast counts", s.conditions(), "values of one text", sum(v[0].size for x in out.values() for v in x.values()), "seconds", round(time.time() - t))
