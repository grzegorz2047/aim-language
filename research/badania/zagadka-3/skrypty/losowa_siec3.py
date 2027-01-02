"""The real configuration on a small random network of 30 layers and 9 heads: shapes, finite numbers, report, size of the raw file, unchanged clean arrays."""
import sys; sys.path.insert(0, "research/debugger")
import numpy as np, json, time
import zagadka as z, zagadka3 as s
from losowa_siec import rnd, V
kept, real = [], z.Batch.clean
def clean(b, ids, see=None):
    c = real(b, ids); kept.append((c, [[a.copy() for a in g] for g in (c.resid, c.mid, c.z, c.mlp)], c.last.copy())); return c
z.Batch.clean = clean
m = rnd(); rng = np.random.default_rng(0); draw = lambda n: np.stack([rng.permutation(np.arange(2, V))[:7] for _ in range(n)]); w = draw(4); cfg = dict(s.SMOL, block=3); t = time.time(); count, run = [0], s.run
def counted(*a, **k): count[0] += 1; return run(*a, **k)
s.run = counted
out, chk = s.measure(m, w[:, :6], w[:, 6], draw(5)[:, :6], cfg, lambda *_: None); r = s.judge(out, cfg); s.finish(r, chk); json.dumps(s.safe(r), allow_nan=False); s.report(r, chk, cfg)
n = z.Net(m); rows = z.build(w[:3, :6], np.zeros((3, 1), int)); c = real(n.b, rows); at, tg = z.places(rows, 6)
def hold(w_, a, v): w_[:, :, 1:] = c.z[2][:, :, 1:]
x = run(n, c, heads={1: lambda w_, a, v: w_[:, 4, 0].fill(0), 2: hold}); print("holding all nine heads equals a plain run", abs(n.score(x, at, tg)[0].mean(1) - out["L1.H4 | pair+hub+rest held"]["lead"][:3]).max() < 1e-9)
print("clean arrays unchanged", all(np.array_equal(c.last, l) and all(np.array_equal(a, b) for g, k in zip((c.resid, c.mid, c.z, c.mlp), q) for a, b in zip(g, k)) for c, q, l in kept))
print("conditions", sum("lead" in x for x in out.values()), "runs in a block", count[0] / 2, "+ 3 clean; forecast counts", s.conditions(cfg), "values of one text", sum(v[0].size for x in out.values() for v in x.values()), "seconds", round(time.time() - t))
