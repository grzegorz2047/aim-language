"""The real configuration on a small random network of 30 layers and 9 heads: shapes, finite numbers, report, size of the clean arrays."""
import sys; sys.path.insert(0, "research/debugger")
import numpy as np, json, time
import zagadka2 as s
from losowa_siec import rnd, V
m = rnd(); rng = np.random.default_rng(0); draw = lambda n: np.stack([rng.permutation(np.arange(2, V))[:7] for _ in range(n)]); w = draw(4); cfg = dict(s.SMOL, block=3, donors=2, others=7); t = time.time()
out, chk = s.measure(m, w[:, :6], w[:, 6], draw(5)[:, :6], cfg, lambda *_: None); r = s.judge(out, cfg); json.dumps(s.safe(r), allow_nan=False); s.report(r, out, chk, cfg)
print("conditions", len(out), "forecast counts", s.conditions(cfg, 9), "seconds", round(time.time() - t))
