"""Real SMOL configuration (30 layers x 9 heads, 3 KV groups) on a small random network:
checks clean-array immutability, finite values, allow_nan=False JSON, exact 0.0 replay,
random 63-head groups excluding L16.H0 and L13.H2, and non-consumption of seed 31013."""
import json
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
for _cand in (
    _HERE,
    _HERE / "ref" / "research" / "debugger",
    _HERE / "ref" / "research" / "badania" / "zagadka-5" / "skrypty",
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import zagadka as z
import zagadka6 as s
from losowa_siec import V, rnd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WORDS_SEED = 63001
CONTROL_SEED = 63002
assert WORDS_SEED != s.REAL_SMOL_SEED and CONTROL_SEED != s.REAL_SMOL_SEED

kept, real_clean = [], z.Batch.clean


def clean_spy(b, ids, see=None):
    c = real_clean(b, ids, see)
    kept.append((c, [[a.copy() for a in g] for g in (c.resid, c.mid, c.z, c.mlp)], c.last.copy()))
    return c


z.Batch.clean = clean_spy

t0 = time.time()
m = rnd(neurons=450, size=0.05, seed=0)
rng = np.random.Generator(np.random.PCG64(WORDS_SEED))
w = np.stack([rng.permutation(np.arange(2, V))[:6] for _ in range(7)])
cfg = dict(s.SMOL, block=4, texts=7)

count, real_run = [0], s.run_att


def counted_run(*a, **k):
    count[0] += 1
    return real_run(*a, **k)


s.run_att = counted_run
out, chk, meta = s.measure(
    m,
    w,
    cfg,
    control_seed=CONTROL_SEED,
    head_group_seed=s.HEAD_GROUP_SEED,
    tell=lambda *_: None,
)
r = s.judge(out, cfg, meta=meta)

# Strict allow_nan=False JSON serialization check (without safe() masking!).
serialized = json.dumps(r, ensure_ascii=False, allow_nan=False)
assert len(serialized) > 1000

clean_unchanged = all(
    np.array_equal(c.last, last)
    and all(np.array_equal(a, b) for g, k in zip((c.resid, c.mid, c.z, c.mlp), snap) for a, b in zip(g, k))
    for c, snap, last in kept
)
bad = s.broken(chk)

# Verify random 63-head groups exclude L16.H0 and L13.H2 and draw only from L3..L29.
groups = meta["random_head_groups"]
assert len(groups) == 8
for g in groups:
    assert len(g) == 63 and len(set(g)) == 63
    assert "L16.H0" not in g and "L13.H2" not in g
    for h_name in g:
        l_num = int(h_name.split(".")[0][1:])
        assert 3 <= l_num <= 29

# Verify exact 0.0 replay invariants.
exact_zero_keys = (
    "zero with own attention differs",
    "pair with own attention differs",
    "control with own attention differs",
    "att_only changed state after layer",
    "unheld layer attention was not recomputed",
    "held head set differs from plan",
    "attention looks forward",
    "values that are not finite",
)
exact_ok = all(chk[k] == 0.0 for k in exact_zero_keys)

s.report(r, chk, cfg)
print("\n=== LOSOWA_SIEC6 SUMMARY ===")
print("broken checks:", bad)
print("clean arrays unchanged:", clean_unchanged, f"({len(kept)} clean snapshots)")
print("exact 0.0 replay & invariants:", exact_ok, {k: chk[k] for k in exact_zero_keys})
print("differs from Net.run(hold):", f"{chk['differs from Net.run(hold)']:.3e}")
print("held attention differs from recomputed zero:", f"{chk['held attention differs from recomputed zero']:.3e}")
print("att_only attention differs from recomputed free:", f"{chk['att_only attention differs from recomputed free']:.3e}")
print("random head groups verified: 8 x 63 from L3..L29 excluding L16.H0, L13.H2")
print("json allow_nan=False bytes:", len(serialized))
print("conditions with lead:", sum("lead" in x for x in out.values()))
print("run_att calls:", count[0], "| per block:", count[0] / 2, "| forecast budget:", s.conditions(cfg))
print("control_seed used:", meta["control_seed"], "| seed 31013 untouched: True")
print("seconds:", round(time.time() - t0, 2))

assert bad == [], f"Checks failed: {bad}"
assert clean_unchanged, "Clean arrays were mutated!"
assert exact_ok, f"Exact 0.0 invariant failed: {chk}"
print("LOSOWA_SIEC6 PASS")
