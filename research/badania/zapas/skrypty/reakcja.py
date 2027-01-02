"""Does the rest of a set wake a part up? Plan: PLAN-REAKCJA.md. Needs the debugger at 6f23b2c and its numpy."""
import hashlib, json, os, sys, threading, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "research/debugger")
from netdbg import causes
from netdbg.batch import Batch, multiply
from netdbg.model import Model, Piece, fetch, parse_piece, rope, rotate, scale, silu, softmax
from netdbg.session import Session

BIG, TOL = 0.2, 1e-6
SETS = {"set1": ["L23.MLP", "L27.MLP", "L28.MLP", "L29.MLP"], "set2": ["L11.MLP", "L23.H0", "L28.MLP", "L29.H2", "L29.MLP"]}
OTHER = {"set1": ["L24.MLP", "L25.MLP", "L26.MLP"], "set2": ["L12.MLP", "L23.H3", "L26.MLP", "L29.H3"]}
ODD = ["L2.MLP", "L0.H5", "L9.MLP"]


class Net:
    def __init__(self, m):
        self.m, self.b, self.c = m, Batch(m), m.cfg

    def frozen(self, l, x, clean, head):
        """Write of layer l on state x, with the input scale of the clean run."""
        L, c = self.m.layers[l], self.c
        if not head:
            y = x * scale(clean.mid[l], c.eps)[..., None] * L.n2
            return multiply(silu(multiply(y, L.gate)) * multiply(y, L.up), L.down)
        n, T, _ = x.shape
        y = x * scale(clean.resid[l], c.eps)[..., None] * L.n1
        q, k, v = (multiply(y, w).reshape(n, T, count, c.head).transpose(0, 2, 1, 3) for w, count in ((L.q, c.heads), (L.k, c.groups), (L.v, c.groups)))
        cos, sin = rope(c, T)
        s = rotate(q, cos, sin) @ rotate(k, cos, sin)[:, self.b.groups].swapaxes(-1, -2) / np.float32(np.sqrt(c.head))
        s[..., ~np.tri(T, dtype=bool)] = -np.inf
        return softmax(s) @ v[:, self.b.groups]

    def run(self, clean, places, off=(), K=None, write=None, fixed=False):
        """off: zeroed parts. write: K writes this array. Returns margin per place, direct write of K, its array, input norm ratio."""
        c, m, (b, i, target) = self.c, self.m, places
        off, seen = set(off), None
        first = min([p.layer for p in off] + ([K.layer] if K else []), default=c.layers)
        x = clean.resid[first] if first < c.layers else clean.last
        for l in range(first, c.layers):
            here = K is not None and K.layer == l
            z = (clean.z[l] if l == first else self.b.attention(l, x)[1]).copy()
            if here and K.kind == "H":
                seen = scale(clean.resid[l], c.eps)[b, i] / scale(x, c.eps)[b, i]
                if write is not None:
                    z[:, K.index] = write
                elif fixed:
                    z[:, K.index] = self.frozen(l, x, clean, True)[:, K.index]
            for p in off:
                if p.kind == "H" and p.layer == l:
                    z[:, p.index] = 0
            x = x + self.b.join(l, z)
            if here and K.kind == "H":
                own = z[:, K.index].copy()
            if Piece("MLP", l) in off:
                out = np.zeros_like(x)
            elif here and K.kind == "MLP" and write is not None:
                out = write
            elif here and K.kind == "MLP" and fixed:
                out = self.frozen(l, x, clean, False)
            else:
                out = self.b.mlp(l, x)
            if here and K.kind == "MLP":
                seen, own = scale(clean.mid[l], c.eps)[b, i] / scale(x, c.eps)[b, i], out
            x = x + out
        y = x[b, i]
        logits = ((y * scale(y, c.eps)[:, None] * m.norm) @ m.emb.T).astype(np.float64)
        row = np.arange(len(y)); right = logits[row, target]; logits[row, target] = -np.inf; top = logits.max(-1)
        margin = right - top - np.log(np.exp(logits - top[:, None]).sum(-1))
        if K is None:
            return margin
        d = ((m.emb[target] - m.emb.mean(0)) * m.norm * scale(clean.last[b, i], c.eps)[:, None]).astype(np.float64)
        direct = np.einsum("nd,nd->n", d, own[b, i]) if K.kind == "MLP" else np.einsum(
            "nd,nd->n", (d @ m.layers[K.layer].o).reshape(len(b), c.heads, c.head)[:, K.index], own[b, i])
        return margin, direct, own, seen


def measure(net, clean, places, rest, K):
    """One value per text for each state of the pair (rest, K)."""
    b = places[0]; size = np.bincount(b); mean = lambda v: np.bincount(b, v) / size
    f00, w00, own0, _ = net.run(clean, places, (), K)
    f10, w10, own1, norm = net.run(clean, places, rest, K)
    fixed10, wf, _, _ = net.run(clean, places, rest, K, fixed=True)
    v = dict(f00=f00, f01=net.run(clean, places, [K]), f10=f10, f11=net.run(clean, places, [*rest, K]), freeze=net.run(clean, places, rest, K, own0)[0],
             fixed10=fixed10, write_clean=w00, write_real=w10, write_frozen=wf, norm_ratio=norm)
    checks = dict(plain=abs(f00 - net.run(clean, places)).max(), replay00=abs(net.run(clean, places, (), K, own0)[0] - f00).max(),
                  replay10=abs(net.run(clean, places, rest, K, own1)[0] - f10).max(), fixed00=abs(net.run(clean, places, (), K, fixed=True)[0] - f00).max())
    return {k: mean(x) for k, x in v.items()}, {k: float(x) for k, x in checks.items()}


def judge(v, checks, can_react=True):
    t = dict(R=v["f10"] - v["freeze"], F=v["fixed10"] - v["freeze"], P=v["freeze"] - v["f11"] - v["f00"] + v["f01"], I=v["f10"] - v["f11"] - v["f00"] + v["f01"],
             help=v["f10"] - v["f11"], harm=v["f11"] - v["freeze"], source_loss=v["f00"] - v["f10"], alone=v["f00"] - v["f01"], rise_real=v["write_real"] - v["write_clean"], rise_frozen=v["write_frozen"] - v["write_clean"])
    a = {k: float(x.mean()) for k, x in t.items()}; s = {k: float(x.std(ddof=1) / np.sqrt(len(x))) for k, x in t.items()}
    R, F, r, f = a["R"], a["F"], 2 * s["R"], 2 * s["F"]
    ratio = F / R if R >= BIG else None; harm = max(0., a["harm"]) / R if R >= BIG else None
    if max(checks.values()) > TOL: name = "invalid control"
    elif not can_react: name = "first part, cannot react"
    elif R >= BIG and R > r:
        if a["source_loss"] <= 2 * s["source_loss"]: name = "no loss to cover"
        elif F < BIG or F <= f: name = "scale"
        elif a["help"] < BIG or harm > .5: name = "undecided"
        elif max(0., a["harm"] + 2 * s["harm"]) / (R - r) > .5 or a["help"] <= 2 * s["help"]: name = "ratio uncertain"
        else: name = "active" + (", mostly by scale" if ratio < .5 else ", frozen scale overstates" if ratio > 2 else "")
    elif R < BIG and a["rise_frozen"] >= BIG: name = "measure error"
    elif R < BIG and a["P"] >= BIG: name = "passive"
    else: name = "undecided"
    return dict(name=name, mean=a, error=s, ratio=ratio, harm_share=harm, positive=int((t["R"] >= BIG).sum()), negative=int((t["R"] <= -BIG).sum()), texts=len(t["R"]),
                states={k: float(x.mean()) for k, x in v.items()}, norm_max=float(v["norm_ratio"].max()), checks=checks)


def study(s, rows, jobs, tell=print, stop=lambda: None):
    """jobs: (label, rest, K). Every job on every text, one value per text."""
    net = Net(s.causes.m); work = causes._Work(s.causes, rows, "ciagi", "powtorka", "zero", (), -1, None, 1, None, lambda: False)
    got = {j: {} for j in range(len(jobs))}; chk = {j: {} for j in got}
    for k, which in enumerate(work.blocks):
        clean, places = work.block(k)
        for j, (label, rest, K) in enumerate(jobs):
            stop(); v, c = measure(net, clean, places, [parse_piece(p, net.c) if isinstance(p, str) else p for p in rest], parse_piece(K, net.c) if isinstance(K, str) else K)
            for key, x in v.items(): got[j].setdefault(key, np.empty(len(rows)))[which] = x
            for key, x in c.items(): chk[j][key] = max(x, chk[j].get(key, 0))
            tell(f"block {k + 1}/{len(work.blocks)} {label} {K}")
    out = []
    for j, (label, rest, K) in enumerate(jobs):
        layer = lambda p: (p.layer, p.kind == "MLP") if not isinstance(p, str) else (int(p[1:].split(".")[0]), p.endswith("MLP"))
        out.append(dict(label=label, rest=list(map(str, rest)), K=str(K), **judge(got[j], chk[j], any(layer(p) < layer(K) for p in rest)), values={a: np.round(x, 6).tolist() for a, x in got[j].items()}))
    return out


if __name__ == "__main__":
    began = time.time(); folder = fetch(None); s = Session(causes.identify(Model.load(folder), folder), None, None)
    rows = s.map_input([], 64, 31002, False, None)["rows"]
    jobs = [(n, [p for p in full if p != K], K) for n, full in SETS.items() for K in full]
    jobs += [(n + " other", OTHER[n], K) for n in SETS for K in ("L28.MLP", "L29.MLP")] + [("odd", [p], "L28.MLP") for p in ODD]
    def stop():
        if time.time() - began > 3 * 3600: raise SystemExit("time limit")
        if int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") > 6_000_000_000: raise SystemExit("memory limit")
    r = study(s, [list(map(int, x)) for x in rows], jobs, lambda t: print(round(time.time() - began), "s", t, flush=True), stop)
    Path("reaction.json").write_text(json.dumps(r), "utf-8")
    print("sha256", hashlib.sha256(Path("reaction.json").read_bytes()).hexdigest(), "seconds", round(time.time() - began), "sequences", len(rows), "numpy", np.__version__)
    f = lambda x: "-" if x is None else f"{x:.3f}"
    for x in r:
        a, e, w = x["mean"], x["error"], x["states"]
        print(f"\n{x['label']} | K={x['K']} | off={'+'.join(x['rest'])} | {x['name']} | R>=0.2: {x['positive']}, R<=-0.2: {x['negative']} of {x['texts']} | checks {max(x['checks'].values()):.1e}")
        print("  ", *(f"{k}={f(a[k])}±{f(e[k])}" for k in a)); print("   F/R", f(x["ratio"]), "harm", f(x["harm_share"]), "norm max", f(x["norm_max"]), *(f"{k}={f(v)}" for k, v in w.items()))
