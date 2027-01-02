"""Suchy bieg planu na sieciach sztucznych. Bez prawdziwych wag."""
from wspolne import *
from wspolne import _Work
from dataclasses import replace
P = parse_piece
HALF = 12

def net(seed, g=9.0):
    """L0.H0: poprzednie slowo. L1.H0: kopiuje. L0.H2: stawia 'sink' tylko w miejscu 0. L0.H3: stawia 'done' przy kazdym zwyklym slowie."""
    c, rng = synthetic.CFG, np.random.default_rng([seed, 5])
    w = synthetic._random(rng, 0.004, c); n = c.vocab
    b = np.linalg.qr(rng.standard_normal((c.width, c.width)))[0]
    word, before = b[:n], b[n:2*n]; always, isstart, sink, done = b[2*n:2*n+4]
    emb = 2.0*word + always; emb[0] += isstart - always*0
    w["model.embed_tokens.weight"] = emb
    R = lambda l, k, i: w[f"model.layers.{l}.self_attn.{k}.weight"][i*64:(i+1)*64]
    O = lambda l, i: w[f"model.layers.{l}.self_attn.o_proj.weight"][:, i*64:(i+1)*64]
    half = 32; fast, slow = np.arange(12), np.arange(12, half); turn = c.theta**(-fast/half)
    pair = np.concatenate([slow, slow+half])[:n]
    R(0,"q_proj",0)[fast] = 6*always
    R(0,"k_proj",0)[fast] = 6*np.cos(turn)[:,None]*always; R(0,"k_proj",0)[fast+half] = 6*np.sin(turn)[:,None]*always
    R(0,"v_proj",0)[:n] = word; O(0,0)[:, :n] = 0.4*before.T
    for h in (2, 3): R(0,"q_proj",h)[fast] = 6*always
    R(0,"k_proj",1)[fast] = 6*always                       # patrzy na siebie
    R(0,"v_proj",1)[0] = isstart; R(0,"v_proj",1)[1] = always - isstart
    O(0,2)[:,0] = 0.4*sink; O(0,3)[:,1] = 0.4*done
    R(1,"q_proj",0)[pair[1:]] = 4*word[1:]; R(1,"k_proj",0)[pair[1:]] = 4*before[1:]
    R(1,"q_proj",0)[pair[0]] = g*(3*always + 1.0*done); R(1,"k_proj",0)[pair[0]] = 0.7*sink + 2*isstart
    R(1,"v_proj",0)[1:n] = word[1:]; O(1,0)[:, 1:n] = 1.5*word[1:].T
    return synthetic._model(w, "siec z dwoma hamulcami")

def sequences(seed, n):
    rng = np.random.default_rng(seed); return np.stack([rng.permutation(np.arange(2, 40))[:HALF+1] for _ in range(n)])

def rows(s, start):
    words = s[:, :HALF]; two = np.concatenate([words, words], 1)
    head = {"0": np.zeros((len(s),1),int), "1": np.ones((len(s),1),int), "slowo": s[:, HALF:], "brak": np.zeros((len(s),0),int)}[start]
    return np.concatenate([head, two], 1)

def places(ids, offset):
    i = np.arange(HALF-1) + HALF + offset; b = np.repeat(np.arange(len(ids)), len(i)); i = np.tile(i, len(ids)); return b, i, ids[b, i+1]

def variants(clean, p, mean):
    own = clean.mlp[p.layer] if p.kind == "MLP" else clean.z[p.layer][:, p.index]
    first, rest = own.copy(), own.copy(); first[:, 0] = 0; rest[:, 1:] = 0
    return {"zero": None, "pierwsze": first, "reszta": rest, "srednia": mean[p]}

def name(all_, first, rest, rng):
    """Zasady z PLAN.md, 'nie powtorzyl sie' sprawdzane najpierw. Wejscie: strata przewagi na ciag."""
    if -all_.mean() < 1: return "nie powtórzył się", None
    ix = rng.integers(len(all_), size=(4000, len(all_)))
    def share(x): return x.sum()/all_.sum(), np.percentile(x[ix].sum(1)/all_[ix].sum(1), [2.5, 97.5])
    (a, ca), (r, cr) = share(first), share(rest)
    n = "przez początek" if a >= .7 and ca[0] > .5 and r <= .3 else "przez dalsze słowa" if r >= .7 and cr[0] > .5 and a <= .3 else "oba naraz"
    return n, (round(a,3), ca.round(3).tolist(), round(r,3), cr.round(3).tolist())

def trial(m, seed, parts, s, fit):
    c, B, bk = Causes(m), Batch(m), None; bk = Backups(c); rng = np.random.default_rng(0)
    ids = rows(s, "0"); clean = B.clean(ids); pl = places(ids, 1); N = len(s)
    lead = lambda x, pl=pl: bk._ahead(x, pl).reshape(N, -1).mean(1)
    f = B.clean(rows(fit, "0"))
    mean = {p: (f.mlp[p.layer] if p.kind == "MLP" else f.z[p.layer][:, p.index]).mean(0) for p in c.pieces}
    base = lead(clean.last); out = {}
    # obie maski razem = zero wszedzie; i dokladnosc maski dla kazdej czesci
    worst = 0; worst0 = 0; direct = 0
    for p in c.pieces:
        v = variants(clean, p, mean)
        own = clean.mlp[p.layer] if p.kind == "MLP" else clean.z[p.layer][:, p.index]
        both = np.where(np.arange(ids.shape[1])[None, :, None] == 0, v["pierwsze"], v["reszta"])
        assert np.array_equal(both, np.zeros_like(both))
        worst = max(worst, abs(B.run(clean, {p: both}) - B.run(clean, {p: None})).max())
        xm = B.run(clean, {p: v["srednia"]}); worst0 = max(worst0, abs(xm[:, 0] - clean.last[:, 0]).max() / abs(clean.last[:, 0]).max())
        xr = B.run(clean, {p: v["reszta"]}); direct = max(direct, abs(xr[:, 0] - clean.last[:, 0]).max())
        assert np.array_equal(B.run(clean, {p: own}), clean.last)
    print(f"  seed {seed}: zero=obie maski, roznica {worst}; srednia rusza miejsce 0 o {worst0:.1e} (wzgl.); 'reszta' rusza miejsce 0 o {direct}")
    print(f"  stan miejsca 0 jednakowy w ciagach: {all(float(abs(r[:,0]-r[:1,0]).max()) < 1e-4 for r in clean.resid)}; przewaga bez zmian {base.mean():.2f}")
    for p in map(P, parts):
        e = {k: base - lead(B.run(clean, {p: v})) for k, v in variants(clean, p, mean).items()}
        n, info = name(e["zero"], e["pierwsze"], e["reszta"], rng); out[str(p)] = n
        print("   ", p, {k: round(float(v.mean()), 2) for k, v in e.items()}, n, info or "")
    return out, base

def other_starts(m, s, parts):
    B = Batch(m); bk = Backups(Causes(m)); N = len(s); res = {}
    for st in ("0", "1", "slowo", "brak"):
        ids = rows(s, st); off = 0 if st == "brak" else 1; pl = places(ids, off)
        assert np.array_equal(pl[2].reshape(N, -1), s[:, 1:HALF]), st     # te same przewidywane slowa
        for start_arg in (0, 1):
            w = _Work(Causes(m), ids.tolist(), "ciagi", "powtorka", "zero", (), -1, None, start_arg, None, lambda: False)
            res.setdefault(st, {})[f"_Work(start={start_arg})"] = sorted({len(t) for t in w.targets}), all(t == row for t, row in zip(w.targets, s[:, 1:HALF].tolist()))
        clean = B.clean(ids); lead = lambda x: bk._ahead(x, pl).reshape(N, -1).mean(1)
        b = lead(clean.last); res[st]["bez zmian"] = round(float(b.mean()), 2)
        res[st].update({p: round(float((b - lead(B.run(clean, {P(p): None}))).mean()), 2) for p in parts})
    for k, v in res.items(): print("   ", k, v)

if __name__ == "__main__":
    good = []
    for seed in range(5):
        out, _ = trial(net(seed), seed, ["L0.H2", "L0.H3", "L0.H0", "L0.H1", "L1.H0"], sequences(100+seed, 64), sequences(200+seed, 32))
        good.append(out["L0.H2"] == "przez początek" and out["L0.H3"] == "przez dalsze słowa")
    print("nazwy zgodne z budowa:", good)
    print("PROBA 2"); other_starts(net(0), sequences(100, 64), ["L0.H2", "L0.H3"])
    print("SIEC LOSOWA: srednie z Causes.means"); m = synthetic.control(0); c = Causes(m)
    from netdbg.causes import repeated
    ids = repeated(m, 7, 16); mk, _ = c.means("ciagi", ids.shape[1]); cl = c.batch.clean(ids)
    print("  miejsce 0 zmienione srednia najwyzej o", max(float(abs(c.batch.run(cl, {p: mk[p]})[:, 0] - cl.last[:, 0]).max()) for p in c.pieces))
    try: c.means("ciagi", ids.shape[1]-1); print("  inna dlugosc: brak bledu")
    except ValueError as e: print("  inna dlugosc:", e)
    # zestaw z roznych warstw: zamrozenie czystego wyniku poza maska
    def frozen(p, q):
        vp, vq = (variants(cl, x, mk)["pierwsze"] for x in (p, q)); got = c.batch.run(cl, {p: vp, q: vq})
        x1 = cl.resid[0]  # dokladnie: licz na biezaco
        x = cl.resid[0]
        for l in range(c.cfg.layers):
            _, z = c.batch.attention(l, x); z = z.copy()
            for r in (p, q):
                if r.layer == l: z[:, r.index, 0] = 0
            x = x + c.batch.join(l, z); x = x + c.batch.mlp(l, x)
        return float(abs(got - x).max())
    print("  para L0.H0+L1.H0 z maska 'pierwsze' rozni sie od prawdziwej o", frozen(P("L0.H0"), P("L1.H0")))
