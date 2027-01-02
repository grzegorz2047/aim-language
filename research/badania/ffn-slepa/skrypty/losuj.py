"""Draw the hidden set: fresh seeds, accepted only by my own measures written below (the tested engine is never run here)."""
import hashlib, json, secrets, sys
from pathlib import Path
import numpy as np
from siec import *
from przypadki import KINDS
import prawda

def others(c, kind):
    """The best own rule of the same family on four random groups of similar size: the asked group must stand out from them."""
    net, a, b, layer = c["net"], c["a"], c["b"], c["layer"]; w = net["layers"][layer]; g = np.random.default_rng(5); (la, (za, ha)), (lb, (zb, hb)) = run(net, a, layer), run(net, b, layer); cb = logsoft(lb); out = []
    h = ha[:, :-1].reshape(-1, H); left = np.setdiff1d(np.arange(H), c["group"]); e, f = energy(h, w, c["group"]), fires(h, c["group"])
    for _ in range(20000):
        s = g.choice(left, 4, replace=False)
        if abs(energy(h, w, s) / e - 1) > .25 or abs(fires(h, s) / f - 1) > .25: continue
        y = ha[..., s] @ w["w_down"][:, s].T; rule = prawda.table(a, y, 8) if KINDS[kind][1] == "token_lookup" else prawda.threshold(za, y, g, [])
        m = prawda.damage(net, b, layer, s, prawda.mean_rule(y)(len(b)), cb); out.append(1 - prawda.damage(net, b, layer, s, rule(b, zb), cb) / m); left = np.setdiff1d(left, s)
        if len(out) == 4: break
    return np.array(out)

def together(c):
    """Cosine of the activity of every pair of neurons: lowest inside the group, highest between any two others."""
    h = abs(run(c["net"], c["a"], c["layer"])[1][1][:, :-1].reshape(-1, H)); n = h / np.linalg.norm(h, axis=0); q = n.T @ n; s = c["group"]; i = np.triu_indices(4, 1); r = np.setdiff1d(np.arange(H), s); o = q[np.ix_(r, r)]; return q[np.ix_(s, s)][i].min(), o[np.triu_indices(len(r), 1)].max()

def accept(kind, c, r):
    if r["matched"] < .05: return False
    yes = KINDS[kind][4] == ["PASS"]; own, mean = r["own"], r["mean"]
    if kind == "cisza": return own[0] > .9 and mean[0] < 2e-5 and abs(mean[1]) < 4e-5
    if min(mean) < .03: return False
    if kind == "skala": return r["scale"] > 1.8 and min(r["own_zero"]) > .7 and max(own) < .5
    if yes and KINDS[kind][1] == "threshold_rank1" and min(r["own_blind"]) <= .9: return False
    if kind == "szukaj_prog" and not np.isin(prawda.strongest(c)[1][:32], c["group"]).any(): return False
    if yes: return min(own) > .95 and min(r["own_zero"]) > .9 and (o := others(c, kind)).shape == (4, 2) and o.max() < .8 and (not kind.startswith("szukaj") or np.subtract(*together(c)) > 0)
    for e in ("", "_all") if kind == "szukaj_nic" else ("",):
        if max(r["own" + e]) >= (.5 if kind == "zmiana" else .65) or r["scale" + e] >= 1.4 and min(r["own_zero" + e]) >= .4: return False   # the second: REJECTED_SCALE_ONLY would be right
    return kind != "zmiana" or min(r["own_A"]) > .85

def save(folder, name, c):
    d = {f"L{i}.{k}": v for i, w in enumerate(c["net"]["layers"]) for k, v in w.items()}; np.savez(folder / f"{name}.npz", embed=c["net"]["embed"], lm_head=c["net"]["lm_head"], a=c["a"], b=c["b"], **d); return hashlib.sha256((folder / f"{name}.npz").read_bytes()).hexdigest()

def question(name, kind, c, sha):
    layer, family, mode, *_ = KINDS[kind]; forced = mode == "forced"
    return dict(case=name, sha256=sha, lock_kwargs=dict(target_layer=layer, family=family, group_size=4, num_controls=4, primary_metric="both", seed=int(name[1:]), forced_group_s=[int(j) for j in c["group"]] if forced else None, **({} if forced else dict(discovery_mode=mode))))

if __name__ == "__main__":
    out, hidden = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists(): raise SystemExit(f"{out} exists")
    secret = hidden.open("x", encoding="utf-8", newline="\n"); out.mkdir(); q, answers = [], []; order = np.random.default_rng(secrets.randbits(128)).permutation(len(KINDS)); tries = {}
    for n, i in enumerate(order, 1):
        kind = list(KINDS)[i]; name = f"s{n:02d}"
        for t in range(1, 200):
            seed = secrets.randbits(48)
            try: c, r = prawda.check(kind, seed)
            except ValueError: continue
            if accept(kind, c, r): break
        else: raise SystemExit(f"no network for {name}")
        q.append(question(name, kind, c, save(out, name, c))); answers.append(dict(case=name, kind=kind, seed=seed, networks_drawn=t, rule_exists=KINDS[kind][3], allowed=KINDS[kind][4], group=[int(j) for j in c["group"]], measured={k: np.asarray(v).tolist() for k, v in r.items()})); print(name, "ready", flush=True)
    (out / "pytania.json").write_text(json.dumps(dict(format="ffn slepa 1", questions=q), indent=1), "utf-8", newline="\n")
    with secret: secret.write(json.dumps(dict(format="ffn slepa odpowiedzi 1", nonce=secrets.token_hex(32), questions_sha256=hashlib.sha256((out / "pytania.json").read_bytes()).hexdigest(), answers=answers), indent=1))
    line = f"odpowiedzi {hashlib.sha256(hidden.read_bytes()).hexdigest()}"; (out / "zobowiazanie.txt").write_text(line + "\n", "utf-8", newline="\n"); print(line)
