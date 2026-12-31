"""Krok 4, dobór na zdaniach roboczych (grupa A): policz klucz, odpowiedź, próg i siłę według planu.

    python research/debugger/wstrzykiwanie/poprawka_dobor.py

Zdań końcowych B, C i D ten skrypt nie czyta. Wynik całej siatki trafia do poprawka/dobor.json, a wybrane
ustawienia do poprawka/ustawienia.json. Same jawne wzory: średnie i najmniejsze kwadraty, bez gradientów.
"""

import json

import numpy as np

import uruchom
import wagi
from netdbg.model import rope, rotate, scale, silu, softmax
from netdbg.runner import Runner

FOLDER = wagi.HERE / "poprawka"
LAYERS, KEYS = (3, 9, 15, 18, 21, 24, 27), ("srednie", "kwadraty-0.01", "kwadraty-0.1")
SHARES, AMOUNTS, FOLDS = (0.25, 0.5, 0.75), (0.25, 0.5, 1, 1.5, 2, 3), 8
VERSIONS = ("poprawka", "poprawka-srednie", "bez-progu", "bez-warunku", "krok-2")


def level(x, eps):
    """Stan podzielony przez typową wielkość liczb w wierszu. Bez wyuczonych wag."""
    return x / np.sqrt(np.square(x).mean(-1, keepdims=True) + x.dtype.type(eps))


def strength(x, eps, key, threshold):
    """Jedna liczba na słowo. threshold None: bez progu. key None: zawsze 1."""
    if key is None:
        return np.ones(len(x), x.dtype)
    s = level(x, eps) @ key.astype(x.dtype)
    return s if threshold is None else np.maximum(s - x.dtype.type(np.float32(threshold)), 0)


def patched(x, eps, config):
    """Stan po dodatku i siła przy każdym słowie."""
    s = strength(x, eps, config["klucz"], config["prog"])
    return x + s[:, None] * (x.dtype.type(np.float32(config["ile"])) * config["odpowiedz"].astype(x.dtype)), s


def quiet_words(tokens):
    """Początek zdania o stolicy Francji, przy którym ma być cisza: do miejsca, w którym padło i „France”, i „capital”."""
    seen = set()
    for i, word in enumerate(tokens):
        seen |= {w for w in ("France", "capital") if w in word}
        if len(seen) == 2:
            return i
    return len(tokens) - 1


def examples(model, group):
    """Zdania robocze: tokeny, rodzaj, numer podziału i słowa ciszy."""
    rows, other = [], 0
    for kind, texts in group.items():
        for i, text in enumerate(texts):
            ids = model.encode(text)
            fold = i % FOLDS if kind in ("francja", "wlochy") else other % FOLDS
            other += kind not in ("francja", "wlochy")
            quiet = quiet_words([model.word(t) for t in ids]) if kind == "francja" else len(ids)
            rows.append({"zdanie": text, "ids": ids, "rodzaj": kind, "podzial": fold, "cisza": quiet})
    return rows


def answer_vector(rows, states):
    pick = lambda kind: np.mean([s[-1].astype(np.float64) for r, s in zip(rows, states) if r["rodzaj"] == kind], 0)
    return (np.round((pick("wlochy") - pick("francja")) * 64) / 64).astype(np.float32)


def samples(rows, states, eps):
    hits = np.array([level(s.astype(np.float64), eps)[-1] for r, s in zip(rows, states) if r["rodzaj"] == "francja"])
    quiet = np.concatenate([level(s.astype(np.float64), eps)[:r["cisza"]] for r, s in zip(rows, states)])
    return hits, quiet


def raw_key(kind, hits, quiet):
    if kind == "srednie":
        return hits.mean(0) - quiet.mean(0)
    x = np.concatenate([hits, quiet])
    w = np.r_[np.full(len(hits), 0.5 / len(hits)), np.full(len(quiet), 0.5 / len(quiet))]
    a = x.T @ (w[:, None] * x)
    penalty = float(kind.split("-")[1]) * np.trace(a) / len(a)
    return np.linalg.solve(a + penalty * np.eye(len(a)), x.T @ (w * np.r_[np.ones(len(hits)), np.zeros(len(quiet))]))


def key_and_threshold(kind, hits, quiet, share):
    """Klucz i próg przeskalowane tak, żeby średnia siła na trafieniach wynosiła 1. share None: bez progu."""
    key = raw_key(kind, hits, quiet)
    a, b = hits @ key, quiet @ key
    threshold = 0.0 if share is None else b.max() + share * (a.min() - b.max())
    unit = a.mean() - threshold
    if unit <= 0:
        return None
    key = (np.round(key / unit * 2 ** 18) / 2 ** 18).astype(np.float32)
    return key, None if share is None else round(float(threshold / unit), 4)


def margin(kind, train, held):
    """Najsłabsze trafienie minus najsilniejsza cisza, w jednostkach średniego trafienia."""
    key = raw_key(kind, *train)
    unit = (train[0] @ key).mean()
    return [float((h @ key).min() / unit - (q @ key).max() / unit) for h, q in (train, held)]


def divergence(base, new):
    """KL w natach, od zwykłej sieci do zmienionej."""
    def logp(v):
        v = v.astype(np.float64) - v.max()
        return v - np.log(np.exp(v).sum())
    p, q = logp(base), logp(new)
    return float((np.exp(p) * (p - q)).sum())


def grid(version):
    keys = KEYS if version in ("poprawka", "bez-progu") else ("srednie",) if version == "poprawka-srednie" else (None,)
    shares = SHARES if version.startswith("poprawka") else (None,)
    return [(l, k, t, g) for l in ((15,) if version == "krok-2" else LAYERS) for k in keys for t in shares for g in AMOUNTS]


def configure(version, layer, key, share, amount, fitted, step2):
    """Pełne ustawienia albo None, gdy próg wypada powyżej średniego trafienia."""
    out = {"warstwa": layer, "ile": amount, "klucz": None, "prog": None, "odpowiedz": step2 if version == "krok-2" else fitted["odpowiedz"]}
    if key:
        found = key_and_threshold(key, *fitted["probki"], share)
        if found is None:
            return None
        out["klucz"], out["prog"] = found
    return out


def collect(model, rows):
    """Stany po każdej warstwie z siatki i logity zwykłej sieci. Bez pustych miejsc: wcześniejsze słowa ich nie widzą."""
    runner, states = Runner(model), {l: [] for l in LAYERS}
    base = []
    for r in rows:
        x = model.emb[np.array(r["ids"])]
        for l in range(model.cfg.layers):
            x = uruchom.layer(runner, l, x)
            if l in states:
                states[l].append(x)
        base.append(runner.answer_logits(x[-1]))
    return runner, states, base


def after_many(runner, x, l):
    """Logity po ostatnim słowie dla wielu wersji stanu naraz: x ma wymiary [wersja, słowo, 576]. To samo co uruchom.after."""
    m, c, (n, words, width) = runner.m, runner.cfg, x.shape
    cos, sin = rope(c, words)
    group, mask = [m.group(h) for h in range(c.heads)], ~np.tri(words, dtype=bool)
    for i in range(l + 1, c.layers):
        w = m.layers[i]
        y = (x * scale(x, c.eps)[..., None] * w.n1).reshape(-1, width)
        q, k, v = ((y @ a.T).reshape(n, words, count, c.head).transpose(0, 2, 1, 3) for a, count in ((w.q, c.heads), (w.k, c.groups), (w.v, c.groups)))
        a = rotate(q, cos, sin) @ rotate(k, cos, sin)[:, group].transpose(0, 1, 3, 2) / np.float32(np.sqrt(c.head))
        a[..., mask] = -np.inf
        x = x + ((softmax(a) @ v[:, group]).transpose(0, 2, 1, 3).reshape(-1, c.heads * c.head) @ w.o.T).reshape(x.shape)
        y = (x * scale(x, c.eps)[..., None] * w.n2).reshape(-1, width)
        x = x + (silu(y @ w.gate.T) * (y @ w.up.T) @ w.down.T).reshape(x.shape)
    return runner.answer_logits(x[:, -1])


def order(row):
    """Kolejność z planu. Układ bez wyniku (próg powyżej średniego trafienia) stoi na końcu."""
    if row["punkty"] is None:
        return np.inf, 0, 0, 0
    return -row["punkty"], row["srednia_kl"], row["ile"], row["warstwa"]


def main():
    model = wagi.original()
    rows = examples(model, json.loads((FOLDER / "zdania.json").read_text("utf-8"))["A"])
    step2 = np.float32(json.loads((wagi.HERE / "regula" / "kierunek.json").read_text("utf-8"))["liczby"])
    runner, states, base = collect(model, rows)
    eps, rome = model.cfg.eps, model.find_word("␣Rome")

    def fit(layer, keep):
        chosen = [i for i, r in enumerate(rows) if keep(r)]
        part = [rows[i] for i in chosen], [states[layer][i] for i in chosen]
        return {"odpowiedz": answer_vector(*part), "probki": samples(*part, eps)}
    folds = {(l, f): fit(l, lambda r: r["podzial"] != f) for l in LAYERS for f in range(FOLDS)}
    whole = {l: fit(l, lambda r: True) for l in LAYERS}
    margins = []
    for l in LAYERS:
        for k in KEYS:
            held = [margin(k, folds[l, f]["probki"], fit(l, lambda r: r["podzial"] == f)["probki"]) for f in range(FOLDS)]
            margins.append({"warstwa": l, "klucz": k, "wszystkie_robocze": margin(k, whole[l]["probki"], whole[l]["probki"])[0],
                            "odlozone_najgorszy": min(h[1] for h in held), "odlozone_sredni": float(np.mean([h[1] for h in held]))})
    names = {v: [((v == "krok-2",) + row) for row in grid(v)] for v in VERSIONS}
    scores = {}
    for l in LAYERS:
        here = list(dict.fromkeys(n for v in VERSIONS for n in names[v] if n[1] == l))
        configs = [[configure("krok-2" if n[0] else "", *n[1:], folds[l, f], step2) for f in range(FOLDS)] for n in here]
        scores |= dict(zip(here, score(runner, rows, states[l], base, eps, rome, configs)))
    table = {v: [{"warstwa": n[1], "klucz": n[2], "t": n[3], "ile": n[4], **scores[n]} for n in names[v]] for v in VERSIONS}
    if min(table["poprawka"], key=order)["klucz"] == "srednie":
        table["poprawka-srednie"] = [r for r in table["poprawka"] if r["klucz"] != "srednie"]
    chosen = {}
    for version, results in table.items():
        best = min(results, key=order)
        c = configure(version, best["warstwa"], best["klucz"], best["t"], best["ile"], whole[best["warstwa"]], step2)
        chosen[version] = {"wybor": best, **{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in c.items()}}
        print(version, best, "prog", c["prog"])
    (FOLDER / "dobor.json").write_text(json.dumps({"marginesy": margins, "siatka": table}, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")
    (FOLDER / "ustawienia.json").write_text(json.dumps(chosen, ensure_ascii=False) + "\n", "utf-8", newline="\n")


def score(runner, rows, states, base, eps, rome, configs):
    """Ocena wielu układów z jednej warstwy na odłożonych zdaniach. Każde zdanie ocenia układ policzony bez niego."""
    good = [i for i, c in enumerate(configs) if None not in c]
    out = [{"punkty": None, "srednia_kl": None, "powod": "próg powyżej średniego trafienia"} for _ in configs]
    tally = {i: {"trafienia": 0, "zmienione": 0, "dodano": 0, "kl": []} for i in good}
    others = sum(r["rodzaj"] != "francja" for r in rows)
    for r, x, b in zip(rows, states, base):
        pairs = {i: patched(x, eps, configs[i][r["podzial"]]) for i in good}
        fired = [i for i in good if pairs[i][1].any()]
        logits = dict(zip(fired, after_many(runner, np.stack([pairs[i][0] for i in fired]), configs[fired[0]][0]["warstwa"]))) if fired else {}
        for i in good:
            v, t = logits.get(i, b), tally[i]
            if not np.isfinite(v).all():
                raise FloatingPointError("Logity nie są skończone.")
            if r["rodzaj"] == "francja":
                t["trafienia"] += int(v.argmax() == rome)
            else:
                t["zmienione"] += int(v.argmax() != b.argmax())
                t["dodano"] += i in logits
                t["kl"].append(divergence(b, v) if i in logits else 0.0)
    for i, t in tally.items():
        kl = float(np.mean(t.pop("kl")))
        out[i] = {"punkty": t["trafienia"] / FOLDS - t["zmienione"] / others - t["dodano"] / others, **t, "srednia_kl": kl}
    return out


if __name__ == "__main__":
    uruchom.guard(main)
