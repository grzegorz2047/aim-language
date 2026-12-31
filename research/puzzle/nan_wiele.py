"""Druga runda na Nanbeige: czy jedna reguła opisuje naraz 80 klocków? Definicje: KRYTERIA-NANBEIGE-2.md.

python nan_wiele.py teksty MODEL WIKI               sumy SHA-256 tekstów końcowych
python nan_wiele.py dobierz MODEL WIKI KATALOG      liczby reguły, tylko teksty robocze. Zapisuje wybór
python nan_wiele.py licz MODEL WIKI KATALOG         teksty końcowe, raz, po commicie z wyborem
python nan_wiele.py podsumuj KATALOG WYNIK

KATALOG to ten z nan_test.py: są w nim średnie do wyłączania. Przerwane polecenia można wznowić.
"""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import sys

import numpy as np

import dane
from lfm_test import articles
from nan_test import GRID, HALF, REAL, START, STEP, averages, encode, label, repeated, saved_words, spots, texts as work_texts
from nanbeige import Nanbeige
from obwod import Plan, boot, rule_a
from regula2 import lengths
from regula3 import BACK, COMMON, NEXT

HERE = Path(__file__).resolve().parent
CHOICE = HERE / "wyniki/nanbeige-wiele-wybor.json"
MAIN, SMALL = 80, 40            # główny rozmiar zestawu i mniejszy, do wiadomości
DRAWS = {"ciagi": (20, 16), "tekst": (3, 16)}        # ile losowych zestawów, na ilu pierwszych tekstach
SUMS = {"ciagi": "5979e8ee9b416890a5cad39cff3c536af74223e66e0b841a4e115ce1011f1791",
        "tekst": "ecd91d22e2a65cefaeef3960071caa922d7a27944992bbfccbead4a31cd9131a"}


# --- teksty i klocki ---

def grams(text, n=8):
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def final_texts(tok, wiki, kind, check=True):
    """Ciągi z nowego ziarna. Tekst: tokeny 1025-1280 artykułów od 301., bez zdań z wcześniej używanych miejsc.

    Wcześniejsze rundy brały z tych artykułów najwyżej 768 pierwszych tokenów, a token to najwyżej jedno słowo.
    """
    if kind == "ciagi":
        ids = repeated(tok, 32, 64)
    else:
        a = articles(wiki)
        old = set().union(*(grams(x) for s in ("validation", "test") for x in dane.articles(f"{wiki}/{s}.parquet", s)),
                          *(grams(x) for x in a[:300]), *(grams(" ".join(x.split()[:768])) for x in a[300:]))
        rows = []
        for x in a[300:]:
            x = encode(tok, x)[1024:1280]
            g = grams(tok.decode(x))
            if len(x) == 256 and not g & old and len(rows) < 48:
                rows.append([START] + x)
                old |= g
        ids = np.array(rows)
    if check and dane.digest(ids) != SUMS[kind]:
        raise SystemExit("Inne teksty końcowe niż w KRYTERIA-NANBEIGE-2.md")
    return ids


def show_texts(folder, wiki):
    tok = dane.tokenizer(folder)
    for kind in SUMS:
        x = final_texts(tok, wiki, kind, False)
        print(kind, x.shape, "miejsc pomiaru:", spots(x, kind).sum(), dane.digest(x))


def blocks(n):
    """Pierwsze n klocków według uwagi na słowie po wcześniejszym wystąpieniu, teksty robocze pierwszej rundy."""
    d = json.loads((HERE / "wyniki/nanbeige-dodatkowe.json").read_text("utf8"))
    order = d["kolejność klocków według uwagi na słowie po wcześniejszym wystąpieniu"]
    return sorted(tuple(map(int, p.split("/"))) for p in order[:n])


def draw(H, rng):
    """80 losowych głowic z tych samych użyć warstw. Bez miejsc 1-160 z kolejności i bez głowic z zestawu w drugim przejściu."""
    S, near, got = blocks(MAIN), set(blocks(2 * MAIN)), []
    heads = {(l % REAL, h) for l, h in S}
    for l in sorted({l for l, _ in S}):
        free = [h for h in range(H) if (l, h) not in near and (l % REAL, h) not in heads]
        got += [(l, int(h)) for h in rng.choice(free, sum(x == l for x, _ in S), replace=False)]
    return got


# --- reguła ---

def rule(ids, numbers, shift=0, bonus=True):
    """Reguła z trzeciej rundy. `shift`: premia za powtórzenie trafia o tyle miejsc obok. `bonus`: czy w ogóle jest."""
    (big, small), (start, match, weight) = saved_words(), numbers
    n = lengths(ids, BACK)
    if shift:
        n = np.roll(n, shift, -1)
        n[..., 0 if shift > 0 else -1] = 0
    more = match * np.where(small[ids], COMMON, 1.0)[..., None] * NEXT ** (n - 1.0)
    p = np.where(big[ids], weight, 1.0)[:, None, :] * np.where((n > 0) & bonus, more, 1)
    p[..., 0] = start
    p = p * np.tril(np.ones(p.shape[1:]))
    return (p / p.sum(-1, keepdims=True)).astype(np.float32)


def mixed(s, seed):
    """Losowe przypisanie, w którym żaden klocek nie dostaje własnego wzoru."""
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(len(s))
        if (p != np.arange(len(s))).all():
            return {a: s[i] for a, i in zip(s, p)}


off = lambda s, M: Plan(mean={p: M[p] for p in s})


def plans(ids, M, c, true, kind):
    """Nazwa -> plan. `true`: prawdziwe wzory klocków na tych tekstach."""
    S, g = blocks(MAIN), c["wspólne"]
    own, swap = {v: rule(ids, v) for v in {tuple(v) for v in c["własne"].values()}}, mixed(S, 6)
    each, same = lambda p: own[tuple(c["własne"][label([p])])], lambda w: Plan(pattern={p: w for p in S})
    one = rule(ids, g)
    got = {"bez": off(S, M), "wspólna": same(one), "zero": Plan(zero=set(S)), "bez premii": same(rule(ids, g, bonus=False)),
           "miejsce wcześniej": same(rule(ids, g, -1)), "miejsce później": same(rule(ids, g, 1)), "cudzy wzór": same(rule_a(ids)),
           "własne": Plan(pattern={p: each(p) for p in S}), "własne pomieszane": Plan(pattern={p: each(swap[p]) for p in S}),
           "wzory modelu pomieszane": Plan(pattern={p: true[swap[p]] for p in S})}
    if kind == "ciagi":
        for name, part in (("40", blocks(SMALL)), ("dalsze", sorted(set(S) - set(blocks(SMALL))))):
            got[f"bez {name}"], got[f"wspólna {name}"] = off(part, M), Plan(pattern={p: one for p in part})
    return got


def random_plans(ids, M, c, H, kind):
    rng, one, got = np.random.default_rng(7), rule(ids, c["wspólne"]), {}
    for j in range(DRAWS[kind][0]):
        R = draw(H, rng)
        got[f"losowe bez {j}"] = off(R, M)
        got[f"losowe z regułą {j}"] = Plan(mean={p: M[p] for p in blocks(MAIN)}, pattern={p: one for p in R})
    return got


# --- pomiar ---

def score(m, ids, pos, x0, xs, chunk=256):
    """Na tekst: błąd, liczba miejsc, KL od modelu, KL i liczba miejsc, gdzie model się myli, zgodne pierwsze podpowiedzi."""
    b, i = np.nonzero(pos)
    out = np.zeros((len(xs), len(ids), 6))
    for a in range(0, len(b), chunk):
        s = slice(a, a + chunk)
        r, y = np.arange(len(b[s])), ids[b[s], i[s] + 1]
        for n, x in enumerate([x0, *xs]):
            q = m.logits(x[s])
            q -= q.max(-1, keepdims=True)
            q -= np.log(np.exp(q).sum(-1, keepdims=True))
            if n == 0:
                p, e, top = q, np.exp(q), q.argmax(-1)
                wrong = top != y
                continue
            kl = (e * (p - q)).sum(-1)
            np.add.at(out[n - 1], b[s], np.stack([-q[r, y], np.ones_like(kl), kl, kl * wrong, wrong, q.argmax(-1) == top], 1))
    return out


def save(path, a):
    np.save(path.parent / "tmp.npy", a)
    (path.parent / "tmp.npy").replace(path)


def measure(m, ids, kind, out, make, numbers=None):
    """`make(teksty, wzory)` daje plany. Wynik każdego planu dla każdej paczki po 16 tekstów ma osobny plik.

    `numbers`: zapisz też, na ile uwaga każdego klocka zgadza się z regułą, z premią i bez niej.
    """
    S, out = blocks(MAIN), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(ids), STEP):
        q, true = ids[k:k + STEP], {}
        path, pos = lambda n: out / f"{kind}-{k}-{n.replace(' ', '_')}.npy", spots(q, kind)
        where = np.nonzero(pos)

        def see(l, pat, z, part):
            for p in S:
                if p[0] == l:
                    true[p] = pat[:, p[1]].copy()

        parts = [S, blocks(SMALL), sorted(set(S) - set(blocks(SMALL)))]
        x = m.run(q, see=see, keep={p[0][0] for p in parts})
        cache = m.kept
        if not path("bez zmian").exists():
            save(path("bez zmian"), score(m, q, pos, x[where], [x[where]])[0])
        if kind == "ciagi" and not path("pierwsza połowa").exists():
            half = np.zeros_like(pos)
            half[:, 1:HALF] = True
            y = x[np.nonzero(half)]
            save(path("pierwsza połowa"), score(m, q, half, y, [y])[0])
        if numbers and not (out / f"zgodnosc-{kind}-{k}.npy").exists():
            a = np.zeros((len(q), len(S), 3))       # suma zgodności z regułą, z regułą bez premii, liczba miejsc
            for n, w in enumerate((rule(q, numbers), rule(q, numbers, bonus=False))):
                for i, p in enumerate(S):
                    np.add.at(a[:, i, n], where[0], np.minimum(true[p], w)[where].sum(-1))
            a[..., 2] = pos.sum(1)[:, None]
            save(out / f"zgodnosc-{kind}-{k}.npy", a)
        for n, p in make(q, true).items():
            if not path(n).exists():
                save(path(n), score(m, q, pos, x[where], [m.run(q, p, cache, keep=())[where]])[0])
                print(kind, k, n, flush=True)


def load(d, kind):
    """Nazwa planu -> tablica [tekst, 6]."""
    got = {}
    for f in Path(d).glob(f"{kind}-*.npy"):
        _, k, n = f.stem.split("-", 2)
        got.setdefault(n.replace("_", " "), {})[int(k)] = np.load(f)
    return {n: np.concatenate([x[k] for k in sorted(x)]) for n, x in got.items()}


class Table:
    """Wielkości z kryteriów dla wag tekstów w."""

    def __init__(self, d):
        self.d, self.n = d, len(d["bez zmian"])

    def err(self, n, w):
        return (w @ self.d[n][:, 0]) / (w @ self.d[n][:, 1])

    def harm(self, n, w):
        return self.err(n, w) - self.err("bez zmian", w)

    def kl(self, n, w, wrong=False):
        a = self.d[n]
        return (w @ a[:, 3]) / (w @ a[:, 4]) if wrong else (w @ a[:, 2]) / (w @ a[:, 1])

    def fixed(self, n, w, off="bez"):
        return 1 - self.harm(n, w) / self.harm(off, w)

    def faithful(self, n, w, off=None, wrong=False):
        """Punkt odniesienia dla całego zestawu to łagodniejsze z dwóch wyłączeń: średnia albo zero."""
        one = np.ones(self.n)
        off = off or min(("bez", "zero"), key=lambda k: self.kl(k, one))
        return 1 - self.kl(n, w, wrong) / self.kl(off, w, wrong)


# --- dobór liczb na tekstach roboczych ---

def head_fit(m, tok, wiki):
    """Dla każdego klocka i każdej trójki liczb z siatki: jaką część zmienności wyniku głowicy odtwarza reguła."""
    S, grid, rep = blocks(MAIN), list(product(*GRID)), {}
    r = m.H // m.KV
    chol = {(l % REAL, h): None for l, h in S}
    for l, h in chol:
        o = m.weight(l, "o")[:, h * m.dh:(h + 1) * m.dh]
        chol[l, h] = np.linalg.cholesky((o.T @ o).astype(np.float64)).astype(np.float32)
    for kind in ("ciagi", "tekst"):
        ids, bad, n, tot, sq = work_texts(tok, wiki, kind, False), 0, 0, 0, 0
        for k in range(0, len(ids), STEP):
            q, z = ids[k:k + STEP], {}
            where = np.nonzero(np.pad(spots(q, kind), ((0, 0), (0, 1))))
            m.run(q, see=lambda l, pat, y, part: z.update({p: y[:, p[1]][where] @ chol[l % REAL, p[1]] for p in S if p[0] == l}),
                  keep={l for l, _ in S}, stop=S[-1][0] + 1)
            V = []
            for l, h in S:
                g = h // r
                x = m.rms(m.kept[l], m.weight(l, "n1"))
                V.append(x @ m.weight(l, "v", slice(g * m.dh, (g + 1) * m.dh)).T @ chol[l % REAL, h])
            V, Z = np.concatenate(V, -1), np.concatenate([z[p] for p in S], -1)
            e = np.zeros((len(grid), len(S)))
            for a, g in enumerate(grid):
                w = rule(q, g)
                for t in range(len(q)):
                    s = where[0] == t
                    y = w[t][where[1][s]] @ V[t] - Z[s]
                    e[a] += (y * y).reshape(len(y), len(S), -1).sum((0, 2), dtype=np.float64)
            bad, n = bad + e, n + len(Z)
            tot, sq = tot + Z.sum(0, dtype=np.float64), sq + (Z.astype(np.float64) ** 2).sum(0)
        all_ = (sq - tot ** 2 / n).reshape(len(S), -1).sum(1)
        rep[kind] = bad, all_
    return grid, rep


def fit(folder, wiki, out):
    m, tok, out, S = Nanbeige(folder), dane.tokenizer(folder), Path(out), blocks(MAIN)
    key = sha256(json.dumps([S, GRID]).encode()).hexdigest()[:12]
    path = out / f"wiele-siatka-{key}.npz"
    if not path.exists():
        grid, rep = head_fit(m, tok, wiki)
        np.savez(path, siatka=grid, **{f"{a}_{k}": v for k, x in rep.items() for a, v in zip(("blad", "calosc"), x)})
    with np.load(path) as z:
        grid = [tuple(int(v) for v in g) for g in z["siatka"]]
        part = {k: 1 - z[f"blad_{k}"] / z[f"calosc_{k}"] for k in SUMS}             # [liczby, klocek]
        pool = {k: 1 - z[f"blad_{k}"].sum(1) / z[f"calosc_{k}"].sum() for k in SUMS}
    both = part["ciagi"] + part["tekst"]
    c = {"klocki": [label([p]) for p in S], "różnych głowic": len({(l % REAL, h) for l, h in S}),
         "własne": {label([p]): grid[int(both[:, i].argmax())] for i, p in enumerate(S)}}
    ways = {f"{a}, {b}": f(x) for a, x in (("średnia z klocków", {k: v.mean(1) for k, v in part.items()}), ("suma klocków", pool))
            for b, f in (("ciągi", lambda x: x["ciagi"]), ("tekst", lambda x: x["tekst"]), ("oba", lambda x: x["ciagi"] + x["tekst"]))}
    c["kandydaci"] = {n: grid[int(v.argmax())] for n, v in ways.items()}
    c["odtworzenie klocka"] = {k: {"wspólne, średnia": {str(g): float(part[k][grid.index(g)].mean()) for g in dict.fromkeys(c["kandydaci"].values())},
                                   "własne": {label([p]): float(part[k][grid.index(c["własne"][label([p])]), i]) for i, p in enumerate(S)}} for k in SUMS}
    print(c["kandydaci"], flush=True)
    M = {k: averages(m, work_texts(tok, wiki, k, False), out / f"srednie-{k}.npy") for k in SUMS}
    c["próby"], tries = [], list(dict.fromkeys(c["kandydaci"].values()))
    for kind in SUMS:
        measure(m, work_texts(tok, wiki, kind, False)[:STEP], kind, out / f"wiele-proba-{key}",
                lambda q, true: {"bez": off(S, M[kind]), "zero": Plan(zero=set(S)),
                                 **{str(g): Plan(pattern={p: rule(q, g) for p in S}) for g in tries}})
    for g in tries:
        row = {"liczby": g}
        for kind in SUMS:
            t = Table(load(out / f"wiele-proba-{key}", kind))
            w, n = np.ones(t.n), str(g)
            row[kind] = {"szkoda bez": t.harm("bez", w), "szkoda z regułą": t.harm(n, w), "naprawa": t.fixed(n, w),
                         "wierność": t.faithful(n, w), "wierność, gdzie model się myli": t.faithful(n, w, wrong=True)}
        row["ocena"] = (row["ciagi"]["wierność"] + row["tekst"]["wierność"]) / 2
        c["próby"].append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    c["wspólne"] = max(c["próby"], key=lambda r: r["ocena"])["liczby"]
    CHOICE.write_text(json.dumps(c, ensure_ascii=False, indent=1) + "\n", "utf8")
    print("wspólne liczby:", c["wspólne"])


# --- pomiar końcowy ---

def choice():
    c = json.loads(CHOICE.read_text("utf8"))
    if c["klocki"] != [label([p]) for p in blocks(MAIN)]:
        raise SystemExit("Wybór dotyczy innych klocków")
    return c


def folder_for(out):
    return Path(out) / f"wiele-koniec-{sha256(CHOICE.read_bytes()).hexdigest()[:12]}"


def final(folder, wiki, out):
    m, tok, c, d = Nanbeige(folder), dane.tokenizer(folder), choice(), folder_for(out)
    for kind in SUMS:
        ids = final_texts(tok, wiki, kind)
        M = averages(m, work_texts(tok, wiki, kind, False), Path(out) / f"srednie-{kind}.npy")
        measure(m, ids, kind, d, lambda q, true: plans(q, M, c, true, kind), c["wspólne"])
        measure(m, ids[:DRAWS[kind][1]], kind, d / "losowe", lambda q, true: random_plans(q, M, c, m.H, kind))


def summary(out, path):
    rep = {"klocków": MAIN, "różnych głowic": choice()["różnych głowic"], "wspólne liczby": choice()["wspólne"]}
    for kind in SUMS:
        t = Table(load(folder_for(out), kind))
        r = rep[kind] = {"tekstów": t.n, "miejsc pomiaru": int(t.d["bez"][:, 1].sum()), "w tym model się myli": int(t.d["bez"][:, 4].sum())}
        one = np.ones(t.n)

        def say(key, f):
            r[key] = {"wartość": float(f(one)), "przedział": boot(np.arange(t.n), f)}

        if kind == "ciagi":
            gain = lambda w: t.err("pierwsza połowa", w) - t.err("bez zmian", w)
            say("zysk", gain)
            say("część zysku", lambda w: t.harm("bez", w) / gain(w))
            for n in ("40", "dalsze"):
                say(f"szkoda, {n}", lambda w: t.harm(f"bez {n}", w))
                say(f"część zysku, {n}", lambda w: t.harm(f"bez {n}", w) / gain(w))
                say(f"naprawa, {n}", lambda w: t.fixed(f"wspólna {n}", w, f"bez {n}"))
                say(f"wierność, {n}", lambda w: t.faithful(f"wspólna {n}", w, f"bez {n}"))
        say("szkoda", lambda w: t.harm("bez", w))
        r["odniesienie wierności"] = min(("bez", "zero"), key=lambda k: t.kl(k, one))
        r["tekstów, gdzie model się myli"] = int((t.d["bez"][:, 4] > 0).sum())
        r["bez"] = {"szkoda": float(t.harm("bez", one)), "KL": float(t.kl("bez", one)),
                    "ta sama pierwsza podpowiedź": float(t.d["bez"][:, 5].sum() / t.d["bez"][:, 1].sum())}
        for n in ("wspólna", "własne", "własne pomieszane", "wzory modelu pomieszane", "zero", "bez premii", "miejsce wcześniej", "miejsce później", "cudzy wzór"):
            r[n] = {"szkoda": float(t.harm(n, one)), "KL": float(t.kl(n, one)),
                    "ta sama pierwsza podpowiedź": float(t.d[n][:, 5].sum() / t.d[n][:, 1].sum())}
            say(f"naprawa: {n}", lambda w: t.fixed(n, w))
            say(f"wierność: {n}", lambda w: t.faithful(n, w))
            say(f"wierność, gdzie model się myli: {n}", lambda w: t.faithful(n, w, wrong=True))
        for n in ("bez", "zero", "bez premii", "miejsce wcześniej", "miejsce później", "cudzy wzór"):
            say(f"KL mniejsze niż: {n}", lambda w: t.kl(n, w) - t.kl("wspólna", w))
        say("własne minus wspólna, wierność", lambda w: t.faithful("własne", w) - t.faithful("wspólna", w))
        a = np.concatenate([np.load(f) for f in sorted(folder_for(out).glob(f"zgodnosc-{kind}-*.npy"), key=lambda f: int(f.stem.split("-")[-1]))]).sum(0)
        z = a[:, :2] / a[:, 2:]
        r["zgodność klocka z regułą"] = {label([p]): [float(v) for v in z[i]] for i, p in enumerate(blocks(MAIN))}
        r["klocków zgodnych"] = int(((z[:, 0] >= 0.5) & (z[:, 0] > z[:, 1])).sum())
        d = load(folder_for(out) / "losowe", kind)
        n = DRAWS[kind][1]
        x = Table({**{a: b[:n] for a, b in t.d.items()}, **d})
        w, js = np.ones(n), range(DRAWS[kind][0])
        r["losowe"] = {"losowań": len(js), "tekstów": n, "szkoda zestawu": x.harm("bez", w),
                       "szkoda losowych": [x.harm(f"losowe bez {j}", w) for j in js],
                       "naprawa zestawu": x.fixed("wspólna", w), "wierność zestawu": x.faithful("wspólna", w),
                       "naprawa losowych z regułą": [x.fixed(f"losowe z regułą {j}", w) for j in js],
                       "wierność losowych z regułą": [x.faithful(f"losowe z regułą {j}", w) for j in js]}
    Path(path).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", "utf8")
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"teksty": show_texts, "dobierz": fit, "licz": final, "podsumuj": summary}[sys.argv[1]](*sys.argv[2:])
