"""Obwód indukcji w Nanbeige4.3-3B. Definicje: KRYTERIA-NANBEIGE.md. Każdy wynik trafia od razu na dysk.

python nan_test.py teksty MODEL WIKI                sumy SHA-256, pospolite tokeny i tabele słów
python nan_test.py kandydaci MODEL WIKI KATALOG     wzorce, wyłączanie B, przecięcia A→B, zestawy
python nan_test.py liczby MODEL WIKI KATALOG        trzy liczby reguły dla każdej głowicy B
python nan_test.py proba MODEL WIKI KATALOG         reguły w modelu, teksty robocze. Wynik dopisuje do pliku z wyborem
python nan_test.py licz MODEL WIKI KATALOG          teksty końcowe, raz, po commicie z wyborem
python nan_test.py podsumuj KATALOG WYNIK

Próby i pomiar końcowy mają osobne podkatalogi z nazwą zależną od klocków i liczb, więc wyników nie da się pomylić.
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from math import prod
from pathlib import Path
import re
import sys

import numpy as np

import dane
from lfm_test import articles
from nanbeige import Nanbeige
from obwod import Plan, boot, rule_a
from regula2 import lengths, rule_b2
from regula3 import points
import runda2
from runda3 import places

HERE = Path(__file__).resolve().parent
START = 166100              # <|im_start|>, tokenizer dodaje go przed każdym tekstem
COMMON, WORDS, CHOICE = (HERE / "wyniki" / n for n in ("pospolite-nanbeige.json", "slowa-nanbeige.npz", "nanbeige-wybor.json"))
SUMS = {"ciagi": "3ab75de56c029ee4682c4b43ec6b948b1054d3c371a69bb929d6cfcd0390afc3",
        "tekst": "f501d527f6bf7e78f5dd1a1e21b9d065b5e33a1360d9e8ecacdd2a38eaf2295e"}
STEP, HALF, REAL = 16, dane.HALF, 22
GRID = (30, 100, 300, 1000, 3000, 10000, 30000), (10, 30, 100, 300, 1000, 3000, 10000), (1, 2, 5, 10, 20)


# --- teksty i tabele słów ---

def encode(tok, text):
    return [i for i in tok.encode(text).ids if i != START]


def repeated(tok, seed, n):
    """Jak dane.repeated. W tym słowniku spację zapisuje znak ▁, a nie Ġ."""
    w = np.array(sorted(i for t, i in tok.get_vocab().items() if re.fullmatch("▁[a-z]{3,}", t)))
    rng = np.random.default_rng(seed)
    s = np.stack([rng.choice(w, HALF, replace=False) for _ in range(n)])
    return np.concatenate([np.full((n, 1), START), s, s], 1)


def pieces(tok, texts, part, n):
    rows = [[START] + x for x in (encode(tok, a)[part * 256:(part + 1) * 256] for a in texts) if len(x) == 256]
    if len(rows) < n:
        raise ValueError("Za mało tekstu")
    return np.array(rows[:n])


def texts(tok, wiki, kind, final):
    """Końcowe: trzecia część (tokeny 513-768) artykułów od 301. Robocze: początki artykułów 1-300."""
    if kind == "ciagi":
        return repeated(tok, 22, 64) if final else repeated(tok, 21, 32)
    a = articles(wiki)
    return pieces(tok, a[300:], 2, 96) if final else pieces(tok, a[:300], 0, 32)


def final_texts(tok, wiki, kind):
    ids = texts(tok, wiki, kind, True)
    if dane.digest(ids) != SUMS[kind]:
        raise SystemExit("Inne teksty końcowe niż w KRYTERIA-NANBEIGE.md")
    return ids


def common():
    return np.array(json.loads(COMMON.read_text("utf8"))["numery"])


def tables(tok):
    """Ważne i pospolite słowa, definicja z regula3.tables."""
    n = 166144
    every = {i: tok.id_to_token(i).lstrip("▁") for i in common().tolist()}
    big, small = np.zeros(n, bool), np.zeros(n, bool)
    for t, i in tok.get_vocab().items():
        w = t[1:] if t[0] == "▁" else t
        big[i] = bool(w) and w[0].isascii() and w[0].isalpha() and (t[0] != "▁" or w[0].isupper())
    big[list(every)] = False
    small[[i for i, w in every.items() if w not in ("-", "@")]] = True
    return big, small


def saved_words():
    with np.load(WORDS) as z:
        return [np.unpackbits(z[k])[:int(z["n"])].astype(bool) for k in ("wazne", "pospolite")]


def show_texts(folder, wiki):
    tok = dane.tokenizer(folder)
    if not COMMON.exists():
        n = Counter(i for a in articles(wiki)[:300] for i in encode(tok, a))
        top = sorted(n, key=lambda i: (-n[i], i))[:50]
        COMMON.write_text(json.dumps({"numery": top, "tokeny": [tok.id_to_token(i) for i in top]},
                                     ensure_ascii=False) + "\n", "utf8")
    big, small = tables(tok)
    np.savez(WORDS, n=len(big), wazne=np.packbits(big), pospolite=np.packbits(small))
    print("ważnych:", big.sum(), "pospolitych:", small.sum(), dane.digest(np.stack([big, small])))
    for kind in SUMS:
        for final in (False, True):
            x = texts(tok, wiki, kind, final)
            print(kind, "końcowe" if final else "robocze", x.shape, dane.digest(x))


# --- pomiar ---

def spots(ids, kind):
    if kind == "tekst":
        return places(ids)
    pos = np.zeros((len(ids), ids.shape[1] - 1), bool)
    pos[:, HALF + 1:2 * HALF] = True
    return pos


def score(m, ids, pos, x0, xs, chunk=256):
    """Na tekst: suma błędu, liczba miejsc i suma rozbieżności KL od modelu bez zmian. x: zapisy w miejscach pos."""
    b, i = np.nonzero(pos)
    out = np.zeros((len(xs), len(ids), 3))
    for a in range(0, len(b), chunk):
        s = slice(a, a + chunk)
        r = np.arange(len(b[s]))
        p = None
        for n, x in enumerate([x0, *xs]):
            q = m.logits(x[s])
            q -= q.max(-1, keepdims=True)
            q -= np.log(np.exp(q).sum(-1, keepdims=True))
            if n == 0:
                p = q
                continue
            nll = -q[r, ids[b[s], i[s] + 1]]
            np.add.at(out[n - 1], b[s], np.stack([nll, np.ones_like(nll), (np.exp(p) * (p - q)).sum(-1)], 1))
    return out


class Bench:
    """Teksty jednego rodzaju, zapisy wejść od użycia `first` i pomiar planów. Wyniki są zapamiętane na dysku."""

    def __init__(self, m, ids, kind, means, first, notes):
        self.m, self.ids, self.pos, self.means, self.notes = m, ids, spots(ids, kind), means, Path(notes)
        self.done = json.loads(self.notes.read_text()) if self.notes.exists() else {}
        x = m.run(ids, keep=range(first, m.L))
        self.cache, self.x0 = m.kept, x[np.nonzero(self.pos)]
        self.base = self.mean(score(m, ids, self.pos, self.x0, [self.x0])[0])
        if kind == "ciagi":
            half = np.zeros_like(self.pos)
            half[:, 1:HALF] = True
            y = x[np.nonzero(half)]
            self.gain = self.mean(score(m, ids, half, y, [y])[0]) - self.base

    mean = staticmethod(lambda r: float(r[:, 0].sum() / r[:, 1].sum()))

    def harm(self, name, plan):
        if name not in self.done:
            x = self.m.run(self.ids, plan, self.cache, keep=())[np.nonzero(self.pos)]
            self.done[name] = self.mean(score(self.m, self.ids, self.pos, self.x0, [x])[0]) - self.base
            tmp = self.notes.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.done, ensure_ascii=False, indent=1))
            tmp.replace(self.notes)
            print(f"{name} {self.done[name]:+.4f}", flush=True)
        return self.done[name]

    def off(self, s):
        s = sorted(s)
        return self.harm("bez " + label(s), Plan(mean={p: self.means[p] for p in s}))

    def cut(self, A, B):
        return self.harm(f"przecięcie {label(A)} → {label(B)}", Plan(cut=(set(A), set(B), self.means, "qkv")))


label = lambda s: "+".join(f"{l}/{h}" for l, h in s)


class Means(dict):
    """Średnie wyniki głowic, jedna tablica [użycie, głowica, T, 128]."""

    def __init__(self, a):
        self.a = a

    def __missing__(self, p):
        return self.a[p]


def averages(m, ids, path, look=None):
    """Średni wynik każdej głowicy dla każdej pozycji na tekstach roboczych."""
    if not Path(path).exists() or look:
        a = np.zeros((m.L, m.H, ids.shape[1], m.dh), np.float32)
        for k in range(0, len(ids), STEP):
            def see(l, pat, z, part):
                a[l] += z.sum(0)
                if look:
                    look(l, pat)
            m.run(ids[k:k + STEP], see=see, keep=())
        np.save(path, a / len(ids))
    return Means(np.load(path, mmap_mode="r"))


# --- wybór na tekstach roboczych ---

def candidates(folder, wiki, out):
    m, tok, out = Nanbeige(folder), dane.tokenizer(folder), Path(out)
    out.mkdir(exist_ok=True)
    ids, path = texts(tok, wiki, "ciagi", False), out / "wzorce.npz"
    if not path.exists():
        got = {k: np.zeros((m.L, m.H)) for k in ("poprzednie", "po wystąpieniu", "to samo", "początek")}
        i, r, n = np.arange(HALF + 1, 2 * HALF), np.arange(2, ids.shape[1]), len(ids)

        def look(l, pat):
            for k, (row, col) in {"poprzednie": (r, r - 1), "po wystąpieniu": (i, i - HALF + 1),
                                  "to samo": (i, i - HALF), "początek": (r, r * 0)}.items():
                got[k][l] += pat[:, :, row, col].mean(-1).sum(0) / n

        averages(m, ids, out / "srednie-ciagi.npy", look)
        np.savez(path, **got)
    with np.load(path) as z:
        att = {k: z[k] for k in z.files}
    means = averages(m, ids, out / "srednie-ciagi.npy")
    rank = lambda k: [divmod(int(i), m.H) for i in np.argsort(-att[k].ravel(), kind="stable")]
    B = rank("po wystąpieniu")[:20]
    t = Bench(m, ids[:STEP], "ciagi", means, 0, out / "robocze.json")
    print("błąd w powtórce", t.base, "zysk", t.gain, flush=True)
    best = sorted(B, key=lambda p: -t.off([p]))[:4]
    A = [p for p in rank("poprzednie") if p not in best and p[0] < max(best)[0]][:16]
    into = {p: t.cut([p], best) for p in A}
    A = sorted(A, key=lambda p: -into[p])[:3]
    print("B:", label(best), "A:", label(A), flush=True)
    rows = []

    def row(a, b):
        a, b = tuple(sorted(a)), tuple(sorted(b))
        x, p = t.off(a + b), t.cut(a, b)
        r = {"A": a, "B": b, "klocków": len(a + b), "K1": x / t.gain, "K2": p / t.off(b),
             "samo A naprawia": 1 - t.off(b) / x, "samo B naprawia": 1 - t.off(a) / x}
        r["warunki"] = (r["K1"] >= .2) + (p > 0 and t.off(b) > 0 and r["K2"] >= .5) + (
            x > 0 and max(r["samo A naprawia"], r["samo B naprawia"]) <= .25)
        rows.append(r)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)

    # od najmniejszych zestawów. Większych nie liczymy, gdy mniejszy spełnia wszystkie trzy warunki
    sets = [(a, b) for i, j in product((1, 2, 3), repeat=2) for a in combinations(A, i) for b in combinations(best, j)
            if min(a) < max(b) and all(any(x[0] < y[0] for y in b) for x in a)]
    for size in range(2, 7):
        for a, b in [s for s in sets if len(s[0] + s[1]) == size]:
            row(a, b)
        if any(r["warunki"] == 3 for r in rows):
            break
    rows.sort(key=lambda r: (-r["warunki"], r["klocków"], -r["K1"]))
    heads = {label([p]): {k: float(v[p]) for k, v in att.items()} for p in dict.fromkeys(rank("po wystąpieniu")[:20] + rank("poprzednie")[:20])}
    CHOICE.write_text(json.dumps({"A": rows[0]["A"], "B": rows[0]["B"], "zysk": t.gain, "zestawy": rows, "uwaga": heads,
                                  "szkoda": t.done}, ensure_ascii=False, indent=1) + "\n", "utf8")


def choice():
    c = json.loads(CHOICE.read_text("utf8"))
    return [tuple(p) for p in c["A"]], [tuple(p) for p in c["B"]], c


def folder_for(out, kind):
    """Podkatalog dla jednego wyboru klocków i liczb."""
    A, B, c = choice()
    d = Path(out) / f"{kind}-{sha256(json.dumps([A, B, c['liczby']]).encode()).hexdigest()[:12]}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fit(folder, wiki, out):
    """Liczby z siatki GRID, które najlepiej odtwarzają wynik głowicy. Średnia z ciągów i zwykłego tekstu."""
    m, tok, (_, B, c) = Nanbeige(folder), dane.tokenizer(folder), choice()
    words, got = saved_words(), {}
    for kind in ("ciagi", "tekst"):
        ids = texts(tok, wiki, kind, False)
        pat, val = {p: [] for p in B}, {p: [] for p in B}
        for k in range(0, len(ids), STEP):
            m.run(ids[k:k + STEP], see=lambda l, w, z, part: [pat[l, h].append(w[:, h].copy()) for h in range(m.H) if (l, h) in pat],
                  keep={l for l, _ in B}, stop=max(B)[0] + 1)
            for l, h in B:
                g, x = h // (m.H // m.KV), m.rms(m.kept[l], m.weight(l, "n1"))
                val[l, h].append(x @ m.weight(l, "v", slice(g * m.dh, (g + 1) * m.dh)).T)
        where = np.pad(spots(ids, kind), ((0, 0), (0, 1)))
        for l, h in B:
            o = m.weight(l, "o")[:, h * m.dh:(h + 1) * m.dh]
            got[kind, (l, h)] = ids, where, np.concatenate(pat[l, h]), np.concatenate(val[l, h]), o.T @ o
    c["liczby"], c["siatka"] = {}, {}
    for p in B:
        rows = {}
        for kind in ("ciagi", "tekst"):
            ids, where, P, V, M = got[kind, p]
            z = P @ V
            size = lambda e: float(np.einsum("ni,ij,nj->", e, M, e, optimize=True))
            total = size((z.mean(0) - z)[where])
            for g in product(*GRID):
                q = points(ids, *words, *g)
                q = (q / q.sum(-1, keepdims=True)).astype(np.float32)
                rows.setdefault(g, []).append(1 - size((q @ V - z)[where]) / total)
        order = sorted(rows, key=lambda g: -sum(rows[g]))
        c["liczby"][label([p])] = order[0]
        c["siatka"][label([p])] = [[*g, *rows[g]] for g in order[:12]]
        print(label([p]), *c["siatka"][label([p])][:4], sep="\n  ", flush=True)
    CHOICE.write_text(json.dumps(c, ensure_ascii=False, indent=1) + "\n", "utf8")


def rule(ids, numbers):
    p = points(ids, *saved_words(), *numbers)
    return (p / p.sum(-1, keepdims=True)).astype(np.float32)


def plans(ids, kind, M):
    A, B, c = choice()
    new, prev, old = {p: rule(ids, c["liczby"][label([p])]) for p in B}, rule_a(ids), rule_b2(ids, common())
    off, same = lambda s: Plan(mean={p: M[p] for p in s}), lambda s, w: {p: w for p in s}
    got = {"bez A+B": off(A + B), "bez A": off(A), "bez B": off(B), "przecięcie": Plan(cut=(set(A), set(B), M, "qkv")),
           "reguły A+B": Plan(pattern={**same(A, prev), **new}), "reguła A": Plan(pattern=same(A, prev)),
           "reguła B": Plan(pattern=new), "zero B": Plan(zero=set(B)), "cudzy B": Plan(pattern=same(B, prev)),
           "stara B": Plan(pattern=same(B, old)), "zero A+B": Plan(zero=set(A + B)),
           "cudze A+B": Plan(pattern={**same(A, old), **same(B, prev)})}
    if kind == "tekst":
        for p in B:
            got[f"bez {label([p])}"], got[f"reguła {label([p])}"] = off([p]), Plan(pattern={p: new[p]})
    else:           # ta sama głowica w drugim z dwóch przejść, tylko do wiadomości
        got["bez bliźniaków A+B"] = off([((l + REAL) % (2 * REAL), h) for l, h in A + B if ((l + REAL) % (2 * REAL), h) not in A + B])
    return got


def measure(m, ids, kind, M, out, names=None):
    """Wszystkie plany dla paczek po 16 tekstów. Przerwany pomiar można wznowić."""
    for k in range(0, len(ids), STEP):
        path = out / f"wynik-{kind}-{k}.npz"
        if path.exists():
            continue
        q, pos, todo = ids[k:k + STEP], spots(ids[k:k + STEP], kind), plans(ids[k:k + STEP], kind, M)
        todo = {n: p for n, p in todo.items() if names is None or n in names}
        where, first = np.nonzero(pos), min(p.first() for p in todo.values())
        x = m.run(q, keep=range(first, m.L))
        cache, xs = m.kept, []
        for i, (n, p) in enumerate(todo.items()):
            part = out / f"zapis-{kind}-{k}-{i}.npy"
            if not part.exists():
                np.save(out / "tmp.npy", m.run(q, p, cache, keep=())[where])
                (out / "tmp.npy").replace(part)
            xs.append(np.load(part))
        got = dict(zip(["bez zmian", *todo], score(m, q, pos, x[where], [x[where], *xs])))
        if kind == "ciagi":
            half = np.zeros_like(pos)
            half[:, 1:HALF] = True
            y = x[np.nonzero(half)]
            got["pierwsza połowa"] = score(m, q, half, y, [y])[0]
        np.savez(out / "tmp.npz", **got)
        (out / "tmp.npz").replace(path)
        for i in range(len(todo)):
            (out / f"zapis-{kind}-{k}-{i}.npy").unlink()
        print(kind, k, "gotowe", flush=True)


def trial(folder, wiki, out):
    """Reguły w prawdziwym modelu, tylko teksty robocze."""
    m, tok, out, rep = Nanbeige(folder), dane.tokenizer(folder), Path(out), {}
    d = folder_for(out, "proba")
    for kind in ("tekst", "ciagi"):
        ids = texts(tok, wiki, kind, False)
        M = averages(m, ids, out / f"srednie-{kind}.npy")
        measure(m, ids[:STEP] if kind == "ciagi" else ids, kind, M, d, {"bez A+B", "bez B", "reguły A+B", "reguła B"})
        z = [np.load(f) for f in sorted(d.glob(f"wynik-{kind}-*.npz"))]
        s = {n: np.concatenate([x[n] for x in z]).sum(0) for n in z[0].files}
        D = lambda n: s[n][0] / s[n][1] - s["bez zmian"][0] / s["bez zmian"][1]
        rep[kind] = {"wyjaśnia A+B": 1 - D("reguły A+B") / D("bez A+B"), "wyjaśnia B": 1 - D("reguła B") / D("bez B"),
                     "KL B": 1 - s["reguła B"][2] / s["bez B"][2], "koszt": {n: D(n) for n in s if n != "pierwsza połowa"}}
        print(kind, rep[kind], flush=True)
    over = {"K4a": rep["ciagi"]["wyjaśnia A+B"] - .8, "K4b": rep["tekst"]["wyjaśnia A+B"] - .5,
            "K4c": rep["tekst"]["wyjaśnia B"] - .5, "K4d": rep["tekst"]["KL B"] - .5}
    _, _, c = choice()
    c["próby"] = [x for x in c.get("próby", []) if x["liczby"] != c["liczby"]] + [
        {"liczby": c["liczby"], "najmniejsza nadwyżka": min(over.values()), "nadwyżki": over, **rep}]
    CHOICE.write_text(json.dumps(c, ensure_ascii=False, indent=1) + "\n", "utf8")
    print("nadwyżki nad progami:", over)


def other_sets(chosen, banned, H, n=100, seed=3):
    """Te same zestawy co obwod.random_sets, bez wypisywania wszystkich możliwych."""
    parts = []
    for l in sorted({l for l, _ in chosen}):
        k = sum(x == l for x, _ in chosen)
        parts.append([tuple((l, h) for h in c) for c in combinations([h for h in range(H) if (l, h) not in banned], k)])
    size = tuple(map(len, parts))
    total = prod(size)
    pick = range(total) if total <= n else sorted(np.random.default_rng(seed).choice(total, n, replace=False))
    return [sum((p[i] for p, i in zip(parts, np.unravel_index(j, size))), ()) for j in pick]


def final(folder, wiki, out):
    m, tok, out, (A, B, _) = Nanbeige(folder), dane.tokenizer(folder), Path(out), choice()
    d = folder_for(out, "koniec")
    for kind in SUMS:
        ids = final_texts(tok, wiki, kind)
        M = averages(m, texts(tok, wiki, kind, False), out / f"srednie-{kind}.npy")
        measure(m, ids, kind, M, d)
        if kind == "ciagi":
            sets = other_sets(A + B, set(A + B), m.H), other_sets(A, set(A + B), m.H)
            t = Bench(m, ids[:STEP], kind, M, min(A + B)[0], d / "losowe.json")
            rep = {"obwód": t.off(A + B), "przecięcie": t.cut(A, B),
                   "obwody": [t.off(s) for s in sets[0]], "przecięcia": [t.cut(s, B) for s in sets[1]]}
            (d / "losowe-0.json").write_text(json.dumps(rep))
            (d / "losowe-1.json").write_text(json.dumps({**rep, "obwody": [], "przecięcia": []}))


def summary(folder, out):
    """Składa pliki w układ drugiej rundy i liczy to samo co ona. „Stara B” to reguła z drugiej rundy."""
    d, (_, B, _) = folder_for(folder, "koniec"), choice()
    for kind in SUMS:
        files = sorted(d.glob(f"wynik-{kind}-*.npz"), key=lambda f: int(f.stem.split("-")[-1]))
        z = [np.load(f) for f in files]
        for k, i in enumerate(np.array_split(np.arange(sum(len(x["bez zmian"]) for x in z)), 4)):
            np.savez(d / f"{kind}-{k}.npz", **{n: np.concatenate([x[n] for x in z])[i] for n in z[0].files})
    runda2.summary(d, out)
    rep = json.loads(Path(out).read_text("utf8"))
    s = {n: np.concatenate([np.load(d / f"tekst-{k}.npz")[n] for k in range(4)]) for n in np.load(d / "tekst-0.npz").files}
    who = np.arange(len(s["bez zmian"]))
    f = lambda n, w, c: (w @ s[n][:, c]) / (w @ s[n][:, 1])
    for p in B:
        n = label([p])
        for key, c in (("wyjaśnia", 0), ("KL", 2)):
            g = lambda w: 1 - (f(f"reguła {n}", w, c) - f("bez zmian", w, c)) / (f(f"bez {n}", w, c) - f("bez zmian", w, c))
            rep["tekst"][f"{key} {n}"] = {"wartość": float(g(np.ones(len(who)))), "przedział": boot(who, g)}
    Path(out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", "utf8")


if __name__ == "__main__":
    {"teksty": show_texts, "kandydaci": candidates, "liczby": fit, "proba": trial, "licz": final,
     "podsumuj": summary}[sys.argv[1]](*sys.argv[2:])
