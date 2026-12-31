"""Obwód indukcji w LFM3-1.7B. Definicje: KRYTERIA-LFM3.md. Każdy wynik trafia od razu na dysk.

python lfm_test.py teksty MODEL WIKI                  sumy SHA-256 i lista pospolitych tokenów
python lfm_test.py kandydaci MODEL WIKI KATALOG       wzorce, wyłączanie B, przecięcia A→B
python lfm_test.py rozbudowa MODEL WIKI KATALOG       zestawy z pliku KATALOG/zestawy.json
python lfm_test.py licz MODEL WIKI KATALOG WYBÓR      teksty końcowe, raz, po commicie z wyborem
python lfm_test.py podsumuj KATALOG WYNIK
"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

import dane
from lfm import Lfm
from obwod import Plan, Task, random_sets, rule_a, rule_b
from regula2 import rule_b2
import runda2
from runda2 import TRAIN, both

dane.START = 124894         # <|startoftext|>
HERE = Path(__file__).resolve().parent
COMMON = HERE / "wyniki/pospolite-lfm3.json"
SUMS = {"ciagi": "dcd524f488a5da6a98cd5e2c4db709dcf23fc8664279d36ddc2ee9ca327daf0c",
        "tekst": "c55b165c6e30382c1fa98786159f4f215300081eb4bdcfd04895a3dad258213d"}


def encode(tok, text):
    return [i for i in tok.encode(text).ids if i != dane.START]


def articles(wiki):
    dane.WIKI["train"] = TRAIN
    return dane.articles(f"{wiki}/train.parquet", "train")


def pieces(tok, texts, n):
    rows = []
    for a in texts:
        x = encode(tok, a)[:256]
        if len(x) == 256 and len(rows) < n:
            rows.append([dane.START] + x)
    return np.array(rows)


def texts(tok, wiki, kind, final):
    if kind == "ciagi":
        return dane.repeated(tok, 12, 64) if final else dane.repeated(tok, 11, 32)
    return pieces(tok, articles(wiki)[450:], 64) if final else pieces(tok, articles(wiki)[:300], 32)


def common():
    return np.array(json.loads(COMMON.read_text("utf8"))["numery"])


class LTask(Task):
    """Jak Task, ale średnie dotyczą wkładów klocków z warstw `layers`."""

    def __init__(self, model, ids, kind, means=None, layers=(), see=None):
        got = {}

        def look(l, pat, z, part):
            if see:
                see(l, pat, z, part)
            if l in layers:
                for h in range(model.pieces(l)):
                    got[l, h] = part(h).mean(0)

        self.m, self.ids, self.kind = model, ids, kind
        x = model.run(ids, see=look if layers or see else None)
        self.x0, self.cache, self.means = x, model.kept, means or got
        B, T = ids.shape
        pos = np.zeros((B, T - 1), bool)
        if kind == "ciagi":
            pos[:, dane.HALF + 1:2 * dane.HALF] = True
            first = np.zeros_like(pos)
            first[:, 1:dane.HALF] = True
            self.first = self.loss(x, first)
        else:
            for b in range(B):
                for i in range(2, T - 1):
                    pos[b, i] = ids[b, i] in ids[b, 1:i]
        self.pos, self.who = pos, np.arange(B)
        self.base = self.loss(x)


def patterns(m, ids, A, B, words):
    """Słownik wzorów: reguły, stara reguła B i cudze wzory. Splot dostaje numer odległości."""
    a, b, old = rule_a(ids), rule_b2(ids, words), rule_b(ids, last=False)[0]
    pa = {p: 1 if m.is_conv(p[0]) else a for p in A}
    wrong = {p: 2 if m.is_conv(p[0]) else b for p in A}
    same = lambda w: {p: w for p in B}
    return pa, wrong, same(b), same(a), same(old)


def plans(t, A, B, words):
    pa, wrong, b, prev, old = patterns(t.m, t.ids, A, B, words)
    off = lambda s: Plan(mean={h: t.means[h] for h in s})
    return {"bez zmian": Plan(), "bez A+B": off(A + B), "bez A": off(A), "bez B": off(B),
            "przecięcie": t.cut_plan(A, B), "reguły A+B": Plan(pattern={**pa, **b}), "reguła A": Plan(pattern=pa),
            "reguła B": Plan(pattern=b), "zero B": Plan(zero=set(B)), "cudzy B": Plan(pattern=prev),
            "stara B": Plan(pattern=old), "zero A+B": Plan(zero=set(A + B)), "cudze A+B": Plan(pattern={**wrong, **prev})}


LTask.cut_plan = lambda t, A, B: Plan(cut=(set(A), set(B), t.means, "qkv"))


def saved(path, f):
    """Wynik z dysku albo policzony i zapisany. Dzięki temu przerwany pomiar można wznowić."""
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(f(), ensure_ascii=False, indent=1) + "\n", "utf8")
        tmp.replace(path)
    return json.loads(path.read_text("utf8"))


def show_texts(folder, wiki):
    tok = dane.tokenizer(folder)
    if not COMMON.exists():
        n = Counter(i for a in articles(wiki)[:300] for i in encode(tok, a))
        top = sorted(n, key=lambda i: (-n[i], i))[:50]
        COMMON.write_text(json.dumps({"numery": top, "tokeny": [tok.id_to_token(i) for i in top]},
                                     ensure_ascii=False) + "\n", "utf8")
    print("słów:", len(dane.words(tok)))
    for kind in SUMS:
        for final in (False, True):
            x = texts(tok, wiki, kind, final)
            print(kind, "końcowe" if final else "robocze", x.shape, dane.digest(x))


def candidates(folder, wiki, out):
    m, tok, out = Lfm(folder), dane.tokenizer(folder), Path(out)
    ids, half, score = texts(tok, wiki, "ciagi", False), dane.HALF, {}
    i, r = np.arange(half + 1, 2 * half), np.arange(2, ids.shape[1])

    def see(l, pat, z, part):
        for h in range(m.pieces(l)):
            if m.is_conv(l):
                score[l, h] = {"siła": float(np.sqrt((part(h) ** 2).mean()))}
            else:
                p = pat[:, h]
                score[l, h] = {"poprzednie": float(p[:, r, r - 1].mean()), "po wystąpieniu": float(p[:, i, i - half + 1].mean()),
                               "to samo": float(p[:, i, i - half].mean()), "początek": float(p[:, r, 0].mean())}

    t = LTask(m, ids, "ciagi", layers=range(m.L), see=see)
    np.savez(out / "srednie-ciagi.npz", **{f"{l}_{h}": v for (l, h), v in t.means.items()})
    base = t.base[:, 0].sum() / t.base[:, 1].sum()
    G = float(t.first[:, 0].sum() / t.first[:, 1].sum() - base)
    print("błąd w powtórce", base, "zysk", G, flush=True)
    heads = [p for p in score if not m.is_conv(p[0])]
    B = sorted(heads, key=lambda p: -score[p]["po wystąpieniu"])[:12]
    rep = {"zysk": G, "klocki": {m.name(p): s for p, s in score.items()}, "bez B": {}, "przecięcia": {}}
    for p in B:
        rep["bez B"][m.name(p)] = v = float(t.harm(t.off([p])))
        print(m.name(p), score[p], f"szkoda {v:+.4f}", flush=True)
    best = sorted(B, key=lambda p: -rep["bez B"][m.name(p)])[:4]
    A = [(l, 1) for l in range(m.L) if m.is_conv(l)] + sorted(heads, key=lambda p: -score[p]["poprzednie"])[:8]
    print("B:", [m.name(p) for p in best])
    for p in A:
        if p[0] < max(best)[0]:
            rep["przecięcia"][m.name(p)] = v = float(t.harm(t.cut([p], best)))
            print("przecięcie", m.name(p), f"{v:+.4f}", score[p], flush=True)
    (out / "kandydaci.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", "utf8")


def load_means(path):
    with np.load(path) as z:
        return {tuple(map(int, k.split("_"))): z[k] for k in z.files}


def extend(folder, wiki, out):
    m, tok, out = Lfm(folder), dane.tokenizer(folder), Path(out)
    t = LTask(m, texts(tok, wiki, "ciagi", False), "ciagi", load_means(out / "srednie-ciagi.npz"))
    G, done, rows = float(t.first[:, 0].sum() / t.first[:, 1].sum() - t.base[:, 0].sum() / t.base[:, 1].sum()), {}, []
    name = lambda s: "+".join(m.name(p) for p in s)

    def D(s):
        if s not in done:
            done[s] = float(t.harm(t.off(s)))
        return done[s]

    for A, B in json.loads((out / "zestawy.json").read_text()):
        A, B = tuple(map(tuple, A)), tuple(map(tuple, B))
        x, p = D(A + B), float(t.harm(t.cut(A, B)))
        r = {"A": name(A), "B": name(B), "klocków": len(A + B), "K1": x / G, "K2": p / D(B),
             "samo A naprawia": 1 - D(B) / x, "samo B naprawia": 1 - D(A) / x}
        r["warunki"] = (r["K1"] >= .2) + (r["K2"] >= .5) + (max(r["samo A naprawia"], r["samo B naprawia"]) <= .25)
        rows.append(r)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
        (out / "rozbudowa.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", "utf8")


def final(folder, wiki, out, chosen):
    m, tok, out = Lfm(folder), dane.tokenizer(folder), Path(out)
    c = json.loads(Path(chosen).read_text("utf8"))
    A, B = ([tuple(p) for p in c[k]] for k in "AB")
    C, words = A + B, common()
    for kind in ("ciagi", "losowe", "tekst"):
        src = "tekst" if kind == "tekst" else "ciagi"
        ids = texts(tok, wiki, src, True)
        if dane.digest(ids) != SUMS[src]:
            raise SystemExit("Inne teksty końcowe niż w KRYTERIA-LFM3.md")
        path = out / f"srednie-{src}.npz"
        if not path.exists():
            t = LTask(m, texts(tok, wiki, src, False), src, layers={l for l, _ in C})
            np.savez(path, **{f"{l}_{h}": v for (l, h), v in t.means.items()})
        means = load_means(path)
        if kind == "losowe":
            t = LTask(m, ids[:16], "ciagi", means)
            size = [m.pieces(l) for l in range(m.L)]
            f = {"obwód": lambda s: t.off(s), "przecięcie": lambda s: t.cut(s, B)}
            for one, many, base in (("obwód", "obwody", C), ("przecięcie", "przecięcia", A)):
                sets = random_pieces(base, C, size)
                got = {"badane": saved(out / f"los-{one}.json", lambda: float(t.harm(f[one](base))))}
                got["losowe"] = [saved(out / f"los-{one}-{i}.json", lambda: float(t.harm(f[one](s)))) for i, s in enumerate(sets)]
                (out / f"losowe-{many}.json").write_text(json.dumps(got) + "\n")
                print(many, got["badane"], len(got["losowe"]), max(got["losowe"]), flush=True)
            continue
        for k in range(4):
            if (out / f"{kind}-{k}.npz").exists():
                continue
            t = LTask(m, ids[k * 16:(k + 1) * 16], src, means)
            got = {}
            for i, (name, p) in enumerate(plans(t, A, B, words).items()):
                got[name] = np.array(saved(out / f"{kind}-{k}-{i}.json", lambda: both(t, t.x0, m.run(t.ids, p, t.cache)).tolist()))
            if kind == "ciagi":
                got["pierwsza połowa"] = np.c_[t.first, t.first[:, 0] * 0]
            np.savez(out / f"{kind}-{k}.npz", **got)
            print(kind, k, "gotowe", flush=True)


def summary(folder, out):
    """Składa pliki w układ drugiej rundy i liczy to samo co ona."""
    d = Path(folder)
    x = [json.loads((d / f"losowe-{n}.json").read_text()) for n in ("obwody", "przecięcia")]
    one = {"obwód": x[0]["badane"], "przecięcie": x[1]["badane"]}
    (d / "losowe-0.json").write_text(json.dumps(one | {"obwody": x[0]["losowe"], "przecięcia": x[1]["losowe"]}))
    (d / "losowe-1.json").write_text(json.dumps(one | {"obwody": [], "przecięcia": []}))
    runda2.summary(folder, out)


def random_pieces(chosen, banned, size):
    """Jak random_sets, ale liczba klocków zależy od warstwy: 7 odległości splotu albo 16 głowic."""
    top = max(size)
    outside = [(l, h) for l, n in enumerate(size) for h in range(n, top)]
    return random_sets(chosen, set(banned) | set(outside), top)


if __name__ == "__main__":
    {"teksty": show_texts, "kandydaci": candidates, "rozbudowa": extend, "licz": final,
     "podsumuj": summary}[sys.argv[1]](*sys.argv[2:])
