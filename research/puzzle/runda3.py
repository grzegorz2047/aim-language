"""Trzecia runda: jedna postać reguły B dla SmolLM2 i LFM3. Definicje: KRYTERIA-3.md.

python runda3.py teksty NAZWA MODEL WIKI            sumy SHA-256 tekstów, bez pomiaru
python runda3.py srednie NAZWA MODEL WIKI KATALOG   średnie wkłady klocków z tekstów roboczych
python runda3.py licz NAZWA MODEL WIKI KATALOG      teksty końcowe. Przerwany pomiar można wznowić
python runda3.py podsumuj KATALOG WYNIK

NAZWA: smol albo lfm.
"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

import dane
import lfm_test
from lfm import Lfm
from obwod import Plan, Task, boot, rule_a
from regula2 import common, rule_b2
from runda2 import both
from smol import Smol

SIDES = {"smol": SimpleNamespace(start=0, A=[(16, 0)], B=[(17, 3), (18, 6), (18, 7)], first=16, common=common),
         "lfm": SimpleNamespace(start=124894, A=[(13, 1)], B=[(14, 5), (22, 14)], first=13, common=lfm_test.common)}


SUMS = {"smol": {"ciagi": "360c571669df6f72e2e07f1dfa94de9484019ba9735bcf9df1fac546b26685e3",
                 "tekst": "f229a245ca2ef61e2ee6da10e76af9b5e5b4b08960d0ec20600f318de51d394f"},
        "lfm": {"ciagi": "dc5f472ddf796b3dde0c9d3aef073dc9812f7f23ef3e25489ebe2790467beea5",
                "tekst": "d1812cd88ab3146ce6f56622edf17383d0585ec08f27ec25463ec32bcd35e1c1"}}
STEP = 16


def load(name, folder, whole=False):
    dane.START = SIDES[name].start          # lfm_test ustawia go dla LFM3
    return Smol(folder) if name == "smol" else Lfm(folder, 0 if whole else SIDES[name].first)


def pieces(tok, start, texts, n, parts=1):
    """Pierwsze fragmenty po 256 tokenów z każdego artykułu, potem drugie i tak dalej."""
    ids, rows, who = [[i for i in tok.encode(a).ids if i != start] for a in texts], [], []
    for k in range(parts):
        for a, x in enumerate(ids):
            x = x[k * 256:(k + 1) * 256]
            if len(x) == 256 and len(rows) < n:
                rows.append([start] + x)
                who.append(a)
    return np.array(rows), np.array(who)


def places(ids):
    pos = np.zeros((len(ids), ids.shape[1] - 1), bool)
    for b in range(len(ids)):
        for i in range(2, ids.shape[1] - 1):
            pos[b, i] = ids[b, i] in ids[b, 1:i]
    return pos


def texts(name, folder, wiki):
    """Teksty końcowe: {rodzaj: (tokeny, numer artykułu albo ciągu)}."""
    tok, dane.START = dane.tokenizer(folder), SIDES[name].start
    r = dane.repeated(tok, 13, 128)
    return {"ciagi": (r, np.arange(len(r))),
            "tekst": pieces(tok, SIDES[name].start, lfm_test.articles(wiki)[514:], 224, 2)}


def show(name, folder, wiki):
    for kind, (ids, who) in texts(name, folder, wiki).items():
        print(name, kind, ids.shape, "źródeł:", len(set(who)), dane.digest(ids))


def averages(name, folder, wiki, out):
    """Te same teksty robocze co w poprzednich rundach."""
    s, m, tok = SIDES[name], load(name, folder, True), dane.tokenizer(folder)
    pieces_ = s.A + s.B
    for kind in ("ciagi", "tekst"):
        if name == "lfm":
            t = lfm_test.LTask(m, lfm_test.texts(tok, wiki, kind, False), kind, layers={l for l, _ in pieces_})
        elif kind == "ciagi":
            t = Task(m, dane.repeated(tok, 1), "ciągi")
        else:
            t = Task(m, dane.natural(tok, f"{wiki}/validation.parquet", "validation", 32)[0], "tekst")
        np.savez(Path(out) / f"srednie-{name}-{kind}.npz", **{f"{l}_{h}": t.means[l, h] for l, h in pieces_})


def plans(name, ids, M):
    from regula3 import rule_b3
    s = SIDES[name]
    old, prev = rule_b2(ids, s.common()), rule_a(ids)
    new = {p: rule_b3(ids, name, p) for p in s.B}
    same = lambda w: {p: w for p in s.B}
    off = lambda x: Plan(mean={p: M[p] for p in x})
    # Splot 13/s1 zawsze bierze poprzednie słowo, więc w LFM3 reguła A nic nie zmienia.
    a = {p: prev for p in s.A} if name == "smol" else {}
    wrong = {p: old if name == "smol" else 2 for p in s.A}
    got = {"bez A+B": off(s.A + s.B), "bez B": off(s.B), "reguły A+B": Plan(pattern={**a, **new}),
           "reguła B": Plan(pattern=new), "zero B": Plan(zero=set(s.B)), "cudzy B": Plan(pattern=same(prev)),
           "stara B": Plan(pattern=same(old)), "zero A+B": Plan(zero=set(s.A + s.B)),
           "cudze A+B": Plan(pattern={**wrong, **same(prev)})}
    for p in s.B:
        got[f"bez {p[0]}/{p[1]}"], got[f"reguła {p[0]}/{p[1]}"] = off([p]), Plan(pattern={p: new[p]})
    return got


def measure(name, folder, wiki, out):
    s, out, sets = SIDES[name], Path(out), texts(name, folder, wiki)
    if {k: dane.digest(v[0]) for k, v in sets.items()} != SUMS[name]:
        raise SystemExit("Inne teksty końcowe niż w KRYTERIA-3.md")
    (out / f"zrodla-{name}.json").write_text(json.dumps({k: v[1].tolist() for k, v in sets.items()}))
    m = load(name, folder, True)
    for kind, (ids, _) in sets.items():
        M = lfm_test.load_means(out / f"srednie-{name}-{kind}.npz")
        for k in range(0, len(ids), STEP):
            path = out / f"{name}-{kind}-{k}.npz"
            if path.exists():
                continue
            q = ids[k:k + STEP]
            pos = np.zeros((len(q), q.shape[1] - 1), bool)
            pos[:, dane.HALF + 1:2 * dane.HALF] = True
            t = SimpleNamespace(m=m, ids=q, pos=pos if kind == "ciagi" else places(q))
            x0 = m.run(q)
            cache, got = m.kept, {"bez zmian": both(t, x0, x0)}
            for n, p in plans(name, q, M).items():
                got[n] = both(t, x0, m.run(q, p, cache))
            if name == "lfm":          # dla opis3.py, który liczy tylko warstwy 13-22
                np.savez(out / f"zapis-{kind}-{k}.npz", przed=cache[13], za=cache[23])
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, **got)
            tmp.replace(path)
            print(name, kind, k, flush=True)


def summary(folder, out):
    folder, rep = Path(folder), {}
    for name in SIDES:
        who = json.loads((folder / f"zrodla-{name}.json").read_text())
        for kind in ("ciagi", "tekst"):
            g = np.array(who[kind])
            z = [np.load(folder / f"{name}-{kind}-{k}.npz") for k in range(0, len(g), STEP)]
            d = {n: np.concatenate([x[n] for x in z]) for n in z[0].files}
            m = lambda n, w, c=0: (w @ d[n][:, c]) / (w @ d[n][:, 1])
            D = lambda n, w: m(n, w) - m("bez zmian", w)
            one = np.ones(len(g))
            r = rep.setdefault(name, {})[kind] = {
                "tekstów": len(g), "źródeł": len(set(g.tolist())), "miejsc pomiaru": int(d["bez zmian"][:, 1].sum()),
                "koszt": {n: float(D(n, one)) for n in d}, "KL": {n: float(m(n, one, 2)) for n in d}}

            def say(key, f):
                r[key] = {"wartość": float(f(one)), "przedział": boot(g, f)}

            say("wyjaśnia A+B", lambda w: 1 - D("reguły A+B", w) / D("bez A+B", w))
            say("wyjaśnia B", lambda w: 1 - D("reguła B", w) / D("bez B", w))
            say("KL B", lambda w: 1 - m("reguła B", w, 2) / m("bez B", w, 2))
            for p in SIDES[name].B:
                h = f"{p[0]}/{p[1]}"
                say(f"wyjaśnia {h}", lambda w: 1 - D(f"reguła {h}", w) / D(f"bez {h}", w))
                say(f"KL {h}", lambda w: 1 - m(f"reguła {h}", w, 2) / m(f"bez {h}", w, 2))
            for n in ("zero B", "bez B", "cudzy B", "stara B"):
                say(f"B lepsza niż: {n}", lambda w: m(n, w) - m("reguła B", w))
            for n in ("zero A+B", "bez A+B", "cudze A+B"):
                say(f"A+B lepsze niż: {n}", lambda w: m(n, w) - m("reguły A+B", w))
    Path(out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", "utf8")
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"teksty": show, "srednie": averages, "licz": measure, "podsumuj": summary}[sys.argv[1]](*sys.argv[2:])
