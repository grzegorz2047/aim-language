"""Sprawdzenie przewidywania dla K2 Horizon 3.7B. Definicje i zasady oceny: PRZEWIDYWANIE-K2.md.

python k2_test.py teksty MODEL WIKI             sumy SHA-256 i lista pospolitych słów
python k2_test.py wybierz MODEL WIKI KATALOG    kolejność głowic i małe zestawy, tylko ciągi robocze. Zapisuje wybór
python k2_test.py licz MODEL WIKI KATALOG       teksty końcowe, raz, po commicie z wyborem
python k2_test.py podsumuj KATALOG WYNIK        przedziały i ocena P1-P8

Przerwane polecenia można wznowić.
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

import dane
from k2 import K2
from lfm_test import articles
from nan_test import HALF, STEP, Bench, averages, label, spots
from nan_wiele import Table, load, save, score
from obwod import Plan, boot, rule_a
from regula2 import lengths
from regula3 import BACK, COMMON as RARER, NEXT

dane.START = 0          # lfm_test ustawia go dla LFM3

HERE = Path(__file__).resolve().parent
COMMON, CHOICE = HERE / "wyniki/k2-pospolite.json", HERE / "wyniki/k2-wybor.json"
SUMS = {"ciagi": "87ad8d6788df5c5068f92d29f649ea293a90187417707519e4f55fd3ee9933f9",
        "tekst": "ef8192799fec08ac783873fe79cd4fb519581c96b83e564acf6fe48e3cdcb414"}
MAIN, DRAWS, FIRST = 44, 20, 16
START_POINTS, MATCH = 100, 10       # z Nanbeige, bez dopasowania. Ważne słowo: 1, czyli bez premii
CONTROLS = ("bez", "zero", "bez premii", "miejsce wcześniej", "miejsce później", "cudzy wzór")


def guard(event, args):
    """Żaden krok dla K2 nie może czytać list, kolejności ani wyborów z innych modeli."""
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        p = Path(os.fsdecode(args[0]))
        if p.parent.name == "wyniki" and p.suffix in (".json", ".npz") and not p.name.startswith("k2"):
            raise RuntimeError(f"Plik innego modelu: {p}")


sys.addaudithook(guard)


# --- teksty ---

def encode(tok, text):
    return [i for i in tok.encode(text).ids if i != dane.START]


def grams(text, n=8):
    """Ciągi 8 kolejnych wyrazów, czyli części rozdzielonych spacjami lub końcami linii."""
    w = text.split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def checked(ids):
    """Znak początku stoi na początku każdego tekstu i nigdzie indziej."""
    if (ids[:, 0] != 0).any() or (ids[:, 1:] == 0).any():
        raise SystemExit("Zły znak początku")
    return ids


def work_texts(tok, wiki, kind):
    if kind == "ciagi":
        return checked(dane.repeated(tok, 41, 32))
    rows = [[dane.START] + x for x in (encode(tok, a)[:256] for a in articles(wiki)[:300]) if len(x) == 256]
    return checked(np.array(rows[:32]))


def final_texts(tok, wiki, kind, check=True):
    """Tekst: pierwsze 256 tokenów po 1280. wyrazie artykułów od 301., bez zdań z miejsc używanych wcześniej."""
    if kind == "ciagi":
        ids = dane.repeated(tok, 42, 64)
    else:
        a = articles(wiki)
        old = set().union(*(grams(x) for s in ("validation", "test") for x in dane.articles(f"{wiki}/{s}.parquet", s)),
                          *(grams(x) for x in a[:300]), *(grams(" ".join(x.split()[:1280])) for x in a[300:]))
        rows = []
        for x in a[300:]:
            head = re.match(r"\s*(?:\S+\s+){1280}", x)
            x = encode(tok, x[head.end():])[:256] if head else []
            g = grams(tok.decode(x)) if len(x) == 256 else old
            if g and not g & old and len(rows) < 48:
                rows.append([dane.START] + x)
                old |= g
        ids = np.array(rows)
    if check and dane.digest(ids) != SUMS[kind]:
        raise SystemExit("Inne teksty końcowe niż zapisane przed pomiarem")
    return checked(ids)


def show_texts(folder, wiki):
    tok = dane.tokenizer(folder)
    n = Counter(i for a in articles(wiki)[:300] for i in encode(tok, a))
    top = [i for i in sorted(n, key=lambda i: (-n[i], i))[:50] if tok.id_to_token(i).lstrip("Ġ") not in ("-", "@")]
    COMMON.write_text(json.dumps({"numery": top, "tokeny": [tok.id_to_token(i) for i in top]}, ensure_ascii=False) + "\n", "utf8")
    print("pospolitych:", len(top), "słów do ciągów:", len(dane.words(tok)))
    for kind in ("ciagi", "tekst"):
        for name, x in (("robocze", work_texts(tok, wiki, kind)), ("końcowe", final_texts(tok, wiki, kind, False))):
            print(kind, name, x.shape, "miejsc pomiaru:", spots(x, kind).sum(), dane.digest(x))


# --- reguła i klocki ---

def rule(ids, shift=0, bonus=True):
    """Reguła z drugiej rundy Nanbeige. `shift`: premia za powtórzenie trafia o tyle miejsc obok."""
    often = np.array(json.loads(COMMON.read_text("utf8"))["numery"])
    n = lengths(ids, BACK)
    if shift:
        n = np.roll(n, shift, -1)
        n[..., 0 if shift > 0 else -1] = 0
    more = MATCH * np.where(np.isin(ids, often), RARER, 1.0)[..., None] * NEXT ** (n - 1.0)
    p = np.where((n > 0) & bonus, more, 1.0)
    p[..., 0] = START_POINTS
    p = p * np.tril(np.ones(p.shape[1:]))
    return (p / p.sum(-1, keepdims=True)).astype(np.float32)


def draw(order, L, H, rng):
    """Losowy zestaw: tyle samo głowic w tych samych warstwach, bez pierwszych 88 miejsc. Oddaje też liczbę zamian warstwy."""
    S, near, got, lack = order[:MAIN], set(order[:2 * MAIN]), set(), []
    free = lambda l: [h for h in range(H) if (l, h) not in near and (l, h) not in got]
    for l in sorted({l for l, _ in S}):
        want, can = sum(x == l for x, _ in S), free(l)
        n = min(want, len(can))
        got |= {(l, int(h)) for h in rng.choice(can, n, replace=False)} if n else set()
        lack += [l] * (want - n)
    for l in lack:
        k = min((k for k in range(L) if free(k)), key=lambda k: (abs(k - l), k))
        got.add((k, int(rng.choice(free(k)))))
    return sorted(got), len(lack)


def choose(folder, wiki, out):
    """Kolejność głowic i wszystkie małe zestawy. Zasady pierwszej rundy Nanbeige, ale bez wcześniejszego końca."""
    m, tok, out = K2(folder), dane.tokenizer(folder), Path(out)
    out.mkdir(exist_ok=True)
    ids, path = work_texts(tok, wiki, "ciagi"), out / "wzorce.npz"
    if not path.exists():
        got = {k: np.zeros((m.L, m.H)) for k in ("poprzednie", "po wystąpieniu")}
        i, r = np.arange(HALF + 1, 2 * HALF), np.arange(2, ids.shape[1])

        def look(l, pat):
            for k, (row, col) in {"poprzednie": (r, r - 1), "po wystąpieniu": (i, i - HALF + 1)}.items():
                got[k][l] += pat[:, :, row, col].mean(-1).sum(0) / len(ids)

        averages(m, ids, out / "srednie-ciagi.npy", look)
        np.savez(path, **got)
    with np.load(path) as z:
        att = {k: z[k] for k in z.files}
    rank = lambda k: [divmod(int(i), m.H) for i in np.argsort(-att[k].ravel(), kind="stable")]
    order, M = rank("po wystąpieniu"), averages(m, ids, out / "srednie-ciagi.npy")
    t = Bench(m, ids[:STEP], "ciagi", M, 0, out / "robocze.json")
    print("błąd w powtórce", t.base, "zysk", t.gain, "najsilniejsze:", label(order[:10]), flush=True)
    best = sorted(order[:20], key=lambda p: -t.off([p]))[:4]
    A = [p for p in rank("poprzednie") if p not in best and p[0] < max(best)[0]][:16]
    into = {p: t.cut([p], best) for p in A}
    A = sorted(A, key=lambda p: -into[p])[:3]
    print("B:", label(best), "A:", label(A), flush=True)
    rows = []
    for i, j in product((1, 2, 3), repeat=2):
        for a, b in product(combinations(A, i), combinations(best, j)):
            if not (min(a) < max(b) and all(any(x[0] < y[0] for y in b) for x in a)):
                continue
            a, b = tuple(sorted(a)), tuple(sorted(b))
            x, p = t.off(a + b), t.cut(a, b)
            r = {"A": a, "B": b, "klocków": len(a + b), "K1": x / t.gain, "K2": p / t.off(b),
                 "samo A naprawia": 1 - t.off(b) / x, "samo B naprawia": 1 - t.off(a) / x}
            r["warunki"] = (r["K1"] >= .2) + (p > 0 and t.off(b) > 0 and r["K2"] >= .5) + (
                x > 0 and max(r["samo A naprawia"], r["samo B naprawia"]) <= .25)
            rows.append(r)
    strong = max(rows, key=lambda r: (r["K1"], -r["klocków"]))
    rows.sort(key=lambda r: (-r["warunki"], r["klocków"], -r["K1"]))
    CHOICE.write_text(json.dumps({
        "zysk": t.gain, "kolejność, pierwsze 160": [label([p]) for p in order[:160]],
        "uwaga, pierwsze 160": [round(float(att["po wystąpieniu"][p]), 4) for p in order[:160]],
        "P1, najsilniejszy mały zestaw": {k: strong[k] for k in ("A", "B", "K1")},
        "P7, wybrany mały obwód": {k: rows[0][k] for k in ("A", "B", "K1", "K2", "warunki")},
        "zestawy": rows, "szkoda": t.done}, ensure_ascii=False, indent=1) + "\n", "utf8")
    print("zestawów", len(rows), "P1:", label(strong["A"]), label(strong["B"]), strong["K1"], "P7:", rows[0], flush=True)


def choice():
    c = json.loads(CHOICE.read_text("utf8"))
    pairs = lambda x: [tuple(p) for p in x]
    small, pair = c["P1, najsilniejszy mały zestaw"], c["P7, wybrany mały obwód"]
    return ([tuple(map(int, p.split("/"))) for p in c["kolejność, pierwsze 160"]],
            pairs(small["A"] + small["B"]), pairs(pair["A"]), pairs(pair["B"]))


# --- pomiar końcowy ---

def plans(ids, M, kind):
    order, small, A, B = choice()
    off, S = lambda s: Plan(mean={p: M[p] for p in s}), order[:MAIN]
    same, one = lambda w, s=S: Plan(pattern={p: w for p in s}), rule(ids)
    got = {"bez": off(S), "wspólna": same(one), "zero": Plan(zero=set(S)), "bez premii": same(rule(ids, bonus=False)),
           "miejsce wcześniej": same(rule(ids, -1)), "miejsce później": same(rule(ids, 1)), "cudzy wzór": same(rule_a(ids))}
    if kind == "ciagi":
        weak = order[MAIN // 2:MAIN]
        got.update({"bez dalsze": off(weak), "wspólna dalsze": same(one, weak), "bez P1": off(small),
                    "bez B": off(B), "przecięcie": Plan(cut=(set(A), set(B), M, "qkv"))})
        got.update({f"bez pierwszych {n}": off(order[:n]) for n in (6, 20, 80, 160)})
    return got


def random_sets(L, H):
    rng, order = np.random.default_rng(7), choice()[0]
    return [draw(order, L, H, rng) for _ in range(DRAWS)]


def random_plans(ids, M, sets):
    S, one, got = choice()[0][:MAIN], rule(ids), {}
    for j, (R, _) in enumerate(sets):
        got[f"losowe bez {j}"] = Plan(mean={p: M[p] for p in R})
        got[f"losowe z regułą {j}"] = Plan(mean={p: M[p] for p in S}, pattern={p: one for p in R})
    return got


def shares(w, ids, where):
    """Uwaga w miejscach pomiaru: początek tekstu, słowo po wcześniejszym wystąpieniu, reszta."""
    after = lengths(ids, BACK)[where] > 0
    after[:, 0] = False
    a, b = w[where][:, 0], (w[where] * after).sum(-1)
    return np.stack([a, b, w[where].sum(-1) - a - b], -1)


def measure(m, ids, kind, out, todo, look=False):
    """Każdy plan dla każdej paczki po 16 tekstów ma osobny plik."""
    out.mkdir(parents=True, exist_ok=True)
    S = choice()[0][:MAIN]
    for k in range(0, len(ids), STEP):
        q, pos = ids[k:k + STEP], spots(ids[k:k + STEP], kind)
        path, where, ps = lambda n: out / f"{kind}-{k}-{n.replace(' ', '_')}.npy", np.nonzero(pos), todo(q)
        if all(path(n).exists() for n in ps) and path("bez zmian").exists():
            continue
        fit, at = np.zeros((len(q), MAIN, 3)), np.zeros((len(q), MAIN + 1, 4))
        rules = [rule(q), rule(q, bonus=False)] if look else []

        def see(l, pat, z, part):
            for i, p in enumerate(S):
                if look and p[0] == l:
                    w = pat[:, p[1]]
                    for n, v in enumerate(rules):
                        np.add.at(fit[:, i, n], where[0], np.minimum(w, v)[where].sum(-1))
                    np.add.at(at[:, i], where[0], np.pad(shares(w, q, where), ((0, 0), (0, 1)), constant_values=1))

        x = m.run(q, see=see, keep={p.first() for p in ps.values()})
        cache = m.kept
        if look:            # zgodność z regułą, z regułą bez premii, liczba miejsc. W `gdzie` ostatni wiersz to sama reguła
            fit[..., 2] = pos.sum(1)[:, None]
            np.add.at(at[:, MAIN], where[0], np.pad(shares(rules[0], q, where), ((0, 0), (0, 1)), constant_values=1))
            save(out / f"zgodnosc-{kind}-{k}.npy", fit), save(out / f"gdzie-{kind}-{k}.npy", at)
        if kind == "ciagi":
            half = np.zeros_like(pos)
            half[:, 1:HALF] = True
            y = x[np.nonzero(half)]
            save(path("pierwsza połowa"), score(m, q, half, y, [y])[0])
        save(path("bez zmian"), score(m, q, pos, x[where], [x[where]])[0])
        for n, p in ps.items():
            if not path(n).exists():
                save(path(n), score(m, q, pos, x[where], [m.run(q, p, cache, keep=())[where]])[0])
                print(kind, k, n, flush=True)


def folder_for(out):
    return Path(out) / f"koniec-{sha256(CHOICE.read_bytes() + COMMON.read_bytes()).hexdigest()[:12]}"


def final(folder, wiki, out):
    m, tok, d = K2(folder), dane.tokenizer(folder), folder_for(out)
    for kind in ("ciagi", "tekst"):
        ids = final_texts(tok, wiki, kind)
        M = averages(m, work_texts(tok, wiki, kind), Path(out) / f"srednie-{kind}.npy")
        measure(m, ids, kind, d, lambda q: plans(q, M, kind), look=True)
        if kind == "ciagi":
            sets = random_sets(m.L, m.H)
            measure(m, ids[:FIRST], kind, d / "losowe", lambda q: random_plans(q, M, sets))
            (d / "losowe.json").write_text(json.dumps([{"głowice": label(s), "zamian warstwy": n} for s, n in sets]))
        (d / f"gotowe-{kind}.json").write_text(json.dumps(len(ids)))


# --- podsumowanie i ocena ---

HIT, MISS, OPEN = "trafione", "chybione", "nierozstrzygnięte"


def judge(*parts):
    """Każda część to (przedział, dolny próg albo None, górny próg albo None, czy górny próg jest ostry)."""
    inside = outside = 0
    for (lo, hi), low, high, sharp in parts:
        above, over = low is None or lo >= low, high is None or (hi < high if sharp else hi <= high)
        inside += above and over
        outside += (low is not None and hi < low) or (high is not None and (lo >= high if sharp else lo > high))
    return MISS if outside else HIT if inside == len(parts) else OPEN


def verdicts(r, top):
    s, t, x = r["ciagi"], r["tekst"], r["ciagi"]["losowe"]
    cut = lambda d, k: d[k]["przedział"]
    worse = all(x["szkoda zestawu"] > v for v in x["szkoda losowych"])
    got = {"P1": judge((cut(s, "część zysku: bez P1"), None, .2, True)),
           "P2": judge((cut(s, "część zysku: bez"), .2, None, False)) if worse else MISS,
           "P3": judge((cut(s, "naprawa: wspólna"), .8, 1.1, False), (cut(s, "wierność: wspólna"), .8, None, False)),
           "P4": HIT if max(x["naprawa losowych z regułą"] + x["wierność losowych z regułą"]) > .25 else MISS,
           "P5": HIT if s["klocków zgodnych"] < 22 else MISS,
           "P6": judge((cut(t, "wierność: wspólna"), None, .5, True)),
           "P7": judge((cut(s, "przecięcie do szkody B"), .5, None, False)) if s["bez B"]["szkoda"] >= .01 else OPEN,
           "P8": HIT if sum(14 <= l <= 28 for l, _ in top) >= 7 else MISS}
    if got["P2"] != HIT:
        got.update({k: OPEN for k in ("P3", "P4", "P5", "P6")})
    return {k: OPEN for k in got} if s["zysk"]["przedział"][0] < 1 else got


def extra(r):
    """C4, C6, C8, T0, T1, T3 i T4 z drugiej rundy Nanbeige, tylko do wiadomości."""
    got = {}
    for kind, names in (("ciagi", ("C4", "C6")), ("tekst", ("T3", "T4"))):
        x = r[kind]
        few = x["w tym model się myli"] < 100 or x["tekstów, gdzie model się myli"] < 20
        got[names[0]] = OPEN if few else judge((x["wierność, gdzie model się myli: wspólna"]["przedział"], .5, None, False))
        low = [x[f"KL mniejsze niż: {p}"]["przedział"] for p in CONTROLS]
        got[names[1]] = HIT if all(a > 0 for a, _ in low) else MISS if any(b <= 0 for _, b in low) else OPEN
    s, t = r["ciagi"], r["tekst"]
    weak = s["bez dalsze"]["szkoda"] < .01
    got["C8"] = OPEN if weak else judge((s["C8, wierność w słabszej połowie"]["przedział"], .5, None, False))
    got["T0"] = HIT if t["szkoda"]["przedział"][0] >= .01 else OPEN
    got["T1"] = judge((t["naprawa: wspólna"]["przedział"], .5, 1.5, False)) if got["T0"] == HIT else OPEN
    return {k: {HIT: "przechodzi", MISS: "nie przechodzi"}.get(v, v) for k, v in sorted(got.items())}


def summary(out, path):
    d, rep = folder_for(out), {"reguła": [START_POINTS, MATCH, 1], "klocków": MAIN}
    order = choice()[0]
    for kind in ("ciagi", "tekst"):
        t = Table(load(d, kind))
        if t.n != json.loads((d / f"gotowe-{kind}.json").read_text()):
            raise SystemExit("Pomiar nie jest skończony")
        one, n = np.ones(t.n), t.d["bez"]
        r = rep[kind] = {"tekstów": t.n, "miejsc pomiaru": int(n[:, 1].sum()), "w tym model się myli": int(n[:, 4].sum()),
                         "tekstów, gdzie model się myli": int((n[:, 4] > 0).sum())}

        def say(key, f):
            v = [float(f(one)), *boot(np.arange(t.n), f)]
            v = [x if np.isfinite(x) else None for x in v]
            r[key] = {"wartość": v[0], "przedział": v[1:]}

        for p in sorted(set(t.d) - {"bez zmian", "pierwsza połowa"}):
            r[p] = {"szkoda": float(t.harm(p, one)), "KL": float(t.kl(p, one)), "KL, gdzie model się myli": float(t.kl(p, one, True)),
                    "ta sama pierwsza podpowiedź": float(t.d[p][:, 5].sum() / t.d[p][:, 1].sum())}
        if kind == "ciagi":
            gain = lambda w: t.err("pierwsza połowa", w) - t.err("bez zmian", w)
            say("zysk", gain)
            for p in ("bez", "bez P1", *(f"bez pierwszych {n}" for n in (6, 20, 80, 160))):
                say(f"część zysku: {p}", lambda w: t.harm(p, w) / gain(w))
            say("przecięcie do szkody B", lambda w: t.harm("przecięcie", w) / t.harm("bez B", w))
            say("C8, wierność w słabszej połowie", lambda w: t.faithful("wspólna dalsze", w, "bez dalsze"))
            say("naprawa w słabszej połowie", lambda w: t.fixed("wspólna dalsze", w, "bez dalsze"))
        say("szkoda", lambda w: t.harm("bez", w))
        r["odniesienie wierności"] = min(("bez", "zero"), key=lambda k: t.kl(k, one))
        for p in ("wspólna", *CONTROLS[1:]):
            say(f"naprawa: {p}", lambda w: t.fixed(p, w))
            say(f"wierność: {p}", lambda w: t.faithful(p, w))
        say("wierność, gdzie model się myli: wspólna", lambda w: t.faithful("wspólna", w, wrong=True))
        for p in CONTROLS:
            say(f"KL mniejsze niż: {p}", lambda w: t.kl(p, w) - t.kl("wspólna", w))
        parts = lambda name: sum(np.load(f).sum(0) for f in sorted(d.glob(f"{name}-{kind}-*.npy")))
        a, g = parts("zgodnosc"), parts("gdzie")
        z, g = a[:, :2] / a[:, 2:], g[:, :3] / g[:, 3:]
        r["zgodność klocka z regułą i z regułą bez premii"] = {label([p]): z[i].tolist() for i, p in enumerate(order[:MAIN])}
        r["klocków zgodnych"] = int(((z[:, 0] >= .5) & (z[:, 0] > z[:, 1])).sum())
        r["dokąd idzie uwaga: początek, po wcześniejszym wystąpieniu, reszta"] = {
            "reguła": g[MAIN].tolist(), "średnia z klocków": g[:MAIN].mean(0).tolist(),
            "klocki": {label([p]): g[i].tolist() for i, p in enumerate(order[:MAIN])}}
    t, e = Table(load(d, "ciagi")), load(d / "losowe", "ciagi")
    x, w, js = Table({**{n: v[:FIRST] for n, v in t.d.items()}, **{n: v for n, v in e.items() if n.startswith("losowe")}}), np.ones(FIRST), range(DRAWS)
    rep["ciagi"]["losowe"] = {
        "szkoda zestawu": float(x.harm("bez", w)), "naprawa zestawu": float(x.fixed("wspólna", w)), "wierność zestawu": float(x.faithful("wspólna", w)),
        "szkoda losowych": [float(x.harm(f"losowe bez {j}", w)) for j in js],
        "naprawa losowych z regułą": [float(x.fixed(f"losowe z regułą {j}", w)) for j in js],
        "wierność losowych z regułą": [float(x.faithful(f"losowe z regułą {j}", w)) for j in js],
        "zestawy": json.loads((d / "losowe.json").read_text())}
    rep["ocena"], rep["do wiadomości"] = verdicts(rep, order[:10]), extra(rep)
    Path(path).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", "utf8")
    print(json.dumps([rep["ocena"], rep["do wiadomości"]], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"teksty": show_texts, "wybierz": choose, "licz": final, "podsumuj": summary}[sys.argv[1]](*sys.argv[2:])
