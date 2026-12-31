"""Czy 17/4 i 17/5 to równoległa droga kopiowania obok 17/3, 18/6 i 18/7? Zasady i progi: KRYTERIA-17.md.

    python research/debugger/checks/glowice_17.py proba     znane ciągi (ziarno 31): sprawdzenie kodu i moc testu
    python research/debugger/checks/glowice_17.py moc       ocena i moc jeszcze raz z zapisanej próby, bez modelu
    python research/debugger/checks/glowice_17.py sumy      SHA-256 ciągów i kodu
    python research/debugger/checks/glowice_17.py pomiar    jeden pomiar na nowych ciągach
    python research/debugger/checks/glowice_17.py ocena     werdykty z zapisanych surowych wyników
"""

from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
import json
from math import erf, sqrt
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]
from glowica_18_8 import HALF, START, digest, name, places, repeated, write
from netdbg.batch import Batch
from netdbg.model import FILES, REVISION, Model, _digest, fetch, parse_piece, scale

RULES, RAW, VERDICT = HERE / "KRYTERIA-17.md", HERE / "wynik-17-surowy.json", HERE / "wynik-17.json"
STARTS, PART = HERE / "wynik-17-starty.json", HERE / "wynik-17-surowy.czesc"
TRIAL, POWER = HERE / "proba-17-surowa.json", HERE / "proba-17.json"
CODE = ("checks/glowice_17.py", "checks/glowica_18_8.py", "netdbg/batch.py", "netdbg/model.py")

A, B = ("L16.H0",), ("L17.H3", "L18.H6", "L18.H7")
FREE = tuple(f"L17.H{h}" for h in range(9) if h != 3)   # Warstwa 17 poza B.
SINGLE, PAIRS = tuple((h,) for h in FREE), tuple(combinations(FREE, 2))
MAIN = (("L17.H4",), ("L17.H5",), ("L17.H4", "L17.H5"))
LAYERS, HEADS, LATE = 30, 9, 19   # Od tej warstwy głowica może zareagować na brak całego B. Warstwa 18 widzi tylko brak 17/3.
KINDS, METHODS, ZERO = ("powtorka", "bez_powtorki"), ("srednia", "dawca"), "zero"

# Ziarna: (ciągi z powtórką, inna pierwsza połowa bliźniaka, ciągi dawców, inna połowa dawców, przydział dawców, liczba ciągów)
FIT, KNOWN, FINAL = (1, 35, 32), (31, 36, 37, 38, 39, 64), (41, 47, 43, 44, 45, 256)
BOOT, DRAWS = 46, 50_000
STRONG, WEAK, NATS, ROOM = 0.25, 0.10, 0.10, 0.3
CLAIMS = 3 * 7 + 1   # Trzy zestawy H razy: P1a, P1b, P2, los bez A, dwa razy „wyróżnia się”, bliźniaki. Do tego para wobec pojedynczych.
LEVEL = 0.05 / CLAIMS


# Ciągi.

def twins(model, seed, other, n):
    """Ciąg z powtórką i jego bliźniak. Bliźniak ma w pierwszej połowie 32 inne słowa, a drugą połowę taką samą."""
    vocab = model.tokenizer.get_vocab()
    words = np.array(sorted(i for w, i in vocab.items() if re.fullmatch("Ġ[a-z]{3,}", w)))
    same, rng = repeated(model, seed, n), np.random.default_rng(other)
    first = np.stack([rng.choice(np.setdiff1d(words, row[1:]), HALF, replace=False) for row in same])
    return {"powtorka": same, "bez_powtorki": np.concatenate([np.full((n, 1), START), first, same[:, HALF + 1:]], 1)}


def material(model, seeds):
    """Ciągi do pomiaru i osobny dawca bez powtórki dla każdego z nich. Ziarno ustala, kto komu daje."""
    same, other, given, given_other, order, n = seeds
    donors = twins(model, given, given_other, n)["bez_powtorki"]
    return twins(model, same, other, n), donors[np.random.default_rng(order).permutation(n)]


def sums(model):
    """Suma wszystkich ciągów, także roboczych i dawców."""
    out = {"robocze": digest(np.concatenate(list(twins(model, *FIT).values())))}
    for title, seeds in (("znane", KNOWN), ("nowe", FINAL)):
        texts, donors = material(model, seeds)
        out[title] = digest(np.concatenate([*texts.values(), donors]))
    return out


# Pomiar.

class Walk(Batch):
    """Batch, który umie odłożyć wyniki głowic z przeliczonych warstw."""
    late = None

    def attention(self, layer, x):
        a, z = super().attention(layer, x)
        if self.late is not None:
            self.late[layer] = z
        return a, z


def logits(walk, x, where):
    b, i, _ = where
    y = x[b, i]
    return (y * scale(y, walk.cfg.eps)[:, None] * walk.m.norm) @ walk.m.emb.T


def nll(z, target, n, step=62):
    """Średni błąd każdego ciągu w natach. Małe porcje mieszczą się w pamięci podręcznej procesora."""
    out = np.empty(len(z))
    for s in range(0, len(z), step):
        y = z[s:s + step]
        top = y.max(-1, keepdims=True)
        out[s:s + step] = np.log(np.exp(y - top).sum(-1, dtype=np.float64)) + (top[:, 0] - y[np.arange(len(y)), target[s:s + step]])
    return out.reshape(n, -1).mean(1)


def writes(walk, z, where, rival, size):
    """Ile każda późna głowica wprost dokłada do logitu właściwego słowa ponad konkurenta. size: skala z przebiegu bez zmian."""
    b, i, target = where
    d = (walk.m.emb[target] - walk.m.emb[rival]) * walk.m.norm * size[:, None]
    out = {}
    for l in range(LATE, walk.cfg.layers):
        way = (d @ walk.m.layers[l].o).reshape(len(d), walk.cfg.heads, -1)
        got = (z[l][b, :, i] * way).sum(-1, dtype=np.float64).reshape(-1, HALF - 1, walk.cfg.heads).mean(1)
        out.update({f"L{l}.H{h}": got[:, h] for h in range(walk.cfg.heads)})
    return out


def fit_means(model):
    """Średni wynik głowicy dla pozycji, osobno dla każdego rodzaju ciągów."""
    heads, out = (*A, *B, *FREE), {}
    for kind, ids in twins(model, *FIT).items():
        z = Batch(model).clean(ids).z
        out[kind] = {h: z[(p := parse_piece(h)).layer][:, p.index].mean(0) for h in heads}
    return out


def add(rows, path, values, digits=6):
    for key in path[:-1]:
        rows = rows.setdefault(key, {})
    rows.setdefault(path[-1], []).extend(np.round(np.asarray(values, float), digits).tolist())


def measure(model, texts, donors, means, raw=None, save=None, chunk=32, groups=(*SINGLE, *PAIRS), log=print):
    """Jedna liczba dla każdego ciągu, zestawu, miary, rodzaju ciągów i sposobu wyłączania.

    blad: średni błąd. margines: logit właściwego słowa minus logit konkurenta. suma: błąd z dodanych logitów, gdyby B i H
    nie wpływały na siebie. pozne: wkład głowic od warstwy 19 bez B.
    """
    walk, raw, started, total = Walk(model), raw or {}, time.time(), len(donors)
    done = len(raw["powtorka"]["bez_zmian"]["blad"]) if raw else 0
    for a in range(done, total, chunk):
        z = Batch(model).clean(donors[a:a + chunk]).z
        given = {h: z[(p := parse_piece(h)).layer][:, p.index] for h in (*A, *B, *FREE)}
        del z
        for kind in KINDS:
            ids = texts[kind][a:a + chunk]
            n, where = len(ids), places(ids, 1)
            rows, target = np.arange(len(where[0])), where[2]
            clean = walk.clean(ids)
            z0 = logits(walk, clean.last, where)
            other = z0.copy()
            other[rows, target] = -np.inf
            rival = other.argmax(-1)   # Najlepsze niewłaściwe słowo bez zmian w sieci. Dalej już się nie zmienia.
            del other
            size = scale(clean.last[where[0], where[1]], walk.cfg.eps)

            def note(path, z):
                add(raw, (kind, *path[:-1], "blad", path[-1]) if len(path) > 1 else (kind, *path, "blad"), nll(z, target, n))
                gap = z[rows, target].astype(np.float64) - z[rows, rival]
                add(raw, (kind, *path[:-1], "margines", path[-1]) if len(path) > 1 else (kind, *path, "margines"), gap.reshape(n, -1).mean(1))
            note(("bez_zmian",), z0)
            for h, v in writes(walk, clean.z, where, rival, size).items():
                add(raw, (kind, "bez_zmian", "pozne", h), v, 5)
            for method in (*METHODS, *((ZERO,) if kind == "powtorka" else ())):
                source = means[kind] if method == "srednia" else given if method == "dawca" else dict.fromkeys((*A, *B, *FREE))

                def run(heads, keep=False):
                    walk.late = {} if keep else None
                    x = walk.run(clean, {parse_piece(h): source[h] for h in heads})
                    late, walk.late = walk.late, None
                    if keep:
                        for h, v in writes(walk, late, where, rival, size).items():
                            add(raw, (kind, method, "pozne", h), v, 5)
                    out = logits(walk, x, where)
                    note((method, name(heads)), out)
                    return out

                def together(base, one, two, title):
                    add(raw, (kind, method, "suma", title), nll(one + two - base, target, n))
                zb, za, zab = run(B, True), run(A), run(A + B)
                together(z0, zb, za, name(B + A))
                for h in MAIN if method == ZERO else groups:
                    zh = run(h)
                    run(B + h)
                    together(z0, zb, zh, name(B + h))
                    if h in MAIN:
                        zah = run(A + h)
                        run(A + B + h)
                        together(za, zab, zah, name(A + B + h))
        if save:
            save(raw)
        log(f"{min(a + chunk, total)} z {total} ciągów, {time.time() - started:.0f} s", flush=True)
    return raw


# Ocena. Korzysta wyłącznie z zapisanych surowych liczb.

def expected(kind, method, groups=(*SINGLE, *PAIRS)):
    """Pełna lista zestawów i sum dla jednego rodzaju ciągów i sposobu wyłączania."""
    use = MAIN if method == ZERO else groups
    sets = {name(s) for s in (A, B, A + B, *use, *(B + h for h in use), *(A + h for h in MAIN), *(A + B + h for h in MAIN))}
    return sets, {name(s) for s in (B + A, *(B + h for h in use), *(A + B + h for h in MAIN))}


def complete(raw, n=None):
    """Przerwij, gdy czegokolwiek brakuje. Brak pomiaru nie może udawać wyniku."""
    lists, late = [], {f"L{l}.H{h}" for l in range(LATE, LAYERS) for h in range(HEADS)}
    if set(raw) != set(KINDS):
        raise ValueError("Surowe wyniki mają inną listę rodzajów ciągów.")
    for kind in KINDS:
        methods = {*METHODS, *({ZERO} if kind == "powtorka" else ())}
        if set(raw[kind]) != {"bez_zmian", *methods}:
            raise ValueError("Surowe wyniki mają inną listę sposobów wyłączania.")
        if set(raw[kind]["bez_zmian"]) != {"blad", "margines", "pozne"} or set(raw[kind]["bez_zmian"]["pozne"]) != late:
            raise ValueError("Surowe wyniki mają niepełny przebieg bez zmian.")
        lists += [raw[kind]["bez_zmian"][k] for k in ("blad", "margines")] + list(raw[kind]["bez_zmian"]["pozne"].values())
        for method in methods:
            part, (sets, sums_) = raw[kind][method], expected(kind, method)
            if set(part["blad"]) != sets or set(part["margines"]) != sets or set(part["suma"]) != sums_ or set(part["pozne"]) != late:
                raise ValueError("Surowe wyniki mają inną listę zestawów.")
            lists += [v for k in ("blad", "margines", "suma", "pozne") for v in part[k].values()]
    n = n or len(lists[0])
    if n < 2 or any(len(x) != n for x in lists) or not all(np.isfinite(np.array(x, float)).all() for x in lists):
        raise ValueError("Surowe wyniki są niepełne.")


def numbers(raw, method, h, kinds=KINDS):
    """Wszystkie miary dla jednego zestawu H: liczba dla każdego ciągu. r: z powtórką, n: bez powtórki."""
    out = {}
    for kind in kinds:
        k, part = "r" if kind == "powtorka" else "n", raw[kind][method]
        E, M, S = ({s: np.array(v) for s, v in part[x].items()} for x in ("blad", "margines", "suma"))
        out |= {"u_" + k: E[name(B + h)] - E[name(B)], "v_" + k: M[name(B)] - M[name(B + h)], "s_" + k: E[name(B + h)] - S[name(B + h)]}
        if h in MAIN:
            out |= {"va_" + k: M[name(A + B)] - M[name(A + B + h)], "sa_" + k: E[name(A + B + h)] - S[name(A + B + h)],
                    "zostaje_" + k: M[name(A + B)]}
        if k == "r":
            out |= {"miejsce_u": E[name(A + B)] - E[name(B)], "miejsce_v": M[name(B)] - M[name(A + B)],
                    "samo_u": E[name(h)] - np.array(raw[kind]["bez_zmian"]["blad"]), "samo_v": np.array(raw[kind]["bez_zmian"]["margines"]) - M[name(h)]}
    return out


class Boot:
    """Losowanie całych ciągów. Bliźniak, dawca i wszystkie zestawy jednego ciągu idą zawsze razem."""

    def __init__(self, n, draws=None, seed=BOOT):
        rng = np.random.default_rng(seed)
        self.n = n
        self.w = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(draws or DRAWS)]) / n

    def show(self, top, bottom=None):
        draw, value = self.w @ top, top.mean()
        if bottom is not None:
            draw, value = draw / (self.w @ bottom), value / bottom.mean()
        q = np.percentile(draw, [50 * LEVEL, 100 - 50 * LEVEL, 2.5, 97.5])
        return {"wartosc": float(value), "przedzial": [float(q[0]), float(q[1])], "zwykly_95": [float(q[2]), float(q[3])]}


def low(x):
    return min(v["przedzial"][0] for v in x)


def high(x):
    return max(v["przedzial"][1] for v in x)


def inside(x, limit):
    return low(x) > -limit and high(x) < limit


def rivals(h):
    """Z kim porównujemy H. Pary z dokładnie jedną z głowic 17/4 i 17/5 podajemy osobno."""
    if len(h) == 1:
        return [x for x in SINGLE if x not in MAIN], []
    rest = [x for x in PAIRS if x != h]
    return [x for x in rest if not set(x) & set(h)], [x for x in rest if set(x) & set(h)]


def tables(x, boot):
    """Miary jednego zestawu H i jednego sposobu wyłączania. roznica: powtórka minus bliźniak. Udziały dzielimy przez miejsce z powtórek."""
    ru, rv = x["miejsce_u"], x["miejsce_v"]
    dv, ds = {k: x["v_" + k] - x["va_" + k] for k in "rn"}, {k: x["s_" + k] - x["sa_" + k] for k in "rn"}
    out = {}
    for title, pick in (("roznica", lambda f: f("r") - f("n")), ("powtorka", lambda f: f("r")), ("blizniak", lambda f: f("n"))):
        out[title] = {
            "U": boot.show(pick(lambda k: x["u_" + k]), ru), "V": boot.show(pick(lambda k: x["v_" + k]), rv), "S": boot.show(pick(lambda k: x["s_" + k])),
            "V_bez_A": boot.show(pick(lambda k: x["va_" + k]), rv), "S_bez_A": boot.show(pick(lambda k: x["sa_" + k])),
            "dV": boot.show(pick(lambda k: dv[k]), rv), "dS": boot.show(pick(lambda k: ds[k])),
            "V_bez_A_minus_cwierc_V": boot.show(pick(lambda k: x["va_" + k] - x["v_" + k] / 4), rv)}
    left = x["zostaje_r"] - x["zostaje_n"]
    out["kopiowanie_bez_A_i_B"] = {"margines": boot.show(left), "ponad_V": boot.show(left - (x["v_r"] - x["v_n"]))}
    return out


def compare(X, h, other, key, boot, down=False):
    """Różnica parowana na tych samych ciągach: H minus inny zestaw, powtórka minus bliźniak. down: szukamy efektu w dół."""
    rows = {m: boot.show((X[m][h][key + "_r"] - X[m][h][key + "_n"] - X[m][other][key + "_r"] + X[m][other][key + "_n"]) * (-1 if down else 1)) for m in METHODS}
    return rows


def stands_out(rows):
    if min(low(r.values()) for r in rows) > 0:
        return "wyróżnia się"
    return "nie wyróżnia się" if any(high(r.values()) <= 0 for r in rows) else "nie wykazano, że się wyróżnia"


def verdicts(X, h, boot, room):
    """Wszystkie zdania o jednym zestawie H, dokładnie według tabel z KRYTERIA-17.md."""
    t = {m: tables(X[m][h], boot) for m in METHODS}

    def get(*keys, kinds=("roznica", "powtorka")):   # Warunek musi zajść w różnicy i w samych powtórkach, dla obu sposobów.
        return [t[m][k][key] for m in METHODS for k in kinds for key in keys]
    uv, s, dv, va = get("U", "V"), get("S"), get("dV"), get("V_bez_A")
    if low([x for r in room.values() for x in r.values()]) < ROOM:
        p1a = "nierozstrzygnięte"
    else:
        p1a = "tak" if low(uv) >= STRONG else "co najmniej słabo" if low(uv) >= WEAK else "nie" if high(uv) < WEAK else "nierozstrzygnięte"
    p1b = "tak" if low(s) >= NATS else "odwrotnie" if high(s) <= -NATS else "nie" if inside(s, NATS) else "nierozstrzygnięte"
    carries = p1a in ("tak", "co najmniej słabo")
    left = [t[m]["kopiowanie_bez_A_i_B"] for m in METHODS]
    to_lose = low([x["margines"] for x in left]) >= ROOM and low([x["ponad_V"] for x in left]) > 0
    if not carries:
        p2 = fate = "nie dotyczy"
    elif low(dv) >= WEAK:
        p2 = "zależy" if to_lose else "nierozstrzygnięte, bo nie wykazano, że bez A i B jest co tracić"
    else:
        p2 = "odwrotnie" if high(dv) <= -WEAK else "nie zależy" if inside(dv, WEAK) and low(va) >= WEAK else "nierozstrzygnięte"
    if carries:
        gone = high(va) < WEAK and high(get("V_bez_A_minus_cwierc_V")) < 0
        fate = ("zostaje" if low(va) >= WEAK else "nierozstrzygnięte" if not gone or not to_lose else
                "znika, a brak H nawet pomaga" if high(va) <= -WEAK else "znika")
    main, mixed = rivals(h)
    against = {"V": {name(o): compare(X, h, o, "v", boot) for o in main}, "S": {name(o): compare(X, h, o, "s", boot, p1b == "odwrotnie") for o in main}}
    twin = get("V", kinds=("blizniak",))
    out = {"werdykt": {
        "P1a": p1a, "P1a_na_tle": stands_out(against["V"].values()) if carries else "nie dotyczy",
        "P1b": p1b, "P1b_na_tle": stands_out(against["S"].values()) if p1b in ("tak", "odwrotnie") else "nie dotyczy",
        "P2": p2, "bez_A": fate,
        "bez_powtorki": "blisko zera" if inside(twin, WEAK) else "działa też poza kopiowaniem" if low(twin) >= WEAK or high(twin) <= -WEAK else "nierozstrzygnięte"},
        "miary": t, "wobec_innych": against}
    if len(h) > 1:
        parts = {x: compare(X, h, (x,), "v", boot) for x in h}
        out["wobec_pojedynczych"] = parts
        out["wobec_par_z_jedna_z_nich"] = {name(o): compare(X, h, o, "v", boot) for o in mixed}
        out["werdykt"]["para"] = "daje więcej niż każda z głowic osobno" if min(low(r.values()) for r in parts.values()) > 0 else "nie wykazano, że daje więcej niż jedna z głowic"
    return out


def judge(raw, draws=None):
    complete(raw)
    boot = Boot(len(raw["powtorka"]["bez_zmian"]["blad"]), draws)
    X = {m: {h: numbers(raw, m, h) for h in (*SINGLE, *PAIRS)} for m in METHODS}
    room = {m: {k: boot.show(X[m][MAIN[0]]["miejsce_" + k]) for k in "uv"} for m in METHODS}
    zero = {h: numbers(raw, ZERO, h, ("powtorka",)) for h in MAIN}
    return {
        "poziom": LEVEL, "ciagi": boot.n, "miejsce": room, "zestawy": {name(h): verdicts(X, h, boot, room) for h in MAIN},
        "tylko_opis": {
            "samo_H": {name(h): {m: {"blad": boot.show(X[m][h]["samo_u"]), "margines": boot.show(X[m][h]["samo_v"])} for m in METHODS} for h in MAIN},
            "S_dla_A_zamiast_H": {m: boot.show(np.array(raw["powtorka"][m]["blad"][name(A + B)]) - np.array(raw["powtorka"][m]["suma"][name(B + A)])) for m in METHODS},
            "zero": {name(h): {"U": boot.show(x["u_r"], x["miejsce_u"]), "V": boot.show(x["v_r"], x["miejsce_v"]), "S": boot.show(x["s_r"]),
                               "V_bez_A": boot.show(x["va_r"], x["miejsce_v"]), "S_bez_A": boot.show(x["sa_r"])} for h, x in zero.items()},
            "P3": {kind: {m: later(raw, kind, m, boot) for m in METHODS} for kind in KINDS}}}


def later(raw, kind, method, boot):
    """P3: wkład późnych głowic przed wyłączeniem B i zmiana po nim, od największej zmiany."""
    before, after = raw[kind]["bez_zmian"]["pozne"], raw[kind][method]["pozne"]
    rows = [{"glowica": h, "przed": float(np.mean(before[h])), "zmiana": boot.show(np.array(after[h]) - np.array(before[h]))} for h in before]
    return sorted(rows, key=lambda r: -abs(r["zmiana"]["wartosc"]))


# Moc testu.

def normal(x):
    return (1 + erf(x / sqrt(2))) / 2


def quantile(p):
    a, b = -10.0, 10.0
    for _ in range(80):
        c = (a + b) / 2
        a, b = (c, b) if normal(c) < p else (a, c)
    return a


class Normal:
    """Przedział z rozkładu normalnego. Zastępuje losowanie tylko przy liczeniu mocy, bo jest tysiące razy szybszy."""
    crit = quantile(1 - LEVEL / 2)

    def show(self, top, bottom=None):
        value, y = top.mean(), top
        if bottom is not None:   # Błąd ilorazu, metoda delta.
            d = bottom.mean()
            value = value / d
            y = (top - value * bottom) / d
        e = self.crit * y.std(ddof=1) / sqrt(len(y))
        return {"wartosc": value, "przedzial": [value - e, value + e]}


def shifted(X, h, share, extra, without):
    """Zmienność ze znanych ciągów, a średnie efekty ustalone: U = V = share, S = extra, V bez A = without. Bliźniaki i S bez A: zero.
    Pozostałe głowice i pary są słabsze o 0,10 miejsca i o 0,10 nata."""
    def moved(v, mean):
        return v - v.mean() + mean
    out = {}
    for m in METHODS:
        out[m] = {}
        for o, x in X[m].items():
            a, b = (share, extra) if o == h else (share - WEAK, extra - NATS)
            ru, rv, y = x["miejsce_u"].mean(), x["miejsce_v"].mean(), dict(x)
            for k, mean in {"u_r": a * ru, "v_r": a * rv, "s_r": b, "va_r": without * rv, "sa_r": 0, **dict.fromkeys(("u_n", "v_n", "s_n", "va_n", "sa_n"), 0)}.items():
                if k in y:
                    y[k] = moved(y[k], mean)
            out[m][o] = y
    return out


def power(raw, n=None, times=400, seed=48):
    """Jak często całe zasady dają dany werdykt, gdy prawdziwy efekt jest znany. Ciągi losujemy ze znanych, ze zwracaniem."""
    n, rng, boot = n or FINAL[-1], np.random.default_rng(seed), Normal()
    X = {m: {h: numbers(raw, m, h) for h in (*SINGLE, *PAIRS)} for m in METHODS}
    size = len(raw["powtorka"]["bez_zmian"]["blad"])
    plans = {"P1a": [(e, 0, 0, e) for e in (0, 0.1, 0.15, 0.25, 0.3, 0.35, 0.4)], "P1b": [(0.4, e, 0, e) for e in (0, 0.1, 0.2, 0.3, 0.4)],
             "P2": [(0.4, 0, 0.4 - e, e) for e in (0, 0.1, 0.15, 0.2)], "bez_A": [(0.4, 0, e, e) for e in (0, 0.05, 0.1, 0.15, 0.2)],
             "P1a_na_tle": [(0.4, 0, 0, 0.1)], "P1b_na_tle": [(0.4, 0.4, 0, 0.1)]}
    out = {}
    for h in MAIN:
        for key, plan in plans.items():
            for share, extra, without, shown in plan:
                Y, found = shifted(X, h, share, extra, without), {}
                for _ in range(times):
                    pick = rng.integers(0, size, n)
                    Z = {m: {o: {k: v[pick] for k, v in x.items()} for o, x in Y[m].items()} for m in METHODS}
                    room = {m: {k: boot.show(Z[m][h]["miejsce_" + k]) for k in "uv"} for m in METHODS}
                    v = verdicts(Z, h, boot, room)["werdykt"][key]
                    found[v] = found.get(v, 0) + 1
                out.setdefault(name(h), {}).setdefault(key, {})[str(shown)] = {k: c / times for k, c in sorted(found.items(), key=lambda x: -x[1])}
    return out


# Zamrożenie i polecenia.

def git(*args):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"Nie mogę sprawdzić zamrożenia: git {args[0]} zwrócił błąd.")
    return r.stdout.strip()


def code_digest():
    """Jedna suma dla plików pomiaru. Końce wierszy Windows nie zmieniają wyniku."""
    h = sha256()
    for file in CODE:
        h.update(file.encode() + b"\0" + (ROOT / file).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def rules_digest():
    """Suma treści zasad. Końce wierszy Windows nie zmieniają wyniku."""
    return sha256(RULES.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def same_version(saved, now, what):
    """Kod i zasady muszą być te same od pierwszego otwarcia ciągów do oceny."""
    for key, title in (("kod", "Kod"), ("zasady", "Zasady")):
        if saved.get(key) != now[key]:
            sys.exit(f"{title}: inna wersja niż ta, z którą powstał {what}. Przerywam.")


def frozen(checked):
    """Commit z zamrożonymi zasadami. Odmów, gdy cokolwiek różni się od wersji zapisanej i wypchniętej."""
    rules = RULES.read_text("utf-8")
    if any(s not in rules for key, s in checked.items() if key != "zasady"):
        sys.exit("Kod albo ciągi różnią się od zamrożonych w KRYTERIA-17.md.")
    if re.search("szkic|do uzupełnienia", rules, re.I):
        sys.exit("KRYTERIA-17.md to jeszcze szkic.")
    files = [str(RULES), *(str(ROOT / f) for f in CODE)]
    if git("status", "--porcelain", "--", *files):
        sys.exit("Zasady albo kod mają zmiany bez commita.")
    commit = git("log", "-1", "--format=%H", "--", str(RULES))
    if not commit or not git("branch", "-r", "--contains", commit):
        sys.exit("Zasady nie są jeszcze zapisane i wypchnięte.")
    return commit


def opening(checked, commit):
    """Dopisz otwarcie nowych ciągów i zwróć gotową część pomiaru. Odmów, gdy poprzednie starty miały inny kod albo inne zasady."""
    if not STARTS.exists() and (PART.exists() or git("log", "--all", "--format=%H", "--", str(STARTS))):
        sys.exit("Nowe ciągi były już otwierane, ale brakuje zapisu startów. Przywróć wynik-17-starty.json.")
    starts = json.loads(STARTS.read_text("utf-8")) if STARTS.exists() else []
    for x in starts:
        same_version(x, checked, "wcześniejszy start")
    part = json.loads(PART.read_text("utf-8")) if PART.exists() else {}
    if part:
        same_version(part, checked, "zapis części pomiaru")
    raw = part.get("dane", {})
    starts.append({"czas_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kod": checked["kod"], "zasady": checked["zasady"],
                   "commit_kryteriow": commit, "gotowe_ciagi": len(raw["powtorka"]["bez_zmian"]["blad"]) if raw else 0})
    write(STARTS, starts)
    return starts, raw


def grade():
    """Ocena zapisanych surowych wyników tą samą wersją kodu i zasad, z którą zrobiono pomiar."""
    raw, now = json.loads(RAW.read_text("utf-8")), {"kod": code_digest(), "zasady": rules_digest()}
    same_version(raw["sumy"], now, "surowy wynik")
    for x in raw["starty"]:
        same_version(x, now, "start pomiaru")
    frozen(raw["sumy"])
    complete(raw["dane"], FINAL[-1])
    return {"suma_surowych": sha256(RAW.read_bytes().replace(b"\r\n", b"\n")).hexdigest(), **{"suma_" + k: v for k, v in now.items()}, **judge(raw["dane"])}


def short(result):
    for h, r in result["zestawy"].items():
        print(h, json.dumps(r["werdykt"], ensure_ascii=False))
        for m, t in r["miary"].items():
            for k in ("roznica", "powtorka", "blizniak"):
                print(f"   {m:8}{k:9}", "  ".join(f"{key} {x['wartosc']:.3f} [{x['przedzial'][0]:.3f}, {x['przedzial'][1]:.3f}]" for key, x in t[k].items() if "cwierc" not in key))
            print("   ", {k: [round(q, 3) for q in x["przedzial"]] for k, x in t["kopiowanie_bez_A_i_B"].items()})


def trial():
    """Ocena i moc z zapisanej próby na znanych ciągach."""
    saved = json.loads(TRIAL.read_text("utf-8"))
    result, chance = judge(saved["dane"]), power(saved["dane"])
    write(POWER, {"opis": "Znane ciągi, ziarno 31. To próba kodu i mocy, a nie wynik.", "ciagi": KNOWN[-1], "kod_proby": saved["kod"], "kod_oceny": code_digest(),
                  "sekundy_proby": saved["sekundy"], "moc_na_256_ciagach": chance, "ocena": result})
    short(result)
    for h, x in chance.items():
        for key, rows in x.items():
            print(h, key, json.dumps(rows, ensure_ascii=False))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "ocena":
        result = grade()
        write(VERDICT, result)
        return short(result)
    if mode == "moc":
        return trial()
    if mode not in ("proba", "sumy", "pomiar"):
        sys.exit(__doc__)
    folder = fetch()
    files = {f: _digest(folder / f) for f in FILES}
    if files != FILES:
        sys.exit("Pliki modelu mają inne sumy niż oczekiwane.")
    model = Model.load(folder)
    if mode == "sumy":
        return print(json.dumps({**sums(model), "kod": code_digest()}, indent=1))
    if mode == "proba":
        started, code = time.time(), code_digest()
        raw = measure(model, *material(model, KNOWN), fit_means(model))
        if code != code_digest():
            sys.exit("Kod zmienił się w trakcie próby. Nie zapisuję.")
        write(TRIAL, {"opis": "Próba na znanych ciągach, ziarno 31. Układ jak w wynik-17-surowy.json. To nie jest wynik.", "kod": code,
                      "sekundy": round(time.time() - started), "dane": raw})
        return trial()
    if RAW.exists():
        sys.exit("Pomiar już był. Nowe ciągi otwieramy tylko raz.")
    checked = {**sums(model), "kod": code_digest(), "zasady": rules_digest()}
    starts, raw = opening(checked, frozen(checked))
    started = time.time()
    raw = measure(model, *material(model, FINAL), fit_means(model), raw, lambda r: write(PART, {"kod": checked["kod"], "zasady": checked["zasady"], "dane": r}))
    write(RAW, {"opis": "Każda lista ma jedną liczbę dla każdego ciągu. Klucze: rodzaj ciągów, sposób wyłączania, miara, zestaw. Miary opisuje KRYTERIA-17.md.",
                "sumy": checked, "commit_kryteriow": starts[-1]["commit_kryteriow"], "starty": starts, "rewizja_modelu": REVISION, "pliki_modelu": files,
                "numpy": np.__version__, "sekundy_ostatniego_startu": round(time.time() - started), "dane": raw})
    PART.unlink()
    print("Zapisano surowe wyniki. Ocena: glowice_17.py ocena")


if __name__ == "__main__":
    main()
