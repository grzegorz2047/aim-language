"""Czy 17/4 i 17/5 to równoległa droga kopiowania obok 17/3, 18/6 i 18/7? Zasady i progi: KRYTERIA-17.md.

    python research/debugger/checks/glowice_17.py proba     znane ciągi (ziarno 31): sprawdzenie kodu i moc testu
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
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]
from glowica_18_8 import HALF, START, digest, git, name, places, repeated, write
from netdbg.batch import Batch
from netdbg.model import FILES, REVISION, Model, _digest, fetch, parse_piece, scale

RULES, RAW, VERDICT = HERE / "KRYTERIA-17.md", HERE / "wynik-17-surowy.json", HERE / "wynik-17.json"
STARTS, PART, POWER = HERE / "wynik-17-starty.json", HERE / "wynik-17-surowy.czesc", HERE / "proba-17.json"
CODE = ("checks/glowice_17.py", "checks/glowica_18_8.py", "netdbg/batch.py", "netdbg/model.py")

A, B = ("L16.H0",), ("L17.H3", "L18.H6", "L18.H7")
FREE = tuple(f"L17.H{h}" for h in range(9) if h != 3)   # Warstwa 17 poza B.
SINGLE, PAIRS = tuple((h,) for h in FREE), tuple(combinations(FREE, 2))
MAIN = (("L17.H4",), ("L17.H5",), ("L17.H4", "L17.H5"))
LAYERS, HEADS, LATE = 30, 9, 19   # Dopiero od tej warstwy głowica może zareagować na wyłączenie B.
KINDS, METHODS, ZERO = ("powtorka", "bez_powtorki"), ("srednia", "dawca"), "zero"

# Ziarna: (ciągi z powtórką, inna pierwsza połowa bliźniaka, ciągi dawców, inna połowa dawców, przydział dawców, liczba ciągów)
FIT, KNOWN, FINAL = (1, 35, 32), (31, 36, 37, 38, 39, 64), (41, 47, 43, 44, 45, 256)
BOOT, DRAWS = 46, 20_000
STRONG, WEAK, NATS, ROOM = 0.25, 0.10, 0.10, 0.3
LEVEL = 0.05 / 9   # Trzy zestawy H razy trzy werdykty: P1a, P1b i P2.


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
    for kind in KINDS:
        methods = {*METHODS, *({ZERO} if kind == "powtorka" else ())}
        if set(raw[kind]) != {"bez_zmian", *methods}:
            raise ValueError("Surowe wyniki mają inną listę sposobów wyłączania.")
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
                    "ua_" + k: E[name(A + B + h)] - E[name(A + B)]}
        if k == "r":
            out |= {"miejsce_u": E[name(A + B)] - E[name(B)], "miejsce_v": M[name(B)] - M[name(A + B)],
                    "samo_u": E[name(h)] - np.array(raw[kind]["bez_zmian"]["blad"]), "samo_v": np.array(raw[kind]["bez_zmian"]["margines"]) - M[name(h)]}
    return out


class Boot:
    """Losowanie całych ciągów. Bliźniak, dawca i wszystkie zestawy jednego ciągu idą zawsze razem."""

    def __init__(self, n, draws=DRAWS, seed=BOOT):
        rng = np.random.default_rng(seed)
        self.w = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(draws)]) / n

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


def rivals(h):
    """Z kim porównujemy H. Pary z dokładnie jedną z głowic 17/4 i 17/5 podajemy osobno."""
    if len(h) == 1:
        return [x for x in SINGLE if x not in MAIN], []
    rest = [x for x in PAIRS if x != h]
    return [x for x in rest if not set(x) & set(h)], [x for x in rest if set(x) & set(h)]


def judge(raw, draws=DRAWS):
    complete(raw)
    boot = Boot(len(raw["powtorka"]["bez_zmian"]["blad"]), draws)
    X = {m: {h: numbers(raw, m, h) for h in (*SINGLE, *PAIRS)} for m in METHODS}
    room = {m: {k: boot.show(X[m][MAIN[0]]["miejsce_" + k]) for k in "uv"} for m in METHODS}
    enough = low([x for r in room.values() for x in r.values()]) >= ROOM
    out = {"poziom": LEVEL, "ciagi": boot.w.shape[1], "miejsce": room, "zestawy": {}}
    for h in MAIN:
        r = {"miary": {}}
        for m in METHODS:
            x = X[m][h]
            ru, rv = x["miejsce_u"], x["miejsce_v"]
            r["miary"][m] = {
                "U": boot.show(x["u_r"] - x["u_n"], ru), "V": boot.show(x["v_r"] - x["v_n"], rv), "S": boot.show(x["s_r"] - x["s_n"]),
                "V_bez_A": boot.show(x["va_r"] - x["va_n"], rv), "S_bez_A": boot.show(x["sa_r"] - x["sa_n"]),
                "dV": boot.show(x["v_r"] - x["v_n"] - x["va_r"] + x["va_n"], rv), "dS": boot.show(x["s_r"] - x["s_n"] - x["sa_r"] + x["sa_n"]),
                "tylko_powtorka": {"U": boot.show(x["u_r"], ru), "V": boot.show(x["v_r"], rv), "S": boot.show(x["s_r"])},
                "tylko_bez_powtorki": {"U": boot.show(x["u_n"], ru), "V": boot.show(x["v_n"], rv), "S": boot.show(x["s_n"])},
                "samo_H": {"blad": boot.show(x["samo_u"]), "margines": boot.show(x["samo_v"])}}

        def over(others, key):   # Różnica parowana: H minus inny zestaw, na tych samych ciągach.
            return {name(o): {m: boot.show(X[m][h][key + "_r"] - X[m][h][key + "_n"] - X[m][o][key + "_r"] + X[m][o][key + "_n"]) for m in METHODS} for o in others}
        main, mixed = rivals(h)
        r["wobec_innych"] = {k: over(main, k) for k in "vs"}
        r["wobec_par_z_jedna_z_nich"] = {k: over(mixed, k) for k in "vs"}
        best = {k: low([x[m] for x in r["wobec_innych"][k].values() for m in METHODS]) > 0 for k in "vs"}
        get = lambda *keys: [r["miary"][m][k] for m in METHODS for k in keys]
        uv, s = get("U", "V"), get("S")
        a = ("nierozstrzygnięte" if not enough else "tak" if low(uv) >= STRONG else "słabo" if low(uv) >= WEAK else
             "nie" if high(uv) < WEAK else "nierozstrzygnięte")
        b = "tak" if low(s) >= NATS else "odwrotnie" if high(s) <= -NATS else "nie" if low(s) > -NATS and high(s) < NATS else "nierozstrzygnięte"
        if a in ("tak", "słabo"):
            dv = get("dV")
            p2 = "zależy" if low(dv) >= WEAK else "nie zależy" if low(dv) > -WEAK and high(dv) < WEAK else "nierozstrzygnięte"
            gone = p2 == "zależy" and low(get("V_bez_A")) > -WEAK and high(get("V_bez_A")) < WEAK
        else:
            p2, gone = "nie dotyczy", False
        still = [r["miary"][m]["tylko_bez_powtorki"]["V"] for m in METHODS]
        ds = get("dS")
        r["werdykt"] = {"P1a": a, "P1a_wyroznia_sie": best["v"], "P1b": b, "P1b_wyroznia_sie": best["s"], "P2": p2, "P2_znika": gone,
                        "P2_ponad_sume": "zależy" if low(ds) >= NATS else "nie zależy" if low(ds) > -NATS and high(ds) < NATS else "nierozstrzygnięte",
                        "bez_powtorki_blisko_zera": low(still) > -WEAK and high(still) < WEAK}
        out["zestawy"][name(h)] = r
    out["wzorzec_A"] = {m: boot.show(np.array(raw["powtorka"][m]["blad"][name(A + B)]) - np.array(raw["powtorka"][m]["suma"][name(B + A)])) for m in METHODS}
    zero = {h: numbers(raw, ZERO, h, ("powtorka",)) for h in MAIN}
    out["zero_tylko_opis"] = {name(h): {"U": boot.show(x["u_r"], x["miejsce_u"]), "V": boot.show(x["v_r"], x["miejsce_v"]), "S": boot.show(x["s_r"]),
                                        "V_bez_A": boot.show(x["va_r"], x["miejsce_v"]), "S_bez_A": boot.show(x["sa_r"])} for h, x in zero.items()}
    out["P3_tylko_opis"] = {kind: {m: later(raw, kind, m, boot) for m in METHODS} for kind in KINDS}
    return out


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


def power(raw, n=FINAL[-1]):
    """Szansa przejścia jednego warunku na n ciągach, ze zmienności znanych ciągów. Większy z dwóch błędów (średnia, dawca)."""
    crit = quantile(1 - LEVEL / 2)
    out = {}
    for h in MAIN:
        X = [numbers(raw, m, h) for m in METHODS]

        def error(make, bottom=None):
            worst = 0
            for x in X:
                y, d = make(x), 1.0
                if bottom:
                    d = x[bottom].mean()
                    y = y - y.mean() / d * x[bottom]   # Błąd ilorazu, metoda delta.
                worst = max(worst, y.std(ddof=1) / sqrt(n) / abs(d))
            return worst
        rows = {"U": (error(lambda x: x["u_r"] - x["u_n"], "miejsce_u"), STRONG, WEAK), "V": (error(lambda x: x["v_r"] - x["v_n"], "miejsce_v"), STRONG, WEAK),
                "S": (error(lambda x: x["s_r"] - x["s_n"]), NATS, NATS), "dS": (error(lambda x: x["s_r"] - x["s_n"] - x["sa_r"] + x["sa_n"]), NATS, NATS),
                "dV": (error(lambda x: x["v_r"] - x["v_n"] - x["va_r"] + x["va_n"], "miejsce_v"), WEAK, WEAK)}
        out[name(h)] = {k: {"blad_standardowy": e, "prog_tak": yes, "szansa_tak_gdy_efekt_rowny_progowi": normal(-crit),
                            "szansa_wykryc_ze_nie_zero_gdy_efekt_rowny_progowi": normal(yes / e - crit),
                            "efekt_dajacy_tak_w_80_proc": yes + (crit + quantile(0.8)) * e,
                            "szansa_nie_gdy_efekt_zero": (normal(no / e - crit) if k in "UV" else 2 * normal(no / e - crit) - 1)} for k, (e, yes, no) in rows.items()}
    return out


# Zamrożenie i polecenia.

def code_digest():
    """Jedna suma dla plików pomiaru. Końce wierszy Windows nie zmieniają wyniku."""
    h = sha256()
    for file in CODE:
        h.update(file.encode() + b"\0" + (ROOT / file).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def frozen(values):
    """Commit z zamrożonymi zasadami. Odmów, gdy cokolwiek różni się od wersji zapisanej i wypchniętej."""
    rules = RULES.read_text("utf-8")
    if any(s not in rules for s in values):
        sys.exit("Kod albo ciągi różnią się od zamrożonych w KRYTERIA-17.md.")
    files = [str(RULES), *(str(ROOT / f) for f in CODE)]
    if git("status", "--porcelain", "--", *files):
        sys.exit("Zasady albo kod mają zmiany bez commita.")
    commit = git("log", "-1", "--format=%H", "--", str(RULES))
    if not commit or not git("branch", "-r", "--contains", commit):
        sys.exit("Zasady nie są jeszcze zapisane i wypchnięte.")
    return commit


def short(result):
    for h, r in result["zestawy"].items():
        print(h, json.dumps(r["werdykt"], ensure_ascii=False))
        for m, x in r["miary"].items():
            print("  ", m, "  ".join(f"{k} {x[k]['wartosc']:.3f} [{x[k]['przedzial'][0]:.3f}, {x[k]['przedzial'][1]:.3f}]" for k in ("U", "V", "S", "V_bez_A", "S_bez_A", "dV", "dS")))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "ocena":
        raw = json.loads(RAW.read_text("utf-8"))
        if raw["sumy"]["kod"] != code_digest():
            sys.exit("Kod oceny jest inny niż przy pomiarze. Nie oceniam.")
        frozen(raw["sumy"].values())
        complete(raw["dane"], FINAL[-1])
        result = {"suma_surowych": sha256(RAW.read_bytes().replace(b"\r\n", b"\n")).hexdigest(), "suma_kodu": code_digest(), **judge(raw["dane"])}
        write(VERDICT, result)
        return short(result)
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
        started = time.time()
        raw = measure(model, *material(model, KNOWN), fit_means(model))
        result = judge(raw)
        write(POWER, {"opis": "Znane ciągi, ziarno 31. To próba kodu i mocy, a nie wynik.", "ciagi": KNOWN[-1], "kod": code_digest(),
                      "sekundy": round(time.time() - started), "moc_na_256_ciagach": power(raw), "ocena": result})
        short(result)
        return print(json.dumps(power(raw), indent=1))
    if RAW.exists():
        sys.exit("Pomiar już był. Nowe ciągi otwieramy tylko raz.")
    checked = {**sums(model), "kod": code_digest()}
    commit = frozen(checked.values())
    starts = json.loads(STARTS.read_text("utf-8")) if STARTS.exists() else []
    if any(x["kod"] != checked["kod"] for x in starts):
        sys.exit("Nowe ciągi otwarto już innym kodem. Nie mierzę.")
    raw = json.loads(PART.read_text("utf-8")) if PART.exists() else {}
    if raw and raw["kod"] != checked["kod"]:
        sys.exit("Część pomiaru powstała innym kodem. Nie mierzę.")
    raw = raw.get("dane", {})
    starts.append({"czas_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kod": checked["kod"], "commit_kryteriow": commit,
                   "gotowe_ciagi": len(raw["powtorka"]["bez_zmian"]["blad"]) if raw else 0})
    write(STARTS, starts)
    started = time.time()
    raw = measure(model, *material(model, FINAL), fit_means(model), raw, lambda r: write(PART, {"kod": checked["kod"], "dane": r}))
    write(RAW, {"opis": "Każda lista ma jedną liczbę dla każdego ciągu. Klucze: rodzaj ciągów, sposób wyłączania, miara, zestaw. Miary opisuje KRYTERIA-17.md.",
                "sumy": checked, "commit_kryteriow": commit, "starty": starts, "rewizja_modelu": REVISION, "pliki_modelu": files,
                "numpy": np.__version__, "sekundy_ostatniego_startu": round(time.time() - started), "dane": raw})
    PART.unlink()
    print("Zapisano surowe wyniki. Ocena: glowice_17.py ocena")


if __name__ == "__main__":
    main()
