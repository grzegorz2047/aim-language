"""Czy 18/8 i 17/8 są zapasem w obwodzie kopiującym SmolLM2? Zasady i progi: KRYTERIA-18-8.md.

    python research/debugger/checks/glowica_18_8.py narzedzie   sprawdzenie na ciągach roboczych, bez 18/8
    python research/debugger/checks/glowica_18_8.py sumy        SHA-256 nowych ciągów i kodu
    python research/debugger/checks/glowica_18_8.py pomiar      jeden pomiar na nowych ciągach
    python research/debugger/checks/glowica_18_8.py ocena       werdykty z zapisanych surowych wyników
"""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from netdbg.batch import Batch
from netdbg.model import FILES, REVISION, Model, _digest, fetch, parse_piece, scale

HERE = Path(__file__).resolve().parent
RULES, RAW, VERDICT = HERE / "KRYTERIA-18-8.md", HERE / "wynik-18-8-surowy.json", HERE / "wynik-18-8.json"
STARTS = HERE / "wynik-18-8-starty.json"   # Każde otwarcie nowych ciągów zostawia tu ślad.
CODE = ("checks/glowica_18_8.py", "netdbg/batch.py", "netdbg/model.py")
START, HALF, FIT, FINAL = 0, 32, (1, 32), (31, 256)
A, B = ("L16.H0",), ("L17.H3", "L18.H6", "L18.H7")
C = A + B
MAIN, SPARE = "L18.H8", "L17.H8"


def outside(*layers):
    """Głowice wskazanych warstw spoza obwodu C."""
    return tuple(f"L{l}.H{h}" for l in layers for h in range(9) if f"L{l}.H{h}" not in C)


JOIN, SWAP = outside(17, 18), outside(16, 17)   # T1 i T2: 18/8 oraz 14 innych. T3: 17/8 oraz 15 innych.
METHODS = ("srednia", "zero")


def name(heads):
    return "+".join(heads)


def sets():
    """Wszystkie mierzone zestawy, w stałej kolejności i bez powtórzeń."""
    every = [A, B, C, *((x,) for x in sorted({*JOIN, *SWAP})), *(B + (x,) for x in JOIN), *(C + (x,) for x in JOIN),
             *(A + (x,) for x in SWAP)]
    return {name(s): s for s in every}


def repeated(model, seed, n):
    """Ta sama definicja co w research/puzzle/dane.py: znak początku, 32 różne słowa i te same 32 słowa jeszcze raz."""
    vocab = model.tokenizer.get_vocab()
    words = np.array(sorted(i for w, i in vocab.items() if re.fullmatch("Ġ[a-z]{3,}", w)))
    rng = np.random.default_rng(seed)
    s = np.stack([rng.choice(words, HALF, replace=False) for _ in range(n)])
    return np.concatenate([np.full((n, 1), START), s, s], 1)


def digest(ids):
    return sha256(np.asarray(ids, "<i8").tobytes()).hexdigest()


def code_digest():
    """Jedna suma dla plików pomiaru. Końce wierszy Windows nie zmieniają wyniku."""
    h = sha256()
    for file in CODE:
        h.update(file.encode() + b"\0" + (ROOT / file).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def places(ids, half):
    """Miejsca, w których przewidujemy słowa od 2. do 32. danej połowy: (tekst, słowo, następne słowo)."""
    i = np.arange(1, HALF) + half * HALF
    b, i = np.repeat(np.arange(len(ids)), len(i)), np.tile(i, len(ids))
    return b, i, ids[b, i + 1]


def errors(batch, x, where, n):
    """Średni błąd każdego tekstu."""
    return batch.loss(x, where).reshape(n, -1).mean(1)


def lead(batch, x, where, n):
    """Logit właściwego słowa ponad średnią wszystkich słów. Niezależne głowice dodają się tu prawie wprost."""
    b, i, target = where
    y = (x[b, i] * scale(x[b, i], batch.cfg.eps)[:, None] * batch.m.norm).astype(np.float64)
    d = batch.m.emb[target] - batch.m.emb.mean(0, dtype=np.float64)
    return np.einsum("nd,nd->n", y, d).reshape(n, -1).mean(1)


def gaze(rows, ids, heads, title):
    """Zapisz, na co patrzą głowice w miejscach pomiaru. Suma pięciu kolumn to 1."""
    i = np.arange(1, HALF) + HALF

    def see(layer, a):
        for p in map(parse_piece, heads):
            if p.layer == layer:
                w = a[:, p.index, i]
                pick = {"poprzednie słowo": i - 1, "słowo po wcześniejszym wystąpieniu": i - HALF + 1,
                        "to samo słowo wcześniej": i - HALF, "początek": np.zeros_like(i)}
                got = {k: w[:, np.arange(len(i)), j].mean(1).astype(float) for k, j in pick.items()}
                got["reszta"] = 1 - sum(got.values())
                for k, v in got.items():
                    rows.setdefault(title, {}).setdefault(str(p), {}).setdefault(k, []).extend(np.round(v, 6).tolist())
    return see


def measure(model, ids, todo, means, watch=None, chunk=32, log=print):
    """Średni błąd w powtórce dla każdego ciągu, zestawu i sposobu wyłączenia. watch zbiera uwagę."""
    def empty():
        return {k: {m: [] for m in METHODS} for k in todo}
    batch, raw = Batch(model), {"bez_zmian": [], "pierwsza_polowa": [], "zestawy": empty(),
                                "logit": {"bez_zmian": [], "zestawy": empty()}}
    started = time.time()
    for a in range(0, len(ids), chunk):
        part = ids[a:a + chunk]
        see = gaze(watch, part, (*C, SPARE, MAIN), "bez zmian") if watch is not None else None
        clean = batch.clean(part, see)
        first, second = places(part, 0), places(part, 1)
        raw["pierwsza_polowa"] += errors(batch, clean.last, first, len(part)).tolist()
        raw["bez_zmian"] += errors(batch, clean.last, second, len(part)).tolist()
        raw["logit"]["bez_zmian"] += lead(batch, clean.last, second, len(part)).tolist()
        for key, heads in todo.items():
            off = {parse_piece(h): means[h] for h in heads}
            for method in METHODS:
                see = None
                if watch is not None and method == "srednia" and key in (name(A), name(B)):
                    see = gaze(watch, part, (SPARE,) if key == name(A) else (MAIN,), f"bez {key}")
                x = batch.run(clean, off if method == "srednia" else dict.fromkeys(off), see)
                raw["zestawy"][key][method] += errors(batch, x, second, len(part)).tolist()
                raw["logit"]["zestawy"][key][method] += lead(batch, x, second, len(part)).tolist()
        log(f"{a + len(part)} z {len(ids)} ciągów, {time.time() - started:.0f} s", flush=True)
    return raw


def fit_means(model):
    """Średni wynik głowicy dla pozycji, policzony na ciągach roboczych."""
    ids = repeated(model, *FIT)
    clean = Batch(model).clean(ids)
    return ids, {f"L{l}.H{h}": clean.z[l][:, h].mean(0) for l in (16, 17, 18) for h in range(9)}


# Ocena. Korzysta wyłącznie z zapisanych surowych liczb.

def complete(raw, n=None):
    """Przerwij, gdy czegokolwiek brakuje. Brak pomiaru nie może udawać wyniku."""
    if set(raw["zestawy"]) != set(sets()) or set(raw["logit"]["zestawy"]) != set(sets()):
        raise ValueError("Surowe wyniki mają inną listę zestawów.")
    lists = [raw["bez_zmian"], raw["pierwsza_polowa"], raw["logit"]["bez_zmian"],
             *(x[m] for part in (raw, raw["logit"]) for x in part["zestawy"].values() for m in METHODS)]
    n = n or len(lists[0])
    if n < 2 or any(len(x) != n for x in lists) or not all(np.isfinite(np.array(x, float)).all() for x in lists):
        raise ValueError("Surowe wyniki są niepełne.")


def judge(raw, method="srednia", draws=10_000, seed=5):
    complete(raw)
    base, first = np.array(raw["bez_zmian"]), np.array(raw["pierwsza_polowa"])
    n = len(base)
    rng = np.random.default_rng(seed)
    weights = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(draws)]) / n
    D = {k: np.array(v[method]) - base for k, v in raw["zestawy"].items()}   # Szkoda dla każdego ciągu.

    def show(values):
        draw = weights @ values
        return {"wartosc": float(values.mean()), "przedzial": [float(q) for q in np.percentile(draw, [2.5, 97.5])]}

    def ratio(top, bottom):
        draw = (weights @ top) / (weights @ bottom)
        return {"wartosc": float(top.mean() / bottom.mean()), "przedzial": [float(q) for q in np.percentile(draw, [2.5, 97.5])]}

    def share(old, room, title):
        """T1 i T2: ile z miejsca `room` zabiera dołączona głowica i czy robi to mocniej niż 14 innych."""
        E = {x: D[name(old + (x,))] - D[name(old)] for x in JOIN}
        r = {"E": show(E[MAIN]), "mianownik": show(room), "udzial": ratio(E[MAIN], room),
             "E_innych": {x: float(e.mean()) for x, e in E.items() if x != MAIN}}
        low, high = r["udzial"]["przedzial"]
        r["najmocniejsza"] = r["E"]["wartosc"] > max(r["E_innych"].values())
        r["werdykt"] = ("nierozstrzygnięte" if r["mianownik"]["przedzial"][0] < 0.3 else
                        "tak" if low >= 0.25 and r["najmocniejsza"] else
                        "nie" if high < 0.10 else "częściowo albo nierozstrzygnięte")
        return title, r

    gain = first - base
    out = {"wylaczanie": method, "ciagi": n, "G": show(gain), "D": {k: show(v) for k, v in D.items()}}
    out.update([share(B, D[name(C)] - D[name(B)], "T1"), share(C, gain - D[name(C)], "T2")])
    extra = show(D[name(B + (MAIN,))] - D[name(B)] - D[MAIN])
    out["T1"]["E1_minus_D"] = extra
    out["T1"]["zapas"] = out["T1"]["werdykt"] == "tak" and extra["przedzial"][0] > 0
    E = {x: D[name(A + (x,))] - D[name(A)] - D[x] for x in SWAP}
    r = {"E": show(E[SPARE]), "E_innych": {x: float(e.mean()) for x, e in E.items() if x != SPARE}}
    r["najmocniejsza"] = r["E"]["wartosc"] > max(r["E_innych"].values())
    r["werdykt"] = "tak" if r["E"]["przedzial"][0] >= 0.5 and r["najmocniejsza"] else "niepotwierdzone"
    # Opis bez progów: o ile spada logit właściwego słowa ponad średnią. Dodatnie „ponad sumę” znaczy to samo co wyżej.
    L = {k: np.array(raw["logit"]["bez_zmian"]) - np.array(v[method]) for k, v in raw["logit"]["zestawy"].items()}
    out["opis_logit"] = {
        "D": {name(s): show(L[name(s)]) for s in (A, B, C, (MAIN,), (SPARE,))},
        "E1": show(L[name(B + (MAIN,))] - L[name(B)]), "E1_minus_D": show(L[name(B + (MAIN,))] - L[name(B)] - L[MAIN]),
        "E2": show(L[name(C + (MAIN,))] - L[name(C)]), "E3": show(L[name(A + (SPARE,))] - L[name(A)] - L[SPARE])}
    if method != "srednia":   # Ocenę daje tylko wyłączenie średnią.
        for t in (out["T1"], out["T2"], r):
            for key in ("werdykt", "zapas"):
                t.pop(key, None)
        out["tylko_opis"] = True
    return {**out, "T3": r}


def write(path, value):
    """Zapisz w całości albo wcale."""
    part = path.with_suffix(".part")
    part.write_text(json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    part.replace(path)


def git(*args):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"Nie mogę sprawdzić zamrożenia: git {args[0]} zwrócił błąd.")
    return r.stdout.strip()


def frozen(sums):
    """Commit z zamrożonymi zasadami. Odmów, gdy cokolwiek różni się od wersji zapisanej i wypchniętej."""
    rules = RULES.read_text("utf-8")
    if any(s not in rules for s in sums.values()):
        sys.exit("Kod albo ciągi różnią się od zamrożonych w KRYTERIA-18-8.md.")
    files = [str(RULES), *(str(ROOT / f) for f in CODE)]
    if git("status", "--porcelain", "--", *files):
        sys.exit("Zasady albo kod mają zmiany bez commita.")
    commit = git("log", "-1", "--format=%H", "--", str(RULES))
    if not commit or not git("branch", "-r", "--contains", commit):
        sys.exit("Zasady nie są jeszcze zapisane i wypchnięte.")
    return commit


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "ocena":
        raw = json.loads(RAW.read_text("utf-8"))
        if raw["sumy"]["kod"] != code_digest():
            sys.exit("Kod oceny jest inny niż przy pomiarze. Nie oceniam.")
        frozen(raw["sumy"])
        complete(raw, FINAL[1])
        result = {"suma_surowych": sha256(RAW.read_bytes().replace(b"\r\n", b"\n")).hexdigest(), "suma_kodu": code_digest(),
                  **{m: judge(raw, m) for m in METHODS}}
        result["uwaga"] = {t: {h: {k: round(float(np.mean(v)), 4) for k, v in r.items()} for h, r in rows.items()}
                           for t, rows in raw["uwaga"].items()}
        write(VERDICT, result)
        for t in ("T1", "T2", "T3"):
            print(t, json.dumps({k: v for k, v in result["srednia"][t].items() if k != "E_innych"}, ensure_ascii=False))
        return
    if mode not in ("narzedzie", "sumy", "pomiar"):
        sys.exit(__doc__)
    folder = fetch()
    model = Model.load(folder)
    if mode == "sumy":
        return print("ciągi robocze:", digest(repeated(model, *FIT)), "\nnowe ciągi:   ", digest(repeated(model, *FINAL)),
                     "\nkod:          ", code_digest())
    fit, means = fit_means(model)
    if mode == "narzedzie":
        raw = measure(model, fit, {k: v for k, v in sets().items() if v in (A, B, C)}, means)
        base = np.mean(raw["bez_zmian"])
        print("G", np.mean(raw["pierwsza_polowa"]) - base)
        return print(*(f"D({k}), {m}: {np.mean(v[m]) - base:.3f}" for k, v in raw["zestawy"].items() for m in METHODS), sep="\n")
    if RAW.exists():
        sys.exit("Pomiar już był. Nowe ciągi otwieramy tylko raz.")
    files = {f: _digest(folder / f) for f in FILES}
    if files != FILES:
        sys.exit("Pliki modelu mają inne sumy niż oczekiwane.")
    ids = repeated(model, *FINAL)
    sums = {"ciagi_robocze": digest(fit), "nowe_ciagi": digest(ids), "kod": code_digest()}
    commit = frozen(sums)
    starts = json.loads(STARTS.read_text("utf-8")) if STARTS.exists() else []
    if any(x["kod"] != sums["kod"] for x in starts):
        sys.exit("Nowe ciągi otwarto już innym kodem. Nie mierzę.")
    starts.append({"czas_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kod": sums["kod"], "commit_kryteriow": commit})
    write(STARTS, starts)
    watch, started = {}, time.time()
    raw = measure(model, ids, sets(), means, watch)
    write(RAW, {"opis": "Każda lista ma jedną liczbę dla każdego ciągu, w kolejności repeated(). bez_zmian, pierwsza_polowa i zestawy: "
                        "średni błąd w natach dla słów od 2. do 32. połowy (zestawy: w powtórce). logit: średni logit właściwego "
                        "słowa ponad średnią wszystkich słów w tych samych miejscach.",
                "sumy": sums, "commit_kryteriow": commit, "starty": starts, "rewizja_modelu": REVISION, "pliki_modelu": files,
                "numpy": np.__version__, "sekundy": round(time.time() - started), **raw, "uwaga": watch})
    print("Zapisano surowe wyniki. Ocena: glowica_18_8.py ocena")


if __name__ == "__main__":
    main()
