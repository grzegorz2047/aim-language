"""Test A: czy to samo słowo innym głosem wygląda w środku modelu podobnie.

python pomiar_a.py cechy  KATALOG_POBRANYCH KATALOG_ROBOCZY robocze|końcowe   liczy i zapisuje opisy (można przerwać i wznowić)
python pomiar_a.py wynik  KATALOG_POBRANYCH KATALOG_ROBOCZY robocze|końcowe   liczy trafność i zapisuje wyniki_a_*.json
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from model import NAMES, centres

HERE = Path(__file__).parent
GLOSY = {"ramka": ("gosia", "mc_speech"), "zdanie": ("gosia", "mc_speech", "darkman")}
ZIARNA = (1, 2, 3)                      # trzy sieci z losowo przestawionymi wagami
PUNKTY = 8                              # tyle równych miejsc w słowie, niezależnie od jego długości
BOK = 3840                              # 240 ms opisu z każdej strony słowa


def lists(which):
    data = json.loads((HERE / "slowa.json").read_text(encoding="utf-8"))[which]
    groups = {**data["podobne"], "różne": data["rozne"]}
    return {k: [tuple(p.split("/")) for p in v] for k, v in groups.items()}


def short(x):
    """Cztery miejsca po przecinku, żeby plik wyników był mały."""
    if isinstance(x, dict):
        return {k: short(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [short(v) for v in x]
    return round(float(x), 4) if isinstance(x, (float, np.floating)) else x


def words_of(which):
    return sorted({w for k, v in lists(which).items() for p in v for w in p})


def sentence(voice, word, kind):
    """„ramka”: słowo wypowiedziane osobno i wklejone. „zdanie”: całość jednym tchem, granice z generatora."""
    from slowa import RAMKA
    from zdania import OGON, START, frame_sentence
    if kind == "ramka":
        return frame_sentence(voice, word)
    from mowa import LOUDNESS
    x, marks = voice.say(f"{RAMKA[0]} {word} {RAMKA[1]}.")
    spaces = [i for i, (c, _, _) in enumerate(marks) if c == " "]
    a, b = spaces[2], spaces[3]             # słowo stoi między trzecim a czwartym odstępem
    start, end = marks[a + 1][1], marks[b - 1][2]
    x = x * LOUDNESS / np.sqrt((x[start:end] ** 2).mean())
    total = -(-(START - start + len(x) + OGON) // 2560) * 2560
    y = np.zeros(total, np.float32)
    y[START - start:START - start + len(x)] = x
    return dict(audio=y, start=START, end=START + end - start)


def features_job(args):
    folder, work, which, kind, name, seed = args
    out = Path(work) / f"a-{which}-{kind}-{name}-{'wagi' if seed is None else f'losowe{seed}'}.npz"
    if out.exists():
        return str(out)
    from model import Asr
    from mowa import Voice
    asr, voice = Asr(folder, seed=seed), Voice(folder, name)
    store = {}
    for w in words_of(which):
        s = sentence(voice, w, kind)
        parts, frames = asr.encode(s["audio"])
        for i, h in enumerate(parts):
            t = centres(i, len(h))
            keep = (t > s["start"] - BOK - 2560) & (t < s["end"] + BOK + 2560)
            store[f"{w}|{i}"] = h[keep].astype(np.float32)
            store[f"{w}|{i}|t"] = t[keep]
        store[f"{w}|granice"] = np.array([s["start"], s["end"]])
        if seed is None:
            store[f"{w}|tekst"] = np.array(asr.text(asr.decode(frames)[0]))
    np.savez(out.with_suffix(".tmp.npz"), **store)
    out.with_suffix(".tmp.npz").rename(out)
    return str(out)


def compute(folder, work, which):
    jobs = [(folder, work, which, "ramka", v, s) for s in (None, *ZIARNA) for v in GLOSY["ramka"]]
    jobs += [(folder, work, which, "zdanie", v, None) for v in GLOSY["zdanie"]]
    with ProcessPoolExecutor(4) as pool:
        for p in pool.map(features_job, jobs):
            print("gotowe", Path(p).name, flush=True)


# ---------------------------------------------------------------- miary

def zone(bounds, where):
    a, b = bounds
    if where == "słowo":
        return a, b
    if where.startswith("+"):                           # to samo okno przesunięte w przód, w milisekundach
        return a + 16 * int(where), b + 16 * int(where)
    return (a - 3360, a - 480) if where == "cisza przed" else (b + 480, b + 3360)


def frames_of(data, word, layer, where):
    """Ramki, których środek leży w badanym odcinku. Gdy nie ma żadnej, jedna najbliższa środkowi odcinka."""
    a, b = zone(data[f"{word}|granice"], where)
    t, h = data[f"{word}|{layer}|t"], data[f"{word}|{layer}"].astype(np.float64)
    keep = (t >= a) & (t < b)
    return h[keep] if keep.any() else h[[np.abs(t - (a + b) / 2).argmin()]]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def aligned(x, y):
    """Odległość dwóch słów po najlepszym dopasowaniu w czasie (DTW), na ramkę. Ramki porównuje 1 − cosinus kąta."""
    c = 1 - x @ y.T
    n, m = c.shape
    c = c[:, ::-1]
    before = np.full(n + 2, np.inf)                     # poprzednia i przedostatnia przekątna
    last = before.copy()
    for d in range(n + m - 1):
        lo, hi = max(0, d - m + 1), min(n, d + 1)
        i = np.arange(lo, hi)
        cost = c[i, m - 1 - (d - i)]
        now = np.full(n + 2, np.inf)
        now[i + 1] = cost + (0 if d == 0 else np.minimum(np.minimum(last[i], last[i + 1]), before[i]))
        before, last = last, now
    return float(last[n]) / (n + m)


def by_points(x, y):
    """Druga miara: 8 równych miejsc w słowie, bez dopasowania w czasie i bez odejmowania średniej."""
    return 1 - float((unit(x) * unit(y)).sum(1).mean())


def prepare(data, words, layer, where, mean, method):
    if method == "dopasowanie":
        return {w: unit(frames_of(data, w, layer, where) - mean) for w in words}
    out = {}
    for w in words:
        a, b = zone(data[f"{w}|granice"], where)
        t, h = data[f"{w}|{layer}|t"], data[f"{w}|{layer}"].astype(np.float64)
        points = a + (np.arange(PUNKTY) + 0.5) / PUNKTY * (b - a)
        k = np.clip(np.searchsorted(t, points) - 1, 0, max(len(t) - 2, 0))
        u = np.clip((points - t[k]) / (t[k + 1] - t[k]), 0, 1)[:, None]
        out[w] = h[k] * (1 - u) + h[k + 1] * u
    return out


def choice(near, far):
    """Trafność (1, 0 albo 0,5 przy remisie) i przewaga od −1 do 1: o ile dalej jest niewłaściwy."""
    d = far - near
    return (0.5 if abs(d) < 1e-9 else float(d > 0)), (0.0 if abs(d) < 1e-9 else d / (far + near))


def layer_job(args):
    """Wszystkie porównania dla jednego opisu. Wynik: nazwa próby → grupa → tabela (pary słów × [trafność, przewaga])."""
    work, which, kind, variant, layer, where, method, strange = args
    voices = GLOSY[kind]
    load = lambda w, v: dict(np.load(Path(work) / f"a-{w}-{kind}-{v}-{variant}.npz"))
    data = {v: load(which, v) for v in voices}
    # Średnia warstwy zawsze z zestawu roboczego, więc zestaw końcowy na nią nie wpływa.
    other = {v: load("robocze", v) for v in voices}
    mean = np.concatenate([frames_of(other[v], w, layer, where) for v in voices for w in words_of("robocze")]).mean(0)
    rep = {v: prepare(data[v], words_of(which), layer, where, mean, method) for v in voices}
    measure = aligned if method == "dopasowanie" else by_points
    memo = {}

    def dist(a, b):
        key = (a, b) if a <= b else (b, a)
        if key not in memo:
            memo[key] = measure(rep[key[0][1]][key[0][0]], rep[key[1][1]][key[1][0]])
        return memo[key]
    result = {}
    groups = lists(which)
    for group, pairs in groups.items():
        rows = {"słowo": [], "głos": [], "słowo czy głos": []}
        for n, (a, b) in enumerate(pairs):
            one = {k: [] for k in rows}
            for va in voices:
                for vx in voices:
                    if va == vx:
                        continue
                    for w, o in ((a, b), (b, a)):
                        one["słowo"].append(choice(dist((w, va), (w, vx)), dist((o, va), (w, vx))))
                        one["głos"].append(choice(dist((o, vx), (w, vx)), dist((o, va), (w, vx))))
                        one["słowo czy głos"].append(choice(dist((w, va), (w, vx)), dist((o, vx), (w, vx))))
            for k in rows:
                rows[k].append(np.mean(one[k], 0))
        for k, v in rows.items():
            result.setdefault(k, {})[group] = np.array(v).tolist()
        # Zamienione etykiety: to samo porównanie, ale X każdego słowa pochodzi od innego, wylosowanego słowa.
        for swap in strange[group] if strange else []:
            rows = [np.mean([choice(dist((w, va), (swap[w], vx)), dist((o, va), (swap[w], vx))) for va in voices for vx in voices
                             if va != vx for w, o in ((a, b), (b, a))], 0) for a, b in pairs]
            result.setdefault("zamienione etykiety", {}).setdefault(group, []).append(np.array(rows).tolist())
    return result


def strangers(which, count=20):
    """20 losowych przestawień słów w każdej grupie. Żadne słowo nie trafia na siebie ani na drugie słowo swojej pary."""
    rng = np.random.default_rng(99)
    result = {}
    for group, pairs in lists(which).items():
        words = [w for p in pairs for w in p]
        mate = {w: p for p in pairs for w in p}
        result[group] = []
        while len(result[group]) < count:
            order = list(words)
            for i in range(len(words)):                 # poprawianie złych miejsc losową zamianą
                while order[i] in mate[words[i]]:
                    j = int(rng.integers(len(words)))
                    if order[j] not in mate[words[i]] and order[i] not in mate[words[j]]:
                        order[i], order[j] = order[j], order[i]
            result[group].append(dict(zip(words, order)))
    return result


def interval(strata, draws=10000, seed=5):
    """Średnia, 95% i 99,7% przedział z losowania par słów ze zwracaniem, osobno w każdej grupie."""
    rng = np.random.default_rng(seed)
    strata = [np.asarray(s, float) for s in strata]
    total = sum(map(len, strata))
    sums = sum(s[rng.integers(0, len(s), (draws, len(s)))].sum(1) for s in strata)
    return [float(sum(s.sum() for s in strata) / total), *np.percentile(sums / total, [2.5, 97.5, 0.14, 99.86]).tolist()]


def length_control(work, which, kind):
    """Czy wystarczy sama długość słowa: to samo porównanie na jednej liczbie, długości względem średniej danego głosu."""
    voices = GLOSY[kind]
    size = {v: {w: float(np.diff(np.load(Path(work) / f"a-{which}-{kind}-{v}-wagi.npz")[f"{w}|granice"])[0]) for w in words_of(which)} for v in voices}
    size = {v: {w: x / np.mean(list(d.values())) for w, x in d.items()} for v, d in size.items()}
    out = {}
    for group, pairs in lists(which).items():
        out[group] = [np.mean([choice(abs(size[va][w] - size[vx][w]), abs(size[va][o] - size[vx][w]))[0]
                               for va in voices for vx in voices if va != vx for w, o in ((a, b), (b, a))]) for a, b in pairs]
    return out


SERIE = [("główna", "ramka", "wagi", "słowo", "dopasowanie"), ("druga miara", "ramka", "wagi", "słowo", "punkty"),
         ("słowo wewnątrz zdania, trzy głosy", "zdanie", "wagi", "słowo", "dopasowanie"),
         ("cisza przed słowem", "ramka", "wagi", "cisza przed", "dopasowanie"),
         ("cisza po słowie", "ramka", "wagi", "cisza po", "dopasowanie"),
         *((f"okno przesunięte o {ms} ms, {kind}", kind, "wagi", f"+{ms}", "dopasowanie") for kind in ("ramka", "zdanie") for ms in (80, 160, 240)),
         *((f"losowe wagi {s}", "ramka", f"losowe{s}", "słowo", "dopasowanie") for s in ZIARNA)]
PODOBNE = ("początek", "środek", "koniec")


def results(work, which):
    strange = strangers(which)
    jobs = [(work, which, kind, variant, layer, where, method, strange if name == "główna" else None)
            for name, kind, variant, where, method in SERIE for layer in range(18)]
    with ProcessPoolExecutor(4) as pool:
        raw = list(pool.map(layer_job, jobs, chunksize=3))
    report = dict(zestaw=which, pary={k: ["/".join(p) for p in v] for k, v in lists(which).items()}, serie={}, surowe={})
    for n, (name, *_) in enumerate(SERIE):
        layers = raw[18 * n:18 * n + 18]
        table = {}
        if name == "główna":
            # Średnia z 20 przestawień oraz ich rozrzut: zakres, w którym mieści się 95% przestawień.
            report["zamienione etykiety"] = {}
            for group, members in {**{g: (g,) for g in strange}, "podobne": PODOBNE}.items():
                runs = [[np.mean(np.concatenate([np.array(r["zamienione etykiety"][g][k])[:, 0] for g in members])) for k in range(20)] for r in layers]
                report["zamienione etykiety"][group] = [dict(opis=NAMES[i], srednia=float(np.mean(x)), rozrzut=np.percentile(x, [2.5, 97.5]).tolist()) for i, x in enumerate(runs)]
        for test in ("słowo", "głos", "słowo czy głos"):
            for group, members in {**{g: (g,) for g in layers[0][test]}, "podobne": PODOBNE}.items():
                for column, label in ((0, "trafność"), (1, "przewaga")):
                    cells = [[np.array(r[test][g])[:, column] for g in members] for r in layers]
                    first = cells[0]
                    table.setdefault(test, {}).setdefault(group, {})[label] = [
                        dict(opis=NAMES[i], wynik=interval(c), wobec_dzwieku=interval([x - y for x, y in zip(c, first)]))
                        for i, c in enumerate(cells)]
        report["serie"][name] = table
        if name == "główna":
            report["surowe"] = {t: {g: np.round([np.array(r[t][g]) for r in layers], 4).tolist() for g in layers[0][t]} for t in ("słowo", "głos", "słowo czy głos")}
    for kind in GLOSY:
        c = length_control(work, which, kind)
        report.setdefault("sama długość", {})[kind] = {**{g: interval([v]) for g, v in c.items()}, "podobne": interval([c[g] for g in PODOBNE])}
        texts = {}
        from krok0 import heard
        for v in GLOSY[kind]:
            d = np.load(Path(work) / f"a-{which}-{kind}-{v}-wagi.npz")
            texts[v] = {w: str(d[f"{w}|tekst"]) for w in words_of(which)}
        report.setdefault("zapisane", {})[kind] = {v: dict(dobrze=round(float(np.mean([heard(t, w) for w, t in d.items()])), 4), teksty=d) for v, d in texts.items()}
    return report


def show(report):
    for name, t in report["serie"].items():
        print("==", name)
        for test, groups in ([("słowo", g) for g in ("początek", "środek", "koniec", "podobne", "różne")] + [("głos", "różne"), ("słowo czy głos", "podobne"), ("słowo czy głos", "różne")]):
            row = t[test][groups]
            print(f"{test:20}{groups:9}", " ".join(f"{100 * c['wynik'][0]:4.0f}" for c in row["trafność"]), "|", " ".join(f"{100 * c['wynik'][0]:3.0f}" for c in row["przewaga"]))
    for g, row in report["zamienione etykiety"].items():
        print("zamienione etykiety", g, " ".join(f"{100 * c['srednia']:.0f}" for c in row), "| rozrzut", " ".join(f"{100 * c['rozrzut'][0]:.0f}-{100 * c['rozrzut'][1]:.0f}" for c in row))
    print({k: {g: round(x[0], 2) for g, x in v.items()} for k, v in report["sama długość"].items()})
    print({k: {v: d["dobrze"] for v, d in x.items()} for k, x in report["zapisane"].items()})


if __name__ == "__main__":
    step, folder, work, which = sys.argv[1:5]
    Path(work).mkdir(parents=True, exist_ok=True)
    if step == "cechy":
        compute(folder, work, which)
    else:
        report = results(work, which)
        name = "wyniki_a_robocze.json" if which == "robocze" else "wyniki_a.json"
        (HERE / name).write_text(json.dumps(short(report), ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        show(report)
