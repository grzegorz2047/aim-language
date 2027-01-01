"""Test B: co rozstrzyga przy słowach brzmiących tak samo, gdy dźwięk słowa jest identyczny co do bitu.

python pomiar_b.py licz   KATALOG_POBRANYCH KATALOG_ROBOCZY robocze|końcowe   (można przerwać i wznowić)
python pomiar_b.py wynik  KATALOG_POBRANYCH KATALOG_ROBOCZY robocze|końcowe   zapisuje wyniki_b_*.json
"""
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import pickle
import sys

import numpy as np

from krok0 import norm
from pomiar_a import short
from model import NAMES, centres, log_softmax, logsum
from slowa import RAMKA, TAK_SAMO
from zdania import PRZERWA, START, glue, piece

HERE = Path(__file__).parent
GLOSY = ("gosia", "mc_speech", "darkman")
START_PRZED = 2560 * 26                 # 4,16 s, żeby zmieściła się najdłuższa podpowiedź przed słowem
OD_STARTU, DO_KONCA = 3200, 6400        # pisownię ocenia się od 200 ms po początku słowa do 400 ms po jego końcu


OKNA = (0, 240)                         # opis słowa: w chwili, gdy pada, i 240 ms później, bo głębokie warstwy się spóźniają


def pairs_of(which):
    return json.loads((HERE / "slowa.json").read_text(encoding="utf-8"))[which]["tak_samo"]


def sentences(voice, pair, source=None):
    """Zdania jednej pary: {(warunek, znaczenie, numer): zdanie}. `source` to para, z której pochodzą podpowiedzi."""
    word, texts = pair.split("/")[0], TAK_SAMO[source or pair]
    plan = {}
    for m in (0, 1):
        for k in (0, 1):
            plan["przed", m, k] = (texts["przed"][m][k], texts.get("koniec"))
            plan["po", m, k] = (texts["wspolny"], texts["po"][m][k])
    out = {}
    for side, start in (("przed", START_PRZED), ("po", START)):
        group = {key: v for key, v in plan.items() if key[0] == side}
        sizes = [len(glue(voice, a, word, b, PRZERWA, start)["audio"]) for a, b in group.values()]
        for key, (a, b) in group.items():
            out[key] = glue(voice, a, word, b, PRZERWA, start, max(sizes))
            out[key]["text"] = (a, b)
    return out


# ------------------------------------------------ ocena pisowni

def spellings(asr, word):
    """Wszystkie podziały słowa na kawałki dozwolone dla polskiego, małą i wielką literą, z przecinkiem przed słowem lub bez."""
    if not hasattr(asr, "ids"):
        asr.ids = {}
        for i in asr.allowed:
            asr.ids.setdefault(asr.pieces[int(i)], []).append(int(i))
    found = []

    def cut(rest, path):
        if not rest:
            found.append(tuple(path))
            return
        for n in range(1, len(rest) + 1):
            for i in asr.ids.get(rest[:n], []):
                cut(rest[n:], [*path, i])
    for form in {word.lower(), word.capitalize()}:
        cut("▁" + form, [])
    return found + [(c, *p) for c in asr.ids[","] for p in found]


def spelling_score(asr, frames, state, y, word):
    """Logarytm szansy, że od pierwszej z `frames` model napisze całe słowo, po zsumowaniu podziałów i momentów pisania."""
    paths = spellings(asr, word)
    nodes = {(): (state, y)}
    for p in paths:
        for n in range(1, len(p)):
            if p[:n] not in nodes:
                nodes[p[:n]] = asr.memory(nodes[p[:n - 1]][0], p[n - 1])
    order = sorted(nodes, key=len)
    nexts = {k: sorted({p[len(k)] for p in paths if len(p) > len(k) and p[:len(k)] == k}) for k in order}
    final = set(paths)
    T = len(frames)
    score = {}
    for k in order:
        out, dur = asr.joint(frames, nodes[k][1])
        score[k] = log_softmax(out), log_softmax(dur), log_softmax(dur[:, 1:])
    alpha = {k: np.full(T + 5, -np.inf) for k in order}
    alpha[()][0] = 0
    total = []
    for t in range(T):
        for k in order:                 # krótsze początki najpierw, bo kawałek może nie przesuwać dźwięku
            a = alpha[k][t]
            if a == -np.inf:
                continue
            piece_p, jump_p, blank_jump = (s[t] for s in score[k])
            for d in range(4):          # „nic” przesuwa o 1–4 ramki
                alpha[k][t + 1 + d] = np.logaddexp(alpha[k][t + 1 + d], a + piece_p[asr.row[0]] + blank_jump[d])
            for token in nexts[k]:
                p = a + piece_p[asr.row[token]]
                if (*k, token) in final:
                    total.append(p)
                if (*k, token) in alpha:
                    for d in range(5):
                        alpha[*k, token][t + d] = np.logaddexp(alpha[*k, token][t + d], p + jump_p[d])
    return logsum(total)


def written(text, pair):
    """Które z dwóch słów jest w zapisie: 0, 1 albo None."""
    got = norm(text)
    have = [w.lower() in got for w in pair.split("/")]
    return have.index(True) if sum(have) == 1 else None


def voice_pair_job(args):
    folder, work, which, name, pairs = args
    from model import Asr
    from mowa import Voice, phonemes
    todo = [p for p in pairs if not (Path(work) / f"b-{which}-{name}-{p.replace('/', '_')}.pkl").exists()]
    if not todo:
        return name
    asr, voice = Asr(folder), Voice(folder, name)
    everyone = pairs_of(which)
    for pair in todo:
        words = pair.split("/")
        # Kontrola: osobno wymówione słowa dają ten sam dźwięk co do bitu.
        sounds = [piece.__wrapped__(voice, w)[0] for w in words]
        same = dict(gloski=phonemes(words[0] + ".") == phonemes(words[1] + "."), dzwiek=np.array_equal(*sounds))
        other = everyone[(everyone.index(pair) + 1) % len(everyone)]
        runs = sentences(voice, pair)
        runs |= {("obce " + s, m, k): v for (s, m, k), v in sentences(voice, pair, other).items() if k == 0}
        runs["bez podpowiedzi", 0, 0] = glue(voice, RAMKA[0], words[0], RAMKA[1], PRZERWA)
        reference = sounds[0].tobytes()
        result = dict(pair=pair, voice=name, same=same, runs={})
        kept = {}
        for key, s in runs.items():
            assert s["audio"][s["start"]:s["end"]].tobytes() == reference
            parts, frames = asr.encode(s["audio"])
            steps, trace = asr.decode(frames)
            t = centres(17, len(frames))
            first = int(np.searchsorted(t, s["start"] + OD_STARTU))
            last = int(np.searchsorted(t, s["end"] + DO_KONCA))
            # Model pisze z opóźnieniem około 300 ms. Dopiero wtedy pamięć zawiera cały początek zdania, a nie ma w niej słowa.
            at = next((q for q in trace if q[0] >= first), trace[-1])
            kept[key] = dict(frames=frames[first:last], state=at[2], y=at[3])
            result["runs"][key] = dict(
                text=asr.text(steps), before=asr.text([q[1] for q in trace if q[0] < first]), written=written(asr.text(steps), pair),
                emitted=[(round((float(t[q[0]]) - s["start"]) / 16), asr.pieces[q[1]]) for q in trace if q[1] and -3200 < t[q[0]] - s["start"] < s["end"] - s["start"] + DO_KONCA],
                length=(s["end"] - s["start"]) / 16,
                score=[spelling_score(asr, kept[key]["frames"], at[2], at[3], w) for w in words],
                **{f"layers{ms}": [h[(c >= s["start"] + 16 * ms) & (c < s["end"] + 16 * ms)].astype(np.float32)
                                   for i, h in enumerate(parts) for c in [centres(i, len(h))]] for ms in OKNA})
        cross = {}
        for side in ("przed", "po", "obce przed", "obce po"):
            for k in (0, 1):
                if (side, 0, k) not in kept:
                    continue
                for f in (0, 1):
                    for m in (0, 1):
                        a, b = kept[side, f, k], kept[side, m, k]
                        cross[side, k, f, m] = [spelling_score(asr, a["frames"], b["state"], b["y"], w) for w in words]
        result["cross"] = cross
        out = Path(work) / f"b-{which}-{name}-{pair.replace('/', '_')}.pkl"
        out.with_suffix(".tmp").write_bytes(pickle.dumps(result))
        out.with_suffix(".tmp").rename(out)
    return f"{name} {len(todo)}"


def compute(folder, work, which):
    pairs = pairs_of(which)
    size = 8
    jobs = [(folder, work, which, v, pairs[i:i + size]) for i in range(0, len(pairs), size) for v in GLOSY]
    with ProcessPoolExecutor(4) as pool:
        for x in pool.map(voice_pair_job, jobs):
            print("gotowe", x, flush=True)


# ------------------------------------------------ podsumowanie

def boot(values, seed=5, draws=10000):
    """Średnia i 95% przedział z losowania par słów ze zwracaniem."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if not len(v):
        return None
    m = v[np.random.default_rng(seed).integers(0, len(v), (draws, len(v)))].mean(1)
    return [float(v.mean()), *np.percentile(m, [2.5, 97.5]).tolist(), len(v)]


def effects(cross, side):
    """Wpływ podpowiedzi na różnicę ocen dwóch pisowni, rozdzielony na ramki dźwięku i pamięć tekstu."""
    rows = []
    for k in (0, 1):
        if (side, k, 0, 0) not in cross:
            continue
        s = {(f, m): cross[side, k, f, m][0] - cross[side, k, f, m][1] for f in (0, 1) for m in (0, 1)}
        frame = ((s[0, 0] - s[1, 0]) + (s[0, 1] - s[1, 1])) / 2
        memory = ((s[0, 0] - s[0, 1]) + (s[1, 0] - s[1, 1])) / 2
        rows.append([s[0, 0] - s[1, 1], frame, memory, s[0, 0], s[0, 1], s[1, 0], s[1, 1]])
    return np.mean(rows, 0)


def results(work, which):
    from pomiar_a import aligned, choice, unit
    data = {(v, p): pickle.loads((Path(work) / f"b-{which}-{v}-{p.replace('/', '_')}.pkl").read_bytes()) for v in GLOSY for p in pairs_of(which)}
    pairs = pairs_of(which)
    report = dict(zestaw=which, pary=pairs, glosy={}, zdania=[], oceny={}, warstwy={})
    report["ten_sam_dzwiek"] = {f"{v} {p}": d["same"] for (v, p), d in data.items() if not all(d["same"].values())}
    heard = {key: d["runs"]["bez podpowiedzi", 0, 0]["written"] is not None for key, d in data.items()}
    for v in GLOSY:
        real = [r["written"] for (w, p), d in data.items() if w == v for key, r in d["runs"].items() if key[0] in ("przed", "po")]
        report["glosy"][v] = dict(zapisane_jedno_z_dwoch=float(np.mean([x is not None for x in real])), slyszalne_pary=sum(heard[v, p] for p in pairs))
    voices = [v for v in GLOSY if report["glosy"][v]["zapisane_jedno_z_dwoch"] >= 0.6] if which == "robocze" else \
        json.loads((HERE / "wyniki_b_robocze.json").read_text(encoding="utf-8"))["glosy_w_probie"]
    report["glosy_w_probie"] = voices
    for (v, p), d in data.items():
        for key, r in d["runs"].items():
            report["zdania"].append(dict(glos=v, para=p, warunek=key[0], znaczenie=key[1], numer=key[2], tekst=r["text"], zapisano=r["written"],
                                         roznica_ocen=round(r["score"][0] - r["score"][1], 3), slyszalne=heard[v, p]))
    for name, ok in (("słyszalne", lambda v, p: heard[v, p]), ("wszystkie", lambda v, p: True)):
        table = {}
        for side in ("przed", "po"):
            right, wrong, none, both = [], [], [], []
            parts = {k: [] for k in ("razem", "ramki dźwięku", "pamięć tekstu", "F1M1", "F1M2", "F2M1", "F2M2", "obca podpowiedź")}
            raw = {}
            for p in pairs:
                use = [v for v in voices if ok(v, p)]
                if not use:
                    continue
                w = [[(m, data[v, p]["runs"][side, m, k]["written"]) for m in (0, 1) for k in (0, 1)] for v in use]
                flat = [x for row in w for x in row]
                right.append(np.mean([a == b for a, b in flat]))
                none.append(np.mean([b is None for a, b in flat]))
                wrong.append(1 - right[-1] - none[-1])
                both.append(np.mean([row[k] == (0, 0) and row[2 + j] == (1, 1) for row in w for k in (0, 1) for j in (0, 1)]))
                e = np.mean([effects(data[v, p]["cross"], side) for v in use], 0)
                x = float(np.mean([effects(data[v, p]["cross"], "obce " + side)[0] for v in use]))
                for k, value in zip(parts, [*e, x]):
                    parts[k].append(float(value))
                raw[p] = dict(glosy=use, dobrze=float(right[-1]), **{k: round(float(a), 3) for k, a in zip(parts, [*e, x])})
            table[side] = dict(dobrze=boot(right), zla_z_dwoch=boot(wrong), zadna=boot(none), obie_pisownie_zalezne_od_zdania=boot(both),
                               **{k: boot(x) for k, x in parts.items()},
                               razem_minus_obca=boot(np.array(parts["razem"]) - np.array(parts["obca podpowiedź"])),
                               ramki_minus_pamiec=boot(np.array(parts["ramki dźwięku"]) - np.array(parts["pamięć tekstu"])), pary=raw)
        report["oceny"][name] = table
    # Opis słowa w kolejnych warstwach. Dźwięk słowa jest ten sam, inne są tylko zdania wokół.
    for side, ms in ((a, b) for a in ("przed", "po") for b in OKNA):
        here = f"layers{ms}"
        rows = []
        for layer in range(18):
            change, mean_abx, margin = [], [], []
            centre = {v: np.concatenate([data[v, p]["runs"]["bez podpowiedzi", 0, 0][here][layer] for p in pairs]).astype(np.float64).mean(0) for v in voices}
            for p in pairs:
                a, b, c = [], [], []
                for v in voices:
                    if not heard[v, p]:
                        continue
                    get = lambda q, key: unit(data[v, q]["runs"][key][here][layer].astype(np.float64) - centre[v])
                    h = {(m, k): get(p, (side, m, k)) for m in (0, 1) for k in (0, 1)}
                    d = lambda x, y: float((1 - (h[x] * h[y]).sum(1)).mean()) / 2
                    scale = np.mean([aligned(get(p, ("bez podpowiedzi", 0, 0)), get(q, ("bez podpowiedzi", 0, 0))) for q in pairs if q != p])
                    a.append(np.mean([d((0, k), (1, j)) for k in (0, 1) for j in (0, 1)]) / scale)
                    for m in (0, 1):
                        for k in (0, 1):
                            for j in (0, 1):
                                s = choice(d((m, 1 - k), (m, k)), d((1 - m, j), (m, k)))
                                b.append(s[0])
                                c.append(s[1])
                change.append(np.mean(a) if a else None)
                mean_abx.append(np.mean(b) if b else None)
                margin.append(np.mean(c) if c else None)
            rows.append(dict(opis=NAMES[layer], zmiana_wobec_innego_slowa=boot(change), znaczenie_trafnosc=boot(mean_abx), znaczenie_przewaga=boot(margin)))
        report["warstwy"][f"{side}, okno +{ms} ms"] = rows
    return report


def show(r):
    print(r["glosy"], "w próbie:", r["glosy_w_probie"], "inny dźwięk:", r["ten_sam_dzwiek"])
    f = lambda x: "brak" if x is None else f"{x[0]:.2f} [{x[1]:.2f}; {x[2]:.2f}] n={x[3]}"
    for name, t in r["oceny"].items():
        for side, row in t.items():
            print("==", name, side)
            for k, x in row.items():
                if k != "pary":
                    print(f"  {k:34}", f(x))
    for p, x in r["oceny"]["słyszalne"]["przed"]["pary"].items():
        y = r["oceny"]["słyszalne"]["po"]["pary"][p]
        print(p, x["glosy"], *[f"{z['dobrze']:.2f} razem {z['razem']:+.1f} ramki {z['ramki dźwięku']:+.1f} pamięć {z['pamięć tekstu']:+.1f} obca {z['obca podpowiedź']:+.1f} |" for z in (x, y)])
    for side, rows in r["warstwy"].items():
        for k in ("zmiana_wobec_innego_slowa", "znaczenie_trafnosc", "znaczenie_przewaga"):
            print(side, k, " ".join(f"{100 * x[k][0]:.0f}" for x in rows))


if __name__ == "__main__":
    step, folder, work, which = sys.argv[1:5]
    Path(work).mkdir(parents=True, exist_ok=True)
    if step == "licz":
        compute(folder, work, which)
    else:
        report = results(work, which)
        name = "wyniki_b_robocze.json" if which == "robocze" else "wyniki_b.json"
        (HERE / name).write_text(json.dumps(short(report), ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        show(report)
