"""Analizy dodane PO poznaniu wyników, głównie z niezależnego przeglądu. Nie są częścią zamrożonych kryteriów.

python po_fakcie.py KATALOG_POBRANYCH KATALOG_ROBOCZY   zapisuje po_fakcie.json
"""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import pickle
import sys

import numpy as np

from model import NAMES
from pomiar_a import GLOSY, PODOBNE, aligned, choice, interval, lists, prepare, frames_of, short, unit, words_of

HERE = Path(__file__).parent


def layer_job(args):
    """Same odległości, bez dzielenia przez siebie, oraz rozpoznawanie słowa wśród wszystkich 162."""
    work, kind, layer, where = args
    voices = GLOSY["ramka"]                          # w obu wariantach ta sama para głosów
    load = lambda w, v: dict(np.load(Path(work) / f"a-{w}-{kind}-{v}-wagi.npz"))
    data, other = {v: load("końcowe", v) for v in voices}, {v: load("robocze", v) for v in voices}
    mean = np.concatenate([frames_of(other[v], w, layer, where) for v in voices for w in words_of("robocze")]).mean(0)
    rep = {v: prepare(data[v], words_of("końcowe"), layer, where, mean, "dopasowanie") for v in voices}
    one, two = (rep[v] for v in voices)
    out = {}
    for group, pairs in lists("końcowe").items():
        out[group] = [[np.mean([aligned(one[w], two[w]) for w in p]),                                   # to samo słowo, dwa głosy
                       np.mean([aligned(one[p[0]], two[p[1]]), aligned(one[p[1]], two[p[0]])]),         # dwa słowa, dwa głosy
                       np.mean([aligned(r[p[0]], r[p[1]]) for r in (one, two)]),                        # dwa słowa, ten sam głos
                       np.mean([choice(aligned(r[w], q[w]), aligned(r[o], q[w]))[1] for r, q in ((one, two), (two, one)) for w, o in (p, p[::-1])])] for p in pairs]
    if kind == "ramka" and where in ("słowo", "+160"):
        words = words_of("końcowe")
        d = np.array([[aligned(one[a], two[b]) for b in words] for a in words])
        out["wśród 162"] = float(((d.argmin(0) == np.arange(len(words))).mean() + (d.argmin(1) == np.arange(len(words))).mean()) / 2)
    return out


def ratio(top, bottom, base=None, draws=10000):
    """Średnia odległość w procentach odległości słów wyraźnie różnych. Przedział z losowania par, z `base` różnica wobec dźwięku."""
    rng = np.random.default_rng(5)
    i, j = rng.integers(0, len(top), (draws, len(top))), rng.integers(0, len(bottom), (draws, len(bottom)))
    f = lambda t, b: (t.mean() / b.mean(), t[i].mean(1) / b[j].mean(1))
    m, s = f(top, bottom)
    if base:
        m0, s0 = f(*base)
        m, s = m - m0, s - s0
    return [float(m), *np.percentile(s, [2.5, 97.5]).tolist()]


def part_a(work):
    settings = [("ramka", "słowo"), ("ramka", "+80"), ("ramka", "+160"), ("zdanie", "słowo"), ("zdanie", "+80"), ("zdanie", "+160")]
    jobs = [(work, k, layer, w) for k, w in settings for layer in range(18)]
    with ProcessPoolExecutor(4) as pool:
        raw = list(pool.map(layer_job, jobs))
    table = {s: raw[18 * n:18 * n + 18] for n, s in enumerate(settings)}
    similar = lambda r, c: np.concatenate([np.array(r[g])[:, c] for g in PODOBNE])
    far = lambda r, c: np.array(r["różne"])[:, c]
    rows = []
    main = table["ramka", "słowo"]
    for i, r in enumerate(main):
        row = dict(opis=NAMES[i], wsrod_162=r["wśród 162"], wsrod_162_po_160ms=table["ramka", "+160"][i]["wśród 162"])
        for name, top, bottom in (("to samo słowo, dwa głosy", 0, 1), ("podobne słowa, dwa głosy", 1, 1), ("podobne słowa, ten sam głos", 2, 2)):
            row[name] = ratio(similar(r, top), far(r, bottom))
            row[name + ", wobec dźwięku"] = ratio(similar(r, top), far(r, bottom), (similar(main[0], top), far(main[0], bottom)))
        rows.append(row)
    # Warstwy w oknie spóźnionym, ale zawsze wobec dźwięku z chwili, gdy słowo naprawdę pada.
    late = {}
    for kind, where in settings:
        for group in (*PODOBNE, "podobne"):
            members = PODOBNE if group == "podobne" else (group,)
            sound = [np.array(table[kind, "słowo"][0][g])[:, 3] for g in members]
            gains = [interval([np.array(r[g])[:, 3] - s for g, s in zip(members, sound)]) for r in table[kind, where]]
            n = 18
            while n > 1 and gains[n - 1][3] > 0:
                n -= 1
            late[f"{kind}, okno {where}, {group}"] = NAMES[n] if n < 18 else None
    return dict(odleglosci=rows, rozejscie_wobec_nieprzesunietego_dzwieku=late)


# ------------------------------------------------ test B

DAWCY = (1, 5, 9)                       # z par o ile miejsc dalej na liście pochodzą obce zdania
# Pary, w których oba słowa są rzeczownikami w tej samej formie. W pozostałych sama gramatyka zdania podpowiada, które słowo pasuje.
RZECZOWNIKI = {"kot/kod", "lód/lut", "Bóg/buk", "stuk/stóg", "smok/smog", "mak/mag", "półki/pułki", "chart/hart", "hełm/Chełm",
               "łuk/ług", "brud/bród", "czad/czat", "szef/szew", "blok/blog", "grad/grat"}


def pairs_b():
    return json.loads((HERE / "slowa.json").read_text(encoding="utf-8"))["końcowe"]["tak_samo"]


@lru_cache(None)
def tools(folder, name):
    """Model i głos wczytane raz na proces."""
    from mowa import Voice
    return tools_model(folder), Voice(folder, name)


@lru_cache(None)
def tools_model(folder):
    from model import Asr
    return Asr(folder)


def foreign_job(args):
    """Słowo jednej pary wstawione do zdań innych par. Dodatkowo (przesunięcie 0) własne zdania z 1,28 s ciszy dopisanej na końcu pliku."""
    from model import centres
    from pomiar_b import DO_KONCA, OD_STARTU, sentences, spelling_score
    folder, work, name, pair = args
    out = Path(work) / f"po-{name}-{pair.replace('/', '_')}.pkl"
    if out.exists():
        return
    (asr, voice), everyone = tools(folder, name), pairs_b()
    result = {}
    for shift in (0, *DAWCY):
        for key, s in sentences(voice, pair, everyone[(everyone.index(pair) + shift) % len(everyone)]).items():
            x = s["audio"] if shift else np.concatenate([s["audio"], np.zeros(8 * 2560, np.float32)])
            parts, frames = asr.encode(x)
            _, trace = asr.decode(frames)
            t = centres(17, len(frames))
            first, last = np.searchsorted(t, [s["start"] + OD_STARTU, s["end"] + DO_KONCA])
            at = next((q for q in trace if q[0] >= first), trace[-1])
            score = [spelling_score(asr, frames[first:last], at[2], at[3], w) for w in pair.split("/")]
            result[shift, *key] = dict(score=score[0] - score[1], layers=[h[(c >= s["start"]) & (c < s["end"])].astype(np.float32)
                                                                          for i, h in enumerate(parts) for c in [centres(i, len(h))]])
    out.with_suffix(".tmp").write_bytes(pickle.dumps(result))
    out.with_suffix(".tmp").rename(out)


def same_side(h):
    """Jak często opis słowa jest bliższy opisowi z drugiego zdania tej samej strony niż ze zdań strony przeciwnej."""
    d = lambda x, y: float((1 - (h[x] * h[y]).sum(1)).mean()) / 2
    return np.mean([choice(d((m, 1 - k), (m, k)), d((1 - m, j), (m, k)))[0] for m in (0, 1) for k in (0, 1) for j in (0, 1)])


def part_b(folder, work):
    from pomiar_b import boot
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(foreign_job, [(folder, work, v, p) for p in pairs_b() for v in GLOSY["ramka"]]))
    saved = json.loads((HERE / "wyniki_b.json").read_text(encoding="utf-8"))
    voices = saved["glosy_w_probie"]
    heard = {(z["glos"], z["para"]) for z in saved["zdania"] if z["slyszalne"]}
    table = {(z["glos"], z["para"], z["warunek"], z["znaczenie"], z["numer"]): z for z in saved["zdania"]}
    use = {p: [v for v in voices if (v, p) in heard] for p in pairs_b()}
    pairs = [p for p in pairs_b() if use[p]]
    load = lambda prefix: {(v, p): pickle.loads((Path(work) / f"{prefix}-{v}-{p.replace('/', '_')}.pkl").read_bytes()) for v in voices for p in pairs_b()}
    own, new = load("b-końcowe"), load("po")
    both = [[0, 0], [1, 0], [0, 1], [1, 1]]
    out = {}
    for side in ("przed", "po"):
        row = out[side] = {}
        raw = saved["oceny"]["słyszalne"][side]["pary"]
        gain = np.array([raw[p]["razem"] for p in pairs])
        good = np.array([raw[p]["dobrze"] for p in pairs])
        keep = np.argsort(gain)[:-3]
        row["wpływ"] = boot(gain)
        row["wpływ, mediana"] = float(np.median(gain))
        row["wpływ, bez trzech największych par"] = boot(gain[keep])
        row["pary z wpływem we właściwą stronę"] = [int((gain > 0).sum()), len(gain)]
        noun = np.array([p in RZECZOWNIKI for p in pairs])
        row["wpływ, dwa rzeczowniki"], row["wpływ, inna gramatyka"] = boot(gain[noun]), boot(gain[~noun])
        row["właściwy zapis, dwa rzeczowniki"], row["właściwy zapis, inna gramatyka"] = boot(good[noun]), boot(good[~noun])
        row["pary z właściwym zapisem powyżej i poniżej połowy"] = [int((good > 0.5).sum()), int((good < 0.5).sum())]
        # Ta sama różnica ocen przeliczona na szansę pierwszej pisowni, gdy do wyboru są tylko te dwie.
        chance = lambda z: 1 / (1 + np.exp(-z["roznica_ocen"]))
        row["zmiana szansy właściwej pisowni"] = boot([np.mean([chance(table[v, p, side, 0, k]) - chance(table[v, p, side, 1, k]) for v in use[p] for k in (0, 1)]) for p in pairs])
        # Zapis wobec pisowni, którą model wybiera w zdaniu bez podpowiedzi.
        against = [table[v, p, side, m, k]["zapisano"] == m for p in pairs for v in use[p] for m in (0, 1) for k in (0, 1) if table[v, p, "bez podpowiedzi", 0, 0]["zapisano"] != m]
        agree = [table[v, p, side, m, k]["zapisano"] == m for p in pairs for v in use[p] for m in (0, 1) for k in (0, 1) if table[v, p, "bez podpowiedzi", 0, 0]["zapisano"] == m]
        row["właściwy zapis, gdy zdanie wymaga innego słowa niż domyślne"] = [int(sum(against)), len(against)]
        row["właściwy zapis, gdy zdanie wymaga słowa domyślnego"] = [int(sum(agree)), len(agree)]
        effect = lambda get: np.array([np.mean([get(v, p, 0, k) - get(v, p, 1, k) for v in use[p] for k in (0, 1)]) for p in pairs])
        foreign = np.mean([effect(lambda v, p, m, k: new[v, p][s, side, m, k]["score"]) for s in DAWCY], 0)
        row["wpływ własnych zdań minus obcych, trzech dawców"] = boot(gain - foreign)
        tail = effect(lambda v, p, m, k: new[v, p][0, side, m, k]["score"])
        row["wpływ z dłuższą ciszą na końcu pliku"] = boot(tail)
        moved = [abs(new[v, p][0, side, m, k]["score"] - table[v, p, side, m, k]["roznica_ocen"]) for p in pairs for v in use[p] for m, k in both]
        row["zmiana jednej oceny przez dłuższą ciszę, średnia i największa"] = [float(np.mean(moved)), float(max(moved))]
        rows = []
        for layer in range(18):
            centre = {v: np.concatenate([own[v, p]["runs"]["bez podpowiedzi", 0, 0]["layers0"][layer] for p in pairs_b()]).astype(np.float64).mean(0) for v in voices}
            one = lambda v, get: same_side({(m, k): unit(get(m, k).astype(np.float64) - centre[v]) for m, k in both})
            mine = np.array([np.mean([one(v, lambda m, k: own[v, p]["runs"][side, m, k]["layers0"][layer]) for v in use[p]]) for p in pairs])
            other = np.array([np.mean([one(v, lambda m, k: new[v, p][s, side, m, k]["layers"][layer]) for v in use[p] for s in DAWCY]) for p in pairs])
            rows.append(dict(opis=NAMES[layer], wlasne=boot(mine), obce=boot(other), roznica=boot(mine - other),
                             dwa_rzeczowniki=boot(mine[noun]), inna_gramatyka=boot(mine[~noun])))
        row["warstwy"] = rows
    return out


if __name__ == "__main__":
    folder, work = sys.argv[1:3]
    report = dict(a=part_a(work), b=part_b(folder, work))
    (HERE / "po_fakcie.json").write_text(json.dumps(short(report), ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    p = lambda x: f"{100 * x[0]:.0f} ({100 * x[1]:.0f}–{100 * x[2]:.0f})"
    for r in report["a"]["odleglosci"]:
        print(f"{r['opis']:8}", *[f"{k}: {p(v)} |" for k, v in r.items() if isinstance(v, list)], f"{r['wsrod_162']:.2f} {r['wsrod_162_po_160ms']:.2f}")
    for k, v in report["a"]["rozejscie_wobec_nieprzesunietego_dzwieku"].items():
        print(k, "→", v)
    for side, row in report["b"].items():
        print("==", side)
        for k, v in row.items():
            if k != "warstwy":
                print(f"  {k:66}", [round(x, 2) for x in v] if isinstance(v, list) else round(v, 2))
        for r in row["warstwy"]:
            print(f"  {r['opis']:8}", *[f"{k} {p(r[k])} |" for k in ("wlasne", "obce", "roznica", "dwa_rzeczowniki", "inna_gramatyka")])
