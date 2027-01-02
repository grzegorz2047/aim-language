"""Do equally long changes in other directions move the attention as the marks do? Only saved numbers of the fifth trial, no model. Questions: PYTANIA.md.
Use: uwaga.py RAW.json | uwaga.py RAW.json table"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

DRAWS, NOTE, NONE = 10000, "with the note", "without the note"
KINDS, KNOWN = ("other neurons", "random direction"), (NOTE, "pair", "mark only")
FIRST, MARKS = "to the first place", "to marks own"
NAMES = {MARKS: "oznaczone słowa", FIRST: "pierwsze miejsce"}

def load(path):
    b = Path(path).read_bytes(); d = json.loads(b); assert d["format"] == "zagadka 5 raw 1" and d["texts_done"] == len(d["words"]), "not a finished raw file of the fifth trial"
    return hashlib.sha256(b).hexdigest(), {c: {k: np.array(v, float) for k, v in q.items()} for c, q in d["values"].items()}

def measure(v):
    """Changes from the run without the note. Returns {condition: {measure: texts x heads}}, harm per text, names of the draws of each kind."""
    draws = {k: [c for c in v if c.startswith(k + " ")] for k in KINDS}; assert all(draws.values()) and len({len(c) for c in draws.values()}) == 1
    names = [NOTE, "pair", "mark only", "pair times 1.5", "pair turned round", *sum(draws.values(), [])]; keys = [k for k in v[NONE] if k in (FIRST, MARKS) or k.endswith(" margin")]
    moved = {c: {k: v[c][k].reshape(len(v[c][k]), -1) - v[NONE][k].reshape(len(v[c][k]), -1) for k in keys} for c in names}; harm = {c: v[NONE]["lead"] - v[c]["lead"] for c in names}
    for k, c in draws.items(): moved[k] = {q: np.mean([moved[x][q] for x in c], 0) for q in keys}; harm[k] = np.mean([harm[x] for x in c], 0)
    for x in (*moved.values(), {"": np.stack(list(harm.values()))}): assert all(np.isfinite(q).all() for q in x.values()), "numbers that are not finite"
    return moved, harm, draws

def ratio(a, b, ix):
    """Mean of a by mean of b over texts. Interval: texts drawn again, both from the same draw. No interval if b is not clearly on one side of zero."""
    top, low = a[ix].mean(1), b[ix].mean(1); ok = low.min() > 0 or low.max() < 0
    return dict(share=float(a.mean() / b.mean()), range=[float(x) for x in np.percentile(top / low, [2.5, 97.5])] if ok else [float("nan")] * 2)

HALF, LITTLE, BACK = "co najmniej w połowie tak mocno", "najwyżej 15%", "w drugą stronę"
NO_ANSWER = "brak prostego wniosku"

def verdict(s):
    lo, hi = s["range"]; return HALF if lo >= .5 else BACK if hi <= -.15 else LITTLE if lo >= -.15 and hi <= .15 else "od 15% do połowy" if lo >= .15 and hi <= .5 else "nierozstrzygnięte"

def conclusion(r):
    """r: for each kind the two questions, the harm of the control, and what single directions and single heads do (so that opposite moves cannot pass as none)."""
    if min(r[q]["harm"] for q in KINDS) < .5: return NO_ANSWER   # a control that does not harm says nothing about ways to harm
    if all(r[q][MARKS]["verdict"] in (LITTLE, BACK) and max(r[q][MARKS]["each"]) < .5 and r[q]["strongest head"] < .5 for q in KINDS):
        return "inne zmiany psują kopiowanie prawie bez ściągania uwagi głowic warstw 3–9 na te słowa, więc to ściąganie nie jest konieczne do szkody. Uwaga schodzi z pierwszego miejsca: " + ", ".join(f"{q} {r[q][FIRST]['verdict']}" for q in KINDS)
    if all(r[q][k]["verdict"] == HALF and min(r[q][k]["each"]) > .15 for q in KINDS for k in (MARKS, FIRST)):
        return "średnia uwaga głowic warstw 3–9 przesuwa się przy innych zmianach w tę samą stronę i co najmniej w połowie tak mocno, więc te dwie średnie nie odróżniają znaczników od innych zmian"
    return NO_ANSWER

def analyse(v):
    moved, harm, draws = measure(v); n = len(harm[NOTE]); ix = np.random.default_rng(5).integers(n, size=(DRAWS, n)); text = lambda c, k: moved[c][k].mean(1); heads = lambda c: moved[c][MARKS].mean(0); r = {}
    for q in KINDS: r[q] = {k: (s := ratio(text(q, k), text("pair", k), ix)) | dict(verdict=verdict(s), each=[float(text(c, k).mean() / text("pair", k).mean()) for c in draws[q]]) for k in (MARKS, FIRST)} | {"harm": float(harm[q].mean() / harm[NOTE].mean()), "strongest head": float(max(heads(c).max() for c in draws[q]) / heads("pair").max())}
    def alike(c, k):
        a, b = moved[c][k].mean(0), moved[NOTE][k].mean(0); return float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) > 0 and np.ptp(b) > 0 else None
    line = lambda c: dict(harm=float(harm[c].mean() / harm[NOTE].mean()), marks=float(text(c, MARKS).mean()), first=float(text(c, FIRST).mean()), margins={k.split()[0]: float(x.mean()) for k, x in moved[c].items() if k.endswith(" margin")}, heads_up=int((heads(c) > .01).sum()), top=float(heads(c).max()), heads_marks=alike(c, MARKS), heads_first=alike(c, FIRST))
    return dict(questions=r, conclusion=conclusion(r), lines={c: line(c) for c in (*KNOWN, "pair times 1.5", "pair turned round", *KINDS)}, draws={q: {c: line(c) for c in draws[q]} for q in KINDS}, texts=n, heads=moved["pair"][MARKS].shape[1])

def show(r):
    num = lambda x: "none" if x is None else f"{x:+.3f}"
    print("TEXTS", r["texts"], "HEADS", r["heads"]); print("\nQUESTIONS. Change of attention in a control, as a part of the change with the pair")
    for q in KINDS: print(f"   {q}:", *(f"{NAMES[k]}: {s['verdict']} {s['share']:.3f} [{s['range'][0]:.3f} {s['range'][1]:.3f}];" for k, s in ((k, r["questions"][q][k]) for k in (MARKS, FIRST))), "single directions", *(f"{NAMES[k]} {min(r['questions'][q][k]['each']):.3f} to {max(r['questions'][q][k]['each']):.3f};" for k in (MARKS, FIRST)), f"strongest single head to marked words {r['questions'][q]['strongest head']:.3f} of the pair's strongest")
    print("\nBESIDE. Harm as a part of the harm of the note; attention to marked words and to the first place, change from the run without the note; heads that look at marked words more by 0.01 and the largest change of one head; the same heads as with the note (correlation over heads, marks and first); scores of the copying heads")
    for group in (r["lines"], *r["draws"].values()):
        for c, x in group.items(): print(f"   {c}: harm {x['harm']:.3f} marks {x['marks']:+.4f} first {x['first']:+.4f} | up {x['heads_up']} top {x['top']:+.3f} | heads {num(x['heads_marks'])} {num(x['heads_first'])} |", *(f"{h} {y:+.3f}" for h, y in x["margins"].items()))
    print("\nWNIOSEK:", r["conclusion"])

def table(v):
    """One line for a text: attention to marked words and to the first place, means over heads, in ten-thousandths."""
    moved, _, _ = measure(v); cols = [(c, k) for k in (MARKS, FIRST) for c in ("pair", *KINDS)]; t = "\n".join([" | ".join(f"{c}, {k}" for c, k in cols), *(" ".join(f"{1e4 * moved[c][k][i].mean():.2f}" for c, k in cols) for i in range(len(moved["pair"][MARKS])))]) + "\n"
    print(t + "sha256 of the table", hashlib.sha256(t.encode()).hexdigest())

def main(a):
    sys.stdout.reconfigure(encoding="utf-8")
    if len(a) not in (1, 2) or a[1:] not in ([], ["table"]): raise SystemExit("usage: uwaga.py RAW.json [table]")
    h, v = load(a[0]); print("RAW sha256", h); table(v) if a[1:] else show(analyse(v))

if __name__ == "__main__": main(sys.argv[1:])
