"""Kontrole kroku 3: wcześniejsze wyjście sterowane programem decyzji.

    python research/debugger/wstrzykiwanie/sprawdz_wyjscie.py

Granice zapisano w repozytorium przed pierwszym porównaniem z debuggerem.
"""

import json
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import sprawdz_petla as petla
import uruchom
import wagi
from uruchom_wyjscie import Chain, Decision, answer
from netdbg.model import FILES
from netdbg.runner import Runner

FOLDER, LIMIT = HERE / "wyjscie", 700
CZESC = petla.GRANICA                         # Jedna część, ten sam stan na wejściu: kroki jak w kroku 1.
CALOSC = 3 * petla.GRANICA                    # Wszystkie części po kolei, każda na wyniku poprzedniej.
SYGNAL = {"FP32": 0.5, "FP64": 1e-6}          # Największa różnica sygnału, w promilach.
LOGIT = 0.01                                  # Największa różnica logitu przy odczycie.
MORE = ("The capital of Germany is", "Water freezes at zero degrees", "The sun rises in the", "She opened the door and")
DECISIONS = ("zwykla", "prog", "zepsuta")


class Meter:
    """Własny licznik kontroli, założony na sesję ONNX Runtime. Nie zależy od licznika w uruchom_wyjscie.py."""

    def __init__(self, session, allowed):
        self.session, self.allowed, self.outputs = session, allowed, []

    def run(self, *a):
        if not self.allowed:
            raise RuntimeError("Ruszył program, który nie powinien.")
        self.outputs.append(self.session.run(*a)[0])
        return [self.outputs[-1]]


def metered(chain, allowed, call):
    """Wykonaj call z licznikiem na każdej części. Część o numerze allowed lub większym przerywa całość."""
    kept, chain.starts = [p.session for p in chain.programs], [0] * len(chain.programs)
    meters = [Meter(s, i < allowed) for i, s in enumerate(kept)]
    try:
        for p, m in zip(chain.programs, meters):
            p.session = m
        return call(), meters
    finally:
        for p, s in zip(chain.programs, kept):
            p.session = s


def groups(a, b, n):
    """Różnica w krokach osobno: pierwsze słowo, pozostałe słowa zdania i puste miejsca."""
    return {"pierwsze_slowo": petla.distance(a[:1], b[:1]), "pozostale_slowa": petla.distance(a[1:n + 1], b[1:n + 1]) if n else 0.0,
            "puste_miejsca": petla.distance(a[n + 1:], b[n + 1:]) if len(a) > n + 1 else 0.0}


SAYS = {"zwykla": lambda s: False, "prog": lambda s: np.rint(s) >= LIMIT, "zepsuta": lambda s: np.rint(s) < LIMIT}


def stopping(name, signals):
    """Numer ostatniej części, która według sygnałów debuggera powinna ruszyć."""
    return next((i for i, s in enumerate(signals) if SAYS[name](s)), len(signals))


def variant(model, layers, folder, words=wagi.WORDS, double=False, change=None):
    """Te same programy dla innej długości, FP64 albo z celowym błędem. Numery plików zostają, zmieniają się wagi."""
    digests = {}
    for ((name, _), arrays), number in zip(wagi.parts(model, layers, words).items(), wagi.SIGNAL + (wagi.LAST,)):
        if double:
            arrays = {k: v.astype(np.float64) if v.dtype == np.float32 else v for k, v in arrays.items()} | {"eps": np.array([model.cfg.eps])}
        data = wagi.pack(arrays)
        (folder / f"{name}-{number}.safetensors").write_bytes(data)
        digests[f"czesc-{number}"] = petla.sha(data)
    for path in FOLDER.glob("*.aim"):
        text = path.read_text("utf-8")
        if not path.stem.startswith("decyzja"):
            text = petla.rewrite(path, digests.get(path.stem, "0"), words, double, change)
        (folder / path.name).write_text(text, "utf-8", newline="\n")
    return folder


def reading(runner, x):
    """Osobny sygnał debuggera: szansa najlepszego z pierwszych wierszy tabeli słów, w promilach."""
    logits = runner.answer_logits(x)[:wagi.ROWS].astype(np.float64)
    p = np.exp(logits - logits.max())
    return 1000 / p.sum()


def check(model, layers, sentences, words=(wagi.WORDS, 9)):
    runner = Runner(model)
    out = {"granice": {"czesc": CZESC, "calosc": CALOSC, "sygnal": SYGNAL, "logit": LOGIT}, "przebiegi": [], "bledy": {}}
    decisions = {n: Decision(FOLDER / f"decyzja-{n}.aim") for n in DECISIONS}
    answers = {n: [d(i) for i in range(1001)] for n, d in decisions.items()}
    out["decyzje_dla_wszystkich_liczb"] = {
        "zwykla": answers["zwykla"] == ["dalej"] * 1001,
        "prog": answers["prog"] == ["koniec" if i >= LIMIT else "dalej" for i in range(1001)],
        "zepsuta_zawsze_odwrotnie": all(a != b for a, b in zip(answers["prog"], answers["zepsuta"]))}
    for T in words:
        for double in (False, True):
            kind = "FP64" if double else "FP32"
            with tempfile.TemporaryDirectory() as tmp:
                chain = Chain(variant(model, layers, Path(tmp), T, double))
                if T == wagi.WORDS and not double:
                    out["graf"] = [petla.graph_facts(p, a, tuple(wagi.LEARNED) + tuple(k for k in ("waga_odczytu", "tabela") if k in a)) for p, a in zip(chain.programs, wagi.parts(model, layers, T).values())]
                for number, ids in enumerate(sentences):
                    if len(ids) > T:
                        continue
                    out["przebiegi"].append({"dlugosc_programu": T, "slowa": len(ids), "zdanie": number, "liczby": kind,
                                             **sentence(runner, chain, decisions, layers, ids, T, double)})
    h = uruchom.before(runner, sentences[0], layers[0], wagi.WORDS)
    n, want = len(sentences[0]) - 1, [uruchom.layer(runner, layers[0], h)]
    want.append(reading(runner, want[0][n]))
    for title, change in (("oddany stan sprzed warstwy", ("czesc-27", "concat(stan, promile", "concat(h, promile")),
                          ("sygnał bez normalizacji", ("czesc-27", "siec.normalizuj(stan, waga_odczytu, eps)", "stan * waga_odczytu")),
                          ("sygnał ze stanu sprzed warstwy", ("czesc-27", "siec.normalizuj(stan, waga_odczytu, eps)", "siec.normalizuj(h, waga_odczytu, eps)"))):
        with tempfile.TemporaryDirectory() as tmp:
            got = uruchom.Program(variant(model, layers, Path(tmp), change=change) / "czesc-27.aim")(h)
            out["bledy"][title] = {"kroki_stanu": petla.distance(got[:, :-1], want[0]), "roznica_sygnalu": petla.finite(abs(float(got[n, -1]) - want[1]))}
    return out


def sentence(runner, chain, decisions, layers, ids, T, double):
    n, vocab = len(ids) - 1, runner.cfg.vocab
    h = uruchom.before(runner, ids, layers[0], T)
    h = h.astype(np.float64) if double else h
    # Debugger liczy każdą warstwę sam, od tego samego stanu początkowego.
    states, x = [], h
    for l in layers:
        x = uruchom.layer(runner, l, x)
        states.append(x)
    signals = [reading(runner, x[n]) for x in states[:-1]]
    # Osobno każda część na wejściu od debuggera.
    alone = [petla.distance(p(a)[:, :h.shape[1]], b) for p, a, b in zip(chain.programs, [h] + states, states)]
    other = uruchom.before(runner, ids[:-1] + [(ids[-1] + 1) % vocab], layers[0], T).astype(h.dtype)
    row = {"kroki_czesci": alone, "kroki_czesci_wedlug_miejsca": [groups(p(a)[:, :h.shape[1]], b, n) for p, a, b in zip(chain.programs, [h] + states, states)],
            "sygnal_debuggera": signals, "wersje": {},
           "wczesniejsze_slowa_bez_zmian": n == 0 or all(petla.same_bits(p(other)[:n], p(h)[:n]) for p in chain.programs)}

    # Jeden prawdziwy pełny przebieg. Zapisujemy stan po każdej części, żeby porównać z nim wcześniejsze wyjścia.
    full = [m.outputs[0][:, :h.shape[1]] for m in metered(chain, len(layers), lambda: chain(h, n, lambda _: "dalej"))[1]]
    for name, decision in decisions.items():
        stop = stopping(name, signals)
        (state, last, got), meters = metered(chain, stop + 1, lambda: chain(h, n, decision))
        mine, theirs = runner.answer_logits(state[n]), runner.answer_logits(states[stop][n])
        row["wersje"][name] = {
            "uruchomienia": [len(m.outputs) for m in meters], "licznik_programu": list(chain.starts), "oczekiwane": [int(i <= stop) for i in range(len(layers))], "ostatnia_czesc": chain.layers.index(last),
            "roznica_sygnalu": max((petla.finite(abs(a - b)) for a, b in zip(got, signals)), default=0.0), "sygnaly": got,
            "kroki_stanu": petla.distance(state, states[stop]), "kroki_wedlug_miejsca": groups(state, states[stop], n), "te_same_bity_co_pelny_przebieg": petla.same_bits(state, full[stop]),
            "roznica_logitow": petla.finite(np.abs(mine - theirs).max()), "to_samo_pierwsze_slowo": int(mine.argmax()) == int(theirs.argmax())}
    return row


def answers(model, layers):
    """Pliki z katalogu, te same, które uruchamia użytkownik: tablice, odpowiedzi i liczba uruchomień."""
    runner, chain, out = Runner(model), Chain(FOLDER), []
    arrays = list(wagi.parts(model).values())
    facts = [petla.graph_facts(p, a, tuple(a)) for p, a in zip(chain.programs, arrays, strict=True)]
    files = chain.layers == layers and all(f["tylko_znane_tablice"] and f["te_same_co_w_modelu"] for f in facts)
    for text in uruchom.SENTENCES:
        ids = model.encode(text)
        states, x = [], uruchom.before(runner, ids, layers[0], wagi.WORDS)
        for l in layers:
            x = uruchom.layer(runner, l, x)
            states.append(x[len(ids) - 1])
        row = {"zdanie": text, "wersje": {}}
        for name in DECISIONS:
            stop = stopping(name, [reading(runner, s) for s in states[:-1]])
            (logits, signals, starts), meters = metered(chain, stop + 1, lambda: answer(runner, chain, Decision(FOLDER / f"decyzja-{name}.aim"), text))
            row["wersje"][name] = {"odpowiedz": uruchom.top(model, logits), "sygnaly": signals, "uruchomienia": [len(m.outputs) for m in meters], "licznik_programu": starts,
                                   "oczekiwane": [int(i <= stop) for i in range(len(layers))], "roznica_logitow": petla.finite(np.abs(logits - runner.answer_logits(states[stop])).max())}
        out.append(row)
    good = all(v["uruchomienia"] == v["licznik_programu"] == v["oczekiwane"] and v["roznica_logitow"] <= LOGIT for r in out for v in r["wersje"].values())
    return out, bool(files and good)


def verdict(out):
    rows, graph = out["przebiegi"], out["graf"]
    runs = [(r, n, v) for r in rows for n, v in r["wersje"].items()]
    paths = {(r["dlugosc_programu"], r["liczby"], r["zdanie"]): {n: v["uruchomienia"] for n, v in r["wersje"].items()} for r in rows}
    return {
        "każda część zgodna z debuggerem": max(max(r["kroki_czesci"]) for r in rows) <= CZESC,
        "cały przebieg zgodny z debuggerem": max(v["kroki_stanu"] for _, _, v in runs) <= CALOSC,
        "sygnał zgodny z debuggerem": all(v["roznica_sygnalu"] <= SYGNAL[r["liczby"]] for r, _, v in runs),
        "program decyzji poprawny dla liczb 0–1000": all(out["decyzje_dla_wszystkich_liczb"].values()),
        "zwykła wersja uruchamia wszystko": all(all(p["zwykla"]) for p in paths.values()),
        "po „koniec” dalsze programy nie ruszyły": all(v["uruchomienia"] == v["licznik_programu"] == v["oczekiwane"] and v["ostatnia_czesc"] == sum(v["oczekiwane"]) - 1 for _, _, v in runs),
        "wyjście z progiem naprawdę coś pominęło i czasem szło do końca": {sum(p["prog"]) for p in paths.values()} >= {1, len(graph)},
        "wynik po „koniec” to stan z tego miejsca pełnego przebiegu": all(v["te_same_bity_co_pelny_przebieg"] for _, _, v in runs),
        "odpowiedź zgodna z odczytem debuggera w tym samym miejscu": all(v["roznica_logitow"] <= LOGIT and v["to_samo_pierwsze_slowo"] for _, _, v in runs),
        "zepsuta wersja odrzucona": all(p["zepsuta"] != p["prog"] for p in paths.values()),
        "pozostałe błędy odrzucone": all(x["kroki_stanu"] > CZESC or x["roznica_sygnalu"] > SYGNAL["FP32"] for x in out["bledy"].values()),
        "wagi w grafie te same co w modelu": all(g["te_same_co_w_modelu"] and g["zadna_nie_powtorzona"] and g["uzycia_wyuczonych"] == [1] for g in graph),
        "wcześniejsze słowa nie widzą ostatniego": all(r["wczesniejsze_slowa_bez_zmian"] for r in rows)}


def main():
    model = wagi.original()
    layers, texts = list(wagi.SIGNAL + (wagi.LAST,)), uruchom.SENTENCES + MORE
    out = check(model, layers, [model.encode(t) for t in texts])
    rules, (replies, good) = verdict(out), answers(model, layers)
    rules["programy z katalogu zgodne z modelem i debuggerem"] = good
    rules["opis warstwy ten sam co w kroku 1"] = (FOLDER / "warstwa.aim").read_bytes() == (petla.FOLDER / "warstwa.aim").read_bytes()
    code = {p.name: petla.sha(p.read_bytes()) for p in (HERE / "uruchom.py", HERE / "uruchom_wyjscie.py", *sorted(FOLDER.glob("*.aim")))}
    result = {"warstwy": layers, "model": FILES["model.safetensors"], "zdania": texts, "kod": code, "zasady": rules, "odpowiedzi": replies, **out}
    (FOLDER / "wynik.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")
    for text, ok in rules.items():
        print("tak" if ok else "NIE", text)
    sys.exit(0 if all(rules.values()) else 1)


if __name__ == "__main__":
    main()
