"""Kontrole kroku 1: pętla wstawiona do jednej warstwy przez zmianę kodu AIM.

    python research/debugger/wstrzykiwanie/sprawdz_petla.py

Granicę różnic zapisano przed pierwszym porównaniem. Różnica w każdym wierszu (słowie) musi być nie większa niż
GRANICA kroków zapisu liczby, liczonych od największej wartości w tym wierszu. Krok to 2^-23 dla FP32 i 2^-52 dla FP64.
Skąd 256: program i debugger dodają te same liczby w innej kolejności. Najdłuższa suma ma 1536 składników, a dwie
rundy to cztery takie bloki. Typowy błąd rośnie jak pierwiastek z liczby składników, czyli do około 40 kroków na blok.
"""

import difflib
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
from onnx import numpy_helper

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import uruchom
import wagi
from netdbg.model import FILES
from netdbg.runner import Runner

GRANICA = 256
PROGRAMS = ("zwykla", "alfa-0", "alfa-025", "alfa-1", "dwie-rundy", "zepsuta")
FOLDER = HERE / "petla"
COMPILER = {"druga runda dostaje stan sprzed pierwszej"}   # Ten błąd ma odrzucić już kompilator. Pozostałe: porównanie.


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rewrite(path, digest, words, double, change):
    text = path.read_text("utf-8")
    text = re.sub(r"\[(f32|i64); [\d, ]+\]", lambda m: re.sub(rf"\b{wagi.WORDS}\b", str(words), m[0]), text)
    text = re.sub(r'sha256 "\w+"', f'sha256 "{digest}"', text)
    if double:
        text = text.replace("[f32;", "[f64;")
        text = re.sub(r"let (\w+) = (vector_f32\(.*\))", r"let \1_f32 = \2\n    let \1 = f64(\1_f32)", text)
    if change and path.stem == change[0]:
        if text.count(change[1]) != 1:
            raise ValueError(f"Nie znajduję jednego miejsca do zmiany: {change[1]}")
        text = text.replace(change[1], change[2])
    return text


def variant(model, folder, layer=wagi.LAYER, words=wagi.WORDS, double=False, change=None):
    """Przepisz programy do katalogu dla innej długości tekstu, FP64 albo z celowym błędem. Działania zostają te same."""
    arrays = wagi.tables(model, layer, words)
    if double:
        arrays = {k: v.astype(np.float64) if v.dtype == np.float32 else v for k, v in arrays.items()}
        arrays["eps"] = np.array([model.cfg.eps])
    data = wagi.pack(arrays)
    (folder / f"warstwa-{wagi.LAYER}.safetensors").write_bytes(data)
    for path in FOLDER.glob("*.aim"):
        (folder / path.name).write_text(rewrite(path, sha(data), words, double, change), "utf-8", newline="\n")
    return folder


def expected(runner, layer, h):
    """Osobny rachunek debuggera (NumPy) dla każdej wersji."""
    h1 = uruchom.layer(runner, layer, h)
    h2 = uruchom.layer(runner, layer, h1)
    loop = {a: h1 + h.dtype.type(a) * (h2 - h1) for a in (0, 0.25, 1)}
    return {"zwykla": h1, "alfa-0": loop[0], "alfa-025": loop[0.25], "alfa-1": loop[1], "dwie-rundy": h2}


def finite(x):
    """NaN przechodzi przez max i min Pythona, a porównanie z nim bywa prawdą. Dlatego taki wynik przerywa kontrolę."""
    if not np.isfinite(x):
        raise FloatingPointError("Różnica nie jest skończoną liczbą. Program albo debugger dał NaN lub nieskończoność.")
    return float(x)


def distance(a, b):
    """Największa różnica w krokach zapisu, liczonych od największej wartości w wierszu."""
    unit = np.finfo(b.dtype).eps * np.abs(b).max(1, keepdims=True)
    return finite((np.abs(a - b) / unit).max())


def typical(a, b):
    """To samo, ale w krokach liczonych od typowej wartości w wierszu (pierwiastek ze średniej kwadratów). Tylko opis."""
    unit = np.finfo(b.dtype).eps * np.sqrt(np.square(b).mean(1, keepdims=True))
    return finite((np.abs(a - b) / unit).max())


def same_bits(a, b):
    return a.dtype == b.dtype and a.tobytes() == b.tobytes()


def position_tables_ok(model, layer=wagi.LAYER, words=wagi.WORDS):
    """Kosinusy, sinusy i podział na grupy porównane ze wzorem. Debugger i AIM biorą je z tego samego miejsca."""
    c, t = model.cfg, wagi.tables(model, layer, words)
    angle = np.arange(words)[:, None] * float(c.theta) ** (-2 * np.arange(c.head // 2) / c.head)
    angle = np.concatenate([angle, angle], 1)
    return bool(np.abs(t["kosinus"] - np.cos(angle)).max() < 1e-6 and np.abs(t["sinus"] - np.sin(angle)).max() < 1e-6
                and t["grupa"].tolist() == [h // (c.heads // c.groups) for h in range(c.heads)])


def shipped(program, arrays, states, wanted):
    """Ocena programu z katalogu, tego samego, który uruchamia użytkownik: jego tablice i wyniki."""
    facts = graph_facts(program, arrays, tuple(arrays))
    return {"tablice_zgodne": facts["tylko_znane_tablice"] and facts["te_same_co_w_modelu"],
            "kroki_od_debuggera": max(distance(program(x), w) for x, w in zip(states, wanted))}


def shipped_ok(files):
    return all(f["tablice_zgodne"] and f["kroki_od_debuggera"] <= GRANICA for f in files.values())


def graph_facts(program, arrays, names=wagi.LEARNED):
    """Co naprawdę jest w zbudowanym grafie ONNX: tablice, ich sumy i liczba użyć."""
    g = program.graph.graph
    stored = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    uses = {name: sum(list(n.input).count(name) for n in g.node) for name in stored}
    return {"tablice": len(stored), "bajty_tablic": sum(v.nbytes for v in stored.values()), "dzialania": len(g.node),
            "tylko_znane_tablice": stored.keys() == arrays.keys(),
            "liczby_w_stalych": sum(int(np.prod(n.attribute[0].t.dims)) for n in g.node if n.op_type == "Constant"),
            "te_same_co_w_modelu": all(same_bits(stored[k], np.ascontiguousarray(arrays[k])) for k in names),
            "zadna_nie_powtorzona": len({v.tobytes() for v in stored.values()}) == len(stored),
            "uzycia_wyuczonych": sorted({uses[k] for k in names})}


def check(model, layer, sentences, words=(wagi.WORDS, 9)):
    """Wszystkie kontrole na podanym modelu. sentences: listy numerów tokenów."""
    runner, out = Runner(model), {"granica_krokow": GRANICA, "porownania": [], "graf": {}, "bledy": {}}
    for T in words:
        for double in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                folder = variant(model, Path(tmp), layer, T, double)
                programs = {n: uruchom.Program(folder / f"{n}.aim") for n in PROGRAMS}
                if T == wagi.WORDS and not double:
                    out["graf"] = {n: graph_facts(p, wagi.tables(model, layer, T)) for n, p in programs.items()}
                for number, ids in enumerate(sentences):
                    if len(ids) > T:
                        continue
                    h = uruchom.before(runner, ids, layer, T)
                    h = h.astype(np.float64) if double else h
                    want, got = expected(runner, layer, h), {n: p(h) for n, p in programs.items()}
                    # Dwa zaokrąglenia: przy odejmowaniu i przy dodawaniu. Granica wynika z zasad zapisu liczb.
                    d = np.abs(got["dwie-rundy"].astype(np.longdouble) - got["zwykla"])
                    room = np.finfo(h.dtype).eps / 2 * (d + np.abs(got["alfa-1"])) * 1.001
                    changed = ids[:-1] + [(ids[-1] + 1) % model.cfg.vocab]
                    other = uruchom.before(runner, changed, layer, T).astype(h.dtype)
                    n = len(ids) - 1
                    out["porownania"].append({
                        "dlugosc_programu": T, "slowa": len(ids), "zdanie": number, "liczby": "FP64" if double else "FP32",
                        "kroki_od_debuggera": {k: distance(got[k], want[k]) for k in want},
                        "kroki_od_typowej_wartosci": max(typical(got[k], want[k]) for k in want),
                        "alfa_0_te_same_bity_co_zwykla": same_bits(got["alfa-0"], got["zwykla"]),
                        "alfa_1_w_granicy_od_dwoch_rund": bool((np.abs(got["alfa-1"].astype(np.longdouble) - got["dwie-rundy"]) <= room).all()),
                        "alfa_025_zmiana_w_krokach": distance(got["alfa-025"], got["zwykla"]),
                        "zepsuta_kroki_od_wlasciwej": distance(got["zepsuta"], want["alfa-025"]),
                        "wczesniejsze_slowa_bez_zmian": n == 0 or same_bits(h[:n], other[:n]) and all(same_bits(p(other)[:n], got[k][:n]) for k, p in programs.items()),
                        "ostatnie_slowo_zmienione": not same_bits(programs["alfa-025"](other)[n], got["alfa-025"][n])})
    h = uruchom.before(runner, sentences[0], layer, wagi.WORDS)
    want = expected(runner, layer, h)
    for title, change, right in (
            ("odwrócony znak alfa", ("alfa-025", "h1 + ile", "h1 - ile"), "alfa-025"),
            ("zmiana liczona w złą stronę", ("alfa-1", "h2 - h1", "h1 - h2"), "alfa-1"),
            ("druga runda dostaje stan sprzed pierwszej", ("dwie-rundy", "wynik = siec.warstwa(h1,", "wynik = siec.warstwa(h,"), "dwie-rundy"),
            ("trzecia runda zamiast drugiej", ("alfa-1", "h1 + ile", "h2 + ile"), "alfa-1"),
            ("druga runda z zamienionymi normalizacjami", ("alfa-025", "siec.warstwa(h1, waga1, waga2,", "siec.warstwa(h1, waga2, waga1,"), "alfa-025")):
        with tempfile.TemporaryDirectory() as tmp:
            folder = variant(model, Path(tmp), layer, change=change)   # Poza try: brak miejsca na zmianę ma przerwać kontrolę.
            try:
                got = uruchom.Program(folder / f"{change[0]}.aim")(h)
                out["bledy"][title] = {"kroki_od_wlasciwej": distance(got, want[right])}
            except ValueError as error:
                out["bledy"][title] = {"odrzucil_kompilator": str(error)}
    return out


def verdict(out):
    """Lista zasad i odpowiedź, czy każda jest spełniona."""
    rows, graph = out["porownania"], out["graf"]
    plain, others = graph["zwykla"], [graph[n] for n in PROGRAMS if n != "zwykla"]
    return {
        "wynik zgodny z debuggerem": max(max(r["kroki_od_debuggera"].values()) for r in rows) <= GRANICA,
        "alfa 0 daje te same bity co zwykła warstwa": all(r["alfa_0_te_same_bity_co_zwykla"] for r in rows),
        "alfa 1 zgadza się z dwiema rundami": all(r["alfa_1_w_granicy_od_dwoch_rund"] for r in rows),
        "alfa 0,25 zmienia wynik": min(r["alfa_025_zmiana_w_krokach"] for r in rows) > GRANICA,
        "zepsuta wersja odrzucona": min(r["zepsuta_kroki_od_wlasciwej"] for r in rows) > GRANICA,
        "pozostałe błędy odrzucone": all(t in COMPILER if "odrzucil_kompilator" in x else x["kroki_od_wlasciwej"] > GRANICA for t, x in out["bledy"].items()),
        "wagi w grafie te same co w modelu": all(g["te_same_co_w_modelu"] for g in graph.values()),
        "druga runda bez kopii wag": all(g["bajty_tablic"] == plain["bajty_tablic"] and g["zadna_nie_powtorzona"] and g["uzycia_wyuczonych"] == [2]
                                          and g["liczby_w_stalych"] <= 1 for g in others) and plain["uzycia_wyuczonych"] == [1],
        "wcześniejsze słowa nie widzą ostatniego": all(r["wczesniejsze_slowa_bez_zmian"] and r["ostatnie_slowo_zmienione"] for r in rows)}


def code_facts():
    """Sumy plików i liczba wierszy, którymi wersje różnią się od zwykłej."""
    base = (FOLDER / "zwykla.aim").read_text("utf-8").splitlines()[1:]
    out = {}
    for n in PROGRAMS:
        text = (FOLDER / f"{n}.aim").read_text("utf-8")
        diff = [x for x in difflib.ndiff(base, text.splitlines()[1:]) if x[0] in "+-"]
        out[n] = {"sha256": sha(text.encode()), "dodane_wiersze": sum(x[0] == "+" for x in diff), "usuniete_wiersze": sum(x[0] == "-" for x in diff)}
    return {"uruchom.py": sha((HERE / "uruchom.py").read_bytes()), "warstwa.aim": sha((FOLDER / "warstwa.aim").read_bytes()), "programy": out}


def answers(model):
    """Odpowiedzi całej sieci i ocena programów, z plików takich, jakie są w katalogu."""
    runner, programs, out = Runner(model), {n: uruchom.Program(FOLDER / f"{n}.aim") for n in PROGRAMS}, []
    states = [uruchom.before(runner, model.encode(t), wagi.LAYER, wagi.WORDS) for t in uruchom.SENTENCES]
    want = [expected(runner, wagi.LAYER, x) for x in states]
    for w, x in zip(want, states):   # Zepsuta wersja ma robić dokładnie to, co mówi jej opis: h1 + 0,25·(F(h) − h1) = h1.
        w["zepsuta"] = w["zwykla"]
    files = {n: shipped(p, wagi.tables(model), states, [w[n] for w in want]) for n, p in programs.items()}
    for text in uruchom.SENTENCES:
        ids = model.encode(text)
        x = uruchom.before(runner, ids, wagi.LAYER, wagi.WORDS)
        plain = uruchom.after(runner, uruchom.layer(runner, wagi.LAYER, x), wagi.LAYER, len(ids) - 1)
        logits = {n: uruchom.after(runner, p(x), wagi.LAYER, len(ids) - 1) for n, p in programs.items()}
        out.append({"zdanie": text, "debugger": uruchom.top(model, plain), **{n: uruchom.top(model, v) for n, v in logits.items()},
                    "najwieksza_zmiana_logitu": {n: finite(np.abs(v - logits["zwykla"]).max()) for n, v in logits.items()}})
    return out, files


def main():
    model = wagi.original()
    out = check(model, wagi.LAYER, [model.encode(t) for t in uruchom.SENTENCES])
    rules, (replies, files) = verdict(out), answers(model)
    rules["programy z katalogu zgodne z modelem i debuggerem"] = shipped_ok(files)
    rules["kosinusy, sinusy i grupy zgodne ze wzorem"] = position_tables_ok(model)
    result = {"warstwa": wagi.LAYER, "model": FILES["model.safetensors"], "kod": code_facts(), "zasady": rules, "odpowiedzi": replies, "programy_z_katalogu": files, **out}
    (FOLDER / "wynik.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")
    for text, ok in rules.items():
        print("tak" if ok else "NIE", text)
    for row in result["odpowiedzi"]:
        print(row["zdanie"])
        for n in ("debugger", *PROGRAMS):
            print(f"   {n:11}", row[n])
    sys.exit(0 if all(rules.values()) else 1)


if __name__ == "__main__":
    main()
