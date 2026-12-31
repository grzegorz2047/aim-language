"""Kontrole kroku 2: czytelna reguła w jednej głowicy i jeden wektor dodany do stanu.

    python research/debugger/wstrzykiwanie/sprawdz_regula.py

Granica różnic jest ta sama co w kroku 1 (GRANICA w sprawdz_petla.py), zapisana przed pierwszym uruchomieniem.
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
from netdbg import rules
from netdbg.model import FILES
from netdbg.runner import Runner

FOLDER, HEAD, STRENGTH = HERE / "regula", 0, 1
LOGIT = 0.01   # Granica z kroku 3. Dla reguły dopisana po pomiarze, który dał 0,00005.
IDLE = {"reguła dla głowicy 9, której nie ma": ("regula", "numer = vector_f32(values=[0])", "numer = vector_f32(values=[9])"),
        "kierunek z siłą 0": ("kierunek", "sila = vector_f32(values=[1])", "sila = vector_f32(values=[0])")}
PROGRAMS = {"zwykla": "warstwa", "regula": "regula", "kierunek": "kierunek", "oba": "oba", "zepsuta": "regula"}   # Program i jego plik wag.


def variant(model, direction, folder, layer=wagi.LAYER, words=wagi.WORDS, double=False, change=None):
    """Jak w kroku 1: te same programy dla innej długości, FP64 albo z celowym błędem."""
    learned, digests = wagi.tables(model, layer, words), {}
    for name, extra in wagi.added(model.cfg.heads, direction, words).items():
        arrays = learned | extra
        if double:
            arrays = {k: v.astype(np.float64) if v.dtype == np.float32 else v for k, v in arrays.items()} | {"eps": np.array([model.cfg.eps])}
        data = wagi.pack(arrays)
        (folder / f"{name}-{wagi.LAYER}.safetensors").write_bytes(data)
        digests[name] = petla.sha(data)
    for path in FOLDER.glob("*.aim"):
        digest = digests[PROGRAMS.get(path.stem, "warstwa")]
        (folder / path.name).write_text(petla.rewrite(path, digest, words, double, change), "utf-8", newline="\n")
    return folder


def ruled(runner, layer, h, head=HEAD):
    """Osobny rachunek debuggera: uwaga głowicy zastąpiona regułą z rules.py."""
    v, z = runner.attention(layer, h)[1:]
    z = z.copy()
    z[head] = rules.pattern("poprzednie", list(range(len(h)))).astype(h.dtype) @ v[runner.m.group(head)]
    x = h + z.transpose(1, 0, 2).reshape(len(h), -1) @ runner.m.layers[layer].o.T
    return x + runner.mlp(layer, x)[1] @ runner.m.layers[layer].down.T


def expected(runner, layer, h, direction):
    plain, rule, more = uruchom.layer(runner, layer, h), ruled(runner, layer, h), h.dtype.type(STRENGTH) * direction.astype(h.dtype)
    return {"zwykla": plain, "regula": rule, "kierunek": plain + more, "oba": rule + more}


def check(model, layer, sentences, direction, words=(wagi.WORDS, 9)):
    runner, out = Runner(model), {"granica_krokow": petla.GRANICA, "porownania": [], "graf": {}, "bledy": {}}
    direction = np.asarray(direction, np.float32)
    for T in words:
        for double in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                folder = variant(model, direction, Path(tmp), layer, T, double)
                programs = {n: uruchom.Program(folder / f"{n}.aim") for n in PROGRAMS}
                idle = {}
                for title, change in IDLE.items():
                    # Ta sama zmiana jednej liczby w już przepisanym programie. Musi trafić dokładnie w jedno miejsce.
                    path, old, new = folder / f"{change[0]}.aim", *(x.replace(" = ", "_f32 = " if double else " = ") for x in change[1:])
                    text = path.read_text("utf-8")
                    if text.count(old) != 1:
                        raise ValueError(f"Nie znajduję jednego miejsca do zmiany: {old}")
                    path.write_text(text.replace(old, new), "utf-8")
                    idle[title] = uruchom.Program(path)
                if T == wagi.WORDS and not double:
                    out["graf"] = {n: petla.graph_facts(p, wagi.tables(model, layer, T)) for n, p in programs.items()}
                for number, ids in enumerate(sentences):
                    if len(ids) > T:
                        continue
                    h = uruchom.before(runner, ids, layer, T)
                    h = h.astype(np.float64) if double else h
                    want, got = expected(runner, layer, h, direction), {n: p(h) for n, p in programs.items()}
                    n = len(ids) - 1
                    other = uruchom.before(runner, ids[:-1] + [(ids[-1] + 1) % model.cfg.vocab], layer, T).astype(h.dtype)
                    out["porownania"].append({
                        "dlugosc_programu": T, "slowa": len(ids), "zdanie": number, "liczby": "FP64" if double else "FP32",
                        "kroki_od_debuggera": {k: petla.distance(got[k], want[k]) for k in want},
                        "kroki_od_typowej_wartosci": max(petla.typical(got[k], want[k]) for k in want),
                        "zmiana_w_krokach": {k: petla.distance(got[k], got["zwykla"]) for k in ("regula", "kierunek", "oba")},
                        "zepsuta_kroki_od_wlasciwej": petla.distance(got["zepsuta"], want["regula"]),
                        "bez_skutku_te_same_bity": {t: petla.same_bits(p(h), got["zwykla"]) for t, p in idle.items()},
                        "zepsuta_to_regula_w_glowicy_1": petla.distance(got["zepsuta"], ruled(runner, layer, h, 1)),
                        "wczesniejsze_slowa_bez_zmian": n == 0 or all(petla.same_bits(p(other)[:n], got[k][:n]) for k, p in programs.items())})
    h = uruchom.before(runner, sentences[0], layer, wagi.WORDS)
    want = expected(runner, layer, h, direction)
    for title, change, right in (
            ("reguła patrzy na bieżące słowo", ("wlasna_regula", "min(kolumna, jeden)", "kolumna - kolumna"), None),
            ("reguła patrzy na następne słowo", ("wlasna_regula", "odleglosc - krok", "odleglosc + krok"), None),
            ("zły numer głowicy", ("oba", "numer = vector_f32(values=[0])", "numer = vector_f32(values=[8])"), "oba"),
            ("reguła dodana do uwagi zamiast w jej miejsce", ("wlasna_regula", "uwaga * inna", "uwaga * jeden"), None),
            ("odwrócony znak kierunku", ("kierunek", "po_warstwie + dodatek", "po_warstwie - dodatek"), "kierunek"),
            ("kierunek dodany przed MLP zamiast po warstwie", ("kierunek", "siec.normalizuj(srodek, waga2, eps)", "siec.normalizuj(srodek_z, waga2, eps)"), "kierunek")):
        with tempfile.TemporaryDirectory() as tmp:
            folder, name = variant(model, direction, Path(tmp), layer, change=change), right or "regula"
            if "srodek_z" in change[2]:
                path = folder / "kierunek.aim"
                text = path.read_text("utf-8")
                path.write_text(text.replace("    let x2", "    let srodek_z = srodek + kierunek\n    let x2"), "utf-8")
            out["bledy"][title] = {"kroki_od_wlasciwej": petla.distance(uruchom.Program(folder / f"{name}.aim")(h), want[name])}
    return out


def verdict(out):
    rows, graph, limit = out["porownania"], out["graf"], petla.GRANICA
    small = {"zwykla": 0, "regula": 16 + 9, "zepsuta": 16 + 9, "kierunek": 576, "oba": 16 + 9 + 576}   # Ile dodanych liczb wolno mieć.
    return {
        "wynik zgodny z debuggerem": max(max(r["kroki_od_debuggera"].values()) for r in rows) <= limit,
        "reguła i kierunek zmieniają wynik": min(min(r["zmiana_w_krokach"].values()) for r in rows) > limit,
        "mechanizm bez skutku daje te same bity co zwykła warstwa": all(all(r["bez_skutku_te_same_bity"].values()) for r in rows),
        "zepsuta wersja odrzucona": min(r["zepsuta_kroki_od_wlasciwej"] for r in rows) > limit,
        "zepsuta wersja to dokładnie reguła w głowicy 1": max(r["zepsuta_to_regula_w_glowicy_1"] for r in rows) <= limit,
        "pozostałe błędy odrzucone": all(x["kroki_od_wlasciwej"] > limit for x in out["bledy"].values()),
        "wagi w grafie te same co w modelu": all(g["te_same_co_w_modelu"] and g["uzycia_wyuczonych"] == [1] and g["zadna_nie_powtorzona"] for g in graph.values()),
        "dodano tylko małe dane": all(g["bajty_tablic"] - graph["zwykla"]["bajty_tablic"] == 4 * small[n] and g["liczby_w_stalych"] <= 3 for n, g in graph.items()),
        "wcześniejsze słowa nie widzą ostatniego": all(r["wczesniejsze_slowa_bez_zmian"] for r in rows)}


def answers(model, direction):
    """Odpowiedzi całej sieci i ocena programów z katalogu. Dla reguły także z osobnej zmiany „L15.H0~poprzednie” w debuggerze."""
    runner, programs, out = Runner(model), {n: uruchom.Program(FOLDER / f"{n}.aim") for n in PROGRAMS}, []
    states = [uruchom.before(runner, model.encode(t), wagi.LAYER, wagi.WORDS) for t in uruchom.SENTENCES]
    want = [expected(runner, wagi.LAYER, x, np.float32(direction)) | {"zepsuta": ruled(runner, wagi.LAYER, x, 1)} for x in states]
    learned, small = wagi.tables(model), wagi.added(model.cfg.heads, direction)
    files = {n: petla.shipped(p, learned | small[PROGRAMS[n]], states, [w[n] for w in want]) for n, p in programs.items()}
    for text in uruchom.SENTENCES:
        ids = model.encode(text)
        x = uruchom.before(runner, ids, wagi.LAYER, wagi.WORDS)
        logits = {n: uruchom.after(runner, p(x), wagi.LAYER, len(ids) - 1) for n, p in programs.items()}
        edited = runner.run(ids, [f"L{wagi.LAYER}.H{HEAD}~poprzednie"]).logits[-1]
        out.append({"zdanie": text, **{n: uruchom.top(model, v) for n, v in logits.items()}, "regula_w_debuggerze": uruchom.top(model, edited),
                    "roznica_logitow_regula_debugger": petla.finite(np.abs(edited - logits["regula"]).max())})
    return out, files


def main():
    model = wagi.original()
    saved = json.loads((FOLDER / "kierunek.json").read_text("utf-8"))["liczby"]
    out = check(model, wagi.LAYER, [model.encode(t) for t in uruchom.SENTENCES], saved)
    rules_, (replies, files) = verdict(out), answers(model, saved)
    rules_["programy z katalogu zgodne z modelem i debuggerem"] = petla.shipped_ok(files)
    rules_["odpowiedź z regułą zgodna ze zmianą w debuggerze"] = max(r["roznica_logitow_regula_debugger"] for r in replies) <= LOGIT
    # Ostatnie bity stanu zależą od komputera, więc zapisany kierunek może się różnić o jeden krok zaokrąglenia.
    rules_["zapisany kierunek zgadza się z policzonym teraz"] = petla.finite(np.abs(wagi.difference(model) - np.float32(saved)).max()) <= 1 / 64
    rules_["opis warstwy ten sam co w kroku 1"] = (FOLDER / "warstwa.aim").read_bytes() == (petla.FOLDER / "warstwa.aim").read_bytes()
    code = {p.name: petla.sha(p.read_bytes()) for p in (HERE / "uruchom.py", *sorted(FOLDER.glob("*.aim")))}
    result = {"warstwa": wagi.LAYER, "glowica": HEAD, "model": FILES["model.safetensors"], "kod": code, "zasady": rules_, "odpowiedzi": replies, "programy_z_katalogu": files, **out}
    (FOLDER / "wynik.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")
    for text, ok in rules_.items():
        print("tak" if ok else "NIE", text)
    for row in result["odpowiedzi"]:
        print(row["zdanie"])
        for n in (*PROGRAMS, "regula_w_debuggerze", "roznica_logitow_regula_debugger"):
            print(f"   {n:20}", row[n])
    sys.exit(0 if all(rules_.values()) else 1)


if __name__ == "__main__":
    main()
