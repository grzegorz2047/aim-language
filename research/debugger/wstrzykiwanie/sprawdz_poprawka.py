"""Kontrole kroku 4: czy programy z poprawką liczą dokładnie to, co mówi ich opis. Tylko na zdaniach roboczych.

    python research/debugger/wstrzykiwanie/sprawdz_poprawka.py

To kontrola rachunku. Skutek na zdaniach końcowych mierzy osobno poprawka_koniec.py.
"""

import json
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import poprawka_dobor as dobor
import sprawdz_petla as petla
import uruchom
import wagi
from netdbg.model import FILES
from netdbg.runner import Runner

FOLDER = HERE / "poprawka"
SENTENCES = ("The capital of France is", "Question: What is the capital of France? Answer:", "The capital of Germany is", "The population of France is", "The dog ran after the")
CONDITIONAL = ("poprawka", "poprawka-srednie")


def random_key(config, seed=0):
    """Klucz o tej samej długości, ale w losowym kierunku."""
    key = np.random.default_rng(seed).standard_normal(len(config["klucz"]))
    return (key * np.linalg.norm(config["klucz"]) / np.linalg.norm(key)).astype(np.float32)


def arrays_for(model, layer, words, double, extra):
    out = wagi.tables(model, layer, words) | extra
    if double:
        out = {k: v.astype(np.float64) if v.dtype == np.float32 else v for k, v in out.items()} | {"eps": np.array([model.cfg.eps])}
    return out


def variant(model, settings, folder, words=wagi.WORDS, double=False, change=None):
    """Programy dla innej długości, FP64 albo z celowym błędem. Do tego „zwykla-WERSJA”: zwykła warstwa tego samego numeru.

    Numer warstwy w nazwie pliku zostaje z katalogu, a wagi bierzemy z warstwy podanej w ustawieniach.
    """
    texts = {p.stem: p for p in FOLDER.glob("*.aim")}
    for name in ("warstwa", "dodatek"):
        (folder / f"{name}.aim").write_text(petla.rewrite(texts[name], "0", words, double, change), "utf-8", newline="\n")
    broken = {"zepsuta": settings["poprawka"]}
    for name, c in (settings | broken).items():
        for label, source, extra in ((name, texts[name], wagi.patch_data(c)), (f"zwykla-{name}", texts["zwykla"], {})):
            data = wagi.pack(arrays_for(model, c["warstwa"], words, double, extra))
            text = petla.rewrite(source, petla.sha(data), words, double, change if label == source.stem else None)
            file = f"{label}.safetensors"
            text = "\n".join(f'weights "{file}"' + x[x.index(" sha256"):] if x.startswith("weights ") else x for x in text.split("\n"))
            (folder / file).write_bytes(data)
            (folder / f"{label}.aim").write_text(text, "utf-8", newline="\n")
    return folder


def arrays(settings):
    """Ustawienia z pliku JSON: listy zamienione na tablice."""
    return {n: c | {k: None if c[k] is None else np.float32(c[k]) for k in ("klucz", "odpowiedz")} for n, c in settings.items()}


def check(model, settings, sentences, words=(wagi.WORDS, 11)):
    runner, out = Runner(model), {"granica_krokow": petla.GRANICA, "porownania": [], "graf": {}, "bledy": {}}
    eps, names = model.cfg.eps, (*settings, "zepsuta")
    for T in words:
        for double in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                folder = variant(model, settings, Path(tmp), T, double)
                programs = {n: uruchom.Program(folder / f"{n}.aim") for n in names}
                plain = {n: uruchom.Program(folder / f"zwykla-{n}.aim") for n in names}
                idle = {}
                for title, old in (("ile 0", "let ile"), ("próg nieosiągalny", "let prog")):
                    for n in settings if title == "ile 0" else CONDITIONAL:
                        path = folder / f"{n}.aim"
                        original = path.read_text("utf-8")
                        lines = original.split("\n")
                        found = [i for i, x in enumerate(lines) if x.strip().startswith(old) and "vector_f32" in x]
                        if len(found) != 1:
                            raise ValueError(f"Nie znajduję jednego miejsca do zmiany: {old}")
                        value = "0" if title == "ile 0" else "1000000"
                        lines[found[0]] = lines[found[0]].split("values=[")[0] + f"values=[{value}])"
                        path.write_text("\n".join(lines), "utf-8")
                        idle[title, n] = uruchom.Program(path)
                        path.write_text(original, "utf-8")
                if T == wagi.WORDS and not double:
                    for n in names:
                        c = settings.get(n, settings["poprawka"])
                        known = wagi.tables(model, c["warstwa"], T) | wagi.patch_data(c)
                        facts = petla.graph_facts(programs[n], known)
                        base = petla.graph_facts(plain[n], wagi.tables(model, c["warstwa"], T))
                        out["graf"][n] = facts | {"dodane_bajty": facts["bajty_tablic"] - base["bajty_tablic"], "oczekiwane_bajty": sum(v.nbytes for v in wagi.patch_data(c).values()),
                                                  "uzycia_w_zwyklej": base["uzycia_wyuczonych"]}
                for number, ids in enumerate(sentences):
                    row = {"dlugosc_programu": T, "slowa": len(ids), "zdanie": number, "liczby": "FP64" if double else "FP32", "wersje": {}}
                    for n in names:
                        c, last = settings.get(n, settings["poprawka"]), len(ids) - 1
                        h = uruchom.before(runner, ids, c["warstwa"], T)
                        h = h.astype(np.float64) if double else h
                        state = uruchom.layer(runner, c["warstwa"], h)
                        want, s = dobor.patched(state, eps, c)
                        got, ordinary = programs[n](h), plain[n](h)
                        other = uruchom.before(runner, ids[:-1] + [(ids[-1] + 1) % model.cfg.vocab], c["warstwa"], T).astype(h.dtype)
                        silent = s == 0
                        changed = programs[n](other)
                        entry = {"kroki_od_debuggera": petla.distance(got, want), "zwykla_od_debuggera": petla.distance(ordinary, state),
                                 "slowa_z_dodatkiem": int((~silent[:last + 1]).sum()),
                                 "wczesniejsze_slowa_bez_zmian": petla.same_bits(changed[:last], got[:last]),
                                 "ostatnie_slowo_zmienione": not petla.same_bits(changed[last], got[last]),
                                 "bez_skutku_te_same_bity": {t: petla.same_bits(p(h), ordinary) for (t, m), p in idle.items() if m == n}}
                        if n != "zepsuta":
                            entry["cicho_te_same_bity"] = petla.same_bits(got[silent], ordinary[silent])
                            entry["z_dodatkiem_inne"] = bool((got[~silent] != ordinary[~silent]).any(1).all())
                        row["wersje"][n] = entry
                    out["porownania"].append(row)
    c = settings["poprawka"]
    h = uruchom.before(runner, sentences[0], c["warstwa"], wagi.WORDS)
    want = dobor.patched(uruchom.layer(runner, c["warstwa"], h), eps, c)[0]
    before_mlp = ("poprawka", None, None)
    for title, change, data in (("odwrócony znak", ("poprawka", "stan + dodatek", "stan - dodatek"), c), ("próg po złej stronie", ("poprawka", "podobne - prog", "prog - podobne"), c),
                                ("losowy klucz tej samej długości", None, c | {"klucz": random_key(c)}), ("dodatek przed MLP", before_mlp, c)):
        with tempfile.TemporaryDirectory() as tmp:
            folder = variant(model, settings | {"poprawka": data}, Path(tmp), change=None if change is before_mlp else change)
            path = folder / "poprawka.aim"
            if change is before_mlp:
                path.write_text(earlier(path.read_text("utf-8")), "utf-8")
            out["bledy"][title] = {"kroki_od_wlasciwej": petla.distance(uruchom.Program(path)(h), want)}
    return out


def earlier(text):
    """Przenieś cały dodatek przed MLP: klucz czyta stan po uwadze, a MLP dostaje już zmieniony stan."""
    lines = text.split("\n")
    start, stop = (next(i for i, x in enumerate(lines) if x.strip().startswith(f"let {n} =")) for n in ("podobne", "wynik"))
    block = [x.replace("(stan,", "(srodek,") for x in lines[start:stop]] + ["    let nowy = srodek + dodatek"]
    at = next(i for i, x in enumerate(lines) if x.strip().startswith("let x2 ="))
    head, tail = lines[:at], lines[at:start - 1]
    if lines[start - 1].strip() != "let stan = srodek + m":
        raise ValueError("Nie znajduję jednego miejsca do zmiany: let stan")
    return "\n".join(head + block + [x.replace("srodek", "nowy") for x in tail] + ["    let wynik = nowy + m"] + lines[stop + 1:])


def verdict(out):
    limit = petla.GRANICA
    cells = [(n, v) for r in out["porownania"] for n, v in r["wersje"].items()]
    right = [v for n, v in cells if n != "zepsuta"]
    fired = {n: {v["slowa_z_dodatkiem"] > 0 for m, v in cells if m == n} for n in CONDITIONAL}
    return {
        "wynik zgodny z debuggerem": max(max(v["kroki_od_debuggera"], v["zwykla_od_debuggera"]) for v in right) <= limit,
        "poprawka czasem działa, a czasem milczy": fired["poprawka"] == {True, False},
        "ile 0 i próg nieosiągalny dają te same bity co zwykła warstwa": all(v["bez_skutku_te_same_bity"] and all(v["bez_skutku_te_same_bity"].values()) for v in right),
        "słowa z siłą zero mają te same bity": all(v["cicho_te_same_bity"] for v in right),
        "słowa z siłą różną od zera się zmieniają": all(v["z_dodatkiem_inne"] for v in right),
        "wcześniejsze słowa nie widzą ostatniego": all(v["wczesniejsze_slowa_bez_zmian"] and v["ostatnie_slowo_zmienione"] for _, v in cells),
        "zepsuta wersja odrzucona": min(v["kroki_od_debuggera"] for n, v in cells if n == "zepsuta") > limit,
        "pozostałe błędy odrzucone": all(x["kroki_od_wlasciwej"] > limit for x in out["bledy"].values()),
        "wagi w grafie te same co w modelu i użyte tyle samo razy": all(g["te_same_co_w_modelu"] and g["tylko_znane_tablice"] and g["zadna_nie_powtorzona"]
                                                                       and g["uzycia_wyuczonych"] == g["uzycia_w_zwyklej"] == [1] for g in out["graf"].values()),
        "dodano tylko klucz i odpowiedź": all(g["dodane_bajty"] == g["oczekiwane_bajty"] and g["liczby_w_stalych"] <= 2 for g in out["graf"].values())}


def shipped(model, settings, sentences):
    """Pliki z katalogu, te same, które uruchamia użytkownik."""
    runner, out = Runner(model), {}
    for n in (*settings, "zepsuta", "zwykla"):
        c = settings.get(n, settings["poprawka"])
        program = uruchom.Program(FOLDER / f"{n}.aim")
        states = [uruchom.before(runner, ids, c["warstwa"], wagi.WORDS) for ids in sentences]
        after = [uruchom.layer(runner, c["warstwa"], h) for h in states]
        if n == "zepsuta":
            strength = [np.maximum(np.float32(c["prog"]) - dobor.level(x, model.cfg.eps) @ c["klucz"], 0) for x in after]
            want = [x + s[:, None] * (np.float32(c["ile"]) * c["odpowiedz"]) for x, s in zip(after, strength)]
        else:
            want = after if n == "zwykla" else [dobor.patched(x, model.cfg.eps, c)[0] for x in after]
        out[n] = petla.shipped(program, wagi.tables(model, c["warstwa"]) | ({} if n == "zwykla" else wagi.patch_data(c)), states, want)
    return out


def chosen_by_rule(saved, table):
    """Czy ustawienia to zwycięzcy zapisanej siatki, a siatka i punkty są takie, jak mówi plan. Bez modelu."""
    others = 36
    for name, c in saved.items():
        rows, best = table[name], c["wybor"]
        scored = [r for r in rows if r["punkty"] is not None]
        if [(r["warstwa"], r["klucz"], r["t"], r["ile"]) for r in rows] != dobor.grid(name):
            return False
        if any(abs(r["trafienia"] / 8 - r["zmienione"] / others - r["dodano"] / others - r["punkty"]) > 1e-12 for r in scored):
            return False
        # Kolejność z planu, zapisana tu osobno: punkty, potem mniejsza KL, mniejsze ile i wcześniejsza warstwa.
        if best != sorted(scored, key=lambda r: (-r["punkty"], r["srednia_kl"], r["ile"], r["warstwa"]))[0]:
            return False
        if (c["warstwa"], c["ile"]) != (best["warstwa"], best["ile"]) or (c["klucz"] is None) != (best["klucz"] is None) or (c["prog"] is None) != (best["t"] is None):
            return False
    return True


def held_out(model, rows, version, choice, step2):
    """Policz punkty jednego układu od nowa, zdanie po zdaniu. Wektory powstają bez ocenianego podziału."""
    _, states, base = dobor.collect(model, rows)
    states, eps, rome = states[choice["warstwa"]], model.cfg.eps, model.find_word("␣Rome")
    runner, out, kl = Runner(model), {"trafienia": 0, "zmienione": 0, "dodano": 0}, []
    for fold in sorted({r["podzial"] for r in rows}):
        train = [i for i, r in enumerate(rows) if r["podzial"] != fold]
        part = [rows[i] for i in train], [states[i] for i in train]
        fitted = {"odpowiedz": dobor.answer_vector(*part), "probki": dobor.samples(*part, eps)}
        config = dobor.configure(version, choice["warstwa"], choice["klucz"], choice["t"], choice["ile"], fitted, step2)
        for i in set(range(len(rows))) - set(train):
            x, s = dobor.patched(states[i], eps, config)
            logits = uruchom.after(runner, x, choice["warstwa"], len(x) - 1)
            if rows[i]["rodzaj"] == "francja":
                out["trafienia"] += int(logits.argmax() == rome)
            else:
                out["zmienione"] += int(logits.argmax() != base[i].argmax())
                out["dodano"] += int((s != 0).any())
                kl.append(dobor.divergence(base[i], logits))
    return out | {"srednia_kl": petla.finite(np.mean(kl))}


def same_score(a, b):
    return all(a[k] == b[k] for k in ("trafienia", "zmienione", "dodano")) and abs(a["srednia_kl"] - b["srednia_kl"]) <= 1e-3


def recomputed(model, settings):
    """Policz klucz, próg i odpowiedź jeszcze raz ze zdań roboczych i porównaj z zapisanymi."""
    rows = dobor.examples(model, json.loads((FOLDER / "zdania.json").read_text("utf-8"))["A"])
    _, states, _ = dobor.collect(model, rows)
    for name, c in settings.items():
        if name == "krok-2":
            again = {"klucz": None, "prog": None, "odpowiedz": np.float32(json.loads((HERE / "regula" / "kierunek.json").read_text("utf-8"))["liczby"])}
        else:
            part = states[c["warstwa"]]
            fitted = {"odpowiedz": dobor.answer_vector(rows, part), "probki": dobor.samples(rows, part, model.cfg.eps)}
            again = dobor.configure(name, c["warstwa"], c["wybor"]["klucz"], c["wybor"]["t"], c["ile"], fitted, None)
        # Ostatnie bity stanów zależą od komputera. Stąd mały zapas, a nie równość.
        if petla.finite(np.abs(again["odpowiedz"] - c["odpowiedz"]).max()) > 1 / 64:
            return False
        if (again["klucz"] is None) != (c["klucz"] is None) or c["klucz"] is not None and petla.finite(np.abs(again["klucz"] - c["klucz"]).max()) > 1e-3 * np.abs(c["klucz"]).max():
            return False
        if (again["prog"] is None) != (c["prog"] is None) or c["prog"] is not None and abs(again["prog"] - c["prog"]) > 1e-3:
            return False
    return True


def main():
    model = wagi.original()
    settings = arrays(json.loads((FOLDER / "ustawienia.json").read_text("utf-8")))
    sentences = [model.encode(t) for t in SENTENCES]
    out, files = check(model, settings, sentences), shipped(model, settings, sentences)
    rules = verdict(out)
    rules["programy z katalogu zgodne z modelem, ustawieniami i debuggerem"] = petla.shipped_ok(files)
    rules["zapisane ustawienia zgodne z policzonymi teraz"] = recomputed(model, settings)
    raw = json.loads((FOLDER / "ustawienia.json").read_text("utf-8"))
    rules["ustawienia to zwycięzcy zapisanej siatki"] = chosen_by_rule(raw, json.loads((FOLDER / "dobor.json").read_text("utf-8"))["siatka"])
    rows, step2 = dobor.examples(model, json.loads((FOLDER / "zdania.json").read_text("utf-8"))["A"]), settings["krok-2"]["odpowiedz"]
    rules["punkty zwycięzców policzone od nowa na odłożonych zdaniach te same"] = all(same_score(held_out(model, rows, n, c["wybor"], step2), c["wybor"]) for n, c in raw.items())
    rules["opis warstwy ten sam co w kroku 1"] = (FOLDER / "warstwa.aim").read_bytes() == (petla.FOLDER / "warstwa.aim").read_bytes()
    code = {p.name: petla.sha(p.read_bytes()) for p in (HERE / "uruchom.py", FOLDER / "ustawienia.json", *sorted(FOLDER.glob("*.aim")))}
    result = {"model": FILES["model.safetensors"], "zdania": SENTENCES, "kod": code, "zasady": rules, "programy_z_katalogu": files, **out}
    (FOLDER / "kontrole.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")
    for text, ok in rules.items():
        print("tak" if ok else "NIE", text)
    sys.exit(0 if all(rules.values()) else 1)


if __name__ == "__main__":
    main()
