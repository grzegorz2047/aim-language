"""Bramka przed uruchomieniem narzędzia, runda 3 (PLAN-runda3.md, wersja 5: 4.2 i część 7, krok 6).

Użycie: przed_r3.py runda3-kandydaci.json nazwa=graf.onnx[=repo] [...]
Importuje tylko ocena3.py (z tego samego folderu), nigdy narzędzia (aim_lang).

Dla każdego grafu: SHA-256 i rozmiar, wpis z runda3-kandydaci.json (glowne lub zapas) o tym
samym SHA-256 (etykieta z pola „etykieta”, czytana tym samym kodem dla glowne i zapas; brak pola
= None), producer_name/producer_version, opset, liczby operatorów, liczba węzłów Skip…Norm
do rozbicia (expand() z oceny), miara główna (4.4), zrzut prawdy na grafie miary głównej
(rodzaje, egzemplarze, grupy 4.1 z klucza po 3 rundach odświeżania, odrzucone grupy z udziałem,
wykluczenia 4.3 z udziałem), „do oceny” według 4.7 (udział nazw na grafie oryginalnym; do progu
10% tylko odrzucone grupy modułów)
i skrót SHA-256 prawdy (4.2: obejmuje opis prawdy, miarę główną i liczbę węzłów do rozbicia;
JSON obiektu {"prawda", "miara_główna", "rozbite_węzły_Skip"} z sort_keys, ensure_ascii=False,
bez odstępów; funkcja prawda_sha256).
Werdykt bramki = „przechodzi” albo lista niespełnionych reguł:
- „sha256”: brak wpisu z tym skrótem, albo (gdy podano repo) wpis ma inne repo;
- „prawda”: ocena nie policzyła prawdy (wyjątek);
- „4.7”: graf nie do oceny (powody w polu „powody”).
Reguła bramki 8.1(A) („convert --multi bez --blocks przechodzi”) nie obowiązuje: użytkownik
wybrał 8.1(B).
"""
import hashlib
import importlib.util
import json
import os
import sys
from collections import Counter

import onnx

HERE = os.path.dirname(os.path.abspath(__file__))


def load_ocena():
    spec = importlib.util.spec_from_file_location("ocena3", os.path.join(HERE, "ocena3.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def candidates(path):
    with open(path, encoding="utf8") as f:
        data = json.load(f)
    return [dict(e, lista=part) for part in ("glowne", "zapas") for e in data.get(part, [])]


def prawda_sha256(dump, main, skip):
    """4.2: skrót prawdy = opis prawdy + miara główna + liczba węzłów Skip…Norm do rozbicia."""
    payload = {"prawda": dump, "miara_główna": main, "rozbite_węzły_Skip": skip}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf8")).hexdigest()


def gate(o, entries, name, path, repo=None):
    with open(path, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    hits = [e for e in entries if e.get("sha256") == sha]
    out = {"plik": path, "sha256": sha, "bajty": len(raw)}
    failed = []
    if not hits:
        failed.append("sha256")
        out["kandydat"] = None
    else:
        e = hits[0]
        out["kandydat"] = {"repo": e["repo"], "rev": e.get("rev"), "file": e.get("file"),
                           "lista": e["lista"], "etykieta": e.get("etykieta")}
        if repo is not None and e["repo"] != repo:
            failed.append("sha256")
            out["kandydat"]["oczekiwane_repo"] = repo
        if e.get("bytes") is not None and e["bytes"] != len(raw):
            failed.append("sha256")
    try:
        m = onnx.load(path, load_external_data=False)
        out.update({
            "producer_name": m.producer_name, "producer_version": m.producer_version,
            "opset": sorted([x.domain or "ai.onnx", x.version] for x in m.opset_import),
            "węzły": len(m.graph.node),
            "operatory": dict(Counter((n.domain + ":" if n.domain else "") + n.op_type
                                      for n in m.graph.node).most_common()),
        })
        skip = o.skip_count(m)
        unfused = skip >= o.SKIP_MIN
        t = o.prawda(m, unfused)
        dump = o.opis_prawdy(t)
        main = "rozbity" if unfused else "oryginalny"
        out.update({"rozbite_węzły_Skip": skip, "miara_główna": main, "prawda": dump,
                    "prawda_sha256": prawda_sha256(dump, main, skip),
                    "do_oceny": dump["do_oceny"], "powody": dump["powody"]})
        if not dump["do_oceny"]:
            failed.append("4.7")
    except Exception as error:  # noqa: BLE001 - każdy błąd prawdy zatrzymuje graf na bramce
        failed.append("prawda")
        out["błąd"] = f"{type(error).__name__}: {str(error)[:200]}"
    out["bramka"] = "przechodzi" if not failed else "nie przechodzi: " + ", ".join(dict.fromkeys(failed))
    return out


def main(argv):
    o = load_ocena()
    entries = candidates(argv[1])
    result = {}
    for spec in argv[2:]:
        parts = spec.split("=")
        name, path = parts[0], parts[1]
        repo = parts[2] if len(parts) > 2 else None
        result[name] = gate(o, entries, name, path, repo)
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv)
