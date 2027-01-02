"""Wynik zbiorczy rundy 3 (PLAN-runda3.md, wersja 5, część 5). Punkt wyjścia: etap1a/zbiorczo.py.

Użycie:
  zbiorczo3.py --kalibracja nazwa=graf.onnx=raport.json [...]
  zbiorczo3.py --prog P --k K --kandydaci runda3-kandydaci.json [--przed przed_r3.json] \\
               nazwa=graf.onnx=raport.json=repo [...]
P i K przyjmują ułamek („3/20”) albo liczbę dziesiętną („0.15”, czytaną dokładnie jako ułamek).
Raport = JSON narzędzia z polami blocks i opcjonalnie blocks_unfused (8.1 B: ten sam kształt).
Ocena: ocena3.py z tego samego folderu.

Dla każdego grafu:
- narzędzie: miara główna 4.4 (ocena3.ocena_glowna); brak raportu, błąd narzędzia albo przerwanie
  oceny = 0 znalezionych, precyzja raportu 0 i 0 propozycji;
- odniesienie: bezmyślne okna (LMAX = 64; każde okno 2..64 kolejnych węzłów, rodzaj = ciąg typów
  operatorów, rodzaje z >= 2 wystąpieniami) liczone na grafie oryginalnym i na grafie rozbitym
  (kolejność wierszy expand(); dodawania = Add, norma = SimplifiedLayerNormalization albo
  LayerNormalization); do warunku względnego służy odniesienie na grafie miary głównej. Odzysku
  z nazw dla odniesienia nie liczę. Okna policzone poprawnie, ale bez propozycji, mają precyzję 0;
- graf, dla którego ocena nie policzy prawdy (wyjątek), liczy się jako graf do oceny z 0/0
  (udział 0, precyzja 0): przegrywa warunek „każdy graf >= 60%”;
- awaria liczenia odniesienia: pole „błąd_odniesienia”; w decyzji daje wynik „nierozstrzygnięty”,
  w kalibracji zatrzymuje kalibrację.
Wszystkie porównania na ułamkach bez zaokrągleń (precyzja = [węzły trafione, węzły wystąpień]
z ocena3; udziały = znalezione/mianownik).

Kalibracja (--kalibracja; tylko grafy strojące „do oceny” 4.7, miara główna; grafy nie do oceny
  wypisuję w polu „grafy_nie_do_oceny” z powodami):
  B = największa precyzja okien, T = najmniejsza precyzja narzędzia.
  - B >= T: ZATRZYMANA, protokołu nie wolno zamrozić (brak progu i k).
  - B < 0,15 < T: próg 0,15; inaczej (B < T): próg (B + T) / 2 (dokładny ułamek).
  - k: r = precyzja narzędzia / precyzja okien tylko na grafach z precyzją okien b > 0;
    gdy wszystkie b = 0: k = 2 bez dzielenia; min r >= 2: k = 2; inaczej k = 0,9 x min r.
    k <= 1,2: ZATRZYMANA jak wyżej.
  - kontrola „czy same okna by przeszły”: okna jak narzędzie, warunki bezwzględne (łącznie >= 0,8,
    każdy graf >= 0,6, precyzja >= próg, są propozycje), bez warunku względnego. Jeśli przechodzą,
    protokół jest nieważny (nie wolno zamrozić).
  Podaję też tabelę na graf (ścisłe, precyzja narzędzia, precyzja okien, r) i wynik narzędzia na
  strojeniu przy wszystkich czterech warunkach.

Decyzja (--prog P --k K, zamrożone wartości z kalibracji):
  etykieta grafu = pole „etykieta” wpisu runda3-kandydaci.json (glowne i zapas czytane tak samo)
  o repo podanym w linii poleceń (dokładna równość identyfikatora repo); brak pola = brak etykiety.
  Producent = producer_name z przed_r3.json (--przed), a bez niego z pliku grafu.
  Nierozstrzygnięty: awaria odniesienia na grafie do oceny albo < 4 grafy do oceny albo < 3 grafy
  do oceny z etykietą „nowa”.
  Przechodzi: łącznie >= 0,8; każdy graf do oceny >= 0,6; każdy graf ma propozycje (narzędzie bez
  propozycji = porażka grafu); każdy graf precyzja raportu >= P; każdy graf precyzja raportu
  >= K x precyzja odniesienia (miara główna); precyzja odniesienia > 1/K = warunek niespełnialny
  (porażka grafu, oznaczona). Inaczej: nie przechodzi. Przedział Wilsona 95% (z = 1,96) dla
  udziału łącznego; wyniki osobno dla producentów i etykiet; odzysk z nazw (miara dodatkowa).
"""
import importlib.util
import json
import math
import os
import sys
from collections import defaultdict
from fractions import Fraction

import onnx

HERE = os.path.dirname(os.path.abspath(__file__))
LMAX = 64
POOL, EACH, PRECISION, MIN_GRAPHS, MIN_NEW = Fraction(4, 5), Fraction(3, 5), Fraction(3, 20), 4, 3
K_MAX, K_FACTOR, K_STOP = Fraction(2), Fraction(9, 10), Fraction(6, 5)
Z = 1.96


def load_ocena():
    spec = importlib.util.spec_from_file_location("ocena3", os.path.join(HERE, "ocena3.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


o = load_ocena()


def ops(model, unfused):
    nodes = model.graph.node
    if not unfused:
        return [(n.domain or "") + ":" + n.op_type for n in nodes]
    out = []
    for _, k, role, _ in o.expand(model):
        n = nodes[k]
        if role == "bez zmian":
            out.append((n.domain or "") + ":" + n.op_type)
        elif role.startswith("dodawanie"):
            out.append(":Add")
        else:
            out.append(":" + o.NORM[n.op_type][0])
    return out


def windows(model, unfused=False):
    """Punkt odniesienia: każde okno 2..LMAX kolejnych węzłów, grupy po ciągu typów operatorów."""
    seq = ops(model, unfused)
    groups = defaultdict(list)
    for size in range(2, LMAX + 1):
        for i in range(len(seq) - size + 1):
            groups[(size, tuple(seq[i:i + size]))].append(list(range(i, i + size)))
    kinds = [{"signature": f"g{j}", "nodes_per_occurrence": key[0], "occurrences": len(v), "node_indices": v}
             for j, (key, v) in enumerate(groups.items()) if len(v) >= 2]
    report = {"nodes": len(seq), "kinds": kinds, "similar_templates": []}
    if unfused:
        report["origin"] = [[k, role] for _, k, role, _ in o.expand(model)]
    return report


def baseline(model, unfused, t=None):
    r = o.score(model, windows(model, unfused), unfused, odzysk=False, t=t)
    return {"ścisłe": r["ścisłe"], "znalezione": r["znalezione"], "mianownik": r["mianownik"],
            "precyzja_raportu": r["precyzja_raportu"], "precyzja_raportu_ułamek": r["precyzja_raportu_ułamek"],
            "propozycje": r["propozycje"]}


def wilson(k, n, z=Z):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def share(found, total):
    return Fraction(found, total) if total else Fraction(0)


def frac(r):
    """Precyzja raportu jako dokładny ułamek (pole ułamka z ocena3; inaczej liczba czytana dokładnie)."""
    pair = r.get("precyzja_raportu_ułamek")
    if pair is not None:
        return Fraction(pair[0], pair[1]) if pair[1] else Fraction(0)
    return Fraction(str(r.get("precyzja_raportu", 0.0)))


def num(x):
    """Ułamek do JSON: liczba i dokładny zapis."""
    return None if x is None else {"wartość": round(float(x), 6), "ułamek": str(x)}


def _error_row(row, error):
    row.update({"do_oceny": True, "znalezione": 0, "mianownik": 0, "precyzja_raportu": 0.0,
                "precyzja_raportu_ułamek": [0, 0], "propozycje": 0,
                "odniesienie_główne": {"precyzja_raportu": 0.0, "precyzja_raportu_ułamek": [0, 0], "ścisłe": "0/0",
                                       "znalezione": 0, "mianownik": 0, "propozycje": 0},
                "błąd_oceny": f"{type(error).__name__}: {str(error)[:200]}"})
    return row


def row_for(name, graph, report):
    row = {"graf": name}
    try:
        model = onnx.load(graph, load_external_data=False)
        row["producer_name"] = model.producer_name
    except Exception as error:  # noqa: BLE001
        return _error_row(row, error)
    try:
        try:
            with open(report, encoding="utf8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("Raport nie jest obiektem JSON.")
        except (OSError, ValueError) as error:
            data = None
            row["błąd_raportu"] = str(error)[:200]
        tool = o.ocena_glowna(model, data)
        full = tool.pop("pełna", None)
        row.update(tool)
        if full is not None:
            row["odzysk"] = full["odzysk"]
    except Exception as error:  # noqa: BLE001 - błąd oceny = 0 dla grafu
        return _error_row(row, error)
    try:
        row["odniesienie_oryginał"] = baseline(model, False)
        row["odniesienie_rozbity"] = baseline(model, True)
        main = "odniesienie_rozbity" if tool["miara_główna"] == "rozbity" else "odniesienie_oryginał"
        row["odniesienie_główne"] = dict(row[main], graf=tool["miara_główna"])
    except Exception as error:  # noqa: BLE001 - awaria odniesienia: wynik nierozstrzygnięty
        row["błąd_odniesienia"] = f"{type(error).__name__}: {str(error)[:200]}"
        row["odniesienie_główne"] = {"błąd": row["błąd_odniesienia"]}
    return row


def base_prec(r):
    return frac(r.get("odniesienie_główne", {}))


def _base_view(r):
    """Okna jak narzędzie (kontrola „czy same okna by przeszły”)."""
    b = r.get("odniesienie_główne", {})
    return {"graf": r["graf"], "znalezione": b.get("znalezione", 0), "mianownik": b.get("mianownik", r["mianownik"]),
            "precyzja_raportu": b.get("precyzja_raportu", 0.0),
            "precyzja_raportu_ułamek": b.get("precyzja_raportu_ułamek", [0, 0]),
            "propozycje": b.get("propozycje", 0)}


def conditions(rows, threshold, k=None):
    """Warunki decyzji na ułamkach. k=None: bez warunku względnego (kontrola samych okien)."""
    found = sum(r["znalezione"] for r in rows)
    total = sum(r["mianownik"] for r in rows)
    pooled = share(found, total)
    per = []
    for r in rows:
        p = frac(r)
        g = {"graf": r["graf"], "udział": num(share(r["znalezione"], r["mianownik"])), "precyzja": num(p),
             "każdy_graf": share(r["znalezione"], r["mianownik"]) >= EACH,
             "propozycje": r.get("propozycje") != 0,
             "precyzja_próg": threshold is not None and p >= threshold}
        if k is not None:
            b = base_prec(r)
            g["precyzja_odniesienia"] = num(b)
            g["względny_niespełnialny"] = b > 1 / k
            g["względny"] = p >= k * b
        g["wszystkie"] = all(v for key, v in g.items()
                             if key in ("każdy_graf", "propozycje", "precyzja_próg", "względny"))
        per.append(g)
    out = {"łącznie": f"{found}/{total}", "udział": round(float(pooled), 4), "wilson95": wilson(found, total),
           "najsłabszy_graf": round(float(min((share(r["znalezione"], r["mianownik"]) for r in rows),
                                              default=Fraction(0))), 4),
           "najniższa_precyzja_raportu": round(float(min((frac(r) for r in rows), default=Fraction(0))), 4),
           "warunek_łącznie": pooled >= POOL,
           "warunek_każdy_graf": bool(rows) and all(g["każdy_graf"] for g in per),
           "warunek_propozycje": bool(rows) and all(g["propozycje"] for g in per),
           "warunek_precyzja": bool(rows) and all(g["precyzja_próg"] for g in per)}
    if k is not None:
        out["warunek_względny"] = bool(rows) and all(g["względny"] for g in per)
        out["względny_niespełnialny"] = [g["graf"] for g in per if g["względny_niespełnialny"]]
    out["wszystkie"] = all(v for key, v in out.items() if key.startswith("warunek_"))
    out["na_graf"] = per
    return out


def threshold_rule(base_precisions, tool_precisions, default=PRECISION):
    """Próg z części 5 (ułamki). Zwraca próg None, gdy B >= T (kalibracja zatrzymana)."""
    B = max(base_precisions, default=Fraction(0))
    T = min(tool_precisions, default=Fraction(0))
    if not B < T:
        value, rule = None, "ZATRZYMANA: B >= T, metody się nie rozdzielają"
    elif B < default < T:
        value, rule = default, "zostaje 0,15"
    else:
        value, rule = (B + T) / 2, "środek (B + T) / 2"
    return {"B": B, "T": T, "próg": value, "reguła": rule, "próg_rozdziela": B < T}


def k_rule(pairs):
    """Mnożnik k z części 5: pairs = [(precyzja narzędzia, precyzja okien)] na grafach do oceny
    (wywoływać dopiero po sprawdzeniu B < T)."""
    rs = [t / b for t, b in pairs if b > 0]
    if not rs:
        return {"min_r": None, "k": K_MAX, "reguła": "wszystkie b = 0: k = 2", "zatrzymana": False}
    min_r = min(rs)
    k = K_MAX if min_r >= K_MAX else K_FACTOR * min_r
    stop = k <= K_STOP
    rule = "min r >= 2: k = 2" if min_r >= K_MAX else "k = 0,9 x min r"
    if stop:
        rule += "; ZATRZYMANA: k <= 1,2"
    return {"min_r": min_r, "k": None if stop else k, "k_wyliczone": k, "reguła": rule, "zatrzymana": stop}


def calibrate(rows):
    scored = [r for r in rows if r.get("do_oceny")]
    skipped = [{"graf": r["graf"], "powody": r.get("powody")} for r in rows if not r.get("do_oceny")]
    table = []
    for r in scored:
        t, b = frac(r), (None if r.get("błąd_odniesienia") else base_prec(r))
        table.append({"graf": r["graf"], "ścisłe": r.get("ścisłe", f"{r['znalezione']}/{r['mianownik']}"),
                      "precyzja": num(t), "precyzja_okien": num(b), "propozycje": r.get("propozycje"),
                      "r": num(t / b) if b else None})
    out = {"grafy_do_oceny": len(scored), "grafy_nie_do_oceny": skipped, "tabela": table, "B": None, "T": None, "próg": None, "k": None}
    stop = []
    if not scored:
        stop.append("brak grafów do oceny")
    broken = [r["graf"] for r in scored if r.get("błąd_odniesienia")]
    if broken:
        stop.append("awaria odniesienia: " + ", ".join(broken))
    if not stop:
        rule = threshold_rule([base_prec(r) for r in scored], [frac(r) for r in scored])
        out.update({"B": num(rule["B"]), "T": num(rule["T"]), "próg": num(rule["próg"]),
                    "reguła_progu": rule["reguła"], "próg_rozdziela": rule["próg_rozdziela"]})
        if rule["próg"] is None:
            stop.append(rule["reguła"])
        else:
            kr = k_rule([(frac(r), base_prec(r)) for r in scored])
            out.update({"min_r": num(kr["min_r"]), "k": num(kr["k"]),
                        "k_wyliczone": num(kr.get("k_wyliczone", kr["k"])), "reguła_k": kr["reguła"]})
            if kr["zatrzymana"]:
                stop.append(kr["reguła"])
            base = conditions([_base_view(r) for r in scored], rule["próg"])
            tool = conditions(scored, rule["próg"], None if kr["zatrzymana"] else kr["k"])
            out.update({"okna_same_jak_narzędzie": base, "okna_same_przechodzą": base["wszystkie"],
                        "narzędzie_na_strojeniu": tool})
            if base["wszystkie"]:
                stop.append("same okna spełniają warunki bezwzględne: protokół nieważny")
    out["kalibracja_udana"] = not stop
    out["wolno_zamrozić_protokół"] = not stop
    out["ZATRZYMANA"] = stop or None
    if stop:
        out["UWAGA"] = "KALIBRACJA NIEUDANA: protokołu nie wolno zamrozić (" + "; ".join(stop) + ")"
    return out


def by_group(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[str(key(r))].append(r)
    out = {}
    for g, rs in sorted(groups.items()):
        f = sum(r["znalezione"] for r in rs)
        t = sum(r["mianownik"] for r in rs)
        out[g] = {"grafy": [r["graf"] for r in rs], "łącznie": f"{f}/{t}", "udział": round(float(share(f, t)), 4),
                  "wilson95": wilson(f, t)}
    return out


def decide(rows, threshold, k):
    threshold, k = Fraction(threshold), Fraction(k)
    scored = [r for r in rows if r.get("do_oceny")]
    new = [r for r in scored if r.get("etykieta") == "nowa"]
    broken = [r["graf"] for r in scored if r.get("błąd_odniesienia")]
    cond = conditions(scored, threshold, k)
    if broken:
        decision, why = "nierozstrzygnięty", "awaria odniesienia: " + ", ".join(broken)
    elif len(scored) < MIN_GRAPHS or len(new) < MIN_NEW:
        decision, why = "nierozstrzygnięty", f"grafy do oceny {len(scored)} (min {MIN_GRAPHS}), nowe {len(new)} (min {MIN_NEW})"
    elif cond["wszystkie"]:
        decision, why = "przechodzi", None
    else:
        decision, why = "nie przechodzi", None
    return {"grafy_do_oceny": len(scored), "grafy_nowe": len(new), "próg_precyzji": num(threshold), "k": num(k),
            **cond, "decyzja": decision, "powód_decyzji": why}


def labels_from(cand):
    """Etykiety przypięte po dokładnym identyfikatorze repo; glowne i zapas czytane tym samym kodem
    (brak pola = None)."""
    return {e["repo"]: e.get("etykieta") for part in ("glowne", "zapas") for e in cand.get(part, [])}


def parse(argv):
    opts, specs, i = {}, [], 0
    while i < len(argv):
        a = argv[i]
        if a == "--kalibracja":
            opts["kalibracja"] = True
        elif a in ("--prog", "--k", "--kandydaci", "--przed"):
            opts[a[2:]] = argv[i + 1]
            i += 1
        else:
            specs.append(a)
        i += 1
    return opts, specs


def main(argv):
    opts, specs = parse(argv[1:])
    if opts.get("kalibracja"):
        rows = []
        for spec in specs:
            name, graph, report = (spec.split("=", 2) + ["", ""])[:3]
            rows.append(row_for(name, graph, report))
        print(json.dumps({"tryb": "kalibracja", "grafy": rows, "kalibracja": calibrate(rows)},
                         ensure_ascii=False, indent=1))
        return
    if "prog" not in opts or "k" not in opts or "kandydaci" not in opts:
        raise SystemExit("Podaj --kalibracja albo --prog P --k K --kandydaci runda3-kandydaci.json.")
    threshold, k = Fraction(opts["prog"]), Fraction(opts["k"])
    with open(opts["kandydaci"], encoding="utf8") as f:
        cand = json.load(f)
    labels = labels_from(cand)
    przed = {}
    if "przed" in opts:
        with open(opts["przed"], encoding="utf8") as f:
            przed = json.load(f)
    rows = []
    for spec in specs:
        name, graph, report, repo = (spec.split("=", 3) + ["", "", ""])[:4]
        row = row_for(name, graph, report)
        row["repo"] = repo
        row["etykieta"] = labels.get(repo)
        if repo not in labels:
            row["uwaga_repo"] = "repo spoza runda3-kandydaci.json"
        if name in przed and "producer_name" in przed[name]:
            row["producer_name"] = przed[name]["producer_name"]
        rows.append(row)
    scored = [r for r in rows if r.get("do_oceny")]
    print(json.dumps({
        "tryb": "decyzja", "grafy": rows, **decide(rows, threshold, k),
        "wg_producenta": by_group(scored, lambda r: r.get("producer_name")),
        "wg_etykiety": by_group(scored, lambda r: r.get("etykieta")),
        "odzysk_z_nazw": {r["graf"]: r.get("odzysk_z_nazw") for r in rows},
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv)
