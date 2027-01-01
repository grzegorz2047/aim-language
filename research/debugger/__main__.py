"""Debugger sieci. Bez polecenia otwiera lokalną stronę.

  python research/debugger                                         strona w przeglądarce
  python research/debugger krok "The capital of France is"         odpowiedź po każdej warstwie
  python research/debugger krok "…" --stop "L23.H4[:3]>0.5"        biegnij do warunku
  python research/debugger porownaj "…" --zmiana L23.H4=off        przed zmianą i po niej
  python research/debugger slad "…" --droga L23.H4:4 L0.MLP:3      skąd wzięła się odpowiedź
  python research/debugger mapa "The capital of France is"         wyłącz osobno każdą głowicę i MLP, potem pary
  python research/debugger zapas --plik zdania.txt                 które części przejmują pracę wyłączonych
  python research/debugger ab "…" --b-zmiana L16.H0=off            gdzie dwa przebiegi się rozchodzą i przez którą część
  python research/debugger drogi "…" --zrodla L1.H0 --czytajaca L3.H0   którędy zmiana głowic dociera do innej głowicy
  python research/debugger wagi L23.H4                             same wagi, bez tekstu
  python research/debugger kod L23.H4 "…" --zapisz wynik           część jako program AIM
  python research/debugger --siec mala …                           mała sieć ze znaną odpowiedzią
  python research/debugger --siec zapasowa zapas --przyklady 16    mała sieć z ukrytym zapasem
"""

import argparse
import json
from pathlib import Path
import signal
import sys
import threading
import time
import webbrowser

sys.path.insert(0, str(Path(__file__).resolve().parent))

from netdbg import ab as compare
from netdbg import backups, causes, paths, runner, synthetic
from netdbg.findings import Findings
from netdbg.model import Model, fetch, parse_piece
from netdbg.server import PORT, make_server
from netdbg.session import Session
from netdbg import weights


def open_session(args):
    if args.siec == "smol":
        folder = fetch(args.model)
        model, examples = causes.identify(Model.load(folder), folder), None
    elif args.siec == "zapasowa":
        model, examples = synthetic.spare("lancuch")[0], synthetic.copying(5)
    else:
        model = synthetic.planted() if args.siec == "mala" else synthetic.control()
        examples = [synthetic.SENTENCE, "ryba kot", "droga okno lampa ser okno"]
    found = Findings.read(args.znaleziska, model.cfg) if args.znaleziska else None
    s = Session(model, found, examples)
    if args.model_b:
        s.other = weights.load_other(args.model_b, model)
    return s


def pct(p):
    return f"{100 * p:5.1f}%"


def show_words(rows):
    return " ".join(r["word"] for r in rows)


def krok(s, a):
    ids = s._ids(a.zdanie, chat=a.rozmowa)
    if a.stop:
        r = s.stop(a.stop, ids=ids, edits=a.zmiana, max_new=a.nowe, chat=a.rozmowa)
        if r["hit"] is None:
            return r, f"Żaden warunek nie został spełniony. Tekst: {''.join(r['words_text'])}"
        words = ", ".join(f"{i} „{r['words_text'][i]}”" for i in r["words"])
        return r, (f"Stop: {r['hit']}\nWarstwa {r['layer']}, etap {r['stage']}, słowo {words}. "
                   f"Dopisanych słów: {r['new']}. Policzone warstwy: {r['layers_done']} z {s.cfg.layers}.")
    r = s.run(ids=ids, edits=a.zmiana, chat=a.rozmowa)
    pos = a.slowo % len(ids)
    lines = [" ".join(f"{i}:{w}" for i, w in enumerate(r["words"])), f"Odpowiedź po słowie {pos} „{r['words'][pos]}”:"]
    lines += [f"  {'wejście' if l == 0 else f'L{l - 1}':8}{row[pos][0]:16}{pct(row[pos][1])}" for l, row in enumerate(r["lens"])]
    return r, "\n".join([*lines, f"Czas: {r['ms']} ms, zapis stanu: {r['mb']} MB"])


def porownaj(s, a):
    if not a.zmiana:
        raise ValueError("Podaj zmianę, np. --zmiana L23.H4=off.")
    r = s.compare(s._ids(a.zdanie, chat=a.rozmowa), a.zmiana, a.slowo, a.odpowiedz, a.rozmowa)
    rows = [f"  {x['word']:14}{pct(x['p'])}     {y['word']:14}{pct(y['p'])}" for x, y in zip(r["before"], r["after"])]
    verdict = ("Zmiana nie ruszyła ani jednego bitu wyniku." if r["identical"] else
               "PRZYCZYNA: zmiana zmieniła odpowiedź." if r["changed"] else "Odpowiedź została ta sama.")
    return r, "\n".join(["  przed                  po", *rows, verdict,
                         f"Szansa „{r['word']}”: {pct(r['p_before'])} → {pct(r['p_after'])}, "
                         f"logit {r['logit_before']:.3f} → {r['logit_after']:.3f}, liczone od warstwy {r['from_layer']}."])


def step(text):
    piece, _, pos = text.partition(":")
    if not pos.isdecimal():
        raise argparse.ArgumentTypeError("Podaj część i numer słowa, np. L23.H4:4.")
    return piece, int(pos)


def slad(s, a):
    ids = s._ids(a.zdanie, chat=a.rozmowa)
    r = s.trail(ids, a.slowo, a.odpowiedz, a.wzgledem, a.droga, a.ile)
    words = [s.m.word(i) for i in ids]
    parent = a.droga[-1][0] if a.droga else None
    edits = [f"{p['piece']}[{p['pos']}]->{parent}=off" if parent else f"{p['piece']}[{p['pos']}]=off" for p in r["parts"]]
    checks = [None] * len(edits)
    if not a.bez_sprawdzenia:
        todo = [i for i, e in enumerate(edits) if parent or not e.startswith("emb")]
        for i, c in zip(todo, s.verify(ids, [{"edit": edits[i], "value": r["parts"][i]["value"]} for i in todo], a.slowo, r["target"]["id"])):
            checks[i] = c
        r["checks"] = checks
    head = f"Słowo „{r['target']['word']}”, szansa {pct(r['target']['p'])}, logit {r['target']['logit']:.4f}"
    lines = [head, f"{'Rozkład części ' + parent if parent else 'Rozkład odpowiedzi'}: {r['value']:.6f} = suma {r['sum']:.6f} + reszta {r['remainder']:.1e}"]
    sources = r.get("sources", [])[:3]
    looks = [None] * 3 if a.bez_sprawdzenia else s.verify(
        ids, [{"edit": f"{parent}[{a.droga[-1][1]}:{x['pos']}]=off", "value": x["value"]} for x in sources], a.slowo, r["target"]["id"])
    for x, c in zip(sources, looks):
        end = f", bez tego spojrzenia szansa {pct(c['p'])} ({c['verdict']})" if c else ""
        lines.append(f"  patrzy na słowo {x['pos']} „{words[x['pos']]}”: uwaga {x['weight']:.2f}, wkład {x['value']:+.3f}{end}")
    test = "po przecięciu połączenia" if parent else "po wyłączeniu przy tym słowie"
    lines.append(f"  {'część':10}{'słowo':16}{'wkład':>9}   {test} (szansa)")
    for p, c in zip(r["parts"], checks):
        end = "" if c is None else f"{pct(c['p'])}  {c['verdict']}" + (f", odpowiedź: {c['answer']}" if c["changed"] else "")
        lines.append(f"  {p['piece']:10}{str(p['pos']) + ' ' + words[p['pos']]:16}{p['value']:+9.3f}   {end}")
    lines.append(f"  pozostałe {r['rest']['count']}: {r['rest']['value']:+.3f}")
    return r, "\n".join(lines)


def read(name):
    """Tekst z pliku. Windows chętnie zapisuje inne kodowania, więc błąd mówi, co zrobić."""
    try:
        return Path(name).read_text("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(f"Plik {Path(name).name} nie jest zapisany w UTF-8. Zapisz go w tym kodowaniu.") from None
    except OSError:
        raise ValueError(f"Nie można odczytać pliku {Path(name).name}. Sprawdź nazwę i katalog.") from None


def save_place(name):
    """Sprawdź miejsce zapisu przed długim liczeniem."""
    if not name:
        return None
    target = Path(name)
    if target.is_dir():
        raise ValueError(f"{target.name} to katalog. Podaj nazwę pliku.")
    target.parent.mkdir(parents=True, exist_ok=True)
    new = not target.exists()
    target.open("a", encoding="utf-8").close()
    if new:
        target.unlink()
    return target


def save(target, r):
    """Zapisz wynik i zwróć zdanie o tym. Błąd zapisu nie kasuje wyniku."""
    try:
        target.write_text(json.dumps(r, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")
        return f"Zapisano {target.name}."
    except OSError as err:
        print(f"NIE ZAPISANO {target.name}: {err.strerror}.", file=sys.stderr)
        return f"NIE ZAPISANO {target.name}: {err.strerror}."


def saved_result(name):
    text = read(name)
    try:
        return json.loads(text)
    except (ValueError, RecursionError):   # Także za długa liczba i zbyt głębokie zagnieżdżenie.
        raise ValueError(f"Plik {Path(name).name} nie jest poprawnym zapisem JSON.") from None


def count(work):
    """Długie liczenie z postępem. Ctrl+C kończy je i oddaje to, co już jest."""
    last, stop = [0.0], threading.Event()

    def progress(done, total, stage):
        if time.time() - last[0] > 0.5 or done == total:
            last[0] = time.time()
            print(f"\r{stage}: {done} z {total}   ", end="", file=sys.stderr, flush=True)
    before = signal.signal(signal.SIGINT, lambda *_: stop.set())
    try:
        return work(progress=progress, stopped=stop.is_set)
    finally:
        signal.signal(signal.SIGINT, before)
        print(file=sys.stderr)


def mapa(s, a):
    fixed = [p for x in a.stale for p in x.replace(",", " ").split()]
    if a.ile < 1:
        raise ValueError("--ile musi wynosić co najmniej 1.")
    if a.powtorz and (a.zdania or a.plik or a.ciagi or a.ziarno is not None or a.rozmowa or a.mierz or a.wylaczanie or a.odpowiedz or fixed or a.zestaw
                      or a.bez_par or a.slowo != -1):
        raise ValueError("--powtorz bierze zdania i ustawienia z pliku. Nie podawaj ich drugi raz.")
    target, same = save_place(a.zapisz), None
    if a.powtorz:
        saved = saved_result(a.powtorz)
        r, same = count(lambda **o: causes.again(s.causes, saved, **o))
    else:
        texts = [*a.zdania, *(read(a.plik).splitlines() if a.plik else [])]
        args = s.map_input(texts, a.ciagi, causes.SEED if a.ziarno is None else a.ziarno, a.rozmowa, a.odpowiedz, fixed, [x.replace(' ', '').split("+") for x in a.zestaw])
        r = count(lambda **o: s.causes.run(**args, measure=a.mierz, method=a.wylaczanie or "zero", pairs=not a.bez_par, pos=a.slowo, **o))
    end = save(target, r) if target else None

    def value(x, key="effect"):
        return "nie zmierzono" if x[key] is None else f"{x[key]:+.3f}"

    def noise(x):
        return "" if x["sd"] is None else f"  ±{x['sd']:.3f}, dodatni w {x['helps']} z {x['n']}"
    lines = [f"Mapa przyczyn. Teksty: {len(r['texts'])}. Pomiar: {r['measure_text']}. Wyłączanie: {r['method_text']}."
             + (f" Stale wyłączone: {', '.join(r['fixed'])}." if r["fixed"] else "")]
    if len(r["texts"]) == 1 and r["measure"] == "odpowiedz" and r["places"][0]["words"]:
        lines.append(f"Śledzone słowo: „{r['places'][0]['words'][0]}”, szansa {causes.percent(r['loss'][0])} w sieci bez zmian.")
    lines += r["notes"]
    if r["kind"] == "ciagi":
        lines.append(f"Ciągi losowych słów z powtórką, ziarno {r['source']['seed']}.")
    else:
        lines += [f"  „{t['text']}”" for t in r["texts"][:3]] + ([f"  oraz inne: {len(r['texts']) - 3}"] if len(r["texts"]) > 3 else [])
        if r["source"]["chat"]:
            lines.append("Zdania zapisano jako pytania w rozmowie.")
    lines.append(f"  {'część':10}{'skutek':>9}{'wkład':>9}")
    for x in r["parts"][:a.ile]:
        share = "" if x["share"] is None else f"{x['share']:+.3f}"
        lines.append(f"  {x['piece']:10}{value(x):>9}{share:>9}{noise(x)}" + (f"  [{x['mark']}]" if x["mark"] else ""))
    for mark in ("duży wkład, mały skutek", "mały wkład, duży skutek"):
        found = [x["piece"] for x in r["parts"] if x["mark"] == mark]
        lines.append(f"{mark[0].upper() + mark[1:]}: {', '.join(found[:a.ile]) or 'nic'}" + (f" oraz inne: {len(found) - a.ile}" if len(found) > a.ile else ""))
    for title, rows in (("Własne zestawy", r["sets"]), ("Pary", r["pairs"] or [])):
        if rows:
            rows = sorted(rows, key=lambda x: -abs(x["extra"]["effect"]) if x["extra"]["effect"] is not None else 1)[:a.ile]
            lines.append(f"{title}: skutek razem i dodatek ponad sumę osobnych skutków")
            lines += [f"  {' + '.join(x['pieces']):22}{value(x['together']):>9}{value(x['extra']):>9}{noise(x['extra'])}" for x in rows]
    if r["pairs"] is None or (r["wanted_pairs"] and not r["pairs"]):
        lines.append("Pary: nie zmierzono.")
    lines.append("Skutek to wzrost błędu w natach po wyłączeniu, czyli pomiar. Wkład to rachunek w sieci bez zmian.")
    lines.append("Dotyczy tylko tych tekstów i tego sposobu wyłączania.")
    if same:
        gap = "brak wspólnych pomiarów" if same["largest"] is None else f"największa różnica {same['largest']:.1e} na {same['compared']} pomiarach"
        if same["only_one"]:
            gap += f", części i pary obecne tylko w jednej mapie: {same['only_one']}"
        lines.append(f"Powtórzenie: {gap}. Ten sam kod: {'tak' if same['same_code'] else 'nie'}. Te same pliki modelu: {'tak' if same['same_model'] else 'nie'}.")
    if end:
        lines.append(end)
    return r, "\n".join(lines)


def zapas(s, a):
    if a.ile < 1:
        raise ValueError("--ile musi wynosić co najmniej 1.")
    if a.przyklady < 0:
        raise ValueError("--przyklady musi wynosić co najmniej 1.")
    if a.ziarno is not None and (not a.ciagi or a.ziarno < 0):
        raise ValueError("--ziarno działa tylko z --ciagi i nie może być ujemne.")
    if (a.slowo != -1 or a.odpowiedz) and (a.ciagi and a.mierz is None or a.mierz not in (None, "odpowiedz")):
        raise ValueError("--slowo i --odpowiedz działają tylko przy pomiarze odpowiedz.")
    target = save_place(a.zapisz)
    texts = [*a.zdania, *(read(a.plik).splitlines() if a.plik else [])]
    if a.przyklady:
        if a.siec != "zapasowa" or texts or a.ciagi:
            raise ValueError("--przyklady działa tylko z --siec zapasowa i bez własnych zdań.")
        texts = synthetic.copying(a.przyklady)
    args = s.map_input(texts, a.ciagi, causes.SEED if a.ziarno is None else a.ziarno, a.rozmowa, a.odpowiedz)
    starts = [p for x in a.od for p in x.replace(",", " ").split()]
    r = count(lambda **o: backups.Backups(s.causes).run(**args, measure=a.mierz, method=a.wylaczanie or "zero", pos=a.slowo, starts=starts, **o))
    end = save(target, r) if target else None
    lines = [f"Zapas. Teksty: {len(r['texts'])}. Pomiar: {r['measure_text']}. Wyłączanie: {r['method_text']}. Przebiegi: {r['runs']}.", *r["notes"]]
    if r["checked_on"]:
        lines.append(f"Szukanie na {len(r['found_on'])} tekstach, sprawdzenie na {len(r['checked_on'])} innych.")
    for x in r["sets"][:a.ile]:
        shown = x["checked"] or x["found"]
        lines += [f"{' + '.join(x['pieces'])}: {backups.KINDS[x['kind']]}, {x['status']}. Bez całego zestawu strata {shown['together']:.2f} (przewaga).",
                  f"  {'część':10}{'sama':>8}{'bez reszty':>12}{'reszta pokrywa':>16}{'pisze zwykle':>14}{'pisze bez reszty':>18}"]
        for m in shown["members"]:
            covered = "" if m["covered"] is None else f"{100 * m['covered']:.0f}%"
            lines.append(f"  {m['piece']:10}{m['alone']:>8.2f}{m['need']:>12.2f}{covered:>16}{m['usual']:>14.2f}{m['without']:>18.2f}")
        if x["status"] == "niepotwierdzony":
            lines.append(f"  Zapas widać w {min(m['texts'] for m in shown['members'])} z {shown['n']} tekstów sprawdzających. Więcej tekstów może to rozstrzygnąć.")
    if len(r["sets"]) > a.ile:
        lines.append(f"Oraz inne zestawy: {len(r['sets']) - a.ile}.")
    if not r["sets"]:
        lines.append("Do chwili przerwania nie oceniono do końca żadnego zestawu." if r["stopped"] else "Nie znaleziono zapasu.")
    lines.append("„Sama”: strata po wyłączeniu tylko tej części. „Bez reszty”: strata po jej wyłączeniu, gdy pozostałe z zestawu już nie działają.")
    lines.append("Nie widać zapasu, który nie pisze wprost do odpowiedzi. Dotyczy tylko tych tekstów i tego sposobu wyłączania.")
    return r, "\n".join([*lines, *([end] if end else [])])


def ab(s, a):
    if a.ile < 1 or a.prog is not None and not 0 <= a.prog <= 2:
        raise ValueError("--ile musi wynosić co najmniej 1, a --prog od 0 do 2.")
    target, same = save_place(a.zapisz), None
    if a.powtorz:
        if a.zdania or a.plik or a.b_zdanie or a.b_plik or a.a_zmiana or a.b_zmiana or a.a_wagi or a.b_wagi or a.czesci or a.zamien \
                or a.wszystkie or a.odpowiedz or a.rozmowa or a.bez_przyczyn:
            raise ValueError("--powtorz bierze zdania i ustawienia z pliku. Nie podawaj ich drugi raz.")
        saved = saved_result(a.powtorz)
        r, same = count(lambda **o: compare.again(s.m, saved, s.other, **o))
        r["limit"] = r["limit"] if a.prog is None else a.prog
    else:
        texts = [*a.zdania, *(read(a.plik).splitlines() if a.plik else [])]
        other = [*a.b_zdanie, *(read(a.b_plik).splitlines() if a.b_plik else [])]
        parts = [p for x in a.czesci for p in x.replace(",", " ").split()]
        if parts and "int4" not in (a.a_wagi, a.b_wagi) and "int8" not in (a.a_wagi, a.b_wagi):
            raise ValueError("--czesci wybiera części do zaokrąglenia. Dodaj --b-wagi int8 albo int4.")

        def side(texts, edits, kind):
            spec = {"other": True} if kind == "drugi" else {"round": kind, "parts": parts} if kind in weights.BITS else None
            return {"texts": texts, "edits": edits, "weights": spec, "chat": a.rozmowa}
        sides = [side(texts, a.a_zmiana, a.a_wagi), side(other or texts, a.b_zmiana, a.b_wagi or ("drugi" if a.model_b and not a.a_wagi else None))]
        args = s.ab_input(*(sides[::-1] if a.zamien else sides), "wszystkie" if a.wszystkie else "koniec", a.odpowiedz, not a.bez_przyczyn)
        r = count(lambda **o: compare.compare(**args, limit=compare.LIMIT if a.prog is None else a.prog, **o))
    end = save(target, r) if target else None

    def value(x):
        return "nie zmierzono" if x["effect"] is None else size(x["effect"], "+")

    def size(x, sign=""):   # Mała liczba nie może wyglądać jak dokładne zero.
        return "0" if x == 0 else f"{x:{sign}.1e}" if abs(x) < 1e-3 else f"{x:{sign}.4f}"

    def nats(x):
        return "0 (dokładnie)" if x == 0 else f"{size(x)} nata"

    def place(x):
        return "nie ma" if x is None else f"{r['stages'][x['stage']]}, słowo {x['word']}, {100 * x['size']:.3g}% wielkości stanu"
    lines = [f"Porównanie A/B. Zdania: {len(r['sentences'])}. Pomiar: {r['where_text']}."]
    for name, x in zip("AB", r["sides"]):
        w = x["weights"]
        about = w["kind"] + (f" {w['round'].upper()} ({', '.join(w['parts']) if len(w['parts']) < 6 else 'części: ' + str(len(w['parts']))})" if "round" in w else "")
        lines.append(f"  {name}: wagi {about}; zmiany: {', '.join(x['edits']) or 'brak'}; „{(x['texts'] or ['(tokeny)'])[0]}”"
                     + (f" oraz inne zdania: {len(x['rows']) - 1}" if len(x["rows"]) > 1 else "") + (", jako pytanie w rozmowie" if x["chat"] else ""))
        if "round" in w:
            lines.append(f"     {w['rule']}")
    lines += r["notes"]
    for n, x in enumerate(r["sentences"][:a.ile]):
        if x is None:
            lines.append(f"Zdanie {n + 1}: nie zmierzono.")
            continue
        lines.append(f"Zdanie {n + 1}: odległość ({r['where_text']}): {nats(x['distance'])}")
        lines.append(f"  pierwsza różnica w ogóle: {place(compare.first(x['rel']))}")
        lines.append(f"  pierwsza znacząca (od {100 * r['limit']:g}%): {place(compare.first(x['rel'], r['limit']))}")
        w = x["word"]
        lines.append(f"  po ostatnim słowie: A „{x['answers'][0][-1][-1]}” {pct(x['top'][0][-1])}, B „{x['answers'][1][-1][-1]}” {pct(x['top'][1][-1])}")
        lines.append("  końcowa odpowiedź wszędzie taka sama" if w is None else
                     f"  inna odpowiedź najwcześniej po słowie {w} „{x['words'][0][w]}”: A „{x['answers'][0][-1][w]}”, B „{x['answers'][1][-1][w]}”, "
                     f"w rachunku ze stanów na stałe od warstwy {x['since'][w]}")
        if w is not None and r["where"] == "koniec" and w < len(x["since"]) - 1:
            lines.append("  Odległość i lista części dotyczą tylko odpowiedzi po ostatnim słowie. To miejsce obejmie --wszystkie.")
        if x["change"] is not None and r["where"] == "koniec":
            lines.append(f"  szansa słowa „{x['targets'][0]}”: zmiana logarytmu z A na B {size(x['change'], '+')}")
    if len(r["sentences"]) > a.ile:
        lines.append(f"… oraz inne zdania: {len(r['sentences']) - a.ile}")
    if r["distance"]["effect"] == 0 and any(x and compare.first(x["rel"]) for x in r["sentences"]):
        lines.append(f"Odległość jest dokładnie zero ({r['where_text']}), więc nie ma czego przypisać częściom. Różnica jest tylko w innych miejscach."
                     + (" Obejmie je --wszystkie." if r["where"] == "koniec" else ""))
    if r["causes"] and r["distance"]["effect"]:
        d = r["distance"]
        lines.append(f"Średnia odległość: {nats(d['effect'])}" + ("" if d["sd"] is None else f" ±{size(d['sd'])}, zdań: {d['n']}") + ". Ile z niej znika:")
        lists = [[x for x in r[k] if x["gone"]["effect"] is not None] for k in ("restore", "insert")]
        rank = [{x["part"]: n + 1 for n, x in enumerate(rows)} for rows in lists]
        for k, title in enumerate(("w B część wzięta z A", "w A część wzięta z B")):
            rows, back = lists[k], lists[1 - k]
            cut = rows if len(rows) <= a.ile else rows[:a.ile - a.ile // 3] + rows[len(rows) - a.ile // 3:]
            lines.append(f"{title}   {'nata':>9}{'udział':>9}  miejsce na drugiej liście")
            if not rows:
                lines.append("  nie zmierzono")
            for n, x in enumerate(cut):
                if len(rows) > a.ile and n == a.ile - a.ile // 3:
                    lines.append(f"  … oraz inne: {len(rows) - a.ile}")
                noise = "" if x["gone"]["sd"] is None else f"  ±{size(x['gone']['sd'])}, dodatni w {x['gone']['helps']} z {x['gone']['n']}"
                share = "–" if x["share"] is None else "0%" if x["share"] == 0 else "≈ 0%" if abs(x["share"]) < 5e-4 else f"{100 * x['share']:+.1f}%"
                other = f"{rank[1 - k][x['part']]} z {len(back)}" if x["part"] in rank[1 - k] else "nie zmierzono"
                lines.append(f"  {x['part']:20}{value(x['gone']):>10}{share:>9}  {other}{noise}")
            if len(rows) > a.ile and a.ile // 3 == 0:
                lines.append(f"  … oraz inne: {len(rows) - a.ile}")
        same_parts = sum(x.get("reason") == "taka sama w A i B" for x in r["restore"])
        missing = [sum(x.get("reason") == "nie zmierzono" for x in r[k]) for k in ("restore", "insert")]
        lines.append(f"Części takie same w A i B: {same_parts}." + (f" Nie zmierzono: {missing[0]} i {missing[1]}." if any(missing) else ""))
        lines.append("Wartość ujemna: po zamianie jest dalej niż było. Udziały nie muszą się sumować do 100%.")
        if r["exact"] is not None:
            lines.append(f"Kontrola: wszystkie części naraz dają dokładnie drugą stronę: {'tak' if r['exact'] else 'NIE'}.")
    lines.append("Odpowiedzi ze stanów pośrednich to rachunek, a listy części to pomiar. Dotyczy tylko tych zdań.")
    if same:
        gap = "brak wspólnych pomiarów" if same["largest"] is None else f"największa różnica {same['largest']:.1e} na {same['compared']} pomiarach"
        if same["only_one"]:
            gap += f", listy części obecne tylko w jednym porównaniu albo różnej długości: {same['only_one']}"
        gap += f". Te same odpowiedzi: {'tak' if same['same_answers'] else 'nie'}"
        lines.append(f"Powtórzenie: {gap}. Ten sam kod: {'tak' if same['same_code'] else 'nie'}. Te same pliki modelu: {'nie sprawdzono, bo ta sieć nie ma plików' if same['same_model'] is None else 'tak' if same['same_model'] else 'nie'}.")
    if end:
        lines.append(end)
    return r, "\n".join(lines)


def drogi(s, a):
    target = save_place(a.zapisz)
    for method, option, given in (("srednia", "--srednia-plik", a.srednia_plik), ("dawca", "--dawca albo --dawca-plik", a.dawca or a.dawca_plik),
                                  ("stala", "--stala-plik", a.stala_plik)):
        if a.wylaczanie == method and not given:
            raise ValueError(f"--wylaczanie {method} wymaga opcji {option}.")
        if given and a.wylaczanie != method:
            raise ValueError(f"Opcja {option} działa tylko razem z --wylaczanie {method}.")

    def encode(texts):
        return [s._ids(t, chat=a.rozmowa) for t in texts]

    def lines_of(name):
        return [t for t in read(name).splitlines() if t.strip()]
    texts = [*(t for t in a.zdania if t.strip()), *(lines_of(a.plik) if a.plik else [])]
    groups = {}
    for x in a.grupa:
        name, _, parts = x.partition("=")
        if not name.strip() or not parts.strip() or name.strip() in groups:
            raise ValueError("Grupę podaj raz, jako nazwa=części, np. uwaga=L16.uwaga+L15.uwaga.")
        groups[name.strip()] = parts.split("+")
    constants = saved_result(a.stala_plik) if a.stala_plik else None
    if a.stala_plik and not isinstance(constants, dict):
        raise ValueError(f'Plik {Path(a.stala_plik).name} z opcji --stala-plik ma mieć wektor dla każdego źródła: {{"L15.H6": [...]}}.')
    families = [*a.rodzina, *(lines_of(a.rodzina_plik) if a.rodzina_plik else [])]
    given = {"fit_rows": encode(lines_of(a.srednia_plik)) if a.srednia_plik else None, "constants": constants, "rodziny": families or None,
             "donors": encode([*a.dawca, *(lines_of(a.dawca_plik) if a.dawca_plik else [])]) if a.dawca or a.dawca_plik else None}
    r = count(lambda **o: paths.Paths(s.m).run(encode(texts), [p for x in a.zrodla for p in x.replace(",", " ").split()], a.czytajaca, a.wylaczanie,
                                               groups or None, channels=a.kanal, texts=texts, **given, **o))
    r["chat"] = a.rozmowa
    end = save(target, r) if target else None

    def value(x, none="nie zmierzono"):
        return none if x is None else f"{x:.4g}"

    def ways(x):
        return f"tylko V {value(x['v'])}, tylko Q i K {value(x['qk'])}, cała {value(x['whole'])}"
    lines = [f"Drogi od {', '.join(r['sources'])} do {r['reader']}. Zastępowanie: {r['method_text']}.", *r["notes"]]
    if a.rozmowa:
        lines.append("Przy --rozmowa miara obejmuje też słowa szablonu rozmowy, a nie tylko Twoje zdanie.")
    for n, x in enumerate(r["texts"][:a.ile]):
        lines.append(f"Tekst {n + 1} „{x['text']}”: " + (x["reason"] if x["reason"] else f"D {value(x['h']['D'])}, pełna zmiana Q, K i V {value(x['h']['pelna'])}"))
        if x["reason"]:
            continue
        lines.append(f"  {'grupa':22}{'S: tylko ona':>14}{'E: bez niej':>14}{'N: odległość':>14}{'kierunek':>14}")
        lines += [f"  {g:22}{value(x['h']['S'][g]):>14}{value(x['h']['E'][g]):>14}{value(x['h']['N'][g]):>14}{value(x['h']['cos'][g], 'całość: 0' if x['h']['S'][g] else 'brak zmiany'):>14}" for g in x["h"]["S"]]
        for name, c in x["channels"].items():
            lines += [f"  {name}, zmiana w warstwie pośredniej: {ways(c['size'])}, reszta {value(c['size']['rest'])}", f"  {name}, skutek w {r['reader']}: {ways(c['S'])}"]
        for m in x["maski"]["masks"][1:] if x["maski"] and len(r["sources"]) > 1 else ():
            lines.append(f"  zastąpione {'+'.join(m['sources'])}: D {value(m['h']['D']['Q'])}, pełna zmiana {value(m['h']['D']['pelna'])}")
        for m in x["maski"]["interactions"] if x["maski"] else ():
            vectors, energy = m["h"]["wektory"], m["h"]["energia"]
            lines.append(f"  razem {' i '.join(m['sources'])}: interakcja wektorów {value(vectors['Q'])} (pełna zmiana {value(vectors['pelna'])}), "
                         f"interakcja energii {value(energy['Q'])} (pełna zmiana {value(energy['pelna'])})")
    if len(r["texts"]) > a.ile:
        lines.append(f"Dalsze teksty: {len(r['texts']) - a.ile}. " + ("Wszystkie są w zapisie JSON." if target else "Więcej pokaże --ile."))
    lines.append("D, S, E i N to kwadraty długości, średnia po słowach od 2. D, S i E mówią, jak daleko jest zapis głowicy od zapisu bez zmian: "
                 "gdy zmienią się wszystkie grupy, tylko ta jedna albo wszystkie bez niej.")
    lines.append("N to kwadrat odległości dwóch zapisów: ze wszystkimi grupami i ze wszystkimi bez tej jednej. N nie mówi, czy zmiana maleje, i może być większe od D. "
                 "Ile zostaje bez grupy, mówi E.")
    if any(x["maski"] and x["maski"]["interactions"] for x in r["texts"][:a.ile]):
        lines.append("Interakcja wektorów to średni kwadrat długości różnicy, nigdy ujemny. Interakcja energii to różnica średnich kwadratów długości całego zapisu głowicy, "
                     "więc może być ujemna. Tych dwóch liczb nie porównuje się ze sobą.")
    if r["channels"]:
        lines.append("Liczby kanałów to też kwadraty długości. Nie sumują się.")
    lines.append("Dotyczy tylko tych tekstów i tego sposobu zastępowania.")
    if end:
        lines.append(end)
    return r, "\n".join(lines)


def wagi(s, a):
    v = s.weights(a.czesc)
    lines = [f"{v['piece']} (same wagi, bez tekstu)"]
    names = {"tak": "tak", "slabo": "słaby ślad", "odwrotnie": "odwrotnie (osłabia)", "nie": "nic nie znaleziono"}
    for key, title in (("copying", "Kopiuje słowa"), ("matching", "Dopasowuje takie same słowa")):
        if key in v:
            x = v[key]
            top = f", własne słowo w pierwszej 10: {pct(x['ranks']['top10'])}" if x["ranks"] else ""
            lines.append(f"{title}: {names[x['verdict']]} (wskaźnik {x['score']:.2f}, próg {x['limit']:.2f}{top})")
    for c in v.get("channels", []):
        for side in c["sides"]:
            lines.append(f"  czyta: {show_words(side['reads'])}  →  zapisuje: {show_words(side['writes'])}")
    for key, title in (("gate", "Bramkę otwiera"), ("up", "Znak zależy od"), ("down", "Zapisuje")):
        if key in v and v["kind"] == "N":
            lines.append(f"{title}: {show_words(v[key]['more'])}  |  przeciwnie: {show_words(v[key]['less'])}")
    if "part_of" in v:
        lines.append(f"Należy do: {', '.join(v['part_of'])}")
    for r in v.get("reads", []):
        lines.append(f"  czyta: {show_words(r['more'])}  |  {show_words(r['less'])}")
    if "biggest" in v:
        lines.append("Największe neurony: " + ", ".join(r["piece"] for r in v["biggest"]))
    for side, title in (("earlier", "Wcześniejsi partnerzy"), ("later", "Późniejsi partnerzy")):
        for x in v.get("partners", {}).get(side, []):
            rows = ", ".join(f"{r['piece']} ({r['strength']:+.2f})" for r in x["found"][:6])
            lines.append(f"{title}, {'głowice' if x['kind'] == 'H' else 'neurony'}: {rows or 'nic nie znaleziono'} [próg {x['limit']:.2f}]")
    for key, x in v.get("repeats", {}).items():
        title = {"output": "Podobny zapis", "attention": "Podobna uwaga", "whole": "Podobny cały neuron"}[key]
        lines.append(f"{title}: " + (", ".join(f"{r['piece']} ({r['strength']:+.2f})" for r in x["found"]) or "nic nie znaleziono"))
    lines += [f"Znalezisko: {r['label']}: {r['a']} – {r['b'] or ''} siła {r['strength']}, {r['pass_text']} {r['note']}" for r in v["findings"]]
    return v, "\n".join([*lines, "To podobieństwo wag, nie dowód działania. Przyczynę pokaże polecenie porownaj."])


def kod(s, a):
    ids = s._ids(a.zdanie, chat=a.rozmowa)
    t = s._trace(ids)
    if a.szkic:
        r = s.aim_view.sketch(a.czesc, t, a.regula)
        files = r.pop("blobs")
        name = f"{str(parse_piece(a.czesc)).replace('.', '_')}.szkic.aim"
        note = (f"SZKIC. Na tym zdaniu pokrywa {pct(r['overlap'])} uwagi głowicy. "
                f"Sam kod reguły liczy ją dokładnie: {'tak' if r['code_matches_rule'] else 'NIE'}.")
    else:
        r = s.aim_view.exact(a.czesc, t)
        files, name = {r["file"]: r.pop("data")}, r["file"].replace(".safetensors", ".aim")
        f, d = r["f32"], r["f64"]
        note = (f"{'KOD DOKŁADNY' if r['exact'] else 'KOD NIEZGODNY'}. FP64 zaokrąglone do FP32: różnych wartości "
                f"{d['different']} z {d['values']}. FP32: różnych {f['different']}, największa różnica {f['max']:.1e}.")
    if a.zapisz:
        folder = Path(a.zapisz)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(r["source"], "utf-8", newline="\n")
        for file, data in files.items():
            (folder / file).write_bytes(data)
        note += f"\nZapisano {name} i {len(files)} plik(ów) wag. Sprawdź: python aim.py check {(folder / name).as_posix()}"
    return r, f"{r['source']}\n{note}"


def at_least_one(text):
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError("potrzebna jest liczba od 1 w górę")
    return int(text)


def port_number(text):
    if not text.isdecimal() or int(text) > 65535:
        raise argparse.ArgumentTypeError("port to liczba od 0 do 65535")
    return int(text)


def main():
    for out in (sys.stdout, sys.stderr):   # Zanim cokolwiek wypiszemy: domyślne kodowanie Windows nie zna wszystkich znaków.
        if hasattr(out, "reconfigure"):
            out.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="debugger", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--siec", choices=("smol", "mala", "zapasowa", "losowa"), default="smol", help="który model wczytać")
    p.add_argument("--model", help="katalog z plikami modelu (domyślnie pobiera je raz do pamięci podręcznej)")
    p.add_argument("--model-b", metavar="KATALOG", help="drugi model o tych samych kształtach, do porównania A/B")
    p.add_argument("--znaleziska", help="plik findings.json do pokazania w widoku wag")
    p.add_argument("--json", action="store_true", help="wypisz pełne dane zamiast skrótu")
    sub = p.add_subparsers(dest="polecenie")
    page = sub.add_parser("strona", help="lokalna strona")
    page.add_argument("--port", type=port_number, default=PORT, help=f"domyślnie {PORT}, a gdy zajęty, dowolny wolny")
    page.add_argument("--bez-przegladarki", action="store_true")
    text = argparse.ArgumentParser(add_help=False)
    text.add_argument("zdanie")
    text.add_argument("--rozmowa", action="store_true", help="zapisz zdanie jako pytanie w rozmowie")
    where = argparse.ArgumentParser(add_help=False)
    where.add_argument("--slowo", type=int, default=-1, help="po którym słowie patrzeć na odpowiedź")
    where.add_argument("--odpowiedz", help="które słowo śledzić (domyślnie najlepsze)")
    changes = argparse.ArgumentParser(add_help=False, epilog=runner.__doc__)
    changes.add_argument("--zmiana", action="append", default=[], help="np. L23.H4=off, można powtórzyć")
    x = sub.add_parser("krok", parents=[text, changes, where], help="odpowiedź po każdej warstwie i zatrzymania")
    x.add_argument("--stop", action="append", help="np. L10.N17>3 albo odpowiedz=␣Paris")
    x.add_argument("--nowe", type=int, default=0, help="ile słów dopisać, szukając zatrzymania")
    sub.add_parser("porownaj", parents=[text, changes, where], help="przed zmianą i po niej", epilog=runner.__doc__,
                   formatter_class=argparse.RawDescriptionHelpFormatter)
    x = sub.add_parser("slad", parents=[text, where], help="skąd wzięła się odpowiedź")
    x.add_argument("--droga", nargs="+", type=step, default=[], help="kolejne części wstecz, np. L23.H4:4 L0.MLP:3")
    x.add_argument("--wzgledem", help="odejmij logit innego słowa albo średnią (mean)")
    x.add_argument("--ile", type=int, default=12)
    x.add_argument("--bez-sprawdzenia", action="store_true", help="pomiń próby wyłączenia")
    x = sub.add_parser("mapa", help="wyłącz osobno każdą głowicę i MLP, potem pary")
    x.add_argument("zdania", nargs="*", metavar="zdanie")
    x.add_argument("--plik", help="plik tekstowy, jedno zdanie w wierszu")
    x.add_argument("--ciagi", type=int, default=0, metavar="N", help="zamiast zdań: N losowych ciągów z powtórką")
    x.add_argument("--ziarno", type=int, help=f"ziarno losowania ciągów, domyślnie {causes.SEED}")
    x.add_argument("--rozmowa", action="store_true", help="zapisz zdania jako pytania w rozmowie")
    x.add_argument("--wylaczanie", choices=list(causes.METHODS), help="co wstawić zamiast wyniku części, domyślnie zero")
    x.add_argument("--mierz", choices=list(causes.MEASURES), help="domyślnie odpowiedz dla zdań i powtorka dla ciągów")
    x.add_argument("--slowo", type=int, default=-1, help="po którym słowie mierzyć odpowiedź")
    x.add_argument("--odpowiedz", help="które słowo śledzić (domyślnie najlepsze w sieci bez zmian)")
    x.add_argument("--stale", action="append", default=[], metavar="CZĘŚĆ", help="część wyłączona przez cały czas, kilka po przecinku")
    x.add_argument("--zestaw", action="append", default=[], help="własna para lub zestaw, np. L17.H3+L18.H6, można powtórzyć")
    x.add_argument("--bez-par", action="store_true", help="pomiń 66 par")
    x.add_argument("--ile", type=int, default=15, help="ile wierszy wypisać")
    x.add_argument("--zapisz", metavar="PLIK", help="zapisz pełny wynik w JSON")
    x.add_argument("--powtorz", metavar="PLIK", help="powtórz zapisaną mapę i porównaj")
    x = sub.add_parser("zapas", help="znajdź części, które przejmują pracę wyłączonych")
    x.add_argument("zdania", nargs="*", metavar="zdanie")
    x.add_argument("--plik", help="plik tekstowy, jedno zdanie w wierszu")
    x.add_argument("--ciagi", type=int, default=0, metavar="N", help="zamiast zdań: N losowych ciągów z powtórką")
    x.add_argument("--ziarno", type=int, help=f"ziarno losowania ciągów, domyślnie {causes.SEED}")
    x.add_argument("--rozmowa", action="store_true", help="zapisz zdania jako pytania w rozmowie")
    x.add_argument("--przyklady", type=int, default=0, metavar="N", help="N gotowych zdań dla --siec zapasowa")
    x.add_argument("--od", action="append", default=[], metavar="CZĘŚĆ", help=f"zacznij od tych części, kilka po przecinku; domyślnie {backups.STARTS} o największym przejęciu. Pary sprawdzamy wtedy tylko z ich udziałem")
    x.add_argument("--wylaczanie", choices=list(causes.METHODS), help="domyślnie zero; średnia może nie obudzić zapasu")
    x.add_argument("--mierz", choices=list(causes.MEASURES), help="domyślnie odpowiedz dla zdań i powtorka dla ciągów")
    x.add_argument("--slowo", type=int, default=-1, help="po którym słowie mierzyć odpowiedź")
    x.add_argument("--odpowiedz", help="które słowo śledzić (domyślnie najlepsze w sieci bez zmian)")
    x.add_argument("--ile", type=int, default=10, help="ile zestawów wypisać")
    x.add_argument("--zapisz", metavar="PLIK", help="zapisz pełny wynik w JSON")
    x = sub.add_parser("ab", help="porównaj dwa przebiegi i znajdź część odpowiedzialną za różnicę", epilog=weights.__doc__,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    x.add_argument("zdania", nargs="*", metavar="zdanie", help="zdanie strony A, a bez --b-zdanie także B")
    x.add_argument("--plik", help="plik tekstowy, jedno zdanie w wierszu")
    x.add_argument("--b-zdanie", action="append", default=[], help="inne zdanie dla B, o tej samej liczbie tokenów, można powtórzyć")
    x.add_argument("--b-plik", help="plik ze zdaniami dla B")
    x.add_argument("--a-zmiana", action="append", default=[], help="zmiana w A, np. L23.H4=off, można powtórzyć")
    x.add_argument("--b-zmiana", action="append", default=[], help="zmiana w B, można powtórzyć")
    x.add_argument("--a-wagi", choices=("bez", "int8", "int4", "drugi"), help="wagi A: bez zmian (domyślnie), zaokrąglone albo z --model-b")
    x.add_argument("--b-wagi", choices=("bez", "int8", "int4", "drugi"), help="wagi B; domyślnie bez zmian, a z --model-b i bez --a-wagi: drugi model")
    x.add_argument("--czesci", action="append", default=[], help="co zaokrąglić: L3.uwaga, L3.MLP, L3, emb, kilka po przecinku; domyślnie wszystko")
    x.add_argument("--wszystkie", action="store_true", help="mierz po każdym słowie, a nie tylko po ostatnim")
    x.add_argument("--odpowiedz", help="które słowo śledzić po ostatnim słowie zdania")
    x.add_argument("--rozmowa", action="store_true", help="zapisz zdania jako pytania w rozmowie")
    x.add_argument("--prog", type=float, help=f"od jakiej części wielkości stanu różnica jest znacząca, domyślnie {compare.LIMIT}, a przy --powtorz jak w zapisie")
    x.add_argument("--zamien", action="store_true", help="zamień strony A i B")
    x.add_argument("--bez-przyczyn", action="store_true", help="tylko miejsca różnic, bez sprawdzania części")
    x.add_argument("--ile", type=int, default=15, help="ile wierszy wypisać")
    x.add_argument("--zapisz", metavar="PLIK", help="zapisz pełny wynik w JSON")
    x.add_argument("--powtorz", metavar="PLIK", help="powtórz zapisane porównanie")
    x = sub.add_parser("drogi", help="którędy zmiana głowic jednej warstwy dociera do głowicy dalszej warstwy")
    x.add_argument("zdania", nargs="*", metavar="zdanie")
    x.add_argument("--plik", help="plik tekstowy, jedno zdanie w wierszu")
    x.add_argument("--zrodla", action="append", required=True, metavar="GŁOWICE", help="głowice jednej warstwy, np. L15.H6,L15.H7")
    x.add_argument("--czytajaca", required=True, metavar="GŁOWICA", help="głowica dalszej warstwy, np. L17.H0")
    x.add_argument("--wylaczanie", choices=list(paths.METHODS), default="zero", help="co wstawić zamiast wyniku źródeł, domyślnie zero")
    x.add_argument("--srednia-plik", metavar="PLIK", help="inne zdania, z których pochodzi średnia, jedno w wierszu")
    x.add_argument("--dawca", action="append", default=[], metavar="ZDANIE", help="zdanie, z którego pochodzi wynik źródeł, po jednym na każde zdanie")
    x.add_argument("--dawca-plik", metavar="PLIK", help="to samo z pliku")
    x.add_argument("--stala-plik", metavar="PLIK", help='JSON z wektorem dla każdego źródła: {"L15.H6": [...]}')
    x.add_argument("--grupa", action="append", default=[], metavar="NAZWA=CZĘŚCI", help="np. mlp=L15.MLP+L16.MLP; grupy razem muszą objąć wszystko")
    x.add_argument("--kanal", action="append", default=[], metavar="GŁOWICE", help="głowice warstwy pośredniej osobno przez V oraz przez Q i K, np. L16.H3+L16.H5 albo cała grupa L16.V1")
    x.add_argument("--rodzina", action="append", default=[], metavar="NAZWA", help="rodzina tekstu do zapisu, po jednej na każde zdanie")
    x.add_argument("--rodzina-plik", metavar="PLIK", help="to samo z pliku")
    x.add_argument("--rozmowa", action="store_true", help="zapisz zdania jako pytania w rozmowie")
    x.add_argument("--ile", type=at_least_one, default=5, help="ile tekstów wypisać")
    x.add_argument("--zapisz", metavar="PLIK", help="zapisz pełny wynik w JSON")
    x = sub.add_parser("wagi", help="jedna część sieci bez żadnego tekstu")
    x.add_argument("czesc")
    x = sub.add_parser("kod", help="część jako program AIM", parents=[])
    x.add_argument("czesc")
    x.add_argument("zdanie")
    x.add_argument("--rozmowa", action="store_true")
    x.add_argument("--szkic", action="store_true", help="najbliższa czytelna reguła zamiast wag")
    x.add_argument("--regula", choices=list(runner.rules.RULES))
    x.add_argument("--zapisz", help="katalog na plik .aim i wagi")
    argv = [x for x in sys.argv[1:] if x != "--json"]  # Ta opcja działa w każdym miejscu polecenia.
    a = p.parse_args(argv)
    a.json = len(argv) < len(sys.argv) - 1
    try:
        s = open_session(a)
        if a.polecenie in (None, "strona"):
            port = getattr(a, "port", PORT)
            try:
                server = make_server(s, port)
            except OSError:
                server = make_server(s, 0)  # Zajęty port. Weź dowolny wolny.
            url = f"http://127.0.0.1:{server.server_address[1]}/"
            print(f"Debugger działa: {url}\nZakończ: Ctrl+C", flush=True)
            if not getattr(a, "bez_przegladarki", False):
                webbrowser.open(url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            return
        data, shown = globals()[a.polecenie](s, a)
        print(json.dumps(data, ensure_ascii=False, indent=1) if a.json else shown)
    except KeyboardInterrupt:
        sys.exit("Przerwano.")
    except (ValueError, OSError) as err:
        sys.exit(f"Błąd: {err}")
    except ImportError as err:
        sys.exit(f"Brakuje biblioteki {err.name}. Zainstaluj zależności: pip install -r research/debugger/requirements.txt")


if __name__ == "__main__":
    main()
