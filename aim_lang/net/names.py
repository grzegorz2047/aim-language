"""Nazwy i opisy funkcji z osobnego pliku. Zmieniają tylko kod AIM, nigdy obliczenia."""

from dataclasses import replace
from itertools import count
import json
import re
import textwrap

from .syntax import is_identifier


MAX_NAMES_BYTES = 1 << 20
MAX_NAME = 80
MAX_DESCRIPTION = 2000


def _object(pairs):
    # Zwykły odczyt JSON po cichu zostawia ostatni z powtórzonych kluczy.
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Powtórzone pole w pliku nazw.")
    return result


def read_names(raw):
    """Zwróć nazwę i opis dla każdej sygnatury. Każda niejasność odrzuca cały plik."""
    try:
        # Liczbą jest tu tylko version, a Python odmawia odczytu bardzo długich liczb po angielsku.
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_object, parse_int=lambda s: int(s[:9]))
    except UnicodeDecodeError as exc:
        raise ValueError("Zapisz plik nazw w kodowaniu UTF-8.") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Plik nazw nie jest poprawnym JSON. Sprawdź wiersz {exc.lineno}, znak {exc.colno}, "
                         "na przykład przecinki i cudzysłowy.") from exc
    except RecursionError as exc:
        raise ValueError("Plik nazw nie jest poprawnym JSON. Ma zbyt wiele poziomów.") from exc
    if (not isinstance(data, dict) or data.keys() != {"version", "functions"}
            or type(data["version"]) is not int or data["version"] != 1
            or not isinstance(data["functions"], list) or not data["functions"]):
        raise ValueError('Plik nazw wymaga pól "version": 1 i niepustej listy "functions".')
    entries = {}
    for i, item in enumerate(data["functions"], 1):
        if (not isinstance(item, dict) or not {"signature", "name"} <= item.keys()
                or item.keys() - {"signature", "name", "description"}
                or not all(isinstance(value, str) for value in item.values())):
            raise ValueError(f"Wpis {i} w pliku nazw wymaga pól signature i name. "
                             "Może mieć też description. Wszystkie są tekstem.")
        signature, name, description = item["signature"], item["name"], item.get("description", "")
        # Twarda spacja jest niewidoczna i częsta w tekście wklejonym z edytora lub czatu.
        description = re.sub("[\t\u00a0\u202f]", " ", description).strip()
        if not re.fullmatch("[0-9a-f]{64}", signature):
            raise ValueError(f"Wpis {i} w pliku nazw: skopiuj całą sygnaturę z raportu konwersji.")
        if signature in entries:
            raise ValueError(f"Wpis {i} w pliku nazw powtarza sygnaturę.")
        if len(name) > MAX_NAME or not is_identifier(name):
            raise ValueError(f"Wpis {i} w pliku nazw: {name[:MAX_NAME]!r} nie może być nazwą funkcji. "
                             f"Użyj liter bez polskich znaków, cyfr i _, najwyżej {MAX_NAME} znaków, "
                             "bez cyfry na początku i bez słów języka AIM.")
        if len(description) > MAX_DESCRIPTION:
            raise ValueError(f"Wpis {i} w pliku nazw: opis ma ponad {MAX_DESCRIPTION} znaków.")
        # Znak nowego wiersza zakończyłby komentarz i reszta opisu stałaby się kodem.
        bad = next((c for c in description if not c.isprintable()), None)
        if bad:
            raise ValueError(f"Wpis {i} w pliku nazw: opis zawiera niedozwolony znak U+{ord(bad):04X} "
                             f"na pozycji {description.index(bad) + 1}. Zapisz opis w jednym wierszu, bez tego znaku.")
        entries[signature] = name, description
    return entries


def rename_functions(net, report, entries, taken):
    """Nadaj nazwy funkcjom o znanych sygnaturach. Zwraca też sygnatury bez funkcji w tym modelu."""
    chosen = {fn["name"]: entries[fn["signature"]][0] for fn in report if fn["signature"] in entries}
    if not chosen:
        raise ValueError("Żadna sygnatura z pliku nazw nie pasuje do funkcji znalezionych w tym modelu.")
    # Nazwa taka sama jak wartość byłaby poprawna, ale myląca przy czytaniu.
    taken = taken.union(*({p.name for p in fn.inputs} | {s.output for s in fn.steps} for fn in net.functions))
    seen = set()
    for old, name in chosen.items():
        # Nazwa nadana przez AIM jest dozwolona, więc szablon bez zmian zawsze przechodzi.
        if name in taken and name != old:
            raise ValueError(f"Nazwa funkcji {name!r} jest już zajęta w tym programie. Wybierz inną w pliku nazw.")
        if name in seen:
            raise ValueError(f"Plik nazw daje dwóm funkcjom tego modelu nazwę {name!r}. Zmień jeden z wpisów.")
        seen.add(name)
    # Nazwa z pliku ma pierwszeństwo. Funkcja spoza pliku dostaje wtedy kolejny wolny numer.
    names = {fn.name: chosen.get(fn.name, fn.name) for fn in net.functions}
    for old in names:
        if old not in chosen and old in seen:
            stem = re.sub("_[0-9]+$", "", old)
            names[old] = next(name for i in count(2) if (name := f"{stem}_{i}") not in seen | taken | names.keys())
            seen.add(names[old])
    described = []
    for fn in report:
        extra = {}
        if fn["name"] in chosen:
            extra = {"generated_name": fn["name"], "description": entries[fn["signature"]][1]}
        described.append({**fn, "name": names[fn["name"]], **extra})
    functions = tuple(replace(fn, name=names[fn.name]) for fn in net.functions)
    steps = tuple(replace(s, op=names.get(s.op, s.op)) for s in net.steps)
    found = {fn["signature"] for fn in report}
    return replace(net, functions=functions, steps=steps), described, [s for s in entries if s not in found]


def add_descriptions(text, report):
    """Dopisz opisy jako komentarze nad definicjami. AIM nie ocenia ich prawdziwości."""
    for fn in report:
        if fn.get("description"):
            comment = "\n".join(textwrap.wrap("Opis (AIM go nie sprawdza): " + fn["description"], 100,
                                              initial_indent="# ", subsequent_indent="# "))
            head = f"\nfn {fn['name']}("
            text = text.replace(head, f"\n{comment}{head}", 1)
    return text


def names_template(report, entries=None):
    """Plik do uzupełnienia. Podany bez zmian daje ten sam program.

    Wpisy z poprzedniego pliku, których ten model nie używa, zostają na końcu.
    """
    if not report:
        raise ValueError("Nie znaleziono powtarzających się obliczeń, więc nie ma funkcji do nazwania. "
                         "Uruchom konwersję bez --names-template.")
    functions = [{"signature": fn["signature"], "name": fn["name"],
                  "description": fn.get("description", "")} for fn in report]
    known = {fn["signature"] for fn in report}
    functions += [{"signature": signature, "name": name, "description": description}
                  for signature, (name, description) in (entries or {}).items() if signature not in known]
    text = json.dumps({"version": 1, "functions": functions}, ensure_ascii=False, indent=2) + "\n"
    if len(text.encode()) > MAX_NAMES_BYTES:
        # Duży wspólny plik zapisz zwięźle, żeby dało się go podać w --names.
        functions = [{key: value for key, value in fn.items() if value} for fn in functions]
        text = json.dumps({"version": 1, "functions": functions}, ensure_ascii=False, separators=(",", ":")) + "\n"
    if len(text.encode()) > MAX_NAMES_BYTES:
        raise ValueError("Nowy plik nazw przekroczyłby 1 MiB. Podziel wpisy na osobne pliki dla różnych modeli.")
    return text
