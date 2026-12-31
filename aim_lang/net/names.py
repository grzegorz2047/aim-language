"""Nazwy i opisy funkcji z osobnego pliku. Zmieniają tylko kod AIM, nigdy obliczenia."""

from dataclasses import replace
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
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_object)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("Plik nazw nie jest poprawnym JSON w UTF-8.") from exc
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
        if not re.fullmatch("[0-9a-f]{64}", signature):
            raise ValueError(f"Wpis {i} w pliku nazw: skopiuj całą sygnaturę z raportu konwersji.")
        if signature in entries:
            raise ValueError(f"Wpis {i} w pliku nazw powtarza sygnaturę.")
        if len(name) > MAX_NAME or not is_identifier(name):
            raise ValueError(f"Wpis {i} w pliku nazw: {name[:MAX_NAME]!r} nie może być nazwą funkcji. "
                             f"Użyj liter a-z, cyfr i znaku _, najwyżej {MAX_NAME} znaków, "
                             "bez cyfry na początku i bez słów języka AIM.")
        # Znak nowego wiersza zakończyłby komentarz i reszta opisu stałaby się kodem.
        if len(description) > MAX_DESCRIPTION or not description.isprintable():
            raise ValueError(f"Wpis {i} w pliku nazw: opis musi mieścić się w jednym wierszu, "
                             f"najwyżej {MAX_DESCRIPTION} znaków.")
        entries[signature] = name, description.strip()
    return entries


def rename_functions(net, report, entries, taken):
    """Nadaj nazwy funkcjom o znanych sygnaturach. Zwraca też sygnatury bez funkcji w tym modelu."""
    names = {fn["name"]: entries[fn["signature"]][0] for fn in report if fn["signature"] in entries}
    if not names:
        raise ValueError("Żadna sygnatura z pliku nazw nie pasuje do funkcji znalezionych w tym modelu.")
    # Nazwa taka sama jak wartość byłaby poprawna, ale myląca przy czytaniu.
    taken = taken.union(*({p.name for p in fn.inputs} | {s.output for s in fn.steps} for fn in net.functions))
    seen = set()
    for fn in net.functions:
        name = names.get(fn.name, fn.name)
        if fn.name in names and name in taken:
            raise ValueError(f"Nazwa funkcji {name!r} jest już zajęta w tym programie. Wybierz inną.")
        if name in seen:
            raise ValueError(f"Dwie funkcje w tym programie miałyby nazwę {name!r}.")
        seen.add(name)
    described = []
    for fn in report:
        if fn["name"] in names:
            name, description = entries[fn["signature"]]
            fn = {**fn, "name": name, "generated_name": fn["name"], "description": description}
        described.append(fn)
    functions = tuple(replace(fn, name=names.get(fn.name, fn.name)) for fn in net.functions)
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


def names_template(report):
    """Plik do uzupełnienia. Podany bez zmian daje ten sam program."""
    if not report:
        raise ValueError("Nie znaleziono powtarzających się obliczeń, więc nie ma funkcji do nazwania. "
                         "Uruchom konwersję bez --names-template.")
    functions = [{"signature": fn["signature"], "name": fn["name"],
                  "description": fn.get("description", "")} for fn in report]
    return json.dumps({"version": 1, "functions": functions}, ensure_ascii=False, indent=2) + "\n"
