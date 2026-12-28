"""Wspólne reguły dokładności dla deklaracji record i dla danych z modelu."""

import re


SCALES = (1, 10, 100, 1000, 10000, 100000, 1000000)


def _scale(value):
    if type(value) is not int or value not in SCALES:
        raise ValueError("Skala wymaga potęgi 10 od 1 do 1000000.")


def parse_decimal(text: str, scale: int) -> int:
    """Przelicz zapis dziesiętny bez float, zaokrąglania i kontekstu Decimal."""
    _scale(scale)
    if (not isinstance(text, str) or len(text) > 64
            or not re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?", text)):
        raise ValueError('Podaj liczbę jako tekst, np. "2.50", do 64 znaków, bez wykładnika.')
    whole, _, fraction = text.removeprefix("-").partition(".")
    scaled, rest = divmod(int(whole + fraction) * scale, 10**len(fraction))
    if rest:
        raise ValueError(f"Wartości {text} nie można dokładnie zapisać przy skali {scale}.")
    return -scaled if text.startswith("-") else scaled


def validate_measure(name: str, measure: dict, low: int, high: int) -> None:
    """Sprawdź zakres w jednostkach surowych oraz kompletny opis przeliczeń."""
    bounds = {"low", "high"}
    full = bounds | {"scale", "unit", "units"}
    if not isinstance(measure, dict) or set(measure) not in (bounds, full):
        raise ValueError(f"Niepoprawny opis zakresu lub miary pola {name}.")
    first, last = measure["low"], measure["high"]
    if (type(first) is not int or type(last) is not int or not low <= first <= last <= high):
        raise ValueError(f"Pole {name} wymaga uporządkowanych granic w zakresie {low}…{high} "
                         "po przeliczeniu na wartości surowe.")
    if "unit" not in measure:
        return
    scale, main, units = measure["scale"], measure["unit"], measure["units"]
    _scale(scale)
    if (not isinstance(main, str) or not isinstance(units, dict)
            or not 1 <= len(units) <= 32 or units.get(main) != scale):
        raise ValueError(f"Pole {name} wymaga jednostki głównej ze zgodną skalą i do 31 dodatkowych.")
    for symbol, factor in units.items():
        if not isinstance(symbol, str) or not re.fullmatch(r"[\w%°./-]{1,32}", symbol):
            raise ValueError(f"Niepoprawna jednostka pola {name}. Użyj do 32 znaków, np. km/h.")
        _scale(factor)
