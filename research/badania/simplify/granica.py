"""Ile dodawań musi kosztować typowa macierz? Granica z liczenia programów. Użycie: granica.py PROGRAM.aim …

Program z t dodawaniami to t kroków ±2^i·u ± 2^j·v. Różnych programów jest skończenie wiele. Jeśli jest ich
dużo mniej niż przetasowań wag, to prawie żadne przetasowanie nie da się policzyć t dodawaniami.
Przesunięcia w lewo i mnożenia przez potęgi dwójki są tu darmowe, więc prawdziwa granica może być tylko wyższa.
Granica dotyczy dokładnie tych sum. Inna sieć o tych samych odpowiedziach mogłaby być tańsza.
Wzór i liczby sprawdził niezależnie Codex (#2452). Gdyby wolno było też dzielić bez reszty przez potęgi dwójki,
granica dla 3 bitów spadłaby z 208 do 190.
"""
import re
import sys
from collections import Counter
from math import lgamma, log, log2
from pathlib import Path

import simplify as s

PRZES = 31      # największe przesunięcie, jakie mieści się w liczbach AIM
ZAPAS = 21      # bitów na warstwę: łącznie najwyżej jedno przetasowanie na milion może być tańsze


def ln_programow(t, m, n):
    """Górne ograniczenie ln liczby zestawów n sum z m liczb, które da się policzyć co najwyżej t dodawaniami.

    Krok: dwa argumenty z m + t liczb, przesunięcie każdego 0…31 i znak każdego. Kroki numerujemy dowolnie,
    a w najkrótszym programie każdy krok jest potrzebny do któregoś wyniku. Zmiana numeracji zmienia więc zapis
    i każdy zestaw liczymy co najmniej t! razy. Wynik: dowolna liczba, przesunięcie i znak.
    Krótsze programy też są tu policzone: można je dopełnić, a składniki sumy po t rosną szybciej niż dwukrotnie.
    """
    if t == 0:
        return n * log(m * 2 * (PRZES + 1) + 1)
    return t * log((m + t) ** 2 * (2 * (PRZES + 1)) ** 2) - lgamma(t + 1) + n * log((m + t) * 2 * (PRZES + 1) + 1)


def ln_przetasowan(wagi):
    return lgamma(len(wagi) + 1) - sum(lgamma(k + 1) for k in Counter(wagi).values())


def granica(W):
    """Najmniejsze t, przy którym liczenie nie wyklucza już typowego przetasowania macierzy W."""
    cel, t = ln_przetasowan([v for w in W for v in w]) - ZAPAS * log(2), 0
    while ln_programow(t, len(W[0]), len(W)) < cel:
        t += 1
    return t, cel / log(2) + ZAPAS


if __name__ == "__main__":
    for plik in sys.argv[1:]:
        tekst = Path(plik).read_text(encoding="utf-8")
        sumy = [c for c in s.czytaj(tekst) if isinstance(c, s.Suma)]
        razem, opis, proste = 0, [], 0
        for wejscie in (True, False):
            grupa = [x for x in sumy if next(iter(x.wagi)).startswith("x.p[") == wejscie]
            nazwy = sorted({n for x in grupa for n in x.wagi})
            t, bity = granica([[x.wagi.get(n, 0) for n in nazwy] for x in grupa])
            razem += t
            proste += sum(len(x.wagi) - 1 for x in grupa)
            opis.append(f"{len(grupa)}×{len(nazwy)}: {bity:.0f} bitów, co najmniej {t}")
        nowy = s.upraszczaj(tekst, True)[0]
        # stałe progów nie należą do macierzy
        dod = s.policz(nowy)[2] - sum(x.stala != 0 for x in sumy)
        print(f"{Path(plik).name}: {'; '.join(opis)} | razem co najmniej {razem}, simplify {dod}, zwykłe sumy {proste}")
