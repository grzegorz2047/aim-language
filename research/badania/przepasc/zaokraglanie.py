"""Sposoby zaokrąglania wag z PLAN.md, etap 0. Każda grupa kolejnych wag jednego wiersza ma jedną skalę."""
from collections import namedtuple

import numpy as np

SIATKA = tuple(range(100, 29, -5))  # mnożniki skali w setnych: 1,00; 0,95; …; 0,30

# siatki: najniższy kod znaczy 1,5 raza więcej, gdy najmłodszy bit skali jest równy 1
Sposob = namedtuple("Sposob", "lo hi znak dobieraj grupa f16 siatki")
WARIANTY = {
    "i3-zwykle": Sposob(-3, 3, False, False, 32, False, False),
    "i3-dobrane": Sposob(-3, 3, False, True, 32, False, False),
    "i3-pelne": Sposob(-4, 3, True, True, 32, False, False),
    "i3-drobne": Sposob(-4, 3, True, True, 16, True, False),
    "i3-proste": Sposob(-4, 3, True, False, 16, True, False),
    "i3-siatki": Sposob(-4, 3, True, True, 16, True, True),
    "i4-zwykle": Sposob(-7, 7, False, False, 32, False, False),
    "i4-dobrane": Sposob(-7, 7, False, True, 32, False, False),
    "i4-pelne": Sposob(-8, 7, True, True, 32, False, False),
    "i4-drobne": Sposob(-8, 7, True, True, 16, True, False),
    "i4-proste": Sposob(-8, 7, True, False, 16, True, False),
    "i4-siatki": Sposob(-8, 7, True, True, 16, True, True),
    "poziomy-9": Sposob(-4, 4, False, False, 32, False, False),
    "poziomy-11": Sposob(-5, 5, False, False, 32, False, False),
    "poziomy-13": Sposob(-6, 6, False, False, 32, False, False),
    "rywal-192": Sposob(-8, 7, True, True, 192, True, False),
    "rywal-64": Sposob(-8, 7, True, True, 64, True, False),
}
SPOSOBY = ("zwykle", "dobrane", "pelne", "drobne", "proste", "siatki")  # kolejność rozstrzyga remisy
RYWALE = ("rywal-192", "rywal-64")  # całe INT4 z rzadszymi skalami


def bit_skali(s, bit):
    """Ustaw najmłodszy bit zapisu float16. Skala 0 zostaje zerem."""
    s = s.astype(np.float16)
    b = ((s.view(np.uint16) & 0xFFFE) | bit).astype(np.uint16).view(np.float16)
    return np.where(s == 0, np.float16(0), b)


def poziomy(kody, skale, sposob):
    """Wartości kodów przed pomnożeniem przez skalę."""
    k = kody.astype(np.float32)
    if not sposob.siatki:
        return k
    druga = (skale.astype(np.float16).view(np.uint16) & 1) == 1
    return np.where(druga & (k == sposob.lo), np.float32(1.5 * sposob.lo), k)


def koduj(w, nazwa):
    """Kody int8 [wiersz, grupa, waga] i skale float32 [wiersz, grupa, 1]."""
    z = WARIANTY[nazwa]
    w = np.asarray(w, np.float32)
    x = w.reshape(len(w), -1, z.grupa)
    if not np.isfinite(x).all():
        raise ValueError("waga nie jest liczbą skończoną")
    if z.znak:
        pelna = np.take_along_axis(x, np.abs(x).argmax(-1)[..., None], -1) / np.float32(z.lo)
    else:
        pelna = np.abs(x).max(-1, keepdims=True) / np.float32(z.hi)
    kody = skale = blad = None
    for m in SIATKA if z.dobieraj else SIATKA[:1]:
        for druga in range(1 + z.siatki):
            s = pelna * np.float32(m / 100)
            if z.siatki:
                s = bit_skali(s, druga).astype(np.float32)
            elif z.f16:
                s = s.astype(np.float16).astype(np.float32)
            iloraz = x / np.where(s != 0, s, np.float32(1))
            k = np.clip(np.rint(iloraz), z.lo + druga, z.hi)
            if druga:  # najniższy poziom to 1,5·lo; granica leży w połowie drogi do następnego
                k = np.where(iloraz < (1.5 * z.lo + z.lo + 1) / 2, np.float32(z.lo), k)
            b = ((x - poziomy(k, s, z) * s).astype(np.float64) ** 2).sum(-1, keepdims=True)
            if blad is None:
                kody, skale, blad = k, s, b
            else:  # przy remisie zostaje wcześniejszy: większy mnożnik, zwykła siatka
                lepiej = b < blad
                kody, skale, blad = np.where(lepiej, k, kody), np.where(lepiej, s, skale), np.where(lepiej, b, blad)
    return kody.astype(np.int8), skale


def scisnij(w, nazwa):
    kody, skale = koduj(w, nazwa)
    return (poziomy(kody, skale, WARIANTY[nazwa]) * skale).reshape(np.shape(w))


def bajty(wag, nazwa):
    """Rozmiar wyliczony, bez nagłówków: kody po 3 albo 4 bity i skale."""
    z = WARIANTY[nazwa]
    bity = 3 if z.hi - z.lo < 8 else 4
    if wag % z.grupa or wag * bity % 8:
        raise ValueError("liczba wag nie dzieli się na pełne grupy")
    return wag * bity // 8 + wag // z.grupa * (2 if z.f16 else 4)


def doplata(nazwa):
    """Udział w całej dopłacie za zwykłe INT4 względem zwykłego INT3."""
    n = 4608  # wspólna wielokrotność wszystkich grup
    a, b = bajty(n, "i3-zwykle"), bajty(n, "i4-zwykle")
    return (bajty(n, nazwa) - a) / (b - a)
