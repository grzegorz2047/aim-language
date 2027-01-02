"""Podpowiedzi dla jednego tekstu: reguła P oraz kontrole K1 i K2. Numer wiersza r oznacza przewidywane miejsce t = r + 1."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

WSTECZ = 4
OKNA = (64, 256, 1024)
POSPOLITE = np.array(json.loads(Path(__file__).with_name("pospolite.json").read_text("utf8"))["numery"])


def dlugosci(y):
    """[n, n]: ile tokenów z rzędu, kończąc na i, zgadza się z tymi tuż przed miejscem k."""
    n = len(y)
    przed = np.concatenate([[-1], y[:-1]])
    zgodne = (y[:, None] == przed[None]) & np.tri(n, dtype=bool)
    ciag, ile = zgodne, zgodne.astype(np.int8)
    for a in range(1, WSTECZ):
        obok = np.zeros_like(zgodne)
        obok[a:, a:] = zgodne[:-a, :-a]
        ciag = ciag & obok
        ile += ciag
    return ile


def miejsca(y):
    """Długość najlepszej zgodności [n] i wybrane miejsca [n, n] dla każdego przewidywanego miejsca."""
    n = len(y)
    dl, m = np.zeros(n, int), np.zeros((n, n), bool)
    z = dlugosci(y[:-1])
    dl[1:] = z.max(1, initial=0)
    m[1:, :-1] = (z == dl[1:, None]) & (z > 0)
    return dl, m


def losowe(m, dokument):
    """K2: tyle samo miejsc co P, ze zwracaniem, z wcześniejszego tekstu poza miejscami P. Zależy tylko od dokumentu i miejsca."""
    ile = np.zeros(m.shape, int)
    for r in np.flatnonzero(m.any(1)):
        pula = np.flatnonzero(~m[r, :r])
        for i in range(int(m[r].sum()) if len(pula) else 0):
            skrot = sha256(f"23,{dokument},{r + 1},{i}".encode()).digest()
            ile[r, pula[int.from_bytes(skrot, "big") % len(pula)]] += 1
    return ile


def podpowiedzi(y, dokument):
    """Tokeny tekstu bez powtórzeń (rosnąco), głosy każdego wariantu [n, liczba tokenów] i długość zgodności."""
    y = np.asarray(y)
    n = len(y)
    u, nr = np.unique(y, return_inverse=True)
    slowa = np.zeros((n, len(u)), np.float32)
    slowa[np.arange(n), nr] = 1
    dl, m = miejsca(y)
    wczesniej = np.tri(n, k=-1, dtype=bool)
    zrodla = {"P": m, "K2": losowe(m, dokument), **{f"K1-{w}": wczesniej & ~np.tri(n, k=-w - 1, dtype=bool) for w in OKNA}}
    return u, {k: (v.astype(np.float32) @ slowa).astype(np.int64) for k, v in zrodla.items()}, dl


def widziane(y, u):
    """[n, liczba tokenów]: czy token wystąpił przed przewidywanym miejscem."""
    pierwsze = np.array([np.flatnonzero(np.asarray(y) == t)[0] for t in u])
    return np.arange(len(y))[:, None] > pierwsze[None]
