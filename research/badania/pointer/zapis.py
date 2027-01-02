"""Jeden przebieg modelu po każdym tekście i zapis liczb, z których tabela.py policzy wszystko inne.

python zapis.py wagi MODEL.onnx WAGI
python zapis.py robocze TEKSTY.jsonl WAGI TOKENIZER.json KATALOG
python zapis.py koncowe TEKSTY.jsonl WAGI TOKENIZER.json KATALOG TABELA.json CZESTOSC.npy

Wiersz TEKSTY.jsonl: {"id", "zrodlo", "rola", "tekst"}. Rola "czestosc" służy tylko do liczenia tokenów, "lambda" do doboru,
"koniec" do końcowego sprawdzianu. Przerwany przebieg można uruchomić ponownie tym samym poleceniem.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

import model as M
import regula
import tabela

N = 1024
KAWALEK = 128
SLOWNIK = 49152


def zapisz(plik, **x):
    """Zapis przez plik tymczasowy, żeby przerwanie nie zostawiło połowy."""
    tmp = Path(f"{plik}.tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **x)
    os.replace(tmp, plik)


def softmax(s):
    s = np.exp(s - s.max(-1, keepdims=True))
    return s / s.sum(-1, keepdims=True)


def kawalki(model, x):
    """Logity po 128 miejsc, w f64."""
    for a in range(0, len(x), KAWALEK):
        yield slice(a, a + KAWALEK), M.logits(model, x[a:a + KAWALEK]).astype(np.float64)


def stan(model, y):
    """Wynik ostatniej warstwy dla znaku początku i wszystkich tokenów tekstu oprócz ostatniego."""
    return M.run(model, model.W, np.concatenate([[0], y[:-1]])[None])[0]


def przy_temperaturach(model, x, y):
    """[miejsca, T]: prawdopodobieństwo właściwego tokenu."""
    out = np.empty((len(y), len(tabela.T_LISTA)))
    for gdzie, s in kawalki(model, x):
        cel = y[gdzie]
        for i, t in enumerate(tabela.T_LISTA):
            out[gdzie, i] = softmax(s / t)[np.arange(len(cel)), cel]
    return out


def liczby(model, x, y, t, mi, czestosc):
    """Wszystko, czego potrzeba do mieszania: właściwy token, zwycięzcy i tokeny, które już padły w tekście."""
    u = np.unique(y)
    seen = regula.widziane(y, u)
    n = len(y)
    d = {"u": u, "p_m1": np.zeros((n, len(u))), **{k: np.empty(n) for k in ("m0", "m1", "p_lider0", "p_lider1")},
         **{k: np.empty(n, np.int64) for k in ("lider0", "lider1")}}
    for gdzie, s in kawalki(model, x):
        cel, nr = y[gdzie], np.arange(len(s))
        for k, p in (("0", softmax(s)), ("1", (1 - mi) * softmax(s / t) + mi * czestosc)):
            top = p.argmax(-1)
            d["m" + k][gdzie], d["lider" + k][gdzie], d["p_lider" + k][gdzie] = p[nr, cel], top, p[nr, top]
        d["p_m1"][gdzie] = np.where(seen[gdzie], p[:, u], 0)
    return d


def wygladz(liczba):
    return (liczba + 1) / (liczba.sum() + len(liczba))


def wczytaj_teksty(plik, role):
    wiersze = [json.loads(w) for w in Path(plik).read_text("utf8").split("\n") if w.strip()]
    for r in wiersze:
        r["id"], r["tekst"] = str(r["id"]), r["tekst"].replace("\r\n", "\n")
    if {r["rola"] for r in wiersze} != set(role):
        raise ValueError(f"oczekiwane role {sorted(role)}")
    if len({r["id"] for r in wiersze}) != len(wiersze) or len({r["tekst"] for r in wiersze}) != len(wiersze):
        raise ValueError("powtórzony numer albo tekst")
    if "koniec" not in role and any(r["id"].endswith(".adoc") for r in wiersze):
        raise ValueError("teksty końcowe nie mogą służyć do doboru")
    return wiersze


def tokeny(tok, tekst, n=N):
    y = np.array(tok.encode(tekst, add_special_tokens=False).ids, np.int64)
    if (y == 0).any():
        raise ValueError("tekst zawiera znak początku")
    if n and len(y) < n:
        raise ValueError(f"za krótki tekst: {len(y)} tokenów")
    return y[:n]


def skrot_wag(folder):
    h = sha256()
    for p in sorted(Path(folder).glob("*.npy")):
        h.update(p.name.encode())
        with open(p, "rb") as f:
            while b := f.read(1 << 24):
                h.update(b)
    return h.hexdigest()


def ustal(katalog, ust):
    """Wznowienie jest możliwe tylko z tymi samymi ustawieniami."""
    p = Path(katalog) / "ustawienia.json"
    Path(katalog).mkdir(parents=True, exist_ok=True)
    if p.exists():
        if json.loads(p.read_text("utf8")) != ust:
            raise ValueError("katalog zawiera przebieg z innymi ustawieniami")
        return
    if any(p.parent.glob("stan-*.npz")) or any(p.parent.glob("dok-*.npz")):
        raise ValueError("katalog zawiera zapisy bez ustawień")
    tabela.pisz(p, ust)


def robocze(wiersze, model, tok, katalog, opis, slownik=SLOWNIK, n=N):
    katalog = Path(katalog)
    dobor = [r for r in wiersze if r["rola"] == "lambda"]
    liczba = np.zeros(slownik, np.int64)
    for r in wiersze:
        if r["rola"] == "czestosc":
            np.add.at(liczba, tokeny(tok, r["tekst"], None), 1)
    f = wygladz(liczba)
    ys = [tokeny(tok, r["tekst"], n) for r in dobor]
    ustal(katalog / "krok1", opis | {"dokumenty": len(dobor)})
    np.save(katalog / "czestosc.npy", liczba)
    p = []
    for i, y in enumerate(ys):
        plik = katalog / "krok1" / f"stan-{i:04}.npz"
        if not plik.exists():
            x = stan(model, y)
            zapisz(plik, y=y, x=x, p=przy_temperaturach(model, x, y))
            print(f"krok 1: {i + 1}/{len(ys)}", flush=True)
        with np.load(plik) as z:
            p.append(z["p"])
    t, mi, blad = tabela.wybierz_m1(p, [f[y] for y in ys], [r["zrodlo"] for r in dobor])
    ustal(katalog, opis | {"dokumenty": len(dobor), "M1": {"T": t, "mi": mi, "błąd": blad}, "czestosc": tabela.skrot(katalog / "czestosc.npy")})
    for i, (r, y) in enumerate(zip(dobor, ys)):
        plik = katalog / f"dok-{i:04}.npz"
        if not plik.exists():
            with np.load(katalog / "krok1" / f"stan-{i:04}.npz") as z:
                x = z["x"]
            zapisz(plik, id=r["id"], zrodlo=r["zrodlo"], y=y, **liczby(model, x, y, t, mi, f))
    return t, mi


def koncowe(wiersze, model, tok, katalog, opis, tab, liczba, n=N):
    if tab["stop"]:
        raise ValueError("próba robocza zakończyła się regułą zatrzymania")
    f, t, mi = wygladz(liczba), tab["M1"]["T"], tab["M1"]["mi"]
    ys = [tokeny(tok, r["tekst"], n) for r in wiersze]
    ustal(katalog, opis | {"dokumenty": len(wiersze)})
    for i, (r, y) in enumerate(zip(wiersze, ys)):
        plik = Path(katalog) / f"dok-{i:04}.npz"
        if not plik.exists():
            zapisz(plik, id=r["id"], zrodlo=r["zrodlo"], y=y, **liczby(model, stan(model, y), y, t, mi, f))
            print(f"{i + 1}/{len(ys)}", flush=True)


def main(co, *a):
    if co == "wagi":
        if os.path.getsize(a[0]) != M.ONNX_SIZE:
            sys.exit("To nie jest oczekiwany plik modelu.")
        M.export(*a)
        print(skrot_wag(a[1]))
        return
    if co not in ("robocze", "koncowe"):
        sys.exit(__doc__)
    from tokenizers import Tokenizer
    teksty, wagi, tokenizer, katalog = a[:4]
    wiersze = wczytaj_teksty(teksty, {"czestosc", "lambda"} if co == "robocze" else {"koniec"})
    opis = {"teksty": tabela.skrot(teksty), "wagi": skrot_wag(wagi), "tokenizer": tabela.skrot(tokenizer), "miejsc": N, "znak początku": 0,
            "numpy": np.__version__, "kod": tabela.kod()}
    tok = Tokenizer.from_file(tokenizer)
    if co == "robocze":
        print(robocze(wiersze, M.Model(wagi), tok, katalog, opis, SLOWNIK, N))
    else:
        tab = json.loads(Path(a[4]).read_text("utf8"))
        tabela.sprawdz_kod(tab["kod"])
        if (tab["wagi"], tab["tokenizer"], tab["czestosc"]) != (opis["wagi"], opis["tokenizer"], tabela.skrot(a[5])):
            sys.exit("Inny model, tokenizer albo częstości niż przy doborze tabeli.")
        koncowe(wiersze, M.Model(wagi), tok, katalog, opis | {"tabela": tabela.skrot(a[4])}, tab, np.load(a[5]), N)


if __name__ == "__main__":
    main(*sys.argv[1:])
