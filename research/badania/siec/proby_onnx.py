"""Powtarzalne porównanie gotowego kodu z plikiem ONNX, z którego powstał.

    python proby_onnx.py MODEL.onnx KATALOG/NAZWA.aim [--ziarno 1] [--dane PLIK.npy] [--tekst] [--raport PLIK.json]

1. Sprawdza, czy to te same pliki, co przy zamianie (sumy SHA-256, także wag leżących obok pliku ONNX).
2. Porównuje kod z oryginałem liczonym bez zaokrągleń do 8 i 16 bitów, na innych wejściach niż przy zamianie. Osobno pilnuje każdej kolumny wyniku.
3. Gdy różnica jest większa niż zwykle, rozstrzyga rozjemca.py: wzorcem jest oryginał w 64 bitach, a program oceniamy tak, jak działa.
4. Z opcją --tekst oryginalny plik sam pisze cztery teksty, a kod wskazuje w każdym miejscu następne słowo. To wynik do wglądu, bez wpływu na ocenę.
5. Bez --dane wejścia są losowe, więc ocena nie mówi nic o prawdziwych danych. Plik .npy zawiera kolejne przykłady pierwszego wejścia.
Ocena jest na końcu, po wszystkich próbach.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import siec
from graf_onnx import Graf, Nie
from rozjemca import Rozjemca
from tlumacz import Tlumacz
from z_onnx import Liczy, Plik, Zakres, obce, rozbiez, skrot, wzorzec, zla_kolumna


def main():
    a = argparse.ArgumentParser(description="Porównuje kod szkicu z plikiem ONNX.")
    a.add_argument("model"); a.add_argument("kod"); a.add_argument("--ziarno", type=int, default=1); a.add_argument("--raport"); a.add_argument("--dane"); a.add_argument("--tekst", action="store_true")
    a = a.parse_args()
    t0 = time.time()
    kod = Path(a.kod)
    opis = json.loads(kod.with_suffix(".zgodnosc.json").read_text(encoding="utf-8"))
    sumy = dict(model=skrot(a.model), kod=skrot(kod), wagi=skrot(kod.with_suffix(".safetensors")))
    g = Graf(a.model, opis["role"], opis["wyjscie"])
    osobne = obce(g)
    r = dict(model=Path(a.model).name, sha256=sumy, sha256_osobnych_wag=osobne, te_same_pliki=sumy == opis["sha256"] and osobne == opis.get("sha256_osobnych_wag", {}), ziarno=a.ziarno)
    print("Pliki:", "te same co przy zamianie" if r["te_same_pliki"] else "INNE niż przy zamianie")
    tl = Tlumacz(g)
    if g.role != opis["role"]: raise Nie("wejścia mają inne role niż przy zamianie")
    if any(n.op_type in ("GroupQueryAttention", "RotaryEmbedding") for n in g.m.graph.node): tl.tlumacz()   # odczytuje podstawę kątów
    wz, wezly, _ = wzorzec(tl)
    wzor, plik, prog = Liczy(wz, wezly), Plik(g, jak_zwykle=True), siec.Program(kod)
    moj = prog.sesja()
    wejscia = [n for n in g.glowne if n in tl.wejscia][:len(prog.wejscia)]

    def dane(we): return [np.asarray(x).reshape(np.shape(x)[np.ndim(x) - len(ks):]) for x, (_, _, ks) in zip([we[n] for n in wejscia], prog.wejscia)]

    def trzy(we):
        w = wzor(we)
        y = np.asarray(moj(*dane(we)))
        if [k for k in y.shape if k != 1] != [k for k in w.shape if k != 1]: raise Nie(f"kod daje rozmiar {list(y.shape)}, a oryginał {list(w.shape)}")
        return y.reshape(w.shape), w, plik(we)
    los = np.random.default_rng([a.ziarno, 77])
    l, proby, gora, zakres, inne, miejsc = [], [], min(tl.maks, 200) if tl.dl else 1, Zakres(), 0, 0
    wlasne = None
    if a.dane:
        n = wejscia[0]; wlasne = np.load(a.dane, allow_pickle=False)
        if wlasne.dtype.kind not in "iuf" or not wlasne.ndim or tl.dl or not len(wlasne) or wlasne[0].size != int(np.prod(g.rozmiar_wejscia(n, {}))): raise Nie(f"--dane: potrzebne są liczby, po jednym przykładzie na wiersz, zgodne z wejściem {n} o stałym rozmiarze")
    for i in range(12 if wlasne is None else len(wlasne)):
        dl = {n: int(los.integers(1, gora + 1)) for n in tl.dl}
        we = g.dane(dl, los)
        if wlasne is not None:
            q = np.asarray(wlasne[i], we[n].dtype).reshape(we[n].shape)
            if not np.isfinite(wlasne[i]).all() or q.dtype.kind in "iu" and not np.array_equal(q.ravel(), wlasne[i].ravel()): raise Nie(f"--dane: przykład {i} nie pasuje do typu wejścia {n} ({q.dtype})")
            we[n] = q
        y, w, o = trzy(we)
        if not np.isfinite(w).any(): raise Nie("oryginał nie daje żadnej skończonej liczby, więc nie ma czego porównać")
        zakres.dodaj(w); proby.append((we, *rozbiez(y, w)[:2], rozbiez(o, w)[0]))
        if w.ndim and w.shape[-1] > 1: inne += int((y.argmax(-1) != w.argmax(-1)).sum()); miejsc += w.size // w.shape[-1]
        if i < 12: l.append(list(dl.values()))
    if not zakres.rozrzut().any(): raise Nie("oryginał daje w każdej próbie ten sam wynik, więc porównanie niczego by nie sprawdziło")
    granica, bez_zmian = zakres.granica(), int((zakres.rozrzut() == 0).sum())
    d, skala, dp = max(p[1] for p in proby), zakres.skala, max(p[3] for p in proby)
    sporne = [p for p in proby if zla_kolumna(p[2], granica) is not None]
    stale = {n: v for n, v in g.role.items() if n not in wejscia}
    r.update(dlugosci=l, prob=len(proby), dane=a.dane and Path(a.dane).name, wejscia_stale=stale, kolumn=granica.size, kolumn_bez_zmian=bez_zmian, najwieksza_liczba=skala, roznica_kodu=d, roznica_pliku=dp, inny_najwiekszy=inne, miejsc=miejsc, zgodne=True)
    print("Dane:", f"{len(proby)} przykładów z pliku {r['dane']}." if a.dane else "losowe. Ocena nie mówi nic o prawdziwych danych, do tego służy --dane.")
    if stale: print("Wejścia poza programem, zawsze takie same:", ", ".join(f"{n} ({v})" for n, v in stale.items()) + ".")
    if bez_zmian: print(f"Niesprawdzone kolumny: {bez_zmian} z {granica.size}. Oryginał daje w nich zawsze tę samą liczbę.")
    print(f"Kod wobec oryginału w pełnej dokładności: różnica do {d:.2g} przy liczbach do {skala:.3g}, prób {len(proby)}." + (f" Inny największy wynik: {inne} z {miejsc} miejsc." if miejsc else ""))
    print(f"Sam plik wobec oryginału w pełnej dokładności: różnica do {dp:.2g}.")
    if sporne:
        try: roz = Rozjemca(wz, wezly, prog, dane, [p[0] for p in proby if zla_kolumna(p[2], granica) is None]); dlaczego = ""
        except Nie as e: roz, dlaczego = None, str(e)
        for we, q, dk, _ in sporne[:20]:
            k = zla_kolumna(dk, granica)
            gdzie = f"różnica {dk[k]:.2g} w kolumnie {k}, której liczby zmieniają się o {zakres.rozrzut()[k]:.2g}"
            if roz is None:
                r["zgodne"] = False; r.setdefault("sporne", []).append(dict(roznica_kodu=q, w_64_bitach=None))
                print(f"Próba powyżej progu: {gdzie}. Nie da się jej rozstrzygnąć w 64 bitach: {dlaczego[:160]}."); continue
            ok, q64, q32, szum = roz(we, moj, granica)
            r["zgodne"] &= ok; r.setdefault("sporne", []).append(dict(roznica_kodu=q, w_64_bitach=q64, wobec_wzorca=q32, szum_oryginalu=szum, zgodne=ok))
            print(f"Próba powyżej progu: {gdzie}. Wobec oryginału w 64 bitach: program {q32:.2g}, a policzony w 64 bitach {q64:.2g}. Sam oryginał myli się tu o {szum:.2g}, czyli {'to szum zaokrągleń' if ok else 'to błąd programu'}.")
        if len(sporne) > 20: r["zgodne"] = False; print(f"Prób powyżej progu jest więcej: {len(sporne)}. Rozstrzygnięto 20, więc ocena to brak zgodności.")
    if a.tekst:
        n = wejscia[0]
        if len(wejscia) != 1 or g.role[n] != "tokens" or len(tl.dl) != 1 or w.ndim < 2 or w.shape[-1] != g.ile_slow(n) or gora < 24: raise Nie("--tekst wymaga sieci, która dla listy słów o dowolnej długości ocenia każde słowo ze słownika")
        zg = wzg = ile = 0
        for _ in range(4):
            x = [int(los.integers(0, g.ile_slow(n)))]
            while len(x) < 24:
                we = g.dane({k: len(x) for k in tl.dl}, los); we[n] = np.array(x).reshape(np.shape(we[n]))
                x.append(int(plik(we).reshape(len(x), -1)[-1].argmax()))
            we = g.dane({k: len(x) for k in tl.dl}, los); we[n] = np.array(x).reshape(np.shape(we[n]))
            y, w, o = (z.reshape(len(x), -1).argmax(1) for z in trzy(we))
            zg += int((y == o).sum()); wzg += int((y == w).sum()); ile += len(x)
        r.update(tekst=dict(miejsc=ile, jak_plik=zg, jak_pelna_dokladnosc=wzg))
        print(f"Teksty napisane przez plik: to samo następne słowo w {zg} z {ile} miejsc, a wobec pełnej dokładności w {wzg} z {ile}.")
    r["sekund"] = round(time.time() - t0, 1)
    if a.raport: Path(a.raport).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Wynik:", ("zgodne" if r["zgodne"] else "NIEZGODNE") + ("" if r["te_same_pliki"] else ", ale pliki są INNE niż przy zamianie"))
    return 0 if r["zgodne"] and r["te_same_pliki"] else 1


if __name__ == "__main__":
    try: sys.exit(main())
    except (Nie, siec.Blad, OSError) as e: sys.exit(f"Nie porównuję: {e}")
