"""Porównuje programy z oryginalnymi modelami i sprawdza, czy zły kod jest odrzucany.

python proby_siec.py cyfry  CYFRY.onnx
python proby_siec.py zdania FOLDER MODEL.onnx      FOLDER: program, wagi i zbudowany ONNX
python proby_siec.py pisarz FOLDER MODEL.onnx
python proby_siec.py bledy
"""
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

import siec

TU = Path(__file__).resolve().parent


def sesja(x):
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.log_severity_level = 3, 3
    return ort.InferenceSession(str(x), o)


def cyfry(model):
    X = np.loadtxt(TU.parent / "digits/test.csv", delimiter=",", dtype=np.int64, skiprows=1)
    y, X = X[:, -1], X[:, :-1]
    p = siec.Program(TU / "cyfry.aim")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        (Path(t) / "cyfry.safetensors").write_bytes((TU / "cyfry.safetensors").read_bytes())
        (Path(t) / "c.onnx").write_bytes(p.onnx().SerializeToString())
        moj = sesja(Path(t) / "c.onnx")
        b = np.stack([moj.run(None, {"wejscie_obraz": x.astype(np.uint8)})[0] for x in X])
        del moj
    o = sesja(model)
    we = o.get_inputs()[0].name
    c = np.concatenate([o.run(None, {we: x[None].astype(np.float32)})[0] for x in X])
    a = np.stack([p.licz(x) for x in X])
    print(f"cyfry: {len(X)} obrazków, trafność {np.mean(a.argmax(1) == y):.2%}, ten sam numer co oryginał: NumPy {np.sum(a.argmax(1) == c.argmax(1))}, "
          f"ONNX {np.sum(b.argmax(1) == c.argmax(1))}; największa różnica liczb {max(np.abs(a - c).max(), np.abs(b - c).max()):.2g} przy wartościach do {np.abs(c).max():.3g}")


def zdania(folder, model):
    p, moj, o = siec.Program(Path(folder) / "zdania.aim"), sesja(Path(folder) / "zdania.onnx"), sesja(model)
    r, naj, n, skala, t = np.random.default_rng(1), [0, 0], 0, 0, [0, 0, 0]
    for dl in [1, 2, 3, 5, 8, 13, 21, 40, 64, 100, 200, 512] + list(r.integers(1, 60, 28)):
        x = np.concatenate([[101], r.integers(999, 30522, max(dl - 2, 0)), [102]])[:dl].astype(np.int64)
        a = time.perf_counter(); c = o.run(None, dict(input_ids=x[None], attention_mask=np.ones((1, dl), np.int64), token_type_ids=np.zeros((1, dl), np.int64)))[0][0]
        b = time.perf_counter(); d = moj.run(None, {"wejscie_numery": x})[0]
        e = time.perf_counter(); f = p.licz(x)
        for i, z in enumerate((b - a, e - b, time.perf_counter() - e)): t[i] += z
        naj = [max(naj[0], np.abs(f - c).max()), max(naj[1], np.abs(d - c).max())]
        skala, n = max(skala, np.abs(c).max()), n + 1
    print(f"zdania: {n} zdań od 1 do 512 słów; największa różnica od oryginału: NumPy {naj[0]:.2g}, ONNX {naj[1]:.2g} przy wartościach do {skala:.3g}; "
          f"czas łącznie: oryginał {t[0]:.1f} s, zbudowany ONNX {t[1]:.1f} s, NumPy {t[2]:.1f} s")


def pisarz(folder, model):
    p, moj, o = siec.Program(Path(folder) / "pisarz.aim"), sesja(Path(folder) / "pisarz.onnx"), sesja(model)
    typ = {"tensor(float16)": np.float16, "tensor(float)": np.float32}[next(v.type for v in o.get_inputs() if v.name.startswith("past"))]

    def ich(x):
        d = dict(input_ids=x[None], attention_mask=np.ones((1, len(x)), np.int64), position_ids=np.arange(len(x))[None])
        d = {v.name: d[v.name] if v.name in d else np.zeros((1, v.shape[1], 0, 64), typ) for v in o.get_inputs()}
        return o.run(["logits"], d)[0][0].astype(np.float32)
    r, zg, ile, roz, npz = np.random.default_rng(2), 0, 0, 0, 0
    for nr in range(6):
        x = r.integers(20, 49000, 24).astype(np.int64)
        c, d = ich(x), moj.run(None, {"wejscie_numery": x})[0]
        zg += int((c.argmax(1) == d.argmax(1)).sum()); ile += len(x)
        roz = max(roz, np.abs(c - d).max())
        if nr < 2:
            npz = max(npz, np.abs(p.licz(x) - d).max())
    print(f"pisarz: {ile} miejsc w losowych tekstach, to samo następne słowo {zg}; największa różnica ocen {roz:.2g} przy wartościach do {np.abs(c).max():.3g}; NumPy a ONNX {npz:.2g}")
    for start in ([1], [504, 260, 2180], [28, 198]):
        a, b = list(start), list(start)
        for _ in range(16):
            a.append(int(ich(np.array(a, np.int64))[-1].argmax()))
            b.append(int(moj.run(None, {"wejscie_numery": np.array(b, np.int64)})[0][-1].argmax()))
        rowne = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a)) - len(start)
        print(f"  dopisywanie od {start}: pierwsze {rowne} z 16 słów takie same; {b[len(start):]}")


# Zmiana w zdania.aim (małym, z wymyślonymi wagami) i fragment oczekiwanego komunikatu
BLEDY = [
    ("zapomniane transpose", "q @ transpose(k)", "q @ k", "rozmiary nie pasują"),
    ("zła macierz", "@ p.w_gore + p.w_gore_b", "@ p.w_dol + p.w_gore_b", "rozmiary nie pasują"),
    ("brak złożenia głowic", "join_heads(udzial @ v) @ p.wynik", "(udzial @ v) @ p.wynik", "rozmiary nie pasują"),
    ("nieistniejące pole", "p.klucz_b", "p.kluczz", "nie ma pola"),
    ("zły rekord", "mysl(x, p.myslenie)", "mysl(x, p.uwaga)", "oczekiwano rekordu Myslenie"),
    ("za mało argumentów", "mysl(x, p.myslenie)", "mysl(x)", "przyjmuje 2 argumentów"),
    ("inna liczba warstw niż w pliku", "[Warstwa; 2]", "[Warstwa; 3]", "nie ma wag"),
    ("za mało warstw", "[Warstwa; 2]", "[Warstwa; 1]", "których kod nie opisuje"),
    ("inny rozmiar niż w pliku", "const S = 16", "const S = 12", "w pliku jest"),
    ("głowice nie dzielą rozmiaru", "const G = 2", "const G = 3", "równych głowic"),
    ("numer zamiast tablicy", "w.slowa[numery]", "numery", "tylko do wybierania"),
    ("ułamek jako numer", "w.ktore_zdanie[0]", "w.ktore_zdanie[0.5]", "całkowity"),
    ("wiersz spoza tablicy", "w.ktore_zdanie[0]", "w.ktore_zdanie[2]", "nie istnieje"),
    ("zmiana rozmiaru w pętli", "x = normuj(x + mysl(x, p.myslenie), p.norma2)", "x = mean(x)", "nowa wartość"),
    ("zmienna bez let", "let r = x - mean(x)", "r = x - mean(x)", "użyj let"),
    ("wagi wewnątrz funkcji", "gelu(x @ p.w_gore", "gelu(w.slowa @ p.w_gore", "podaj funkcji jako parametr"),
    ("brak return", "return x\n}", "}", "nie kończy się na return"),
    ("zły wynik", "-> [f32; N, D] {\n    let x", "-> [f32; D, N] {\n    let x", "ma zwrócić"),
    ("wywołanie samej siebie", "return gelu(x @ p.w_gore + p.w_gore_b) @ p.w_dol + p.w_dol_b", "return mysl(x, p)", "samą siebie"),
    ("plik spoza folderu", 'from "z.safetensors"', 'from "../z.safetensors"', "w folderze programu"),
    ("nieznany znak", "let x =", "let x := ", "oczekiwano"),
    ("ścieżka od korzenia dysku", 'from "z.safetensors"', 'from "/z.safetensors"', "w folderze programu"),
    ("wycinek za długi o jeden", "w.miejsca[0:N]", "w.miejsca[0:N][0:N + 1]", "nie pasuje do rozmiaru"),
    ("zapomniany wyraz wolny", "x @ p.tresc + p.tresc_b", "x @ p.tresc", "nie wpływają na wynik"),
    ("dwa razy ta sama norma", "p.norma2)", "p.norma1)", "nie wpływają na wynik"),
    ("pytanie z macierzy klucza", "x @ p.pytanie + p.pytanie_b", "x @ p.klucz + p.klucz_b", "nie wpływają na wynik"),
    ("ta sama uwaga w każdej warstwie", "uwaga(x, p.uwaga)", "uwaga(x, w.warstwy[0].uwaga)", "nie wpływają na wynik"),
    ("dzielenie przez zero", "sqrt(D / G)", "0", "przez zero"),
    ("ogromna liczba", "1e-12", "1" + "0" * 30, "za duża liczba"),
    ("immutable", "fn normuj", "immutable fn normuj", "samo fn"),
    ("działanie na nic", "    let q = split", "    let nic = x[0:N]\n    let q = split", "to działanie nie wpływa na wynik"),
    ("wejście na nic", "net opis(numery: [token; N]", "net opis(numery: [token; N], inne: [f32; N]", "wejście 'inne' nie wpływa na wynik"),
    # Tego nie widzą ani rozmiary, ani kontrola nieużytych wag. Wykrywa to dopiero blok test.
    ("pytanie i klucz zamienione miejscami", "q @ transpose(k)", "k @ transpose(q)", None),
    ("norma przed zamiast po", "x = normuj(x + uwaga(x, p.uwaga), p.norma1)", "x = x + uwaga(normuj(x, p.norma1), p.uwaga)", None),
    ("brak drogi obok", "normuj(x + mysl(", "normuj(mysl(", None),
    ("relu zamiast gelu", "gelu(", "relu(", None),
    ("zła stała", "1e-12", "0.01", None),
    ("brak dzielenia", " / sqrt(D / G)", "", None),
]


def maly(folder):
    """zdania.aim z małymi rozmiarami i losowymi wagami."""
    from przenies import zapisz
    t = (TU / "zdania.aim").read_text(encoding="utf-8").split("# Przykład policzony")[0]
    for a, b in (("const D = 384", "const D = 8"), ("const G = 12", "const G = 2"), ("const S = 1536", "const S = 16"), ("30522", "50"), ("512", "20"),
                 ("[Warstwa; 6]", "[Warstwa; 2]"), ("zdania.safetensors", "z.safetensors")):
        assert t.count(a) == 1, a
        t = t.replace(a, b)
    s = siec.Wykonanie(siec.Czytnik(t).program(), siec.Brak())
    spis = {}
    s.zbuduj_wagi(siec.Typ("Wagi", [], 0), "", spis)
    r = np.random.default_rng(0)
    zapisz(Path(folder) / "z.safetensors", {n: (ks, lambda ks=ks: r.normal(0, .5, ks)) for n, (ks, _) in spis.items()})
    return t


def bledy():
    zle = 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as f:
        t, plik = maly(f), Path(f) / "p.aim"
        plik.write_text(t, encoding="utf-8")
        wzor = siec.Program(plik).licz(np.arange(5))
        # Małe wagi są wymyślone, więc wzorzec do testu daje tu poprawny program.
        t += 'test "wzór" { assert opis([0, 1, 2, 3, 4])[2][0:4] near [' + ", ".join(f"{x:.5f}" for x in wzor[2][:4]) + "] within 0.0002 }\n"
        plik.write_text(t, encoding="utf-8")
        assert all(x[2] for x in siec.Program(plik).testy())
        for co, a, b, oczek in BLEDY:
            assert a in t, a
            plik.write_text(t.replace(a, b, 1), encoding="utf-8")
            try:
                p = siec.Program(plik)
                inne, test = np.abs(p.licz(np.arange(5)) - wzor).max() > 1e-4, all(x[2] for x in p.testy())
                wynik = "przyjęte, " + ("inne liczby" if inne else "te same liczby") + (", test przechodzi" if test else ", TEST WYKRYWA")
                dobrze = oczek is None and inne != test
            except siec.Blad as e:
                wynik, dobrze = str(e), oczek is not None and oczek in str(e) and re.match(r"wiersz \d+|plik wag", str(e))
            zle += not dobrze
            print("dobrze" if dobrze else "ŹLE   ", co, "|", wynik[:150])
        plik.write_text(t, encoding="utf-8")
        p = siec.Program(plik)
        m = Path(f) / "p.onnx"
        m.write_bytes(p.onnx().SerializeToString())
        s = sesja(m)
        roz = max(np.abs(s.run(None, {"wejscie_numery": np.arange(n)})[0] - p.licz(np.arange(n))).max() for n in (1, 2, 20))
        zle += not roz < 1e-5
        print("dobrze" if roz < 1e-5 else "ŹLE   ", f"zbudowany ONNX przy 1, 2 i 20 słowach | różnica {roz:.2g}")
        for co, x in (("numer słowa 50 z 50", [0, 50]), ("numer ujemny", [-1]), ("21 słów przy 20 miejscach", [1] * 21), ("puste zdanie", []), ("ułamki", [.5])):
            try:
                p.licz(np.array(x)); print("ŹLE   ", co, "| przyjęte"); zle += 1
            except siec.Blad as e:
                print("dobrze", co, "|", e)
            if co != "ułamki":
                try:
                    s.run(None, {"wejscie_numery": np.array(x, np.int64)}); print("ŹLE   ", co, "| ONNX przyjął"); zle += 1
                except Exception as e:
                    print("dobrze", co, "| ONNX przerywa:", type(e).__name__)
        del s
    print(f"błędy: {len(BLEDY) + 10} prób, źle {zle}")
    return zle


if __name__ == "__main__":
    sys.exit(bool({"cyfry": cyfry, "zdania": zdania, "pisarz": pisarz, "bledy": bledy}[sys.argv[1]](*sys.argv[2:])))
