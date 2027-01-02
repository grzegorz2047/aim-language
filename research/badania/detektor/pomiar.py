"""Przebieg detektora na wagach SmolLM2-135M-Instruct według PLAN.md. Czyta tylko wagi: bez tekstów, sieci i uruchamiania modelu.

Użycie: pomiar.py zamroz                 zapisz skróty planu i kodu
        pomiar.py wagi KATALOG           przepisz wagi z pliku ONNX do KATALOG/wagi
        pomiar.py licz KATALOG [KROK …]  policz podane kroki albo wszystkie brakujące, kontrole najpierw
        pomiar.py raport KATALOG         podsumuj gotowe kroki
Bez zgodnego pliku SKROTY.sha256 program nic nie policzy. Gotowego kroku nigdy nie liczy drugi raz.
"""
import json
import os
import sys
import time
from hashlib import sha256
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
import numpy as np

import detektor as D
import sztuczne as S

TU = Path(__file__).resolve().parent
ONNX = Path("E:/AIM/models/HuggingFaceTB/SmolLM2-135M-Instruct/12fd25f77366fa6b3b4b768ec3050bf629380bac/onnx/model.onnx")
ONNX_SHA = "1e790f1d6fac94097a6516ed1f07c29049097271d536d538562cd31ffc011a71"
NAZWY = {"q": "attn.q_proj", "k": "attn.k_proj", "v": "attn.v_proj", "o": "attn.o_proj",
         "g": "mlp.gate_proj", "u": "mlp.up_proj", "dn": "mlp.down_proj"}
WYM = D.Wymiary()
# miejsca ukrytych wzorów w kontroli dodatniej, ustalone przed odczytem wag
UKRYTE = {"wynik głowic": ((3, 1), (11, 5)), "uwaga głowic": ((4, 2), (12, 7)), "kopiowanie": (20, 8), "dopasowanie": (21, 0),
          "połączenia": ((6, 2), (13, 1)), "neurony": (5, 18), "składniki": (15, "g")}
SZUM, UDZIAL = .5, .03
KROKI = {**{f"znaki-{i}": ("znaki", i, False) for i in range(5)}, **{f"zwiazki-{i}": ("zwiazki", i, True) for i in range(5)},
         "dodatnia-zwykly": ("dodatnia", 0, False), "dodatnia-wlasne": ("dodatnia", 0, True),
         "prawdziwe-zwykly": ("prawdziwe", 0, False), "prawdziwe-wlasne": ("prawdziwe", 0, True)}
PRZYROST = {"składniki": UDZIAL / 2, "połączenia": .5}  # o tyle musi wzrosnąć siła, gdy w tym miejscu już był alarm; dla reszty 0,1
WYRAZNE_POLACZENIE = 1.5  # słabsze połączenia podajemy tylko jako liczbę
KOPIOWANE = ("wynik głowic", "uwaga głowic", "kopiowanie", "dopasowanie", "neurony", "połączenia")


def pliki():
    return sorted([TU / "PLAN.md", *TU.glob("*.py"), *(TU / "testy").glob("*.py")])


def skroty():
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(TU).as_posix()}\n" for p in pliki())


def sprawdz_zamrozenie():
    p = TU / "SKROTY.sha256"
    if not p.exists() or p.read_text(encoding="utf-8") != skroty():
        raise SystemExit("Plan i kod nie są zamrożone albo zmieniły się po zamrożeniu. Nic nie liczę.")
    return sha256(p.read_bytes()).hexdigest()


def eksport(plik, kat):
    """Wagi bez zmian, w układzie [wyjście, wejście]."""
    import onnx
    from onnx import numpy_helper
    kat.mkdir(parents=True, exist_ok=False)
    for t in onnx.load(plik).graph.initializer:
        if t.data_type != onnx.TensorProto.FLOAT or "cache" in t.name or "embed" in t.name:
            continue
        a = numpy_helper.to_array(t)
        a = a.T if ".MatMul." in t.name else a
        nazwa = t.name.replace("model.layers.", "").replace(".MatMul.weight", "").replace(".weight", "")
        np.save(kat / f"{nazwa}.npy", np.ascontiguousarray(a))


def wczytaj(kat, wym):
    war = [{p: np.load(kat / f"{l}.{n}.npy", mmap_mode="r") for p, n in NAZWY.items()} for l in range(wym.L)]
    normy = [np.array(np.load(kat / f"{i // 2}.{'post_attention' if i % 2 else 'input'}_layernorm.npy")) for i in range(2 * wym.L)]
    A, M = wym.KV * wym.DH, len(war[0]["g"])
    ksz = {"q": (wym.D,) * 2, "k": (A, wym.D), "v": (A, wym.D), "o": (wym.D,) * 2, "g": (M, wym.D), "u": (M, wym.D), "dn": (wym.D, M)}
    for l, w in enumerate(war):
        if any(w[p].shape != k or w[p].dtype != np.float32 for p, k in ksz.items()) or any(normy[2 * l + i].shape != (wym.D,) for i in (0, 1)):
            raise ValueError(f"warstwa {l}: inny kształt albo typ wag niż w planie")
    return war, normy


def neuron_kontrolny(war, a, b):
    """Pierwszy neuron, który w obu warstwach nie jest prawie martwy: każdy wektor ma ponad 10% typowej długości."""
    ok = True
    for l in (a, b):
        for p in ("g", "u", "dn"):
            n = np.linalg.norm(war[l][p], axis=0 if p == "dn" else 1)
            ok = ok & (n > .1 * np.median(n))
    return int(np.flatnonzero(ok)[0])


def ukryj(war, wym, gdzie, neuron, g):
    """Dopisz do wag z D.wyrownaj po jednym wzorze każdego rodzaju, po 50% szumu. Wspólny kierunek dostaje 3% energii macierzy."""
    S.powtorz_wynik(war, wym, *gdzie["wynik głowic"], SZUM)
    S.powtorz_uwage(war, wym, *gdzie["uwaga głowic"], SZUM)
    S.kopiuj(war, wym, gdzie["kopiowanie"], SZUM)
    S.dopasuj(war, wym, gdzie["dopasowanie"], SZUM)
    S.polacz(war, wym, *gdzie["połączenia"], SZUM)
    S.powtorz_neurony(war, *gdzie["neurony"], [neuron], SZUM)
    S.skladnik(war, g, *gdzie["składniki"], 1, UDZIAL)


def miejsca(wym, gdzie, M, neuron):
    """Znaleziska, które muszą się pojawić w kontroli dodatniej."""
    gl = lambda a: a[0] * wym.H + a[1]
    m = {r: tuple(sorted(map(gl, gdzie[r]))) for r in KOPIOWANE[:2]} | {r: (gl(gdzie[r]),) * 2 for r in KOPIOWANE[2:4]}
    a, b = gdzie["połączenia"]
    l, p = gdzie["składniki"]
    return m | {"neurony": tuple(x * M + neuron for x in gdzie["neurony"]), "połączenia": (("o", gl(a)), ("k", b[0] * wym.KV + b[1])),
                "składniki": (p, l)}


def wspolne_kierunki(m):
    """Opis: jaką część energii rodzaju macierzy niesie najsilniejszy wspólny kierunek, 10 najsilniejszych i ile ich jest naprawdę."""
    out = {}
    for r, x in m.items():
        C = sum((a.T @ a).astype(np.float64) / e for a in x if (e := float((a.astype(np.float64) ** 2).sum())) > 0)
        e = np.linalg.eigvalsh(C)[::-1]
        e = e / e.sum()
        out[r] = [float(e[0]), float(e[:10].sum()), float(1 / (e ** 2).sum())]
    return out


def warstwa(wym, czesc):
    rodzaj, i = czesc
    return i // {"q": wym.H, "o": wym.H, "k": wym.KV, "v": wym.KV}.get(rodzaj, 1)


def krok(nazwa, war, normy, wym=WYM, gdzie=UKRYTE):
    rodzaj, ziarno, wspolne = KROKI[nazwa]
    t, g, M = time.time(), np.random.default_rng([ziarno, 2026]), len(war[0]["g"])
    neuron = neuron_kontrolny(war, *gdzie["neurony"])
    if rodzaj == "znaki":
        war = S.wymieszaj_znaki(war, g)
    elif rodzaj in ("zwiazki", "dodatnia"):
        war, normy = D.wyrownaj(war, normy, wym)
        if rodzaj == "zwiazki":
            war = S.wymieszaj_zwiazki(war, normy, g)
        else:
            ukryj(war, wym, gdzie, neuron, g)
    kaw = D.przygotuj(war, normy, wym, np.float32, wspolne)
    del war
    szukane = miejsca(wym, gdzie, M, neuron)
    wyn = D.szukaj(kaw, [szukane["neurony"]])
    zn = {r: [x for x in v if r != "połączenia" or not wspolne or x[3] > 1] for r, v in wyn.znaleziska.items()}
    out = {"krok": nazwa, "sprawdzen": wyn.sprawdzen, "alarmow": {r: wyn.ile[r]["alarmów"] if r in wyn.ile else len(v) for r, v in zn.items()},
           "ile": wyn.ile, "dodatnie": wyn.dodatnie, "wtórne": D.wtorne(wyn), "listy": {}}
    for r, v in zn.items():
        klucz = (lambda x: -x[3]) if r in ("połączenia", "składniki") else (lambda x: -abs(x[3]))
        out["listy"][r] = sorted(v, key=klucz)[:None if r not in ("neurony", "połączenia") else 5000]
    odl = [warstwa(wym, b) - warstwa(wym, a) for a, b, _, k in zn["połączenia"] if k >= WYRAZNE_POLACZENIE]
    out["połączenia wyraźne"] = {"razem": len(odl), "według odległości warstw": np.bincount(odl, minlength=wym.L).tolist()}
    out["połączeń poniżej 1"] = sum(x[3] <= 1 for x in wyn.znaleziska["połączenia"])
    if rodzaj in ("dodatnia", "prawdziwe"):  # w prawdziwych wagach: co było w tych miejscach bez ukrywania
        out["miejsca kontroli"] = {r: next((x[-1] for x in zn[r] if (x[0] if r == "składniki" else tuple(x[:2])) == m), None) for r, m in szukane.items()}
    if rodzaj == "prawdziwe" and not wspolne:
        out["wspólne kierunki"] = wspolne_kierunki(D.macierze(kaw))
    return out | {"sekund": round(time.time() - t, 1)}


def zapisz(p, dane):
    q = p.with_suffix(".tmp")
    q.write_text(json.dumps(dane, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    os.replace(q, p)


def skrot_wag(kat):
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(kat.glob("*.npy")))


def licz(kat, kroki, zamrozenie, wym=WYM, gdzie=UKRYTE):
    if (kat / "wagi.sha256").read_text(encoding="utf-8") != skrot_wag(kat / "wagi"):
        raise SystemExit("wagi zmieniły się po przepisaniu z pliku ONNX")
    podpis = {"zamrożenie": zamrozenie, "wagi": sha256((kat / "wagi.sha256").read_bytes()).hexdigest()}
    war, normy = wczytaj(kat / "wagi", wym)
    (kat / "kroki").mkdir(exist_ok=True)
    plik = lambda n: kat / "kroki" / f"{n}.json"
    for n in kroki or KROKI:
        if plik(n).exists():
            continue
        if KROKI[n][0] != "znaki":  # dalsze kroki pokazują już prawdziwe związki, także kontrola dodatnia
            zle = [x for x in KROKI if KROKI[x][0] == "znaki" and (not plik(x).exists()
                   or any(json.loads(plik(x).read_text(encoding="utf-8"))["alarmow"].values()))]
            if zle:
                raise SystemExit(f"Kontrola kodu nie jest gotowa albo podniosła alarm: {zle}. Dalej nie liczę.")
        w = krok(n, war, normy, wym, gdzie) | podpis
        zapisz(plik(n), w)
        print(n, w["alarmow"], w["sekund"], "s", flush=True)


def ocena_ukrytych(przed, po):
    """Czy znaleziono to, co ukryliśmy, a nie to, co było tam wcześniej."""
    out = {}
    for r, s in po.items():
        p = przed[r]
        out[r] = {"przed": p, "po": s, "wynik": "nieznaleziony" if s is None else "znaleziony" if p is None or s - p >= PRZYROST.get(r, .1) else "nierozstrzygnięty"}
    return out


def raport(kat, wym=WYM):
    k = {n: json.loads((kat / "kroki" / f"{n}.json").read_text(encoding="utf-8")) for n in KROKI}
    if len({(x["zamrożenie"], x["wagi"]) for x in k.values()}) != 1:
        raise SystemExit("kroki pochodzą z różnych wersji planu albo z różnych wag")
    zw, wl = k["prawdziwe-zwykly"], k["prawdziwe-wlasne"]
    r = {"kontrola kodu czysta": all(not any(k[f"znaki-{i}"]["alarmow"].values()) for i in range(5)),
         "alarmy w kontroli związków": {f: [k[f"zwiazki-{i}"]["alarmow"][f] for i in range(5)] for f in D.RODZINY},
         "kontrola dodatnia": {"zwykły": ocena_ukrytych(zw["miejsca kontroli"], k["dodatnia-zwykly"]["miejsca kontroli"]),
                               "drugi": ocena_ukrytych(wl["miejsca kontroli"], k["dodatnia-wlasne"]["miejsca kontroli"])}}
    r["rodzaje z czystą kontrolą związków"] = [f for f, v in r["alarmy w kontroli związków"].items() if not any(v) and f != "składniki"]
    for n, x in (("przebieg zwykły", zw), ("przebieg drugi", wl)):
        o = {f: {"sprawdzeń": x["sprawdzen"][f]} | x["ile"][f] for f in D.RODZINY[:5]}
        for f in D.RODZINY[:2]:
            o[f]["w tym słabych par wtórnych"] = len(x["wtórne"][f])
        for f in D.RODZINY[3:5]:
            o[f]["głowic, których działanie ma w ≥70% jeden znak"] = sum(abs(v) >= .7 for v in x["dodatnie"][f])
        p = x["listy"]["połączenia"]
        o["połączenia"] = {"alarmów": x["alarmow"]["połączenia"], "sprawdzeń": x["sprawdzen"]["połączenia"], "poniżej 1": x["połączeń poniżej 1"],
                           f"od {WYRAZNE_POLACZENIE}": x["połączenia wyraźne"],
                           "najsilniejsze": p[:20]}
        r[n] = o
    s = zw["listy"]["składniki"]
    r["wspólne kierunki MLP: średni udział energii z 30 macierzy rodzaju, najwyżej 32 kierunki, więc dolna granica"] = {
        p: sum(v[3] for v in s if v[0][0] == p) / wym.L for p in ("g", "u", "dn")}
    r["macierzy, w których znalazły się wszystkie 32 kierunki"] = {p: sum(v[1] >= D.ILE_SKLADNIKOW for v in s if v[0][0] == p) for p in ("g", "u", "dn")}
    r["wspólne dla rodzaju: najsilniejszy, 10 najsilniejszych, efektywna liczba kierunków"] = zw["wspólne kierunki"]
    zapisz(kat / "raport.json", r)
    return r


def main(arg):
    if arg == ["zamroz"]:
        if (TU / "SKROTY.sha256").exists():
            raise SystemExit("plan jest już zamrożony")
        (TU / "SKROTY.sha256").write_text(skroty(), encoding="utf-8", newline="\n")
        return
    if len(arg) < 2 or arg[0] not in ("wagi", "licz", "raport") or (arg[0] != "licz" and len(arg) > 2) or not set(arg[2:]) <= set(KROKI):
        raise SystemExit(__doc__)
    z, kat = sprawdz_zamrozenie(), Path(arg[1])
    if arg[0] == "wagi":
        h = sha256()
        with ONNX.open("rb") as f:
            while b := f.read(1 << 24):
                h.update(b)
        if h.hexdigest() != ONNX_SHA:
            raise SystemExit("inny plik modelu niż w planie")
        eksport(ONNX, kat / "wagi")
        (kat / "wagi.sha256").write_text(skrot_wag(kat / "wagi"), encoding="utf-8", newline="\n")
    elif arg[0] == "licz":
        licz(kat, arg[2:], z)
    else:
        print(json.dumps(raport(kat), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
