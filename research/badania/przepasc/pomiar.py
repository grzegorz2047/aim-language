"""Prowadzi próbę z PLAN.md. Użycie: python pomiar.py KROK KATALOG_WYNIKÓW [--czesc 0/2]

Kroki po kolei: wagi, odtworz, etap0, etap1, etap2, etap3. Każdy wynik zapisujemy od razu, więc krok można
przerwać i uruchomić ponownie. Z --czesc krok liczy tylko swoją część pomiarów i niczego nie podsumowuje.
Krok bez --czesc uruchamiaj sam. Gdy nic nie działa, katalogi *.tmp-* w zaokraglone/ można usunąć.
Program nie ruszy, dopóki nie ma zgodnego pliku SKROTY.sha256, czyli przed zamrożeniem planu i kodu.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

import model as M
import reguly as Rg
import szukanie as Sz
import teksty as T
import zaokraglanie as Z

TU = Path(__file__).resolve().parent
ONNX = Path("E:/AIM/models/HuggingFaceTB/SmolLM2-135M-Instruct/12fd25f77366fa6b3b4b768ec3050bf629380bac/onnx/model.onnx")
ONNX_SHA = "1e790f1d6fac94097a6516ed1f07c29049097271d536d538562cd31ffc011a71"
POZIOMY = ("poziomy-9", "poziomy-11", "poziomy-13")
INT4_ZNANE = {"rozmowy": 2.723103, "kod": 2.622229}
ZGODNOSC = 0.002


def zapisz(p, dane):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    t.write_text(json.dumps(dane, ensure_ascii=False, indent=1, allow_nan=False) + "\n", "utf8", newline="\n")
    for proba in range(20):
        try:
            os.replace(t, p)
            return
        except PermissionError:  # inny proces właśnie czyta albo zapisuje ten sam plik
            time.sleep(.05 * (proba + 1))
    os.replace(t, p)


def czytaj(p):
    return json.loads(Path(p).read_text("utf8"))


class Praca:
    """Pomiary z pamięcią na dysku. teksty: {zbiór: [(rodzaj, id, tokeny)]}."""

    def __init__(self, katalog, model, teksty):
        self.k, self.model, self.teksty = Path(katalog), model, teksty
        self.wag = model.wag if model else None
        self._pamiec = {}

    def raz(self, nazwa, dane):
        """Zapis, którego później nie wolno zmienić."""
        p, dane = self.k / nazwa, json.loads(json.dumps(dane))
        if p.exists():
            if czytaj(p) != dane:
                raise RuntimeError(f"{nazwa} już istnieje i ma inną treść")
        else:
            zapisz(p, dane)
        return dane

    def wez(self, nazwa):
        p = self.k / nazwa
        if not p.exists():
            raise RuntimeError(f"brak {nazwa}: najpierw wcześniejszy krok")
        return czytaj(p)

    # wagi
    def wagi(self, nazwa):
        if nazwa == "dokladne":
            return self.model.dokladne
        kat = self.k / "zaokraglone" / nazwa
        if kat.is_dir():
            return [{p: np.load(kat / f"{i}.{p}.npy", mmap_mode="r") for p in w} for i, w in enumerate(self.model.dokladne)]
        if nazwa not in self._pamiec:
            self._pamiec.clear()
            self._pamiec[nazwa] = [{p: Z.scisnij(a, nazwa) for p, a in w.items()} for w in self.model.dokladne]
            self._bledy(nazwa, self._pamiec[nazwa])
        return self._pamiec[nazwa]

    def _bledy(self, nazwa, W):
        b = [sum(float(((np.asarray(a, float) - w[p]) ** 2).sum()) for p, a in d.items())
             for d, w in zip(self.model.dokladne, W)]
        self.raz(f"bledy_wag/{nazwa}.json", b)

    def na_dysk(self, nazwa):
        kat = self.k / "zaokraglone" / nazwa
        if nazwa == "dokladne" or kat.is_dir():
            return
        kat.parent.mkdir(parents=True, exist_ok=True)
        t = Path(tempfile.mkdtemp(prefix=f"{nazwa}.tmp-", dir=kat.parent))
        for i, d in enumerate(self.wagi(nazwa)):
            for p, a in d.items():
                np.save(t / f"{i}.{p}.npy", a)
        try:
            os.replace(t, kat)
        except OSError:  # drugi proces zdążył pierwszy
            if not kat.is_dir():
                raise
            for p in t.iterdir():
                p.unlink()
            t.rmdir()
        self._pamiec.clear()

    def bledy_wag(self, nazwa):
        if not (self.k / f"bledy_wag/{nazwa}.json").exists():
            self._bledy(nazwa, self.wagi(nazwa))
        return self.wez(f"bledy_wag/{nazwa}.json")

    # pomiary
    def opis(self, zbior, baza, nad=None, S=()):
        """Model: kawałki z S mają wagi nad, reszta baza. Ten sam model ma zawsze ten sam opis."""
        S = sorted(map(int, S))
        if len(S) == len(self.wag):
            baza, S = nad, []
        if not S or nad == baza:
            nad, S = None, []
        return {"zbior": zbior, "baza": baza, "nad": nad, "S": S}

    def plik(self, o):
        return self.k / "pomiary" / f"{o['zbior']}-{sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()[:16]}.json"

    def e(self, *a, **k):
        """{rodzaj: błędy dokumentów}."""
        o = self.opis(*a, **k)
        doki, p = self.teksty[o["zbior"]], self.plik(o)
        if not p.exists():
            zapisz(p, {"opis": o, "id": [d[1] for d in doki], "e": self.licz(o, doki)})
        r = czytaj(p)
        if r["opis"] != o or r["id"] != [d[1] for d in doki]:
            raise RuntimeError(f"zły zapis pomiaru: {p.name}")
        return {q: np.array([e for e, d in zip(r["e"], doki) if d[0] == q]) for q in dict.fromkeys(d[0] for d in doki)}

    def licz(self, o, doki):
        B, N = self.wagi(o["baza"]), self.wagi(o["nad"]) if o["S"] else None
        W = [N[i] if i in o["S"] else w for i, w in enumerate(B)]
        return [M.blad(self.model, M.bieg(self.model, W, M.wejscie(self.model, y)), y) for *_, y in doki]

    def mapa(self, nr, i3, i4):
        """Dla jednego dokumentu: a i b każdego kawałka. Liczymy od zmienionego kawałka w górę."""
        def policz():
            _, _, y = self.teksty["robocze"][nr]
            W3, W4, x = self.wagi(i3), self.wagi(i4), M.wejscie(self.model, y)
            out = {}
            for n, A, B, znak in (("a", W3, W4, 1), ("b", W4, W3, -1)):
                st = M.stany(self.model, A, x)
                e0, out[n] = M.blad(self.model, st[-1], y), []
                for i in range(self.model.n):
                    z = M.bieg(self.model, A, M.kawalek(self.model, i, B[i], st[i]), i + 1)
                    out[n].append(znak * (e0 - M.blad(self.model, z, y)))
            return out
        p = self.k / "mapa" / f"{nr:02}.json"
        klucz = [i3, i4, self.teksty["robocze"][nr][1]]
        if not p.exists():
            zapisz(p, {"klucz": klucz} | policz())
        r = czytaj(p)
        if r["klucz"] != klucz:
            raise RuntimeError(f"zły zapis mapy: {p.name}")
        return r

    def rownomiernie(self, wartosci):
        """Średnia z dokumentów w rodzaju, potem średnia rodzajów."""
        rodz = [d[0] for d in self.teksty["robocze"]]
        v = np.array(wartosci)
        return np.mean([v[[r == q for r in rodz]].mean(0) for q in dict.fromkeys(rodz)], 0)


def wykonaj(lista, czesc):
    """Uruchom swoją część pomiarów. True, gdy można podsumować."""
    if czesc:
        i, n = czesc
        for f in lista[i::n]:
            f()
        return False
    for f in lista:
        f()
    return True


def odtworz(pr, czesc=None, znane3=None):
    if not wykonaj([lambda m=m: pr.e("odtworzenie", m) for m in ("i3-zwykle", "i4-zwykle")], czesc):
        return
    e3, e4 = (pr.e("odtworzenie", m) for m in ("i3-zwykle", "i4-zwykle"))
    r3 = {r: float(np.abs(e3[r] - np.array([znane3[k] for q, k, _ in pr.teksty["odtworzenie"] if q == r])).max()) for r in e3}
    r4 = {r: float(e4[r].mean()) for r in e4}
    ok = max(r3.values()) <= ZGODNOSC and all(abs(r4[r] - INT4_ZNANE[r]) <= ZGODNOSC for r in INT4_ZNANE)
    return pr.raz("odtworzenie.json", {"zgodne": ok, "INT3 najwieksza roznica": r3, "INT4 srednie": r4})


def etap0(pr, czesc=None):
    if not pr.wez("odtworzenie.json")["zgodne"]:
        raise RuntimeError("znane liczby się nie odtworzyły")
    nazwy = ["dokladne", *(f"i{b}-{s}" for b in (3, 4) for s in Z.SPOSOBY), *POZIOMY, *Z.RYWALE]
    if not wykonaj([lambda m=m: pr.e("robocze", m) for m in nazwy], czesc):
        return
    E = {m: pr.e("robocze", m) for m in nazwy}
    i3, op3 = Rg.wybor_zaokraglania({m: E[m] for m in nazwy if m.startswith("i3")}, 3, Z.SPOSOBY)
    i4, op4 = Rg.wybor_zaokraglania({m: E[m] for m in nazwy if m.startswith("i4")}, 4, Z.SPOSOBY)
    X = {"INT3": E["i3-zwykle"], "INT4": E["i4-zwykle"], "INT3*": E[i3]}
    L = Rg.losy(X)
    l, r = Rg.luka(X, L), Rg.odzysk(X, "INT3*")
    droga = "stop" if not l["pewna"] else "A" if r["najslabsze"] >= Rg.CEL_ROB - Rg.TOL else "B"
    sr = {m: {q: float(v.mean()) for q, v in E[m].items()} for m in nazwy}
    krzywa = [(0.0, "dokladne")] + [(float(sum(pr.bledy_wag(m))), m) for m in ("i4-zwykle", *reversed(POZIOMY), "i3-zwykle")]
    return pr.raz("etap0.json", {
        "droga": droga, "INT3*": i3, "INT4*": i4, "luka": l, "R INT3*": r, "poprawy": op3 | op4, "srednie": sr,
        "krzywa": [[b, float(np.mean(list(sr[m].values())))] for b, m in krzywa]})


def etap1(pr, czesc=None):
    z = pr.wez("etap0.json")
    if z["droga"] != "B":
        return {"pominiete": f"droga {z['droga']}"}
    i3, i4 = z["INT3*"], z["INT4*"]
    for m in (i3, i4):
        pr.na_dysk(m)
    n = len(pr.teksty["robocze"])
    if not wykonaj([lambda j=j: pr.mapa(j, i3, i4) for j in range(n)], czesc):
        return
    m = [pr.mapa(j, i3, i4) for j in range(n)]
    a, b = (pr.rownomiernie([r[k] for r in m]) for k in "ab")
    pa, pb = Sz.przewidywane(z["krzywa"], pr.bledy_wag(i3), pr.bledy_wag(i4))
    luka = float(np.mean([z["srednie"][i3][r] - z["srednie"][i4][r] for r in z["srednie"][i3]]))
    return pr.raz("etap1.json", {
        "a": a.tolist(), "b": b.tolist(), "luka": luka, "suma a": float(a.sum()), "suma b": float(b.sum()),
        "suma a z krzywej": float(pa.sum()), "suma b z krzywej": float(pb.sum()), "szesc": Sz.udzial_szesciu(b)})


def zapisz_wybor(pr, wybor):
    """Wybór i jego skrót. Etap 3 rusza tylko wtedy, gdy oba pliki się zgadzają."""
    out = pr.raz("wybor.json", wybor)
    pr.raz("wybor.sha256.json", {"SHA-256 wybor.json": skrot_wyboru(pr)})
    return out


def skrot_wyboru(pr):
    return sha256((pr.k / "wybor.json").read_bytes()).hexdigest()


def etap2(pr, czesc=None):
    z = pr.wez("etap0.json")
    wybor = {"droga": z["droga"], "INT3*": z["INT3*"], "INT4*": z["INT4*"]}
    if z["droga"] != "B":
        return zapisz_wybor(pr, wybor) if czesc is None else None
    m, i3, i4 = pr.wez("etap1.json"), z["INT3*"], z["INT4*"]
    kand = Sz.kandydaci(m["a"], m["b"], pr.wag)
    if not wykonaj([lambda s=s: pr.e("robocze", i3, i4, s) for s in kand], czesc):
        return
    baza = {"INT3": pr.e("robocze", "i3-zwykle"), "INT4": pr.e("robocze", "i4-zwykle")}
    R = {}  # wszystkie zmierzone zestawy, także te z wyjmowania

    def r(s):
        if s not in R:
            R[s] = Rg.odzysk(baza | {"S": pr.e("robocze", i3, i4, s)}, "S")["najslabsze"]
        return R[s]
    for s in kand:
        r(s)
    tani, _ = Sz.wybierz(R, pr.wag)
    S = duzy = None
    if tani is not None:
        tani = Sz.wyjmuj(tani, np.add(m["a"], m["b"]), pr.wag, r)
        if Sz.miesci(tani, pr.wag, Sz.MALA):
            S = tani
        else:
            duzy = tani
    if S is None:
        S = Sz.wybierz(R, pr.wag)[1]
    if S is None:
        raise RuntimeError("żaden kandydat nie mieści się w 25% dopłaty")
    zysk = np.subtract(pr.bledy_wag(i3), pr.bledy_wag(i4))
    cena, sklad = Sz.kontrole(S, pr.wag)
    lista = lambda x: None if x is None else sorted(map(int, x))
    return zapisz_wybor(pr, wybor | {
        "S": lista(S), "R robocze S": r(S), "S osiaga prog": S == tani, "cena S": Sz.cena(S, pr.wag) / sum(pr.wag),
        "S duzy": lista(duzy), "kontrole ceny": [lista(s) for s in cena], "kontrole skladu": [lista(s) for s in sklad],
        "blad wag": lista(Sz.wedlug_bledu_wag(zysk, S, pr.wag)), "szesc": m["szesc"],
        "zmierzone": [[lista(s), v] for s, v in R.items()]})


def etap3(pr, czesc=None):
    w = pr.wez("wybor.json")
    if pr.wez("wybor.sha256.json")["SHA-256 wybor.json"] != skrot_wyboru(pr):
        raise RuntimeError("wybor.json zmienił się po zapisaniu skrótu")
    if w["droga"] == "stop":
        out = {"werdykt": "nierozstrzygnięte: na tekstach roboczych nie ma pewnej przepaści"}
        return pr.raz("wynik.json", out) if czesc is None else None
    i3, i4 = w["INT3*"], w["INT4*"]
    modele = {"INT3": ("i3-zwykle",), "INT4": ("i4-zwykle",), "INT3*": (i3,), "INT4*": (i4,)}
    modele |= {m: (m,) for m in Z.RYWALE}
    doplaty = {m: Z.doplata(m) for m in Z.RYWALE}
    if w["droga"] == "B":
        z = lambda s: (i3, i4, s)
        modele |= {"S": z(w["S"]), "blad wag": z(w["blad wag"]), "odwrotny": (i4, i3, w["S"])}
        modele |= {f"cena {j}": z(s) for j, s in enumerate(w["kontrole ceny"])}
        modele |= {f"sklad {j}": z(s) for j, s in enumerate(w["kontrole skladu"])}
        if w["S duzy"]:
            modele["S duzy"] = z(w["S duzy"])
    for m in dict.fromkeys(("i3-zwykle", "i4-zwykle", i3, i4)):
        pr.na_dysk(m)
    # ten sam model może mieć kilka nazw; liczymy go raz
    rozne = {pr.plik(pr.opis("koncowe", *a)): a for a in modele.values()}
    if not wykonaj([lambda a=a: pr.e("koncowe", *a) for a in rozne.values()], czesc):
        return
    E = {n: pr.e("koncowe", *a) for n, a in modele.items()}
    if w["droga"] == "A":
        out = Rg.werdykt_a(E, doplaty)
    else:
        nazwy = lambda p: [n for n in E if n.startswith(p + " ") and n[len(p) + 1:].isdigit()]
        out = Rg.werdykt_b(E, doplaty, w["cena S"], nazwy("cena"), nazwy("sklad"), w["blad wag"] == w["S"], w["szesc"])
    return pr.raz("wynik.json", out | {"SHA-256 wybor.json": skrot_wyboru(pr),
                                       "srednie": {n: {r: float(v.mean()) for r, v in d.items()} for n, d in E.items()}})


KROKI = {"odtworz": odtworz, "etap0": etap0, "etap1": etap1, "etap2": etap2, "etap3": etap3}


def pliki():
    return sorted([*TU.glob("*.py"), *(TU / "testy").glob("*.py"), TU / "PLAN.md"])


def skroty():
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(TU).as_posix()}\n" for p in pliki())


def sprawdz_zamrozenie():
    p = TU / "SKROTY.sha256"
    if not p.exists():
        raise SystemExit("Plan i kod nie są zamrożone (brak SKROTY.sha256). Nic nie uruchamiam.")
    if p.read_text("utf8") != skroty():
        raise SystemExit("Pliki różnią się od zamrożonych. Nic nie uruchamiam.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("krok", choices=["wagi", *KROKI])
    p.add_argument("katalog", type=Path)
    p.add_argument("--czesc", type=lambda s: tuple(map(int, s.split("/"))))
    a = p.parse_args(argv)
    if a.czesc and not (len(a.czesc) == 2 and 0 <= a.czesc[0] < a.czesc[1]):
        p.error("--czesc ma postać 0/2")
    sprawdz_zamrozenie()
    dokl = a.katalog / "dokladne"
    start = Praca(a.katalog, None, {})
    start.raz("start.json", {"skroty": sha256(skroty().encode()).hexdigest(), "teksty": T.SKROT})
    if a.krok == "wagi":
        h = sha256()
        with ONNX.open("rb") as f:
            while b := f.read(1 << 24):
                h.update(b)
        if h.hexdigest() != ONNX_SHA:
            raise SystemExit("inny plik modelu niż w planie")
        M.eksport(ONNX, dokl)
        return
    teksty, zapis = T.wczytaj()
    if T.skrot(teksty) != T.SKROT:
        raise SystemExit("inne teksty niż w planie")
    rodz = {"oasst1_fresh30": "rozmowy", "stdlib_fresh40": "kod"}
    teksty["odtworzenie"] = [(rodz[c], k, y) for k, (c, y, _) in zapis.items() if c in rodz]
    pr = Praca(a.katalog, M.Model(dokl), teksty)
    d = {"znane3": {k: m for k, (_, _, m) in zapis.items()}} if a.krok == "odtworz" else {}
    out = KROKI[a.krok](pr, a.czesc, **d)
    if out:
        print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
