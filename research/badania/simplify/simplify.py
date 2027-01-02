"""simplify: usuń powtórki z sum w programie AIM bez zmiany choćby jednego bitu wyniku.

Użycie: simplify.py PROGRAM.aim WYNIK.aim [--bez-mnozen]
Każdą wagę rozbija na potęgi dwójki, a parę składników, która wraca w wielu sumach, liczy raz.
Drugi sposób zostawia mnożenia i tylko łączy składniki o tej samej wadze: 5·a + 5·b = 5·(a + b).
Wybiera zapis z najmniejszą liczbą działań i odmawia, gdy żaden nie jest krótszy od oryginału.
Z --bez-mnozen wybiera najkrótszy zapis bez prawdziwych mnożeń, nawet gdy działań przybywa.
Zanim cokolwiek zapisze, osobny program dowod.py musi potwierdzić zgodność dla wszystkich wejść.
"""
import ast
import heapq
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

PRZEDROSTEK = "wsp"  # nazwy wspólnych fragmentów: wsp0, wsp1, …


class Odmowa(ValueError):
    pass


@dataclass
class Suma:
    nazwa: str
    wagi: dict      # nazwa liczby -> waga
    stala: int
    owoc: str       # co dzieje się z sumą, np. "prog({}) / 167"


@dataclass
class Fragment:
    """a·2^i ± b·2^j. Zapas dodajemy tylko wtedy, gdy wynik może być ujemny, a potem jest mnożony."""
    a: object
    i: int
    b: object
    j: int
    znak: int
    zapas: int = 0


@dataclass
class Uproszczenie:
    fragmenty: list = field(default_factory=list)
    wiersze: list = field(default_factory=list)   # dla każdej sumy {(liczba, przesunięcie): ±1}
    stale: list = field(default_factory=list)


def czytaj(tekst):
    """Podziel program na sumy i resztę przepisywaną dosłownie. Zwraca (części, granice liczb)."""
    linie, czesci, i, w_ramce = tekst.split("\n"), [], 0, False
    while i < len(linie):
        l = linie[i]
        w_ramce |= l.startswith("frame ")
        m = re.fullmatch(r"    let ([A-Za-z_]\w*) = (.*)", l) if w_ramce else None
        if not m:
            czesci.append(l)
            i += 1
            continue
        k = i + 1
        while k < len(linie) and linie[k].startswith("        "):
            k += 1
        blok = "\n".join(linie[i:k])
        prawa = " ".join([m[2], *(x.strip() for x in linie[i + 1:k])])
        czesci.append(suma(m[1], prawa) or blok)
        i = k
    return czesci


def suma(nazwa, prawa):
    if "#" in prawa or '"' in prawa:
        return None
    m = re.fullmatch(r"prog\((.*)\)( / \d+)?", prawa)
    owoc, srodek = (f"prog({{}}){m[2] or ''}", m[1]) if m else ("{}", prawa)
    try:
        w, c = liniowo(ast.parse(srodek, mode="eval").body)
    except (SyntaxError, Odmowa):
        return None
    w = {k: v for k, v in w.items() if v}
    return Suma(nazwa, w, c, owoc) if len(w) > 1 else None


def liniowo(n):
    if isinstance(n, ast.Constant) and type(n.value) is int:
        return {}, n.value
    if isinstance(n, ast.Name) or isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant):
        return {ast.unparse(n): 1}, 0
    if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult)):
        (a, c), (b, d) = liniowo(n.left), liniowo(n.right)
        if isinstance(n.op, ast.Mult):
            if a and b:
                raise Odmowa("iloczyn dwóch zmiennych")
            if a:
                a, c, b, d = b, d, a, c
            return {k: v * c for k, v in b.items()}, c * d
        z = 1 if isinstance(n.op, ast.Add) else -1
        return {k: a.get(k, 0) + z * b.get(k, 0) for k in (*a, *(k for k in b if k not in a))}, c + z * d
    raise Odmowa("to nie jest suma")


def potegi(w, oszczednie):
    """Waga jako suma ±2^s. Oszczędnie: 7 = 8 − 1 zamiast 4 + 2 + 1."""
    out, s, z, w = [], 0, 1 if w > 0 else -1, abs(w)
    while w:
        if w & 1:
            c = 2 - (w & 3) if oszczednie else 1
            out.append((s, z * c))
            w -= c
        w >>= 1
        s += 1
    return out


def klucz(p, q):
    """Wzór pary składników niezależny od wspólnego przesunięcia i znaku. Zwraca (wzór, przesunięcie, znak)."""
    (a, i, y), (b, j, z) = sorted((p, q))
    m = min(i, j)
    return (a, i - m, b, j - m, y * z), m, y


def roznice(kolumny, odejmuj):
    """Policz kolumnę jako inną kolumnę plus poprawka: x_a·K_a + x_b·K_b = (x_a + x_b)·K_a + x_b·(K_b − K_a).

    Najkrótsze drzewo połączeń (Prim). Zwraca {kolumna: (rodzic, znak)} dla tych, którym to się opłaca.
    """
    cyfr = lambda v: (abs(v) ^ 3 * abs(v)).bit_count()  # ile potęg dwójki ma oszczędny zapis
    n = list(kolumny)
    ile = {k: sum(map(cyfr, kolumny[k])) for k in n}
    najl = {k: (ile[k], 0, None, 1) for k in n}
    poza, rodzic = dict.fromkeys(n), {}
    while poza:
        k = min(poza, key=lambda q: najl[q][:2])
        del poza[k]
        if najl[k][2] is not None:
            rodzic[k] = najl[k][2:]
        for q in poza:
            if abs(ile[q] - ile[k]) + 1 >= najl[q][0]:
                continue  # poprawka ma co najmniej tyle cyfr, ile wynosi różnica ich liczby
            for z in (1, -1) if odejmuj else (1,):
                d = 1 + sum(cyfr(a - z * b) for a, b in zip(kolumny[q], kolumny[k]))
                if d < najl[q][0]:
                    najl[q] = d, 1, k, z
    return rodzic


def uprosc(sumy, oszczednie=True, odejmuj=True, min_powtorek=2, z_roznicami=False):
    """Zachłannie: najczęstszą parę policz raz i podstaw wszędzie. Liczby mają numery, nowe dostają kolejne."""
    nazwy = {n: k for k, n in enumerate(dict.fromkeys(n for s in sumy for n in s.wagi))}
    wagi, frag = [{nazwy[n]: v for n, v in x.wagi.items()} for x in sumy], []
    if z_roznicami:
        kol = {k: [w.get(k, 0) for w in wagi] for k in nazwy.values()}
        rodzic, zlozone = roznice(kol, odejmuj), {k: k for k in kol}
        for k in reversed(rodzic):  # od liści: dziecko jest już złożone, zanim trafi do rodzica
            r, z = rodzic[k]
            frag.append(Fragment(zlozone[r], 0, zlozone[k], 0, z))
            zlozone[r] = len(nazwy) + len(frag) - 1
        nowe = {k: kol[k] if k not in rodzic else [a - rodzic[k][1] * b for a, b in zip(kol[k], kol[rodzic[k][0]])] for k in kol}
        wagi = [{zlozone[k]: v[r] for k, v in nowe.items() if v[r]} for r in range(len(sumy))]
    w = [{(n, s): z for n, v in x.items() for s, z in potegi(v, oszczednie)} for x in wagi]
    ile, gdzie, kopiec = Counter(), defaultdict(set), []
    wolno = lambda k: odejmuj or k[4] > 0

    def zmien(r, t, o):
        for u, z in w[r].items():
            k = klucz((*t, w[r][t]), (*u, z))[0] if u != t else None
            if k and wolno(k):
                ile[k] += o
                if o > 0:
                    gdzie[k].add(r)
                    if ile[k] >= min_powtorek:
                        heapq.heappush(kopiec, (-ile[k], k))

    for r in range(len(w)):
        t = sorted(w[r].items())
        for i, (p, y) in enumerate(t):
            for q, z in t[:i]:
                k = klucz((*p, y), (*q, z))[0]
                if wolno(k):
                    ile[k] += 1
                    gdzie[k].add(r)
    kopiec = [(-n, k) for k, n in ile.items() if n >= min_powtorek]
    heapq.heapify(kopiec)
    while kopiec:
        n, k = heapq.heappop(kopiec)
        if ile[k] != -n:
            if ile[k] >= min_powtorek and ile[k] < -n:
                heapq.heappush(kopiec, (-ile[k], k))
            continue
        a, i, b, j, zn = k
        miejsca = []
        for r in sorted(gdzie[k]):
            zajete = set()
            for (x, s), z in sorted(w[r].items()):
                p, q = (x, s), (b, s - i + j)
                if x == a and s >= i and p != q and not {p, q} & zajete and w[r].get(q) == z * zn:
                    zajete |= {p, q}
                    miejsca.append((r, p, q, s - i, z))
        if len(miejsca) < min_powtorek:  # pary zachodziły na siebie, np. x + 2x + 4x
            ile[k] = 0
            continue
        nr = len(nazwy) + len(frag)
        frag.append(Fragment(a, i, b, j, zn))
        for r, p, q, s, z in miejsca:
            for t in (p, q):
                zmien(r, t, -1)
                del w[r][t]
            w[r][nr, s] = z
            zmien(r, (nr, s), 1)
        ile[k] = 0
    odwrotnie = list(nazwy)
    nazwa = lambda x: odwrotnie[x] if x < len(odwrotnie) else f"{PRZEDROSTEK}{x - len(odwrotnie)}"
    return Uproszczenie([Fragment(nazwa(f.a), f.i, nazwa(f.b), f.j, f.znak) for f in frag],
                        [{(nazwa(x), s): z for (x, s), z in r.items()} for r in w], [s.stala for s in sumy])


def plaszczyzny(sumy, oszczednie, z_roznicami=False):
    """Każdą sumę dzieli na części mnożone przez tę samą potęgę dwójki: Σ w·x = Σ_s 2^s·(±x_a ±x_b …).

    Wspólnych par szuka tylko wewnątrz nawiasów, już bez przesunięć. Przesunięcie płacimy raz na nawias, a nie raz na parę.
    """
    czesci, skad = [], []
    for r, x in enumerate(sumy):
        g = defaultdict(dict)
        for n, v in x.wagi.items():
            for s, znak in potegi(v, oszczednie):
                g[s][n] = znak
        for s, wagi in g.items():
            czesci.append(Suma("", wagi, 0, "{}"))
            skad.append((r, s))
    u = uprosc(czesci, z_roznicami=z_roznicami)
    wiersze, gotowe = [{} for _ in sumy], {}
    for (r, s), w in zip(skad, u.wiersze):
        t = sorted(w.items(), key=lambda t: (-t[1], str(t[0])))  # od dodatnich, żeby nawias nie zaczynał się minusem
        znak = 1
        if t[0][1] < 0:
            t, znak = [(k, -y) for k, y in t], -1
        k = t[0][0]
        for q, y in t[1:]:
            if (k, q, y) not in gotowe:
                u.fragmenty.append(Fragment(*k, *q, y))
                gotowe[k, q, y] = f"{PRZEDROSTEK}{len(u.fragmenty) - 1}", 0
            k = gotowe[k, q, y]
        k = k[0], k[1] + s
        # dwie części jednej sumy mogą być tą samą liczbą: przy tej samej potędze łączymy je w jedną
        while k in wiersze[r]:
            stary = wiersze[r].pop(k)
            if stary != znak:
                break
            k = k[0], k[1] + 1
        else:
            wiersze[r][k] = znak
    return Uproszczenie(u.fragmenty, wiersze, [x.stala for x in sumy])


def zrodla(sumy):
    """Największe wartości bajtów wejścia. Pozostałe liczby muszą być wynikami progów z wcześniejszych sum."""
    g, progi = {}, set()
    for s in sumy:
        for n in s.wagi:
            if re.fullmatch(r"\w+\.\w+\[\d+\]", n):
                g[n] = 255
            elif n not in progi:
                raise Odmowa(f"nie znam zakresu liczby {n}")
        if s.owoc != "{}":
            progi.add(s.nazwa)
    return g


def razy(n, s):
    return f"{n} * {1 << s}" if s else n


def zapisz(czesci, u, g):
    """Każdy fragment trafia tuż przed pierwszą sumę, która go potrzebuje.

    AIM nie mnoży liczb, które mogą być ujemne. Do takiej różnicy dodajemy zapas, a w sumach odejmujemy
    go z powrotem. Zakresy liczymy tak jak AIM, czyli z nowego zapisu: bywają szersze niż w starym.
    """
    g, kor = {n: (0, v) for n, v in g.items()}, {}  # (najmniej, najwięcej) i nadmiar wniesiony przez zapasy
    mnozone = {n for w in u.wiersze for n, s in w if s} | {n for f in u.fragmenty for n, s in ((f.a, f.i), (f.b, f.j)) if s}
    zakres = lambda lista: tuple(sum(z * (g[n][(k + (z < 0)) % 2] << s) for n, s, z in lista) for k in (0, 1))
    frag, gotowe, out, r = {f"{PRZEDROSTEK}{k}": f for k, f in enumerate(u.fragmenty)}, set(), [], 0

    def dodaj(n):
        stos = [n]
        while stos:
            x = stos[-1]
            if x not in frag or x in gotowe:
                stos.pop()
                continue
            f = frag[x]
            brak = [y for y in (f.a, f.b) if y in frag and y not in gotowe]
            if brak:
                stos += brak
                continue
            p, q = razy(f.a, f.i), razy(f.b, f.j)
            lo, hi = zakres([(f.a, f.i, 1), (f.b, f.j, f.znak)])
            f.zapas = max(0, -lo) if x in mnozone else 0
            g[x] = lo + f.zapas, hi + f.zapas
            kor[x] = f.zapas + (kor.get(f.a, 0) << f.i) + f.znak * (kor.get(f.b, 0) << f.j)
            out.append(f"    let {x} = " + p + (f" + {f.zapas}" if f.zapas else "") + (" + " if f.znak > 0 else " - ") + q)
            gotowe.add(stos.pop())

    for c in czesci:
        if not isinstance(c, Suma):
            out.append(c)
            continue
        w, stala = u.wiersze[r], u.stale[r]
        r += 1
        for n, _ in sorted(w, key=lambda t: (len(t[0]), t[0])):
            dodaj(n)
        stala -= sum(z * (kor.get(n, 0) << s) for (n, s), z in w.items())
        lo, hi = zakres([(n, s, z) for (n, s), z in w.items()])
        m = re.fullmatch(r"prog\(\{\}\)(?: / (\d+))?", c.owoc)
        if m:
            # tak liczy to AIM: abs nie wie, że warunek n > 0 odrzucił liczby ujemne
            g[c.nazwa] = 0, max(hi + stala, -lo - stala, 0) // int(m[1] or 1)
        cz = [("+", str(stala))] if stala > 0 else []
        for znak, z in (("+", 1), ("-", -1)):
            grupy = defaultdict(list)
            for (n, s), y in w.items():
                if y == z:
                    grupy[s].append(n)
            for s, lista in sorted(grupy.items()):
                if s and len(lista) > 1:
                    cz.append((znak, f"({' + '.join(lista)}) * {1 << s}"))
                else:
                    cz += [(znak, razy(n, s)) for n in lista]
        out += zawin(f"    let {c.nazwa} = ", c.owoc.format(zlacz(cz, stala)))
    return "\n".join(out)


def grupuj(czesci):
    out = []
    for c in czesci:
        if not isinstance(c, Suma):
            out.append(c)
            continue
        grupy = defaultdict(list)
        for n, v in c.wagi.items():
            grupy[v].append(n)
        cz = [("+", str(c.stala))] if c.stala > 0 else []
        for v, lista in sorted(grupy.items(), key=lambda g: g[0] < 0):
            x = f"({' + '.join(lista)})" if len(lista) > 1 and abs(v) > 1 else None
            cz += [("+" if v > 0 else "-", (y if abs(v) == 1 else f"{y} * {abs(v)}")) for y in ([x] if x else lista)]
        out += zawin(f"    let {c.nazwa} = ", c.owoc.format(zlacz(cz, c.stala)))
    return "\n".join(out)


def zlacz(cz, stala):
    if stala < 0:
        cz.append(("-", str(-stala)))
    if cz[0][0] == "-":
        cz.insert(0, ("+", "0"))
    return " ".join([cz[0][1], *(f"{a} {b}" for a, b in cz[1:])])


def zawin(poczatek, tekst, szer=110):
    linie, l = [], poczatek
    for x in re.split(r" (?=[+-] )", tekst):
        if len(l) + len(x) + 1 > szer and l.strip():
            linie.append(l)
            l = "        " + x
        else:
            l += x if l == poczatek else " " + x
    return [*linie, l]


def policz(tekst):
    """Ile działań jest w ramce: (mnożenia prawdziwe, mnożenia przez potęgę 2, dodawania i odejmowania)."""
    kod = re.sub(r"#.*", "", tekst[tekst.index("\nframe "):])
    razy = [int(a or b) for a, b in re.findall(r"\* (\d+)|\b(\d+) \* (?!\d)", kod)]
    potegi2 = sum(x & (x - 1) == 0 for x in razy)
    return len(razy) - potegi2, potegi2, len(re.findall(r" [+-] ", kod))


def upraszczaj(tekst, bez_mnozen=False):
    """Najkrótszy z kilkunastu zapisów. Zwraca (nowy program, liczby działań wszystkich prób)."""
    if re.search(rf"\b{PRZEDROSTEK}\d", tekst):
        raise Odmowa(f"program używa już nazw {PRZEDROSTEK}0, {PRZEDROSTEK}1, …")
    czesci = czytaj(tekst)
    sumy = [c for c in czesci if isinstance(c, Suma)]
    if not sumy:
        raise Odmowa("nie znalazłem sum do uproszczenia")
    g, proby = zrodla(sumy), {} if bez_mnozen else {("z mnożeniami", "grupy"): grupuj(czesci)}
    for osz in (True, False):
        for odejmuj in (True, False):
            for kol in (False, True):
                nowy = zapisz(czesci, uprosc(sumy, osz, odejmuj, z_roznicami=kol), g)
                proby["oszczędnie" if osz else "dwójkowo", "z odejmowaniem" if odejmuj else "same sumy",
                      "poprawki kolumn" if kol else "wprost"] = nowy
        for kol in (False, True):
            proby["oszczędnie" if osz else "dwójkowo", "płaszczyzny", "poprawki kolumn" if kol else "wprost"] = zapisz(
                czesci, plaszczyzny(sumy, osz, kol), g)
    naj = min(proby, key=lambda k: sum(policz(proby[k])))
    if not bez_mnozen and sum(policz(proby[naj])) >= sum(policz(tekst)):
        raise Odmowa("nie znalazłem krótszego zapisu")
    return proby[naj], {k: policz(v) for k, v in proby.items()}


if __name__ == "__main__":
    import dowod
    arg = [a for a in sys.argv[1:] if a != "--bez-mnozen"]
    if len(arg) != 2:
        sys.exit(__doc__)
    stary = Path(arg[0]).read_bytes().decode("utf-8")
    try:
        nowy, proby = upraszczaj(stary, len(arg) < len(sys.argv) - 1)
        dowod.sprawdz(stary, nowy)
    except (Odmowa, dowod.Niezgodne) as e:
        sys.exit(f"Odmowa: {e}")
    Path(arg[1]).write_text(nowy, encoding="utf-8", newline="\n")
    print("działań (mnożenia, przesunięcia, dodawania): było", policz(stary), "jest", policz(nowy))
    print("zgodność udowodniona dla wszystkich wejść")
