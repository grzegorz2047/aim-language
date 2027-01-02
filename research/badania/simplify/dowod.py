"""dowod: czy dwa programy AIM liczą to samo dla KAŻDEGO wejścia? Nie korzysta z kodu simplify.py.

Użycie: dowod.py STARY.aim NOWY.aim
1. Przyjmuje tylko prosty zapis: jeden rekord z bajtami, jedna ramka, a w niej wiersze let, print i komentarze.
   Wszystko inne odrzuca, bo mogłoby znaczyć dla AIM coś innego niż dla tego programu.
2. Poza `let` tekst musi być identyczny co do znaku. Każde stare `let` musi zostać w tej samej kolejności,
   a po rozwinięciu nowych fragmentów dać te same wagi.
3. Oba programy musi przyjąć kompilator AIM. To on sprawdza, czy każdy wynik pośredni mieści się w liczbach AIM.
"""
import re
import sys
from pathlib import Path

PROG = "immutable fn prog(n: i32) -> u31 { return if n > 0 { abs(n) } else { 0 } }"
ZNAK = re.compile(r" *(?:([0-9]+)|([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+\[[0-9]+\])?)|([-+*(),]))")
SLOWA = {"let", "true", "false", "if", "else", "for", "in", "input", "print", "emit", "frame", "record", "output",
         "prog", "abs", "max", "min", "sum"}
ATOM = r"(?:[0-9]+|[A-Za-z_][A-Za-z0-9_]*)"
WYBOR = re.compile(rf"if {ATOM} [<>] {ATOM} \{{ {ATOM} \}} else \{{ {ATOM} \}}|(?:max|min)\({ATOM}, {ATOM}\)")
NAWIASOW = 50


class Niezgodne(ValueError):
    pass


def wymagaj(warunek, tekst):
    if not warunek:
        raise Niezgodne(tekst)


def czytaj(tekst):
    """(początek, wiersze ramki bez let, lista (nazwa, wyrażenie), dozwolone bajty wejścia)."""
    wymagaj(all(z == "\n" or z.isprintable() for z in tekst), "nietypowe znaki w pliku")
    linie = tekst.rstrip("\n").split("\n")
    ramki = [i for i, l in enumerate(linie) if l.startswith("frame ")]
    wymagaj(len(ramki) == 1, "program musi mieć dokładnie jedną ramkę")
    poczatek, r = linie[:ramki[0] + 1], linie[ramki[0] + 1:]
    kod = [l for l in poczatek if l and not l.startswith("#")]
    pole = r"(\w+): \[u8; ([0-9]+)\]"
    rek = re.fullmatch(rf"record (\w+) \{{ ({pole}(?:, {pole})*) \}}", kod[0])
    ram = re.fullmatch(r"frame (\w+): (\w+) output [0-9]+ \{", kod[-1])
    wymagaj(rek and ram and rek[1] == ram[2] and kod[1:-1] in ([], [PROG]), "nieznana część przed ramką")
    bajty = {f"{ram[1]}.{p}[{i}]" for p, n in re.findall(pole, rek[2]) for i in range(int(n))}
    wymagaj(r and r[-1] == "}", "ramka musi się kończyć wierszem }")
    reszta, lety, w_let = [], [], False
    for l in r[:-1]:
        if w_let and re.match(r" {8}", l):
            wymagaj(not re.search(r"[#\"]", l), "komentarz albo napis w środku let")
            lety[-1][1] += " " + l.strip()
            continue
        m = re.fullmatch(r" {4}let ([A-Za-z_][A-Za-z0-9_]*) = ([^#\"]*)", l)
        w_let = bool(m)
        if m:
            wymagaj(m[1] not in SLOWA | {ram[1], ram[2]}, f"zajęta nazwa {m[1]}")
            wymagaj(m[1] not in (n for n, _ in lety), f"nazwa {m[1]} pojawia się dwa razy")
            lety.append([m[1], m[2].strip()])
            reszta.append(None)
        else:
            wymagaj(not l.strip() or re.match(r" {4}(#|print )", l), f"nie rozumiem wiersza: {l[:60]!r}")
            reszta.append(l)
    wymagaj(len(kod) == 3 or not any("prog" in w for _, w in lety), "brak funkcji prog")
    return poczatek, reszta, lety, bajty


class Licz:
    """Rozwija wyrażenie do (wagi przy liczbach źródłowych, stała)."""

    def __init__(self, tekst, znane):
        self.t, self.znane, self.i, self.nawiasy, p = [], znane, 0, 0, 0
        while p < len(tekst):
            m = ZNAK.match(tekst, p)
            wymagaj(m, f"nie rozumiem: {tekst[p:p + 30]!r}")
            self.t.append(int(m[1]) if m[1] else m[2] or m[3])
            p = m.end()

    def patrz(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def bierz(self, co=None):
        x = self.patrz()
        wymagaj(x is not None and (co is None or x == co), f"oczekiwałem {co!r}, jest {x!r}")
        self.i += 1
        return x

    def calosc(self):
        a = self.suma()
        wymagaj(self.patrz() is None, "coś zostało na końcu")
        return {n: v for n, v in a[0].items() if v}, a[1]

    def suma(self):
        a = self.iloczyn()
        while self.patrz() in ("+", "-"):
            z = 1 if self.bierz() == "+" else -1
            b = self.iloczyn()
            a = {n: a[0].get(n, 0) + z * b[0].get(n, 0) for n in {**a[0], **b[0]}}, a[1] + z * b[1]
        return a

    def iloczyn(self):
        a = self.liczba()
        while self.patrz() == "*":
            self.bierz()
            b = self.liczba()
            wymagaj(not a[0] or not b[0], "iloczyn dwóch zmiennych")
            if a[0]:
                a, b = b, a
            a = {n: v * a[1] for n, v in b[0].items()}, a[1] * b[1]
        return a

    def liczba(self):
        x = self.bierz()
        if type(x) is int:
            return {}, x
        if x == "(":
            self.nawiasy += 1
            wymagaj(self.nawiasy <= NAWIASOW, "za dużo nawiasów")
            a = self.suma()
            self.bierz(")")
            self.nawiasy -= 1
            return a
        wymagaj(x in self.znane, f"nieznana nazwa {x!r}")
        return self.znane[x]


def rozwin(lety, bajty, stare=None):
    """{nazwa: postać}: ("suma", wagi, stała, dzielnik progu albo None) lub ("tekst", wyrażenie)."""
    znane, out = {b: ({b: 1}, 0) for b in bajty}, {}
    for nazwa, w in lety:
        m = re.fullmatch(r"prog\((.*)\)(?: / ([0-9]+))?", w)
        nowa = stare is not None and nazwa not in stare
        try:
            wagi, stala = Licz(m[1] if m else w, znane).calosc()
            postac = "suma", wagi, stala, int(m[2] or 1) if m else None
        except Niezgodne:
            if nowa or stare is not None and stare[nazwa][0] == "suma":
                raise
            wymagaj(WYBOR.fullmatch(w), f"nie rozumiem wartości {nazwa}: {w[:60]!r}")
            postac = "tekst", w  # wybór większej liczby musi zostać dosłownie taki sam
        wymagaj(not (nowa and m), "próg w nowym fragmencie")
        # starych wartości nie rozwijamy, bo porównujemy je osobno, każdą po kolei
        znane[nazwa] = (wagi, stala) if nowa else ({nazwa: 1}, 0)
        out[nazwa] = postac
    return out


def sprawdz(stary, nowy, w_aim=True):
    """Zwraca (ile starych wartości, ile nowych fragmentów) albo zgłasza Niezgodne."""
    (p1, r1, l1, bajty), (p2, r2, l2, _) = czytaj(stary), czytaj(nowy)
    wymagaj(p1 == p2, "zmieniła się część przed ramką")
    a = rozwin(l1, bajty)
    b = rozwin(l2, bajty, a)
    nowe = set(b) - set(a)
    kolejka = iter(l1)
    szkielet = [(x, next(kolejka)[0] if x is None else None) for x in r1]
    kolejka = iter(l2)
    nowy_szkielet = [(x, next(kolejka)[0] if x is None else None) for x in r2]
    wymagaj(szkielet == [x for x in nowy_szkielet if x[1] not in nowe], "zmienił się układ programu")
    for n in a:
        wymagaj(a[n] == b[n], f"{n} liczy co innego")
    doslownie = " ".join([x for x in r1 if x is not None] + [p[1] for p in a.values() if p[0] == "tekst"])
    wymagaj(not nowe & set(re.findall(r"\w+", doslownie)), "nowa nazwa użyta poza sumą")
    if w_aim:
        kompiluj(stary, "stary")
        kompiluj(nowy, "nowy")
    return len(a), len(nowe)


def kompiluj(tekst, ktory="ten"):
    aim = str(Path(__file__).resolve().parents[2])
    if aim not in sys.path:
        sys.path.append(aim)
    from aim_lang.records.source import compile_record
    try:
        return compile_record(tekst)[1]
    except ValueError as e:
        raise Niezgodne(f"AIM nie przyjmuje programu ({ktory}): {e}") from e


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    try:
        ile, nowe = sprawdz(*(Path(p).read_bytes().decode("utf-8") for p in sys.argv[1:]))
    except Niezgodne as e:
        sys.exit(f"NIE UDOWODNIONO: {e}")
    print(f"TAKI SAM WYNIK dla każdego wejścia: {ile} starych wartości, {nowe} nowych fragmentów")
