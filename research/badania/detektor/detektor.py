"""Detektor porządku w wagach. Metoda i jej granice: PLAN.md. Ten plik nie czyta żadnych plików.

Założenie: przy ustalonych wielkościach wag każda współrzędna każdego kawałka ma własny, niezależny znak ±.
Alarm obala to założenie. Może je obalić także kierunek wspólny dla wszystkich kawałków, bez związku między tymi dwoma,
dlatego przygotuj(..., wspolne=True) usuwa najpierw to, co wspólne dla całego rodzaju macierzy.
Dla sumy S = Σ ±a_i zachodzi wtedy P(|S| ≥ z·√Σa_i²) ≤ 2·exp(−z²/2) przy dowolnych a_i (Hoeffding).
Każdy sprawdzian sprowadza się do takiej sumy, a próg uwzględnia liczbę wszystkich sprawdzeń.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

ALFA = .01      # szansa choć jednego fałszywego alarmu w całym przebiegu
RODZINY = ("wynik głowic", "uwaga głowic", "neurony", "kopiowanie", "dopasowanie", "połączenia", "składniki")
MIN_SREDNIA_NEURONU = .3  # średnie podobieństwo trzech wektorów, od którego parę w ogóle liczymy
ILE_SKLADNIKOW = 32
LISTA_NEURONOW = 5000  # tyle najsilniejszych par zapamiętujemy, a liczymy wszystkie
PROGI_SILY = (.3, .7)  # wyraźna, mocna


@dataclass(frozen=True)
class Wymiary:
    L: int = 30
    H: int = 9
    KV: int = 3
    DH: int = 64

    @property
    def D(self):
        return self.H * self.DH

    @property
    def G(self):
        return self.H // self.KV  # głowic w grupie ze wspólnym K i V


@dataclass
class Kawalki:
    """Wagi po usunięciu dowolności zapisu, której model nie widzi."""
    wym: Wymiary
    V: np.ndarray    # [L·KV, DH, D], wiersze ortonormalne
    O: np.ndarray    # [L·H, D, DH]; działanie głowicy to O @ V jej grupy
    Q: np.ndarray    # [L·H, DH/2, D], zespolone: jedna płaszczyzna obrotu na wiersz
    K: np.ndarray    # [L·KV, DH/2, D], zespolone
    bramka: np.ndarray  # [L, M, D]
    wzmoc: np.ndarray   # [L, M, D], długość 1
    zapis: np.ndarray   # [L, M, D], długość 1
    sila: np.ndarray    # [L, M], iloczyn długości wzmocnienia i zapisu


@dataclass
class Wynik:
    znaleziska: dict = field(default_factory=dict)  # rodzina -> lista (a, b, z albo log10 p, siła)
    sprawdzen: dict = field(default_factory=dict)
    ile: dict = field(default_factory=dict)         # rodzina -> liczniki; lista neuronów bywa skrócona, liczniki nigdy
    dodatnie: dict = field(default_factory=dict)    # proste głowice: jaka część działania ma wspólny znak, od −1 do 1


class Licznik:
    """Liczy pary o sile od 0,3 i od 0,7 bez ich pamiętania: ile par, ujemnych, różnych części i oddzielnych grup.

    Jedna część powtórzona k razy daje k(k−1)/2 par, ale jedną grupę."""
    def __init__(self, n):
        self.alarmow, self.par, self.ujemnych = 0, dict.fromkeys(PROGI_SILY, 0), dict.fromkeys(PROGI_SILY, 0)
        self.szef = {p: np.arange(n) for p in PROGI_SILY}
        self.byl = {p: np.zeros(n, bool) for p in PROGI_SILY}

    def dodaj(self, a, b, s):
        self.alarmow += len(s)
        for p in PROGI_SILY:
            x, y, szef = a[np.abs(s) >= p], b[np.abs(s) >= p], self.szef[p]
            self.par[p] += len(x)
            self.ujemnych[p] += int((s <= -p).sum())
            self.byl[p][x] = self.byl[p][y] = True
            while (inne := szef[x] != szef[y]).any():
                u, v = szef[x][inne], szef[y][inne]
                np.minimum.at(szef, np.maximum(u, v), np.minimum(u, v))
                while not np.array_equal(dalej := szef[szef], szef):
                    szef[:] = dalej

    def wynik(self):
        return {"alarmów": self.alarmow} | {f"od {p}": {"par": self.par[p], "ujemnych": self.ujemnych[p], "różnych": int(self.byl[p].sum()),
                                                       "grup": len(np.unique(self.szef[p][self.byl[p]]))} for p in PROGI_SILY}


def policz(wyn, r, n):
    x, licz = np.array([(a, b, s) for a, b, _, s in wyn.znaleziska[r]], float).reshape(-1, 3), Licznik(n)
    licz.dodaj(x[:, 0].astype(int), x[:, 1].astype(int), x[:, 2])
    wyn.ile[r] = licz.wynik()


def jednostkowe(x):
    n = np.sqrt((x * x).sum(-1))
    return x / np.where(n > 0, n, 1)[..., None], n


def kanon(warstwy, normy, wym, typ, mno):
    """warstwy[l]: q, k, v, o, g, u, dn w układzie [wyjście, wejście]; normy[2l], normy[2l+1]: mnożniki norm.

    mno[rodzaj] to mnożnik współrzędnych modelu: wektor albo macierz D×D."""
    mno = {p: np.asarray(m, typ) for p, m in mno.items()}
    raz = lambda x, p: x * mno[p] if mno[p].ndim == 1 else x @ mno[p]
    V, O, Q, K, B, W, Z, S = [], [], [], [], [], [], [], []
    h = wym.DH // 2
    for l, w in enumerate(warstwy):
        if not all(np.isfinite(x).all() for x in (*w.values(), *normy[2 * l:2 * l + 2])):
            raise ValueError(f"warstwa {l}: waga nie jest liczbą skończoną")
        na, nm = (np.asarray(n, typ) for n in normy[2 * l:2 * l + 2])
        q = raz(np.asarray(w["q"], typ) * na, "q").reshape(wym.H, wym.DH, -1)
        k = raz(np.asarray(w["k"], typ) * na, "k").reshape(wym.KV, wym.DH, -1)
        v = raz(np.asarray(w["v"], typ) * na, "v").reshape(wym.KV, wym.DH, -1)
        o = raz(np.asarray(w["o"], typ).T, "o").T.reshape(-1, wym.H, wym.DH).transpose(1, 0, 2)
        for g in range(wym.KV):
            moje = range(g * wym.G, (g + 1) * wym.G)
            # V → T·V, O → O·T⁻¹ nic nie zmienia, więc V zapisujemy w bazie ortonormalnej
            a, s, vt = np.linalg.svd(v[g], full_matrices=False)
            zywe = s > s.max() * 1e-6 if s.max() > 0 else s > 0
            V.append(vt * zywe[:, None])
            O += [o[i] @ (a * (s * zywe)) for i in moje]
            # w jednej płaszczyźnie q → q/c, k → c·k nic nie zmienia, więc wyrównujemy długości
            kz, qz = k[g, :h] + 1j * k[g, h:], [q[i, :h] + 1j * q[i, h:] for i in moje]
            nk = np.sqrt((np.abs(kz) ** 2).sum(-1))
            nq = np.sqrt(sum((np.abs(x) ** 2).sum(-1) for x in qz))
            c = np.sqrt(np.divide(nq, nk, out=np.ones_like(nk), where=(nk > 0) & (nq > 0)))[:, None]
            K.append(kz * c)
            Q += [x / c for x in qz]
        u, nu = jednostkowe(raz(np.asarray(w["u"], typ) * nm, "u"))
        d, nd = jednostkowe(raz(np.asarray(w["dn"], typ).T, "dn"))
        B.append(raz(np.asarray(w["g"], typ) * nm, "g"))
        W.append(u)
        Z.append(d)
        S.append(nu * nd)
    return Kawalki(wym, *map(np.stack, (V, O, Q, K, B, W, Z, S)))


def rzeczywiste(x):
    return np.concatenate([x.real, x.imag], 1)


def macierze(kaw):
    """Rodzaj -> [ile, wiersze, D]. Energia wierszy to energia, z jaką kawałek czyta albo pisze każdą współrzędną."""
    w, s = kaw.wym, kaw.sila[..., None]
    # V czyta dla swoich głowic: Σ_h (O_h V)ᵀ(O_h V). Rozkład własny działa też dla martwych i niepełnych O
    OO = (kaw.O.transpose(0, 2, 1) @ kaw.O).reshape(-1, w.G, w.DH, w.DH).sum(1)
    e, u = np.linalg.eigh(OO)
    pier = np.sqrt(np.maximum(e, 0))[..., None] * u.transpose(0, 2, 1)
    return {"q": rzeczywiste(kaw.Q), "k": rzeczywiste(kaw.K), "v": pier @ kaw.V, "g": kaw.bramka, "u": kaw.wzmoc * s,
            "o": kaw.O.transpose(0, 2, 1), "dn": kaw.zapis * s}


def odwrotny_pierwiastek(x):
    """C^(-1/2) średniej kowariancji kawałków jednego rodzaju. Kierunków poniżej 1% średniej energii nie wzmacniamy."""
    C, ile = np.zeros((x.shape[2],) * 2), 0
    for a in x:
        e = float((a.astype(np.float64) ** 2).sum())
        if e > 0:
            C, ile = C + (a.T @ a) / e, ile + 1
    if not ile:
        return np.eye(len(C))
    e, u = np.linalg.eigh(C * len(C) / ile)
    return (u / np.sqrt(np.maximum(e, .01))) @ u.T


def skala(warstwy, normy, wym, typ):
    """Rodzaj macierzy -> mnożnik współrzędnych.

    Kilka współrzędnych z ogromnymi wagami zasłoniłoby resztę. Dzielimy więc każdą przez jej typową wielkość,
    osobno dla macierzy czytających i piszących. Skala nie zależy od znaków, więc próg nadal obowiązuje."""
    mno = dict.fromkeys(("q", "k", "v", "g", "u", "o", "dn"), np.ones(wym.D))
    m = macierze(kanon(warstwy, normy, wym, typ, mno))
    for rodzaje in (("q", "k", "v", "g", "u"), ("o", "dn")):
        x = np.concatenate([(m[r] ** 2).sum(1) for r in rodzaje]).astype(np.float64)
        x = x[x.sum(1) > 0]
        c = np.sqrt((x / x.sum(1, keepdims=True)).mean(0) * wym.D) if len(x) else np.ones(wym.D)
        mno |= dict.fromkeys(rodzaje, 1 / np.where(c > 0, c, 1))
    return mno


def wyrownaj(warstwy, normy, wym, typ=np.float32):
    """Kopia wag w skali, w której pracuje detektor, z normami równymi 1. W niej ukrywamy wzory i mieszamy znaki w kontrolach."""
    mno = skala(warstwy, normy, wym, typ)
    war = [{p: (x * mno[p][:, None] if p in ("o", "dn") else x * (normy[2 * l + (p in "gu")] * mno[p])).astype(typ)
            for p, x in w.items()} for l, w in enumerate(warstwy)]
    return war, [np.ones(wym.D, typ) for _ in normy]


def przygotuj(warstwy, normy, wym, typ=np.float64, wspolne=False):
    """Postać bez dowolności zapisu, z wyrównaną skalą współrzędnych.

    wspolne=True usuwa też kierunki wspólne dla wszystkich macierzy tego samego rodzaju. Ta skala zależy od znaków,
    więc obietnica 1% jest wtedy przybliżona i trzeba ją sprawdzić kontrolą sztuczne.wymieszaj_zwiazki.
    """
    mno = skala(warstwy, normy, wym, typ)
    if wspolne:
        m = macierze(kanon(warstwy, normy, wym, typ, mno))
        mno = {r: mno[r][:, None] * odwrotny_pierwiastek(m.pop(r)) for r in mno}
    return kanon(warstwy, normy, wym, typ, mno)


def wynik_z(a, os=-1):
    """Znormalizowana suma ±. Największe 10% składników przycinamy, bo próg jest słuszny dla każdych wielkości."""
    m = np.abs(a).max(os, keepdims=True)
    a = a / np.where(m > 0, m, 1)  # bez tego kwadraty bardzo dużych i bardzo małych liczb giną w float32
    c = np.quantile(np.abs(a), .9, axis=os, keepdims=True)
    a = np.where(c > 0, np.clip(a, -c, c), a)
    s = np.sqrt((a * a).sum(os))
    return np.divide(a.sum(os), s, out=np.zeros_like(s), where=s > 0)


def prog(sprawdzen, strony=2):
    """Najmniejsze |z|, przy którym jedna rodzina mieści się w swojej części ALFA."""
    return float(np.sqrt(2 * np.log(strony * max(sprawdzen, 1) * len(RODZINY) / ALFA)))


def sila(suma, norma, z):
    """Siła od −1 do 1. Zero, gdy ma inny znak niż z: decyduje wtedy kilka ogromnych współrzędnych i siła nic nie mówi."""
    return float(suma / norma) if norma > 0 and suma * z > 0 else 0.


def pary_glowic(kaw, wyn):
    """Powtórki: dwie głowice robią to samo (wynik) albo patrzą na to samo (uwaga)."""
    G, n = kaw.wym.G, len(kaw.O)
    for r in RODZINY[:2]:
        wyn.sprawdzen[r], wyn.znaleziska[r] = n * (n - 1) // 2, []
    t = prog(n * (n - 1) // 2)
    no = np.sqrt((kaw.O ** 2).sum((1, 2)))
    q2, k2 = (np.abs(kaw.Q) ** 2).sum(-1), (np.abs(kaw.K) ** 2).sum(-1)
    nq = np.sqrt((q2 * k2.repeat(G, 0)).sum(-1))
    for a in range(n):
        for b in range(a + 1, n):
            # znaki wierszy O i kolumn Q są osobne w każdej głowicy, także gdy głowice dzielą V albo K
            s = ((kaw.O[a] @ (kaw.V[a // G] @ kaw.V[b // G].T)) * kaw.O[b]).sum(1)
            z = wynik_z(s)
            if abs(z) >= t:
                wyn.znaleziska[RODZINY[0]].append((a, b, float(z), sila(s.sum(), no[a] * no[b], z)))
            kap = (kaw.K[a // G].conj() * kaw.K[b // G]).sum(-1)
            s = ((kaw.Q[a] * kaw.Q[b].conj()) * kap[:, None]).real.sum(0)
            z = wynik_z(s)
            if abs(z) >= t:
                wyn.znaleziska[RODZINY[1]].append((a, b, float(z), sila(s.sum(), nq[a] * nq[b], z)))
    for r in RODZINY[:2]:
        policz(wyn, r, n)


def proste_glowice(kaw, wyn):
    """Kopiowanie: głowica przepisuje to, co czyta. Dopasowanie: szuka tego samego, co sama ma.

    Siła 1 znaczy: działa jak rzut na DH równie ważnych kierunków. Głowica o mniejszej liczbie kierunków ma mniej.
    Dlatego obok podajemy ślad podzielony przez sumę wartości osobliwych: 1 dla każdej głowicy, która tylko kopiuje,
    także gdy kopiuje jedne kierunki dużo mocniej niż inne."""
    n, r = len(kaw.O), kaw.wym.DH
    t = prog(n)
    for nazwa in RODZINY[3:5]:
        wyn.sprawdzen[nazwa], wyn.znaleziska[nazwa], wyn.dodatnie[nazwa] = n, [], []
    for a in range(n):
        V, K = kaw.V[a // kaw.wym.G], kaw.K[a // kaw.wym.G]
        s = (kaw.O[a] * V.T).sum(1)
        q, k = (np.concatenate([x.real, x.imag]) for x in (kaw.Q[a], K))
        qq, kk = (np.float64(x @ x.T) for x in (q, k))
        kw = (kaw.O[a] ** 2).sum(), (qq * kk).sum()
        e, w = np.linalg.eigh(kk)
        pier = w * np.sqrt(np.maximum(e, 0))  # suma wartości osobliwych qᵀk bez liczenia macierzy D×D
        osobliwe = np.linalg.svd(kaw.O[a], compute_uv=False).sum(), np.sqrt(np.maximum(np.linalg.eigvalsh(pier.T @ qq @ pier), 0)).sum()
        for nazwa, slad, o in zip(RODZINY[3:5], (s.sum(), (q * k).sum()), osobliwe):
            wyn.dodatnie[nazwa].append(float(slad / o) if o > 0 else 0.)
        for nazwa, s, kwadrat in zip(RODZINY[3:5], (s, (q * k).sum(0)), kw):
            z = wynik_z(s)
            if abs(z) >= t:
                wyn.znaleziska[nazwa].append((a, a, float(z), sila(s.sum(), np.sqrt(r * kwadrat), z)))
    for nazwa in RODZINY[3:5]:
        policz(wyn, nazwa, n)


def neurony(kaw, wyn, zawsze=()):
    """Powtórzone neurony. Siła to iloczyn trzech podobieństw. Ujemna: neurony otwierają się razem, ale się znoszą.

    Znaki wzmocnienia i zapisu wybieramy osobno, stąd cztery sprawdzenia na parę.
    Na liście zostaje LISTA_NEURONOW najsilniejszych par i alarmy z `zawsze`, w kolejności numerów. Liczniki obejmują wszystkie."""
    L, M, D = kaw.bramka.shape
    b = jednostkowe(kaw.bramka)[0]
    N, zn, licz, sito = L * M, np.empty((0, 4)), Licznik(L * M), 0
    zawsze = [p * N + q for p, q in zawsze]
    wyn.sprawdzen["neurony"] = 2 * N * (N - 1)
    t = prog(wyn.sprawdzen["neurony"], 1)

    def sprawdz(para):
        x, y = para  # numery neuronów w całym modelu
        (l, i), (m, j) = np.divmod(x, M), np.divmod(y, M)
        s = b[l, i] * b[m, j]
        w = s.sum(1)
        for c in (kaw.wzmoc, kaw.zapis):
            d = c[l, i] * c[m, j]
            s, w = s + np.sign(d.sum(1))[:, None] * d, w * d.sum(1)
        z = wynik_z(s.astype(np.float64))
        return np.stack([x, y, z, w], 1)[z >= t]

    def skroc(v):
        if len(v) <= LISTA_NEURONOW:
            return v
        zostaje = np.isin(v[:, 0] * N + v[:, 1], zawsze)
        zostaje[np.argsort(-np.abs(v[:, 3]), kind="stable")[:LISTA_NEURONOW]] = True
        return v[zostaje]

    with ThreadPoolExecutor(6) as watki:
        for l in range(L):
            for m in range(l, L):
                r = np.abs(kaw.wzmoc[l] @ kaw.wzmoc[m].T) + np.abs(kaw.zapis[l] @ kaw.zapis[m].T) + b[l] @ b[m].T
                if l == m:
                    r[np.tril_indices(M)] = 0
                # sito jest tylko dla szybkości: może ukryć słabą powtórkę, ale nie dołoży fałszywej
                i, j = np.nonzero(r >= 3 * MIN_SREDNIA_NEURONU)
                sito += len(i)
                nowe = [zn]
                for v in watki.map(sprawdz, [(l * M + i[a:a + 2048], m * M + j[a:a + 2048]) for a in range(0, len(i), 2048)]):
                    licz.dodaj(v[:, 0].astype(int), v[:, 1].astype(int), v[:, 3])
                    nowe.append(v)
                zn = skroc(np.concatenate(nowe))
    wyn.ile["neurony"] = licz.wynik() | {"par po sicie": sito}
    wyn.znaleziska["neurony"] = [(int(p), int(q), float(v), float(f)) for p, q, v, f in zn]


def gram(x, i, j):
    """[ile, wiersze, D] -> blok macierzy AᵀA: wejścia od i co 2 × wejścia od j co 2."""
    return np.stack([a[:, i::2].T @ a[:, j::2] for a in x])


def polaczenia(kaw, wyn):
    """Czy późniejszy kawałek czyta to, co zapisał wcześniejszy, częściej niż wynikałoby z przypadku.

    Σ_ij G_ij·H_ij ma znaki s_i·s_j. Bierzemy i parzyste, j nieparzyste, więc przy ustalonych s_j zostaje suma ±.
    """
    m, w = macierze(kaw), kaw.wym
    ile = {"q": w.H, "k": w.KV, "v": w.KV, "o": w.H}
    # kolejność w modelu: w każdej warstwie najpierw uwaga, potem MLP
    opis = lambda rodzaje: [(r, i, 2 * (i // ile.get(r, 1)) + (r not in ile)) for r in rodzaje for i in range(len(m[r]))]
    ocz, opi = opis(("q", "k", "v", "g", "u")), opis(("o", "dn"))
    blok = lambda rodzaje, i, j: np.concatenate([gram(m[r], i, j) for r in rodzaje])
    energia = 0
    for i, j in ((0, 0), (1, 1), (0, 1)):
        A, B = blok(("q", "k", "v", "g", "u"), i, j), blok(("o", "dn"), i, j)
        s = np.stack([A[:, x] @ B[:, x].T for x in range(A.shape[1])], -1)  # [czyta, pisze, wejście]
        energia = energia + (1 + (i != j)) * s.sum(-1, dtype=np.float64)
    z = wynik_z(s)  # ostatni blok: parzyste × nieparzyste
    pa, pb = (np.concatenate([(m[r] ** 2).sum(1) for r in x]).astype(np.float64) for x in (("q", "k", "v", "g", "u"), ("o", "dn")))
    # ile razy więcej energii przechodzi, niż gdyby znaki były losowe (1 = brak związku)
    traf = pa @ pb.T
    krotnosc = np.divide(energia, traf, out=np.ones_like(traf), where=traf > 0)
    wolno = np.array([[p[2] < c[2] for p in opi] for c in ocz])
    wyn.sprawdzen["połączenia"] = int(wolno.sum())
    t = prog(wyn.sprawdzen["połączenia"])
    wyn.znaleziska["połączenia"] = [(opi[j][:2], ocz[i][:2], float(z[i, j]), float(krotnosc[i, j]))
                                    for i, j in zip(*np.nonzero(wolno & (np.abs(z) >= t)))]


def log_ogon(t, n):
    """ln P(Σ_{j≤n} z_j² ≥ t) z góry, gdy każde z_j jest niezależną znormalizowaną sumą ± (Chernoff)."""
    return np.where(t > n, n / 2 * np.log(np.maximum(t, 1e-300) / n) + (n - t) / 2, 0.)


def skladniki(kaw, wyn):
    """Wspólne kierunki w macierzach MLP: znajdowane na wejściach parzystych, sprawdzane na nieparzystych."""
    zn, L = [], len(kaw.bramka)
    s = kaw.sila[..., None]
    ile = min(ILE_SKLADNIKOW, kaw.bramka.shape[2] // 2, kaw.bramka.shape[1])
    wyn.sprawdzen["składniki"] = 3 * L * ile
    lim = np.log(ALFA / len(RODZINY) / wyn.sprawdzen["składniki"])
    for l in range(L):
        for nazwa, x in (("g", kaw.bramka[l]), ("u", kaw.wzmoc[l] * s[l]), ("dn", kaw.zapis[l] * s[l])):
            a, b = x[:, ::2], x[:, 1::2]
            _, w = np.linalg.eigh(a.T @ a)
            u = a @ w[:, ::-1][:, :ile]
            y, var = (u.T @ b) ** 2, (u ** 2).T @ b ** 2
            p = log_ogon(np.divide(y, var, out=np.zeros_like(y), where=var > 0).sum(1), b.shape[1])
            dobre = np.flatnonzero(p <= lim)
            if len(dobre):
                n2 = (u ** 2).sum(0)
                udzial = (y[dobre].sum(1) / n2[dobre]).sum() / (b ** 2).sum()
                zn.append(((nazwa, l), len(dobre), float(p.min() / np.log(10)), float(udzial)))
    wyn.znaleziska["składniki"] = zn


def wtorne(wyn):
    """Słabo podobne pary głowic, które obie kopiują albo obie dopasowują. Samo to daje podobieństwo około DH/D.

    Pary o sile od 0,3 nie są wtórne: takiego podobieństwa wspólne kopiowanie nie tłumaczy."""
    wyjscie = {}
    for para, prosta in zip(RODZINY[:2], RODZINY[3:5]):
        proste = {a for a, *_ in wyn.znaleziska[prosta]}
        wyjscie[para] = [(a, b) for a, b, _, sila in wyn.znaleziska[para] if a in proste and b in proste and abs(sila) < .3]
    return wyjscie


def szukaj(kaw, zawsze=()):
    wyn = Wynik()
    for f in (pary_glowic, proste_glowice, polaczenia, skladniki):
        f(kaw, wyn)
    neurony(kaw, wyn, zawsze)
    return wyn
