"""Sztuczne wagi: szum, celowo ukryty porządek i przestawienia, których model nie widzi."""
import numpy as np

from detektor import Wymiary, odwrotny_pierwiastek

MALE = Wymiary(L=4, H=4, KV=2, DH=32)
RODZAJE = ("gauss", "ogony", "skrajne", "profil", "rząd", "neuron")


def szum(g, wym=MALE, M=160, rodzaj="gauss", typ=np.float64):
    """Wagi bez związków między kawałkami, ale z cechami, które łatwo pomylić z porządkiem."""
    D, A = wym.D, wym.KV * wym.DH
    ksz = {"q": (D, D), "k": (A, D), "v": (A, D), "o": (D, D), "g": (M, D), "u": (M, D), "dn": (D, M)}
    los = lambda a, b: (g.standard_t(3, (a, b)) if rodzaj == "ogony" else g.standard_normal((a, b))).astype(typ)
    duze = g.choice(D, max(1, D // 60), replace=False)  # te same mocne współrzędne w każdej macierzy
    wzor = {p: np.abs(los(*k)) for p, k in ksz.items()} if rodzaj == "profil" else None
    war = []
    for _ in range(wym.L):
        w = {p: los(*k) for p, k in ksz.items()}
        if rodzaj == "profil":  # wszystkie warstwy mają identyczne wielkości wag, losowe są tylko znaki
            w = {p: wzor[p] * np.sign(x) for p, x in w.items()}
        if rodzaj == "rząd":  # każda głowica używa tylko kilku kierunków, za każdym razem innych
            for p in "qkv":
                w[p] = np.concatenate([los(wym.DH, 3) @ los(3, D) for _ in range(len(w[p]) // wym.DH)])
            w["o"] = np.concatenate([los(D, 3) @ los(3, wym.DH) for _ in range(wym.H)], 1)
        if rodzaj == "neuron":  # w jednym neuronie wszystkie trzy wektory są takie same
            w["u"], w["dn"] = w["g"].copy(), w["g"].T.copy()
        if rodzaj == "skrajne":
            for p in w:
                w[p][duze if p in ("o", "dn") else (slice(None), duze)] *= 20
        war.append(w)
    return war, [np.ones(D, typ) for _ in range(2 * wym.L)]


def szum_wspolny(g, wym=MALE, M=160, rodzaj="potęgowy", typ=np.float64):
    """Kawałki losowane niezależnie od siebie, ale wszystkie wolą te same kierunki. Czytające i piszące wspólnie."""
    D, A = wym.D, wym.KV * wym.DH
    baza = np.linalg.qr(g.standard_normal((D, D)))[0]
    d, srednia = np.ones(D), .15 if rodzaj == "średnia" else 0
    if rodzaj == "potęgowy":
        d = np.arange(1, D + 1.) ** -.25
    if rodzaj == "kierunek":  # jeden kierunek ma 5% energii
        d[0] = np.sqrt(.05 * D / .95)
    los = lambda a: ((g.standard_normal((a, D)) * d) @ baza.T + srednia).astype(typ)
    war = [{"q": los(D), "k": los(A), "v": los(A), "o": los(D).T, "g": los(M), "u": los(M), "dn": los(M).T}
           for _ in range(wym.L)]
    return war, [np.ones(D, typ) for _ in range(2 * wym.L)]


def wmieszaj(cel, wzor, szum):
    """cel := wzór z domieszką starej zawartości; szum to udział energii domieszki, a energia celu się nie zmienia."""
    e, n = np.linalg.norm(cel), np.linalg.norm(wzor)
    if not e * n > 0:
        raise ValueError("nie da się ukryć wzoru w zerowym kawałku")
    cel[...] = np.sqrt(1 - szum) * wzor * (e / n) + np.sqrt(szum) * cel


def czesc(war, wym, p, l, i):
    """Widok na głowicę i (q, o) albo grupę i (k, v) w warstwie l."""
    s = slice(i * wym.DH, (i + 1) * wym.DH)
    return war[l][p][:, s] if p == "o" else war[l][p][s]


def powtorz_wynik(war, wym, a, b, szum):
    """Głowica b = (warstwa, głowica) dostaje działanie głowicy a, każda macierz z domieszką."""
    for p in "vo":
        i, j = (x[1] // wym.G if p == "v" else x[1] for x in (a, b))
        wmieszaj(czesc(war, wym, p, b[0], j), czesc(war, wym, p, a[0], i), szum)


def powtorz_uwage(war, wym, a, b, szum):
    for p in "qk":
        i, j = (x[1] // wym.G if p == "k" else x[1] for x in (a, b))
        wmieszaj(czesc(war, wym, p, b[0], j), czesc(war, wym, p, a[0], i), szum)


def kopiuj(war, wym, a, szum):
    wmieszaj(czesc(war, wym, "o", *a), czesc(war, wym, "v", a[0], a[1] // wym.G).T, szum)


def dopasuj(war, wym, a, szum):
    wmieszaj(czesc(war, wym, "q", *a), czesc(war, wym, "k", a[0], a[1] // wym.G), szum)


def polacz(war, wym, a, b, szum):
    """Grupa b (klucze) czyta to, co pisze głowica a."""
    wmieszaj(czesc(war, wym, "k", *b), czesc(war, wym, "o", *a).T, szum)


def powtorz_neurony(war, a, b, ktore, szum):
    for p in ("g", "u"):
        for i in ktore:
            wmieszaj(war[b][p][i], war[a][p][i], szum)
    for i in ktore:
        wmieszaj(war[b]["dn"][:, i], war[a]["dn"][:, i], szum)


def skladnik(war, g, l, p, ile, udzial):
    x = war[l][p].T if p == "dn" else war[l][p]
    dl = np.linalg.norm(x, axis=1, keepdims=True)  # każdy neuron dostaje podobny udział, także słaby
    wmieszaj(x, dl * g.standard_normal((len(x), ile)) @ g.standard_normal((ile, x.shape[1])), 1 - udzial)


def wymieszaj_znaki(war, g):
    """Kontrola: te same wielkości wag co do jednej, ale znaki losowe. Każdy porządek poza wielkościami znika."""
    return [{p: x * g.choice(np.array([-1, 1], x.dtype), x.shape) for p, x in w.items()} for w in war]


def wymieszaj_zwiazki(war, normy, g):
    """Kontrola: znika związek między konkretnymi kawałkami, a zostają kierunki wspólne dla całego rodzaju macierzy.

    Znaki losujemy w układzie, w którym wspólna kowariancja jest wyrównana, a potem do niej wracamy.
    """
    nowe = [{} for _ in war]
    for p in war[0]:
        n = [normy[2 * l + (p in "gu")] if p not in ("o", "dn") else 1 for l in range(len(war))]
        x = np.stack([w[p].T if p in ("o", "dn") else w[p] * m for w, m in zip(war, n)])
        P = odwrotny_pierwiastek(x)
        Q = np.linalg.inv(P)
        for l, m in enumerate(n):
            y = ((x[l] @ P) * g.choice([-1, 1], x[l].shape) @ Q).astype(x.dtype)
            nowe[l][p] = y.T if p in ("o", "dn") else y / m
    return nowe


def przestaw(war, normy, wym, g):
    """Zmień zapis modelu, nie zmieniając jego działania. Zwraca też nowe numery głowic i neuronów."""
    h, nw, nn, mapa = wym.DH // 2, [], [], {"głowice": [], "neurony": []}
    for l, w in enumerate(war):
        w = {p: x.copy() for p, x in w.items()}
        q, o = w["q"].reshape(wym.H, wym.DH, -1), w["o"].reshape(-1, wym.H, wym.DH)
        k, v = (w[p].reshape(wym.KV, wym.DH, -1) for p in "kv")
        for x in range(wym.KV):
            moje = slice(x * wym.G, (x + 1) * wym.G)
            T = np.linalg.qr(g.standard_normal((wym.DH, wym.DH)))[0] * g.uniform(.3, 3, wym.DH)
            v[x], o[:, moje] = T @ v[x], o[:, moje] @ np.linalg.inv(T)
            f, c = np.exp(1j * g.uniform(0, 2 * np.pi, (h, 1))), g.uniform(.3, 3, (h, 1))
            for y, m in [(k[x], f * c)] + [(q[i], f / c) for i in range(*moje.indices(wym.H))]:
                z = (y[:h] + 1j * y[h:]) * m
                y[:h], y[h:] = z.real, z.imag
        gr = g.permutation(wym.KV)
        gl = np.concatenate([x * wym.G + g.permutation(wym.G) for x in gr])
        w |= {"q": q[gl].reshape(w["q"].shape), "o": o[:, gl].reshape(w["o"].shape),
              "k": k[gr].reshape(w["k"].shape), "v": v[gr].reshape(w["v"].shape)}
        n = g.permutation(len(w["g"]))
        c = g.uniform(.3, 3, len(n)) * g.choice([-1, 1], len(n))
        w["g"], w["u"], w["dn"] = w["g"][n], (w["u"] * c[:, None])[n], (w["dn"] / c)[:, n]
        for i, p in ((2 * l, "qkv"), (2 * l + 1, "gu")):  # mnożnik normy można przenieść do wag i z powrotem
            nowa = g.uniform(.3, 3, wym.D)
            for x in p:
                w[x] = w[x] * (normy[i] / nowa)
            nn.append(nowa)
        nw.append(w)
        mapa["głowice"].append(gl)
        mapa["neurony"].append(n)
    return nw, nn, mapa
