"""Sześć sztucznych sieci o znanej odpowiedzi (część F z SPEC-1.1.md). Zapis wag i oczekiwań do nowego katalogu.

    sieci.py KATALOG            zbuduj sieci i zapisz je do nowego katalogu (pliki NPZ i manifest.json)
    sieci.py KATALOG --check    zbuduj jeszcze raz i porównaj każdą tablicę, oczekiwania i skróty

Wszystkie sieci: 3 warstwy, 9 głowic po 4 liczby, 3 grupy K/V, źródła w warstwie 0, warstwa pośrednia 1, odbiorca L2.H0, sposób `zero`.
Wagi nie są losowe. Każda niezerowa waga ma swoje zadanie, opisane przy budowie sieci.

Kanały stanu (miejsca w wektorze 36 liczb):
    ONE       zawsze 1
    SIGN      słowo 0: +1, słowo 1: -1, słowo 2: 0
    THIRD     1 tylko dla słowa 2. Dzięki niemu każde słowo ma tyle samo jedynek.
    SRC + i   znak źródła nr i. Osadzenie daje -1, źródło dopisuje +2. W A jest więc +1, a po wyzerowaniu źródła -1.
    PAIR      znak pary źródeł (tylko trzy_razem): -1, po zapisie FFN warstwy 0: +1
    PATH      miejsce, z którego odbiorca czyta Q. Osadzenie daje 0, pisze tu tylko badana droga.
    OUT       zapis odbiorcy

Norma. Skala normy zależy od całego stanu, więc każda zmiana mogłaby zmienić wszystko, co dalej czytają Q, K i V, także poza badaną drogą.
Chronią przed tym dwie rzeczy, obie z budowy, a nie z dobranych liczb:
    1. Źródło tylko odwraca znak (+1 na -1). Kwadraty się nie zmieniają, więc skala jest ta sama co do bitu. Każde słowo ma 6 kanałów o wartości
       +1 albo -1, stąd średnia kwadratów 6/36, eps = 1/12 i skala dokładnie 2, dopóki badana droga nic nie zapisze do PATH.
    2. W via_ffn_s, via_ffn_l i trzy_razem PATH w A jest dokładnie zerem. Q = skala * 0 = 0 przy każdej skali, więc bez badanej drogi
       nawet zmieniona norma nie ruszy Q.
W via_q i via_k PATH w A nie jest zerem i działa tam tylko pierwsza ochrona. W energia_bez_wektora odbiorca czyta wprost znaki źródeł,
więc też tylko pierwsza.

Źródła mają zerowe Q i K, więc ich uwaga jest równa. Tekst ma 4 słowa, bo suma 2, 3 i 4 równych wag uwagi jest w FP64 dokładnie jedynką
i źródło dopisuje dokładnie 2.
"""

import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Config:
    layers: int
    heads: int
    groups: int
    head: int
    width: int
    neurons: int
    vocab: int
    eps: float
    theta: float


CFG = Config(layers=3, heads=9, groups=3, head=4, width=36, neurons=4, vocab=3, eps=1/12, theta=10000.)
ONE, SIGN, THIRD, SRC, PAIR, PATH, OUT = 0, 1, 2, 3, 6, 7, 8
READER = "L2.H0"
SQUARE, PRODUCT = 1e-24, 1e-12   # Granice zaokrągleń: kwadrat różnicy oraz iloczyn, w którym zaokrąglenie jest tylko jednym czynnikiem.

# Nazwy wielkości w oczekiwaniach. Wszystkie średnie są po słowach t >= 2.
LEGEND = {
    "D, D_q, pelna": "jak w SPEC.md, dla wszystkich źródeł zastąpionych naraz",
    "grupa/G/X": "pole X grupy G: S, N, E, iloczyn_S, iloczyn_ME i to samo z _q",
    "kanal/G/X/zmiana": "średni kwadrat zmiany zapisu głowic G do stanu drogą X: V, QK, calosc; reszta = calosc - V - QK",
    "kanal/G/X/S, S_q": "skutek samej tej zmiany w zapisie h i w Q odbiorcy",
    "odbiorca/q_A": "największa bezwzględna liczba w Q odbiorcy w A, po wszystkich słowach",
    "posrednik/H/q, k, v": "największa bezwzględna zmiana Q, K (po RoPE) albo V głowicy H między A i B, po wszystkich słowach",
    "posrednik/H/rozrzut": "najmniejsza po A, B i słowach t >= 2 różnica między największą i najmniejszą wagą uwagi głowicy H",
    "maska/W/m/D": "D maski m względem maski 0; bit i maski = źródło i zastąpione; W: Q albo pelna",
    "maska/W/m/D_q": "to samo na q odbiorcy",
    "mieszana/W/m/h, q": "średni kwadrat różnicy mieszanej wektorów h albo q dla źródeł z maski m",
    "mieszana/W/m/energia": "średnia różnicy mieszanej liczb ||h||², ze znakiem; granice dotyczą wartości bezwzględnej",
}


def empty(cfg):
    """Same zera oprócz norm (jedynki). Nazwy jak w pliku SafeTensors."""
    c = cfg
    w = {"model.embed_tokens.weight": np.zeros((c.vocab, c.width), "<f4"), "model.norm.weight": np.ones(c.width, "<f4")}
    for l in range(c.layers):
        prefix = f"model.layers.{l}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            w[prefix + name + ".weight"] = np.ones(c.width, "<f4")
        for op, count in (("q", c.heads), ("k", c.groups), ("v", c.groups)):
            w[f"{prefix}self_attn.{op}_proj.weight"] = np.zeros((count * c.head, c.width), "<f4")
        w[f"{prefix}self_attn.o_proj.weight"] = np.zeros((c.width, c.heads * c.head), "<f4")
        for op in ("gate", "up"):
            w[f"{prefix}mlp.{op}_proj.weight"] = np.zeros((c.neurons, c.width), "<f4")
        w[f"{prefix}mlp.down_proj.weight"] = np.zeros((c.width, c.neurons), "<f4")
    return w


def weights(case):
    cfg, sources = CASES[case]["config"], CASES[case]["sources"]
    w, n = empty(cfg), cfg.head

    def att(l, op):
        return w[f"model.layers.{l}.self_attn.{op}_proj.weight"]

    def ffn(l, op):
        return w[f"model.layers.{l}.mlp.{op}_proj.weight"]

    # Wspólne: 6 jedynek w każdym słowie i źródła. Źródła to głowice 6, 7, 8, razem w grupie K/V nr 2, więc mają wspólne V = 2 * ONE = 2.
    # Osobny jest zapis: głowica 6 + i dopisuje +2 do SRC + i. Nieużywane SRC i PAIR to w pozostałych sieciach stałe -1.
    emb = w["model.embed_tokens.weight"]
    emb[:, [ONE, SIGN, THIRD]] = [[1, 1, 0], [1, -1, 0], [1, 0, 1]]
    emb[:, [SRC, SRC + 1, SRC + 2, PAIR]] = -1
    att(0, "v")[2 * n, ONE] = 1
    for i in range(len(sources)):
        att(0, "o")[SRC + i, (6 + i) * n] = 1

    # Wspólny odbiorca: uwaga porównuje Q z PATH ze znakiem słowa, a zapis mówi, które słowa wybrał.
    att(2, "q")[0, PATH] = 1
    att(2, "k")[0, SIGN] = 1
    att(2, "v")[0, SIGN] = 1
    att(2, "v")[1, THIRD] = 1
    att(2, "o")[[OUT, OUT + 1], [0, 1]] = 1

    if case in ("via_q", "via_k"):
        # Pośrednik L1.H3 (grupa 1). Znak źródła trafia tylko do jego Q albo tylko do jego K i odwraca wszystkie punkty przed softmax.
        # V mówi, jakie to słowo, i nie czyta SRC. Do PATH idzie więc inna mieszanka tych samych V.
        # Norma: Q, K i V dzielą wspólną skalę. Gdyby źródło ją zmieniło, zmieniłyby się wszystkie trzy. Odwrócenie znaku jej nie zmienia.
        # W stanie odbiorcy zapis pośrednika zmienia skalę, ale to część badanej drogi. Samo źródło i tu tylko odwraca znak.
        # via_q: punkt = znak źródła * znak słowa u * cos(t - u). via_k: punkt = znak źródła * cos(t - u), więc słowa różni samo RoPE.
        att(1, "q")[3 * n, SRC if case == "via_q" else ONE] = 1
        att(1, "k")[1 * n, SIGN if case == "via_q" else SRC] = 1
        att(1, "v")[1 * n, SIGN] = .5
        att(1, "v")[1 * n + 1, THIRD] = .5
        att(1, "o")[PATH, [3 * n, 3 * n + 1]] = 2

    elif case in ("via_ffn_s", "via_ffn_l"):
        # Neuron 0 liczy silu(ONE - SRC) * ONE. W A oba kanały to +1, bramka jest dokładnie zerem, a silu(0) = 0. Po wyzerowaniu źródła
        # bramka = 1 i neuron zapisuje silu(1) do PATH. W via_ffn_l robi to ten sam neuron, tylko w warstwie 1.
        # Norma: bramka to różnica dwóch kanałów, więc zero zostaje zerem przy każdej skali. Odbiorca czyta PATH, a tam w A jest zero.
        l = 0 if case == "via_ffn_s" else 1
        ffn(l, "gate")[0, [ONE, SRC]] = .25, -.25
        ffn(l, "up")[0, ONE] = .5
        ffn(l, "down")[PATH, 0] = 1

    elif case == "trzy_razem":
        # Niech p_i = 1, gdy źródło i jest wyzerowane, a 0 w A. Każde p_i to różnica ONE - SRC_i, w A dokładnie zero.
        # FFN warstwy 0: silu(64 p_0) * p_1 / 32 = 2 * p_0 * p_1 w kanale PAIR, który odwraca znak z -1 na +1 tylko dla pary 0 i 1.
        # FFN warstwy 1: silu(p_2) * (ONE + PAIR) w kanale PATH. Iloczyn p_0 * p_1 * p_2 jest niezerowy tylko dla całej trójki.
        # Norma: zwykły zapis p_0 * p_1 zmieniłby skalę już dla pary i w pełnej zmianie K oraz V odbiorcy zdradziłyby parę. Dlatego FFN warstwy 0
        # też tylko odwraca znak. Zapis musi być dokładnie równy 2, a silu(x) = x co do bitu dopiero dla dużego x: stąd bramka 64.
        ffn(0, "gate")[0, [ONE, SRC]] = 16, -16
        ffn(0, "up")[0, [ONE, SRC + 1]] = .25, -.25
        ffn(0, "down")[PAIR, 0] = 1 / 32
        ffn(1, "gate")[0, [ONE, SRC + 2]] = .25, -.25
        ffn(1, "up")[0, [ONE, PAIR]] = .25, .25
        ffn(1, "down")[PATH, 0] = 1

    elif case == "energia_bez_wektora":
        # Odbiorca czyta wprost znaki a i b dwóch źródeł: Q = 2a + b. Skala jest stała, więc Q dodaje się dokładnie.
        # Zapis h jest nieliniowy, ale nieparzysty względem Q. Każde t >= 2 widzi jedno słowo ze znakiem +, jedno ze znakiem -, a reszta ma K = V = 0:
        # h = 2 * 2 sinh(Q/2) / (reszta + 2 cosh(Q/2)), więc h(-Q) = -h(Q). Zmiana obu źródeł to zmiana znaku Q, stąd f(12) + f(0) = 0 oraz f(1) + f(2) = 0
        # i różnica mieszana wektorów znika. ||h||² jest parzyste: 2||h(Q=3)||² - 2||h(Q=1)||², czyli wyraźnie nie zero.
        # Symetrię psułoby RoPE, bo słowa + i - są w różnych odległościach. Q i K używają więc tylko liczby nr 1 głowicy, której obrót na słowo to
        # theta ** -0.5. Przy theta = 1e30 jest to 1e-15 i cosinus wynosi 1. W tej sieci RoPE nic nie zmienia, w pozostałych pięciu zmienia D.
        # Norma: jej zmiana zależna od źródeł zepsułaby dodawanie Q. Źródła tylko odwracają znaki, a innych zapisów przed odbiorcą nie ma.
        att(2, "q")[0] = att(2, "k")[0] = att(2, "v")[1] = att(2, "o")[OUT + 1] = 0
        att(2, "q")[1, [SRC, SRC + 1]] = 1, .5
        att(2, "k")[1, SIGN] = .5
    return w


# Oczekiwania.


def parts(sources):
    """Sześć rozłącznych grup M, razem wszystkie składniki. Głowice warstwy 1 według grup K/V."""
    heads = {f"L1.V{g}": [f"L1.H{h}" for h in range(3 * g, 3 * g + 3)] for g in range(3)}
    return {"L0.zrodla": list(sources), "L0.MLP": ["L0.MLP"], **heads, "L1.MLP": ["L1.MLP"]}


def zero(names, limit, why):
    return dict(wielkosci=names, najwyzej=limit, dlaczego=why)


def nonzero(names, bound, why):
    return dict(wielkosci=names, co_najmniej=bound, dlaczego=why)


def group(name, fields, tails=("", "_q")):
    return [f"grupa/{name}/{x}{tail}" for x in fields for tail in tails]


def carried(case, carrier, why, silent):
    """Wspólne dla wszystkich sieci: cały skutek niesie jedna grupa. silent: {grupa, która coś zmienia, ale nie Q odbiorcy: dlaczego}."""
    h, q, full = CASES[case]["bounds"]
    names = parts(CASES[case]["sources"])
    dead = [g for g in names if g != carrier and g not in silent]
    zeros = [zero(group(carrier, ["E"]), SQUARE, f"Bez grupy {carrier} nie ma innej drogi do Q odbiorcy."),
             zero(group(carrier, ["iloczyn_ME"]), PRODUCT, f"Zmiana bez grupy {carrier} jest zerem, więc iloczyn z nią też."),
             zero([x for g in dead for x in group(g, ("S", "iloczyn_S", "iloczyn_ME"))], 0.,
                  "Te części mają zerowe wagi zapisu, więc ich zmiana to same zera."),
             zero([x for g in dead for x in group(g, ["N"])], SQUARE, "Usunięcie grupy, która nic nie zapisuje, nie zmienia stanu."),
             zero([f"kanal/{g}/{x}/{y}" for g in dead if g[:4] == "L1.V" for x in ("V", "QK", "calosc") for y in ("zmiana", "S", "S_q")], 0.,
                  "Te głowice mają zerowe O, więc żaden kanał nic nie zapisuje.")]
    for g, reason in silent.items():
        zeros += [zero(group(g, ("S", "N")), SQUARE, reason), zero(group(g, ("iloczyn_S", "iloczyn_ME")), PRODUCT, reason)]
    others = [g for g in names if g != carrier]
    return zeros, [nonzero(["D", *group(carrier, ("S", "N", "iloczyn_S"), [""])], h, why), nonzero(["pelna"], full, why),
                   nonzero(["D_q", *group(carrier, ("S", "N", "iloczyn_S"), ["_q"])], q, why),
                   nonzero([x for g in others for x in group(g, ["E"], [""])], h, f"Bez tej grupy zostaje cały skutek, bo niesie go {carrier}."),
                   nonzero([x for g in others for x in group(g, ["E"], ["_q"])], q, f"Bez tej grupy zostaje cały skutek, bo niesie go {carrier}.")]


EMPTY = zero(["odbiorca/q_A"], 0., "Bramka neuronu na badanej drodze jest w A dokładnie zerem, a silu(0) = 0, więc kanał PATH zostaje zerem.")
SILENT = "Źródło tylko odwraca znak w kanale, którego odbiorca nie czyta, więc ani Q, ani skala normy się nie zmieniają."


def expected(case):
    if case in ("via_q", "via_k"):
        way, other = ("q", "k") if case == "via_q" else ("k", "q")
        h, q, _ = CASES[case]["bounds"]
        zeros, big = carried(case, "L1.V1", f"Znak źródła odwraca {way.upper()} pośrednika L1.H3, a jego zapis jest Q odbiorcy.", {"L0.zrodla": SILENT})
        zeros += [zero([f"posrednik/L1.H3/{other}", "posrednik/L1.H3/v"], 1e-12,
                       f"{other.upper()} i V pośrednika nie czytają kanału źródła, a odwrócenie znaku nie zmienia skali normy."),
                  zero([f"kanal/L1.V1/{x}" for x in ("V/zmiana", "V/S", "V/S_q", "reszta/zmiana")], SQUARE,
                       "V pośrednika się nie zmienia, więc kanał V i reszta (zmiana uwagi razy zmiana V) są zerem.")]
        big += [nonzero([f"posrednik/L1.H3/{way}"], 1., f"Znak źródła zmienia się z +1 na -1, a {way.upper()} pośrednika czyta go wprost."),
                nonzero(["posrednik/L1.H3/rozrzut"], .1, "Punkty pośrednika zależą od słowa i odległości, więc uwaga nie jest równa ani w A, ani w B."),
                nonzero([f"kanal/L1.V1/{x}/{y}" for x in ("QK", "calosc") for y in ("zmiana", "S")], h, "Cała zmiana pośrednika idzie przez uwagę."),
                nonzero([f"kanal/L1.V1/{x}/S_q" for x in ("QK", "calosc")], q, "Cała zmiana pośrednika idzie przez uwagę.")]
        return zeros, big
    if case in ("via_ffn_s", "via_ffn_l"):
        ffn = "L0.MLP" if case == "via_ffn_s" else "L1.MLP"
        zeros, big = carried(case, ffn, f"Bramka neuronu {ffn} jest zerem w A, a po wyzerowaniu źródła się otwiera i pisze do kanału Q odbiorcy.",
                             {"L0.zrodla": "Zapis źródła odwraca znak w kanale, którego odbiorca nie czyta, a kanał PATH zostaje zerem."})
        return [*zeros, EMPTY], big
    views = ("Q", "pelna")
    if case == "trzy_razem":
        zeros, big = carried(case, "L1.MLP", "Dopiero trzy wyzerowane źródła naraz otwierają neuron L1.MLP, który pisze do kanału Q odbiorcy.",
                             {"L0.zrodla": "Zapisy źródeł odwracają znaki w kanałach, których odbiorca nie czyta, a kanał PATH zostaje zerem.",
                              "L0.MLP": "FFN warstwy 0 odwraca tylko znak pary, którego odbiorca nie czyta, a kanał PATH zostaje zerem."})
        fewer = (1, 2, 3, 4, 5, 6)
        zeros += [EMPTY, zero([f"maska/{v}/{m}/{x}" for v in views for m in fewer for x in ("D", "D_q")], 0.,
                       "Iloczyn trzech wielkości równych zero w A jest zerem, gdy brakuje choć jednego źródła, a znaki nie zmieniają normy."),
                  zero([f"mieszana/{v}/{m}/{x}" for v in views for m in (3, 5, 6) for x in ("h", "q", "energia")], 0.,
                       "Maski pojedyncze i pary dają to samo co maska 0, więc różnica mieszana pary jest zerem.")]
        h, q, _ = CASES[case]["bounds"]
        big += [nonzero([f"maska/{v}/7/D" for v in views] + [f"mieszana/{v}/7/h" for v in views], h, "Tylko maska wszystkich trzech źródeł zmienia h."),
                nonzero([f"maska/{v}/7/D_q" for v in views] + [f"mieszana/{v}/7/q" for v in views], q, "Tylko maska wszystkich trzech źródeł zmienia Q.")]
        return zeros, big
    zeros, big = carried(case, "L0.zrodla", "Odbiorca czyta znaki obu źródeł wprost do Q.", {})
    zeros += [zero([f"mieszana/{v}/3/q" for v in views], SQUARE, "Q jest sumą dwóch znaków przy stałej skali normy, więc skutki źródeł się dodają."),
              zero([f"mieszana/{v}/3/h" for v in views], SQUARE, "h jest nieparzyste względem Q, a maski 0 i 3 oraz 1 i 2 mają przeciwne Q.")]
    big += [nonzero([f"maska/{v}/{m}/D" for v in views for m in (1, 2, 3)], .3, "Każde źródło z osobna zmienia Q, więc i h."),
            nonzero([f"maska/{v}/{m}/D_q" for v in views for m in (1, 2, 3)], 2., "Każde źródło z osobna zmienia Q."),
            nonzero([f"mieszana/{v}/3/energia" for v in views], 1., "||h||² jest parzyste względem Q: dwa razy różnica wartości dla |Q| = 3 i |Q| = 1.")]
    return zeros, big


# bounds: dolne granice dla wielkości niezerowych na h, na q i dla pelna, co najmniej dwa razy mniejsze od wartości z sieci.
CASES = {name: dict(config=cfg, sources=[f"L0.H{h}" for h in heads], ids=ids, bounds=bounds) for name, cfg, heads, ids, bounds in (
    ("via_q", CFG, (6,), [0, 1, 2, 0], (.03, .5, .005)),
    ("via_k", CFG, (6,), [0, 1, 2, 0], (.03, .5, .005)),
    ("via_ffn_s", CFG, (6,), [0, 1, 2, 0], (.03, .5, .03)),
    ("via_ffn_l", CFG, (6,), [0, 1, 2, 0], (.03, .5, .03)),
    ("trzy_razem", CFG, (6, 7, 8), [0, 1, 2, 0], (.03, .5, .03)),
    ("energia_bez_wektora", replace(CFG, theta=1e30), (6, 7), [0, 1, 2, 2], (3., 10., 3.)))}


def arrays(case):
    ids = np.array(CASES[case]["ids"], "<i8")
    return {**weights(case), "ids": ids, "position_ids": np.arange(len(ids), dtype="<i8")}


# Zapis i kontrola.

def describe(name, a):
    if name in ("ids", "position_ids"):
        axes = ["position"]
    elif name == "model.embed_tokens.weight":
        axes = ["token", "channel"]
    else:
        axes = ["out", "in"] if a.ndim == 2 else ["channel"]
    return dict(shape=list(a.shape), axes=axes, dtype=a.dtype.str, sha256=sha256(a.tobytes(order="C")).hexdigest())


def header():
    return dict(schema="aim-obwod/synthetic-network-expected/1", batch=1, padded=False, start_position=0, score_from=2, method="zero",
                intervention="zero_context_before_O_all_positions", legenda=LEGEND)


def about(case):
    """Wszystko o sieci poza wagami."""
    zeros, big = expected(case)
    c, groups = CASES[case], parts(CASES[case]["sources"])
    return dict(config=asdict(c["config"]), ids=c["ids"], sources=c["sources"], reader=READER, groups=groups,
                channels={g: groups[g] for g in ("L1.V0", "L1.V1", "L1.V2")}, expected=dict(zera=zeros, niezerowe=big))


def export(directory):
    directory.mkdir(exist_ok=False)
    manifest = dict(header(), cases={})
    for case in CASES:
        path, values = directory / (case + ".npz"), arrays(case)
        with path.open("xb") as file:
            np.savez(file, **values)
        manifest["cases"][case] = dict(file=path.name, sha256=sha256(path.read_bytes()).hexdigest(), **about(case),
                                       tensors={k: describe(k, v) for k, v in values.items()})
    with (directory / "manifest.json").open("x", encoding="utf-8", newline="\n") as file:
        json.dump(manifest, file, allow_nan=False, ensure_ascii=False, indent=2)
        file.write("\n")


def verify(directory):
    """Zbuduj wszystko od nowa i porównaj. Ścieżki z manifestu służą tylko do porównania, nie do otwierania."""
    manifest = json.loads((directory / "manifest.json").read_bytes())
    cases = manifest.pop("cases")
    if manifest != header() or cases.keys() != CASES.keys():
        raise ValueError("Manifest opisuje inny zestaw sieci.")
    for case, info in cases.items():
        path = directory / (case + ".npz")
        if info.pop("file") != path.name or info.pop("sha256") != sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"{case}: inny skrót pliku NPZ.")
        tensors, values = info.pop("tensors"), arrays(case)
        if info != about(case):
            raise ValueError(f"{case}: inna konfiguracja, grupy albo oczekiwania.")
        with np.load(path, allow_pickle=False) as data:
            if sorted(data.files) != sorted(values) or tensors.keys() != values.keys():
                raise ValueError(f"{case}: inny zestaw tablic.")
            for key, tensor in values.items():
                meta = describe(key, tensor)
                if tensors[key] != meta or describe(key, data[key]) != meta:
                    raise ValueError(f"{case}: inna tablica albo osie: {key}.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("katalog", type=Path, help="nowy katalog, a z --check katalog już zapisany")
    cli.add_argument("--check", action="store_true", help="tylko sprawdź zapisany katalog")
    args = cli.parse_args()
    if not args.check:
        export(args.katalog)
    verify(args.katalog)
    print("OK", len(CASES), "sieci,", sha256((args.katalog / "manifest.json").read_bytes()).hexdigest())
