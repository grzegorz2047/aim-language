"""Eksperyment Claude’a do planu AIM 6.0. Odczyt i reguła w jednym grafie.
Prototyp poza kompilatorem. Integracja, praca porcjami i demonstracja offline w AIM.

Wejście: B rekordów po 6 pól 8x8 (384 bajty 0..16). Sieć z Lab 02 podaje klasy każdego pola,
graf układa 8 najbardziej prawdopodobnych numerów, a stała reguła Luhna wybiera pierwszy zgodny
albo odmawia. Powody: 0 przyjęto, 1 brak zgodnej propozycji, 2 poniżej progu, 3 błędne wejście.
"""
import argparse
import io
import json
import math
import sys
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AIM = HERE.parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(AIM))

REPORT = HERE / "number-results.json"
MODEL = HERE / "number.onnx"
BATCH = 256
# Przy znikomej masie zgodnego numeru zaokrąglenie 1 - suma(mas)
# mogłoby zmienić odmowę w akceptację. Odmawiaj nawet przy wyłączonym progu oceny.
MIN_MASS = 1e-7
FIELDS, PIXELS, CLASSES = 6, 64, 10
OK, NO_VALID, UNSURE, BAD_INPUT = range(4)
# Suma Luhna: od prawej co druga cyfra jest podwajana. Pozycje 0, 2, 4 z sześciu.
LUHN = np.array([[2*d - 9*(2*d > 9) if i % 2 == 0 else d for d in range(10)] for i in range(FIELDS)], np.int64)


def _settings(k, threshold):
    if type(k) is not int or not 1 <= k <= 8:
        raise ValueError("Liczba propozycji musi wynosić od 1 do 8.")
    if not 0 <= threshold <= 1:
        raise ValueError("Próg musi należeć do zakresu 0…1.")


@lru_cache
def patterns(k):
    """Wszystkie układy rang, które mogą wejść do k najlepszych. Układ (r1..r6) jest gorszy lub
    równy od prod(r+1)-1 innych, więc wystarczą te z iloczynem do k. To nie jest przybliżenie."""
    _settings(k, 0)
    found = []
    def add(prefix, room):
        if len(prefix) == FIELDS:
            found.append(prefix)
            return
        for r in range(min(room, CLASSES)):
            add(prefix + (r,), room // (r + 1))
    add((), k)
    return np.array(sorted(found, key=lambda p: (sum(p), p)), np.int64)


def check(numbers):
    """Reguła. Dostaje same cyfry, nie zna wyników sieci."""
    return LUHN[np.arange(FIELDS), numbers].sum(-1) % 10 == 0


def _parts(fn, values):
    """Łącz tylko wyniki końcowe. Rozmiar tabel kandydatów nie rośnie z liczbą formularzy."""
    if len(values) <= BATCH:
        return fn(values)
    partial = [fn(values[i:i+BATCH]) for i in range(0, len(values), BATCH)]
    return tuple(np.concatenate(group) for group in zip(*partial))


def _rank(z, k, classes):
    order = np.argsort(-z, axis=2, kind="stable")[:, :, :8]
    ranked = np.take_along_axis(z, order, 2).astype(np.float64)
    loss = ranked[:, :, :1] - ranked
    # Odcięte klasy też mają masę, dlatego suma obejmuje wszystkie dziesięć.
    lse = np.log(np.exp(z.astype(np.float64) - ranked[:, :, :1]).sum(2)).sum(1)
    pat, col = patterns(k), np.arange(FIELDS)
    if classes < 8:
        pat = pat[(pat < classes).all(1)]
    cost = loss[:, col, pat].sum(2)
    pick = np.argsort(cost, axis=1, kind="stable")[:, :k]
    numbers = np.take_along_axis(order[:, col, pat], pick[:, :, None], 1)
    ranked_cost = np.take_along_axis(cost, pick, 1)
    mass = np.exp(-ranked_cost - lse[:, None])
    return numbers, ranked_cost, mass


def decide(z, k=8, threshold=0.0, *, classes=8):
    """Cyfry, powód, ocena i liczba zgodnych. Cyfry wolno odczytać wyłącznie przy powodzie OK."""
    _settings(k, threshold)
    if classes not in (3, 8) or z.ndim != 3 or z.shape[1:] != (FIELDS, CLASSES) or not np.isfinite(z).all():
        raise ValueError("Potrzebne skończone oceny klas [B,6,10] i limit 3 lub 8 klas.")
    return _parts(lambda block: _decide(block, k, threshold, classes), z)


def _decide(z, k, threshold, classes):
    numbers, _, mass = _rank(z, k, classes)
    valid = check(numbers)
    first = valid.argmax(1)
    row = np.arange(len(z))
    # Reszta masy spoza listy: losowy numer spełnia regułę w jednym przypadku na dziesięć.
    rest = np.maximum(0, 1 - mass.sum(1)) / 10
    selected = mass[row, first]
    supported = selected >= MIN_MASS
    sure = selected / np.maximum((mass * valid).sum(1) + rest, MIN_MASS)
    sure = np.where(valid.any(1) & supported, sure, 0)
    enough = supported & (sure >= threshold)
    reason = np.where(~valid.any(1), NO_VALID, np.where(enough, OK, UNSURE))
    return numbers[row, first], reason, sure, valid.sum(1)


def weights():
    import onnx
    from onnx.numpy_helper import to_array
    graph = onnx.load(AIM / "examples/lab2/fields.batch4.onnx").graph
    data = {t.name: to_array(t) for t in graph.initializer}
    layers = []
    for node in graph.node:
        if node.op_type == "Gemm":
            attr = {a.name: a.i for a in node.attribute}
            w = data[node.input[1]]
            layers.append((np.array(w if attr.get("transB") else w.T), np.array(data[node.input[2]]).reshape(-1)))
    if not layers or layers[0][0].shape[1] != PIXELS or layers[-1][0].shape[0] != CLASSES:
        raise ValueError("Nieznany układ wag czytnika.")
    return layers


def logits(layers, x):
    v = x.reshape(-1, PIXELS).astype(np.float64)
    for i, (w, bias) in enumerate(layers):
        if i:
            v = np.maximum(0, v)
        v = (v.astype(np.float64) @ w.T.astype(np.float64) + bias).astype(np.float32)
    return v


def run(layers, x, k=8, threshold=0.0):
    _settings(k, threshold)
    if (not isinstance(x, np.ndarray) or x.dtype != np.uint8 or x.ndim != 2
            or x.shape[1] != FIELDS * PIXELS):
        raise ValueError("Oczekiwano tablicy uint8[B,384].")
    return _parts(lambda block: _run(layers, block, k, threshold), x)


def _run(layers, x, k, threshold):
    fields = x.reshape(-1, FIELDS, PIXELS)
    numbers, reason, sure, count = decide(logits(layers, x).reshape(-1, FIELDS, CLASSES), k, threshold)
    bad = (x > 16).any(1) | (fields.max(2) == 0).any(1)
    reason = np.where(bad, BAD_INPUT, reason)
    out = np.where((reason == OK)[:, None], numbers + 48, 0).astype(np.uint8)
    return out, np.where(reason == OK, FIELDS, 0).astype(np.int64), reason.astype(np.int64), sure


def export(layers, k=8, threshold=0.0):
    """Ten sam przepis jako samodzielny ONNX ze standardowymi operacjami."""
    _settings(k, threshold)
    import onnx
    from onnx import TensorProto as T
    from onnx.helper import make_graph, make_model, make_node, make_opsetid, make_tensor_value_info as port
    from onnx.numpy_helper import from_array
    nodes, params = [], {}

    def const(name, value, dtype=np.int64):
        params[name] = np.asarray(value, dtype)
        return name

    def op(kind, *args, outputs=1, name=None, **attrs):
        out = [name or f"t{len(nodes)}"] if outputs == 1 else [f"t{len(nodes)}.{i}" for i in range(outputs)]
        nodes.append(make_node(kind, list(args), out, **attrs))
        return out[0] if outputs == 1 else out

    def shape(x, name, dims):
        return op("Reshape", x, const("shape." + name, dims))

    pat = patterns(k)
    flat = const("rule.patterns", pat + 8 * np.arange(FIELDS))
    axis1, axis2, zero = const("axis1", [1]), const("axis2", [2]), const("zero", 0)
    x = op("Cast", "input", to=T.DOUBLE)
    v = shape(x, "field", [-1, PIXELS])
    for i, (w, bias) in enumerate(layers):
        if i:
            v = op("Cast", op("Relu", v), to=T.DOUBLE)
        a = op("Cast", const(f"model.reader.layers.{i}.weight", w, np.float32), to=T.DOUBLE)
        c = op("Cast", const(f"model.reader.layers.{i}.bias", bias, np.float32), to=T.DOUBLE)
        v = op("Cast", op("Gemm", v, a, c, transB=1), to=T.FLOAT)
    ranked, order = op("TopK", v, const("ranks", [8]), outputs=2, axis=1, largest=1, sorted=1)
    ranked = op("Cast", ranked, to=T.DOUBLE)
    top = op("Slice", ranked, const("s0", [0]), const("s1", [1]), axis1)
    loss = shape(op("Sub", top, ranked), "loss", [-1, FIELDS * 8])
    mass10 = op("ReduceSum", op("Exp", op("Sub", op("Cast", v, to=T.DOUBLE), top)), axis1, keepdims=0)
    lse = op("ReduceSum", shape(op("Log", mass10), "lse", [-1, FIELDS]), axis1, keepdims=1)
    cost = op("ReduceSum", op("Gather", loss, flat, axis=1), axis2, keepdims=0)
    low, pick = op("TopK", cost, const("proposals", [min(k, len(pat))]), outputs=2, axis=1, largest=0, sorted=1)
    all_numbers = op("Gather", shape(order, "order", [-1, FIELDS * 8]), flat, axis=1)
    pick3 = op("Tile", op("Unsqueeze", pick, axis2), const("repeat", [1, 1, FIELDS]))
    numbers = op("GatherElements", all_numbers, pick3, axis=1)
    # check: osobna, stała tablica, bez połączenia z wynikami sieci.
    values = op("Gather", const("rule.luhn", LUHN.reshape(-1)),
                op("Add", numbers, const("rule.rows", 10 * np.arange(FIELDS))), axis=0)
    valid = op("Equal", op("Mod", op("ReduceSum", values, axis2, keepdims=0), const("rule.ten", 10)), zero)
    vint = op("Cast", valid, to=T.INT64)
    first = op("ArgMax", vint, axis=1, keepdims=1, select_last_index=0)
    some = op("Greater", op("ReduceSum", vint, axis1, keepdims=1), zero)
    mass = op("Exp", op("Sub", op("Neg", low), lse))
    rest = op("Div", op("Max", op("Sub", const("one", 1, np.float64), op("ReduceSum", mass, axis1, keepdims=1)),
                        const("none", 0, np.float64)), const("rule.chance", 10, np.float64))
    agree = op("ReduceSum", op("Mul", mass, op("Cast", valid, to=T.DOUBLE)), axis1, keepdims=1)
    selected = op("GatherElements", mass, first, axis=1)
    cutoff = const("rule.min_mass", MIN_MASS, np.float64)
    supported = op("GreaterOrEqual", selected, cutoff)
    sure = op("Div", selected, op("Max", op("Add", agree, rest), cutoff))
    sure = op("Where", op("And", some, supported), sure, "none")
    x2 = op("Cast", "input", to=T.INT64)
    high = op("Greater", op("ReduceMax", x2, axes=[1], keepdims=1), const("rule.max", 16))
    ink = op("ReduceMax", shape(x2, "ink", [-1, FIELDS, PIXELS]), axes=[2], keepdims=0)
    blank = op("Equal", op("ReduceMin", ink, axes=[1], keepdims=1), zero)
    enough = op("And", supported, op("GreaterOrEqual", sure, const("rule.threshold", threshold, np.float64)))
    reason = op("Where", enough, const("r.ok", OK), const("r.unsure", UNSURE))
    reason = op("Where", some, reason, const("r.none", NO_VALID))
    reason = op("Where", op("Or", high, blank), const("r.bad", BAD_INPUT), reason)
    good = op("Equal", reason, zero)
    chosen = op("GatherElements", numbers, op("Tile", op("Unsqueeze", first, axis2), "repeat"), axis=1)
    text = op("Add", op("Squeeze", chosen, axis1), const("ascii", 48))
    op("Cast", op("Where", good, text, zero), to=T.UINT8, name="output")
    op("Squeeze", op("Where", good, const("six", FIELDS), zero), axis1, name="length")
    op("Squeeze", reason, axis1, name="reason")
    op("Squeeze", sure, axis1, name="confidence")
    graph = make_graph(nodes, "aim6_proto", [port("input", T.UINT8, ["B", FIELDS * PIXELS])],
                       [port("output", T.UINT8, ["B", FIELDS]), port("length", T.INT64, ["B"]),
                        port("reason", T.INT64, ["B"]), port("confidence", T.DOUBLE, ["B"])],
                       [from_array(v, n) for n, v in params.items()])
    model = make_model(graph, opset_imports=[make_opsetid("", 17)], producer_name="aim6-proto")
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString(deterministic=True)


def audit(before, after):
    """Czy zmieniono wyłącznie wagi sieci? Reguła, próg i połączenia muszą zostać bez zmian."""
    import onnx
    def fixed(raw):
        m = onnx.load_model_from_string(raw)
        for t in m.graph.initializer:
            if t.name.startswith("model.reader.") and t.data_type == onnx.TensorProto.FLOAT:
                t.raw_data = b""
        return m.SerializeToString(deterministic=True)
    return fixed(before) == fixed(after)


def session(raw):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    return ort.InferenceSession(raw, o, providers=["CPUExecutionProvider"])


def digits():
    path = AIM / "dist/uci-digits.zip"
    if not path.is_file():
        raise ValueError("Pomiar wymaga lokalnego dist/uci-digits.zip. Bez archiwum użyj demo.")
    with zipfile.ZipFile(path) as z:
        items = [item for item in z.infolist() if item.filename == "optdigits.tes"]
        if len(items) != 1 or items[0].file_size > 1_048_576:
            raise ValueError("Brak pojedynczego optdigits.tes do 1 MiB.")
        data = np.loadtxt(io.StringIO(z.read(items[0]).decode("ascii")), delimiter=",", dtype=np.int64)
    if (data.shape != (1797, 65) or data.min() < 0 or data[:, :64].max() > 16 or data[:, 64].max() > 9):
        raise ValueError("Nieprawidłowy format optdigits.tes.")
    return data[:, :PIXELS].astype(np.uint8), data[:, PIXELS]


def sample(rng, labels, part, count):
    """Losuj numery z poprawną cyfrą kontrolną i dobierz do nich obrazy z podanej części zbioru."""
    n = np.zeros((count, FIELDS), np.int64)
    n[:, :-1] = rng.integers(0, 10, (count, FIELDS - 1))
    n[:, -1] = -LUHN[np.arange(FIELDS), n].sum(1) % 10
    assert check(n).all()
    images = np.zeros_like(n)
    for d in range(10):
        where = n == d
        images[where] = rng.choice(part[labels[part] == d], where.sum())
    return n, images


def methods(z):
    """Każda metoda: numer, ocena (większa = pewniejsza), -1 oznacza odmowę."""
    e = np.exp(z.astype(np.float64) - z.max(2, keepdims=True))
    top = z.argmax(2)
    result = {"próg najsłabszego pola": (top, (1 / e.sum(2)).min(1))}
    for k in (1, 2, 4, 8):
        number, reason, sure, _ = decide(z, k)
        result[f"{k} propozycji + reguła"] = (number, np.where(reason == OK, sure, -1.0))
    return result


def threshold_for(score, right, limit):
    """Najniższy próg, przy którym błędne są najwyżej ułamkiem limit wszystkich rekordów."""
    order = np.argsort(-score, kind="stable")
    s, wrong = score[order], np.cumsum(~right[order])
    # Koniec grupy równych ocen: próg przyjmuje całą grupę albo nic.
    last = np.r_[s[1:] != s[:-1], True]
    fine = last & (wrong <= limit * len(s)) & (s >= 0)
    return float(s[np.flatnonzero(fine)[-1]]) if fine.any() else math.inf


def _summary(rows):
    v = np.asarray(rows)
    return {k: [float(np.median(v[:, i])), float(v[:, i].min()), float(v[:, i].max())]
            for i, k in enumerate(("correct", "wrong"))}


def measure(layers, count=6000, splits=20, limit=0.005):
    images, labels = digits()
    z = logits(layers, images)
    rows = {}
    single = float((z.argmax(1) == labels).mean())
    chosen = []
    for seed in range(splits):
        rng = np.random.default_rng(1000 + seed)
        mix = rng.permutation(len(labels))
        half = mix[:len(mix) // 2], mix[len(mix) // 2:]
        (n1, i1), (n2, i2) = (sample(rng, labels, p, count) for p in half)
        a, b = methods(z[i1]), methods(z[i2])
        for name in a:
            t = threshold_for(a[name][1], (a[name][0] == n1).all(1), limit)
            number, score = b[name]
            take, right = score >= t, (number == n2).all(1)
            rows.setdefault(name, []).append((100 * (take & right).mean(), 100 * (take & ~right).mean()))
            if name.startswith("8"):
                chosen.append(t)
        number, score = b["8 propozycji + reguła"]
        take, right = score >= 0, (number == n2).all(1)
        rows.setdefault("8 propozycji + reguła, bez progu", []).append(
            (100 * (take & right).mean(), 100 * (take & ~right).mean()))
        plain = (z[i2].argmax(2) == n2).all(1)
        rows.setdefault("najwyższa klasa, bez reguły i progu", []).append((100 * plain.mean(), 100 * (~plain).mean()))
    base, best = (np.array(rows[k])[:, 0] for k in ("1 propozycji + reguła", "8 propozycji + reguła"))
    report = {"images": len(labels), "single_field": 100 * single, "numbers_per_split": count, "splits": splits,
              "error_target": 100 * limit, "threshold_median": float(np.median(chosen)), "methods": {}}
    for name, v in rows.items():
        report["methods"][name] = _summary(v)
    if not math.isfinite(report["threshold_median"]):
        raise ValueError("Brak skończonego progu. Użyj większej liczby numerów.")
    # Losowa sieć o dużych wynikach: próg z dobrej sieci jej nie zatrzyma, reguła tylko ogranicza numery.
    rng = np.random.default_rng(77)
    n, i = sample(rng, labels, np.arange(len(labels)), count)
    taken = []
    for _ in range(10):
        wild = [(rng.normal(0, 1, w.shape).astype("f4"), rng.normal(0, 1, b.shape).astype("f4")) for w, b in layers]
        number, reason, _, _ = decide(logits(wild, images)[i], 8, report["threshold_median"])
        ok = reason == OK
        assert check(number[ok]).all()
        taken.append((100 * ok.mean(), 100 * (ok & (number != n).any(1)).mean()))
    report["random_confident"] = {"accepted": [float(v) for v in sorted(t[0] for t in taken)],
                                  "accepted_wrong": [float(v) for v in sorted(t[1] for t in taken)]}
    report["gain_8_over_1"] = [float(np.median(best - base)), float((best - base).min()), float((best - base).max())]
    return report


def _margin(z):
    """Sam odstęp ocen nie rozróżnia przypadków z jednym zgodnym numerem."""
    numbers, cost, _ = _rank(z, 8, 8)
    valid = check(numbers)
    good = np.sort(np.where(valid, cost, np.inf), axis=1)
    first = np.where(np.isfinite(good[:, 0]), good[:, 0], 0)
    return np.minimum(good[:, 1] - first, 1e6), valid.sum(1)


def equal_budget(layers, count=6000, splits=20):
    """Dobierz próg do błędu jednej propozycji na pierwszej połowie obrazów."""
    images, labels = digits()
    z = logits(layers, images)
    rows = {}
    baseline = "1 propozycja, bez progu"
    matched = "8 propozycji, ten sam blad"
    for seed in range(splits):
        rng = np.random.default_rng(1000 + seed)
        mix = rng.permutation(len(labels))
        half = mix[:len(mix) // 2], mix[len(mix) // 2:]
        (n1, i1), (n2, i2) = (sample(rng, labels, p, count) for p in half)
        a, b = z[i1], z[i2]

        def put(name, take, num):
            ok = (num == n2).all(1)
            rows.setdefault(name, []).append((100 * (take & ok).mean(), 100 * (take & ~ok).mean()))

        na, ra, _, _ = decide(a, 1)
        nb, rb, _, _ = decide(b, 1)
        limit = ((ra == OK) & (na != n1).any(1)).mean()
        put(baseline, rb == OK, nb)
        for name, classes in ((matched, 8), ("8 propozycji, tylko 3 klasy", 3)):
            na, ra, sa, _ = decide(a, classes=classes)
            nb, rb, sb, cb = decide(b, classes=classes)
            right = (na == n1).all(1)
            t = threshold_for(np.where(ra == OK, sa, -1), right, limit)
            put(name, (rb == OK) & (sb >= t), nb)
            if classes == 8:
                ma, _ = _parts(_margin, a)
                mb, _ = _parts(_margin, b)
                put("numer bez konkurenta, bez progu", cb == 1, nb)
                t = threshold_for(np.where(ra == OK, ma, -1), right, limit)
                put("8 propozycji, sama przewaga", (rb == OK) & (mb >= t), nb)
    rows["roznica"] = np.asarray(rows[matched]) - np.asarray(rows[baseline])
    return {name: _summary(v) for name, v in rows.items()}


def demo_rows():
    """Próbki z czterech ręcznie narysowanych pól AIM Lab 02."""
    from examples.lab2.demo import pixels

    path = AIM / "examples/lab2/year.txt"
    fields = pixels(path.read_text(encoding="utf-8-sig")).astype(np.uint8)
    rows = fields[[[0, 1, 2, 3, 0, 2], [0, 1, 2, 3, 0, 2], [0, 1, 2, 3, 0, 1],
                   [0, 1, 1, 1, 1, 3], [0, 1, 2, 3, 0, 2]]]
    rows[1, 1, 6] = 16  # Jeden dodatkowy piksel na polu z zerem.
    rows[4, 1] = 0
    return rows.reshape(len(rows), FIELDS * PIXELS)


def demo():
    data = demo_rows()
    out, size, reason, score = session(MODEL.read_bytes()).run(None, {"input": data})
    plain = logits(weights(), data).reshape(-1, FIELDS, CLASSES).argmax(2)
    labels = ("202622", "202622 + kropka", "202620", "200006", "puste pole")
    reasons = ("przyjęto", "brak zgodnej propozycji", "poniżej progu", "błędne wejście")
    print("Rysunek          Sieć     Graf     Ocena   Decyzja")
    for title, top, row, n, r, value in zip(labels, plain, out, size, reason, score, strict=True):
        text = bytes(row[:n]).decode("ascii") or "------"
        shown = f"{value:.4f}" if r in (OK, UNSURE) else "     -"
        print(f"{title:16} {''.join(map(str, top))}   {text}   {shown}  {reasons[r]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Przykłady z Lab 02 bez archiwum UCI.")
    build = commands.add_parser("build", help="Wyeksportuj ONNX z progiem z raportu.")
    build.add_argument("--report", type=Path, default=REPORT)
    build.add_argument("-o", "--output", type=Path, required=True)
    survey = commands.add_parser("measure", help="Pomiar na lokalnym dist/uci-digits.zip.")
    survey.add_argument("--count", type=int, default=6000)
    survey.add_argument("--splits", type=int, default=20)
    survey.add_argument("--equal", action="store_true", help="Dodaj próbę ze wspólnym budżetem błędu.")
    survey.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "demo":
            demo()
            return
        suffix = ".onnx" if args.command == "build" else ".json"
        if args.output.suffix.lower() != suffix:
            raise ValueError(f"Wybierz plik z rozszerzeniem {suffix}.")
        if args.output.exists() or args.output.is_symlink():
            raise ValueError("Plik istnieje. Podaj nową nazwę przez -o.")
        layers = weights()
        if args.command == "build":
            threshold = json.loads(args.report.read_text("utf-8"))["threshold_median"]
            raw = export(layers, 8, float(threshold))
        else:
            if not 1 <= args.count <= 6000 or not 1 <= args.splits <= 20:
                raise ValueError("Zakres doświadczenia to 1…6000 numerów i 1…20 podziałów.")
            report = measure(layers, args.count, args.splits)
            if args.equal:
                report["equal_budget"] = equal_budget(layers, args.count, args.splits)
            raw = (json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False) + "\n").encode()
        with args.output.open("xb") as target:
            target.write(raw)
        print(f"{args.output} ({len(raw)} B)")
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"propose: {exc}\n")


if __name__ == "__main__":
    main()
