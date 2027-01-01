"""Zgodność z oryginałem, w którym wymiary podano dopiero w --dim.

Zwykłe porównanie dotyczy programu i wersji przygotowanej do tłumaczenia. Tutaj sprawdzamy resztę
drogi: czy ta wersja naprawdę pochodzi z oryginału oraz czy program liczy to samo co on.
Kontrola budowy celowo nie korzysta z niczego, co zapisano podczas przygotowania.
"""

from contextlib import contextmanager
from hashlib import sha256
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx

from .branches import flat_nodes, subgraphs
from .build import standard_domain
from .precompute import PRECOMPUTED
from .verify import _attributes, _difference, _inputs, _layout, _run, _tensor_key, make_session


NOTES = [
    "Liczby policzono na jednym wątku. Na kilku wątkach oryginał może dać inne ostatnie bity.",
    "ONNX Runtime inaczej optymalizuje plik z nieustalonym wymiarem, więc ostatnie bity wyniku "
    "nietkniętego pliku mogą się różnić. Sama ta różnica nie jest błędem.",
]


def _node(node):
    """Wszystko, co wpływa na obliczenia. Opisy typów w gałęziach if celowo pomijamy."""
    key = (node.domain, node.op_type, node.overload, tuple(node.input), tuple(node.output), _attributes(node))
    if node.op_type != "If":
        return key
    return *key, [([_node(inner) for inner in branch.node], [v.name for v in branch.output],
                   len(branch.initializer)) for branch in subgraphs(node)]


def _uses(node):
    return {*node.input, *(name for branch in (subgraphs(node) if node.op_type == "If" else ())
                           for inner in branch.node for name in inner.input)}


def _influence(graph, ready=()):
    """Nazwy, od których zależy którekolwiek wyjście. Dalej niż do gotowych stałych nie sięgamy."""
    found, waiting = set(), [v.name for v in graph.output]
    made = {node.output[0]: node for node in graph.node}
    while waiting:
        name = waiting.pop()
        if name not in found:
            found.add(name)
            if name in made and name not in ready:
                waiting += _uses(made[name])
    return found


def _from_sizes(graph):
    """Wyniki, które zależą od wejścia wyłącznie przez rozmiar jakiegoś tensora."""
    data, sized = {graph.input[0].name}, set()
    for node in graph.node:
        name = node.output[0]
        if node.op_type in ("Shape", "Size"):
            sized.add(name)
        elif node.op_type != "Constant" and (node.op_type not in PRECOMPUTED or not data.isdisjoint(node.input)):
            data.add(name)
        elif not sized.isdisjoint(node.input):
            sized.add(name)
    return sized - data


def check_structure(sized, pairs):
    """Potwierdź, że wersja do tłumaczenia pochodzi z oryginału z wymiarami z --dim.

    Każde działanie oryginału jest w niej bez zmian, stało się stałą zależną tylko od rozmiaru albo
    przestało wpływać na wyjście. Każda inna różnica to odmowa.
    """
    def refuse(what):
        raise ValueError(f"Wersja sieci przygotowana z --dim nie odpowiada oryginałowi: {what}.")

    source, model = standard_domain(sized.source), sized.model
    a, b = source.graph, model.graph
    opened, bound = sized.opened.type.tensor_type, a.input[0].type.tensor_type
    if opened.elem_type != bound.elem_type or len(opened.shape.dim) != len(bound.shape.dim):
        refuse("inny typ wejścia")
    for i, (before, after) in enumerate(zip(opened.shape.dim, bound.shape.dim)):
        size = before.dim_value if before.WhichOneof("value") == "dim_value" else pairs.get(
            before.dim_param or f"{a.input[0].name}:{i}")
        if size is None or after.dim_value != size:
            refuse(f"inny wymiar {i} wejścia")
    if (source.ir_version != model.ir_version
            or [(v.domain, v.version) for v in source.opset_import] != [
                (v.domain, v.version) for v in model.opset_import]
            or [(v.name, _layout(v)) for v in a.input] != [(v.name, _layout(v)) for v in b.input]
            or [v.name for v in a.output] != [v.name for v in b.output]):
        refuse("inna wersja, wejście lub wyjście")

    made = {node.output[0]: (i, node) for i, node in enumerate(a.node)}
    weights = {t.name: t for t in a.initializer}
    names = [a.input[0].name, *weights, *made]
    if len(set(names)) != len(a.node) + len(a.initializer) + 1:
        refuse("powtórzone nazwy w oryginale")
    kept, last = set(), -1
    for node in b.node:
        place, original = made.get(node.output[0], (-1, None))
        if original is None or _node(original) != _node(node):
            refuse(f"inne działanie {node.op_type}, które daje {node.output[0]!r}")
        if place <= last:
            refuse(f"inna kolejność działania, które daje {node.output[0]!r}")
        last = place
        kept.add(node.output[0])
    sizes, ready, stored = _from_sizes(a), set(), set()
    tests = {node.input[0] for node in a.node if node.op_type == "If"}
    for tensor in b.initializer:
        name = tensor.name
        if name in stored:
            refuse(f"powtórzona waga {name!r}")
        stored.add(name)
        if name in weights:
            if _tensor_key(weights[name]) != _tensor_key(tensor):
                refuse(f"inna waga {name!r}")
        elif name in kept or name not in sizes or name in tests:
            refuse(f"stała {name!r} nie zależy tylko od rozmiaru wejścia")
        else:
            ready.add(name)
    before, after = _influence(a), _influence(a, ready)
    for name in names[1:]:
        what = f"wynik {name!r}" if name in made else f"waga {name!r}"
        present = name in kept or name in ready or name in weights and name in stored
        if name in after and not present:
            refuse(f"brakuje rzeczy potrzebnej na wyjściu, {what}")
        if name not in after and name in before and present:
            refuse(f"została zbędna {what}")
        if name not in before and not present:
            refuse(f"zniknęło coś, co było zbędne już w oryginale, {what}")
    return {"exact": True, "operations": len(a.node), "unchanged": len(kept), "precomputed": len(ready),
            "unneeded": len(a.node) - len(kept) - len(ready)}


def _tensor_digest(tensor, folder):
    digest = sha256(repr((tensor.data_type, tuple(tensor.dims))).encode())
    if tensor.data_location != onnx.TensorProto.EXTERNAL:
        digest.update(onnx.numpy_helper.to_array(tensor).tobytes())
        return digest.hexdigest()
    place = {item.key: item.value for item in tensor.external_data}
    with open(folder / place["location"], "rb") as file:
        file.seek(int(place.get("offset", 0)))
        left = int(place["length"])
        while left:
            part = file.read(min(left, 1 << 20))
            if not part:
                raise ValueError("ONNX Runtime zapisał niepełną sieć po optymalizacji.")
            digest.update(part)
            left -= len(part)
    return digest.hexdigest()


def _rename_branches(graph, scope, names, inside=False):
    """Nadaj wynikom i wagom w gałęziach if nowe nazwy z names, razem z ich użyciami.

    ONNX Runtime bywa niekonsekwentny: tak samo nazywa wynik w gałęzi i poza nią, a wagę utworzoną w gałęzi zapisuje
    dwa razy. Takiego pliku sam potem nie otwiera.
    """
    if inside:
        for tensor in graph.initializer:  # Powtórzona waga dostaje dwie nazwy, a działania biorą drugą.
            old, tensor.name = tensor.name, next(names)
            scope[old] = tensor.name
    for node in graph.node:
        node.input[:] = [scope.get(name, name) for name in node.input]
        for branch in subgraphs(node) if node.op_type == "If" else ():
            _rename_branches(branch, dict(scope), names, inside=True)
        if inside:
            new = [name and next(names) for name in node.output]
            scope.update(zip(node.output, new))
            node.output[:] = new
    for value in (*graph.output, *graph.value_info) if inside else ():
        value.name = scope.get(value.name, value.name)


class _Optimized:
    """Sieć, którą ONNX Runtime naprawdę uruchamia, zapisana jako skróty.

    Skrót wyniku obejmuje działanie, atrybuty, bajty wag i skróty argumentów, czyli całą drogę od wejścia.
    Równe skróty wyjść oznaczają więc te same obliczenia. Nazwy i działania bez wpływu na wynik pomijamy.
    """

    def __init__(self, model, what, x):
        # Po błędzie Windows może jeszcze trzymać plik otwarty. Ważniejszy jest wtedy powód odmowy.
        with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            self.folder, self.digests = Path(folder), {}
            path = self.folder / "siec.onnx"
            try:
                make_session(model, save=path)  # Sesja znika od razu, więc pliki są już zamknięte.
            except ValueError as exc:
                raise ValueError(f"{what}: {exc}") from exc
            saved = onnx.load(path, load_external_data=False)
            self.opsets = {item.domain or "ai.onnx": item.version for item in saved.opset_import}
            self.raw = self.form(saved.graph, {})  # Kształty w Reshape tak, jak je zapisano.
            try:
                self.measured = self.form(saved.graph, self.reshaped(saved, x))
            except ValueError:
                self.measured = None

    def form(self, graph, shapes):
        """Skróty wyjść oraz wszystkie działania jako pary: nazwy wyników i skrót."""
        self.shapes, self.nodes = shapes, []
        return self.visit(graph, {value.name: f"wejście {i}" for i, value in enumerate(graph.input)}), self.nodes

    def tensor(self, tensor):
        key = tensor.SerializeToString()  # Duża waga to tutaj tylko miejsce w osobnym pliku.
        if key not in self.digests:
            self.digests[key] = _tensor_digest(tensor, self.folder)
        return self.digests[key]

    def reshaped(self, saved, x):
        """Prawdziwe wymiary po Reshape ze stałym kształtem.

        Ten sam kształt bywa zapisany liczbami albo jako 0 i -1. Nie bierzemy go z przygotowania, bo ONNX Runtime
        mógł policzyć go inaczej. Wymiary nie zależą od danych, więc wystarczy jedno wejście x.
        """
        fixed = {tensor.name for tensor in saved.graph.initializer}
        reshaped = [node.output[0] for node in saved.graph.node if node.op_type == "Reshape" and node.input[1] in fixed]
        if not reshaped:
            return {}
        measured = onnx.ModelProto.FromString(saved.SerializeToString())  # Duże wagi są w osobnym pliku.
        graphs = [measured.graph, *(branch for _, node in flat_nodes(measured.graph) if node.op_type == "If"
                                    for branch in subgraphs(node))]
        taken = {name for graph in graphs for node in graph.node for name in (*node.input, *node.output)} | {
            item.name for graph in graphs for item in (*graph.input, *graph.initializer)}
        names = (name for i in count() if (name := f"aim_{i}") not in taken)
        _rename_branches(measured.graph, {}, names)
        outputs = [next(names) for _ in reshaped]
        for name, output in zip(reshaped, outputs):
            measured.graph.node.append(onnx.helper.make_node("Shape", [name], [output]))
            measured.graph.output.append(onnx.ValueInfoProto(name=output))
        path = self.folder / "wymiary.onnx"
        onnx.save(measured, path)
        found = _run(make_session(path, optimize=False), outputs, {saved.graph.input[0].name: x}, 0)
        return {name: shape.tolist() for name, shape in zip(reshaped, found)}

    def attributes(self, node, scope):
        found = {attr.name: self.visit(attr.g, scope, inside=True) if attr.type == attr.GRAPH else
                 self.tensor(attr.t) if attr.type == attr.TENSOR else
                 repr(onnx.helper.get_attribute_value(attr)) for attr in node.attribute}
        domain = node.domain or "ai.onnx"
        try:  # W gałęziach if ONNX Runtime raz dopisuje wartości domyślne, a raz nie.
            schema = onnx.defs.get_schema(node.op_type, self.opsets[domain], "" if domain == "ai.onnx" else domain)
        except (KeyError, onnx.defs.SchemaError):
            return sorted(found.items())  # Własne działanie ONNX Runtime.
        for name, attr in schema.attributes.items():
            if attr.default_value.type:
                found.setdefault(name, repr(onnx.helper.get_attribute_value(attr.default_value)))
        return sorted(found.items())

    def visit(self, graph, scope, inside=False):
        scope = {**scope, **{t.name: self.tensor(t) for t in graph.initializer}}
        for node in graph.node:
            attributes = self.attributes(node, scope)
            args = [scope[name] if name else "" for name in node.input]
            if not inside and node.output[0] in self.shapes:
                args[1], attributes = self.shapes[node.output[0]], ()
            key = sha256(repr((node.domain, node.op_type, attributes, args)).encode()).hexdigest()
            scope.update({name: f"{key} {i}" for i, name in enumerate(node.output) if name})
            self.nodes.append((node.output, key))
        return [scope[value.name] for value in graph.output]


def check_optimized(sized, candidate, cases=None, auto=True):
    """Odmów, gdy ONNX Runtime po optymalizacji liczy oryginał inaczej niż program o sprawdzonej budowie.

    Próby mogą takiej różnicy nie pokazać, dlatego porównujemy same sieci po optymalizacji. Różnią się, gdy
    ONNX Runtime nie zamienia rozmiaru na stałą, zamienia go na inną liczbę albo łączy działania w innej kolejności.
    """
    source = sized.source
    _, x = next(_inputs(cases, auto, _layout(source.graph.input[0])))
    bound = _Optimized(source, "Oryginał z wpisanymi wymiarami", x)
    program = _Optimized(candidate, "Program AIM", x)
    left, right = bound.raw, program.raw
    measured = bound.measured and program.measured
    if left[0] != right[0] and measured:
        left, right = bound.measured, program.measured
    if left[0] == right[0]:
        return
    reason = ("Oryginał i program mogłyby więc dać inne bity, nawet gdy próby tego nie pokazują. "
              "AIM nie tworzy takiego programu.")
    made = {node.output[0]: node.op_type for _, node in flat_nodes(source.graph)}
    known = {key for _, key in right[1]}
    # Nazwy działań bierzemy z oryginału. Przy f16 ONNX Runtime dopisuje wynikowi przedrostek.
    names = [name for outputs, key in left[1] if key not in known for output in outputs
             if (name := output.removeprefix("InsertedPrecisionFreeCast_")) in made]
    gone = _from_sizes(source.graph) - {node.output[0] for node in sized.model.graph.node}
    kept = next((name for name in names if name in gone), None)
    if kept is not None:
        raise ValueError(f"ONNX Runtime nie zamienia na stałą działania {made[kept]}, które daje {kept!r}, choć zależy "
                         f"ono tylko od rozmiaru wejścia. Dlatego inaczej optymalizuje oryginał niż program. {reason}")
    if not measured:
        raise ValueError("Nie udało się porównać oryginału i programu po optymalizacji, bo ONNX Runtime nie uruchamia "
                         "kopii sieci, którą sam zapisał. Sam oryginał działa. AIM nie tworzy programu bez tego "
                         "porównania.")
    first = names[0] if names else next(
        value.name for value, a, b in zip(source.graph.output, left[0], right[0]) if a != b)
    raise ValueError(f"ONNX Runtime inaczej optymalizuje oryginał niż program, choć bez optymalizacji oba liczą to samo. "
                     f"Pierwsza różnica dotyczy działania {made[first]}, które daje {first!r}. {reason}")


def check_same_optimized(original, candidate, cases=None, auto=True):
    """Odmów, gdy ONNX Runtime optymalizuje wzorzec i program o tej samej budowie na dwa różne sposoby.

    W gałęziach if ONNX Runtime dopisuje własne nazwy i nie sprawdza, czy są wolne. Taka sama nazwa w programie
    po cichu zmienia wtedy obliczenia, a próby nie muszą tego pokazać.
    """
    _, x = next(_inputs(cases, auto, _layout(original.graph.input[0])))
    left, right = _Optimized(original, "Wzorzec", x), _Optimized(candidate, "Program AIM", x)
    if left.raw[0] == right.raw[0] or left.measured and right.measured and left.measured[0] == right.measured[0]:
        return
    raise ValueError("ONNX Runtime inaczej optymalizuje wzorzec niż program, choć mają tę samą budowę. Zwykle winna jest "
                     "nazwa w programie lub wzorcu taka sama jak nazwa, którą ONNX Runtime dopisuje w gałęzi if. "
                     "Na innych danych wyniki mogłyby się różnić, więc AIM nie przyjmuje takiego programu.")


@contextmanager
def _showing(model, names):
    """Dodatkowe wyjścia na czas bloku. ONNX Runtime sam ustala ich typ."""
    graph, count = model.graph, len(model.graph.output)
    known = {v.name for v in graph.output}
    graph.output.extend(onnx.ValueInfoProto(name=name) for name in names if name not in known)
    try:
        yield model
    finally:
        del graph.output[count:]


class _Tally:
    """Licznik prób z innymi bitami i największej różnicy między dwiema sieciami."""

    def __init__(self, stage):
        self.stage, self.cases, self.mismatches = stage, 0, 0
        self.absolute = self.relative = 0.0
        self.nonfinite, self.first = False, None

    def case(self, pairs, x, index, user_count):
        """pairs to trójki (nazwa, oryginał, program) z jednej próby."""
        self.cases += 1
        same = True
        for name, expected, actual in pairs:
            alike = (expected.dtype, expected.shape) == (actual.dtype, actual.shape)
            if alike and expected.tobytes() == actual.tobytes():
                continue
            same = False
            if alike:
                self.measure(expected, actual)
            if self.first is None:
                if alike:
                    self.first = _difference(expected, actual, x, index, user_count, None)
                else:
                    self.first = {"index": index, "position": None,
                                  "reference": f"{expected.dtype} {list(expected.shape)}",
                                  "candidate": f"{actual.dtype} {list(actual.shape)}"}
                self.first.update(stage=self.stage, tensor=name)
        self.mismatches += not same

    def measure(self, expected, actual):
        a, b = expected.astype(np.float64), actual.astype(np.float64)
        finite = np.isfinite(a) & np.isfinite(b)
        self.nonfinite = self.nonfinite or bool((~finite & (a != b)).any())
        if finite.any():
            gap = np.abs(a[finite] - b[finite])
            size = np.maximum(np.abs(a[finite]), np.abs(b[finite]))
            self.absolute = max(self.absolute, float(gap.max()))
            self.relative = max(self.relative, float((gap / np.where(size, size, 1)).max()))

    def report(self):
        return {"exact": not self.mismatches, "cases": self.cases, "mismatches": self.mismatches,
                "max_absolute": self.absolute, "max_relative": self.relative,
                "nonfinite": self.nonfinite, "first_mismatch": self.first}


def _session(model, optimize, what):
    try:
        return make_session(model, optimize=optimize)
    except ValueError as exc:
        raise ValueError(f"{what}: {exc}") from exc


def compare_origin(sized, candidate, cases, auto, matched):
    """Porównaj program z oryginałem na tych samych próbach co compare.

    matched mówi, że działania programu odpowiadają kolejno działaniom sized.model. Bez tego
    zestawiamy tylko wyniki końcowe. Przy kilku wyjściach każde ma własny wpis.
    """
    info = _layout(sized.source.graph.input[0])
    user_count = 0 if cases is None else len(cases)
    entry = sized.source.graph.input[0].name

    def compare(stage, optimize, pairs, what, constants=(), separate=False):
        """pairs to nazwy w oryginale i w programie, a constants to nazwy i gotowe wartości.

        Wszystko liczy jedna sesja na model. separate daje osobny raport dla każdej pary.
        """
        names = [*(name for name, _ in pairs), *(name for name, _ in constants)]
        others = list(dict.fromkeys(other for _, other in pairs))
        with _showing(sized.source, names) as model:
            left = _session(model, optimize, what)
        with _showing(candidate, others) as model:
            right = _session(model, optimize, "Program AIM")
        tallies = [_Tally(stage) for _ in pairs] if separate else [_Tally(stage)]
        for index, x in _inputs(cases, auto, info):
            try:
                expected = _run(left, names, {entry: x}, index)
            except ValueError as exc:
                raise ValueError(f"{what}: {exc}") from exc
            actual = dict(zip(others, _run(right, others, {candidate.graph.input[0].name: x}, index)))
            found = [*(actual[other] for _, other in pairs), *(value for _, value in constants)]
            triples = list(zip(names, expected, found, strict=True))
            for tally, part in zip(tallies, [[item] for item in triples] if separate else [triples], strict=True):
                tally.case(part, x, index, user_count)
            del expected, actual, found, triples, part  # Inaczej w następnej próbie byłyby w pamięci cztery komplety.
        return [tally.report() for tally in tallies]

    finals = [(x.name, y.name) for x, y in zip(sized.source.graph.output, candidate.graph.output, strict=True)]
    several = len(finals) > 1
    bound, opened = "Oryginał z wpisanymi wymiarami", "Nietknięty oryginał"

    def outputs(stage, optimize, what):
        found = compare(stage, optimize, finals, what, separate=True)
        for i, part in enumerate(found if several else ()):
            if part["first_mismatch"]:
                part["first_mismatch"].update(output=i, output_name=finals[i][0])
        return found

    def shown(parts):
        return [{"position": i, "reference": name, "candidate": other, **part}
                for i, ((name, other), part) in enumerate(zip(finals, parts))] if several else parts[0]

    final = outputs("final", True, bound)
    report = {"finals" if several else "final": shown(final), "layers": None}
    if matched:
        pairs = [(x.output[0], y.output[0]) for x, y in zip(sized.model.graph.node, candidate.graph.node)]
        made = {node.output[0] for node in sized.source.graph.node}
        constants = [(t.name, onnx.numpy_helper.to_array(t)) for t in sized.model.graph.initializer if t.name in made]
        report["layers"] = {"tensors": len(pairs), "precomputed": len(constants),
                            **compare("layer", False, pairs, bound, constants)[0]}
    with sized.untouched():
        plain = outputs("untouched", False, opened)
        report["untouched"] = {"plain": shown(plain),
                               "optimized": shown(outputs("untouched_optimized", True, opened))}
    parts = [part for part in (report["layers"], *final, *plain) if part]
    report.update(exact=all(part["exact"] for part in parts),
                  only_after_optimization=all(part["exact"] for part in plain) and not all(part["exact"] for part in final)
                  and (report["layers"] is None or report["layers"]["exact"]),
                  first_mismatch=next((part["first_mismatch"] for part in parts if not part["exact"]), None),
                  notes=NOTES)
    return report
