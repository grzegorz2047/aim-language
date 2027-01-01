"""Zgodność z oryginałem, w którym wymiary podano dopiero w --dim.

Zwykłe porównanie dotyczy programu i wersji przygotowanej do tłumaczenia. Tutaj sprawdzamy resztę
drogi: czy ta wersja naprawdę pochodzi z oryginału oraz czy program liczy to samo co on.
Kontrola budowy celowo nie korzysta z niczego, co zapisano podczas przygotowania.
"""

from contextlib import contextmanager
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx

from .branches import subgraphs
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
    """Nazwy, od których zależy wyjście. Dalej niż do gotowych stałych nie sięgamy."""
    found, waiting = set(), [graph.output[0].name]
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


def _sizes_only(source, names):
    """Wycinek oryginału, który daje wyniki names. Duże wagi, z których liczy się tylko rozmiar, to wejścia."""
    graph = source.graph
    values, measured = set(names), set()  # Potrzebna wartość albo sam rozmiar.
    for node in reversed(graph.node):
        if node.output[0] in values:
            (measured if node.op_type in ("Shape", "Size") else values).update(_uses(node))
        elif node.output[0] in measured:
            measured.update(_uses(node))

    def hollow(name, tensor):
        # Mniejsze tablice bywają wymiarami lub osiami, więc zostają.
        return name not in values and math.prod(tensor.dims) > 64

    result = onnx.ModelProto(ir_version=source.ir_version, opset_import=source.opset_import)
    result.graph.name = "rozmiary"
    result.graph.input.extend(graph.input)

    def enter(name, tensor):
        result.graph.input.append(onnx.helper.make_tensor_value_info(name, tensor.data_type, tensor.dims))

    for tensor in graph.initializer:
        if tensor.name in values | measured:
            if hollow(tensor.name, tensor):
                enter(tensor.name, tensor)
            else:
                result.graph.initializer.append(tensor)
    for node in graph.node:
        name = node.output[0]
        if name in values or name in measured:
            if node.op_type == "Constant" and hollow(name, node.attribute[0].t):
                enter(name, node.attribute[0].t)
            else:
                result.graph.node.append(node)
    result.graph.output.extend(onnx.ValueInfoProto(name=name) for name in names)
    return result


def check_folding(sized):
    """Odmów, gdy ONNX Runtime nie zamienia w oryginale na stałą tego, co program ma gotowe.

    Oryginał i program byłyby wtedy po optymalizacji różnymi sieciami. Próby mogą tego nie pokazać,
    dlatego pytamy samego ONNX Runtime, czy po optymalizacji wycinka zostało jakieś działanie.
    """
    source = sized.source
    made = {node.output[0]: node.op_type for node in source.graph.node}
    names = [tensor.name for tensor in sized.model.graph.initializer if tensor.name in made]
    if not names:
        return
    with TemporaryDirectory() as folder:
        path = Path(folder) / "rozmiary.onnx"
        make_session(_sizes_only(source, names), save=path)
        left = onnx.load(path).graph.node
    if not left:
        return
    sizes = _from_sizes(source.graph)
    # Nazwę działania bierzemy z oryginału, bo ONNX Runtime wstawia też własne, np. Cast przy f16.
    first = next((name for node in left for name in node.output if name in sizes), names[0])
    raise ValueError(
        f"ONNX Runtime nie zamienia na stałą działania {made[first]}, które daje {first!r}, choć zależy "
        "ono tylko od rozmiaru wejścia. Oryginał i program byłyby więc inaczej optymalizowane i mogłyby dać inne "
        "ostatnie bity, nawet gdy próby tego nie pokazują. AIM nie tworzy takiego programu.")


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
    zestawiamy tylko wynik końcowy.
    """
    info = _layout(sized.source.graph.input[0])
    user_count = 0 if cases is None else len(cases)
    entry, output = sized.source.graph.input[0].name, sized.source.graph.output[0].name

    def compare(stage, optimize, pairs, what, constants=()):
        """pairs to nazwy w oryginale i w programie, a constants to nazwy i gotowe wartości."""
        names = [*(name for name, _ in pairs), *(name for name, _ in constants)]
        others = list(dict.fromkeys(other for _, other in pairs))
        with _showing(sized.source, names) as model:
            left = _session(model, optimize, what)
        with _showing(candidate, others) as model:
            right = _session(model, optimize, "Program AIM")
        tally = _Tally(stage)
        for index, x in _inputs(cases, auto, info):
            try:
                expected = _run(left, names, {entry: x}, index)
            except ValueError as exc:
                raise ValueError(f"{what}: {exc}") from exc
            actual = dict(zip(others, _run(right, others, {candidate.graph.input[0].name: x}, index)))
            found = [*(actual[other] for _, other in pairs), *(value for _, value in constants)]
            tally.case(zip(names, expected, found, strict=True), x, index, user_count)
            del expected, actual, found  # Bez tego w następnej próbie byłyby w pamięci cztery komplety wyników.
        return tally.report()

    final = [(output, candidate.graph.output[0].name)]
    bound, opened = "Oryginał z wpisanymi wymiarami", "Nietknięty oryginał"
    report = {"final": compare("final", True, final, bound), "layers": None}
    if matched:
        pairs = [(x.output[0], y.output[0]) for x, y in zip(sized.model.graph.node, candidate.graph.node)]
        made = {node.output[0] for node in sized.source.graph.node}
        constants = [(t.name, onnx.numpy_helper.to_array(t)) for t in sized.model.graph.initializer if t.name in made]
        report["layers"] = {"tensors": len(pairs), "precomputed": len(constants),
                            **compare("layer", False, pairs, bound, constants)}
    with sized.untouched():
        report["untouched"] = {"plain": compare("untouched", False, final, opened),
                               "optimized": compare("untouched_optimized", True, final, opened)}
    plain = report["untouched"]["plain"]
    parts = [part for part in (report["layers"], report["final"], plain) if part]
    report.update(exact=all(part["exact"] for part in parts),
                  only_after_optimization=plain["exact"] and not report["final"]["exact"]
                  and (report["layers"] is None or report["layers"]["exact"]),
                  first_mismatch=next((part["first_mismatch"] for part in parts if not part["exact"]), None),
                  notes=NOTES)
    return report
