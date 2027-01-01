"""Zgodność z oryginałem, w którym wymiary podano dopiero w --dim.

Zwykłe porównanie dotyczy programu i wersji przygotowanej do tłumaczenia. Tutaj sprawdzamy resztę
drogi: czy ta wersja naprawdę pochodzi z oryginału oraz czy program liczy to samo co on.
Kontrola budowy celowo nie korzysta z niczego, co zapisano podczas przygotowania.
"""

from contextlib import contextmanager
from itertools import zip_longest

import numpy as np
import onnx

from .branches import subgraphs
from .build import standard_domain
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


def check_structure(sized, pairs):
    """Potwierdź, że wersja do tłumaczenia to oryginał z wymiarami z --dim. Każda inna zmiana to odmowa."""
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
    for x, y in zip_longest(a.initializer, b.initializer):
        if x is None or y is None or x.name != y.name or _tensor_key(x) != _tensor_key(y):
            refuse(f"inna waga {(x or y).name!r}")
    for x, y in zip_longest(a.node, b.node):
        if x is None or y is None or _node(x) != _node(y):
            refuse(f"inne działanie {(x or y).op_type}, które daje {(x or y).output[0]!r}")
    return {"exact": True, "operations": len(a.node)}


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

    def compare(stage, optimize, pairs, what):
        names = [name for name, _ in pairs]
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
            tally.case([(name, value, actual[other]) for value, (name, other) in zip(expected, pairs)],
                       x, index, user_count)
        return tally.report()

    final = [(output, candidate.graph.output[0].name)]
    bound, opened = "Oryginał z wpisanymi wymiarami", "Nietknięty oryginał"
    report = {"final": compare("final", True, final, bound), "layers": None}
    if matched:
        pairs = [(x.output[0], y.output[0]) for x, y in zip(sized.model.graph.node, candidate.graph.node)]
        report["layers"] = {"tensors": len(pairs), **compare("layer", False, pairs, bound)}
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
