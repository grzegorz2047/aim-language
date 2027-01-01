"""Warunek If w grafie ONNX: budowa, zakres nazw i spłaszczenie obu gałęzi do jednej listy działań.

Po spłaszczeniu zwykłe kontrole sieci obejmują gałęzie bez wyjątków. Wolno to zrobić tylko dlatego,
że check_ifs wcześniej potwierdza, że żadna nazwa się nie powtarza i nie wychodzi poza swoją gałąź.
"""

import onnx
from onnx import AttributeProto as A, helper

from .syntax import COMPARE
from .wire import copy_fields, has_unknown


NAMES = ("then_branch", "else_branch")
_COMPARISONS = frozenset(COMPARE.values())


def has_if(graph):
    return any(node.op_type == "If" for node in graph.node)


def subgraphs(node):
    """Gałęzie w kolejności then, else, niezależnie od kolejności atrybutów w pliku."""
    found = {attr.name: attr.g for attr in node.attribute}
    return tuple(found[name] for name in NAMES)


def flat_nodes(graph):
    """Pary (położenie, działanie). Po każdym If idą działania z then, a potem z else.

    Położenie to (numer,) w głównym grafie albo (numer If, gałąź, numer w gałęzi).
    """
    for i, node in enumerate(graph.node):
        yield (i,), node
        if node.op_type == "If":
            for name, branch in zip(("then", "else"), subgraphs(node)):
                for j, inner in enumerate(branch.node):
                    yield (i, name, j), inner


def dependent(graph, stop=()):
    """Nazwy wyników, do których prowadzi droga od wejścia sieci. Działania z stop ją przerywają.

    Wynik If zależy od warunku i od wyników obu gałęzi. Czytamy sam graf, bo próby nie mówią,
    czy stały wynik naprawdę nie zależy od danych.
    """
    found = {v.name for v in graph.input}

    def visit(nodes):
        for node in nodes:
            uses = set(node.input)
            if node.op_type == "If":
                for branch in subgraphs(node):
                    visit(branch.node)
                    uses.update(v.name for v in branch.output)
            if node.op_type not in stop and not found.isdisjoint(uses):
                found.update(node.output)

    visit(graph.node)
    return found


def refuse_unknown(graph):
    """Zwykły odczyt po cichu usuwa pola spoza formatu ONNX. W gałęziach oznaczają odmowę."""
    def inside(message):
        return has_unknown(message) or any(
            inside(item) for field, value in message.ListFields() if field.type == field.TYPE_MESSAGE
            for item in (value if hasattr(value, "extend") else (value,)))
    for node in graph.node:
        if node.op_type == "If" and inside(node):
            raise ValueError("Działanie If zawiera nieznane pola.")


def _only(message, allowed, what):
    # Opis i jawnie zapisany pusty tekst nie zmieniają obliczeń.
    extra = [field.name for field, value in message.ListFields()
             if field.name not in allowed and field.name != "doc_string" and value != ""]
    if extra or has_unknown(message):
        raise ValueError(f"{what} zawiera {'niedozwolone pole ' + extra[0] if extra else 'nieznane pola'}.")


def check_ifs(graph, limits, check_node):
    """Sprawdź budowę każdego If i zakres nazw. check_node ocenia pojedyncze zwykłe działanie.

    Pozostałe działania głównego grafu też trafiają do check_node, więc porównanie
    bez If zaraz po nim jest odrzucane tak samo jak każde inne nieobsługiwane działanie.
    """
    nodes = graph.node
    pairs = set()  # Numery porównań, które są warunkiem następnego działania.
    for i, node in enumerate(nodes):
        if node.op_type != "If":
            continue
        _only(node, {"name", "op_type", "input", "output", "attribute"}, "Działanie If")
        # Uszkodzona nazwa jest typu bytes, więc nazw nie wolno sortować.
        if len(node.attribute) != 2 or {attr.name for attr in node.attribute} != set(NAMES):
            raise ValueError("If wymaga dokładnie dwóch gałęzi, then_branch i else_branch.")
        for attr in node.attribute:
            _only(attr, {"name", "type", "g"}, f"Atrybut If.{attr.name}")
            if attr.type != A.GRAPH or not attr.HasField("g"):
                raise ValueError(f"If.{attr.name} musi być grafem.")
        if len(node.input) != 1 or len(node.output) != 1 or not node.output[0]:
            raise ValueError("If w sieci AIM ma jeden warunek i jeden wynik.")
        test = nodes[i - 1] if i else None
        if (test is None or test.op_type not in _COMPARISONS or test.domain or test.overload
                or test.attribute or len(test.input) != 2 or not all(test.input)
                or list(test.output) != list(node.input)):
            raise ValueError("Warunkiem If musi być porównanie dwóch wartości zapisane tuż przed nim.")
        pairs.add(i - 1)
    total = 0
    for _ in flat_nodes(graph):
        total += 1
    if total > limits.steps:
        raise limits.steps_error("Za dużo działań w sieci AIM razem z gałęziami if", total)
    for i, node in enumerate(nodes):
        if node.op_type == "If":
            for name, branch in zip(NAMES, subgraphs(node)):
                _check_branch(name, branch, limits, check_node)
        elif i not in pairs:
            check_node(node, limits)
    _check_scopes(graph)


def _check_branch(name, branch, limits, check_node):
    if branch.input:
        raise ValueError(f"Gałąź {name} nie może mieć własnych wejść.")
    if branch.initializer or branch.sparse_initializer:
        raise ValueError(f"Gałąź {name} zawiera wagi. Muszą być poza działaniem If.")
    _only(branch, {"name", "node", "output", "value_info"}, f"Gałąź {name}")
    if not branch.node or len(branch.output) != 1:
        raise ValueError(f"Gałąź {name} wymaga działań i jednego wyniku.")
    # Najpierw to, bo inaczej odmowa dotyczyłaby porównania stojącego przed wewnętrznym If.
    if any(node.op_type == "If" for node in branch.node):
        raise ValueError("Zagnieżdżone działanie If nie jest jeszcze obsługiwane.")
    for node in branch.node:
        if node.op_type == "Constant":
            raise ValueError(f"Gałąź {name} zawiera stałą. Zapisz ją przed if.")
        if has_unknown(node) or any(map(has_unknown, node.attribute)):
            raise ValueError(f"Działanie w gałęzi {name} zawiera nieznane pola.")
        check_node(node, limits)


def _check_scopes(graph):
    """Każda nazwa w modelu powstaje raz, a gałąź sięga tylko po nazwy utworzone przed nią."""
    visible = {v.name for v in graph.input} | {t.name for t in graph.initializer}
    names = set(visible)
    tests = {node.input[0] for node in graph.node if node.op_type == "If"}
    # Jedyne wyjście odrzuci dalsza kontrola, bo If nie miałby wtedy wpływu na wynik.
    for value in graph.output if len(graph.output) > 1 else ():
        if value.name in tests:
            raise ValueError(f"Wyjście {value.name!r} to wynik porównania, które jest warunkiem If. "
                             "Taki wynik może służyć tylko temu If, więc nie może być też wyjściem sieci.")
    for _, node in flat_nodes(graph):
        if node.op_type != "If" and not tests.isdisjoint(node.input):
            raise ValueError("Wynik porównania w sieci z If może być tylko warunkiem tego If.")
        for name in node.output:
            if name in names:
                raise ValueError(f"Powtórzona nazwa wyniku {name!r} w sieci z If.")
            names.add(name)

    def check(node, scope, where):
        for name in node.input:
            if name not in scope:
                raise ValueError(f"{where} używa {name!r}, a ta nazwa nie jest tu jeszcze dostępna.")

    for node in graph.node:
        check(node, visible, f"Działanie {node.op_type}")
        if node.op_type == "If":
            for label, branch in zip(NAMES, subgraphs(node)):
                local = set()
                for inner in branch.node:
                    check(inner, _Either(visible, local), f"Gałąź {label}")
                    local.update(inner.output)
                if branch.output[0].name not in local:
                    raise ValueError(f"Wynik gałęzi {label} musi powstać wewnątrz tej gałęzi.")
                if any(v.name not in local for v in branch.value_info):
                    raise ValueError(f"Gałąź {label} opisuje typ nieznanej nazwy.")
        visible.update(node.output)


class _Either:
    """Suma dwóch zbiorów bez kopiowania pierwszego, który może być duży."""
    def __init__(self, *sets):
        self.sets = sets

    def __contains__(self, name):
        return any(name in s for s in self.sets)


def flatten(model):
    """Kopia zarysu bez If oraz opis każdego wyboru: wynik → (warunek, wynik then, wynik else).

    Zamiast If stoi Identity z wynikiem then. Służy wyłącznie do ustalenia typów i wymiarów.
    Zgodność obu gałęzi i warunku sprawdza match_ifs.
    """
    result = onnx.ModelProto()
    copy_fields(result, model, {"graph"})
    copy_fields(result.graph, model.graph, {"node"})
    selects = {}
    for node in model.graph.node:
        if node.op_type != "If":
            result.graph.node.append(node)
            continue
        then, other = subgraphs(node)
        result.graph.node.extend(then.node)
        result.graph.node.extend(other.node)
        a, b, y = then.output[0].name, other.output[0].name, node.output[0]
        result.graph.node.append(helper.make_node("Identity", [a], [y]))
        selects[y] = node.input[0], a, b
    return result, selects


def match_ifs(selects, tensors):
    """Sprawdź typy ustalone niezależnie w każdej gałęzi. tensors to nazwy i porty."""
    for y, names in selects.items():
        test, a, b = (tensors[name] for name in names)
        size = 1
        for d in test.shape:
            size *= d
        if test.dtype != "bool" or size != 1:
            raise ValueError(f"Warunek if dla {y!r} musi dać jedną wartość bool, "
                             f"a daje {test.dtype} {test.shape}.")
        if (a.dtype, a.shape) != (b.dtype, b.shape):
            raise ValueError(f"Gałęzie if dla {y!r} dają różne wyniki: {a.dtype} {a.shape} "
                             f"i {b.dtype} {b.shape}. Typ i wymiary muszą być takie same.")


def write_shapes(graph, infos):
    """Wpisz ustalone typy w gałęzie. infos to nazwy i opisy ValueInfoProto."""
    for node in graph.node:
        if node.op_type == "If":
            for branch in subgraphs(node):
                result = branch.output[0].name
                branch.output[0].CopyFrom(infos[result])
                branch.ClearField("value_info")
                branch.value_info.extend(infos[n.output[0]] for n in branch.node if n.output[0] != result)
