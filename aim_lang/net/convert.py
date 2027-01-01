"""Odczyt wzorca ONNX i tłumaczenie operacji na jawne instrukcje net."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
from itertools import count
import json
from pathlib import PureWindowsPath
import re

import numpy as np
import onnx
from onnx import helper, numpy_helper
from safetensors.numpy import save

from .branches import flat_nodes, has_if, refuse_unknown, subgraphs
from .syntax import COMPARE, Graph, If, Net, Step, all_steps, format_net, is_identifier, parse_net
from .build import DTYPES, GRAPH_OPS, MAX_BYTES, OPS, build_net, inferred_shapes, port, shaped_copy
from .limits import DEFAULT
from .discover import discover_functions
from .memory import memory_report
from .matrix import encode_matrices
from .names import add_descriptions, rename_functions


LIMIT = MAX_BYTES


def digest(data):
    return sha256(data).hexdigest()


def file_info(data):
    """Identyfikuj dokładnie te bajty, z których powstał graf."""
    return {"sha256": digest(data), "bytes": len(data)}


def read_limited(path, limit=LIMIT):
    if not path.is_file() or (size := path.stat().st_size) > limit:
        raise ValueError(f"Oczekiwano zwykłego pliku o rozmiarze do {limit} B: {path}")
    with path.open("rb") as stream:
        raw = stream.read(size + 1)  # read od razu rezerwuje tyle pamięci, o ile prosimy
    if len(raw) > size:
        raise ValueError(f"Plik urósł w trakcie czytania: {path}")
    return raw


def read_program(path, limits, used=0):
    """Czytaj plik wag lub grafu. used to rozmiar wczytanych już plików tego programu."""
    if path.is_file() and used + path.stat().st_size > limits.bytes:
        raise limits.weights_error(f"Za duży plik {path.name!r}", used + path.stat().st_size)
    return read_limited(path, limits.bytes - used)


def _bind_external(tensor, base, files, used, limits):
    # Czytamy tylko jawne, gęste inicjalizatory. Nie przekazujemy ORT żadnych ścieżek.
    fields = {kv.key: kv.value for kv in tensor.external_data}
    if (len(fields) != len(tensor.external_data) or tensor.HasField("raw_data")
            or any(tensor.HasField(k) if k == "segment" else getattr(tensor, k)
                   for k in ("segment", "int32_data", "int64_data", "uint64_data",
                             "string_data", "float_data", "double_data"))):
        raise ValueError("Niejednoznaczny opis zewnętrznych wag.")
    name = fields.get("location", "")
    if (not name or "\\" in name or ":" in name or PureWindowsPath(name).anchor
            or ".." in name.split("/") or "\0" in name):
        raise ValueError("Nieprawidłowa ścieżka zewnętrznych wag.")
    if name not in files:
        try:
            path = (base / name).resolve(strict=True)
        except FileNotFoundError as exc:
            raise ValueError(f"Brak pliku wag {name!r} obok modelu ONNX.") from exc
        if not path.is_relative_to(base):
            raise ValueError("Zewnętrzne wagi poza katalogiem modelu.")
        files[name] = read_program(path, limits, sum(map(len, files.values())))
    data = files[name]
    if any(not re.fullmatch("[0-9]{1,18}", fields[k]) for k in ("offset", "length") if k in fields):
        raise ValueError("Niepoprawny zakres zewnętrznych wag.")
    offset = int(fields.get("offset", "0"))
    end = offset + int(fields["length"]) if "length" in fields else len(data)
    if not offset < end <= len(data):
        raise ValueError("Niepełne zewnętrzne wagi.")
    if used + end - offset > limits.bytes:
        raise limits.weights_error("Za duże zewnętrzne wagi", used + end - offset)
    tensor.raw_data = data[offset:end]
    tensor.ClearField("external_data")
    tensor.ClearField("data_location")
    return end - offset


def reference(path, limits=DEFAULT):
    """Wczytany wzorzec, jego kopia z kształtami i opis plików."""
    model, shapes, info = load_reference(path, limits)
    return model, shaped_copy(model, shapes), info


def load_reference(path, limits=DEFAULT, prepare=inferred_shapes):
    """Jak reference, ale zamiast kopii z wagami zwraca tylko zarys z inferred_shapes.

    Inne prepare dostaje ten sam wczytany model i limity, a jego wynik zastępuje zarys.
    """
    if path.suffix.lower() != ".onnx":
        raise ValueError("Wzorcem musi być model .onnx.")
    name = path.name
    path = path.resolve(strict=True)
    raw = read_program(path, limits)
    if not raw:
        raise ValueError(f"Plik ONNX {path.name!r} jest pusty.")
    try:
        model = onnx.load_model_from_string(raw)
    except Exception as exc:
        raise ValueError("Nie można odczytać modelu ONNX.") from exc
    manifest, used = {name: file_info(raw)}, len(raw)
    del raw
    refuse_unknown(model.graph)
    model.DiscardUnknownFields()
    if len(model.graph.input) != 1:
        raise ValueError("net wymaga jednego wejścia" + (" i jednego wyjścia." if len(model.graph.output) == 1 else "."))
    if not model.graph.output:
        raise ValueError("net wymaga co najmniej jednego wyjścia, a ten model ONNX nie ma żadnego.")
    files = {}
    for tensor in model.graph.initializer:
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            used += _bind_external(tensor, path.parent, files, used, limits)
    shapes = prepare(model, limits)
    if name in files:
        raise ValueError("Nazwa pliku zewnętrznych wag koliduje z nazwą modelu ONNX.")
    manifest.update({k: file_info(v) for k, v in files.items()})
    info = {"sha256": manifest[name]["sha256"], "bytes": sum(v["bytes"] for v in manifest.values()),
            "external": {k: manifest[k]["sha256"] for k in files}, "files": manifest}
    return model, shapes, info


def _fresh(used, name, fallback):
    name = re.sub("[^A-Za-z0-9_]+", "_", name).strip("_")[:80]
    if not is_identifier(name):
        name = fallback
    candidate, i = name, 1
    while candidate in used:
        i += 1
        candidate = f"{name}_{i}"
    used.add(candidate)
    return candidate


def _attr(attr):
    value = helper.get_attribute_value(attr)
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if type(value) in (float, int) or isinstance(value, list) and all(type(v) is int for v in value):
        return value
    raise ValueError(f"Nieobsługiwany atrybut ONNX: {attr.name}.")


def _fragment(model, node, types, name, stem, limits):
    inputs = [helper.make_tensor_value_info(f"arg{i}", types[k].type.tensor_type.elem_type,
                                           port(types[k], limits).shape) for i, k in enumerate(node.input)]
    output = helper.make_tensor_value_info("result", types[node.output[0]].type.tensor_type.elem_type,
                                           port(types[node.output[0]], limits).shape)
    op = onnx.NodeProto()
    op.CopyFrom(node)
    op.input[:] = [v.name for v in inputs]
    op.output[:] = ["result"]
    graph = helper.make_graph([op], name, inputs, [output])
    data = helper.make_model(graph, opset_imports=model.opset_import,
                             ir_version=model.ir_version).SerializeToString()
    return Graph(name, tuple(port(v, limits) for v in inputs), port(output, limits), f"{stem}.{name}.onnx", digest(data)), data


def _views(packed, arrays):
    """Te same tablice w tej samej kolejności, ale jako widoki na gotowy plik wag z save."""
    start = 8 + int.from_bytes(packed[:8], "little")
    header = json.loads(packed[8:start])
    return {name: np.frombuffer(packed, array.dtype, array.size, start + header[name]["data_offsets"][0]
                                ).reshape(array.shape) for name, array in arrays.items()}


def _weight_usage(net, arrays):
    """Przypisz każdy tensor wagi do odbiorców jego wartości.

    Idąc od końca, przenosimy użycie przez zmianę układu aż do źródła danych.
    Concat przekazuje wartości ze wszystkich wejść. Reshape, Squeeze i Unsqueeze
    przekazują tylko pierwsze wejście, bo kształtu lub osi używa samo działanie
    w net. Pozostałe obliczenia zużywają swoje argumenty. Zwrócenie wyniku to
    użycie w net. Wspólne bajty są już wliczone w pulę natywną.
    """
    fragments = {g.name for g in net.graphs}
    passthrough = {"constant", "identity", "reshape", "flatten", "transpose",
                   "squeeze", "unsqueeze", "concat"}
    native, delegated = {p.name for p in net.outputs}, set()
    for step in reversed(net.steps):
        if step.op in fragments:
            delegated.update(step.args)
        elif step.op == SELECT:
            for consumers in (native, delegated):
                if step.output in consumers:
                    consumers.update(step.args[1:])
            native.add(step.args[0])
        elif step.op in passthrough:
            data = step.args if step.op == "concat" else step.args[:1]
            native.update(step.args[len(data):])
            for consumers in (native, delegated):
                if step.output in consumers:
                    consumers.update(data)
        else:
            native.update(step.args)
    return {
        "weights_bytes": sum(a.nbytes for a in arrays.values()),
        "native_weights_bytes": sum(arrays[k].nbytes for k in arrays.keys() & native),
        "shared_weights_bytes": sum(arrays[k].nbytes for k in arrays.keys() & native & delegated),
    }


SELECT = "if"  # Umowne działanie na liście bez gałęzi: warunek, wynik then, wynik else.


def _without_branches(net, *, hold=False):
    """Ta sama sieć z obiema gałęziami na jednej liście. Służy tylko do bilansu, nie do obliczeń.

    hold dopisuje do wyboru wszystkie argumenty gałęzi. ONNX Runtime trzyma je do końca If.
    """
    steps = []
    for step in net.steps:
        if not isinstance(step, If):
            steps.append(step)
            continue
        held = dict.fromkeys(a for s in (*step.then, *step.other) for a in s.args) if hold else ()
        steps += [Step(step.condition, COMPARE[step.op].lower(), step.args, {}), *step.then, *step.other,
                  Step(step.output, SELECT,
                       (step.condition, step.then[-1].output, step.other[-1].output, *held), {})]
    return replace(net, steps=tuple(steps))


def port_names(graph):
    """Nazwy wejścia i wszystkich wyjść w programie AIM, według nazw z ONNX.

    Port zachowuje poprawną nazwę także wtedy, gdy tak samo nazywa się działanie lub sieć,
    bo wywołanie poznajemy po nawiasie. Zamienniki i pozostałe wartości ustępują portom.
    """
    made = {node.output[0]: i for i, node in enumerate(graph.node, 1)}
    wanted = [(graph.input[0].name, "x"), *((v.name, f"v{made[v.name]}" if v.name in made else "y")
                                            for v in graph.output)]
    used = {name for name, _ in wanted if is_identifier(name)}
    return {name: name if name in used else _fresh(used, name, default) for name, default in wanted}


def translate(model, stem, *, strict=False, flat=False, names=None, limits=DEFAULT):
    """Przetłumacz zweryfikowany graf z wywnioskowanymi kształtami. Bez zapisu na dysk.

    names to wynik read_names, czyli nazwa i opis dla każdej sygnatury funkcji.
    """
    entries = names
    g = model.graph
    conditional = has_if(g)
    types = {v.name: v for v in (*g.input, *g.value_info, *g.output)}
    for node in g.node if conditional else ():
        if node.op_type == "If":
            types.update((v.name, v) for branch in subgraphs(node) for v in (*branch.value_info, *branch.output))
    names, used, weights, arrays, blobs = {}, OPS.keys() | DTYPES.keys(), [], {}, {}
    net_name = _fresh(used, stem, "network")
    source, results = g.input[0], {v.name for v in g.output}
    names.update(port_names(g))
    used |= set(names.values())

    def add_weight(tensor, key):
        value = helper.make_tensor_value_info(key, tensor.data_type, list(tensor.dims))
        types[key] = value
        name = _fresh(used, key, f"w{len(weights) + 1}")
        weights.append(replace(port(value, limits), name=name))
        arrays[name] = numpy_helper.to_array(tensor)
        return name

    for t in g.initializer:
        names[t.name] = add_weight(t, t.name)

    steps, graphs, fragments, kinds = [], [], [], Counter()
    counter = count(1)

    def translate_node(node, steps):
        i = next(counter)
        output = node.output[0]
        if output not in results:
            names[output] = _fresh(used, output, f"v{i}")
        if any(not key for key in node.input):
            raise ValueError(f"Krok {i}: brak opcjonalnego argumentu wewnątrz listy.")
        args = tuple(names[key] for key in node.input)
        kind = node.op_type
        attrs = {}
        if kind in GRAPH_OPS:
            if strict:
                raise ValueError(f"Krok {i}: {kind} wymaga fragmentu graph, a podano --strict.")
            # conv1 to pierwszy Conv w sieci. Pozycję wśród wszystkich działań podaje step w raporcie.
            kinds[kind] += 1
            op = _fresh(used, f"{kind.lower()}{kinds[kind]}", f"part{i}")
            graph, data = _fragment(model, node, types, op, stem, limits)
            graphs.append(graph)
            blobs[graph.file] = data
            fragments.append({"step": i, "operator": kind, "file": graph.file,
                              "sha256": graph.sha256, "bytes": len(data),
                              "reason": f"Brak natywnej instrukcji {kind} w net."})
        elif OPS.get(kind.lower()) == kind:
            op = kind.lower()
            if kind == "Constant":
                key = f"constant_{i}"
                while key in types:
                    key += "_"
                args = (add_weight(node.attribute[0].t, key),)
            else:
                attrs = {a.name: _attr(a) for a in node.attribute}
                if op == "cast" and attrs.keys() == {"to"}:
                    op, attrs = port(types[output], limits).dtype, {}
        else:
            raise ValueError(f"Krok {i}: nieobsługiwana operacja {kind}.")
        steps.append(Step(names[output], op, args, attrs))

    symbols = {op: symbol for symbol, op in COMPARE.items()}
    for i, node in enumerate(g.node):
        if node.op_type == "If":
            compared = g.node[i - 1]
            next(counter)
            branches = []
            for branch in subgraphs(node):
                body = []
                for inner in branch.node:
                    translate_node(inner, body)
                branches.append(tuple(body))
            if node.output[0] not in results:
                names[node.output[0]] = _fresh(used, node.output[0], f"v{i + 1}")
            steps.append(If(names[node.output[0]], symbols[compared.op_type],
                            tuple(names[key] for key in compared.input), {}, *branches,
                            condition=names[compared.output[0]]))
        elif i + 1 < len(g.node) and g.node[i + 1].op_type == "If":
            next(counter)
            names[node.output[0]] = _fresh(used, node.output[0], f"v{i + 1}")
        else:
            translate_node(node, steps)

    # Constant i Identity zachowują własne numery kroków i podlegają kontroli,
    # lecz nie zwiększają ani licznika, ani mianownika udziału operacji w net.
    # Warunek if to dwa działania ONNX, porównanie i If.
    auxiliary = sum(s.op in {"identity", "constant"} for s in all_steps(steps))
    total = sum(2 if isinstance(s, If) else 1 for s in all_steps(steps)) - auxiliary
    native = total - len(graphs)
    if not steps or (graphs and not native):
        raise ValueError("Brak operacji do zapisania w kodzie net.")
    filename = checksum = None
    if arrays:
        filename = f"{stem}.weights.safetensors"
        blobs[filename] = save(arrays)
        arrays = _views(blobs[filename], arrays)
        checksum = digest(blobs[filename])
    size = sum(map(len, blobs.values()))
    if size > limits.bytes:
        raise limits.weights_error("Za duży łączny rozmiar wag i fragmentów", size)
    net = Net(net_name, replace(port(source, limits), name=names[source.name]),
              tuple(replace(port(v, limits), name=names[v.name]) for v in g.output),
              model.opset_import[0].version, model.ir_version, filename, checksum,
              tuple(weights), tuple(graphs), tuple(steps))
    ports = {name: replace(port(types[key], limits), name=name) for key, name in names.items()}
    ports.update((weight.name, weight) for weight in net.weights)
    # W programie z if nie szukamy powtórzeń, bo fragment mógłby przeciąć granicę gałęzi.
    program, functions = (net, []) if flat or conditional else discover_functions(net, ports)
    program, packed, encoding = encode_matrices(program, arrays, blobs.get(filename, b""),
                                               enabled=not flat)
    if entries is not None:
        taken = {*ports, *used, *(g.name for g in net.graphs), "vector_f32"}
        # Działania i części, z których AIM odtwarza wagi.
        taken = taken.union(*((rule.op, *rule.args) for rule in program.recipes))
        program, functions, unused = rename_functions(program, functions, entries, taken)
    if filename:
        blobs[filename] = packed
    if conditional:
        # Ostatnie działanie gałęzi zapisujemy bez nazwy, jako jej wynik.
        program = replace(program, steps=tuple(replace(
            s, then=(*s.then[:-1], replace(s.then[-1], output="")),
            other=(*s.other[:-1], replace(s.other[-1], output=""))) if isinstance(s, If) else s
            for s in program.steps))
    text = add_descriptions(format_net(program), functions)
    usage = _weight_usage(_without_branches(net) if conditional else net, arrays)
    memory = memory_report(_without_branches(net, hold=True) if conditional else net, arrays, ports)
    if conditional:
        # Naraz działa tylko jedna gałąź, więc prawdziwy szczyt jest najwyżej taki.
        memory["both_branches_counted"] = True
    del arrays, packed
    # Budujemy dokładnie z tego, co trafi do pliku, łącznie z zapisem liczb.
    rebuilt = build_net(parse_net(text), blobs, limits)
    # Po rozwinięciu fn lokalne nazwy pośrednie zależą od miejsca wywołania.
    for (_, before), (_, after) in zip(flat_nodes(g), flat_nodes(rebuilt.graph), strict=True):
        names[before.output[0]] = after.output[0]
    discovery = {"enabled": not (flat or conditional), "functions": functions,
                 "flat_bytes": len(format_net(net).encode()), "source_bytes": len(text.encode()),
                 "expanded_steps": len(net.steps), "net_steps": len(program.steps),
                 "body_steps": sum(len(f.steps) for f in program.functions)}
    if entries is not None:
        discovery["names"] = {"applied": sum("generated_name" in fn for fn in functions), "unused": unused}
    stored = sum(map(len, blobs.values()))
    plain = stored + encoding["plain_file_bytes"] - encoding["stored_file_bytes"]
    encoding.update(flat_program_bytes=plain + discovery["flat_bytes"],
                    stored_program_bytes=stored + discovery["source_bytes"])
    info = {"mode": "hybrid" if graphs else "net", "native_ops": native,
            "total_ops": total, "auxiliary_ops": auxiliary, "fragments": fragments,
            **usage,
            "discovery": discovery, "memory": memory,
            "weight_encoding": encoding,
            "input": source.name,
            **({"output": g.output[0].name} if len(g.output) == 1 else {"outputs": [v.name for v in g.output]}),
            "names": names, "opset": net.opset, "ir_version": net.ir_version}
    return text, blobs, rebuilt, info
