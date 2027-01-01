"""Losowe sieci z if. Wynik porównujemy z programem bez if, a każde losowe uszkodzenie musi zostać wykryte.

  python research/net-warunek/losowe.py [LICZBA] [ZIARNO]

Każdą sieć przepuszczamy też przez convert i verify, także na f16, z trzema wymiarami, z nazwami jak w PyTorch
i z nazwą, którą ONNX Runtime sam dopisuje. Dobra sieć nie może zostać odrzucona za inną optymalizację, a przyjęta
musi dać te same bity na 240 wejściach, których verify nie widzi.
"""

from concurrent.futures import ProcessPoolExecutor
import contextlib
from dataclasses import replace
from hashlib import sha256
import io
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnx
from onnx import numpy_helper
from safetensors.numpy import save

import aim
from aim_lang.net.branches import flat_nodes, subgraphs
from aim_lang.net.build import build_net, validate_model
from aim_lang.net.convert import translate
from aim_lang.net.syntax import COMPARE, If, Step, all_steps, format_net, parse_net
from aim_lang.net.verify import compare, make_session, structure

# Nazwa, którą ONNX Runtime 1.32 dopisuje w gałęzi, gdy zamienia MatMul i Add w Gemm. Nie sprawdza, czy jest wolna.
GEMM = {np.float32: "gemm_input_reshape_arg", np.float16: "/InsertedPrecisionFreeCast_gemm_input_reshape_arg"}
UNARY, BINARY = ("relu", "tanh", "sigmoid", "abs", "neg", "identity"), ("+", "-", "*")


def network(rng, arrays, shape=(1, 3)):
    """Zapis w AIM. Każda wartość ma wymiary shape, typ taki jak wagi i musi wpłynąć na wynik."""
    dtype, size = {"float32": "f32", "float16": "f16"}[arrays["w"].dtype.name], ", ".join(map(str, shape))
    axes = list(range(len(shape))) if len(shape) > 2 else [1]
    number = 0
    lines, used = [], set()

    def fresh():
        nonlocal number
        number += 1
        return f"v{number}"

    def expression(first, visible):
        kind = rng.random()
        if kind < .35:
            return f"{rng.choice(UNARY)}({first})"
        if kind < .6:
            name = rng.choice(["w", "u"])
            used.add(name)
            return f"{first} @ {name}"
        other = rng.choice([*visible, "a", "b"])
        used.add(other)
        return f"{first} {rng.choice(BINARY)} {other}"

    current, visible = "x", ["x"]
    for _ in range(rng.randint(1, 3)):
        for _ in range(rng.randint(0, 2)):
            name = fresh()
            lines.append(f"let {name} = {expression(current, visible)}")
            current = name
            visible.append(name)
        test = fresh()
        lines.append(f"let {test} = {rng.choice(['reducemax', 'reducemean', 'reducemin'])}({current}, axes={axes})")
        branches = []
        for _ in range(2):
            local, inner = current, []
            for _ in range(rng.randint(0, 2)):
                name = fresh()
                inner.append(f"let {name} = {expression(local, visible)}")
                local = name
            result = local if rng.random() < .4 else expression(local, visible)
            branches.append(" ".join([*inner, result]))
        name = fresh()
        used.add("prog")
        lines.append(f"let {name} = if {test} {rng.choice(list(COMPARE))} prog {{ {branches[0]} }} else {{ {branches[1]} }}")
        # Dzięki temu poprzednia wartość wpływa na wynik także wtedy, gdy obie gałęzie jej nie używają.
        current = name
        visible.append(name)
    lines.append(f"let koniec = {current} + a return koniec")
    used.add("a")
    chosen = {k: v for k, v in arrays.items() if k in used}
    raw = save(chosen)
    weights = "\n".join(f"weight {k}: [{dtype}; {', '.join(map(str, v.shape))}]" for k, v in chosen.items())
    return (f'opset 17 ir 8 weights "w.safetensors" sha256 "{sha256(raw).hexdigest()}"\n{weights}\n'
            f"net n(x: [{dtype}; {size}]) -> [{dtype}; {size}] {{ {' '.join(lines)} }}"), {"w.safetensors": raw}


def straight(net, choices):
    """Program bez if po wskazanych gałęziach. Zbędne działania i wagi usuwamy."""
    steps = []
    for step in net.steps:
        if isinstance(step, If):
            branch = step.then if choices.pop(0) else step.other
            steps += [*branch[:-1], replace(branch[-1], output=step.output)]
        else:
            steps.append(step)
    needed, kept = {p.name for p in net.outputs}, []
    for step in reversed(steps):
        if step.output in needed:
            kept.append(step)
            needed.update(step.args)
    return replace(net, steps=tuple(reversed(kept)), weights=tuple(w for w in net.weights if w.name in needed)), needed


def damage(rng, model):
    """Jedna losowa zmiana wagi, działania, argumentu, atrybutu lub zamiana gałęzi."""
    result = onnx.ModelProto()
    result.CopyFrom(model)
    nodes = [n for _, n in flat_nodes(result.graph)]
    kind = rng.choice(["weight", "op", "input", "swap", "compare"])
    if kind == "weight":
        tensor = rng.choice(result.graph.initializer)
        array = numpy_helper.to_array(tensor).copy()
        i = rng.randrange(array.size)
        array.flat[i] = np.nextafter(array.flat[i], np.float32(9))
        tensor.CopyFrom(numpy_helper.from_array(array, tensor.name))
    elif kind == "op":
        node = rng.choice([n for n in nodes if n.op_type in ("Relu", "Tanh", "Add", "Sub", "Mul", "Identity")])
        node.op_type = {"Relu": "Tanh", "Tanh": "Relu", "Add": "Sub", "Sub": "Mul", "Mul": "Add", "Identity": "Neg"}[node.op_type]
    elif kind == "input":
        node = rng.choice([n for n in nodes if n.op_type != "If"])
        i = rng.randrange(len(node.input))
        node.input[i] = rng.choice([name for n in nodes for name in (*n.input, *n.output) if name != node.input[i]])
    elif kind == "compare":
        node = rng.choice([n for n in nodes if n.op_type in COMPARE.values()])
        node.op_type = rng.choice([op for op in COMPARE.values() if op != node.op_type])
    else:
        node = rng.choice([n for n in nodes if n.op_type == "If"])
        for attr in node.attribute:
            attr.name = "else_branch" if attr.name == "then_branch" else "then_branch"
    return result


def canonical(model):
    """Zapis niezależny od nazw i od structure. Równy oznacza dokładnie tę samą sieć."""
    weights = {t.name: (t.data_type, tuple(t.dims), numpy_helper.to_array(t).tobytes()) for t in model.graph.initializer}
    names = {}

    def name(key):
        return names.setdefault(key, (len(names), weights.get(key)))

    def walk(nodes):
        found = []
        for node in nodes:
            plain = sorted((a.name, a.SerializeToString()) for a in node.attribute if not a.HasField("g"))
            item = [node.op_type, [name(k) for k in node.input], plain]
            for side in ("then_branch", "else_branch") if node.op_type == "If" else ():
                branch = next(a.g for a in node.attribute if a.name == side)
                item.append([walk(branch.node), name(branch.output[0].name)])
            found.append([*item, [name(k) for k in node.output]])
        return found
    return walk(model.graph.node), name(model.graph.output[0].name)


def graphs(graph):
    yield graph
    for node in graph.node:
        for branch in subgraphs(node) if node.op_type == "If" else ():
            yield from graphs(branch)


def renamed(model, names):
    """Ta sama sieć z nowymi nazwami wyników i wag."""
    result = onnx.ModelProto.FromString(model.SerializeToString())
    for graph in graphs(result.graph):
        for node in graph.node:
            node.input[:] = [names.get(v, v) for v in node.input]
            node.output[:] = [names.get(v, v) for v in node.output]
        for value in (*graph.output, *graph.value_info, *graph.initializer):
            value.name = names.get(value.name, value.name)
    return result


def flattened(rng, data, model, name):
    """Do losowej gałęzi dodaj MatMul i Add, a po nich spłaszczony argument tego MatMul, policzony poza nią jako name.

    Dla danych powyżej 1000 dodajemy do niego nadwyżkę. Gdy ONNX Runtime sam nada tę nazwę w gałęzi, po cichu czyta
    argument bez nadwyżki, a próby tego nie widzą.
    """
    result = onnx.ModelProto.FromString(model.SerializeToString())
    graph, places, visible = result.graph, [], ["x"]
    for i, n in enumerate(graph.node):
        places += [(i - 1, branch, list(visible)) for branch in (subgraphs(n) if n.op_type == "If" else ())]
        if not n.op_type.startswith("Reduce") and n.op_type not in COMPARE.values():
            visible.append(n.output[0])
    place, branch, visible = rng.choice(places)  # Tuż przed If musi stać jego porównanie, więc nowe działania są przed nim.
    source, old = rng.choice(visible), branch.output[0].name
    info = graph.input[0].type.tensor_type
    dtype, shape = onnx.helper.tensor_dtype_to_np_dtype(info.elem_type), [d.dim_value for d in info.shape.dim]
    for key, value in dict(prog1000=np.float32(1000), plasko=np.int64([-1, 3]), pelny=np.int64(shape),
                           waga=data.normal(0, 1, (3, 3)).astype(dtype), dodatek=data.normal(0, 1, 3).astype(dtype)).items():
        graph.initializer.append(numpy_helper.from_array(np.asarray(value), key))
    node, F = onnx.helper.make_node, onnx.TensorProto.FLOAT
    for new in reversed([node("Cast", [source], ["f1"], to=F), node("Sub", ["f1", "prog1000"], ["f2"]),
                         node("Relu", ["f2"], ["f3"]), node("Add", ["f1", "f3"], ["f4"]),
                         node("Reshape", ["f4", "plasko"], [name])]):
        graph.node.insert(place, new)
    branch.node.extend([node("MatMul", [source, "waga"], ["g1"]), node("Add", ["g1", "dodatek"], ["g2"]),
                        node("Reshape", [name, "pelny"], ["g3"]), node("Cast", ["g3"], ["g4"], to=info.elem_type),
                        node("Add", ["g2", "g4"], ["g5"]), node("Add", [old, "g5"], ["g6"])])
    branch.output[0].name = "g6"
    return result


def made(model):
    return [name for _, node in flat_nodes(model.graph) for name in node.output]


def command(*args):
    """Kod wyjścia i tekst polecenia. Nieprzewidziany wyjątek przerywa próbę."""
    text = io.StringIO()
    text.reconfigure = lambda **kwargs: None
    sys.argv = ["aim", *map(str, args)]
    with contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
        try:
            aim.main()
        except SystemExit as exc:
            return exc.code or 0, text.getvalue()
    return 0, text.getvalue()


def different(left, right, shape, dtype, data):
    """Czy na którymś z 240 wejść wyniki mają inne bity. Wejścia są od małych do bardzo dużych."""
    left, right = make_session(left), make_session(right)
    for i in range(240):
        # Co drugie wejście ma jednakowe wiersze. Łatwiej wtedy o wynik w całości ujemny, czyli o drugą gałąź.
        x = np.broadcast_to(data.normal(0, 1, shape[-1:] if i % 2 else shape), shape)
        x = np.clip(x * 10.0 ** (i % 7 - 2), -60000, 60000).astype(dtype)
        a, b = left.run(None, {left.get_inputs()[0].name: x})[0], right.run(None, {right.get_inputs()[0].name: x})[0]
        if a.tobytes() != b.tobytes() and not np.array_equal(a, b, equal_nan=True):
            return True
    return False


def commands(seed):
    """Ta sama optymalizacja w convert i verify: zwykłe nazwy, nazwy jak w PyTorch i nazwa zajęta przez ONNX Runtime."""
    rng, data = random.Random(f"polecenia {seed}"), np.random.default_rng([seed, 1])
    dtype, shape = rng.choice([np.float32, np.float16]), rng.choice([(1, 3), (2, 2, 3)])
    bias = (3,) if len(shape) > 2 else (1, 3)  # Z takim dodatkiem MatMul i Add stają się jednym Gemm.
    arrays = {k: data.normal(0, 1, size).astype(dtype) for k, size in dict(w=(3, 3), u=(3, 3), a=bias, b=bias).items()}
    arrays["prog"] = np.array([[rng.choice([0, -.5, .5])]], dtype)
    count = dict(zwykłe=0, zwykłe_odmowy=0, zajęta_nazwa=0, zajęta_przyjęte=0, zajęta_odmowy=0, zajęta_inne_bity=0)
    source, files = network(rng, arrays, shape)
    try:
        model = build_net(parse_net(source), files)
    except ValueError as exc:
        if "nie wpływa" not in str(exc):
            raise
        return count
    torch = renamed(model, {name: f"/blok.{i}/{rng.choice(['Add', 'MatMul', 'Relu'])}_output_0"
                            for i, name in enumerate([*made(model), *arrays])})
    weights = [torch.graph.initializer[i] for i in rng.sample(range(len(torch.graph.initializer)), len(torch.graph.initializer))]
    del torch.graph.initializer[:]
    torch.graph.initializer.extend(weights)
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        path, program = folder / "siec.onnx", folder / "siec.aim"
        make_session(model, save=path)
        known = {*made(model), *arrays, "x"}
        taken = sorted({name for name in made(onnx.load(path)) if name not in known})
        tries = [("zwykłe", model), ("zwykłe", torch)]
        outer = [name for node in model.graph.node for name in node.output]
        for _ in range(len(taken) > 0):
            tries.append(("zajęta", renamed(model, {rng.choice(outer): rng.choice(["", "/"]) + rng.choice(taken)})))
        if len(shape) > 2:
            other = flattened(rng, data, model, "splaszczony")
            tries += [("zwykłe", other), ("zajęta", renamed(other, {"splaszczony": GEMM[dtype]}))]
        for kind, original in tries:
            for old in folder.iterdir():
                old.unlink()
            onnx.save(original, path)
            count["zwykłe" if kind == "zwykłe" else "zajęta_nazwa"] += 1
            code, text = command("convert", path, "-o", program)
            if code and "inaczej optymalizuje" not in text:
                if kind == "zwykłe" and "NaN" not in text and "ten sam wynik" not in text and "stał" not in text:
                    raise AssertionError(f"{seed}: nieznana odmowa: {text}")
                count["zwykłe_odmowy"] += kind == "zwykłe"
                continue
            rebuilt = translate(validate_model(original), "k")[2]
            apart = different(original, rebuilt, shape, dtype, data)
            if kind == "zwykłe" and code:
                raise AssertionError(f"{seed}: dobra sieć odrzucona, inne bity: {apart}: {text}")
            if kind == "zajęta":
                count["zajęta_odmowy" if code else "zajęta_przyjęte"] += 1
                count["zajęta_inne_bity"] += apart
            if not code:
                if apart:
                    raise AssertionError(f"{seed}: przyjęta sieć daje inne bity")
                code, text = command("verify", program, "--against", path)
                if code:
                    raise AssertionError(f"{seed}: verify odrzuca to, co przyjął convert: {text}")
    return count


def case(seed):
    return {**semantics(seed), **commands(seed)}


def semantics(seed):
    rng, data = random.Random(seed), np.random.default_rng(seed)
    arrays = {k: data.normal(0, 1, shape).astype(np.float32)
              for k, shape in dict(w=(3, 3), u=(3, 3), a=(1, 3), b=(1, 3)).items()}
    arrays["prog"] = np.array([[rng.choice([0, -.5, .5, -0.0])]], np.float32)
    count = dict(sieci=0, przebiegi=0, then=0, uszkodzone=0, odrzucone=0, wykryte=0, takie_same=0)
    source, files = network(rng, arrays)
    net = parse_net(source)
    if parse_net(format_net(net)) != net:
        raise AssertionError(f"{seed}: zapis i odczyt dają różne programy")
    try:
        model = build_net(net, files)
    except ValueError as exc:
        if "nie wpływa" not in str(exc):
            raise
        return count
    count["sieci"] = 1
    active = {optimize: make_session(model, optimize=optimize) for optimize in (False, True)}
    traced = onnx.ModelProto()
    traced.CopyFrom(model)
    tests = [n.output[0] for n in model.graph.node if n.op_type in COMPARE.values()]
    traced.graph.output.extend(v for v in model.graph.value_info if v.name in tests)
    decisions = make_session(traced, optimize=False)
    for _ in range(6):
        x = data.normal(0, 1, (1, 3)).astype(np.float32)
        choices = [bool(v.item()) for v in decisions.run(None, {"x": x})[1:]]
        count["then"] += sum(choices)
        plain, needed = straight(net, list(choices))
        kept = {k: v for k, v in arrays.items() if k in {w.name for w in plain.weights}}
        raw = save(kept)
        plain = replace(plain, weights_sha256=sha256(raw).hexdigest())
        other = make_session(build_net(plain, {"w.safetensors": raw}), optimize=False)
        expected = other.run(None, {"x": x} if "x" in needed else {})[0]
        if active[False].run(None, {"x": x})[0].tobytes() != expected.tobytes():
            raise AssertionError(f"{seed}: inny wynik niż program bez if")
        count["przebiegi"] += 1
    result = compare(model, model)
    if not (structure(model, model)["exact"] and result["exact"]):
        raise AssertionError(f"{seed}: sieć niezgodna z samą sobą")
    _, _, rebuilt, _ = translate(validate_model(model), "k")
    if not structure(model, rebuilt)["exact"]:
        raise AssertionError(f"{seed}: convert zmienił sieć")
    for _ in range(12):
        changed = damage(rng, model)
        count["uszkodzone"] += 1
        try:
            changed = validate_model(changed)
        except ValueError:
            count["odrzucone"] += 1
            continue
        same = canonical(model) == canonical(changed)
        if structure(model, changed)["exact"] != same:
            raise AssertionError(f"{seed}: {'fałszywy alarm' if same else 'uszkodzenie niewykryte'}")
        count["takie_same" if same else "wykryte"] += 1
    return count


def main():
    amount, start = int(sys.argv[1]) if len(sys.argv) > 1 else 1500, int(sys.argv[2]) if len(sys.argv) > 2 else 0
    total = {}
    with ProcessPoolExecutor(2) as pool:
        for found in pool.map(case, range(start, start + amount), chunksize=20):
            for key, value in found.items():
                total[key] = total.get(key, 0) + value
    print(", ".join(f"{k}: {v}" for k, v in total.items()))
    print("Bez niezgodności.")


if __name__ == "__main__":
    main()
