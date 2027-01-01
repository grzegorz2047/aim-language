"""Losowe sieci z if. Wynik porównujemy z programem bez if, a każde losowe uszkodzenie musi zostać wykryte.

  python research/net-warunek/losowe.py [LICZBA] [ZIARNO]
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnx
from onnx import numpy_helper
from safetensors.numpy import save

from aim_lang.net.branches import flat_nodes
from aim_lang.net.build import build_net, validate_model
from aim_lang.net.convert import translate
from aim_lang.net.syntax import COMPARE, If, Step, all_steps, format_net, parse_net
from aim_lang.net.verify import compare, make_session, structure

UNARY, BINARY = ("relu", "tanh", "sigmoid", "abs", "neg", "identity"), ("+", "-", "*")


def network(rng, arrays):
    """Zapis w AIM. Każda wartość ma wymiary (1, 3) i musi wpłynąć na wynik."""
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
        lines.append(f"let {test} = {rng.choice(['reducemax', 'reducemean', 'reducemin'])}({current}, axes=[1])")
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
    weights = "\n".join(f"weight {k}: [f32; {', '.join(map(str, v.shape))}]" for k, v in chosen.items())
    return (f'opset 17 ir 8 weights "w.safetensors" sha256 "{sha256(raw).hexdigest()}"\n{weights}\n'
            f"net n(x: [f32; 1, 3]) -> [f32; 1, 3] {{ {' '.join(lines)} }}"), {"w.safetensors": raw}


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


def case(seed):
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
