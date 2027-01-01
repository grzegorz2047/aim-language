"""Losowe sieci z kilkoma wyjściami. Każdą przepuszczamy przez polecenia, a bity liczymy bez udziału verify.

  python research/net-wyjscia/losowe.py [LICZBA] [ZIARNO]

Przyjęta sieć musi dać te same bity co oryginał na każdym wyjściu dla 240 losowych wejść, także gdy wynik
czytamy po nazwie. Potem ją psujemy i verify musi to zauważyć. Źródła sieci: własny generator, a do tego
generatory z net-dim i net-warunek, w których losowe wyniki pośrednie stają się wyjściami.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import contextlib
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper
import onnxruntime as ort
from safetensors.numpy import load, save

import aim
from aim_lang.net.branches import dependent
from aim_lang.net.build import build_net
from aim_lang.net.sizes import STARTS
from aim_lang.net.syntax import parse_net

SAMPLES = 240
NAMES = ("a.b", "a/b", "a_b", "present.0.key", "present.0.value", "present_0_key", "relu", "net", "x_", "v900", "out 1")


def generator(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / "research" / name / "losowe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SIZES, CHOICES = generator("net-dim"), generator("net-warunek")


def session(model, optimize=True):
    options = ort.SessionOptions()
    options.log_severity_level = 4
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    if not optimize:
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def own(rng):
    """Graf z kilkoma głowami. Głowy mają wspólne i własne wagi, a część wyjść nie zależy od wejścia."""
    data = np.random.default_rng(rng.randrange(1 << 30))
    nodes, weights, number = [], {}, 0

    def op(kind, *args, **attrs):
        nonlocal number
        number += 1
        nodes.append(helper.make_node(kind, list(args), [f"n{number}"], **attrs))
        return f"n{number}"

    def weight(*shape):
        # Czasem ta sama waga drugi raz, także jako Constant.
        same = [k for k, v in weights.items() if v.shape == shape]
        if same and rng.random() < .3:
            return rng.choice(same)
        value = data.normal(size=shape).astype(np.float32)
        if rng.random() < .1:
            return op("Constant", value=numpy_helper.from_array(value))
        weights[f"w{len(weights)}"] = value
        return f"w{len(weights) - 1}"

    rows, tokens = rng.choice([1, 1, 2, 4]), rng.random() < .1
    width = rng.randint(1, 8)
    if tokens:
        values = [(op("Gather", weight(300, width), "x", axis=0), width)]
        shape = (T.INT64, [rows])
    else:
        values, shape = [("x", width)], (T.FLOAT, [rows, width])

    def step():
        source, size = rng.choice(values[-4:])
        kind = rng.choice(["MatMul", "Gemm", "Add", "Mul", "Relu", "Tanh", "Sigmoid", "Softmax", "Abs", "Neg",
                           "LeakyRelu", "Concat", "Identity", "Elu", "Clip", "same"])
        if kind == "MatMul":
            other = rng.randint(1, 8)
            return op(kind, source, weight(size, other)), other
        if kind == "Gemm":
            other = rng.randint(1, 8)
            return op(kind, source, weight(size, other), *([weight(other)] if rng.random() < .7 else [])), other
        if kind in ("Add", "Mul"):
            twin = [name for name, s in values if s == size]
            return op(kind, source, rng.choice(twin) if rng.random() < .5 else weight(size)), size
        if kind == "Concat":
            again, more = rng.choice(values)
            return op(kind, source, again, axis=1), size + more
        if kind == "Clip":
            return op(kind, source, *(scalar(v) for v in (-50, 50))), size
        if kind == "same":  # Dwa takie same działania. ONNX Runtime może je połączyć w jedno.
            other = rng.choice(["Tanh", "Exp", "Relu"])
            first = op("Tanh", source)
            return op("Add", op(other, first), op(other, first)), size
        return op(kind, source), size

    def scalar(value):
        name = f"s{value}".replace("-", "m")
        weights[name] = np.float32(value)
        return name

    for _ in range(rng.randint(1, 12)):
        values.append(step())
    outputs = {}
    for name, size in rng.sample(values[1:], min(len(values) - 1, rng.randint(1, 4))):
        outputs[name] = (T.FLOAT, [rows, size])
    if rng.random() < .3:
        source, size = rng.choice(values[1:])
        outputs[op("ArgMax", source, axis=1)] = (T.INT64, [rows, 1])
    if rng.random() < .2:
        source, size = rng.choice(values[1:])
        outputs[op("Cast", source, to=T.DOUBLE)] = (T.DOUBLE, [rows, size])
    if rng.random() < .25:
        size = rng.randint(1, 5)
        fixed = rng.choice([lambda: op("Identity", weight(size)), lambda: op("Add", weight(size), weight(size)),
                            lambda: op("Constant", value=numpy_helper.from_array(data.normal(size=size).astype(np.float32)))])
        outputs[fixed()] = (T.FLOAT, [size])
    # Działania, z których nic nie korzysta, AIM odrzuca tak jak dotąd. Zostawiamy tylko potrzebne.
    used = set(outputs)
    for node in reversed(nodes):
        if node.output[0] in used:
            used.update(node.input)
    nodes = [n for n in nodes if n.output[0] in used]
    order = rng.sample(list(outputs), len(outputs))
    graph = helper.make_graph(nodes, "losowa", [helper.make_tensor_value_info("x", *shape)],
                              [helper.make_tensor_value_info(name, *outputs[name]) for name in order],
                              [numpy_helper.from_array(v, k) for k, v in weights.items() if k in used])
    return (helper.make_model(graph, opset_imports=[helper.make_opsetid("", rng.choice([13, 17, 21]))], ir_version=8),
            {}, (rows,) if tokens else (rows, width))


def promoted(rng, model, pairs, shape):
    """Losowe wyniki głównych działań stają się wyjściami. Mogą to być też rozmiary i warunki if."""
    graph = model.graph
    made = [n.output[0] for n in graph.node if n.output[0] not in {v.name for v in graph.output}]
    if rng.random() < .85:  # Rozmiary i warunki dają tylko odmowy, więc bierzemy je rzadko.
        data, tests = dependent(graph, STARTS), {n.input[0] for n in graph.node if n.op_type == "If"}
        made = [name for name in made if name in data and name not in tests]
    chosen = rng.sample(made, min(len(made), rng.choice([1, 1, 2, 3])))
    probe = onnx.ModelProto.FromString(model.SerializeToString())
    probe.graph.output.extend(onnx.ValueInfoProto(name=name) for name in chosen)
    source = graph.input[0]
    x = np.ones(shape, helper.tensor_dtype_to_np_dtype(source.type.tensor_type.elem_type))
    try:
        found = session(probe, False).run(chosen, {source.name: x}) if chosen else []
    except Exception:  # Podział nie pasuje do rozmiaru. Takiej sieci nie uruchomi nawet ONNX Runtime.
        return model, pairs, shape
    for name, value in zip(chosen, found):
        info = helper.make_tensor_value_info(name, helper.np_dtype_to_tensor_dtype(value.dtype),
                                             [None] * value.ndim if pairs else list(value.shape))
        graph.output.insert(rng.randint(0, len(graph.output)), info)
    return model, pairs, shape


def choices(rng):
    data = np.random.default_rng(rng.randrange(1 << 30))
    arrays = {k: data.normal(size=size).astype(np.float32)
              for k, size in dict(w=(3, 3), u=(3, 3), a=(1, 3), b=(1, 3)).items()}
    arrays["prog"] = np.float32([[rng.choice([0, -.5, .5])]])
    while True:
        source, files = CHOICES.network(rng, arrays)
        with contextlib.suppress(ValueError):
            return build_net(parse_net(source), files), {}, (1, 3)


def renamed(rng, model):
    """Trudne nazwy: z kropkami, takie same po poprawieniu i zajęte przez działania."""
    names = [v.name for v in model.graph.output]
    fresh = dict(zip(names, rng.sample(NAMES, len(names))))

    def visit(graph):
        for node in graph.node:
            node.input[:] = [fresh.get(v, v) for v in node.input]
            node.output[:] = [fresh.get(v, v) for v in node.output]
            for attr in node.attribute:
                if attr.type == attr.GRAPH:
                    visit(attr.g)
        for value in (*graph.output, *graph.value_info):
            value.name = fresh.get(value.name, value.name)
    visit(model.graph)


def cli(*args):
    """Kod wyjścia i tekst polecenia. Nieprzewidziany wyjątek przerywa próbę."""
    out, err = io.StringIO(), io.StringIO()
    out.reconfigure = err.reconfigure = lambda **kwargs: None
    sys.argv = ["aim", *map(str, args)]
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            aim.main()
            return 0, out.getvalue()
        except SystemExit as exc:
            return exc.code or 0, out.getvalue() + err.getvalue()


def raw(values):
    return [(v.dtype.str, v.shape, v.tobytes()) for v in values]


def spoil(rng, program):
    """Jedna zmiana gotowego programu. Zwraca jej rodzaj albo None, gdy nie ma czego zepsuć."""
    text = program.read_text(encoding="utf-8")
    names = re.search(r"\n    return \((.*)\)\n", text)[1].split(", ")
    types = re.findall(r"\[[^]]*\]", text[text.rindex(" -> ("):text.rindex("{\n", 0, text.rindex("\n    return ")) + 1]
                       .split("{")[0])
    kind = rng.choice(["zamienione wyniki", "zamienione nazwy", "waga", "działanie", "zgubione wyjście"])
    twins = [(i, j) for i in range(len(names)) for j in range(i) if types[i] == types[j]]
    weights = program.with_name(program.stem + ".weights.safetensors")
    if kind in ("zamienione wyniki", "zamienione nazwy"):
        if not twins and kind == "zamienione wyniki":
            return None
        i, j = rng.choice(twins) if kind == "zamienione wyniki" else rng.sample(range(len(names)), 2)
        if kind == "zamienione wyniki":
            other = list(names)
            other[i], other[j] = other[j], other[i]
            text = text.replace(f"\n    return ({', '.join(names)})\n", f"\n    return ({', '.join(other)})\n")
        else:
            start = text.index("\nnet ")  # W fn te same nazwy mogą znaczyć co innego.
            a, b = names[i], names[j]
            text = text[:start] + re.sub(rf"(?<![\w.])({a}|{b})(?![\w(]|=)",
                                         lambda m: b if m[1] == a else a, text[start:])
    elif kind == "waga":
        if not weights.exists():
            return None
        old = weights.read_bytes()
        arrays = load(old)
        name = rng.choice(sorted(arrays))
        value = arrays[name].copy()
        place = rng.randrange(value.size)
        value.flat[place] = (np.nextafter(value.flat[place], value.dtype.type(9)) if value.dtype.kind == "f" else
                             not value.flat[place] if value.dtype == bool else value.flat[place] + 1)
        arrays[name] = value
        weights.write_bytes(save(arrays))
        text = text.replace(sha256(old).hexdigest(), sha256(weights.read_bytes()).hexdigest())
    elif kind == "działanie":
        found = [m for m in re.finditer(r"\b(relu|tanh|sigmoid|abs|neg|identity)\(", text)]
        if not found:
            return None
        m = rng.choice(found)
        text = text[:m.start()] + {"relu": "tanh", "tanh": "sigmoid", "sigmoid": "tanh", "abs": "neg", "neg": "abs",
                                   "identity": "neg"}[m[1]] + "(" + text[m.end():]
    else:
        place, i = text.rindex(" -> ("), rng.randrange(len(names))
        kept, kinds = names[:i] + names[i + 1:], types[:i] + types[i + 1:]

        def listed(items):
            return items[0] if len(items) == 1 else f"({', '.join(items)})"
        text = (text[:place] + f" -> {listed(kinds)} {{" + text[text.index(" {\n", place) + 2:]).replace(
            f"\n    return ({', '.join(names)})\n", f"\n    return {listed(kept)}\n")
    program.write_text(text, encoding="utf-8", newline="\n")
    return kind


def examine(seed):
    rng = random.Random(seed)
    how = rng.random()
    label, made = (("własne", own(rng)) if how < .45 else ("net-dim", SIZES.network(rng)) if how < .75 else
                   ("net-warunek", choices(rng)))
    model, pairs, shape = made if label == "własne" else promoted(rng, *made)
    if rng.random() < .35:
        renamed(rng, model)
    single = len(model.graph.output) == 1
    bind = [part for name, size in pairs.items() for part in ("--dim", f"{name}={size}")]
    with TemporaryDirectory() as folder:
        source, program = Path(folder) / "m.onnx", Path(folder) / "p.aim"
        onnx.save(model, source)
        code, said = cli("convert", source, "-o", program, *bind, "--json")
        if code:
            report = json.loads(said)
            if list(Path(folder).glob("p.*")):
                return label, "BŁĄD: odmowa zostawiła pliki", None, single
            return label, f"odmowa {code}: " + re.sub(r"'[^']*'|[0-9]+", "…", report["error"])[:150], None, single
        report = json.loads(said)
        if cli("verify", program, "--against", source, *bind)[0]:
            return label, "BŁĄD: verify odrzuca wynik convert", None, single
        if cli("build", program)[0]:
            return label, "BŁĄD: build odrzuca wynik convert", None, single
        built = onnx.load(program.with_suffix(".onnx"))
        bound = onnx.ModelProto.FromString(model.SerializeToString())
        for dim, size in zip(bound.graph.input[0].type.tensor_type.shape.dim, shape):
            dim.dim_value = size
        names = [v.name for v in model.graph.output]
        if [report["names"][name] for name in names] != [v.name for v in built.graph.output]:
            return label, "BŁĄD: inna kolejność lub nazwy wyjść", None, single
        data = np.random.default_rng(seed)
        info = model.graph.input[0]
        dtype = helper.tensor_dtype_to_np_dtype(info.type.tensor_type.elem_type)
        left, right, slow, plain = session(bound), session(built), session(model, False), session(built, False)
        for i in range(SAMPLES):
            x = (data.integers(0, 300, shape) if dtype.kind == "i" else data.normal(size=shape) * 10.0 ** data.integers(-3, 4))
            x = (np.round(x) if i % 4 == 0 else x).astype(dtype)
            entry = {built.graph.input[0].name: x}
            expected = left.run(None, {info.name: x})
            if raw(expected) != raw(right.run(None, entry)):
                return label, "BŁĄD: przyjęta sieć daje inne bity", None, single
            if i < 20:
                if raw(slow.run(None, {info.name: x})) != raw(plain.run(None, entry)):
                    return label, "BŁĄD: inne bity bez optymalizacji", None, single
                if raw([right.run([report["names"][name]], entry)[0] for name in names]) != raw(expected):
                    return label, "BŁĄD: inny wynik czytany po nazwie", None, single
        fault = None
        if not single:
            kind = spoil(rng, program)
            if kind:
                code, said = cli("verify", program, "--against", source, *bind)
                fault = kind, code != 0
        independent = len(report.get("independent_outputs", ()))
        return label, f"zgodne, wyjść: {min(len(names), 4)}{'+' if len(names) > 3 else ''}", fault, independent


def main():
    count, first = (int(v) for v in (*sys.argv[1:], *("2000", "0")[len(sys.argv) - 1:]))
    results, faults, reasons, independent = {}, Counter(), Counter(), 0
    with ProcessPoolExecutor(3) as pool:
        for seed, (label, result, fault, extra) in enumerate(pool.map(examine, range(first, first + count), chunksize=10), first):
            entry = results.setdefault(label, Counter())
            entry["przyjęte" if result.startswith("zgodne") else result.split(":")[0]] += 1
            reasons[result] += 1
            if result.startswith("zgodne"):
                independent += bool(extra)
            elif result.startswith("BŁĄD") or reasons[result] == 1:
                print(f"  ziarno {seed}: {result}", flush=True)
            if fault:
                faults[fault] += 1
                if not fault[1]:
                    print(f"  ziarno {seed}: NIE WYKRYTO, {fault[0]}", flush=True)
    print("Źródła: " + "; ".join(f"{k}: {dict(v)}" for k, v in sorted(results.items())))
    for name, counter in (("Wyniki", reasons), ("Uszkodzenia (rodzaj, wykryte)", faults)):
        print(name)
        for key, number in counter.most_common():
            print(f"  {number}: {key}")
    print(f"Przyjęte sieci z wyjściem niezależnym od wejścia: {independent}")
    return any(key.startswith("BŁĄD") for key in reasons) or any(not noticed for _, noticed in faults)


if __name__ == "__main__":
    raise SystemExit(main())
