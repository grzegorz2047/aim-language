"""Pokaz wcześniejszego wyjścia: jedna sieć z if i dwa zwykłe programy, które robią to samo.

  python research/net-warunek/pokaz.py            sprawdź i zmierz pokaz/siec.aim
  python research/net-warunek/pokaz.py --utworz   zapisz sieć od nowa (sztuczne wagi z ziarna losowego)
"""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import statistics
import sys
import tempfile
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np
import onnxruntime as ort
from safetensors.numpy import load, save

from aim_lang.net.branches import flat_nodes
from aim_lang.net.build import build_net
from aim_lang.net.syntax import format_net, parse_net
from aim_lang.net.verify import compare, make_session, structure

FOLDER = Path(__file__).with_name("pokaz")
FULL, SHORT, REPEATS, SERIES = 24, 2, 500, 10

BLOCK = """fn blok(x: [f32; 256, 64], a: [f32; 64, 64], b: [f32; 64, 64]) -> [f32; 256, 64] {
  let m = x @ a let r = relu(m) let n = r @ b let s = x + n let y = tanh(s) return y }"""
HEAD = """fn glowa(x: [f32; 256, 64], g: [f32; 64, 10]) -> [f32; 1, 10] {
  let m = reducemean(x, axes=[0]) let z = m @ g let y = softmax(z, axis=1) return y }"""


def blocks(count, first="x", last="stan"):
    names = [first, *(f"k{i}" for i in range(1, count)), last]
    return " ".join(f"let {b} = blok({a}, a, b)" for a, b in zip(names, names[1:]))


def write(functions, body, arrays, name):
    raw = save(arrays)
    weights = "\n".join(f"weight {k}: [f32; {', '.join(map(str, v.shape))}]" for k, v in arrays.items())
    source = (f'opset 17 ir 8 weights "{name}.weights.safetensors" sha256 "{sha256(raw).hexdigest()}"\n{weights}\n'
              + "\n".join(functions) + f"\nnet {name}(x: [f32; 256, 64]) -> [f32; 1, 10] {{ {body} }}")
    return format_net(parse_net(source)), {f"{name}.weights.safetensors": raw}


def programs(arrays):
    """Sieć z if oraz jej krótka i pełna ścieżka jako osobne programy bez if."""
    arrays = {name: arrays[name] for name in "abg"}
    rest = ("fn reszta(x: [f32; 256, 64], a: [f32; 64, 64], b: [f32; 64, 64], g: [f32; 64, 10]) -> [f32; 1, 10] "
            f"{{ {blocks(FULL - SHORT)} let y = glowa(stan, g) return y }}")
    short = f"{blocks(SHORT)} let szybki = glowa(stan, g)"
    return {"siec": write([BLOCK, HEAD, rest], f"""{short} let pewnosc = reducemax(szybki, axes=[1])
                let prog = vector_f32(values=[0.5])
                let wynik = if pewnosc > prog {{ szybki }} else {{ reszta(stan, a, b, g) }} return wynik""", arrays, "siec"),
            "krotka": write([BLOCK, HEAD], short + " return szybki", arrays, "krotka"),
            "pelna": write([BLOCK, HEAD], f"{blocks(FULL)} let wynik = glowa(stan, g) return wynik", arrays, "pelna")}


def create():
    rng = np.random.default_rng(24)
    arrays = {"a": rng.normal(0, .12, (64, 64)), "b": rng.normal(0, .12, (64, 64)), "g": rng.normal(0, .9, (64, 10))}
    source, files = programs({k: v.astype(np.float32) for k, v in arrays.items()})["siec"]
    FOLDER.mkdir(exist_ok=True)
    (FOLDER / "siec.aim").write_text(source, encoding="utf-8", newline="\n")
    for name, raw in files.items():
        (FOLDER / name).write_bytes(raw)


def timed(first, second, x):
    """Mediany obu sieci w ms z jednej serii. Uruchomienia idą na przemian, w zmiennej kolejności."""
    times = [], []
    for i in range(REPEATS + 20):
        for which in ((0, 1) if i % 2 else (1, 0)):
            active = (first, second)[which]
            start = time.perf_counter()
            active.run(None, {"x": x})
            if i >= 20:  # Pierwsze uruchomienia tylko rozgrzewają.
                times[which].append((time.perf_counter() - start) * 1000)
    return tuple(map(statistics.median, times))


def profile(model, x, optimize):
    """Które działania naprawdę ruszyły. Nazwy węzłów dopisujemy tylko w kopii do profilu."""
    copy = type(model).FromString(model.SerializeToString())
    for place, node in flat_nodes(copy.graph):
        node.name = "/".join(map(str, place)) if len(place) == 3 else f"glowny/{place[0]}"
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.log_severity_level = 4
    options.enable_profiling = True
    options.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimize
                                        else ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    with tempfile.TemporaryDirectory() as folder:
        options.profile_file_prefix = str(Path(folder) / "p")
        active = ort.InferenceSession(copy.SerializeToString(), options, providers=["CPUExecutionProvider"])
        active.run(None, {"x": x})
        events = json.loads(Path(active.end_profiling()).read_text(encoding="utf-8"))
        del active
    ran = [e for e in events if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]
    side = Counter("then" if "/then/" in e["name"] else "else" if "/else/" in e["name"] else "główne" for e in ran)
    products = sum(e["args"]["op_name"] in ("MatMul", "FusedMatMul", "Gemm") for e in ran)
    return side, products


def main():
    if "--utworz" in sys.argv:
        create()
    source = (FOLDER / "siec.aim").read_text(encoding="utf-8")
    raw = (FOLDER / "siec.weights.safetensors").read_bytes()
    made = programs(load(raw))
    assert made["siec"][0] == source
    models = {name: build_net(parse_net(text), files) for name, (text, files) in made.items()}
    net = models["siec"]
    then, other = (sum(place[1:2] == (s,) for place, _ in flat_nodes(net.graph)) for s in ("then", "else"))
    print(f"Python {platform.python_version()}, ONNX Runtime {ort.__version__}, 1 wątek, {platform.machine()}")
    print(f"Działania: główne {len(net.graph.node)}, w then {then}, w else {other}")
    print("Pliki ONNX: " + ", ".join(f"{k} {m.ByteSize()} B" for k, m in models.items()))

    active = {name: make_session(model) for name, model in models.items()}
    rng = np.random.default_rng(7)
    samples = {True: [], False: []}
    wrong = 0
    for i in range(200):
        # Różna skala wejścia daje raz pewną, raz niepewną odpowiedź.
        x = (rng.normal(0, 1, (1, 64)) * rng.uniform(0, 2) + rng.normal(0, .3, (256, 64))).astype(np.float32)
        y, short, full = (active[name].run(None, {"x": x})[0] for name in ("siec", "krotka", "pelna"))
        early = bool(short.max() > np.float32(.5))
        samples[early].append(x)
        wrong += y.tobytes() != (short if early else full).tobytes()
        assert short.tobytes() != full.tobytes()
    print(f"\nZgodność co do bitu z osobnymi programami, pełna optymalizacja: {200 - wrong} z 200 wejść "
          f"(krótka ścieżka {len(samples[True])}, pełna {len(samples[False])})")

    cases = np.stack(samples[True][:4] + samples[False][:4])
    result = compare(net, net, cases, auto=False)
    print(f"verify z sobą samym: struktura {structure(net, net)['exact']}, liczby {result['exact']}, "
          f"próby {[(c['then'], c['else']) for c in result['conditions']]}, pełne pokrycie {result['branches_complete']}")

    print(f"\nCzas w ms. {SERIES} serii, każda z nowymi sesjami i po {REPEATS} uruchomień na przemian. "
          "Mediana z serii [najmniejsza, największa]:")
    for early, label, name in ((True, "krótka", "krotka"), (False, "pełna", "pelna")):
        rows = [timed(make_session(net), make_session(models[name]), samples[early][0]) for _ in range(SERIES)]
        rows = [(a, b, a - b) for a, b in rows]
        shown = [f"{statistics.median(v):.3f} [{min(v):.3f}, {max(v):.3f}]" for v in zip(*rows)]
        print(f"  ścieżka {label}: sieć z if {shown[0]}, osobny program {shown[1]}, różnica {shown[2]}")

    print("\nProfil ONNX Runtime, działania uruchomione w jednym przebiegu:")
    for early, label in ((True, "krótka"), (False, "pełna")):
        for optimize in (False, True):
            side, products = profile(net, samples[early][0], optimize)
            print(f"  {label}, optymalizacja {'pełna' if optimize else 'wyłączona'}: główne {side['główne']}, "
                  f"then {side['then']}, else {side['else']}, mnożenia macierzy {products}")
    return bool(wrong)


if __name__ == "__main__":
    raise SystemExit(main())
