"""Czy verify liczące gałęzie po kolei daje dokładnie to samo co wersja z wszystkimi sesjami naraz.

  python research/net-warunek/kolejno.py STARA NOWA [LICZBA] [ZIARNO]

Losowe sieci z if porównujemy z nimi samymi, z uszkodzoną kopią i z inną siecią. Działania potrafią dać
NaN, nieskończoność, błąd wykonania i błąd budowy sesji. Obie wersje AIM działają w osobnych procesach
na tych samych plikach, a potem porównujemy cały raport JSON albo treść błędu.
"""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

FUNCTIONS = """
fn ryzyko(v: [f32; 1, 3], t: [f32; 4]) -> [f32; 1, 3] { let i = i64(v) let r = gather(t, i, axis=0) return r }
fn polowa(v: [f32; 1, 3]) -> [f32; 1, 3] { let h = f16(v) let m = h * h let r = m - h let y = f32(r) return y }
fn brak(v: [f32; 1, 3]) -> [f32; 1, 3] { let i = i64(v) let r = relu(i) let y = f32(r) return y }
"""


def generate(task):
    """Zapisz pary modeli i danych. Wszystko powstaje raz, więc obie wersje dostają te same bajty."""
    folder, seed = Path(task[0]), task[1]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import losowe
    import numpy as np
    from safetensors.numpy import save

    rng, data = random.Random(seed), np.random.default_rng(seed)

    def model():
        losowe.UNARY = ["relu", "tanh", "abs", "neg", "polowa", *rng.sample(["log", "sqrt", "ryzyko", "exp"], 2)]
        if rng.random() < .05:
            losowe.UNARY.append("brak")
        losowe.BINARY = ["+", "-", "*", *["/"] * (rng.random() < .5)]
        arrays = {k: data.normal(0, 1, shape).astype(np.float32)
                  for k, shape in dict(w=(3, 3), u=(3, 3), a=(1, 3), b=(1, 3)).items()}
        arrays["prog"] = np.array([[rng.choice([0, -.5, .5, -0.0])]], np.float32)
        source, _ = losowe.network(rng, arrays)
        head, body = source.split("net n(")
        body = body.replace("ryzyko(", "\0")
        while "\0" in body:  # ryzyko(v) → ryzyko(v, t)
            start, rest = body.split("\0", 1)
            name, rest = rest.split(")", 1)
            body = f"{start}ryzyko({name}, t){rest}"
        kept = {k: arrays[k] for k in arrays if f"weight {k}:" in head}
        extra = ""
        if "ryzyko(" in body:
            kept["t"], extra = data.normal(0, 1, 4).astype(np.float32), "weight t: [f32; 4]\n"
        raw = save(kept)
        head = head.replace(head.split('sha256 "')[1].split('"')[0], sha256(raw).hexdigest())
        used = "\n".join(line for line in FUNCTIONS.strip().splitlines() if line.split("(")[0][3:] + "(" in body)
        try:
            return losowe.build_net(losowe.parse_net(f"{head}{extra}{used}\nnet n({body}"), {"w.safetensors": raw})
        except ValueError as exc:
            if "nie wpływa" not in str(exc):
                raise
    first, second = model(), model()
    if first is None:
        return 0
    others = [first]
    for _ in range(4):
        try:
            others.append(losowe.validate_model(losowe.damage(rng, first)))
        except ValueError:
            pass
    others += [second] * (second is not None)
    for i, other in enumerate(others):
        # Czasem każda próba jest zwyczajna, a czasem jedna z nich psuje sieć lub samo wejście.
        rows = data.normal(0, rng.choice([.3, 1, 3]), (rng.randint(1, 6), 1, 1, 3)).astype(np.float32)
        rows = np.abs(rows) if rng.random() < .4 else rows
        if rng.random() < .4:
            rows[rng.randrange(len(rows)), 0, 0, rng.randrange(3)] = rng.choice([0, -9, 9, 1e30, np.nan, np.inf])
        pair = (first, other) if rng.random() < .7 else (other, first)
        name = folder / f"{seed:06}-{i}"
        for side, item in zip("ab", pair):
            Path(f"{name}.{side}").write_bytes(item.SerializeToString())
        np.save(f"{name}.npy", rows.reshape(-1, 1, 3))
    return len(others)


WORKER = r"""
import json, sys
from hashlib import sha256
from pathlib import Path
repo, folder, part, parts, batch = sys.argv[1], Path(sys.argv[2]), *map(int, sys.argv[3:6])
sys.path.insert(0, repo)
import numpy as np, onnx
from onnx import helper, TensorProto
from aim_lang.net import verify
assert Path(verify.__file__).is_relative_to(repo)
create = verify.make_session
def failing(numbers):
    # Kolejność tworzenia sesji jest teraz inna, więc błąd zależy od treści grafu, a nie od numeru.
    def make(model, *, optimize=True):
        data = model if isinstance(model, bytes) else model.SerializeToString()
        graph = onnx.load_model_from_string(data).graph
        key = json.dumps([optimize, [o.name for o in graph.output], len(graph.input)])
        if sha256((key + str(numbers)).encode()).digest()[0] < 24:
            raise ValueError("Sesja " + key)
        return create(model, optimize=optimize)
    return make
class Unstable:
    # Sesja, która zawodzi dla części wejść. Decyduje treść grafu i danych, a nie kolejność wywołań.
    def __init__(self, model, seed, **kwargs):
        data = model if isinstance(model, bytes) else model.SerializeToString()
        graph = onnx.load_model_from_string(data).graph
        nodes = [[n.op_type, *n.input] for n in graph.node if n.op_type != "If"]
        self.key = json.dumps([seed, str(kwargs), nodes, [o.name for o in graph.output]])
        self.session = create(model, **kwargs)
    def run(self, names, feed):
        mark = sha256(self.key.encode() + b"".join(feed[k].tobytes() for k in sorted(feed))).digest()
        if mark[0] < 12:
            raise RuntimeError("awaria " + mark.hex()[:12])
        return self.session.run(names, feed)
if batch and hasattr(verify, "MIN_BATCH"):
    verify.MIN_BATCH = verify.MAX_BATCH = batch
    verify.ARRAY = 0
for path in sorted(folder.glob("*.npy"))[part::parts]:
    a, b = (onnx.load_model_from_string(path.with_suffix(s).read_bytes()) for s in (".a", ".b"))
    before = a.SerializeToString(), b.SerializeToString()
    rows = np.load(path)
    for mode, (cases, auto) in enumerate((
            (rows, False), (rows, True), (None, True), (rows, True), (np.abs(rows), True))):
        verify.make_session = {3: failing(path.stem), 4: lambda m, **kw: Unstable(m, path.stem, **kw)}.get(mode, create)
        try:
            found = json.dumps(verify.compare(a, b, cases, auto=auto), sort_keys=True)
        except ValueError as exc:
            found = "BŁĄD " + str(exc)
        except Exception as exc:
            found = f"WYJĄTEK {type(exc).__name__} {exc}"
        print(json.dumps([path.stem, mode, found]))
    if before != (a.SerializeToString(), b.SerializeToString()):
        print(json.dumps([path.stem, "model", "ZMIENIONY"]))
"""


def main():
    old, new = (str(Path(p).resolve()) for p in sys.argv[1:3])
    amount, start = (int(sys.argv[i]) if len(sys.argv) > i else value for i, value in ((3, 60), (4, 0)))
    with tempfile.TemporaryDirectory() as folder:
        with ProcessPoolExecutor(4) as pool:
            pairs = sum(pool.map(generate, [(folder, start + i) for i in range(amount)], chunksize=10))

        def run(repo, batch):
            def one(part):
                return subprocess.run([sys.executable, "-c", WORKER, repo, folder, str(part), "4", str(batch)],
                                      cwd=folder, capture_output=True, text=True, check=True).stdout.splitlines()
            with ThreadPoolExecutor(4) as pool:
                return sorted(line for lines in pool.map(one, range(4)) for line in lines)
        expected = run(old, 0)
        kinds = {}
        for line in expected:
            found = json.loads(line)[2]
            if found.startswith("{"):
                report = json.loads(found)
                kind = "zgodne" if report["exact"] else "różnica"
                if any(c["forced_undefined"] for c in report.get("conditions", ())):
                    kind += " z niepoliczalną gałęzią"
            else:
                kind = next((name for text, name in (("awaria", "wstrzyknięty błąd wykonania"), ("warunku if", "NaN w warunku"), ("na wejściu", "NaN na wejściu"),
                                                     ("we wzorcu", "NaN lub inf we wzorcu"), ("Runtime dla", "błąd wykonania"),
                                                     ("Sesja", "błąd budowy sesji"),
                                                     ("Nie można uruchomić", "działanie bez obsługi w ORT")) if text in found), found[:60])
            kinds[kind] = kinds.get(kind, 0) + 1
        print(f"Par sieci: {pairs}, porównań: {len(expected)}. "
              + ", ".join(f"{k}: {v}" for k, v in sorted(kinds.items())))
        different = 0
        # Zwykła porcja, po jednej próbie i po kilka prób.
        for batch in (0, 1, 1500):
            found = run(new, batch)
            wrong = [pair for pair in zip(expected, found, strict=True) if pair[0] != pair[1]]
            different += len(wrong)
            print(f"Porcja {batch or 'domyślna'}: różnic {len(wrong)}")
            for pair in wrong[:3]:
                print(*pair, sep="\n")
    sys.exit(different > 0)


if __name__ == "__main__":
    main()
