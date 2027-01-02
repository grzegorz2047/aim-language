"""Próba ładowania wag na żądanie. Osiem gałęzi po 32 MiB, wynik zależy od jednej z nich.

python proba.py KATALOG            przygotuj pliki, uruchom wszystkie warianty, zapisz wyniki.json
Każdy pomiar działa w osobnym procesie, po jednym naraz. Pliki są w pamięci podręcznej systemu.
"""
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
import onnxruntime as ort

N, ROWS, COLS = 8, 2048, 4096
MODES = ("jeden_plik", "wagi_obok", "wagi_obok_bez_przepakowania", "plaski", "plaski_bez_przepakowania",
         "wagi_mapowane_skrot_calosci",
         "sesje_wszystkie", "sesje_na_zadanie", "na_zadanie_skrot_wagi")


def branch(i, names):
    """Zagnieżdżone If: wybór gałęzi i, w przeciwnym razie następnej."""
    leaf = h.make_graph([h.make_node("MatMul", ["x", names[i]], [f"y{i}"])], f"g{i}", [],
                        [h.make_tensor_value_info(f"y{i}", T.FLOAT, [1, COLS])])
    if i == N - 1:
        return leaf
    rest = branch(i + 1, names)
    nodes = [h.make_node("Equal", ["k", f"c{i}"], [f"e{i}"]),
             h.make_node("If", [f"e{i}"], [f"z{i}"], then_branch=leaf, else_branch=rest)]
    return h.make_graph(nodes, f"w{i}", [], [h.make_tensor_value_info(f"z{i}", T.FLOAT, [1, COLS])])


def flat(names):
    """Osiem osobnych If obok siebie. Nieużywana gałąź zwraca zera, wynik jest sumą."""
    nodes = []
    for i in range(N):
        port = h.make_tensor_value_info(f"y{i}", T.FLOAT, [1, COLS])
        used = h.make_graph([h.make_node("MatMul", ["x", names[i]], [f"y{i}"])], f"g{i}", [], [port])
        zero = h.make_tensor_value_info(f"n{i}", T.FLOAT, [1, COLS])
        none = h.make_graph([h.make_node("ConstantOfShape", ["shape"], [f"n{i}"])], f"h{i}", [], [zero])
        nodes += [h.make_node("Equal", ["k", f"c{i}"], [f"e{i}"]),
                  h.make_node("If", [f"e{i}"], [f"z{i}"], then_branch=used, else_branch=none)]
    nodes.append(h.make_node("Sum", [f"z{i}" for i in range(N)], ["y"]))
    return h.make_graph(nodes, "plaski", [], [h.make_tensor_value_info("y", T.FLOAT, [1, COLS])])


def model(graph):
    m = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
    m.ir_version = 8
    return m


def external(tensor, offset):
    t = T(name=tensor.name, data_type=T.FLOAT, dims=tensor.dims, data_location=T.EXTERNAL)
    for key, value in (("location", "wagi.bin"), ("offset", offset), ("length", ROWS * COLS * 4)):
        t.external_data.add(key=key, value=str(value))
    return t


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    inputs = [h.make_tensor_value_info("x", T.FLOAT, [1, ROWS]), h.make_tensor_value_info("k", T.INT64, [])]
    names = [f"w{i}" for i in range(N)]
    tensors, digests = [], []
    with open(root / "wagi.bin", "wb") as f:
        for i in range(N):
            a = rng.standard_normal((ROWS, COLS), "f4")
            f.write(a)
            digests.append(sha256(a).hexdigest())
            tensors.append(nh.from_array(a, names[i]))
            one = h.make_graph([h.make_node("MatMul", ["x", "w"], ["y"])], "jedna", inputs[:1],
                               [h.make_tensor_value_info("y", T.FLOAT, [1, COLS])])
            t = nh.from_array(a, "w")
            one.initializer.append(t)
            onnx.save(model(one), root / f"g{i}.onnx")
            one.initializer[0].CopyFrom(external(t, i * a.nbytes))
            onnx.save(model(one), root / f"m{i}.onnx")
    top = branch(0, names)
    consts = [nh.from_array(np.int64(i), f"c{i}") for i in range(N - 1)]
    for name, weights in (("jeden.onnx", tensors),
                          ("obok.onnx", [external(t, i * ROWS * COLS * 4) for i, t in enumerate(tensors)])):
        g = h.make_graph(list(top.node), "wybor", inputs, list(top.output), [*consts, *weights])
        onnx.save(model(g), root / name)
    top, more = flat(names), [nh.from_array(np.int64(N - 1), f"c{N - 1}"), nh.from_array(np.array([1, COLS]), "shape")]
    g = h.make_graph(list(top.node), "wybor", inputs, list(top.output),
                     [*consts, *more, *(external(t, i * ROWS * COLS * 4) for i, t in enumerate(tensors))])
    onnx.save(model(g), root / "plaski.onnx")
    (root / "skroty.json").write_text(json.dumps(
        {"calosc": sha256(b"".join(nh.to_array(t).tobytes() for t in tensors)).hexdigest(), "wagi": digests}))


class Counters(c.Structure):
    _fields_ = [("cb", c.c_uint32), ("faults", c.c_uint32), *((n, c.c_size_t) for n in (
        "peak_ws", "ws", "a", "b", "d", "e", "pagefile", "peak_pagefile", "private"))]


def memory():
    kernel = c.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = c.c_void_p
    get = c.WinDLL("psapi").GetProcessMemoryInfo
    get.argtypes = [c.c_void_p, c.c_void_p, c.c_uint32]
    m = Counters(cb=c.sizeof(Counters))
    if not get(kernel.GetCurrentProcess(), c.byref(m), m.cb):
        raise OSError("GetProcessMemoryInfo")
    return m


def child(root, mode, picks):
    x = np.random.default_rng(1).standard_normal((1, ROWS), "f4")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    if mode.endswith("bez_przepakowania"):
        options.add_session_config_entry("session.disable_prepacking", "1")
    digests = json.loads((root / "skroty.json").read_text())
    session = lambda path, o=options: ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
    base = memory()
    start = time.perf_counter()
    if mode in MODES[:6]:
        if mode == "wagi_mapowane_skrot_calosci":
            raw = np.memmap(root / "wagi.bin", mode="r", dtype="u1")
            if sha256(raw).hexdigest() != digests["calosc"]:
                raise ValueError("Zmieniony plik wag")
        s = session(root / ("jeden.onnx" if mode == "jeden_plik" else "plaski.onnx" if mode.startswith("plaski") else "obok.onnx"))
        run = lambda k: s.run(None, {"x": x, "k": np.array(k, "i8")})[0]
    elif mode == "sesje_wszystkie":
        every = [session(root / f"g{i}.onnx") for i in range(N)]
        run = lambda k: every[k].run(None, {"x": x})[0]
    else:
        ready, raw = {}, np.memmap(root / "wagi.bin", mode="r", dtype="u1")

        def run(k):
            if k not in ready:
                if mode == "sesje_na_zadanie":
                    ready[k] = session(root / f"g{k}.onnx"), None
                else:
                    size = ROWS * COLS * 4
                    view = raw[k * size:(k + 1) * size]
                    if sha256(view).hexdigest() != digests["wagi"][k]:
                        raise ValueError(f"Zmieniona waga {k}")
                    value = ort.OrtValue.ortvalue_from_numpy(view.view("<f4").reshape(ROWS, COLS))
                    o = ort.SessionOptions()
                    o.intra_op_num_threads = 1
                    o.add_session_config_entry("session.disable_prepacking", "1")
                    o.add_external_initializers(["w"], [value])
                    ready[k] = session(root / f"m{k}.onnx", o), value
            return ready[k][0].run(None, {"x": x})[0]
    opened = time.perf_counter()
    first = run(picks[0])
    done = time.perf_counter()
    out = [first, *(run(k) for k in picks[1:])]
    total = time.perf_counter()
    m = memory()
    print(json.dumps({"otwarcie_ms": 1e3 * (opened - start), "pierwszy_wynik_ms": 1e3 * (done - start),
                      "wszystkie_ms": 1e3 * (total - start), "prywatna_MiB": (m.private - base.private) / 2**20,
                      "szczyt_prywatnej_MiB": (m.peak_pagefile - base.pagefile) / 2**20,
                      "robocza_MiB": (m.ws - base.ws) / 2**20,
                      "wynik": [sha256(y).hexdigest()[:12] for y in out],
                      "suma": [float(np.abs(y).sum()) for y in out]}))


def launch(root, mode, picks):
    return subprocess.run([sys.executable, "-B", __file__, str(root), mode, ",".join(map(str, picks))],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)


def damaged(root):
    """Zmień jeden bajt wagi 5. ORT blokuje zapis, więc plik musi być zamknięty przed uruchomieniem."""
    where, path = 5 * ROWS * COLS * 4 + 12345, root / "wagi.bin"

    def flip():
        with open(path, "r+b") as f:
            f.seek(where)
            old = f.read(1)
            f.seek(where)
            f.write(bytes([old[0] ^ 1]))

    good = {k: json.loads(launch(root, "wagi_obok", [k]).stdout)["wynik"] for k in (3, 5)}
    flip()
    try:
        out = {}
        for mode in ("wagi_obok", "wagi_mapowane_skrot_calosci", "na_zadanie_skrot_wagi"):
            for k in (3, 5):
                p = launch(root, mode, [k])
                out[f"{mode} galaz {k}"] = (p.stderr.strip().splitlines()[-1] if p.returncode else
                                             "wynik bez zmian" if json.loads(p.stdout)["wynik"] == good[k]
                                             else "INNY WYNIK BEZ BŁĘDU")
        return out
    finally:
        flip()


def main(root, repeats=5):
    if not (root / "skroty.json").exists():
        prepare(root)
    report = {}
    for label, picks in (("jedna", [3]), ("wszystkie", [3, 0, 1, 2, 4, 5, 6, 7])):
        rows = {m: [] for m in MODES}
        for r in range(repeats):  # Przeplatana kolejność, żeby dryf nie trafił w jeden wariant.
            for mode in (MODES if r % 2 == 0 else MODES[::-1]):
                p = launch(root, mode, picks)
                if p.returncode:
                    raise RuntimeError(mode + p.stderr[-800:])
                rows[mode].append(json.loads(p.stdout))
        reference = rows[MODES[0]][0]["suma"]
        report[label] = {}
        for mode, results in rows.items():
            med = {key: round(statistics.median(x[key] for x in results), 1)
                   for key in results[0] if key not in ("wynik", "suma")}
            med["identyczne_z_jednym_plikiem"] = all(x["wynik"] == rows[MODES[0]][0]["wynik"] for x in results)
            med["zgodne_1e-5"] = all(np.allclose(x["suma"], reference, rtol=1e-5) for x in results)
            med["zakres_pierwszego_ms"] = [round(f(x["pierwszy_wynik_ms"] for x in results), 1) for f in (min, max)]
            report[label][mode] = med
            print(label, mode, med)
    report["uszkodzona_5"] = damaged(root)
    print(report["uszkodzona_5"])
    report["wersje"] = {"onnxruntime": ort.__version__, "numpy": np.__version__, "python": sys.version.split()[0]}
    Path(__file__).with_name("wyniki.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), "utf-8")


if __name__ == "__main__":
    if len(sys.argv) == 4:
        child(Path(sys.argv[1]), sys.argv[2], [int(k) for k in sys.argv[3].split(",")])
    else:
        main(Path(sys.argv[1]))
