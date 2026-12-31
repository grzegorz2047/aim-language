"""Pierwszy etap TinyASR w AIM: od 16 000 próbek do tabeli 100×80 cech dźwięku.

Użycie: python przygotuj.py MODEL.onnx NOWY_KATALOG [--aim KATALOG_REPOZYTORIUM]
Powstają trzy ogniwa:
  a.onnx              fragment wycięty z MODEL.onnx bez zmian, dla dowolnej długości nagrania
  b.onnx              ten sam rachunek dla 16 000 próbek, z działań przyjmowanych przez net
  cechy_dzwieku.aim   program zapisany przez `aim convert` z b.onnx, z dopisanymi komentarzami
  cechy_dzwieku.onnx  graf zbudowany z programu, czyli ogniwo C
Wagi zostają w NOWY_KATALOG. Nie dodawaj ich do repozytorium.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

MODEL_SHA = "e79dac9c"  # Początek skrótu pliku model.onnx, na którym ustalono kryteria.
END = "/Log_output_0"
SAMPLES, WINDOWS, BANDS = 16_000, 100, 80
PROGRAM = "cechy_dzwieku"

HEADER = """\
# Pierwszy etap rozpoznawania mowy TinyASR: z 1 sekundy dźwięku powstaje tabela 100 na 80.
# Wiersz tabeli to okno 25 ms, a kolejne okna zaczynają się co 10 ms.
# Kolumna to pasmo tonów, od niskich (20 Hz) do wysokich (7600 Hz).
# Liczba w tabeli to logarytm głośności danego pasma w danym oknie.
# Nic tu nie jest wyuczone. Tablice liczb skopiowano jednak z modelu, żeby zgadzał się każdy bit.
# Program i pliki obok niego tworzy skrypt przygotuj.py.
"""
# Komentarz przed deklaracją lub krokiem o danej nazwie.
NOTES = {
    "numery_konca": "Numery próbek i kolumn, liczone od zera.",
    "filtry": "512 filtrów po 400 próbek. Para filtrów (256 cosinusów, 256 sinusów) mierzy jeden ton.\n"
              "Filtry zawierają też okno, odjęcie średniej i wzmocnienie wysokich tonów.",
    "pasma_melowe": "Udział każdego z 256 tonów w 80 pasmach. Pasma są coraz szersze, podobnie jak w słuchu.",
    "dolna_granica": "Najmniejsza dopuszczalna głośność. Dzięki niej cisza nie daje logarytmu z zera.",
    "koniec": "1. Dopisz lustrzane odbicie na brzegach, żeby okna przy brzegu też miały 400 próbek.\n"
              "Na końcu 200 próbek, czyli 12,5 ms. Oryginał też tyle dopisuje, choć okna użyją pierwszych 120.",
    "poczatek": "Na początku 120 próbek, czyli 7,5 ms.",
    "nagranie": "120 + 16 000 + 200 = 16 320 próbek.",
    "z_kanalem": "2. Przyłóż filtry do okien po 400 próbek (25 ms), co 160 próbek (10 ms).\n"
                 "Splot wymaga dodatkowego wymiaru: jedno nagranie, jeden kanał.",
    "wszystkie_filtry": "Wynik: 512 filtrów na 100 okien.",
    "okna": "Teraz wiersz to okno, a kolumna to filtr.",
    "cosinusy": "3. Policz moc każdego tonu: cosinus do kwadratu plus sinus do kwadratu.",
    "pasma": "4. Zbierz 256 tonów w 80 pasm.",
    "nie_za_cicho": "5. Zastąp zbyt małe wartości dolną granicą i weź logarytm naturalny.",
}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def cut(model):
    """Ogniwo A: wszystkie działania prowadzące do pierwszego Log, skopiowane bez zmian."""
    graph = model.graph
    make = {o: n for n in graph.node for o in n.output}
    need, stack = set(), [END]
    while stack:
        name = stack.pop()
        if name in make and make[name].name not in need:
            need.add(make[name].name)
            stack.extend(make[name].input)
    nodes = [n for n in graph.node if n.name in need]
    used = {k for n in nodes for k in n.input}
    part = onnx.ModelProto()
    part.CopyFrom(model)
    for field, keep in (("node", nodes), ("initializer", [t for t in graph.initializer if t.name in used]),
                        ("input", [v for v in graph.input if v.name in used]),
                        ("output", [helper.make_tensor_value_info(END, TensorProto.FLOAT, ["okna", BANDS])])):
        del getattr(part.graph, field)[:]
        getattr(part.graph, field).extend(keep)
    return part


def rewrite(part):
    """Ogniwo B: stała długość, Slice i Split przez Gather, Clip bez pustego argumentu, polskie nazwy."""
    ops = [n.op_type for n in part.graph.node]
    want = ["Slice"] * 4 + ["Concat", "Unsqueeze", "Conv", "Gather", "Transpose", "Split", "Mul", "Mul", "Add", "MatMul", "Clip", "Log"]
    if ops != want:
        raise ValueError(f"Inny początek modelu niż w kryteriach: {ops}")
    s1, s2, s3, s4, concat, unsqueeze, conv, first, transpose, split, mul_sin, mul_cos, add, matmul, clip, log = part.graph.node
    value = {t.name: numpy_helper.to_array(t) for t in part.graph.initializer}

    def numbers(node, size):
        """Numery wybierane przez Slice albo Split, odczytane z jego argumentów."""
        start, end, axis, step = (value[k] for k in node.input[1:])
        if axis.tolist() != [1]:
            raise ValueError("Slice działa na innym wymiarze niż próbki.")
        return np.arange(size, dtype=np.int64)[int(start[0]):int(end[0]):int(step[0])]

    if value[split.input[1]].tolist() != [256, 256]:
        raise ValueError("Split dzieli filtry inaczej niż na 256 i 256.")
    constants = {
        "numery_konca": numbers(s1, SAMPLES), "od_tylu_200": numbers(s2, 200),
        "numery_poczatku": numbers(s3, SAMPLES), "od_tylu_120": numbers(s4, 120),
        "wymiar_kanalu": value[unsqueeze.input[1]], "filtry": value[conv.input[1]],
        "pierwsze_nagranie": value[first.input[1]], "numery_cosinusow": np.arange(256, dtype=np.int64),
        "numery_sinusow": np.arange(256, 512, dtype=np.int64), "pasma_melowe": value[matmul.input[1]],
        "dolna_granica": value[clip.input[1]]}
    # Nazwa z A dla każdego wyniku, żeby porównać także kroki pośrednie.
    names = {part.graph.input[0].name: "probki", s1.output[0]: "koniec", s2.output[0]: "koniec_odbity", s3.output[0]: "poczatek",
             s4.output[0]: "poczatek_odbity", concat.output[0]: "nagranie", unsqueeze.output[0]: "z_kanalem", conv.output[0]: "przefiltrowane",
             first.output[0]: "wszystkie_filtry", transpose.output[0]: "okna", split.output[0]: "cosinusy", split.output[1]: "sinusy",
             mul_sin.output[0]: "sinusy_kwadrat", mul_cos.output[0]: "cosinusy_kwadrat", add.output[0]: "moc", matmul.output[0]: "pasma",
             clip.output[0]: "nie_za_cicho", log.output[0]: "cechy"}

    def same(node, extra):
        """To samo działanie z tymi samymi atrybutami. Zmieniają się tylko nazwy."""
        copy = helper.make_node(node.op_type, [names.get(k) or extra[k] for k in node.input if k], [names[k] for k in node.output])
        copy.attribute.extend(node.attribute)
        return copy

    def gather(source, index, output):
        return helper.make_node("Gather", [source, index], [output], axis=1)

    nodes = [gather("probki", "numery_konca", "koniec"), gather("koniec", "od_tylu_200", "koniec_odbity"),
             gather("probki", "numery_poczatku", "poczatek"), gather("poczatek", "od_tylu_120", "poczatek_odbity"),
             same(concat, {}), same(unsqueeze, {unsqueeze.input[1]: "wymiar_kanalu"}), same(conv, {conv.input[1]: "filtry"}),
             same(first, {first.input[1]: "pierwsze_nagranie"}), same(transpose, {}),
             gather("okna", "numery_cosinusow", "cosinusy"), gather("okna", "numery_sinusow", "sinusy"),
             same(mul_sin, {}), same(mul_cos, {}), same(add, {}), same(matmul, {matmul.input[1]: "pasma_melowe"}),
             same(clip, {clip.input[1]: "dolna_granica"}), same(log, {})]
    port = lambda name, *shape: helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
    graph = helper.make_graph(nodes, PROGRAM, [port("probki", 1, SAMPLES)], [port("cechy", WINDOWS, BANDS)],
                              [numpy_helper.from_array(v, k) for k, v in constants.items()])
    opset = next(o.version for o in part.opset_import if not o.domain)
    return helper.make_model(graph, ir_version=part.ir_version, opset_imports=[helper.make_opsetid("", opset)]), names


def describe(source):
    """Dopisz komentarze i nazwij fragment ze splotem. Obliczenia zostają bez zmian."""
    if source.count("graph conv1(") != 1 or source.count("= conv1(") != 1:
        raise ValueError("Program ma inny układ fragmentów graph, niż zakładały kryteria.")
    source = source.replace("graph conv1(", "graph przyloz_filtry(").replace("= conv1(", "= przyloz_filtry(")
    lines, left = [], dict(NOTES)
    for line in source.splitlines():
        words = line.replace(":", " ").split()
        key = words[1] if len(words) > 1 and words[0] in ("weight", "let") else None
        if words[:1] == ["graph"]:
            lines.append("# Splot to jedyne działanie bez czytelnego zapisu w net. Zostaje jako mały plik ONNX bez wag.")
        if key in left:
            indent = line[:len(line) - len(line.lstrip())]
            lines += [f"{indent}# {text}" for text in left.pop(key).split("\n")]
        lines.append(line)
    if left:
        raise ValueError(f"Brak miejsca na komentarze: {sorted(left)}")
    return HEADER + "\n".join(lines) + "\n"


# Pośredni proces ma mało pamięci, więc nie zawyża szczytu mierzonego polecenia.
MEASURE = """import json, resource, subprocess, sys, time
t = time.perf_counter(); p = subprocess.run(sys.argv[1:], capture_output=True, text=True)
print(json.dumps(dict(code=p.returncode, seconds=round(time.perf_counter() - t, 3), out=p.stdout, err=p.stderr,
      peak_mib=round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 1))))"""


def aim(root, *args):
    done = subprocess.run([sys.executable, "-c", MEASURE, sys.executable, str(root / "aim.py"), *map(str, args)],
                          capture_output=True, text=True, cwd=root, check=True)
    return json.loads(done.stdout)


def must(result):
    if result["code"]:
        raise SystemExit(f"AIM: kod {result['code']}\n{result['err'] or result['out']}")
    return result


def main():
    options = argparse.ArgumentParser()
    options.add_argument("model", type=Path)
    options.add_argument("folder", type=Path)
    options.add_argument("--aim", type=Path, default=Path(__file__).resolve().parents[3])
    args = options.parse_args()
    folder, root = args.folder.resolve(), args.aim.resolve()
    folder.mkdir(parents=True)
    model_sha = digest(args.model)
    if not model_sha.startswith(MODEL_SHA):
        print("Uwaga: to inny plik niż model.onnx z kryteriów.")
    part = cut(onnx.load(args.model))
    fixed, names = rewrite(part)
    for name, model in (("a.onnx", part), ("b.onnx", fixed)):
        onnx.checker.check_model(model, full_check=True)
        (folder / name).write_bytes(model.SerializeToString())
    program = folder / f"{PROGRAM}.aim"
    # --flat zachowuje osobne kroki i zwykłe tablice wag, więc program łatwiej czytać.
    converts = []
    for i in range(3):
        trial = folder / f"proba{i}"
        trial.mkdir()
        converts.append(must(aim(root, "convert", folder / "b.onnx", "--flat", "-o", trial / program.name)))
    for path in (folder / "proba0").iterdir():
        shutil.copy(path, folder / path.name)
    raw = program.read_text(encoding="utf-8")
    program.write_text(describe(raw), encoding="utf-8", newline="\n")
    must(aim(root, "check", program))
    build = must(aim(root, "build", program))
    report = json.loads(program.with_suffix(".report.json").read_text(encoding="utf-8"))
    for i in range(3):
        shutil.rmtree(folder / f"proba{i}")
    cost = lambda runs: dict(seconds=statistics.median(r["seconds"] for r in runs), peak_mib=max(r["peak_mib"] for r in runs), runs=len(runs))
    result = dict(
        model=dict(sha256=model_sha, expected=model_sha.startswith(MODEL_SHA)), nodes=dict(a=len(part.graph.node), b=len(fixed.graph.node)),
        names=names, conversion={k: report[k] for k in ("mode", "native_ops", "total_ops", "fragments", "weights_bytes")},
        convert=cost(converts), build=cost([build]),
        weights={t.name: dict(shape=list(t.dims), bytes=len(t.raw_data), sha256=sha256(t.raw_data).hexdigest()) for t in fixed.graph.initializer},
        files={p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(folder.iterdir()) if p.name != program.with_suffix(".report.json").name})
    (folder / "przygotowanie.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("nodes", "conversion", "convert", "build")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
