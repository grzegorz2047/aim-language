"""Pierwsza warstwa kodera TinyASR w AIM, dla 1 s dźwięku po polsku.

Użycie: python przygotuj_warstwe.py MODEL.onnx NOWY_KATALOG [--aim KATALOG_REPOZYTORIUM]
Powstają trzy ogniwa i wejścia:
  a.onnx               warstwa wycięta z MODEL.onnx bez zmian, dla dowolnej liczby ramek
  b.onnx               ten sam rachunek dla 46 ramek, z działań przyjmowanych przez net
  warstwa_kodera.aim   program z tego katalogu, ze skrótem SHA-256 utworzonego pliku wag
  warstwa_kodera.onnx  graf zbudowany z programu, czyli ogniwo C
  wejscia.npy          32 tabele z pełnego modelu i 16 losowych
Wagi zostają w NOWY_KATALOG, wskaż go poza repozytorium.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import statistics
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cechy"))
from przygotuj import MODEL_SHA, aim, digest, must  # noqa: E402  Wspólne z etapem dźwięku.
from sprawdz import session, signals  # noqa: E402

START, END = "/Add_13_output_0", "/Add_61_output_0"  # Granice warstwy, nazwy z grafu.
FRAMES, WIDTH, POLISH = 46, 192, 0
PROGRAM = "warstwa_kodera"
LAYER = "encoder_encoders_0_layers_0_"

# Wagi skopiowane z modelu: nazwa w ONNX i nazwa w programie.
WEIGHTS = {
    "onnx::MatMul_8380": "pytania_W", LAYER + "self_attn_weights_in_proj_bias": "pytania_p",
    "onnx::MatMul_8381": "polozenia_W",
    "onnx::MatMul_8395": "mnozenie1_W", LAYER + "feed_forward1_in_proj_bias": "mnozenie1_p",
    "onnx::MatMul_8396": "mnozenie1_V", LAYER + "feed_forward1_out_proj_bias": "mnozenie1_q",
    "onnx::MatMul_8397": "bramkowana_W", LAYER + "nonlin_attention_in_proj_bias": "bramkowana_p",
    "onnx::MatMul_8398": "bramkowana_V", LAYER + "nonlin_attention_out_proj_bias": "bramkowana_q",
    "onnx::MatMul_8399": "zbieranie1_W", LAYER + "self_attn1_in_proj_bias": "zbieranie1_p",
    "onnx::MatMul_8400": "zbieranie1_V", LAYER + "self_attn1_out_proj_bias": "zbieranie1_q",
    "onnx::MatMul_8401": "splot1_W", LAYER + "conv_module1_in_proj_bias": "splot1_p",
    LAYER + "conv_module1_depthwise_conv_causal_conv_weight": "splot1_wstecz",
    LAYER + "conv_module1_depthwise_conv_causal_conv_bias": "splot1_wstecz_p",
    LAYER + "conv_module1_depthwise_conv_chunkwise_conv_weight": "splot1_wokol",
    LAYER + "conv_module1_depthwise_conv_chunkwise_conv_bias": "splot1_wokol_p",
    "/Pad_1_output_0": "splot1_poczatek", "/Pad_2_output_0": "splot1_koniec",
    "onnx::MatMul_8419": "splot1_V", LAYER + "conv_module1_out_proj_bias": "splot1_q",
    "onnx::MatMul_8420": "mnozenie2_W", LAYER + "feed_forward2_in_proj_bias": "mnozenie2_p",
    "onnx::MatMul_8421": "mnozenie2_V", LAYER + "feed_forward2_out_proj_bias": "mnozenie2_q",
    LAYER + "bypass_mid_bypass_scale": "ile_nowego_w_polowie",
    "onnx::MatMul_8422": "zbieranie2_W", LAYER + "self_attn2_in_proj_bias": "zbieranie2_p",
    "onnx::MatMul_8423": "zbieranie2_V", LAYER + "self_attn2_out_proj_bias": "zbieranie2_q",
    "onnx::MatMul_8424": "splot2_W", LAYER + "conv_module2_in_proj_bias": "splot2_p",
    LAYER + "conv_module2_depthwise_conv_causal_conv_weight": "splot2_wstecz",
    LAYER + "conv_module2_depthwise_conv_causal_conv_bias": "splot2_wstecz_p",
    LAYER + "conv_module2_depthwise_conv_chunkwise_conv_weight": "splot2_wokol",
    LAYER + "conv_module2_depthwise_conv_chunkwise_conv_bias": "splot2_wokol_p",
    "/Pad_4_output_0": "splot2_poczatek", "/Pad_5_output_0": "splot2_koniec",
    "onnx::MatMul_8442": "splot2_V", LAYER + "conv_module2_out_proj_bias": "splot2_q",
    "onnx::MatMul_8443": "mnozenie3_W", LAYER + "feed_forward3_in_proj_bias": "mnozenie3_p",
    "onnx::MatMul_8444": "mnozenie3_V", LAYER + "feed_forward3_out_proj_bias": "mnozenie3_q",
    LAYER + "norm_bias": "poziom_odniesienia", "/Exp_10_output_0": "docelowa_glosnosc",
    LAYER + "bypass_bypass_scale": "ile_nowego_na_koncu"}
LEARNED = [v for v in WEIGHTS.values()]
# Stałe wzorów i kształty z modelu.
FIXED = {"/Constant_1857_output_0": "cztery", "/Constant_1890_output_0": "jeden", "/Constant_1895_output_0": "nachylenie",
         "/Constant_1788_output_0": "odejmij_L", "/Constant_1600_output_0": "odejmij_R", "/Constant_1809_output_0": "na_4_glowice_po_32",
         "/Constant_1792_output_0": "na_4_glowice_po_4", "/Constant_1825_output_0": "na_4_glowice_po_12",
         "/Constant_1826_output_0": "z_powrotem_48", "/Constant_output_0": "numer_zero", "/Constant_1919_output_0": "wymiar_zero",
         "/Constant_1885_output_0": "ostatni_wymiar"}
# Zależne tylko od liczby ramek. W A liczone przy każdym uruchomieniu, w B zapisane jako stałe.
LENGTH = {"/Concat_2_output_0": "tabela_polozen", "/Concat_4_output_0": "tabela_po_przesunieciu",
          "/Clip_1_output_0": "ramki_od_poczatku", "/Clip_2_output_0": "ramki_od_konca"}
# Nazwy numerów wybieranych przez Slice i Split. Reszta działań zachowuje nazwy z A.
PICKS = {"/Split_1_output_0": "kolumny_pytan", "/Split_1_output_1": "kolumny_kluczy", "/Split_1_output_2": "kolumny_polozen",
         "/Slice_7_output_0": "bez_pierwszych_45", "/Slice_8_output_0": "ramki_1_sekundy",
         "/Slice_9_output_0": "kolumny_bramki", "/Slice_10_output_0": "kolumny_tresci", "/Slice_11_output_0": "kolumny_mnoznika",
         "/Split_2_output_0": "pierwsze_192", "/Split_2_output_1": "drugie_192",
         "/Split_3_output_0": "pierwsze_192", "/Split_3_output_1": "drugie_192"}
ZEROS = {"/Pad_output_0": "kolumna_zer", "/Pad_3_output_0": "zera_przed_nagraniem", "/Pad_6_output_0": "zera_przed_nagraniem"}
# Kolejność części w programie. Wewnątrz części działania idą od pierwszego argumentu.
PARTS = ["/Softmax_output_0", "/Add_23_output_0", "/Add_27_output_0", "/Add_30_output_0", "/Add_38_output_0", "/Add_43_output_0",
         "/Add_44_output_0", "/Add_47_output_0", "/Add_55_output_0", "/Add_60_output_0", "/Mul_28_output_0", END]
DEFAULTS = {"Gemm": dict(alpha=1.0, beta=1.0, transA=0, transB=0), "Reshape": dict(allowzero=0),
            "ReduceMean": dict(keepdims=1, noop_with_empty_axes=0)}


def attributes(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def plain(name):
    """Nazwa z grafu zapisana tak, żeby AIM ją przyjął."""
    return {START: "wejscie", END: "wyjscie"}.get(name) or re.sub(r"\W", "_", name.removeprefix("/").removesuffix("_output_0")).lower() + "_"


def between(model, end, starts):
    """Fragment modelu do wyniku end, od podanych tabel. Działania skopiowane bez zmian."""
    graph = model.graph
    make = {o: n for n in graph.node for o in n.output}
    constants = {t.name for t in graph.initializer}
    need, stack, inputs = set(), [end], set()
    while stack:
        name = stack.pop()
        if not name or name in constants:
            continue
        if name in starts or name not in make:
            inputs.add(name)
        elif make[name].name not in need:
            need.add(make[name].name)
            stack.extend(make[name].input)
    nodes = [n for n in graph.node if n.name in need]
    used = {k for n in nodes for k in n.input}
    # Pętla z dekoderem ma podgrafy, ale w koderze ich nie ma, więc wystarczą wejścia działań.
    if any(a.type == a.GRAPH for n in nodes for a in n.attribute):
        raise ValueError("Fragment zawiera podgraf.")
    part = onnx.ModelProto()
    part.ir_version = model.ir_version
    part.opset_import.extend(model.opset_import)
    part.graph.name = "fragment"
    part.graph.node.extend(nodes)
    part.graph.initializer.extend(t for t in graph.initializer if t.name in used)
    known = {v.name: v for v in graph.input}
    part.graph.input.extend(known.get(k) or helper.make_tensor_value_info(k, TensorProto.FLOAT, ["ramki", starts[k]]) for k in sorted(inputs))
    part.graph.output.append(helper.make_tensor_value_info(end, TensorProto.FLOAT, ["ramki", None]))
    return part


def inside(part, feed):
    """Wszystkie wyniki pośrednie fragmentu, bez optymalizacji."""
    names = [o for n in part.graph.node for o in n.output if o]
    copy = onnx.ModelProto()
    copy.CopyFrom(part)
    del copy.graph.output[:]
    copy.graph.output.extend(helper.make_empty_tensor_value_info(k) for k in names)
    return dict(zip(names, session(copy, False, 1).run(None, feed), strict=True))


def rewrite(part):
    """Ogniwo B: 46 ramek, Slice i Split przez Gather, Pad przez Concat z zerami, bez domyślnych atrybutów."""
    make = {o: n for n in part.graph.node for o in n.output}
    value = {t.name: numpy_helper.to_array(t) for t in part.graph.initializer}
    # Losowa tabela służy tylko do odczytania kształtów i wartości zależnych od liczby ramek.
    probe = np.random.default_rng(0).normal(0, 0.18, (FRAMES, WIDTH)).astype(np.float32)
    seen = {**value, **inside(part, {START: probe}), START: probe}
    names, stored, nodes = {}, {}, []
    for table in (WEIGHTS, FIXED, LENGTH):
        for old, new in table.items():
            names[old], stored[new] = new, seen[old]
    names[START] = "wejscie"
    used = []

    def constant(name, array):
        if name in stored and stored[name].tobytes() != array.tobytes():
            raise ValueError(f"Dwa różne znaczenia stałej {name}.")
        stored[name] = array
        return name

    def argument(name):
        if name not in names:
            build(name)
        if names[name] in stored and names[name] not in used:
            used.append(names[name])
        return names[name]

    def emit(kind, inputs, output, **attrs):
        for k in inputs:
            if k in stored and k not in used:
                used.append(k)
        names[output] = plain(output)
        nodes.append(helper.make_node(kind, inputs, [names[output]], **attrs))

    def build(output):
        node, attrs = make[output], attributes(make[output])
        source = argument(node.input[0])
        size = seen[node.input[0]].shape
        if node.op_type == "Slice":
            start, end, axis, *step = (int(seen[k].item()) for k in node.input[1:])
            emit("Gather", [source, constant(PICKS[output], np.arange(size[axis], dtype=np.int64)[slice(start, end, *step)])], output, axis=axis)
        elif node.op_type == "Split":
            # W dwóch Split części są równe, w jednym ich rozmiary podaje drugi argument.
            axis, at = attrs["axis"] % len(size), list(node.output).index(output)
            parts = seen[node.input[1]].tolist() if len(node.input) > 1 else [size[axis] // attrs["num_outputs"]] * attrs["num_outputs"]
            first = sum(parts[:at])
            emit("Gather", [source, constant(PICKS[output], np.arange(first, first + parts[at], dtype=np.int64))], output, axis=axis)
        elif node.op_type == "Pad":
            pads = seen[node.input[1]].reshape(2, -1)
            (side, axis), = np.argwhere(pads).tolist()
            shape = [*size[:axis], int(pads[side, axis]), *size[axis + 1:]]
            zeros = constant(ZEROS[output], np.zeros(shape, np.float32))
            emit("Concat", [source, zeros] if side else [zeros, source], output, axis=axis)
        else:
            inputs = [source, *(argument(k) for k in node.input[1:])]
            left = {k: v for k, v in attrs.items() if DEFAULTS.get(node.op_type, {}).get(k, None) != v}
            emit(node.op_type, inputs, output, **left)

    for name in PARTS:
        build(name)
    if set(stored) != set(used):
        raise ValueError(f"Nieużywane stałe: {set(stored) - set(used)}")
    port = lambda name: helper.make_tensor_value_info(name, TensorProto.FLOAT, [FRAMES, WIDTH])
    graph = helper.make_graph(nodes, PROGRAM, [port("wejscie")], [port("wyjscie")],
                              [numpy_helper.from_array(np.array(stored[k]), k) for k in used])
    opset = next(o.version for o in part.opset_import if not o.domain)
    model = helper.make_model(graph, ir_version=part.ir_version, opset_imports=[helper.make_opsetid("", opset)])
    # Do porównań pośrednich: wyniki działań oraz stałe zależne od liczby ramek.
    return model, {k: v for k, v in names.items() if k in make and v not in stored}, {k: LENGTH[k] for k in LENGTH}


def full_model(model, outputs):
    """Cały oryginalny model z dodatkowymi wyjściami."""
    copy = onnx.ModelProto()
    copy.CopyFrom(model)
    copy.graph.output.extend(helper.make_tensor_value_info(k, TensorProto.FLOAT, None) for k in outputs)
    return copy


def random_tables():
    """16 losowych tabel. Odchylenie 0,18 jest jak w 32 tabelach z modelu, a 0,6 jak w ich najbardziej zmiennej kolumnie."""
    return {f"losowa {scale:g}, ziarno {seed}": np.random.default_rng(seed).normal(0, scale, (FRAMES, WIDTH)).astype(np.float32)
            for seed in range(101, 117) for scale in (0.18 if seed <= 112 else 0.6,)}


def inputs_of(model):
    """32 tabele, które pełny model daje przed warstwą, i 16 losowych. Bez optymalizacji, jeden wątek."""
    work = session(full_model(model, [START]), False, 1)
    language = np.array([POLISH], np.int64)
    real = {k: work.run([START], {"input_values": x, "language": language})[0] for k, x in signals().items()}
    return {**real, **random_tables()}


def main():
    options = argparse.ArgumentParser()
    options.add_argument("model", type=Path)
    options.add_argument("folder", type=Path)
    options.add_argument("--aim", type=Path, default=HERE.parents[2])
    args = options.parse_args()
    folder, root = args.folder.resolve(), args.aim.resolve()
    folder.mkdir(parents=True)
    model_sha = digest(args.model)
    expected = model_sha.startswith(MODEL_SHA)
    if not expected:
        print("Uwaga: to inny plik niż model.onnx z kryteriów.")
    model = onnx.load(args.model)
    inputs = inputs_of(model)
    np.save(folder / "wejscia.npy", np.stack(list(inputs.values())))
    part = between(model, END, {START: WIDTH})
    fixed, names, length = rewrite(part)
    onnx.checker.check_model(part)
    onnx.checker.check_model(fixed, full_check=True)
    for name, made in (("a.onnx", part), ("b.onnx", fixed)):
        (folder / name).write_bytes(made.SerializeToString())
    # aim convert zapisuje wagi, fragmenty graph i płaski program. Czytelny program z funkcjami jest w repozytorium.
    converts = []
    for i in range(3):
        trial = folder / f"proba{i}"
        trial.mkdir()
        converts.append(must(aim(root, "convert", folder / "b.onnx", "--flat", "--cases", folder / "wejscia.npy", "--with-probes",
                                 "-o", trial / f"{PROGRAM}.aim")))
    trial = folder / "proba0"
    report = json.loads((trial / f"{PROGRAM}.report.json").read_text(encoding="utf-8"))
    (folder / "plaski.aim").write_bytes((trial / f"{PROGRAM}.aim").read_bytes())
    weights = f"{PROGRAM}.weights.safetensors"
    # Pliki splotów 3 i 4 różnią się od 1 i 2 tylko nazwą, więc program wywołuje każdy z dwóch po dwa razy.
    parts = {f["file"]: f["sha256"] for f in report["fragments"]}
    for name in (weights, *list(parts)[:2]):
        shutil.copy(trial / name, folder / name)
    text = (HERE / f"{PROGRAM}.aim").read_text(encoding="utf-8")
    text, count = re.subn(rf'(weights "{re.escape(weights)}" sha256 ")[0-9a-f]{{64}}"', rf'\g<1>{digest(folder / weights)}"', text)
    if count != 1:
        raise ValueError("Program nie wskazuje pliku wag.")
    program = folder / f"{PROGRAM}.aim"
    program.write_text(text, encoding="utf-8", newline="\n")
    must(aim(root, "check", program))
    build = must(aim(root, "build", program))
    for i in range(3):
        shutil.rmtree(folder / f"proba{i}")
    cost = lambda runs: dict(seconds=statistics.median(r["seconds"] for r in runs), peak_mib=max(r["peak_mib"] for r in runs), runs=len(runs))
    count = lambda made: {k: sum(n.op_type == k for n in made.graph.node) for k in sorted({n.op_type for n in made.graph.node})}
    result = dict(
        model=dict(sha256=model_sha, expected=expected), boundaries=dict(start=START, end=END, frames=FRAMES, width=WIDTH, language="pl"),
        nodes=dict(a=len(part.graph.node), b=len(fixed.graph.node)), operators=dict(a=count(part), b=count(fixed)),
        names=names, length_only=length, learned=LEARNED,
        conversion={k: report[k] for k in ("mode", "native_ops", "total_ops", "fragments", "weights_bytes")},
        convert=cost(converts), build=cost([build]),
        inputs={k: sha256(v.tobytes()).hexdigest() for k, v in inputs.items()},
        weights={t.name: dict(shape=list(t.dims), sha256=sha256(t.raw_data).hexdigest()) for t in fixed.graph.initializer},
        files={p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(folder.iterdir())})
    (folder / "przygotowanie.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("nodes", "convert", "build")}, ensure_ascii=False))
    print({k: v for k, v in result["conversion"].items() if k != "fragments"}, len(parts), "fragmenty graph")


if __name__ == "__main__":
    main()
