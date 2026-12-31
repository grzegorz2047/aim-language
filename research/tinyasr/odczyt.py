"""Odczyt plików TinyASR pl-cs-sk: budowa, parametry, działania ONNX, zapis INT4.

Użycie: python -I odczyt.py KATALOG_OFICJALNY KATALOG_ONNX WYNIK.json
Wynik trafia do działów „zrodla” i „odczyt”. Czyta tylko SafeTensors, ONNX i TZF. Nie uruchamia modelu ani kodu z pobranych repozytoriów.
"""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper
from safetensors.numpy import load_file

PACK = "pl-cs-sk"


def file_info(path):
    return {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def part(name):
    """Część modelu na podstawie nazwy tensora z SafeTensors lub TZF."""
    if name.startswith("encoder.encoders."):
        return "koder, stos " + name.split(".")[2]
    if name.startswith("simple_"):
        return "tylko trening"
    return {"encoder_embed": "wejście kodera (sploty)", "encoder": "koder, zmniejszenie na wyjściu",
            "decoder": "dekoder", "joiner": "łącznik", "lang_embed": "wektory języka",
            "lang_dec": "wektory języka"}[name.split(".")[0]]


# ---------------------------------------------------------------- TZF

def read_tzf(path):
    """Zapis według opisu w src/model.rs (Tensors::parse_cursor)."""
    b, p = gzip.open(path).read(), 4

    def take(fmt):
        nonlocal p
        v, = struct.unpack_from("<" + fmt, b, p)
        p += struct.calcsize(fmt)
        return v

    def text():
        nonlocal p
        n = take("H")
        p += n
        return b[p - n:p].decode()

    def align():
        nonlocal p
        p = (p + 3) & ~3

    magic = b[:4].decode()
    cfg = {text(): take("i") for _ in range(take("I"))}
    rules = {text(): text() for _ in range(take("I"))}
    tensors = {}
    for _ in range(take("I")):
        name, integer = text(), take("B") == 1
        dims = [take("I") for _ in range(take("B"))]
        n = math.prod(dims)
        if not integer:
            align()
            array = np.frombuffer(b, "<f4", n, p).reshape(dims)
            p += 4 * n
            tensors[name] = dict(kind="f32", dims=dims, stored=4 * n, array=array)
            continue
        bits, group, half = take("B"), take("I"), take("B") == 1
        align()
        row = -(-(n // dims[0]) // group) * group
        total = dims[0] * row
        raw = np.frombuffer(b, np.uint8, total if bits == 8 else (total + 1) // 2, p)
        p += raw.size
        align()
        scale = np.frombuffer(b, "<f2" if half else "<f4", total // group, p)
        p += scale.nbytes
        codes = (raw.view(np.int8) if bits == 8
                 else np.stack([raw & 15, raw >> 4], 1).reshape(-1)[:total].astype(np.int8) - 8)
        codes = codes.reshape(dims[0], row)
        full = codes.reshape(-1, group).astype(np.float32) * scale.astype(np.float32)[:, None]
        array = full.reshape(dims[0], row)[:, :n // dims[0]].reshape(dims)
        tensors[name] = dict(kind=f"int{bits}", dims=dims, stored=raw.nbytes + scale.nbytes, array=array,
                             group=group, scale_type="f16" if half else "f32", scales=scale.size,
                             codes=[int(codes.min()), int(codes.max())],
                             step=np.repeat(scale.astype(np.float32), group).reshape(dims[0], row)
                             [:, :n // dims[0]].reshape(dims))
    pieces = [text() for _ in range(take("I"))]
    assert p == len(b), "Zostały nieodczytane bajty TZF."
    return magic, cfg, rules, tensors, pieces, len(b)


def tzf_report(tzf, weights):
    magic, cfg, rules, tensors, pieces, size = tzf
    kinds, parts = {}, defaultdict(Counter)
    for name, t in tensors.items():
        key = t["kind"] + (f", grupa {t['group']}, skala {t['scale_type']}" if t["kind"] == "int4"
                           else ", jedna skala na wiersz" if t["kind"] == "int8" else "")
        k = kinds.setdefault(key, dict(tensors=0, parameters=0, stored_bytes=0, codes=None))
        k["tensors"] += 1
        k["parameters"] += math.prod(t["dims"])
        k["stored_bytes"] += t["stored"]
        if "codes" in t:
            old = k["codes"] or t["codes"]
            k["codes"] = [min(old[0], t["codes"][0]), max(old[1], t["codes"][1])]
        parts[part(name)][t["kind"]] += t["stored"]
    errors = []
    for name, t in tensors.items():
        if name not in weights or t["kind"] == "f32":
            continue
        w, a, step = weights[name], t["array"], t["step"]
        if w.shape != a.shape:
            a, step = a[:len(w)], step[:len(w)]
        with np.errstate(divide="ignore", invalid="ignore"):
            err = np.abs(w - a) / step
        err = err[np.isfinite(err)]
        errors.append((t["kind"], float(np.median(err)), float((err <= 0.501).mean()), float(err.max()),
                       float(np.linalg.norm(w - a) / np.linalg.norm(w))))
    fit = {kind: dict(tensors=len(e), median_error_in_steps=float(np.median([x[1] for x in e])),
                      share_within_half_step=float(np.mean([x[2] for x in e])), max_error_in_steps=max(x[3] for x in e),
                      median_relative_l2=float(np.median([x[4] for x in e])))
           for kind in ("int4", "int8") if (e := [x for x in errors if x[0] == kind])}
    f32 = {n: t["array"] for n, t in tensors.items() if t["kind"] == "f32" and n in weights}
    same = sum(np.array_equal(weights[n], a) for n, a in f32.items() if weights[n].shape == a.shape)
    return dict(magic=magic, unpacked_bytes=size, tensors=len(tensors), pieces=len(pieces),
                parameters=sum(math.prod(t["dims"]) for t in tensors.values()), kinds=kinds,
                stored_bytes_by_part={k: dict(v) for k, v in parts.items()},
                stored_bytes_total_by_part={k: sum(v.values()) for k, v in parts.items()},
                stored_bytes_total=sum(sum(v.values()) for v in parts.values()),
                empty_vocabulary_values_int8=sum((len(tensors[n]["array"]) - len(weights[n])) * tensors[n]["array"].shape[1]
                                                 for n in ("decoder.embedding.weight", "joiner.output_linear.weight")),
                languages={k: v for k, v in rules.items() if k.count(".") == 1},
                against_float32=fit,
                f32_tensors_identical=[same, len(f32)],
                only_in_tzf=sorted(tensors.keys() - weights.keys()),
                missing_in_tzf=sorted(weights.keys() - tensors.keys()),
                config=cfg)


# ---------------------------------------------------------------- ONNX

def graphs(graph, where="graf główny"):
    yield where, graph
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == attr.GRAPH:
                yield from graphs(attr.g, f"{where} > {node.op_type}.{attr.name}")


def onnx_report(model):
    def port(v):
        t = v.type.tensor_type
        return dict(name=v.name, type=T.DataType.Name(t.elem_type),
                    shape=[d.dim_value if d.HasField("dim_value") else d.dim_param for d in t.shape.dim])

    g = model.graph
    listing, total = [], Counter()
    for where, sub in graphs(g):
        ops = Counter((n.domain or "ai.onnx") + "." + n.op_type for n in sub.node)
        total.update(ops)
        listing.append(dict(graph=where, name=sub.name, nodes=len(sub.node), ops=dict(ops.most_common())))
    weights = Counter()
    for _, sub in graphs(g):
        for t in sub.initializer:
            weights[T.DataType.Name(t.data_type)] += math.prod(t.dims)
    nbits = Counter()
    for _, sub in graphs(g):
        for n in sub.node:
            if n.op_type == "MatMulNBits":
                a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
                nbits[f"bits={a['bits']} block={a['block_size']} accuracy_level={a.get('accuracy_level')} "
                      f"zero_point={'tak' if len(n.input) > 3 and n.input[3] else 'nie'}"] += 1
    return dict(ir=model.ir_version, producer=f"{model.producer_name} {model.producer_version}",
                opset={i.domain or "ai.onnx": i.version for i in model.opset_import},
                largest_float_tensors=dict(sorted(((t.name, math.prod(t.dims)) for _, s in graphs(g) for t in s.initializer
                                                   if t.data_type == T.FLOAT), key=lambda x: -x[1])[:12]),
                functions=len(model.functions), inputs=[port(v) for v in g.input], outputs=[port(v) for v in g.output],
                nodes=sum(x["nodes"] for x in listing), main_nodes=len(g.node), value_info=len(g.value_info),
                initializers=sum(len(s.initializer) for _, s in graphs(g)), initializer_values=dict(weights),
                nonstandard={k: v for k, v in total.items() if not k.startswith("ai.onnx.")},
                nodes_with_empty_input=dict(Counter(n.op_type for _, s in graphs(g) for n in s.node if not all(n.input))),
                nodes_with_many_outputs=dict(Counter(n.op_type for _, s in graphs(g) for n in s.node if len(n.output) != 1)),
                ops=dict(total.most_common()), graphs=listing, matmul_nbits=dict(nbits))


def bits(a):
    a = np.ascontiguousarray(a)
    return a.shape, hashlib.sha256(a.tobytes()).digest()


def match(model, weights):
    """Przypisz każdą wagę ONNX do tensora SafeTensors po bajtach, także po transpozycji."""
    source, derived = {}, {}
    for name, w in weights.items():
        source.setdefault(bits(w), name)
        if w.ndim == 2:
            source.setdefault(bits(w.T), name)
        if w.ndim == 4 and w.shape[2:] == (1, 1):
            source.setdefault(bits(w[:, :, 0, 0].T), name)
        if name.endswith("chunkwise_conv_scale"):
            for side in (0, 1):
                pad = (0, 1) if side == 0 else (1, 0)
                source.setdefault(bits(np.pad(w[side], ((0, 0), pad))), f"{name}[{side}] + kolumna zer")
        if name.endswith("log_scale"):
            derived[name] = np.exp(w)
        if name.endswith("downsample.bias") or name.endswith("downsample_output.bias"):
            e = np.exp(w - w.max())
            derived[name] = e / e.sum()
    lstm_w = np.concatenate([weights["decoder.lstm.weight_ih_l0"], weights["decoder.lstm.weight_hh_l0"]], 1)
    source[bits(lstm_w)] = "decoder.lstm.weight_ih_l0 | weight_hh_l0"
    source[bits(weights["decoder.lstm.bias_ih_l0"] + weights["decoder.lstm.bias_hh_l0"])] = "decoder.lstm.bias_ih_l0 + bias_hh_l0"
    source[bits((weights["decoder.lstm_proj.weight"] * weights["decoder.lstm_gate_m.g"]).T)] = "decoder.lstm_proj.weight * lstm_gate_m.g"
    # Pętla zaczyna od „nic” jako poprzedniego kawałka, więc jego wektor jest w ONNX drugi raz.
    source[bits(weights["decoder.embedding.weight"][:1])] = "decoder.embedding.weight[0], stan początkowy"
    exact, near, left = {}, {}, {}
    count = Counter()
    for _, sub in graphs(model.graph):
        for t in sub.initializer:
            if t.data_type != T.FLOAT:
                continue
            a = numpy_helper.to_array(t)
            if name := source.get(bits(a)):
                exact[t.name] = name
                count["z wag SafeTensors"] += a.size
                continue
            hit = next((n for n, v in derived.items() if v.size == a.size and np.allclose(v.ravel(), a.ravel(), rtol=1e-6, atol=0)), None)
            if hit:
                near[t.name] = hit
                count["policzone z SafeTensors"] += a.size
            else:
                left[t.name] = list(a.shape)
                count["spoza SafeTensors (wzory)"] += a.size
    used = set()
    for value in (*exact.values(), *near.values()):
        base = value.split("[")[0].split(" + kolumna")[0]
        used.update([base] if base in weights else [])
    if any(v.startswith("decoder.lstm.weight") for v in exact.values()):
        used.update(n for n in weights if n.startswith("decoder.lstm"))
    unused = {n: list(w.shape) for n, w in weights.items() if n not in used}
    # Rozliczenie: od wszystkich liczb SafeTensors do liczb ONNX, które z nich pochodzą.
    size = {t.name: math.prod(t.dims) for _, sub in graphs(model.graph) for t in sub.initializer}
    seen, copies, zeros, start = set(), 0, 0, 0
    for tensor, value in exact.items():
        copies += size[tensor] if value in seen else 0
        seen.add(value)
        if "stan początkowy" in value:
            start += size[tensor]
        if "kolumna" in value:
            zeros += size[tensor] - weights[value.split("[")[0]][0].size
    steps = {"SafeTensors": sum(w.size for w in weights.values()),
             "nieużyte w ONNX": -sum(math.prod(s) for s in unused.values()),
             "zastąpione wartością exp lub softmax": -sum(weights[n].size for n in near.values()),
             "dwa przesunięcia LSTM zsumowane w jedno": -weights["decoder.lstm.bias_hh_l0"].size,
             "bramka wliczona w macierz lstm_proj": -weights["decoder.lstm_gate_m.g"].size,
             "dopisane kolumny zer w splotach": zeros, "druga kopia macierzy łącznika": copies, "wektor „nic” jako stan początkowy": start}
    assert sum(steps.values()) == count["z wag SafeTensors"], "Rozliczenie parametrów się nie zgadza."
    return dict(onnx_values=dict(count), reconciliation=steps, exact_tensors=len(exact), derived_tensors=near, formula_tensors=left,
                unused_safetensors=unused, unused_values=sum(math.prod(s) for s in unused.values()))


def fbank_check(model):
    """Czy stałe początku grafu to wzory: okno Poveya z Fourierem i trójkąty melowe."""
    values = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    conv = next(n for n in model.graph.node if n.op_type == "Conv")
    mel = next(n for n in model.graph.node if n.op_type == "MatMul")
    kernel, bank = values[conv.input[1]][:, 0].astype(np.float64), values[mel.input[1]].astype(np.float64)
    i = np.arange(400)
    window = (0.5 - 0.5 * np.cos(2 * np.pi * i / 399)) ** 0.85
    # Odjęcie średniej i wzmocnienie wysokich tonów są liniowe, więc mieszczą się w filtrze.
    centre = np.eye(400) - 1 / 400
    pre = np.eye(400) - 0.97 * np.eye(400, k=-1)
    pre[0, 0] = 1 - 0.97
    k = np.arange(256)[:, None]
    angle = 2 * np.pi * k * i / 512
    base = (window[:, None] * (pre @ centre))
    real, imag = np.cos(angle) @ base, -np.sin(angle) @ base
    want = np.concatenate([real, imag])
    flip = np.concatenate([real, -imag])
    scale = lambda f: 1127 * np.log(1 + np.asarray(f, float) / 700)
    lo, hi = scale(20), scale(7600)
    edges = lo + (hi - lo) / 81 * np.arange(82)
    m = scale(np.arange(256) * 16000 / 512)[:, None]
    tri = np.maximum(0, np.minimum((m - edges[:-2]) / (edges[1:-1] - edges[:-2]), (edges[2:] - m) / (edges[2:] - edges[1:-1])))
    return dict(filter_shape=list(kernel.shape), mel_shape=list(bank.shape),
                filter_max_difference=float(min(np.abs(kernel - want).max(), np.abs(kernel - flip).max())),
                filter_max=float(np.abs(kernel).max()), mel_max_difference=float(np.abs(bank - tri).max()))


def vocabulary(tzf, model, weights):
    """Kawałki słów i listy dozwolone dla języka, z reguł TZF i z ONNX."""
    _, cfg, rules, tensors, pieces, _ = tzf
    rows = len(weights["decoder.embedding.weight"])
    values = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    ids, offsets = values["onnx::Slice_8178"], values["onnx::Gather_8179"]
    own = [set(rules[f"lang.{k}.own"]) for k in range(3)]
    result = dict(tzf_pieces=len(pieces), safetensors_rows=rows, unused_pieces=pieces.count("<unused>"),
                  unused_from_row=next(i for i in range(rows, len(pieces)) if pieces[i] == "<unused>"),
                  extra_embedding_rows_are_zero=bool((tensors["decoder.embedding.weight"]["array"][rows:] == 0).all()),
                  extra_output_bias=sorted(set(tensors["joiner.output_linear.bias"]["array"][rows:].tolist())), languages={})
    for k, code in enumerate(("pl", "cs", "sk")):
        # Język nie dostaje kawałków z literami, które należą tylko do pozostałych języków.
        theirs = set().union(*own) - own[k]
        rule = {i for i in range(rows) if not any(c in theirs for c in pieces[i])}
        listed = set(ids[offsets[k]:offsets[k + 1]].tolist())
        result["languages"][code] = dict(own_letters="".join(sorted(own[k])), allowed_in_onnx=len(listed), same_as_rule=rule == listed)
    result["polish"] = polish_pieces([pieces[i] for i in sorted(ids[offsets[0]:offsets[1]].tolist())])
    return result


# Ocena ręczna, nie słownik: kawałek zaczyna słowo, ma co najmniej 3 litery i bez dopisywania czegokolwiek
# jest zwykłym polskim słowem, także odmienionym. Pominięto słowa rzadkie i wątpliwe, np. „len”, „tom”, „pot”.
# Lista nie jest pełna, więc jej długość to dolna granica.
POLISH_WORDS = """tak nie ale jak kto się jest ten tam Tak aby sam Ale przy jako czy teraz Nie pan tym tego bez ani ich
roku też będzie już bardzo dla tutaj Jak nad który sobie jeszcze które minister może żeby raz więc takie robi jeden powie zna
tylko znam przed cel było pani właśnie rady oni przez czas mali mnie mam kraj tych mówi rok jej być mamy nic coś moc oko gdzie
nich Czy był czyli fakt wiem gra pod Ten zrobi mili komu jedna jedno chyba jakie dobre wie boli sto usta proste
praw prac mów tej samo""".split()


def polish_pieces(allowed):
    """Z czego składają się kawałki dozwolone dla polskiego."""
    special = [p for p in allowed if p.startswith("<")]
    text = [p for p in allowed if not p.startswith("<")]
    start = [p for p in text if p.startswith("▁") and p != "▁"]
    single = [p for p in text if len(p) == 1 and p != "▁"]
    letters = [p for p in single if p.isalpha()]
    inside = [p for p in text if len(p) > 1 and not p.startswith("▁") and any(c.isalpha() for c in p)]
    long = [p.lstrip("▁") for p in (*start, *inside) if p.lstrip("▁").isalpha()]
    sizes = Counter(map(len, long))
    words = ["▁" + w for w in POLISH_WORDS]
    assert min(map(len, POLISH_WORDS)) >= 3 and len(set(words)) == len(words) and set(words) <= set(start), set(words) - set(start)
    rest = [p for p in text if p != "▁" and p not in start and p not in single and p not in inside]
    polish = set("ąćęłńóśźż")
    result = dict(all=len(allowed), special=len(special), space=text.count("▁"), distinct=len(set(allowed)), starting_a_word=len(start),
                  starting_with_a_sign=[p for p in start if not p[1:].isalpha()], inside_a_word=len(inside),
                  single_letters=len(letters), digits=sum(p.isdigit() for p in single),
                  punctuation_and_signs=len(single) - len(letters) - sum(p.isdigit() for p in single), other=rest,
                  letter_pieces=len(long), length_median=float(np.median([len(p) for p in long])),
                  length_mean=round(float(np.mean([len(p) for p in long])), 2), length_counts=dict(sorted(sizes.items())),
                  longest=[p for p in (*start, *inside) if len(p.lstrip("▁")) == max(sizes)],
                  with_polish_letter=sum(bool(polish & set(p.lower())) for p in text),
                  judged_whole_polish_words=len(words), judged_words=words)
    assert sum(result[k] for k in ("special", "space", "starting_a_word", "inside_a_word", "single_letters", "digits", "punctuation_and_signs")) + len(rest) == len(allowed)
    splits = dict(oczywiście=["▁o", "czywiście"], dzień=["▁dzie", "ń"], rozpoznawanie=["▁roz", "po", "zna", "wa", "nie"])
    for word, pieces in splits.items():
        assert "".join(pieces) == "▁" + word and set(pieces) <= set(allowed), word
    return {**result, "possible_splits": splits}


SOURCES = {
    "huggingface.co/TelegramMessenger/TinyASR": "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239",
    "huggingface.co/onnx-community/TinyASR-ONNX": "2d4cedace27b6c08d19066be14c9db8bad00ce1e",
    "github.com/dkaraush/tinyasr": "388ffb2eb7d3ba39d9c6b39272f2d6a47b1dc454"}


def joiner_inputs(model):
    """Co jest dodawane przed tanh w łączniku i skąd pochodzą składniki."""
    graph = model.graph
    loop = next(n for n in graph.node if n.op_type == "Loop")
    body = loop.attribute[0].g
    tanh = next(n for n in body.node if n.op_type == "Tanh")
    add = next(n for n in body.node if n.output[0] == tanh.input[0])
    frame = next(n for n in body.node if n.output[0] == add.input[0])
    make = {o: n for n in graph.node for o in n.output}
    source = make[frame.input[0]]
    parts = [make[k] for k in source.input]
    language = make[parts[1].input[0]]
    return dict(before_tanh=add.op_type, first=frame.op_type + " ramki kodera", second="pamięć tekstu z dekodera, " + add.input[1],
                frame_is=f"{source.op_type}({parts[0].op_type}, {parts[1].op_type})", language_vector=language.input[0])


def main(official, onnx_dir, out):
    official, onnx_dir = Path(official), Path(onnx_dir)
    files = {f"{label}/{p.relative_to(root).as_posix()}": file_info(p)
                        for label, root in (("oficjalny", official), ("onnx", onnx_dir))
                        for p in sorted(root.rglob("*")) if p.is_file()}
    report = {}
    weights = load_file(official / f"checkpoints/float32/{PACK}/model.safetensors")
    parts = defaultdict(lambda: [0, 0])
    for name, w in weights.items():
        parts[part(name)][0] += 1
        parts[part(name)][1] += w.size
    config = json.loads((official / f"checkpoints/float32/{PACK}/config.json").read_text())
    report["config"] = config
    report["safetensors"] = dict(
        tensors=len(weights), parameters=sum(w.size for w in weights.values()),
        bytes=sum(w.nbytes for w in weights.values()), types=dict(Counter(str(w.dtype) for w in weights.values())),
        parts={k: dict(tensors=a, parameters=b, bytes=4 * b) for k, (a, b) in parts.items()},
        shapes={n: list(w.shape) for n, w in weights.items()})
    tzf = read_tzf(official / f"models/{PACK}.tzf.gz")
    report["tzf"] = tzf_report(tzf, weights)
    full = onnx.load(onnx_dir / f"{PACK}/onnx/model.onnx")
    report["onnx_float32"] = onnx_report(full)
    report["onnx_float32"]["weights_match"] = match(full, weights)
    report["vocabulary"] = vocabulary(tzf, full, weights)
    report["joiner_inputs"] = joiner_inputs(full)
    report["onnx_float32"]["fbank"] = fbank_check(full)
    report["onnx_q4"] = onnx_report(onnx.load(onnx_dir / f"{PACK}/onnx/model_q4.onnx"))
    data = json.loads(Path(out).read_text(encoding="utf-8")) if Path(out).exists() else {}
    data.update(zrodla=dict(commits=SOURCES, files=files), odczyt=report)
    Path(out).write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
