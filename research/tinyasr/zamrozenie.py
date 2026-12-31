"""Ustal długość wejścia i język, zwiń stałe i policz działania, które zostają w koderze.

Użycie: python -I zamrozenie.py MODEL.onnx WYNIK.json (dopisuje dział „zamrozenie”)
Wynikowe grafy zostają w pamięci. Wartości stałych liczy ONNX Runtime, po jednym działaniu.
"""
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper


def encoder(model, samples, language=0):
    """Koder od próbek do ramek dla łącznika, ze stałą liczbą próbek i wybranym językiem."""
    graph = model.graph
    end = next(n for n in graph.node if n.op_type == "Loop")
    frames = end.attribute[0].g.node[0].input[0]  # Pierwsze Gather pętli czyta ramkę kodera.
    known = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    known["language"] = np.array([language], np.int64)
    make = {o: n for n in graph.node for o in n.output}
    need, stack = set(), [frames]
    while stack:
        name = stack.pop()
        if name in make and make[name].name not in need:
            need.add(make[name].name)
            stack.extend(make[name].input)
    nodes = [n for n in graph.node if n.name in need]
    # Kształty wyznacza przebieg na sztucznym szumie z ujawnionymi wyjściami pośrednimi.
    outputs = [helper.make_empty_tensor_value_info(o) for n in nodes for o in n.output if o]
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    del probe.graph.node[:]
    probe.graph.node.extend(nodes)
    del probe.graph.output[:]
    probe.graph.output.extend(outputs)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.log_severity_level = 3
    session = ort.InferenceSession(probe.SerializeToString(), options, providers=["CPUExecutionProvider"])
    noise = np.random.default_rng(1).normal(0, 0.05, (1, samples)).astype(np.float32)
    values = dict(zip([o.name for o in outputs], session.run(
        None, {"input_values": noise, "language": known["language"]})))
    fixed = set(known)
    left = []
    for node in nodes:
        if node.op_type == "Shape" or all(not k or k in fixed for k in node.input):
            fixed.update(node.output)
        else:
            left.append(node)
    return frames, nodes, left, fixed, known, values


def by_part(left):
    """Podział po kolejności działań: cechy dźwięku, sploty wejściowe, warstwy kodera."""
    first = next(i for i, n in enumerate(left) if n.op_type == "Log") + 1
    second = next(i for i, n in enumerate(left) if "/Add_12_output_0" in n.output) + 1
    return {name: dict(Counter(n.op_type for n in nodes).most_common()) for name, nodes in
            (("cechy dźwięku", left[:first]), ("sploty wejściowe i język", left[first:second]), ("warstwy kodera", left[second:]))}


def summary(model, seconds):
    samples = round(seconds * 16000)
    frames, nodes, left, fixed, known, values = encoder(model, samples)
    sizes = {o: values[o] for n in left for o in n.output if o}
    folded = {k: values[k] for n in left for k in n.input if k in fixed and k in values}
    used = {k for n in left for k in n.input if k in known}
    weights = sum(known[k].nbytes for k in used) + sum(v.nbytes for v in folded.values())
    numbers = sum(known[k].size for k in used) + sum(v.size for v in folded.values()) + sum(v.size for v in sizes.values())
    return dict(seconds=seconds, samples=samples, fbank_frames=int(values["/Log_output_0"].shape[0]),
                encoder_frames=int(values[frames].shape[0]), output=list(values[frames].shape),
                nodes_before=len(nodes), nodes_after=len(left), ops_before=dict(Counter(n.op_type for n in nodes).most_common()),
                ops_after=dict(Counter(n.op_type for n in left).most_common()),
                ops_by_part=by_part(left), split_outputs=dict(Counter(len(n.output) for n in left if n.op_type == "Split")),
                empty_inputs=dict(Counter(n.op_type for n in left if not all(n.input))),
                folded_constants=len(folded), folded_values=sum(v.size for v in folded.values()),
                weights_mib=round(weights / 2**20, 1), all_tensor_values=int(numbers),
                largest_tensor=int(max(v.size for v in sizes.values())), max_weights_needed_mib=math.ceil(max(weights, numbers) / 2**20),
                conv=dict(Counter(f"kernel={helper.get_attribute_value(next(a for a in n.attribute if a.name == 'kernel_shape'))} "
                                  f"group={next((a.i for a in n.attribute if a.name == 'group'), 1)}"
                                  for n in left if n.op_type == "Conv")),
                finite=bool(all(np.isfinite(v).all() for v in values.values() if v.dtype.kind == "f")))


def outside(model):
    """Działania poza koderem: przygotowanie pętli i sama pętla z gałęziami."""
    frames, nodes, *_ = encoder(model, 10240)
    names = {n.name for n in nodes}

    def walk(graph):
        for n in graph.node:
            yield n
            for a in n.attribute:
                if a.type == a.GRAPH:
                    yield from walk(a.g)
    loop = next(n for n in model.graph.node if n.op_type == "Loop")
    return dict(before_and_after_loop=dict(Counter(n.op_type for n in model.graph.node if n.name not in names and n is not loop)),
                inside_loop=dict(Counter(n.op_type for a in loop.attribute if a.type == a.GRAPH for n in walk(a.g)).most_common()))


def stage_shapes(model, seconds=10):
    """Rozdzielczość w czasie wzdłuż drogi, odczytana z rzeczywistych kształtów."""
    _, nodes, _, _, _, values = encoder(model, round(seconds * 16000))
    result = []
    for n in nodes:
        if n.op_type == "Softmax":
            result.append(list(values[n.output[0]].shape))
    return dict(seconds=seconds, attention=result,
                front=[list(values[k].shape) for k in ("/Log_output_0", "/Sub_2_output_0", "/Sub_5_output_0", "/Sub_8_output_0", "/Add_12_output_0")])


if __name__ == "__main__":
    model = onnx.load(sys.argv[1])
    start = time.perf_counter()
    report = dict(ort=ort.__version__, lengths=[summary(model, s) for s in (0.64, 5, 10, 20)], stages=stage_shapes(model), outside_encoder=outside(model))
    path = Path(sys.argv[2])
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.write_text(json.dumps({**data, "zamrozenie": report}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(round(time.perf_counter() - start, 1), "s")
    for r in report["lengths"]:
        print(json.dumps(r, ensure_ascii=False))
    print(report["stages"])
