"""Utwórz otwarte wagi steru i graf dla pełnych, niezależnych wierszy."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

from aim_lang.core.compiler import Program, compile_program
from aim_lang.core.contracts import Contract
from aim_lang.core.models import export_classifier
from examples.lab3.shoal import DIRECTIONS, HERE


def layers():
    """Wyznacz po osiem ocen trasy, meduzy i odstępu od najbliższej ryby."""
    a = np.zeros((72, 8), np.float32)
    b = np.zeros(72, np.float32)
    c = np.zeros((24, 72), np.float32)
    d = np.zeros(24, np.float32)
    e = np.zeros((8, 24), np.float32)
    for k, (dx, dy) in enumerate(DIRECTIONS):
        # Przesunięcie 2048 zachowuje całe wyrażenie liniowe za ReLU.
        a[k, :4] = dx, dy, dx, dy
        b[k] = 2048 - 256 * (dx + dy)
        c[k, k] = e[k, k] = 1
        for group, (scale, threshold, penalty) in enumerate(((10, 112, 52), (2, 28, 22))):
            start = 8 + 8*k + 4*group
            for axis, delta in enumerate((dx, dy)):
                # |x| = ReLU(x) + ReLU(-x)
                j = start + 2*axis
                a[j:j+2, 4 + 2*group + axis] = 1, -1
                b[j] = -128 - scale*delta
                b[j+1] = -b[j]
            i = k + 8*(group+1)
            c[i, start:start+4] = -1
            d[i] = threshold
            e[k, i] = -penalty
    return ((a, b), (c, d), (e, np.zeros(8, np.float32)))


def encode():
    names = ("light_x", "light_y", "vx", "vy", "jelly_x", "jelly_y", "fish_x", "fish_y")
    contract = Contract(names, ("E", "SE", "S", "SW", "W", "NW", "N", "NE"))
    return export_classifier(layers(), contract)[0]


def specialize(folder):
    """Obsłuż tylko znaną pętlę drukującą kierunek na pełnych porcjach."""
    program = Program((folder / "shoal.aim").read_text("utf-8"), folder)
    pattern = """let fish : [ u8 ; 8 ] = [ 0 ; 8 ]
        let i : u4 = 0 for b in input {
        fish [ i ] = b i = wrap ( i + 1 )
        if i == 8 { print rudder ( fish ) i = 0 } }
        if i != 0 { print "!" }""".split()
    if ([t for t, _ in program.script] != pattern or program.functions or program.policies != {"rudder": "immutable"}
            or program.groups or set(program.sizes) != {"rudder"}):
        raise ValueError("Adapter obsługuje wyłącznie pętlę z shoal.aim.")
    compile_program(program, layout="sparse")
    model = program.models["rudder"]
    if model[0][0].shape[1] != 8 or model[-1][1].shape != (8,):
        raise ValueError("Ster wymaga ośmiu cech i ośmiu kierunków.")
    classifier = onnx.load_model_from_string(export_classifier(model)[1])
    # Zmień wewnętrzne nazwy, aby porty programu nosiły nazwy input i output.
    nodes = list(classifier.graph.node)
    nodes[0].input[0] = "features"
    nodes[-1].output[0] = "logits"
    graph = h.make_graph([
        h.make_node("Reshape", ["input", "shape"], ["rows"]),
        h.make_node("Cast", ["rows"], ["features"], to=T.FLOAT),
        *nodes,
        h.make_node("ArgMax", ["logits"], ["ids"], axis=1, keepdims=0),
        h.make_node("Add", ["ids", "ascii"], ["codes"]),
        h.make_node("Cast", ["codes"], ["output"], to=T.UINT8),
    ], "Shoal / complete records", [h.make_tensor_value_info("input", T.UINT8, ["bytes"])],
       [h.make_tensor_value_info("output", T.UINT8, ["fish"])],
       initializer=[*classifier.graph.initializer, h.make_tensor("shape", T.INT64, [2], [-1, 8]),
                    h.make_tensor("ascii", T.INT64, [], [48])])
    result = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(result, full_check=True)
    return result.SerializeToString()


if __name__ == "__main__":
    (HERE / "rudder.safetensors").write_bytes(encode())
    (HERE / "shoal.complete.onnx").write_bytes(specialize(HERE))
    print("Zapisano rudder.safetensors i shoal.complete.onnx")
