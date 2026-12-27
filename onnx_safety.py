"""Zabezpieczenia gotowych grafów ONNX przed błędami optymalizatora."""
from collections import ChainMap

# Operacje, po których optymalizator może zobaczyć mnożenie bezpośrednio za dzieleniem.
# Poza Mul nie zmieniają też wartości stałej podanej jako pierwszy argument.
TRANSPARENT = {"Mul", "Identity", "Cast", "Expand", "Reshape", "Squeeze", "Unsqueeze"}
VARIABLE, OTHER, MAYBE_ONE = range(3)


def protect_division(model):
    """Nie pozwól zamienić całkowitego (1 / x) * y na y / x.

    ONNX Runtime 1.32 robi to dla każdego typu, choć 1 / 2 * 6 to 0, a nie 3. Jedynka może powstać
    dopiero przy wczytaniu, gdy znany jest rozmiar partii. Maksimum z najmniejszą liczbą typu
    nie zmienia wyniku i rozdziela oba działania. Pomijamy liczniki zależne od wejścia modelu
    i tablice z więcej niż jednym elementem, bo ta zamiana ich nie obejmuje.
    Zwróć liczbę zabezpieczonych miejsc.
    """
    import numpy as np
    import onnx
    from onnx import AttributeProto, helper, numpy_helper

    floating = {onnx.TensorProto.FLOAT, onnx.TensorProto.DOUBLE, onnx.TensorProto.FLOAT16,
                onnx.TensorProto.BFLOAT16}

    def subgraphs(graph):
        for node in graph.node:
            for attr in node.attribute:
                if attr.type == AttributeProto.GRAPH:
                    yield attr.g
                elif attr.type == AttributeProto.GRAPHS:
                    yield from attr.graphs

    def protect(graph, inferred, types, states, large):
        # Zagnieżdżony graf widzi nazwy zewnętrzne, ale jego własne nazwy nie obowiązują w sąsiednim.
        types, states, large = types.new_child(), states.new_child(), large.new_child()
        for item in (*inferred.input, *inferred.output, *inferred.value_info):
            types[item.name] = item.type.tensor_type.elem_type
            large[item.name] = any(dim.dim_value > 1 for dim in item.type.tensor_type.shape.dim)
        for item in graph.input:
            states[item.name] = VARIABLE
        for item in graph.initializer:
            types[item.name] = item.data_type
            large[item.name] = any(dim > 1 for dim in item.dims)
            one = not large[item.name] and numpy_helper.to_array(item).reshape(-1).tolist() == [1]
            states[item.name] = MAYBE_ONE if one else OTHER
        # ONNX wymaga kolejności topologicznej, więc argumenty są już ocenione.
        followers = {}
        for node in graph.node:
            args = [states.get(name, VARIABLE) for name in node.input if name]
            if node.op_type in ("Shape", "Size", "If", "Loop", "Scan"):
                state = MAYBE_ONE
            elif node.op_type in TRANSPARENT - {"Mul"}:
                state = args[0]
            else:
                state = MAYBE_ONE if all(args) else VARIABLE
            for name in node.output:
                states[name] = state
            for name in node.input:
                followers.setdefault(name, set()).add(node.op_type)
        count = sum(protect(*pair, types, states, large)
                    for pair in zip(subgraphs(graph), subgraphs(inferred), strict=True))
        nodes = []
        for node in graph.node:
            nodes.append(node)
            if node.op_type != "Div" or not followers.get(node.output[0], set()) & TRANSPARENT:
                continue
            numerator, name = node.input[0], node.output[0]
            if states.get(numerator, VARIABLE) != MAYBE_ONE or large.get(numerator):
                continue
            kind = types.get(name) or types.get(node.input[1]) or types.get(numerator)
            if not kind:
                raise ValueError(f"Nieznany typ dzielenia {name!r} w grafie ONNX.")
            if kind in floating:
                continue
            dtype = helper.tensor_dtype_to_np_dtype(kind)
            raw, low = name + ".quotient", name + ".low"
            node.output[0] = raw
            graph.initializer.append(numpy_helper.from_array(np.array(np.iinfo(dtype).min, dtype), low))
            nodes.append(helper.make_node("Max", [raw, low], [name]))
            count += 1
        if count:
            fresh = [onnx.NodeProto.FromString(node.SerializeToString()) for node in nodes]
            del graph.node[:]
            graph.node.extend(fresh)
        return count

    inferred = onnx.shape_inference.infer_shapes(model)
    return protect(model.graph, inferred.graph, ChainMap(), ChainMap(), ChainMap())
