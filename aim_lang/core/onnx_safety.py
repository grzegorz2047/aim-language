"""Zabezpieczenia gotowych grafów ONNX przed błędami optymalizatora."""
from collections import ChainMap

# Te operacje zachowują wartość pierwszego argumentu. Cast może np. zamienić 1,75 w 1.
PRESERVE_VALUE = {"Identity", "Expand", "Reshape", "Squeeze", "Unsqueeze"}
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

    # Nazwy wprowadzane w rodzicu nie mogą przesłonić nazw wewnątrz If.
    reserved = set()

    def reserve(graph):
        reserved.update(item.name for item in graph.input)
        reserved.update(item.name for item in graph.initializer)
        reserved.update(name for node in graph.node for name in node.output)
        for child in subgraphs(graph):
            reserve(child)

    def fresh_name(base):
        if not reserved:
            reserve(model.graph)
        candidate, index = base, 0
        while candidate in reserved:
            index += 1
            candidate = f"{base}.{index}"
        reserved.add(candidate)
        return candidate

    def protect(graph, inferred, types, states, large, outer=None):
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
        # Optymalizator usuwa m.in. + 0, / 1, pełny Slice i parę transpozycji.
        # Nie zakładamy, że Mul już jest widoczne. Pomijamy nieużywane ilorazy
        # oraz te, których jedynymi odbiorcami są węzły Max (także nasza osłona).
        exposed = {item.name for item in graph.output}
        for node in graph.node:
            args = [states.get(name, VARIABLE) for name in node.input if name]
            if node.op_type in ("Shape", "Size", "If", "Loop", "Scan"):
                state = MAYBE_ONE
            elif node.op_type in PRESERVE_VALUE:
                state = args[0]
            else:
                state = MAYBE_ONE if all(args) else VARIABLE
            for name in node.output:
                states[name] = state
            if node.op_type != "Max":
                exposed.update(node.input)
        count = sum(protect(*pair, types, states, large, exposed)
                    for pair in zip(subgraphs(graph), subgraphs(inferred), strict=True))
        if outer is not None:
            # Po rozwinięciu If iloraz może wyjść z gałęzi do Mul w rodzicu,
            # a Mul w gałęzi może korzystać z ilorazu obliczonego w rodzicu.
            outer.update(exposed.difference(states.maps[0]))
        nodes = []
        for node in graph.node:
            nodes.append(node)
            if node.op_type != "Div" or node.output[0] not in exposed:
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
            raw, low = fresh_name(name + ".quotient"), fresh_name(name + ".low")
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
