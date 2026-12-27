"""Zabezpieczenia gotowych grafów ONNX przed błędami optymalizatora."""

# Operacje, po których optymalizator może zobaczyć mnożenie bezpośrednio za dzieleniem.
TRANSPARENT = {"Mul", "Identity", "Cast", "Expand", "Reshape", "Squeeze", "Unsqueeze"}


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

    types, sources, large = {}, {}, set()

    def collect(graph):
        for item in (*graph.input, *graph.output, *graph.value_info):
            types[item.name] = item.type.tensor_type.elem_type
            if any(dim.HasField("dim_value") and dim.dim_value > 1 for dim in item.type.tensor_type.shape.dim):
                large.add(item.name)
        for node in graph.node:
            for name in node.output:
                sources[name] = node
        for item in graph.input:
            sources[item.name] = None
        for item in graph.initializer:
            types[item.name] = item.data_type
            sources[item.name] = item
        for sub in subgraphs(graph):
            collect(sub)

    def fixed(name, seen):
        """Czy wartość może być znana już przy wczytaniu modelu."""
        source = sources.get(name)
        if name not in seen:
            if source is None:
                seen[name] = False
            elif isinstance(source, onnx.TensorProto) or source.op_type in ("Shape", "Size", "If", "Loop", "Scan"):
                seen[name] = True
            else:
                seen[name] = all(fixed(item, seen) for item in source.input if item)
        return seen[name]

    def one(name):
        source = sources.get(name)
        while isinstance(source, onnx.NodeProto) and source.op_type in TRANSPARENT - {"Mul"}:
            source = sources.get(source.input[0])  # Te operacje nie zmieniają wartości stałej.
        if isinstance(source, onnx.TensorProto):
            value = numpy_helper.to_array(source)
            return value.size == 1 and value.item() == 1 and name not in large
        return name not in large and fixed(name, known)

    def subgraphs(graph):
        for node in graph.node:
            for attr in node.attribute:
                if attr.type == AttributeProto.GRAPH:
                    yield attr.g
                elif attr.type == AttributeProto.GRAPHS:
                    yield from attr.graphs

    floating = {onnx.TensorProto.FLOAT, onnx.TensorProto.DOUBLE, onnx.TensorProto.FLOAT16,
                onnx.TensorProto.BFLOAT16}
    known = {}
    collect(onnx.shape_inference.infer_shapes(model).graph)

    def protect(graph):
        count = sum(protect(sub) for sub in subgraphs(graph))
        followers = {}
        for node in graph.node:
            for name in node.input:
                followers.setdefault(name, set()).add(node.op_type)
        nodes = []
        for node in graph.node:
            nodes.append(node)
            name = node.output[0] if node.output else ""
            if node.op_type != "Div" or not followers.get(name, set()) & TRANSPARENT or not one(node.input[0]):
                continue
            kind = types.get(name) or types.get(node.input[1]) or types.get(node.input[0])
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

    return protect(model.graph)
