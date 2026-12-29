"""Describe expert reuse from ordered routing metadata alone, without weights.

An ID means (layer, expert). Each selection requests all three projections,
whose byte strides may differ. Historical repeats include returns after a gap.
For adjacent pairs we additionally consider a fresh cache, arbitrary bypass
and perfect knowledge of the next step. The working batch is outside the
retention budget, as in ExpertStream.
"""

from collections import Counter
import re


_NAME = re.compile(r"blk\.(0|[1-9][0-9]*)\.ffn_(gate|up|down)_exps\.weight")
_SCOPE = ("Each adjacent bound applies only to its isolated pair, starting empty "
          "with bypass and known future. These bounds cannot be summed into a "
          "general multi-step bound.")


def _step(route):
    """Validate consecutive triplets, allowing any order of layers or roles."""
    if not isinstance(route, (list, tuple)) or not route or len(route) % 3:
        raise ValueError("Expected complete expert triplets in every step")
    layout, selections = {}, {}
    for start in range(0, len(route), 3):
        sizes = {}
        for row in route[start:start + 3]:
            if not isinstance(row, (list, tuple)) or len(row) != 3:
                raise ValueError("Expected a tensor name, ordered IDs and byte stride")
            name, ids, stride = row
            match = _NAME.fullmatch(name) if isinstance(name, str) else None
            if not match or type(stride) is not int or stride <= 0:
                raise ValueError("Invalid expert tensor name or stride")
            if (not isinstance(ids, (list, tuple)) or not ids
                    or any(type(i) is not int or i < 0 for i in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError("Expert IDs must be distinct nonnegative integers")
            layer, role = int(match[1]), match[2]
            if not sizes:
                block, ordered = layer, tuple(ids)
            if layer != block or role in sizes or tuple(ids) != ordered:
                raise ValueError("Triplet must share a layer and ordered IDs across three roles")
            sizes[role] = stride
        if block in layout:
            raise ValueError("Duplicate layer in step")
        layout[block] = sizes
        selections[block] = set(ordered)
    return layout, selections


def _report(counts, **fields):
    """Fractions use the actual request counts, including first use."""
    return dict(**fields, **counts, projections=3 * counts["ids"],
                repeated_projections=3 * counts["repeated_ids"],
                repeat_fraction=counts["repeated_ids"] / counts["ids"],
                repeated_byte_fraction=counts["repeated_bytes"] / counts["bytes"])


def _bound(histogram, budget):
    """Count the shortest whole projections first, including ties.

    Every repeated projection is used once per step. A hit requires its bytes
    across the boundary. Any fitting subset can be kept by bypassing all other
    requests. The cheapest k items minimize the bytes needed for k hits.
    """
    used = hits = 0
    for size, count in sorted(histogram.items()):
        take = min(count, (budget - used) // size)
        used += take * size
        hits += take
        if take < count:
            break
    return dict(max_hits=hits, min_bytes_for_max_hits=used)


def trace_stats(routes, memory_bytes=0):
    """Return a JSON-ready report for two or more steps of recorded_trace().routes.

    Each layer lists the expert IDs selected at every step of this trace.
    Steps and layers summarize reuse from *any* earlier step. Each adjacent
    entry instead uses just the preceding step, with the second step's request
    count as denominator. No weights, model-specific dimensions or I/O needed.
    """
    if type(memory_bytes) is not int or memory_bytes < 0:
        raise ValueError("Retention budget must be a nonnegative integer byte count")
    if not isinstance(routes, (list, tuple)) or len(routes) < 2:
        raise ValueError("Expected at least two routing steps")
    summary, steps, adjacent = Counter(), [], []
    previous = {}
    for step, route in enumerate(routes):
        layout, selections = _step(route)
        if step == 0:
            schema = layout
            seen = {layer: set() for layer in schema}
            always = {layer: ids.copy() for layer, ids in selections.items()}
            totals = {layer: Counter() for layer in schema}
        elif layout != schema:
            raise ValueError("Layer set or projection stride changed between steps")
        current, histogram = Counter(), Counter()
        for layer, ids in selections.items():
            sizes = layout[layer].values()
            width = sum(sizes)
            repeated = len(ids & seen[layer])
            counts = dict(ids=len(ids), repeated_ids=repeated,
                          bytes=len(ids) * width, repeated_bytes=repeated * width)
            totals[layer].update(counts)
            current.update(counts)
            always[layer].intersection_update(ids)
            seen[layer].update(ids)
            if step:
                overlap = len(ids & previous[layer])
                for size in sizes:
                    histogram[size] += overlap
        summary.update(current)
        steps.append(_report(current, step=step))
        if step:
            pair = dict(ids=current["ids"], bytes=current["bytes"],
                        repeated_ids=sum(histogram.values()) // 3,
                        repeated_bytes=sum(size * count for size, count in histogram.items()))
            adjacent.append(_report(pair, from_step=step - 1, to_step=step,
                                    **_bound(histogram, memory_bytes)))
        previous = selections
    layers = [_report(totals[layer], layer=layer, always_selected=sorted(always[layer]),
                      always_selected_bytes=len(always[layer]) * sum(schema[layer].values()))
              for layer in sorted(totals)]
    return dict(memory_bytes=memory_bytes, scope=_SCOPE, summary=_report(summary),
                steps=steps, layers=layers, adjacent=adjacent)
