"""Raport powtarzanych bloków grafu net multi.

Bloki szukamy po przepływie danych, nie po kolejności węzłów w pliku.
Raport niczego nie zmienia: kod AIM i odtworzony graf ONNX zostają takie same.

Trzy poziomy:
1. Pień modelu dzielimy w węzłach, przez które przechodzi każda droga od głównego
   wejścia do głównego wyniku. Warstwa zaczyna się tam, gdzie pierwszy powtarzany
   odcinek po wejściu. Powtórzenia odcinków w warstwach i powtórzenia całych
   warstw (na przykład wieża przechodzona dwa razy) łączymy w większe bloki.
2. Wnętrze odcinka dzielimy tak samo. Kawałek obecny w różnych rodzajach odcinków
   (na przykład norma) jest osobnym blokiem. Sąsiednie kawałki o tych samych
   miejscach użycia tworzą jeden blok.
3. Wewnątrz bloku szukamy łańcuchów bez rozgałęzień oraz fragmentów, które
   zmieniają kształt i wracają do niego (na przykład zmiana kształtu, norma
   i powrót).

Podpis bloku zależy od operacji, atrybutów, kształtu i typu wag oraz wartości
małych stałych całkowitych (kształty, osie). Nazwy (węzłów, wartości, wag, wejść
i wyjść) i wartości wag, także małych tablic liczb zmiennoprzecinkowych, nie
wchodzą do podpisu. Podział na klasy węzłów liczymy do ustalenia się, więc
kolejność węzłów w pliku nie zmienia podpisu. Wspólne wagi rozpoznajemy po
wielozbiorze nazw tensorów użytych przez blok.
"""

from collections import Counter, defaultdict
import hashlib
import heapq

from onnx import AttributeProto as A, ModelProto, TensorProto as T, helper, numpy_helper


SMALL = 64
MAX_SEQUENCE_RULES = 4096
MAX_LISTED = 2048
WINDOW = 8
MAX_DEPTH = 6
_INTEGER = {T.INT8, T.INT16, T.INT32, T.INT64, T.UINT8, T.UINT16, T.UINT32, T.UINT64, T.BOOL}
_LAYOUT = {"Reshape", "Transpose", "Unsqueeze", "Squeeze", "Flatten"}


def _hash(value):
    return hashlib.sha256(repr(value).encode()).hexdigest()[:16]


def _ranks(keys):
    """Zamień klucze na numery klas według ich posortowanej kolejności (bez zależności od pliku)."""
    order = {key: k for k, key in enumerate(sorted(set(keys.values())))}
    return {i: order[key] for i, key in keys.items()}


def _attribute(a):
    if a.type in (A.TENSOR, A.SPARSE_TENSOR, A.GRAPH, A.TENSORS, A.GRAPHS, A.TYPE_PROTO, A.TYPE_PROTOS):
        return _hash(a.SerializeToString())
    value = helper.get_attribute_value(a)
    if isinstance(value, list):
        value = tuple(value)
    return value


class _Graph:
    def __init__(self, graph):
        self.nodes = list(graph.node)
        self.inits = {t.name: t for t in graph.initializer}
        self.inputs = [v.name for v in graph.input if v.name not in self.inits]
        self.outputs = [v.name for v in graph.output]
        self.output_set = set(self.outputs)
        self.shapes = {}
        for v in [*graph.input, *graph.value_info, *graph.output]:
            if v.type.HasField("tensor_type") and v.type.tensor_type.HasField("shape"):
                self.shapes[v.name] = tuple(d.dim_param if d.dim_param else
                                            (d.dim_value if d.HasField("dim_value") else "?")
                                            for d in v.type.tensor_type.shape.dim)
        self.producer = {}
        self.consumers = defaultdict(list)
        for i, node in enumerate(self.nodes):
            for value in node.output:
                if value:
                    self.producer[value] = i
            for value in node.input:
                if value:
                    self.consumers[value].append(i)
        self.preds = [sorted({self.producer[v] for v in n.input if v in self.producer}) for n in self.nodes]
        self.succs = [sorted({c for v in n.output if v for c in self.consumers[v]}) for n in self.nodes]
        self.order = self._topological()
        self.position = {node: k for k, node in enumerate(self.order)}
        self.local = [self._local(i, exact=True) for i in range(len(self.nodes))]
        self.shape_free = [self._local(i, exact=False) for i in range(len(self.nodes))]
        self._encoded = {}

    def _topological(self):
        missing = [len(p) for p in self.preds]
        ready = [i for i, count in enumerate(missing) if not count]
        heapq.heapify(ready)
        order = []
        while ready:
            i = heapq.heappop(ready)
            order.append(i)
            for s in self.succs[i]:
                missing[s] -= 1
                if not missing[s]:
                    heapq.heappush(ready, s)
        if len(order) != len(self.nodes):
            raise ValueError("Graf ma cykl, więc nie ma raportu bloków.")
        return order

    def small_constant(self, t):
        """Mała stała całkowita, na przykład kształt albo oś. Jej wartość wchodzi do podpisu."""
        count = 1
        for d in t.dims:
            count *= d
        return t.data_type in _INTEGER and count <= SMALL and t.data_location != T.EXTERNAL

    def weight(self, name):
        """Waga: inicjalizator, który nie jest małą stałą całkowitą."""
        t = self.inits.get(name)
        return t is not None and not self.small_constant(t)

    def _tag(self, value, exact):
        if value in self.inits:
            t = self.inits[value]
            meta = ("w", t.data_type, tuple(t.dims)) if exact else ("w", len(t.dims))
            if exact and self.small_constant(t):
                meta += (tuple(numpy_helper.to_array(t).reshape(-1).tolist()),)
            return meta
        if value in self.producer or value in self.inputs:
            # Dla bloku wejście modelu i wartość policzona wcześniej to tak samo dane z zewnątrz.
            return ("v",)
        return ("-",) if not value else ("?",)

    def _local(self, i, exact):
        node = self.nodes[i]
        # Szablon bez kształtów zachowuje wartości atrybutów (na przykład szerokość okna uwagi).
        attributes = tuple(sorted((a.name, _attribute(a)) for a in node.attribute))
        return _hash((node.domain or "", node.op_type, attributes,
                      tuple(self._tag(v, exact) for v in node.input), len(node.output)))

    # Wspólne narzędzia dla zbiorów węzłów.

    def encode(self, nodes, exact=True):
        """Kanoniczny zapis zbioru węzłów i kolejność jego węzłów."""
        key = (frozenset(nodes), exact)
        if key not in self._encoded:
            self._encoded[key] = self._encode(nodes, exact)
        signature, order = self._encoded[key]
        return signature, list(order)

    def _encode(self, nodes, exact):
        inside = set(nodes)
        base = self.local if exact else self.shape_free
        labels = _ranks({i: base[i] for i in nodes})
        classes = len(set(labels.values()))
        ins = {i: [self.producer[v] if self.producer.get(v) in inside else -1 for v in self.nodes[i].input]
               for i in nodes}
        outs = {i: [(c, port) for v in self.nodes[i].output if v for c in self.consumers[v] if c in inside
                    for port, w in enumerate(self.nodes[c].input) if w == v] for i in nodes}
        while True:
            # Powtarzamy, póki podział na klasy się zmienia: przy krótszym liczeniu
            # bliźniacze gałęzie zostają nierozróżnione i o kolejności decyduje plik.
            labels = _ranks({i: (labels[i], tuple(labels[p] if p >= 0 else -1 for p in ins[i]),
                                 tuple(sorted((labels[c], port) for c, port in outs[i])))
                             for i in nodes})
            if len(set(labels.values())) == classes:
                break
            classes = len(set(labels.values()))
        order = self._canonical(nodes, inside, labels)
        rank = {i: k for k, i in enumerate(order)}
        outside = {}
        parts = []
        for i in order:
            node = self.nodes[i]
            refs = []
            for v in node.input:
                p = self.producer.get(v)
                if p in inside:
                    refs.append(("n", rank[p], list(self.nodes[p].output).index(v)))
                elif v in self.producer or v in self.inputs:
                    refs.append(("x", outside.setdefault(v, len(outside))))
                else:
                    refs.append(("t",))
            uses = tuple(("out",) if v in self.output_set else
                         ("used", any(c not in inside for c in self.consumers[v]))
                         for v in node.output)
            parts.append((base[i], tuple(refs), uses))
        return _hash(tuple(parts)), order

    def _canonical(self, nodes, inside, labels):
        """Kolejność węzłów bloku: porządek przepływu danych, remisy rozstrzyga etykieta
        i numery już ustawionych poprzedników, a nie miejsce węzła w pliku."""
        missing = {i: len({p for p in self.preds[i] if p in inside}) for i in nodes}
        rank = {}
        ready = [i for i in nodes if not missing[i]]
        def key(i):
            refs = tuple((rank[self.producer[v]], list(self.nodes[self.producer[v]].output).index(v))
                         if self.producer.get(v) in inside else (-1, 0) for v in self.nodes[i].input)
            return (labels[i], refs)
        order = []
        while ready:
            ready.sort(key=lambda i: (key(i), self.position[i]))
            i = ready.pop(0)
            rank[i] = len(order)
            order.append(i)
            for s in self.succs[i]:
                if s in missing:
                    missing[s] -= 1
                    if not missing[s]:
                        ready.append(s)
        return order

    def weights(self, order):
        """Wagi bloku jako wielozbiór nazw: nie zależy od kolejności remisujących węzłów."""
        return tuple(sorted(v for i in order for v in self.nodes[i].input if self.weight(v)))

    def ancestors(self, start, allowed=None):
        seen = set()
        stack = [start]
        while stack:
            i = stack.pop()
            if i in seen or (allowed is not None and i not in allowed):
                continue
            seen.add(i)
            stack.extend(self.preds[i])
        return seen

    def descendants(self, starts):
        seen = set()
        stack = list(starts)
        while stack:
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            stack.extend(self.succs[i])
        return seen

    def dominator_chain(self, members, sink, entry=()):
        """Węzły, przez które przechodzi każda droga do sink w podgrafie members.

        Wartości z entry (na przykład wejście modelu) to wspólny początek wszystkich dróg.
        """
        idom = {}
        def pos(i):
            return -1 if i == -1 else self.position[i]
        def meet(a, b):
            while a != b:
                while pos(a) > pos(b):
                    a = idom[a]
                while pos(b) > pos(a):
                    b = idom[b]
            return a
        for i in sorted(members, key=self.position.__getitem__):
            ps = [p for p in self.preds[i] if p in members]
            if ps and any(v in entry for v in self.nodes[i].input):
                ps.append(-1)
            if not ps:
                idom[i] = -1
                continue
            d = ps[0]
            for p in ps[1:]:
                d = meet(d, p)
            idom[i] = d
        chain = []
        i = sink
        while i != -1:
            chain.append(i)
            i = idom[i]
        chain.reverse()
        return chain, idom

    def split(self, members, chain, idom):
        """Podział members na odcinki zakończone kolejnymi węzłami łańcucha."""
        index = {c: k for k, c in enumerate(chain)}
        memo = {}
        def deepest(i):
            path = []
            while i != -1 and i not in index and i not in memo:
                path.append(i)
                i = idom[i]
            found = index[i] if i in index else memo.get(i, -1)
            for j in path:
                memo[j] = found
            return found
        part = {}
        for i in members:
            part[i] = index[i] if i in index else deepest(idom[i]) + 1
        return part

    def attach(self, part, members):
        """Przypisz pozostałe węzły do jedynego sąsiedniego odcinka."""
        left = sorted(set(members) - set(part), key=self.position.__getitem__)
        changed = True
        while left and changed:
            changed = False
            rest = []
            for i in left:
                near = {part[j] for j in [*self.preds[i], *self.succs[i]] if j in part}
                if len(near) == 1:
                    part[i] = near.pop()
                    changed = True
                else:
                    rest.append(i)
            left = rest
        return left


def _components(g, inside):
    """Słabo spójne składowe zbioru węzłów (krawędzie tylko wewnątrz zbioru)."""
    left, out = set(inside), []
    for start in sorted(inside, key=g.position.__getitem__):
        if start not in left:
            continue
        left.discard(start)
        stack, comp = [start], [start]
        while stack:
            i = stack.pop()
            for j in (*g.preds[i], *g.succs[i]):
                if j in left:
                    left.discard(j)
                    stack.append(j)
                    comp.append(j)
        out.append(comp)
    return out


def _decompose(g, kinds, inside, depth):
    """Dziel zbiór na kolejne części (punkty cięcia), a bez nich na równoległe gałęzie."""
    if len(inside) < 3 or depth >= MAX_DEPTH:
        return
    sinks = [i for i in inside if not any(s in inside for s in g.succs[i])]
    parts = []
    if len(sinks) == 1:
        chain, idom = g.dominator_chain(inside, sinks[0])
        part = g.split(inside, chain, idom)
        groups = defaultdict(list)
        for i, k in part.items():
            groups[k].append(i)
        parts = [groups[k] for k in sorted(groups)]
        if len(parts) == 1:
            parts = _components(g, inside - {sinks[0]})
    else:
        parts = _components(g, inside)
    if len(parts) < 2:
        return
    for nodes in parts:
        if len(nodes) > 1:
            kinds.add(nodes, "części", "podział kawałka")
            _decompose(g, kinds, set(nodes), depth + 1)


def _repair(sequences, frequency):
    """Re-Pair: łącz najczęstsze sąsiednie pary symboli, póki para powtarza się."""
    rules = {}
    sequences = [list(s) for s in sequences]
    while len(rules) < MAX_SEQUENCE_RULES:
        counts = Counter()
        first = {}
        for k, seq in enumerate(sequences):
            j = 0
            last = None
            while j + 1 < len(seq):
                pair = (seq[j], seq[j + 1])
                if pair == last and seq[j] == seq[j + 1]:
                    last = None
                    j += 1
                    continue
                counts[pair] += 1
                first.setdefault(pair, (k, j))
                last = pair
                j += 1
        if not counts:
            break
        pair = max(counts, key=lambda p: (counts[p], frequency.get(p[1], 0), tuple(-x for x in first[p])))
        if counts[pair] < 2:
            break
        symbol = ("R", len(rules))
        rules[symbol] = pair
        frequency[symbol] = counts[pair]
        for seq in sequences:
            out = []
            j = 0
            while j < len(seq):
                if j + 1 < len(seq) and (seq[j], seq[j + 1]) == pair:
                    out.append(symbol)
                    j += 2
                else:
                    out.append(seq[j])
                    j += 1
            seq[:] = out
    return rules, sequences


def _rule_spans(sequences, frequency):
    """Wystąpienia reguł Re-Pair jako (początek, koniec) w każdej sekwencji."""
    rules, compressed = _repair(sequences, dict(frequency))
    found = defaultdict(lambda: ([], []))
    def walk(symbol, start, k):
        if symbol in rules:
            left, right = rules[symbol]
            width = len(_expand(left, rules))
            stop = start + width + len(_expand(right, rules))
            found[symbol][0].append((start, stop))
            found[symbol][1].append(k)
            walk(left, start, k)
            walk(right, start + width, k)
    for k, seq in enumerate(compressed):
        position = 0
        for symbol in seq:
            walk(symbol, position, k)
            position += len(_expand(symbol, rules))
    return list(found.values())


def _expand(symbol, rules):
    out = []
    stack = [symbol]
    while stack:
        s = stack.pop()
        if s in rules:
            stack.extend(reversed(rules[s]))
        else:
            out.append(s)
    return out


class _Kinds:
    """Rodzaje bloków z wystąpieniami."""

    def __init__(self, graph):
        self.graph = graph
        self.kinds = {}

    def add(self, nodes, level, source):
        nodes = sorted(set(nodes), key=self.graph.position.__getitem__)
        if not nodes:
            return None
        signature, order = self.graph.encode(nodes)
        kind = self.kinds.setdefault(signature, {"level": level, "occurrences": {}, "source": source})
        key = tuple(sorted(nodes))
        if key not in kind["occurrences"]:
            kind["occurrences"][key] = order
        if _LEVELS.index(level) < _LEVELS.index(kind["level"]):
            kind["level"] = level
        return signature


_LEVELS = ("warstwy", "części", "fragmenty", "operatory")


# Połączone operatory rozbijane przed drugim pomiarem: wynik 3 to suma (droga resztkowa),
# wynik 0 to norma. Zasada zapisana przed pomiarem na grafach sprawdzających.
_FUSED = {
    ("com.microsoft", "SkipSimplifiedLayerNormalization"): ("", "SimplifiedLayerNormalization", 2, 3),
    ("com.microsoft", "SkipLayerNormalization"): ("", "LayerNormalization", 3, 4),
}


# Wartości domyślne atrybutów normy według ONNX i ONNX Runtime; przy rozbiciu uzupełniamy je
# we wszystkich normach, żeby norma z rozbicia i zwykła norma miały ten sam zapis.
_NORM_DEFAULTS = {"axis": -1, "epsilon": 1e-5, "stash_type": 1}


def _with_defaults(node):
    if (node.domain or "") != "" or node.op_type not in ("SimplifiedLayerNormalization", "LayerNormalization"):
        return node
    have = {a.name for a in node.attribute}
    missing = [helper.make_attribute(k, v) for k, v in _NORM_DEFAULTS.items() if k not in have]
    if not missing:
        return node
    copy = helper.make_node(node.op_type, node.input, node.output, name=node.name, domain=node.domain)
    copy.attribute.extend(sorted([*node.attribute, *missing], key=lambda a: a.name))
    return copy


def unfuse(model):
    """Graf z rozbitymi operatorami Skip…Norm i lista (numer węzła w oryginale, rola)."""
    graph = model.graph
    used = {v for n in graph.node for v in n.input} | {v.name for v in graph.output}
    nodes, origin = [], []
    for k, node in enumerate(graph.node):
        rule = _FUSED.get((node.domain or "", node.op_type))
        extra = [v for v in list(node.output)[1:3] if v and v in used]
        if rule is None or extra or len(node.input) < 3:
            nodes.append(_with_defaults(node))
            origin.append([k, "bez zmian"])
            continue
        domain, op, norm_inputs, bias_at = rule
        total = node.output[3] if len(node.output) > 3 and node.output[3] else f"{node.name}/suma"
        bias = node.input[bias_at] if len(node.input) > bias_at else ""
        first = f"{node.name}/suma bez biasu" if bias else total
        nodes.append(helper.make_node("Add", [node.input[0], node.input[1]], [first], name=f"{node.name}/Add"))
        origin.append([k, "dodawanie resztkowe"])
        if bias:
            nodes.append(helper.make_node("Add", [first, bias], [total], name=f"{node.name}/Add bias"))
            origin.append([k, "dodawanie biasu"])
        norm = helper.make_node(op, [total, *node.input[2:2 + norm_inputs - 1]], [node.output[0]],
                                name=f"{node.name}/Norm", domain=domain)
        norm.attribute.extend(node.attribute)
        nodes.append(_with_defaults(norm))
        origin.append([k, "norma"])
    copy = ModelProto()
    copy.CopyFrom(model)
    del copy.graph.node[:]
    copy.graph.node.extend(nodes)
    return copy, origin


def find_blocks(model, unfused=False):
    """Raport powtarzanych bloków i wspólnych wag dla grafu multi.

    Z unfused=True raport dotyczy grafu po rozbiciu operatorów Skip…Norm; numery węzłów
    odnoszą się wtedy do rozbitego grafu, a pole origin podaje węzeł oryginału i rolę.
    """
    origin = None
    if unfused:
        model, origin = unfuse(model)
    g = _Graph(model.graph)
    report = {"version": 1, "diagnostic_only": True, "nodes": len(g.nodes)}
    if origin is not None:
        report["origin"] = origin
        report["split_nodes"] = len({k for k, role in origin if role != "bez zmian"})
        if not report["split_nodes"]:
            report["reason"] = "Graf nie ma operatorów do rozbicia."
            return report
    if not g.nodes:
        report["reason"] = "Graf nie ma węzłów."
        return report
    produced = [o for o in g.outputs if o in g.producer]
    if not produced:
        report["reason"] = "Żaden wynik grafu nie pochodzi z węzła."
        return report
    ancestors = {o: g.ancestors(g.producer[o]) for o in produced}
    main_output = max(produced, key=lambda o: (len(ancestors[o]), -g.outputs.index(o)))
    above = ancestors[main_output]
    sink = g.producer[main_output]
    down = {}
    for i in reversed(g.order):
        if i not in above:
            continue
        nexts = [down[s] for s in g.succs[i] if s in down]
        down[i] = 1 + max(nexts) if nexts else (1 if i == sink else None)
        if down[i] is None:
            del down[i]
    scores = {}
    for name in g.inputs:
        reach = [down[c] for c in g.consumers[name] if c in down]
        if reach:
            scores[name] = max(reach)
    if not scores:
        report["reason"] = "Żadne wejście grafu nie prowadzi do głównego wyniku."
        return report
    main_input = max(scores, key=lambda n: (scores[n], -g.inputs.index(n)))
    core = g.descendants(g.consumers[main_input]) & above
    chain, idom = g.dominator_chain(core, sink, {main_input})
    segment = g.split(core, chain, idom)
    loose = g.attach(segment, range(len(g.nodes)))
    report.update(main_input=main_input, main_output=main_output, trunk_cuts=len(chain),
                  shared_prelude_nodes=len(loose))

    kinds = _Kinds(g)
    members = defaultdict(list)
    for i, k in segment.items():
        members[k].append(i)
    segments = [members[k] for k in range(len(chain))]
    seg_kind = [kinds.add(nodes, "części", "odcinek pnia") for nodes in segments]

    # Poziom 1: warstwy i większe bloki jako powtórzenia odcinków pnia.
    frequency = Counter(seg_kind)
    layers = [list(range(len(segments)))]
    repeated = [k for k, s in enumerate(seg_kind) if frequency[s] > 1]
    if repeated:
        start = seg_kind[repeated[0]]
        before = {seg_kind[k - 1] for k in range(1, len(seg_kind)) if seg_kind[k] == start}
        layers, current = [], []
        for k, s in enumerate(seg_kind):
            current.append(k)
            if s in before:
                layers.append(current)
                current = []
        if current:
            layers.append(current)
    for spans, sources in _rule_spans([[seg_kind[k] for k in layer] for layer in layers], frequency):
        for layer, (begin, stop) in zip(sources, spans):
            nodes = [i for k in layers[layer][begin:stop] for i in segments[k]]
            kinds.add(nodes, "warstwy", f"{stop - begin} odcinków pnia")
    layer_kind = []
    for layer in layers:
        nodes = [i for k in layer for i in segments[k]]
        layer_kind.append(kinds.add(nodes, "warstwy", "warstwa"))
    for spans, sources in _rule_spans([layer_kind], Counter(layer_kind)):
        for _, (begin, stop) in zip(sources, spans):
            nodes = [i for layer in layers[begin:stop] for k in layer for i in segments[k]]
            kinds.add(nodes, "warstwy", f"{stop - begin} warstw")

    # Poziom 2: kawałki wnętrza odcinków.
    pieces_by_segment = []
    piece_contexts = defaultdict(set)
    for k, nodes in enumerate(segments):
        end = chain[k]
        inside = set(nodes)
        inner = [g.producer[v] for v in g.nodes[end].input if g.producer.get(v) in inside]
        if len(set(inner)) != 1 or len(nodes) < 3:
            pieces_by_segment.append([nodes])
            continue
        top = inner[0]
        branch = g.ancestors(top, inside)
        entry = set(g.nodes[chain[k - 1]].output) if k else {main_input}
        sub_chain, sub_idom = g.dominator_chain(branch, top, entry)
        part = g.split(branch, sub_chain, sub_idom)
        part[end] = len(sub_chain)
        rest = g.attach(part, inside)
        for i in rest:
            part[i] = len(sub_chain)
        groups = defaultdict(list)
        for i, p in part.items():
            groups[p].append(i)
        pieces = [groups[p] for p in sorted(groups)]
        pieces_by_segment.append(pieces)
        for piece in pieces:
            signature, _ = g.encode(sorted(piece, key=g.position.__getitem__))
            piece_contexts[signature].add(seg_kind[k])
    units = []
    for k, pieces in enumerate(pieces_by_segment):
        if len(pieces) == 1:
            continue
        run, last = [], None
        for piece in pieces:
            signature, _ = g.encode(sorted(piece, key=g.position.__getitem__))
            contexts = piece_contexts[signature]
            key = frozenset(contexts) if len(contexts) > 1 else "własny"
            if run and key != last:
                units.append(run)
                run = []
            run = run + piece
            last = key
        if run:
            units.append(run)
    known = set()
    for unit in units:
        signature = kinds.add(unit, "części", "wnętrze odcinka")
        if len(unit) > 1:
            known.add(signature)
    # Ten sam blok poza warstwami: kilka kolejnych odcinków pnia, na przykład końcowa norma.
    for k in range(len(segments)):
        for width in range(2, WINDOW + 1):
            if k + width > len(segments):
                break
            nodes = [i for part in segments[k:k + width] for i in part]
            if g.encode(sorted(nodes, key=g.position.__getitem__))[0] in known:
                kinds.add(nodes, "części", "wnętrze odcinka")

    # Poziom 2b: każdy kawałek dzielony dalej na kolejne części albo równoległe gałęzie.
    for pieces in pieces_by_segment:
        for piece in pieces:
            _decompose(g, kinds, set(piece), 0)

    # Poziom 3: łańcuchy bez rozgałęzień i fragmenty wracające do kształtu.
    for unit in units:
        inside = set(unit)
        if len(inside) < 3:
            continue
        def single_pred(i):
            ps = [p for p in g.preds[i] if p in inside]
            return ps[0] if len(ps) == 1 and [s for s in g.succs[ps[0]] if s in inside] == [i] else None
        starts = [i for i in sorted(inside, key=g.position.__getitem__) if single_pred(i) is None]
        for start in starts:
            path = [start]
            while True:
                nexts = [s for s in g.succs[path[-1]] if s in inside and single_pred(s) == path[-1]]
                if len(nexts) != 1:
                    break
                path.append(nexts[0])
            if 1 < len(path) < len(inside):
                kinds.add(path, "fragmenty", "łańcuch")
            for a in range(len(path)):
                first = g.nodes[path[a]]
                if first.op_type not in _LAYOUT or not first.input or first.input[0] not in g.shapes:
                    continue
                for b in range(a + 2, len(path)):
                    last = g.nodes[path[b]]
                    if last.op_type in _LAYOUT and last.output[0] in g.shapes \
                            and g.shapes[last.output[0]] == g.shapes[first.input[0]]:
                        kinds.add(path[a:b + 1], "fragmenty", "powrót do kształtu")
                        break
    for i in range(len(g.nodes)):
        kinds.add([i], "operatory", "jeden operator")

    # Opis rodzajów.
    templates = defaultdict(list)
    listed = []
    for signature, kind in kinds.kinds.items():
        occurrences = list(kind["occurrences"].items())
        if len(occurrences) < 2:
            continue
        occurrences.sort(key=lambda item: g.position[min(item[0], key=g.position.__getitem__)])
        orders = [order for _, order in occurrences]
        weight_sets = Counter(g.weights(order) for order in orders)
        template, _ = g.encode(orders[0], exact=False)
        operators = Counter(g.nodes[i].op_type for i in orders[0])
        listed.append({
            "signature": signature,
            "level": kind["level"],
            "source": kind["source"],
            "nodes_per_occurrence": len(orders[0]),
            "occurrences": len(orders),
            "operators": dict(sorted(operators.items())),
            "first_node": g.nodes[orders[0][0]].name,
            "weights_per_occurrence": len(g.weights(orders[0])),
            "weight_sets": len(weight_sets),
            "calls_per_weight_set": sorted(set(weight_sets.values())),
            "node_indices": [sorted(nodes) for nodes, _ in occurrences],
            "template": template,
        })
        templates[template].append(signature)
    listed.sort(key=lambda k: (_LEVELS.index(k["level"]), -k["nodes_per_occurrence"] * k["occurrences"],
                               k["signature"]))
    tied = Counter()
    for node in g.nodes:
        for v in node.input:
            if g.weight(v):
                tied[v] += 1
    report.update(
        segments=len(segments),
        kinds=listed[:MAX_LISTED],
        kinds_omitted=max(0, len(listed) - MAX_LISTED),
        similar_templates=[sorted(group) for group in templates.values() if len(group) > 1],
        shared_weights=[{"signature": k["signature"], "occurrences": k["occurrences"],
                         "weight_sets": k["weight_sets"], "calls_per_weight_set": k["calls_per_weight_set"]}
                        for k in listed if k["weights_per_occurrence"]
                        and k["weight_sets"] < k["occurrences"] and k["level"] != "operatory"],
        reused_tensors=[{"tensor": name, "uses": count} for name, count in sorted(tied.items()) if count > 1],
    )
    return report


def summary(report):
    """Jedno zdanie do terminala."""
    if "kinds" not in report:
        return "Bloki: " + report.get("reason", "brak")
    levels = Counter(k["level"] for k in report["kinds"])
    loops = report["shared_weights"]
    text = (f"Bloki: {levels['warstwy']} większych, {levels['części']} części, "
            f"{levels['fragmenty']} fragmentów, {levels['operatory']} powtarzanych operatorów")
    big = [k for k in report["kinds"] if k["level"] == "warstwy"]
    if big:
        top = max(big, key=lambda k: (k["occurrences"] * k["nodes_per_occurrence"], -k["nodes_per_occurrence"]))
        text += (f"; najwięcej pokrywa blok {top['nodes_per_occurrence']} węzłów "
                 f"powtórzony {top['occurrences']} razy")
    if loops:
        text += f"; wspólne wagi w {len(loops)} rodzajach bloków"
    return text + "."
