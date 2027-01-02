"""Testy ocena3.py, zbiorczo3.py i przed_r3.py na grafach syntetycznych (onnx.helper).

Plan wersja 4: testy oznaczone „v4” sprawdzają zmiany po wersji 2 (klucz z inicjalizatorami
i odświeżaniem, reguła tensorów, stos = (przedrostek, słowo), moduł zakończony ukośnikiem,
udział nazw na oryginale, próg 10% tylko dla modułów, odzysk z similar_templates, kalibracja
B/T/k na ułamkach, decyzja z warunkiem względnym k).
Plan wersja 5: testy oznaczone „v5” (każdy pada na kodzie wersji 4): suma kolejnych warstw NIE
jest trafieniem; prawda precyzji obejmuje egzemplarze grup odrzuconych bez pary (moduł z jednym
egzemplarzem, warstwa bez pary); warstwa bez modułów zostaje w prawdzie; odzysk z nazw sprawdza
istnienie zestawu (z limitem); skrót prawdy obejmuje miarę główną i liczbę węzłów do rozbicia;
cykl = ValueError (graf błędny, nie przerwanie); kalibracja wypisuje grafy nie do oceny.

Uruchomienie: python -I -X utf8 test_ocena3.py
"""
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from fractions import Fraction

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


o3 = _load("ocena3", os.path.join(HERE, "ocena3.py"))
z3 = _load("zbiorczo3", os.path.join(HERE, "zbiorczo3.py"))
p3 = _load("przed_r3", os.path.join(HERE, "przed_r3.py"))
O2_PATH = os.path.join(HERE, "..", "etap1a", "ocena2.py")


# ---------------------------------------------------------------- budowa grafów

class G:
    """Prosty budowniczy grafu: łańcuchy węzłów z nazwami ścieżek."""

    def __init__(self):
        self.nodes, self.n = [], 0
        self.inits = []

    def v(self):
        self.n += 1
        return f"v{self.n}"

    def node(self, op, inputs, name, domain="", outputs=None, **attrs):
        out = outputs or [self.v()]
        self.nodes.append(helper.make_node(op, inputs, out, name=name, domain=domain, **attrs))
        return out[0]

    def chain(self, x, path, ops):
        for j, op in enumerate(ops):
            x = self.node(op, [x], f"{path}/{op}_{j}")
        return x

    def model(self, out):
        g = helper.make_graph(self.nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, None)],
                              [helper.make_tensor_value_info(out, TensorProto.FLOAT, None)], self.inits)
        return helper.make_model(g, opset_imports=[helper.make_opsetid("", 17),
                                                   helper.make_opsetid("com.microsoft", 1)])


def layered(mlp_ops, attn_ops=("MatMul", "Softmax", "MatMul"), prefix="/model", word="layers", extra_unnamed=0,
            add_path=None):
    """Warstwy: attn (łańcuch) -> Add (resztkowe) -> mlp (łańcuch) -> Add.
    add_path=None: Add wprost pod warstwą (tylko warstwa); inaczej w module `add_path`."""
    g = G()
    x = "x"
    for L, mops in enumerate(mlp_ops):
        base = f"{prefix}/{word}.{L}"
        adds = base if add_path is None else f"{base}/{add_path}"
        a = g.chain(x, f"{base}/attn", attn_ops)
        x = g.node("Add", [x, a], f"{adds}/Add")
        m = g.chain(x, f"{base}/mlp", mops)
        x = g.node("Add", [x, m], f"{adds}/Add_1")
    for j in range(extra_unnamed):
        x = g.node("Identity", [x], f"/head/Identity_{j}")
    return g.model(x)


def kind(sig, occ):
    return {"signature": sig, "nodes_per_occurrence": len(occ[0]), "occurrences": len(occ), "node_indices": occ}


def instances_of(model, ref, unfused=False):
    return o3.references(model, unfused)[0][ref]


def named_share_model(layers=3):
    """Skip…Norm bez nazwy warstwy (z biasem) po 4 nazwanych węzłach attn, potem 4 nazwane mlp:
    oryginał 8/9 nazwanych, po rozbiciu 10/11 (dodawania dziedziczą warstwę producenta)."""
    g = G()
    g.inits += [numpy_helper.from_array(np.ones([4], np.float32), "gamma"),
                numpy_helper.from_array(np.zeros([4], np.float32), "beta")]
    x = skip = "x"
    for L in range(layers):
        base = f"/model/layers.{L}"
        a = g.chain(x, f"{base}/attn", ["MatMul", "Softmax", "MatMul", "Relu"])
        outs = [g.v(), g.v(), g.v(), g.v()]
        g.node("SkipSimplifiedLayerNormalization", [a, skip, "gamma", "beta"], f"/norm_{L}/SkipNorm",
               domain="com.microsoft", outputs=outs)
        x, skip = outs[0], outs[3]
        x = g.chain(x, f"{base}/mlp", ["MatMul", "Relu", "MatMul", "Relu"])
    return g.model(x)


# ---------------------------------------------------------------- 4.5 wzorzec warstw

class TestRegex(unittest.TestCase):
    def test_variants(self):
        cases = {
            "/model/layers.3/mlp/MatMul": ("/model", "layers", 3, "mlp"),
            "/transformer/h.0/attn/X": ("/transformer", "h", 0, "attn"),
            "blocks.2/ffn/A": ("", "blocks", 2, "ffn"),
            "/a/block.7/m/A": ("/a", "block", 7, "m"),
            "/a/layer.1/m/A": ("/a", "layer", 1, "m"),
        }
        for name, want in cases.items():
            f = o3.layer_of(name)
            self.assertIsNotNone(f, name)
            self.assertEqual(f[:4], want, name)

    def test_whole_component_only(self):
        for name in ("/a/xh.0/m/A", "/a/h.0x/m/A", "/a/sublayers.1/m/A", "/a/layers.1", "/a/hh.2/m/A",
                     "/a/layers_1/m/A"):
            self.assertIsNone(o3.layer_of(name), name)

    def test_outermost_wins(self):
        self.assertEqual(o3.layer_of("/m/h.1/layers.2/mlp/A")[:4], ("/m", "h", 1, "layers.2"))
        self.assertEqual(o3.layer_of("/enc/block.0/sub/layer.5/x/A")[:4], ("/enc", "block", 0, "sub"))

    def test_v4_direct_node_has_no_module(self):
        self.assertEqual(o3.layer_of("/t/h.0/Add")[:4], ("/t", "h", 0, None))
        self.assertEqual(o3.layer_of("/t/h.0/attn/Add")[:4], ("/t", "h", 0, "attn"))

    def test_v4_mixed_patterns_separate_stacks(self):
        g = G()
        x = g.chain("x", "/m/layers.0/mlp", ["MatMul", "Relu"])
        x = g.chain(x, "/m/layers.1/mlp", ["MatMul", "Relu"])
        x = g.chain(x, "/m/h.0/mlp", ["MatMul", "Relu"])
        x = g.chain(x, "/m/h.1/mlp", ["MatMul", "Relu"])
        model = g.model(x)
        refs = o3.references(model)[0]
        self.assertNotIn("mlp", refs)                       # nie sklejone w jeden stos
        self.assertEqual(refs["/m/layers.*:mlp"], [[0, 1], [2, 3]])
        self.assertEqual(refs["/m/h.*:mlp"], [[4, 5], [6, 7]])
        layers = o3.prawda(model)["layers"]
        self.assertEqual(sorted(layers), [("/m", "h", 0), ("/m", "h", 1), ("/m", "layers", 0), ("/m", "layers", 1)])
        # layers.1 + h.0 nie są kolejnymi warstwami jednego stosu: brak trafienia przez sumę warstw
        report = {"nodes": 8, "kinds": [kind("a", [[2, 3, 4, 5], [0, 1, 6, 7]])]}
        self.assertEqual(o3.score(model, report)["precyzja_raportu"], 0.0)

    def test_v4_one_prefix_one_word_label_like_ocena2(self):
        g = G()
        x = g.chain("x", "/enc/layers.0/mlp", ["MatMul", "Relu"])
        x = g.chain(x, "/enc/layers.1/mlp", ["MatMul", "Relu"])
        x = g.chain(x, "/dec/layers.0/mlp", ["MatMul", "Relu"])
        x = g.chain(x, "/dec/layers.1/mlp", ["MatMul", "Relu"])
        refs = o3.references(g.model(x))[0]
        self.assertIn("/enc:mlp", refs)
        self.assertIn("/dec:mlp", refs)

    def test_prefixes_make_stacks(self):
        g = G()
        x = g.chain("x", "/enc/layers.0/mlp", ["MatMul", "Relu"])
        x = g.chain(x, "/enc/layers.1/mlp", ["MatMul", "Relu"])
        x = g.chain(x, "/dec/h.0/mlp", ["MatMul", "Relu"])
        x = g.chain(x, "/dec/h.1/mlp", ["MatMul", "Relu"])
        refs = o3.references(g.model(x))[0]
        self.assertIn("/enc:mlp", refs)
        self.assertIn("/dec:mlp", refs)

    def test_identical_to_ocena2_for_layers(self):
        if not os.path.exists(O2_PATH):
            self.skipTest("brak etap1a/ocena2.py")
        o2 = _load("ocena2", O2_PATH)
        for model in (layered([("MatMul", "Relu", "MatMul")] * 3, add_path="res"), skip_model(3)):
            for unf in (False, True):
                self.assertEqual(json.dumps(o2.references(model, unf), ensure_ascii=False),
                                 json.dumps(o3.references(model, unf), ensure_ascii=False))

    def test_v4_direct_nodes_only_in_layer(self):
        model = layered([("MatMul", "Relu", "MatMul")] * 3)      # …/layers.N/Add i …/Add_1 wprost pod warstwą
        refs = o3.references(model)[0]
        self.assertNotIn("Add", refs)
        self.assertNotIn("Add_1", refs)
        self.assertEqual(refs["warstwa: attn+mlp"], [list(range(8 * L, 8 * L + 8)) for L in range(3)])
        if os.path.exists(O2_PATH):
            o2 = _load("ocena2", O2_PATH)
            r2 = o2.references(model)[0]
            self.assertIn("Add", r2)                            # w ocena2 moduł z jednego operatora
            self.assertEqual(r2["warstwa: Add+Add_1+attn+mlp"], refs["warstwa: attn+mlp"])

    def test_v4_named_share_on_original_graph(self):
        model = named_share_model()
        t = o3.prawda(model, unfused=True)
        self.assertLess(t["named"], 0.9)                       # oryginał 8/9
        self.assertGreaterEqual(t["named_measured"], 0.9)      # po rozbiciu 10/11
        self.assertGreaterEqual(o3.references(model, True)[1], 0.9)
        self.assertFalse(t["do_oceny"])
        self.assertTrue(any("nazwane" in r for r in t["reasons"]))


# ---------------------------------------------------------------- 4.1 klucz budowy

def if_node(name, prefix):
    def branch(tag):
        n1 = helper.make_node("Neg", ["outer"], [f"{prefix}{tag}a"], name=f"{prefix}{tag}n1")
        n2 = helper.make_node("Relu", [f"{prefix}{tag}a"], [f"{prefix}{tag}b"], name=f"{prefix}{tag}n2")
        return helper.make_graph([n1, n2], f"{prefix}{tag}", [],
                                 [helper.make_tensor_value_info(f"{prefix}{tag}b", TensorProto.FLOAT, None)])
    return helper.make_node("If", ["c"], [f"{prefix}out"], name=name,
                            then_branch=branch("t"), else_branch=branch("e"))


class TestKey(unittest.TestCase):
    def key(self, n):
        return o3.node_key(n.domain, n.op_type, n.attribute)

    def test_subgraph_names_ignored(self):
        a, b = if_node("/l.0/If", "p_"), if_node("/l.1/If", "q_")
        self.assertEqual(self.key(a), self.key(b))

    def test_subgraph_ops_matter(self):
        a = if_node("/l.0/If", "p_")
        b = if_node("/l.1/If", "q_")
        b.attribute[0].g.node[1].op_type = "Sigmoid"
        self.assertNotEqual(self.key(a), self.key(b))

    def const(self, arr):
        return helper.make_node("Constant", [], ["c"], value=numpy_helper.from_array(np.array(arr)))

    def test_tensor_small_int_values(self):
        k = lambda arr: self.key(self.const(arr))
        self.assertNotEqual(k(np.array([3], np.int64)), k(np.array([5], np.int64)))
        self.assertEqual(k(np.array([3], np.int64)), k(np.array([3], np.int64)))
        self.assertEqual(k(np.array([64, -64], np.int64)), k(np.array([64, -64], np.int64)))
        self.assertNotEqual(k(np.array([64, -64], np.int64)), k(np.array([63, -64], np.int64)))

    def test_tensor_large_and_float_values_ignored(self):
        k = lambda arr: self.key(self.const(arr))
        self.assertEqual(k(np.array([100], np.int64)), k(np.array([200], np.int64)))
        self.assertEqual(k(np.array([3, 65], np.int64)), k(np.array([4, 70], np.int64)))  # jedna duża -> bez wartości
        self.assertEqual(k(np.array([[1, 65]], np.int64)), k(np.array([[2, 65]], np.int64)))  # przykład z planu
        self.assertEqual(k(np.array([1.5], np.float32)), k(np.array([2.5], np.float32)))  # nie całkowite
        self.assertNotEqual(k(np.array([3], np.int64)), k(np.array([3], np.int32)))      # typ
        self.assertNotEqual(k(np.array([1.0], np.float32)), k(np.array([1.0, 1.0], np.float32)))  # wymiary

    def test_v4_tensor_rule_integer_values_and_count(self):
        k = lambda arr: self.key(self.const(arr))
        # wartości całkowite także w float: liczą się (np. wykładnik 2.0 vs 3.0)
        self.assertNotEqual(k(np.array([2.0], np.float32)), k(np.array([3.0], np.float32)))
        self.assertEqual(o3._tensor_values(numpy_helper.from_array(np.array([2.0, -64.0], np.float32))), (2, -64))
        self.assertIsNone(o3._tensor_values(numpy_helper.from_array(np.array([np.inf], np.float32))))
        self.assertEqual(o3._tensor_values(numpy_helper.from_array(np.array([True, False]))), (1, 0))
        # najwyżej 64 elementy
        a64, b64 = np.zeros(64, np.int64), np.zeros(64, np.int64)
        b64[5] = 1
        self.assertNotEqual(k(a64), k(b64))
        a65, b65 = np.zeros(65, np.int64), np.zeros(65, np.int64)
        b65[5] = 1
        self.assertEqual(k(a65), k(b65))

    def test_other_attributes_by_value(self):
        a = helper.make_node("Softmax", ["x"], ["y"], axis=1)
        b = helper.make_node("Softmax", ["x"], ["y"], axis=2)
        self.assertNotEqual(self.key(a), self.key(b))

    def test_v4_graph_attribute_role_from_name(self):
        a = if_node("/l.0/If", "p_")
        b = if_node("/l.1/If", "q_")
        b.attribute[0].g.node[1].op_type = "Sigmoid"          # then: Neg->Sigmoid, else: Neg->Relu
        c = if_node("/l.2/If", "r_")
        c.attribute[1].g.node[1].op_type = "Sigmoid"          # then: Neg->Relu, else: Neg->Sigmoid
        self.assertNotEqual(self.key(b), self.key(c))          # then_branch != else_branch

    def test_v4_subgraph_key_is_refined(self):
        def branch(ops, tag):
            nodes, x = [], "outer"
            for j, op in enumerate(ops):
                nodes.append(helper.make_node(op, [x], [f"{tag}{j}"], name=f"{tag}n{j}"))
                x = f"{tag}{j}"
            return helper.make_graph(nodes, tag, [], [helper.make_tensor_value_info(x, TensorProto.FLOAT, None)])
        a = helper.make_node("If", ["c"], ["o"], then_branch=branch(["Relu", "Neg"], "a"),
                             else_branch=branch(["Relu", "Neg"], "b"))
        b = helper.make_node("If", ["c"], ["o"], then_branch=branch(["Neg", "Relu"], "c"),
                             else_branch=branch(["Relu", "Neg"], "d"))
        self.assertNotEqual(self.key(a), self.key(b))          # sam wielozbiór typów by ich nie odróżnił

    def test_v4_graphs_attribute_keeps_order(self):
        def g1(tag, op):
            return helper.make_graph([helper.make_node(op, ["outer"], [tag], name=tag)], tag, [],
                                     [helper.make_tensor_value_info(tag, TensorProto.FLOAT, None)])
        def node(gs):
            n = helper.make_node("Custom", ["x"], ["y"], domain="test")
            n.attribute.append(helper.make_attribute("gs", gs))
            return n
        self.assertEqual(node([g1("a", "Relu"), g1("b", "Neg")]).attribute[0].type, onnx.AttributeProto.GRAPHS)
        self.assertNotEqual(self.key(node([g1("a", "Relu"), g1("b", "Neg")])),
                            self.key(node([g1("c", "Neg"), g1("d", "Relu")])))
        self.assertEqual(self.key(node([g1("a", "Relu"), g1("b", "Neg")])),
                         self.key(node([g1("c", "Relu"), g1("d", "Neg")])))

    def test_v4_initializer_inputs(self):
        shape_a = numpy_helper.from_array(np.array([1, -1], np.int64), "sa")
        shape_b = numpy_helper.from_array(np.array([2, -1], np.int64), "sb")
        w1 = numpy_helper.from_array(np.full([8, 8], 0.5, np.float32), "w1")
        w2 = numpy_helper.from_array(np.full([8, 8], 0.7, np.float32), "w2")
        w3 = numpy_helper.from_array(np.full([8, 16], 0.5, np.float32), "w3")
        k = lambda op, port, t: o3.node_key("", op, [], [(port, t)])
        self.assertNotEqual(k("Reshape", 1, shape_a), k("Reshape", 1, shape_b))   # kształt Reshape: wartości
        self.assertEqual(k("MatMul", 1, w1), k("MatMul", 1, w2))                  # duże wagi: typ i wymiary
        self.assertNotEqual(k("MatMul", 1, w1), k("MatMul", 1, w3))               # wymiary wag
        self.assertNotEqual(k("Sub", 0, w1), k("Sub", 1, w1))                     # numer wejścia
        self.assertEqual(k("Add", 0, w1), k("Add", 1, w1))                        # przemienne: bez numeru
        self.assertNotEqual(k("Reshape", 1, shape_a), o3.node_key("", "Reshape", []))
        # wejście z inicjalizatora w grafie: nazwa inicjalizatora nie ma znaczenia
        def model(name, values):
            g = G()
            g.inits.append(numpy_helper.from_array(np.array(values, np.int64), name))
            y = g.node("Reshape", ["x", name], "/m/layers.0/r/Reshape")
            return g.model(y)
        keys = lambda m: [r.key for r in o3.graph_nodes(m, o3.prawda(m)["rows"])]
        self.assertEqual(keys(model("s1", [1, -1])), keys(model("inna_nazwa", [1, -1])))
        self.assertNotEqual(keys(model("s1", [1, -1])), keys(model("s1", [2, -1])))


# ---------------------------------------------------------------- 4.1 grupy, 4.3, precyzja

def incoherent_model(layers=3):
    """Moduł res = dwa niepołączone Mul w każdej warstwie (jak residual_mul w Granite)."""
    g = G()
    x = "x"
    for L in range(layers):
        base = f"/model/layers.{L}"
        a = g.chain(x, f"{base}/attn", ["MatMul", "Softmax"])
        r1 = g.node("Mul", [a, a], f"{base}/res/Mul")
        m = g.chain(r1, f"{base}/mlp", ["MatMul", "Relu"])
        x = g.node("Mul", [m, m], f"{base}/res/Mul_1")
    return g.model(x)


class TestGroups(unittest.TestCase):
    def test_incoherent_instance(self):
        model = incoherent_model()
        t = o3.prawda(model)
        res = [g for g in t["groups"] if g["rodzaj_z_nazw"] == "res"]
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["niespójne"], 3)
        dump = o3.opis_prawdy(t)
        self.assertNotIn("res", dump["rodzaje_w_mianowniku"])
        self.assertEqual([w["grupa"] for w in dump["wykluczone_4_3"]], ["res"])
        # w prawdzie precyzji zostaje: wystąpienia równe egzemplarzom res są trafione
        report = {"nodes": len(model.graph.node), "kinds": [kind("r", instances_of(model, "res"))]}
        s = o3.score(model, report)
        self.assertEqual(s["precyzja_raportu"], 1.0)
        self.assertNotIn("res", [k for k, v in s["rodzaje"].items() if v.get("w_mianowniku")])

    def test_coherent_layers(self):
        model = layered([("MatMul", "Relu")] * 3)
        t = o3.prawda(model)
        self.assertFalse(any(g["niespójne"] for g in t["groups"]))

    def test_singleton_group_dropped_but_kept_for_precision(self):
        model = layered([("MatMul", "Relu", "MatMul"), ("MatMul", "Relu", "MatMul"), ("MatMul", "Sigmoid", "MatMul")])
        t = o3.prawda(model)
        mlp = [g for g in t["groups"] if g["rodzaj_z_nazw"] == "mlp"]
        self.assertEqual([len(g["egzemplarze"]) for g in mlp], [2, 1])
        self.assertEqual(t["modules"]["mlp"]["grupy"], [2, 1])
        dump = o3.opis_prawdy(t)
        names = [d["grupa"] for d in dump["odrzucone_grupy"]]
        self.assertIn("mlp [2/2]", names)
        self.assertTrue(any(n.startswith("warstwa: ") for n in names))
        self.assertEqual(t["dropped_exact"], Fraction(3, 24))      # tylko mlp [2/2]; warstwa się nie liczy (v4)
        self.assertFalse(dump["do_oceny"])
        # wystąpienie w odrzuconym egzemplarzu nie jest błędem precyzji
        occ = instances_of(model, "mlp")
        s = o3.score(model, {"nodes": len(model.graph.node), "kinds": [kind("m", occ)]})
        self.assertEqual(s["precyzja_raportu"], 1.0)
        self.assertTrue(s["rodzaje"]["mlp [1/2]"]["znaleziony_ścisły"])
        self.assertEqual(s["rodzaje"]["mlp [1/2]"]["precyzja"], 1.0)

    def test_more_than_three_groups_flagged(self):
        ops = [("MatMul", "Relu"), ("MatMul", "Sigmoid"), ("MatMul", "Tanh"), ("MatMul", "Elu")]
        model = layered([o for o in ops for _ in range(2)])
        t = o3.prawda(model)
        self.assertEqual(t["modules"]["mlp"]["grupy"], [2, 2, 2, 2])
        self.assertIn("mlp", o3.opis_prawdy(t)["moduły_ponad_3_grupy"])


class TestNieDoOceny(unittest.TestCase):
    def test_named_share(self):
        model = layered([("MatMul", "Relu")] * 2, extra_unnamed=20)
        t = o3.prawda(model)
        self.assertFalse(t["do_oceny"])
        self.assertTrue(any("nazwane" in r for r in t["reasons"]))

    def test_fewer_than_two_multinode_kinds(self):
        g = G()
        x = "x"
        for L in range(3):
            x = g.node("MatMul", [x], f"/m/layers.{L}/a/MatMul")
            x = g.node("Relu", [x], f"/m/layers.{L}/b/Relu")
        t = o3.prawda(g.model(x))
        self.assertFalse(t["do_oceny"])
        self.assertTrue(any("rodzajów wielowęzłowych" in r for r in t["reasons"]))

    def test_dropped_share(self):
        model = layered([("MatMul", "Relu")] * 9 + [("MatMul", "Sigmoid")])
        t = o3.prawda(model)
        self.assertEqual(t["dropped_exact"], Fraction(2, 70))  # tylko węzły odrzuconej grupy mlp
        self.assertTrue(t["do_oceny"])
        model = layered([("MatMul", "Relu")] * 2 + [("MatMul", "Sigmoid")])
        t = o3.prawda(model)
        self.assertEqual(t["dropped_exact"], Fraction(2, 21))
        self.assertTrue(t["do_oceny"])

    def test_good_graph(self):
        self.assertTrue(o3.prawda(layered([("MatMul", "Relu")] * 4))["do_oceny"])


def chain_model(ops_per_instance, prefix="/m/layers"):
    """Każdy egzemplarz = łańcuch operatorów z wejściem z zewnątrz (x); moduł „blk”."""
    g = G()
    out = []
    for L, ops in enumerate(ops_per_instance):
        x = "x"
        for j, op in enumerate(ops):
            x = g.node(op, [x], f"{prefix}.{L}/blk/{op}_{j}")
        out.append(x)
    s = g.node("Sum", out, "/head/Sum")
    return g.model(s)


def inst_keys(model):
    t = o3.prawda(model)
    gn = o3.graph_nodes(model, t["rows"])
    return [o3.instance_key(inst, gn) for inst in t["refs"]["blk"]]


class TestRefine(unittest.TestCase):
    def test_v4_order_matters(self):
        k = inst_keys(chain_model([["Relu", "Neg"], ["Neg", "Relu"]]))
        self.assertNotEqual(k[0], k[1])                        # Relu->Neg != Neg->Relu (Codex #2306)

    def test_v4_names_do_not_matter(self):
        a = chain_model([["Relu", "Neg", "Exp"]] * 2, prefix="/m/layers")
        b = chain_model([["Relu", "Neg", "Exp"]] * 2, prefix="/inny/blocks")
        self.assertEqual(inst_keys(a), inst_keys(b))
        self.assertEqual(inst_keys(a)[0], inst_keys(a)[1])

    def test_v4_commutative_ports_dropped(self):
        def model(op, swap):
            g = G()
            for L in range(2):
                p = f"/m/layers.{L}/blk"
                r = g.node("Relu", ["x"], f"{p}/Relu")
                n = g.node("Neg", ["x"], f"{p}/Neg")
                ins = [n, r] if (swap and L == 1) else [r, n]
                g.node(op, ins, f"{p}/{op}")
            return g.model(f"v{g.n}")
        self.assertEqual(*inst_keys(model("Add", True)))       # Add(a, b) == Add(b, a)
        self.assertEqual(*inst_keys(model("Mul", True)))
        self.assertNotEqual(*inst_keys(model("Sub", True)))    # Sub nie jest przemienny
        self.assertEqual(*inst_keys(model("Sub", False)))

    def test_v4_outside_input_port(self):
        g = G()
        for L, swap in enumerate((False, True)):
            p = f"/m/layers.{L}/blk"
            r = g.node("Relu", ["x"], f"{p}/Relu")
            g.node("Sub", ["x", r] if swap else [r, "x"], f"{p}/Sub")   # wejście z zewnątrz na porcie 1 albo 0
        self.assertNotEqual(*inst_keys(g.model(f"v{g.n}")))

    def test_v4_collision_after_three_rounds_documented(self):
        """Świadomie dopuszczona kolizja (plan 4.1): łańcuchy N R^5 N R^4 i N R^4 N R^5 mają ten sam
        wielozbiór okien długości 4, więc 3 rundy dają ten sam klucz, choć budowa jest inna."""
        a = ["Neg"] + ["Relu"] * 5 + ["Neg"] + ["Relu"] * 4
        b = ["Neg"] + ["Relu"] * 4 + ["Neg"] + ["Relu"] * 5
        model = chain_model([a, b])
        self.assertEqual(*inst_keys(model))
        t = o3.prawda(model)
        gn = o3.graph_nodes(model, t["rows"])
        i1, i2 = t["refs"]["blk"]
        self.assertNotEqual(o3.refine(i1, gn, rounds=10), o3.refine(i2, gn, rounds=10))

    def test_v4_granite_one_mamba_group(self):
        path = os.environ.get("GRANITE_ONNX", os.path.join(os.path.expanduser("~"), "AppData", "Local", "Temp", "claude",
                                                           "s", "274585745225", "scratchpad", "runda2-grafy", "granite.onnx"))
        if not os.path.exists(path):
            self.skipTest("brak granite.onnx")
        model = onnx.load(path, load_external_data=False)
        t = o3.prawda(model, o3.main_unfused(model))
        self.assertEqual(t["modules"]["mamba"]["grupy"], [len(t["refs"]["mamba"])])


class TestCoherence(unittest.TestCase):
    def test_v4_shape_edge_counts(self):
        """4.3: krawędź od Shape łączy egzemplarz (liczę wszystkie krawędzie)."""
        g = G()
        for L in range(2):
            p = f"/m/layers.{L}/blk"
            s = g.node("Shape", ["x"], f"{p}/Shape")
            g.node("Reshape", ["x", s], f"{p}/Reshape")
            g.node("Relu", ["x"], f"{p}/Relu")                 # bez krawędzi: druga składowa
        model = g.model(f"v{g.n}")
        t = o3.prawda(model)
        gn = o3.graph_nodes(model, t["rows"])
        inst = t["refs"]["blk"][0]
        self.assertEqual(o3._components(inst, gn), 2)
        self.assertEqual(o3._components(inst[:2], gn), 1)       # Shape -> Reshape spójne

    def test_v4_incoherent_per_group(self):
        """Wykluczenie 4.3 dotyczy grupy 4.1 z niespójnym egzemplarzem; inne grupy modułu zostają."""
        g = G()
        x = "x"
        for L in range(4):
            p = f"/m/layers.{L}/res"
            a = g.node("MatMul", [x], f"/m/layers.{L}/attn/MatMul")
            b = g.node("Softmax", [a], f"/m/layers.{L}/attn/Softmax")
            if L < 2:
                y = g.node("Mul", [b, b], f"{p}/Mul")
                x = g.node("Mul", [y, y], f"{p}/Mul_1")         # spójne
            else:
                y = g.node("Neg", [b], f"{p}/Neg")
                z = g.node("Neg", [b], f"{p}/Neg_1")            # dwa osobne Neg: niespójne
                x = g.node("Add", [y, z], f"/m/layers.{L}/attn/Add")
        t = o3.prawda(g.model(x))
        res = {gr["nazwa"]: gr["niespójne"] for gr in t["groups"] if gr["rodzaj_z_nazw"] == "res"}
        self.assertEqual(res, {"res [1/2]": 0, "res [2/2]": 2})
        dump = o3.opis_prawdy(t)
        self.assertIn("res [1/2]", dump["rodzaje_w_mianowniku"])
        self.assertNotIn("res [2/2]", dump["rodzaje_w_mianowniku"])
        self.assertGreater(dump["udział_wykluczonych_4_3"], 0)


def modules_model(layers, odd_layer=None, odd_mod_extra=0, odd_direct=False, mlp_len=5, one_off=0):
    """Warstwy: attn (3) + mlp (mlp_len) + 2 Add wprost pod warstwą. odd_layer: inny mlp (Sigmoid)
    albo dodatkowy węzeł wprost pod warstwą (odd_direct); one_off: moduł tylko w warstwie 0."""
    g = G()
    x = "x"
    for L in range(layers):
        base = f"/model/layers.{L}"
        a = g.chain(x, f"{base}/attn", ["MatMul", "Softmax", "MatMul"])
        x = g.node("Add", [x, a], f"{base}/Add")
        ops = ["MatMul"] + ["Relu"] * (mlp_len - 1)
        if L == odd_layer and not odd_direct:
            ops = ["MatMul"] + ["Sigmoid"] * (mlp_len - 1)
        m = g.chain(x, f"{base}/mlp", ops)
        x = g.node("Add", [x, m], f"{base}/Add_1")
        if L == odd_layer and odd_direct:
            x = g.node("Identity", [x], f"{base}/Identity")
        if L == 0 and one_off:
            x = g.chain(x, f"{base}/extra", ["Relu"] * one_off)
    return g.model(x)


class TestDropped47(unittest.TestCase):
    def test_v4_exactly_ten_percent_module_nodes(self):
        t = o3.prawda(modules_model(5, odd_layer=4))            # 5 węzłów mlp z 50 węzłów warstw
        self.assertEqual(t["dropped_exact"], Fraction(1, 10))
        self.assertTrue(t["do_oceny"])
        t = o3.prawda(modules_model(4, odd_layer=3))            # 5 z 40
        self.assertEqual(t["dropped_exact"], Fraction(1, 8))
        self.assertFalse(t["do_oceny"])
        self.assertTrue(any("modułów" in r for r in t["reasons"]))

    def test_v4_dropped_layer_groups_not_counted(self):
        t = o3.prawda(modules_model(3, odd_layer=0, odd_direct=True))   # inna warstwa 0 (węzeł wprost pod warstwą)
        dump = o3.opis_prawdy(t)
        layer_drops = [d for d in dump["odrzucone_grupy"] if d["warstwa"]]
        self.assertEqual(len(layer_drops), 1)
        self.assertFalse(layer_drops[0]["liczona_do_progu_10"])
        self.assertGreater(layer_drops[0]["udział"], 0.1)
        self.assertEqual(t["dropped_exact"], 0)
        self.assertTrue(t["do_oceny"])

    def test_v4_single_instance_module_is_dropped_group(self):
        t = o3.prawda(modules_model(4, one_off=2))
        g = [gr for gr in t["groups"] if gr["rodzaj_z_nazw"] == "extra"]
        self.assertEqual(len(g), 1)
        self.assertTrue(g[0]["odrzucona"])
        self.assertEqual(t["dropped_exact"], Fraction(2, 4 * 10 + 2))

    def test_v4_union_not_sum(self):
        """Węzeł z kilku odrzuconych grup modułów liczy się raz (norma głowicy leży w module attn)."""
        g = G()
        x = "x"
        for L in range(3):
            base = f"/model/layers.{L}"
            a = g.node("MatMul", [x], f"{base}/attn/MatMul")
            q = g.node("Sigmoid" if L == 2 else "Relu", [a], f"{base}/attn/q_norm/Op")
            q = g.node("Mul", [q, q], f"{base}/attn/q_norm/Mul")
            x = g.node("Add", [x, q], f"{base}/Add")
            m = g.chain(x, f"{base}/mlp", ["MatMul", "Relu"])
            x = g.node("Add", [x, m], f"{base}/Add_1")
        t = o3.prawda(g.model(x))
        drops = [gr for gr in t["groups"] if gr["odrzucona"] and not gr["warstwa"]]
        self.assertEqual(sorted(gr["rodzaj_z_nazw"] for gr in drops), ["attn", "norma głowicy"])
        self.assertEqual(t["dropped_exact"], Fraction(3, 21))   # unia 3 węzłów z 21 (suma liczności 3 + 2 = 5)


class TestPrecisionLayers(unittest.TestCase):
    """Wersja 5 wycofała trafienie w sumę >= 2 kolejnych całych warstw (4.1)."""

    def setUp(self):
        self.model = layered([("MatMul", "Relu", "MatMul")] * 4)   # 8 węzłów na warstwę
        self.n = len(self.model.graph.node)

    def prec(self, occ):
        return o3.score(self.model, {"nodes": self.n, "kinds": [kind("a", occ)]})["precyzja_raportu"]

    def test_v5_consecutive_layers_not_hit(self):
        self.assertEqual(self.prec([list(range(0, 16)), list(range(16, 32))]), 0.0)   # 2 całe warstwy
        self.assertEqual(self.prec([list(range(0, 24)), list(range(8, 32))]), 0.0)    # 3 warstwy
        self.assertEqual(self.prec([list(range(1, 16)), list(range(17, 32))]), 0.0)
        self.assertFalse(hasattr(o3, "_LayerUnions"))

    def test_whole_layer_still_hit(self):
        self.assertEqual(self.prec([list(range(0, 8)), list(range(8, 16))]), 1.0)

    def test_v4_not_consecutive_or_partial_miss(self):
        self.assertEqual(self.prec([list(range(0, 8)) + list(range(16, 24)),
                                    list(range(8, 16)) + list(range(24, 32))]), 0.0)
        self.assertEqual(self.prec([list(range(4, 20)), list(range(12, 28))]), 0.0)   # pół warstwy z każdej strony


def extra_layer0_model():
    """Jak recenzja r1: 3 warstwy attn + mlp, warstwa 0 ma dodatkowy moduł extra (3 węzły)."""
    g = G()
    x = "x"
    for L in range(3):
        b = f"/m/layers.{L}"
        a = g.chain(x, f"{b}/attn", ["MatMul", "Softmax", "MatMul"])
        if L == 0:
            a = g.chain(a, f"{b}/extra", ["Mul", "Tanh", "Mul"])
        x = g.node("Add", [x, a], f"{b}/Add")
        m = g.chain(x, f"{b}/mlp", ["MatMul", "Relu", "MatMul"])
        x = g.node("Add", [x, m], f"{b}/Add_1")
    names = [n.name for n in g.nodes]
    idx = lambda pre: [k for k, s in enumerate(names) if s.startswith(pre)]  # noqa: E731
    return g.model(x), idx


class TestPrecisionTruthDropped(unittest.TestCase):
    """4.1 (v5, F1): prawda precyzji = WSZYSTKIE egzemplarze z nazw >= 2 węzły, także grup odrzuconych."""

    def test_v5_single_layer_instance_is_hit(self):
        model, idx = extra_layer0_model()
        t = o3.prawda(model)
        self.assertEqual(t["single_layers"], ["warstwa: attn+extra+mlp"])
        layers = [idx(f"/m/layers.{L}/") for L in range(3)]
        self.assertIn(layers[0], t["precision_truth"])
        s = o3.score(model, {"nodes": len(model.graph.node), "kinds": [kind("W", layers)]})
        self.assertEqual(s["precyzja_raportu_ułamek"], [27, 27])        # v4: [16, 27]
        self.assertTrue(s["rodzaje"]["warstwa: attn+mlp"]["znaleziony_ścisły"])

    def test_v5_single_module_instance_is_hit(self):
        model, idx = extra_layer0_model()
        extra = idx("/m/layers.0/extra/")
        attn = [idx(f"/m/layers.{L}/attn/") for L in range(3)]
        s = o3.score(model, {"nodes": len(model.graph.node), "kinds": [kind("A", attn), kind("E", [extra, extra])]})
        self.assertEqual(s["precyzja_raportu_ułamek"], [15, 15])        # v4: [9, 15]
        self.assertEqual(s["trafione_propozycje"], 2)

    def test_v5_truth_dump_lists_precision_truth(self):
        model, idx = extra_layer0_model()
        dump = o3.opis_prawdy(o3.prawda(model))
        self.assertIn(idx("/m/layers.0/extra/"), dump["prawda_precyzji"])
        self.assertIn(idx("/m/layers.0/"), dump["prawda_precyzji"])


class TestBareLayers(unittest.TestCase):
    """4.5 (v5, B1): warstwa złożona tylko z węzłów wprost pod nią zostaje rodzajem warstwy."""

    def bare(self, words=("layers",), layers=3):
        g = G()
        x = "x"
        for w in words:
            for L in range(layers):
                x = g.chain(x, f"/m/{w}.{L}", ["MatMul", "Relu", "Add"])
        return g.model(x)

    def test_v5_bare_layer_kept(self):
        model = self.bare()
        refs = o3.references(model)[0]
        self.assertEqual(refs, {"warstwa: (bez modułów)": [[0, 1, 2], [3, 4, 5], [6, 7, 8]]})
        t = o3.prawda(model)
        self.assertEqual([g["nazwa"] for g in t["groups"]], ["warstwa: (bez modułów)"])
        self.assertFalse(t["groups"][0]["odrzucona"])

    def test_v5_bare_layers_of_two_stacks_not_merged(self):
        refs = o3.references(self.bare(words=("layers", "h"), layers=2))[0]
        self.assertEqual(sorted(refs), ["warstwa: /m/h.*:(bez modułów)", "warstwa: /m/layers.*:(bez modułów)"])
        self.assertEqual(refs["warstwa: /m/layers.*:(bez modułów)"], [[0, 1, 2], [3, 4, 5]])

    def test_final_only_layer_still_skipped(self):
        g = G()
        x = "x"
        for L in range(2):
            x = g.chain(x, f"/m/layers.{L}/final_norm", ["Mul", "Add"])
        refs = o3.references(g.model(x))[0]
        self.assertFalse(any(r.startswith("warstwa: ") for r in refs))


# ---------------------------------------------------------------- 4.4 rozbicie Skip

def skip_model(layers, broken=0):
    """Warstwy zakończone SkipSimplifiedLayerNormalization; `broken` z nich ma użyte wyjście 1."""
    g = G()
    g.inits.append(numpy_helper.from_array(np.ones([4], np.float32), "gamma"))
    x = "x"
    skip = "x"
    for L in range(layers):
        base = f"/model/layers.{L}"
        a = g.chain(x, f"{base}/attn", ["MatMul", "Softmax", "MatMul"])
        outs = [g.v(), g.v(), g.v(), g.v()]
        g.node("SkipSimplifiedLayerNormalization", [a, skip, "gamma"], f"{base}/post/SkipNorm",
               domain="com.microsoft", outputs=outs, epsilon=1e-6)
        x, skip = outs[0], outs[3]
        if L < broken:
            x = g.node("Add", [x, outs[1]], f"{base}/post/UseMean")
        x = g.chain(x, f"{base}/mlp", ["MatMul", "Relu", "MatMul"])
    return g.model(x)


class TestSkip(unittest.TestCase):
    def test_skip_count_from_expand(self):
        self.assertEqual(o3.skip_count(skip_model(3)), 3)
        self.assertEqual(o3.skip_count(skip_model(3, broken=2)), 1)
        self.assertTrue(o3.main_unfused(skip_model(2)))
        self.assertFalse(o3.main_unfused(skip_model(3, broken=2)))

    def test_short_skip_not_split(self):
        g = G()
        g.node("SkipSimplifiedLayerNormalization", ["x", "x"], "/l/layers.0/n/S", domain="com.microsoft")
        self.assertEqual(o3.skip_count(g.model("v1")), 0)

    def test_tool_split_nodes_ignored(self):
        model = skip_model(3, broken=2)           # tylko 1 węzeł do rozbicia -> miara na oryginale
        data = {"blocks": {"nodes": len(model.graph.node), "kinds": []},
                "blocks_unfused": {"split_nodes": 99, "kinds": []}}
        r = o3.ocena_glowna(model, data)
        self.assertEqual(r["miara_główna"], "oryginalny")
        self.assertEqual(r["rozbite_węzły_Skip"], 1)

    def test_missing_main_measure_is_zero(self):
        model = skip_model(3)
        r = o3.ocena_glowna(model, {"blocks": {"nodes": len(model.graph.node), "kinds": []}})
        self.assertEqual(r["miara_główna"], "rozbity")
        self.assertEqual(r["znalezione"], 0)
        self.assertEqual(r["ścisłe"], f"0/{r['mianownik']}")
        self.assertIn("błąd", r)
        self.assertEqual(o3.ocena_glowna(model, None)["znalezione"], 0)

    def test_unfused_layers_coherent_and_keyed(self):
        model = skip_model(4)
        t = o3.prawda(model, unfused=True)
        self.assertFalse(any(g["niespójne"] for g in t["groups"]))
        rows = t["rows"]
        keys = [r.key for r in o3.graph_nodes(model, rows)]
        roles = [r[2] for r in rows]
        self.assertIn("SimplifiedLayerNormalization", keys[roles.index("norma")])
        self.assertIn("'Add'", keys[roles.index("dodawanie resztkowe")])


# ---------------------------------------------------------------- odzysk z nazw

class TestOdzysk(unittest.TestCase):
    def setUp(self):
        self.model = layered([("MatMul", "Relu", "MatMul")] * 2 + [("MatMul", "Sigmoid", "MatMul")] * 2)
        mlp = instances_of(self.model, "mlp")
        self.a, self.b = mlp[:2], mlp[2:]
        self.n = len(self.model.graph.node)

    def test_two_groups_two_kinds(self):
        s = o3.score(self.model, {"nodes": self.n, "kinds": [kind("A", self.a), kind("B", self.b)]})
        self.assertTrue(s["odzysk"]["mlp"]["odzyskany"])
        self.assertEqual(s["odzysk"]["mlp"]["g"], 2)
        self.assertTrue(s["rodzaje"]["mlp [1/2]"]["znaleziony_ścisły"])
        self.assertTrue(s["rodzaje"]["mlp [2/2]"]["znaleziony_ścisły"])

    def test_one_kind_not_enough(self):
        s = o3.score(self.model, {"nodes": self.n, "kinds": [kind("A", self.a)]})
        self.assertFalse(s["odzysk"]["mlp"]["odzyskany"])
        self.assertEqual(s["odzysk"]["mlp"]["dopasowane"], 2)

    def test_low_precision_kind_not_used(self):
        bad = kind("B", self.b + [[2, 3, 4], [6, 7, 8], [10, 11, 12]])     # 3 wystąpienia na granicach: 2/5
        s = o3.score(self.model, {"nodes": self.n, "kinds": [kind("A", self.a), bad]})
        self.assertTrue(s["rodzaje"]["mlp [2/2]"]["pokrycie"] == 1.0)
        self.assertFalse(s["rodzaje"]["mlp [2/2]"]["znaleziony_ścisły"])
        self.assertFalse(s["odzysk"]["mlp"]["odzyskany"])

    def test_v4_similar_templates_one_unit(self):
        model = layered([("MatMul", "Relu", "MatMul")] * 4)       # jedna grupa: g = 1
        mlp = instances_of(model, "mlp")
        n = len(model.graph.node)
        rep = {"nodes": n, "kinds": [kind("A", mlp[:2]), kind("B", mlp[2:])], "similar_templates": [["A", "B"]]}
        s = o3.score(model, rep)
        self.assertTrue(s["rodzaje"]["mlp"]["znaleziony_ścisły"])
        self.assertTrue(s["odzysk"]["mlp"]["odzyskany"])
        self.assertEqual(s["odzysk"]["mlp"]["rodzaje"], ["A+B"])

    def test_v5_recover_searches_all_sets(self):
        """Recenzja r3: zachłanny wybór bierze X (4 z 6) i nie znajduje Y+Z (6 z 6) przy g = 2."""
        g = G()
        x = "x"
        for L in range(6):
            ops = ["MatMul", "Relu", "MatMul"] if L < 3 else ["MatMul", "Sigmoid", "MatMul"]
            a = g.chain(x, f"/m/layers.{L}/blk", ops)
            x = g.node("Add", [x, a], f"/m/layers.{L}/Add")
        model = g.model(x)
        inst = instances_of(model, "blk")
        n = len(model.graph.node)
        rep = {"nodes": n, "kinds": [kind("X", inst[1:5]), kind("Y", inst[0:3]), kind("Z", inst[3:6])]}
        s = o3.score(model, rep)
        r = s["odzysk"]["blk"]
        self.assertEqual((r["g"], r["odzyskany"], r["dopasowane"], r["rodzaje"]), (2, True, 6, ["Y", "Z"]))
        self.assertFalse(r["limit"])
        self.assertEqual(s["odzysk_limit_osiągnięty"], [])

    def test_v5_recover_limit_reported(self):
        mlp = instances_of(self.model, "mlp")
        singles = [(kind("A", mlp[:2]),), (kind("B", mlp[2:]),)]
        r = o3._recover(mlp, 2, singles, lambda members, occ: Fraction(1), limit=1)
        self.assertTrue(r["limit"])
        self.assertFalse(r["odzyskany"])
        self.assertEqual(r["zestawy_sprawdzone"], 1)
        r = o3._recover(mlp, 2, singles, lambda members, occ: Fraction(1))
        self.assertTrue(r["odzyskany"])
        self.assertEqual(r["rodzaje"], ["A", "B"])

    def test_at_most_g_kinds(self):
        model = layered([("MatMul", "Relu", "MatMul")] * 4)       # jedna grupa: g = 1
        mlp = instances_of(model, "mlp")
        n = len(model.graph.node)
        s = o3.score(model, {"nodes": n, "kinds": [kind("A", mlp[:2]), kind("B", mlp[2:])]})
        self.assertEqual(s["odzysk"]["mlp"]["g"], 1)
        self.assertFalse(s["odzysk"]["mlp"]["odzyskany"])
        s = o3.score(model, {"nodes": n, "kinds": [kind("A", mlp)]})
        self.assertTrue(s["odzysk"]["mlp"]["odzyskany"])


# ---------------------------------------------------------------- zbiorczo3

class TestWindows(unittest.TestCase):
    def test_baseline_on_unfused_graph(self):
        model = skip_model(3)
        rep = z3.windows(model, unfused=True)
        rows = o3.expand(model)
        self.assertEqual(rep["nodes"], len(rows))
        self.assertEqual(rep["origin"], [[k, role] for _, k, role, _ in rows])
        seq = z3.ops(model, True)
        self.assertIn(":Add", seq)
        self.assertIn(":SimplifiedLayerNormalization", seq)
        self.assertNotIn("com.microsoft:SkipSimplifiedLayerNormalization", seq)
        s = o3.score(model, rep, unfused=True, odzysk=False)     # zgodność origin, bez wyjątku
        self.assertGreater(s["propozycje"], 0)
        b = z3.baseline(model, True)
        self.assertIn("precyzja_raportu", b)

    def test_baseline_original(self):
        model = layered([("MatMul", "Relu")] * 3)
        rep = z3.windows(model)
        self.assertEqual(rep["nodes"], len(model.graph.node))
        self.assertNotIn("origin", rep)


def row(name, found, total, prec, base, label="nowa", do=True, props=5):
    return {"graf": name, "znalezione": found, "mianownik": total, "precyzja_raportu": prec,
            "propozycje": props,
            "odniesienie_główne": {"precyzja_raportu": base, "znalezione": total, "mianownik": total, "propozycje": 9},
            "etykieta": label, "do_oceny": do}


def F(x):
    return Fraction(str(x))


class TestCalibration(unittest.TestCase):
    def test_threshold_kept(self):
        r = z3.threshold_rule([F(0.05), F(0.1)], [F(0.2), F(0.3)])
        self.assertEqual((r["próg"], r["reguła"]), (Fraction(3, 20), "zostaje 0,15"))

    def test_threshold_midpoint(self):
        self.assertEqual(z3.threshold_rule([F(0.05), F(0.16)], [F(0.2)])["próg"], Fraction(18, 100))
        self.assertEqual(z3.threshold_rule([F(0.05)], [F(0.1)])["próg"], Fraction(75, 1000))

    def test_v4_stop_when_b_ge_t(self):
        for B, T in ((0.2, 0.1), (0.1, 0.1)):
            r = z3.threshold_rule([F(B)], [F(T)])
            self.assertIsNone(r["próg"])
            self.assertFalse(r["próg_rozdziela"])
        c = z3.calibrate([row("a", 4, 5, 0.1, 0.2), row("b", 4, 5, 0.4, 0.05)])
        self.assertFalse(c["kalibracja_udana"])
        self.assertFalse(c["wolno_zamrozić_protokół"])
        self.assertIn("KALIBRACJA NIEUDANA", c["UWAGA"])
        self.assertIsNone(c["próg"])
        self.assertIsNone(c["k"])

    def test_v4_k_rule(self):
        self.assertEqual(z3.k_rule([(F(0.4), F(0.1)), (F(0.3), F(0.15))])["k"], 2)          # min r = 2
        k = z3.k_rule([(F(0.3), F(0.2)), (F(0.5), F(0.1))])                                    # min r = 1,5
        self.assertEqual(k["k"], Fraction(27, 20))
        k = z3.k_rule([(F(0.4), F(0.3))])                                                      # min r = 4/3 -> 1,2
        self.assertEqual(k["k_wyliczone"], Fraction(6, 5))
        self.assertTrue(k["zatrzymana"])
        self.assertIsNone(k["k"])
        k = z3.k_rule([(F(0.3), F(0)), (F(0.2), F(0))])                                        # wszystkie b = 0
        self.assertEqual((k["k"], k["min_r"]), (2, None))
        k = z3.k_rule([(F(0.3), F(0)), (F(0.3), F(0.2))])                                      # b = 0 nie ogranicza
        self.assertEqual(k["min_r"], Fraction(3, 2))

    def test_v4_calibration_outputs(self):
        rows = [row("a", 4, 5, 0.3, 0.2), row("b", 5, 5, 0.5, 0.0), row("c", 3, 5, 0.4, 0.1)]
        c = z3.calibrate(rows)
        self.assertTrue(c["kalibracja_udana"])
        self.assertEqual(c["B"]["ułamek"], "1/5")
        self.assertEqual(c["T"]["ułamek"], "3/10")
        self.assertEqual(c["próg"]["ułamek"], "1/4")           # 0,15 nie leży między B i T
        self.assertEqual(c["min_r"]["ułamek"], "3/2")
        self.assertEqual(c["k"]["ułamek"], "27/20")
        self.assertEqual([g["r"] and g["r"]["ułamek"] for g in c["tabela"]], ["3/2", None, "4"])
        self.assertFalse(c["okna_same_przechodzą"])
        c = z3.calibrate([row("a", 4, 5, 0.3, 0.2), row("b", 4, 5, 0.25, 0.2)])          # r = 1,25 -> k = 1,125
        self.assertFalse(c["kalibracja_udana"])
        self.assertIn("k <= 1,2", c["UWAGA"])

    def test_v4_calibration_baseline_crash_stops(self):
        rows = [row("a", 4, 5, 0.4, 0.05), row("b", 4, 5, 0.4, 0.05)]
        rows[1]["błąd_odniesienia"] = "ValueError: x"
        rows[1]["odniesienie_główne"] = {"błąd": "ValueError: x"}
        c = z3.calibrate(rows)
        self.assertFalse(c["kalibracja_udana"])
        self.assertIn("awaria odniesienia", c["UWAGA"])

    def test_v4_windows_alone_check_skips_relative(self):
        rows = [row(f"g{i}", 4, 5, 0.4, 0.05) for i in range(4)]
        for r in rows:
            r["odniesienie_główne"]["znalezione"] = 5
        c = z3.calibrate(rows)
        self.assertNotIn("warunek_względny", c["okna_same_jak_narzędzie"])
        self.assertIn("warunek_względny", c["narzędzie_na_strojeniu"])
        self.assertTrue(c["narzędzie_na_strojeniu"]["wszystkie"])

    def test_not_scored_ignored(self):
        rows = [row("a", 4, 5, 0.4, 0.05), row("b", 0, 5, 0.0, 0.9, do=False)]
        c = z3.calibrate(rows)
        self.assertEqual(c["grafy_do_oceny"], 1)
        self.assertEqual(c["B"]["ułamek"], "1/20")

    def test_v5_not_scored_listed(self):
        rows = [row("a", 4, 5, 0.4, 0.05), row("b", 0, 5, 0.0, 0.9, do=False)]
        rows[1]["powody"] = ["nazwane węzły (graf oryginalny) 0.800 < 0.9"]
        c = z3.calibrate(rows)
        self.assertEqual(c["grafy_nie_do_oceny"], [{"graf": "b", "powody": rows[1]["powody"]}])
        self.assertEqual(z3.calibrate(rows[:1])["grafy_nie_do_oceny"], [])

    def test_unrounded_threshold_strictly_between(self):
        """Codex #2312: B = 0,10001, T = 0,10004 (obie zaokrąglone do 0,1) -> próg ściśle między."""
        rows = [row("a", 4, 5, 0.1, 0.1), row("b", 4, 5, 0.1, 0.1)]
        rows[0]["precyzja_raportu_ułamek"] = [10004, 100000]
        rows[1]["precyzja_raportu_ułamek"] = [10010, 100000]
        rows[0]["odniesienie_główne"]["precyzja_raportu_ułamek"] = [10001, 100000]
        rows[1]["odniesienie_główne"]["precyzja_raportu_ułamek"] = [1, 100000]
        c = z3.calibrate(rows)
        B, T, P = (Fraction(c[x]["ułamek"]) for x in ("B", "T", "próg"))
        self.assertEqual((B, T), (Fraction(10001, 100000), Fraction(10004, 100000)))
        self.assertTrue(B < P < T)
        self.assertEqual(c["reguła_progu"], "środek (B + T) / 2")

    def test_windows_alone_pass_invalidates_protocol(self):
        """Ścieżka „same okna spełniają warunki bezwzględne” zatrzymuje kalibrację. Przy progu z reguły
        (próg > B >= każda precyzja okien) ta ścieżka nie może zajść; sprawdzam ją z progiem podanym."""
        rows = [row(f"g{i}", 5, 5, 0.9, 0.3) for i in range(3)]
        for r in rows:
            r["odniesienie_główne"]["precyzja_raportu_ułamek"] = [3, 10]
        c = z3.calibrate(rows)
        self.assertFalse(c["okna_same_przechodzą"])
        self.assertTrue(c["kalibracja_udana"])
        real = z3.threshold_rule
        try:
            z3.threshold_rule = lambda b, t, default=z3.PRECISION: dict(real(b, t, default), próg=Fraction(1, 5))
            c = z3.calibrate(rows)
        finally:
            z3.threshold_rule = real
        self.assertTrue(c["okna_same_przechodzą"])
        self.assertFalse(c["kalibracja_udana"])
        self.assertIn("protokół nieważny", c["UWAGA"])


class TestDecision(unittest.TestCase):
    def good(self):
        return [row("a", 5, 5, 0.3, 0.1), row("b", 4, 5, 0.3, 0.1), row("c", 5, 6, 0.3, 0.1),
                row("d", 3, 4, 0.3, 0.1, label="blizniak")]

    def test_pass(self):
        self.assertEqual(z3.decide(self.good(), F(0.15), 2)["decyzja"], "przechodzi")

    def test_v4_relative_condition_with_k(self):
        rows = self.good()
        rows[0]["odniesienie_główne"]["precyzja_raportu"] = 0.16      # 0.3 < 2 * 0.16
        d = z3.decide(rows, F(0.15), 2)
        self.assertFalse(d["warunek_względny"])
        self.assertEqual(d["decyzja"], "nie przechodzi")
        rows[0]["odniesienie_główne"]["precyzja_raportu"] = 0.15      # 0.3 == 2 * 0.15 -> spełnione
        self.assertEqual(z3.decide(rows, F(0.15), 2)["decyzja"], "przechodzi")
        rows[0]["odniesienie_główne"]["precyzja_raportu"] = 0.2       # k = 1,5: 0.3 == 1,5 * 0.2
        self.assertEqual(z3.decide(rows, F(0.15), Fraction(3, 2))["decyzja"], "przechodzi")
        self.assertEqual(z3.decide(rows, F(0.15), Fraction(151, 100))["decyzja"], "nie przechodzi")

    def test_v4_relative_unsatisfiable(self):
        rows = self.good()
        rows[1]["precyzja_raportu"] = 1.0
        rows[1]["odniesienie_główne"]["precyzja_raportu"] = 0.6      # > 1/k = 0,5
        d = z3.decide(rows, F(0.15), 2)
        self.assertEqual(d["względny_niespełnialny"], ["b"])
        self.assertEqual(d["decyzja"], "nie przechodzi")

    def test_v4_no_proposals_fails(self):
        rows = self.good()
        rows[2]["propozycje"] = 0
        d = z3.decide(rows, F(0.15), 2)
        self.assertFalse(d["warunek_propozycje"])
        self.assertEqual(d["decyzja"], "nie przechodzi")

    def test_v4_baseline_crash_inconclusive(self):
        rows = self.good()
        rows[0]["błąd_odniesienia"] = "RuntimeError: x"
        rows[0]["odniesienie_główne"] = {"błąd": "RuntimeError: x"}
        d = z3.decide(rows, F(0.15), 2)
        self.assertEqual(d["decyzja"], "nierozstrzygnięty")
        self.assertIn("awaria odniesienia", d["powód_decyzji"])

    def test_v4_unrounded_fractions(self):
        rows = self.good()
        rows[0]["odniesienie_główne"]["precyzja_raportu"] = 0.05
        rows[0]["precyzja_raportu_ułamek"] = [1499, 10000]            # zaokrąglone 0,15, ale < 0,15
        self.assertEqual(z3.decide(rows, F(0.15), 2)["decyzja"], "nie przechodzi")
        rows[0]["precyzja_raportu_ułamek"] = [3, 20]
        self.assertEqual(z3.decide(rows, F(0.15), 2)["decyzja"], "przechodzi")
        rows = self.good()
        rows[1]["znalezione"], rows[1]["mianownik"] = 3, 5             # dokładnie 0,6
        self.assertTrue(z3.decide(rows, F(0.15), 2)["warunek_każdy_graf"])

    def test_v4_baseline_zero_with_missing_proposals(self):
        """Odniesienie z niepustą listą propozycji, z których żadna nie trafia: precyzja 0 (nie „brak
        propozycji”); graf z b = 0 nie ogranicza k, a warunek względny jest spełniony."""
        model = layered([("MatMul", "Relu", "MatMul")] * 3)
        n = len(model.graph.node)
        s = o3.score(model, {"nodes": n, "kinds": [kind("z", [[0, 3], [8, 11]])]})
        self.assertEqual((s["propozycje"], s["precyzja_raportu_ułamek"]), (1, [0, 4]))
        rows = self.good()
        rows[0]["odniesienie_główne"].update({"precyzja_raportu": 0.0, "precyzja_raportu_ułamek": s["precyzja_raportu_ułamek"],
                                              "propozycje": s["propozycje"]})
        d = z3.decide(rows, F(0.15), 2)
        self.assertTrue(d["warunek_względny"])
        self.assertEqual(d["decyzja"], "przechodzi")
        k = z3.k_rule([(z3.frac(r), z3.base_prec(r)) for r in rows])
        self.assertEqual(k["min_r"], 3)                                # tylko grafy z b > 0
        c = z3.calibrate(rows)
        self.assertEqual(c["tabela"][0]["r"], None)
        self.assertEqual(c["B"]["ułamek"], "1/10")

    def test_threshold_each_pooled(self):
        rows = self.good()
        rows[1]["precyzja_raportu"] = 0.14
        self.assertEqual(z3.decide(rows, F(0.15), 2)["decyzja"], "nie przechodzi")
        rows = self.good()
        rows[1]["znalezione"] = 2                                       # 2/5 < 0.6
        self.assertFalse(z3.decide(rows, F(0.15), 2)["warunek_każdy_graf"])
        rows = [row(n, 4, 5, 0.3, 0.1) for n in "abc"] + [row("d", 3, 5, 0.3, 0.1)]   # 15/20 = 0.75
        d = z3.decide(rows, F(0.15), 2)
        self.assertFalse(d["warunek_łącznie"])
        self.assertEqual(d["decyzja"], "nie przechodzi")

    def test_inconclusive(self):
        self.assertEqual(z3.decide(self.good()[:3], F(0.15), 2)["decyzja"], "nierozstrzygnięty")
        rows = self.good()
        rows[0]["etykieta"] = "blizniak"                                # tylko 2 nowe
        self.assertEqual(z3.decide(rows, F(0.15), 2)["decyzja"], "nierozstrzygnięty")
        rows = self.good() + [row("e", 0, 5, 0.0, 0.0, do=False)]       # nie do oceny: pomijany
        self.assertEqual(z3.decide(rows, F(0.15), 2)["grafy_do_oceny"], 4)
        rows = self.good()
        rows[0]["etykieta"] = None                                       # brak etykiety != nowa
        self.assertEqual(z3.decide(rows, F(0.15), 2)["decyzja"], "nierozstrzygnięty")

    def test_error_graph_is_zero(self):
        r = z3.row_for("x", os.path.join(HERE, "nie-ma-takiego.onnx"), "brak.json")
        self.assertEqual((r["znalezione"], r["precyzja_raportu"]), (0, 0.0))
        self.assertIn("błąd_oceny", r)
        model = layered([("MatMul", "Relu")] * 3)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "g.onnx")
            onnx.save(model, path)
            r = z3.row_for("x", path, os.path.join(d, "brak.json"))
        self.assertEqual(r["znalezione"], 0)
        self.assertGreater(r["mianownik"], 0)
        self.assertIn("błąd_raportu", r)

    def test_v5_cycle_marks_one_graph_failed(self):
        model = cycle_model()
        with self.assertRaises(ValueError):
            o3.expand(model)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cykl.onnx")
            onnx.save(model, path)
            r = z3.row_for("c", path, os.path.join(d, "brak.json"))
            self.assertEqual((r["do_oceny"], r["znalezione"], r["mianownik"]), (True, 0, 0))
            self.assertIn("ValueError", r["błąd_oceny"])
            gt = p3.gate(o3, [], "c", path)
            self.assertIn("prawda", gt["bramka"])
            self.assertIn("ValueError", gt["błąd"])

    def test_wilson(self):
        self.assertEqual(z3.wilson(8, 10), [0.4902, 0.9433])
        self.assertEqual(z3.wilson(0, 0), [0.0, 1.0])

    def test_labels_pinned_by_repo(self):
        cand = json.loads(_read(os.path.join(HERE, "..", "runda3-kandydaci.json")).decode("utf8"))
        labels = z3.labels_from(cand)
        self.assertEqual(labels["onnx-community/Falcon-H1-Tiny-90M-Instruct-ONNX"], "nowa")
        self.assertEqual(labels["HuggingFaceTB/SmolLM3-3B-ONNX"], "blizniak")
        self.assertIsNone(labels.get("Falcon-H1"))                       # nie po podciągu

    def test_v4_reserve_labels_read_like_main(self):
        cand = json.loads(_read(os.path.join(HERE, "..", "runda3-kandydaci.json")).decode("utf8"))
        labels = z3.labels_from(cand)
        self.assertEqual([labels[e["repo"]] for e in cand["zapas"]], ["nowa", "nowa", "nowa", "blizniak"])
        self.assertTrue(all(e.get("etykieta") in ("nowa", "blizniak") for p in ("glowne", "zapas") for e in cand[p]))
        entries = p3.candidates(os.path.join(HERE, "..", "runda3-kandydaci.json"))
        self.assertEqual({e["repo"]: e.get("etykieta") for e in entries}, labels)   # bramka i decyzja zgodne
        # wpis zapasu bez pola: None tak samo w obu listach
        fake = {"glowne": [{"repo": "a"}], "zapas": [{"repo": "b"}]}
        self.assertEqual(z3.labels_from(fake), {"a": None, "b": None})


def cycle_model():
    N = helper.make_node
    g = helper.make_graph([N("Add", ["x", "b"], ["a"], name="/m/layers.0/f/A"),
                           N("Relu", ["a"], ["b"], name="/m/layers.0/f/R")], "g",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, None)],
                          [helper.make_tensor_value_info("b", TensorProto.FLOAT, None)])
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])


# ---------------------------------------------------------------- przed_r3

class TestGate(unittest.TestCase):
    def test_gate(self):
        model = layered([("MatMul", "Relu")] * 3)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "g.onnx")
            onnx.save(model, path)
            sha = hashlib.sha256(_read(path)).hexdigest()
            entries = [{"repo": "r/x", "sha256": sha, "bytes": os.path.getsize(path), "lista": "glowne",
                        "etykieta": "nowa"}]
            ok = p3.gate(o3, entries, "g", path)
            self.assertEqual(ok["bramka"], "przechodzi")
            self.assertEqual(ok["miara_główna"], "oryginalny")
            self.assertIn("prawda_sha256", ok)
            self.assertIn("nie przechodzi: sha256", p3.gate(o3, entries, "g", path, "r/inne")["bramka"])
            self.assertIn("sha256", p3.gate(o3, [], "g", path)["bramka"])
            bad = layered([("MatMul", "Relu")] * 2, extra_unnamed=20)
            path2 = os.path.join(d, "h.onnx")
            onnx.save(bad, path2)
            sha2 = hashlib.sha256(_read(path2)).hexdigest()
            r = p3.gate(o3, [{"repo": "r/y", "sha256": sha2, "lista": "zapas"}], "h", path2)
            self.assertEqual(r["bramka"], "nie przechodzi: 4.7")

    def test_v5_truth_hash_covers_main_measure_and_skip(self):
        model = skip_model(3)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.onnx")
            onnx.save(model, path)
            r = p3.gate(o3, [], "s", path)
        self.assertEqual((r["miara_główna"], r["rozbite_węzły_Skip"]), ("rozbity", 3))
        payload = {"prawda": r["prawda"], "miara_główna": "rozbity", "rozbite_węzły_Skip": 3}
        expected = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                             separators=(",", ":")).encode("utf8")).hexdigest()
        self.assertEqual(r["prawda_sha256"], expected)
        dump = r["prawda"]
        h = p3.prawda_sha256(dump, "rozbity", 3)
        self.assertEqual(h, expected)
        self.assertNotEqual(h, p3.prawda_sha256(dump, "oryginalny", 3))
        self.assertNotEqual(h, p3.prawda_sha256(dump, "rozbity", 2))

    def test_gate_does_not_import_tool(self):
        code = _read(os.path.join(HERE, "przed_r3.py")).decode("utf8").split('"""', 2)[2]
        self.assertNotIn("aim_lang", code)
        self.assertNotIn("blocks", code)
        self.assertNotIn("multi", code)

    def test_v4_gate_imports_only_scorer(self):
        import ast
        tree = ast.parse(_read(os.path.join(HERE, "przed_r3.py")).decode("utf8"))
        mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertEqual(mods, {"hashlib", "importlib", "json", "os", "sys", "collections", "onnx"})
        loaded = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                  and n.value.endswith(".py")]
        self.assertEqual(loaded, ["ocena3.py"])

    def test_v4_gate_reserve_label(self):
        model = layered([("MatMul", "Relu")] * 3)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "g.onnx")
            onnx.save(model, path)
            sha = hashlib.sha256(_read(path)).hexdigest()
            r = p3.gate(o3, [{"repo": "r/z", "sha256": sha, "lista": "zapas", "etykieta": "blizniak"}], "g", path, "r/z")
        self.assertEqual(r["kandydat"]["etykieta"], "blizniak")
        self.assertEqual(r["bramka"], "przechodzi")


if __name__ == "__main__":
    unittest.main(verbosity=1)
