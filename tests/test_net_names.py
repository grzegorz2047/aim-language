"""Plik z nazwami funkcji: zmienia kod AIM, a obliczenia zostawia bez zmian."""

from dataclasses import replace
import json
import re
import unittest

import numpy as np
from onnx import helper, numpy_helper

from aim_lang.net.convert import translate
from aim_lang.net.names import MAX_NAMES_BYTES, names_template, read_names, rename_functions
from aim_lang.net.syntax import parse_net
from tests import test_net_cli
from tests.test_net_discover25 import branches, graph


node = helper.make_node


def two_functions():
    """Fragmenty matmul, tanh oraz neg, abs po trzy razy. Rozdzielają je różne działania."""
    nodes, last = [], "x"
    for i, name in enumerate(("Sigmoid", "Relu", "Exp", "Sqrt", "Softmax", "Add")):
        first = node("MatMul", [last, "w"], [f"a{i}"]) if i < 3 else node("Neg", [last], [f"a{i}"])
        nodes += [first, node("Tanh" if i < 3 else "Abs", [f"a{i}"], [f"b{i}"])]
        last = "y" if name == "Add" else f"c{i}"
        nodes.append(node(name, [f"b{i}", "x"] if name == "Add" else [f"b{i}"], [last]))
    return graph(nodes, [numpy_helper.from_array(np.eye(2, dtype="f") * 2, "w")])


def names_file(*items):
    return json.dumps({"version": 1, "functions": [
        dict(zip(("signature", "name", "description"), item)) for item in items]}).encode()


class Names(unittest.TestCase):
    def setUp(self):
        self.model = two_functions()
        self.text, _, self.onnx, info = translate(self.model, "demo")
        self.functions = info["discovery"]["functions"]
        self.assertEqual([fn["calls"] for fn in self.functions], [3, 3])
        self.a, self.b = [fn["signature"] for fn in self.functions[:2]]

    def named(self, *items):
        text, _, model, info = translate(self.model, "demo", names=read_names(names_file(*items)))
        self.assertEqual(model.SerializeToString(), self.onnx.SerializeToString())
        return text, info["discovery"]

    def test_names_and_descriptions_change_only_the_source(self):
        text, report = self.named((self.b, "druga", "Zdanie. " * 40), (self.a, "pierwsza"))
        old = [fn["name"] for fn in self.functions[:2]]
        self.assertEqual([fn["name"] for fn in report["functions"][:2]], ["pierwsza", "druga"])
        self.assertEqual([fn["generated_name"] for fn in report["functions"][:2]], old)
        self.assertEqual(report["names"], {"applied": 2, "unused": []})
        self.assertEqual(report["source_bytes"], len(text.encode()))
        comment = re.search(r"\n\n((?:# .*\n)+)fn druga\(", text)[1]
        self.assertTrue(comment.startswith("# Opis (AIM go nie sprawdza): Zdanie."))
        self.assertLessEqual(max(map(len, comment.splitlines())), 100)
        self.assertEqual(comment.count("Zdanie."), 40)
        # Po cofnięciu nazw i usunięciu komentarza zostaje dokładnie poprzedni kod.
        plain = re.sub(r"(?m)^# .*\n", "", text)
        for new, name in zip(("pierwsza", "druga"), old):
            plain = re.sub(rf"\b{new}\(", f"{name}(", plain)
        self.assertEqual(plain, self.text)

    def test_two_functions_can_swap_names(self):
        a, b = [fn["name"] for fn in self.functions[:2]]
        text, _ = self.named((self.a, b), (self.b, a))
        self.assertNotEqual(text, self.text)
        self.assertEqual({fn.name for fn in parse_net(text).functions}, {fn["name"] for fn in self.functions})

    def test_unusual_but_valid_names_keep_the_model(self):
        for name in ("__fn1", "__fn2", "fn", "import", "graph", "weight", "_", "Neg", "multi", "a" * 80):
            with self.subTest(name=name):
                try:
                    entries = read_names(names_file((self.a, name)))
                except ValueError as error:
                    self.assertIn("nie może być nazwą funkcji", str(error))
                else:
                    text, _, model, _ = translate(self.model, "demo", names=entries)
                    self.assertIn(f"\nfn {name}(", text)
                    self.assertEqual(model.SerializeToString(), self.onnx.SerializeToString())

    def test_taken_names_are_refused(self):
        for name in ("x", "y", "w", "demo", "relu", "f32", "vector_f32", "p1", "v1", "wynik", "a1"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "zajęta|nie może być nazwą"):
                self.named((self.a, name))
        with self.assertRaisesRegex(ValueError, "dwóm funkcjom tego modelu nazwę 'ta'"):
            self.named((self.a, "ta"), (self.b, "ta"))

    def test_a_name_from_the_file_comes_before_a_generated_one(self):
        first, second = [fn["name"] for fn in self.functions]
        text, report = self.named((self.a, second))
        self.assertEqual([fn["name"] for fn in report["functions"]], [second, second + "_2"])
        self.assertEqual(report["names"]["applied"], 1)
        self.assertNotIn("generated_name", report["functions"][1])
        self.assertIn(f"\nfn {second}_2(", text)
        # Numer omija nazwy zajęte przez inne wpisy i pozostałe funkcje.
        entries = read_names(names_file(("1" * 64, "neg_abs_2"), ("2" * 64, "neg_abs_3")))
        body = parse_net(self.text).functions[0]
        net = parse_net(self.text)
        net = replace(net, functions=tuple(replace(body, name=name) for name in ("a", "b", "neg_abs_2", "neg_abs_3", "neg_abs_4")))
        report = [{"name": fn.name, "signature": str(i) * 64} for i, fn in enumerate(net.functions, 1)]
        for _ in range(2):
            renamed = rename_functions(net, report, entries, {"neg_abs_5"})[0]
            self.assertEqual([fn.name for fn in renamed.functions],
                             ["neg_abs_2", "neg_abs_3", "neg_abs_6", "neg_abs_7", "neg_abs_4"])

    def test_names_of_weight_encoding_are_taken_only_when_used(self):
        w = numpy_helper.from_array(np.diag(np.arange(1, 65, dtype="f")), "w")
        nodes = []
        for i, last in enumerate(("x", "b0", "b1")):
            nodes += [node("MatMul", [last, "w"], [f"a{i}"]), node("Relu", [f"a{i}"], ["y" if i == 2 else f"b{i}"])]
        model = graph(nodes, [w], shape=(2, 64))
        text, _, _, info = translate(model, "demo")
        signature = info["discovery"]["functions"][0]["signature"]
        rule = parse_net(text).recipes[0]
        for name in (rule.op, rule.args[0]):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "zajęta"):
                translate(model, "demo", names=read_names(names_file((signature, name))))
        self.named((self.a, rule.op))

    def test_a_name_never_moves_to_another_function(self):
        other = translate(branches(), "demo")[3]["discovery"]["functions"][0]["signature"]
        text, report = self.named((self.a, "moja"), (other, "obca", "Nie z tego modelu"))
        self.assertNotIn("obca", text)
        self.assertEqual(report["names"], {"applied": 1, "unused": [other]})
        with self.assertRaisesRegex(ValueError, "Żadna sygnatura"):
            self.named((other, "obca"))

    def test_an_unchanged_template_gives_the_same_program(self):
        raw = names_template(self.functions).encode()
        text = translate(self.model, "demo", names=read_names(raw))[0]
        self.assertEqual(text, self.text)
        # Szablon z programu z nazwami zachowuje pracę wykonaną wcześniej.
        _, report = self.named((self.a, "moja", "Mój opis"))
        entries = read_names(names_template(report["functions"]).encode())
        self.assertEqual(entries[self.a], ("moja", "Mój opis"))
        self.assertEqual(len(entries), len(self.functions))
        # Wpisy dla innych modeli też zostają, więc jeden plik może rosnąć.
        earlier = {"0" * 64: ("obca", "Z innego modelu"), self.a: ("stara", "")}
        entries = read_names(names_template(report["functions"], earlier).encode())
        self.assertEqual(entries["0" * 64], ("obca", "Z innego modelu"))
        self.assertEqual(entries[self.a], ("moja", "Mój opis"))
        self.assertEqual(len(entries), len(self.functions) + 1)
        with self.assertRaisesRegex(ValueError, "nie ma funkcji do nazwania"):
            names_template([])

    def test_a_generated_name_from_the_template_is_always_accepted(self):
        # Waga matmul_relu zajmuje pierwszą nazwę, a jej trzecia część dostaje nazwę matmul_relu_2.
        w = np.where(np.tri(64, dtype=bool), 1, -1).astype("f")
        w[0, 0] = .125
        nodes = []
        for i, last in enumerate(("x", "b0", "b1")):
            nodes += [node("MatMul", [last, "matmul_relu"], [f"a{i}"]),
                      node("Relu", [f"a{i}"], ["y" if i == 2 else f"b{i}"])]
        model = graph(nodes, [numpy_helper.from_array(w, "matmul_relu")], shape=(2, 64))
        text, blobs, _, info = translate(model, "demo")
        functions = info["discovery"]["functions"]
        self.assertIn(functions[0]["name"], parse_net(text).recipes[0].args)
        again = translate(model, "demo", names=read_names(names_template(functions).encode()))
        self.assertEqual(again[:2], (text, blobs))

    def test_a_large_template_can_be_read_again(self):
        entries = {f"{i:064x}": (f"m{i}", "") for i in range(9000)}
        raw = json.dumps({"version": 1, "functions": [
            {"signature": s, "name": n} for s, (n, _) in entries.items()]}, separators=(",", ":")).encode()
        self.assertLess(len(raw), MAX_NAMES_BYTES)
        written = names_template(self.functions, entries).encode()
        self.assertLessEqual(len(written), MAX_NAMES_BYTES)
        self.assertEqual({s: e for s, e in read_names(written).items() if s in entries}, entries)
        entries = {s: (n, "ż" * 100) for s, (n, _) in entries.items()}
        with self.assertRaisesRegex(ValueError, "1 MiB"):
            names_template(self.functions, entries)

    def test_a_description_cannot_add_code(self):
        for text in ("raz\nfn zla(", "raz\rdwa", "raz\u2028dwa", "raz\x00", "raz\u202edwa", "x" * 2001):
            with self.subTest(text=ascii(text[:12])), self.assertRaisesRegex(ValueError, "Wpis 1.*opis"):
                read_names(names_file((self.a, "moja", text)))
        text, _ = self.named((self.a, "moja", 'Tekst */ // # " } fn moja( \\n 100% żółć 🙂'))
        self.assertEqual(len(parse_net(text).functions), len(self.functions))

    def test_messages_say_what_to_correct(self):
        text, _ = self.named((self.a, "moja", "\u00a0Mnoży\twejście z\u202fwagami w\u00a0warstwie.\n"))
        self.assertIn("Mnoży wejście z wagami w warstwie.\n", text)
        good = names_file((self.a, "moja")).decode()
        for raw, message in (
                (names_file((self.a, "moja", "ab\u200dc")), r"znak U\+200D na pozycji 3"),
                (names_file((self.a, "moja", "x" * 2001)), "ponad 2000 znaków"),
                (good.replace(", ", "\n", 1).encode(), "wiersz 2, znak 1"),
                (good.encode("utf-16"), "UTF-8"), (b"[" * 100000, "poziomów"),
                (good.replace("1", "1" * 5000, 1).encode(), '"version": 1')):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                read_names(raw)

    def test_damaged_files_are_refused(self):
        good = {"signature": self.a, "name": "moja"}
        for functions in ([], {}, [1], [{"name": "moja"}], [{**good, "opis": "x"}], [{**good, "name": 1}],
                          [{**good, "description": None}], [good, {**good, "name": "inna"}],
                          [{**good, "signature": self.a[:-1]}], [{**good, "signature": self.a.upper() + "\n"}],
                          *([{**good, "name": name}] for name in
                            ("", "1a", "a b", "a.b", "a-b", "żółć", "let", "net", "return", "a\n", "a" * 81))):
            with self.subTest(functions=str(functions)[-60:]), self.assertRaises(ValueError):
                read_names(json.dumps({"version": 1, "functions": functions}).encode())
        entry = json.dumps(good)
        for raw in (b"", b"\xff", b"[]", b"{", b"[" * 100000, b'{"functions": [' + entry.encode() + b"]}",
                    f'{{"version": true, "functions": [{entry}]}}'.encode(),
                    f'{{"version": 2, "functions": [{entry}]}}'.encode(),
                    f'{{"version": 1, "functions": [{entry}], "functions": [{entry}]}}'.encode(),
                    f'{{"version": 1, "functions": [{entry[:-1]}, "name": "inna"}}]}}'.encode()):
            with self.subTest(raw=raw[:40]), self.assertRaises(ValueError):
                read_names(raw)
        self.assertEqual(read_names(b"\xef\xbb\xbf" + names_file((self.a, "moja"))), {self.a: ("moja", "")})


class NamesCommand(unittest.TestCase):
    setUp = test_net_cli.NetCommands.setUp
    cli = test_net_cli.NetCommands.cli
    convert = test_net_cli.NetCommands.convert

    def test_template_edit_convert_and_build(self):
        self.model.write_bytes(two_functions().SerializeToString())
        names = self.root / "nazwy.json"
        said = self.cli("convert", self.model, "-o", self.file, "--names-template", names)
        self.assertIn("a potem podaj go w --names", said)
        data = json.loads(names.read_bytes())
        data["functions"][0].update(name="moja", description="Zażółć gęślą jaźń")
        names.write_text(json.dumps(data, ensure_ascii=False), "utf-8")

        again = self.root / "drugi" / self.file.name
        again.parent.mkdir()
        said = self.cli("convert", self.model, "-o", again, "--names", names)
        self.assertIn("fn moja", said)
        self.assertIn("# Opis (AIM go nie sprawdza): Zażółć gęślą jaźń\nfn moja(", again.read_text("utf-8"))
        report = json.loads(again.with_suffix(".report.json").read_bytes())
        self.assertEqual(report["discovery"]["names"]["file"], "nazwy.json")
        self.assertTrue(report["structure"]["exact"] and report["verification"]["exact"])
        for path in (self.file, again):
            self.cli("build", path)
        self.assertEqual(self.file.with_suffix(".onnx").read_bytes(), again.with_suffix(".onnx").read_bytes())
        self.cli("verify", again.with_suffix(".safetensors"), "--against", self.model)

    def test_refusals_leave_no_files(self):
        names = self.root / "nazwy.json"
        names.write_bytes(names_file(("0" * 64, "moja")))
        empty = self.root / "pusty.json"
        empty.write_bytes(b"")
        before = set(self.root.iterdir())
        for options, message in (
                (("--names", names), "Żadna sygnatura"), (("--names", empty), "poprawnym JSON"),
                (("--names", self.root / "brak.json"), "zwykłego pliku"),
                (("--flat", "--names", names), "--flat"), (("--multi", "--names", names), "--multi"),
                (("--flat", "--names-template", "a.json"), "--flat"),
                (("--multi", "--names-template", "a.json"), "--multi"),
                (("--names-template", self.root / "a.txt"), ".json"),
                (("--names-template", self.root / "brak" / "a.json"), "istniejącym katalogu"),
                (("--names-template", names), "już istnieje"),
                (("--names-template", self.root / "." / "kolory.report.json"), "taką samą nazwę")):
            with self.subTest(options=options[::2]):
                self.model.write_bytes(two_functions().SerializeToString())
                self.assertIn(message, self.convert(*options, code=2)["error"])
                self.assertEqual(set(self.root.iterdir()), before)

    def test_unused_entries_are_reported(self):
        self.model.write_bytes(two_functions().SerializeToString())
        first = self.root / "pierwszy.aim"
        self.cli("convert", self.model, "-o", first)
        signature = json.loads(first.with_suffix(".report.json").read_bytes())["discovery"]["functions"][0]["signature"]
        names = self.root / "nazwy.json"
        names.write_bytes(names_file((signature, "moja"), ("0" * 64, "obca")))
        said = self.cli("convert", self.model, "-o", self.file, "--names", names)
        self.assertIn("bez funkcji w tym modelu: 1", said)
        report = json.loads(self.file.with_suffix(".report.json").read_bytes())
        self.assertEqual(report["discovery"]["names"]["unused"], ["0" * 64])


if __name__ == "__main__":
    unittest.main()
