"""Samodzielna weryfikacja katalogu. python -m unittest tools.pages_compile_test"""
import unittest

import numpy as np

from aim_lang.net.syntax import _Parser, parse_net
from aim_lang.net.modules import Modules
from aim_lang.frames.program import ort_session
from tools.pages_compile import EXAMPLES, HIDDEN, TRAINED, _compile, _trained, compile_example, iter_examples


def read(name, data):
    session = ort_session(compile_example(name))
    result = session.run(None, {"input": np.frombuffer(data, np.uint8)})
    if len(result) > 1 and result[1].item():
        raise ValueError(f"status {result[1].item()}")
    return result[0].tobytes()


class PagesModels(unittest.TestCase):
    def test_complete_portable_catalogue(self):
        names = list(iter_examples())
        every = {p.relative_to(EXAMPLES).as_posix() for p in EXAMPLES.rglob("*.aim") if p.is_file()}
        self.assertEqual(names, sorted(set(names)))
        self.assertLessEqual(set(names), every)
        self.assertTrue(names)
        # Poza katalogiem zostają programy net i pliki z opisanym powodem.
        self.assertLessEqual(set(HIDDEN), every)
        self.assertTrue(all(HIDDEN.values()))
        for name in sorted(every - set(names)):
            with self.subTest(name=name):
                if name not in HIDDEN:
                    self.assertTrue(name.startswith("net/"))
                    text = (EXAMPLES / name).read_text("utf-8-sig")
                    if _Parser(text).token == "fn":
                        _Parser(text).module()
                    else:
                        parse_net(text, Modules(EXAMPLES / name))
                with self.assertRaises(ValueError):
                    compile_example(name)
        for name in names:
            with self.subTest(name=name):
                session = ort_session(compile_example(name))
                self.assertEqual(session.get_inputs()[0].name, "input")
                self.assertTrue(session.get_outputs())
        for bad in ("../aim.py", "hello.onnx", "examples/hello.aim", r"lab2\fields.aim"):
            with self.assertRaises(ValueError):
                compile_example(bad)

    def test_trained_graph_matches_current_training(self):
        for name in TRAINED:
            with self.subTest(name=name):
                cached = _trained(name)
                if cached is not None:
                    self.assertEqual(cached, _compile(name))

    def test_sort_reads_user_bytes(self):
        name = "sort.aim"
        for data in (b"", bytes([255, 3, 0, 0]), bytes(range(7, -1, -1))):
            self.assertEqual(read(name, data), (" ".join(map(str, sorted(data))) + "\n").encode())
        with self.assertRaisesRegex(ValueError, "status 1"):
            read(name, bytes(9))

    def test_digit_policies(self):
        blank = bytes(64)
        self.assertEqual(read("digits/reader.aim", blank), b"BLANK\n")
        self.assertEqual(read("digits/reader.aim", blank[:-1] + b"\x11"), b"INVALID\n")
        query = blank + b"\xff"
        stream = query + blank + b"\x01" + query
        before, after = read("digits/adaptive.aim", stream).splitlines()
        self.assertNotEqual(before, after)
        self.assertEqual(read("digits/adaptive.aim", query), before + b"\n")

    def test_modules_and_training_examples_have_real_input(self):
        from examples.symbols.prepare import draw
        import random

        for name in ("symbols/reader.aim", "symbols/improve.aim"):
            data = b"".join(draw(label, 3, 3, random.Random(99)) for label in range(3))
            self.assertEqual(read(name, data).decode(), "+\n−\n×\n")
        data = bytes([0, 128, 255])
        self.assertEqual(read("tuning/read.aim", data), b"010")
        self.assertEqual(read("modules/reader.aim", bytes([230, 32, 55])), b"2\n")
