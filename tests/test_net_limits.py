"""Większe limity programu net działają tylko po jawnym podaniu, także dla gotowych plików."""

from argparse import ArgumentTypeError
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile
import tracemalloc
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper
from safetensors.numpy import save

import aim
from aim_lang.net.build import build_net, expand_functions, validate_model
from aim_lang.net.convert import read_limited, reference
from aim_lang.net.limits import DEFAULT, MAX_STEPS, MAX_WEIGHTS, MIB, Limits, steps_value, weights_value
from aim_lang.net.syntax import parse_net


# 17 MiB bajtów to więcej niż 16 777 216 liczb, czyli domyślny limit jednego tensora.
ROWS = 17 * MIB


class Output(io.StringIO):
    def reconfigure(self, **kwargs):
        pass


def chain(steps):
    body = " ".join(f"let v{i + 1} = neg(v{i})" for i in range(steps))
    return f"opset 17 ir 8 net n(v0: [f32; 1]) -> [f32; 1] {{ {body} return v{steps} }}"


def tower(levels):
    text = "opset 17 ir 8 fn k0(v0: [f32]) -> [f32] { let v1 = neg(v0) let v2 = neg(v1) return v2 }"
    for i in range(1, levels):
        text += (f" fn k{i}(v0: [f32]) -> [f32] {{ let v1 = k{i - 1}(v0) let v2 = k{i - 1}(v1) return v2 }}")
    return text + f" net n(x: [f32]) -> [f32] {{ let y = k{levels - 1}(x) return y }}"


def weighted(shape, arrays, declaration="", dtype="f32"):
    raw = save(arrays)
    source = (f'opset 17 ir 8 weights "w.safetensors" sha256 "{sha256(raw).hexdigest()}" '
              f"weight w: [{dtype}; {', '.join(map(str, shape))}]{declaration} "
              f"net n(x: [f32; 1, {shape[0]}]) -> [f32; 1, {shape[1]}] {{ let y = x @ w return y }}")
    return parse_net(source), {"w.safetensors": raw}


class LimitValues(unittest.TestCase):
    def test_defaults_stay_at_the_23_0_values(self):
        self.assertEqual((DEFAULT.bytes, DEFAULT.elements, DEFAULT.steps), (64 << 20, 16 << 20, 2048))

    def test_accept_only_explicit_units_and_supported_range(self):
        self.assertEqual(weights_value("64MiB"), DEFAULT.bytes)
        self.assertEqual(weights_value("1GiB"), 1 << 30)
        self.assertEqual(weights_value("2047MiB"), MAX_WEIGHTS)
        for text in ("", "512", "512MB", "0.5GiB", "-1GiB", "63MiB", "2GiB", "2048MiB", "1 GiB", "1GiB\n", "٩٩٩MiB"):
            with self.subTest(text=text), self.assertRaises(ArgumentTypeError):
                weights_value(text)
        self.assertEqual((steps_value("2048"), steps_value("65536")), (2048, MAX_STEPS))
        for text in ("", "2047", "65537", "1e4", "+4096", "4096\n"):
            with self.subTest(text=text), self.assertRaises(ArgumentTypeError):
                steps_value(text)

    def test_messages_give_the_size_and_name_the_option_only_when_it_can_help(self):
        self.assertRegex(str(DEFAULT.weights_error("Za duża", 64 * MIB + 1)), "65 MiB.*64 MiB.*--max-weights")
        self.assertNotIn("--max-weights", str(DEFAULT.weights_error("Za duża", 1 << 31)))
        self.assertNotIn("--max-weights", str(Limits(MAX_WEIGHTS).weights_error("Za duża")))
        self.assertRegex(str(DEFAULT.steps_error("Za dużo", 2049)), "2049.*2048.*--max-steps")
        self.assertNotIn("--max-steps", str(DEFAULT.steps_error("Za dużo", MAX_STEPS + 1)))

    def test_suggested_value_is_accepted_and_large_enough(self):
        for limits in (DEFAULT, Limits(1 << 30, 32768), Limits(1500 * MIB)):
            for need in (None, limits.bytes + 1, 1700 * MIB, MAX_WEIGHTS):
                if need is not None and need <= limits.bytes:
                    continue
                value = weights_value(str(limits.weights_error("Za duża", need)).split()[-1].rstrip("."))
                self.assertGreater(value, limits.bytes)
                self.assertGreaterEqual(value, need or 0)
            for need in (limits.steps + 1, MAX_STEPS):
                value = steps_value(str(limits.steps_error("Za dużo", need)).split()[-1].rstrip("."))
                self.assertGreaterEqual(value, need)


class LimitChecks(unittest.TestCase):
    def test_steps_boundary_and_explicit_increase(self):
        self.assertEqual(len(build_net(parse_net(chain(2048)), {}).graph.node), 2048)
        net = parse_net(chain(2049))
        with self.assertRaisesRegex(ValueError, "2049.*--max-steps"):
            build_net(net, {})
        with self.assertRaisesRegex(ValueError, "3000"):
            build_net(parse_net(chain(3001)), {}, Limits(steps=3000))
        model = build_net(net, {}, Limits(steps=2049))
        self.assertEqual(len(model.graph.node), 2049)
        with self.assertRaisesRegex(ValueError, "2049.*--max-steps"):
            validate_model(model)

    def test_doubling_functions_are_refused_before_expansion_at_the_highest_limit(self):
        highest = Limits(MAX_WEIGHTS, MAX_STEPS)
        self.assertEqual(len(expand_functions(parse_net(tower(12)), limits=Limits(steps=4096))), 4096)
        with self.assertRaisesRegex(ValueError, "najwyżej 65536"):
            expand_functions(parse_net(tower(64)), limits=highest)

    def test_tensor_total_and_file_use_the_same_limit(self):
        array = np.ones((16, 16), np.float32)
        net, files = weighted(array.shape, {"w": array})
        with self.assertRaisesRegex(ValueError, "tensor 'w'.*--max-weights"):
            build_net(net, files, Limits(bytes=1023))
        with self.assertRaisesRegex(ValueError, "Za duży plik 'w.safetensors'"):
            build_net(net, files, Limits(bytes=1024))
        with self.assertRaisesRegex(ValueError, "Za duża sieć AIM"):
            build_net(net, files, Limits(bytes=len(files["w.safetensors"])))
        self.assertTrue(build_net(net, files, Limits(bytes=2048)).graph.node)

    def test_small_file_cannot_restore_a_matrix_above_the_limit(self):
        digest = "0" * 64
        shape = (8192, 4096)
        parts = {"a": np.ones((8192, 1), np.float32), "b": np.ones((1, 4096), np.float32)}
        net, files = weighted(shape, parts, f' = outer(a, b, digest="{digest}")')
        with self.assertRaisesRegex(ValueError, "--max-weights"):
            build_net(net, files)
        self.assertLess(len(files["w.safetensors"]), MIB)

    def test_raised_limit_restores_a_larger_outer_product(self):
        shape = (4097, 4096)
        parts = {"a": np.ones((4097,), np.float32), "b": np.ones((4096,), np.float32)}
        digest = sha256(np.ones(shape, np.float32)).hexdigest()
        net, files = weighted(shape, parts, f' = outer(a, b, digest="{digest}")')
        with self.assertRaisesRegex(ValueError, "65 MiB.*--max-weights"):
            build_net(net, files)
        self.assertEqual(tuple(build_net(net, files, Limits(80 * MIB)).graph.initializer[0].dims), shape)

    def test_weight_used_twice_is_counted_twice(self):
        raw = save({"w": np.ones((16, 16), np.float32)})
        net = parse_net(f'''opset 17 ir 8 weights "w.safetensors" sha256 "{sha256(raw).hexdigest()}"
            weight w: [f32; 16, 16]
            net n(x: [f32; 1, 16]) -> [f32; 1, 16] {{
              let c = constant(w) let y = x @ w let z = y @ c return z }}''')
        files = {"w.safetensors": raw}
        with patch("aim_lang.net.build.helper.make_graph") as assemble, \
                self.assertRaisesRegex(ValueError, "Za duża sieć AIM"):
            build_net(net, files, Limits(bytes=2000))
        assemble.assert_not_called()
        self.assertTrue(build_net(net, files, Limits(bytes=4096)).graph.node)

    def test_huge_dimensions_give_a_short_message(self):
        shape = ", ".join(["9223372036854775807"] * 16)
        net = parse_net(f"opset 17 ir 8 net n(x: [f32; {shape}]) -> [f32; {shape}] {{ let y = neg(x) return y }}")
        with self.assertRaisesRegex(ValueError, "Zbyt duży tensor") as error:
            build_net(net, {})
        self.assertLess(len(str(error.exception)), 200)

    def test_external_weights_need_the_same_explicit_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "m.onnx"
            weight = numpy_helper.from_array(np.ones((16, 16), np.float32), "w")
            graph = helper.make_graph([helper.make_node("MatMul", ["x", "w"], ["y"])], "g",
                                      [helper.make_tensor_value_info("x", T.FLOAT, [1, 16])],
                                      [helper.make_tensor_value_info("y", T.FLOAT, [1, 16])], [weight])
            onnx.save(helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)]), path,
                      save_as_external_data=True, location="w.bin", size_threshold=0)
            with self.assertRaisesRegex(ValueError, "w.bin.*--max-weights"):
                reference(path, Limits(bytes=1023))
            with self.assertRaisesRegex(ValueError, "zewnętrzne wagi.*--max-weights"):
                reference(path, Limits(bytes=1100))
            self.assertEqual(len(reference(path, Limits(bytes=4096))[1].graph.initializer), 1)


class LimitCommands(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def cli(self, *args, code=0):
        out, err = Output(), Output()
        with patch.object(sys, "argv", ["aim", *map(str, args)]), \
                redirect_stdout(out), redirect_stderr(err):
            try:
                aim.main()
                result = 0
            except SystemExit as exc:
                result = exc.code or 0
        text = out.getvalue() + err.getvalue()
        self.assertEqual(result, code, (args, text))
        return text

    def test_every_net_command_needs_the_option_for_a_large_table(self):
        table = np.arange(ROWS, dtype=np.uint8).reshape(ROWS, 1)
        graph = helper.make_graph([helper.make_node("Gather", ["w", "x"], ["y"])], "tabela",
                                  [helper.make_tensor_value_info("x", T.INT64, [2])],
                                  [helper.make_tensor_value_info("y", T.UINT8, [2, 1])],
                                  [numpy_helper.from_array(table, "w")])
        model, program = self.root / "duzy.onnx", self.root / "kod.aim"
        model.write_bytes(helper.make_model(graph, ir_version=8, opset_imports=[
            helper.make_opsetid("", 17)]).SerializeToString())
        cases = self.root / "proby.npy"
        np.save(cases, np.array([[0, 1], [ROWS - 2, ROWS - 1]], np.int64))
        allow = ("--max-weights", "68MiB")
        convert = ("convert", model, "-o", program, "--cases", cases)
        self.assertRegex(self.cli(*convert, code=2), "68 MiB.*64 MiB.*--max-weights")
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["duzy.onnx", "proby.npy"])
        self.cli(*convert, *allow)
        for args, code in ((("check", program), 1), (("build", program), 1),
                           (("verify", program, "--against", model, "--cases", cases), 2)):
            with self.subTest(command=args[0]):
                self.assertIn("--max-weights", self.cli(*args, code=code))
                self.cli(*args, *allow)
        for suffix in (".aim", ".safetensors", ".onnx"):
            built = program.with_suffix(suffix)
            with self.subTest(built=suffix):
                run = ("run", built, "--tensor", f"[3, {ROWS - 1}]")
                self.assertIn("--max-weights", self.cli(*run, code=1))
                self.assertEqual(json.loads(self.cli(*run, *allow)), [[3], [255]])
                self.assertIn("--max-weights", self.cli("inspect", built, code=1))
                self.assertIn("Gather", self.cli("inspect", built, *allow))

    def test_steps_option_in_commands(self):
        path = self.root / "dlugi.aim"
        path.write_text(chain(2049), encoding="utf-8")
        self.assertRegex(self.cli("build", path, code=1), "2049.*--max-steps")
        self.assertEqual([p.name for p in self.root.iterdir()], ["dlugi.aim"])
        self.assertIn("operacje: 2049", self.cli("check", path, "--max-steps", "2049"))

    def test_compiled_program_size_and_code_limits(self):
        path = self.root / "p.safetensors"
        with path.open("wb") as stream:
            stream.truncate(2 * DEFAULT.bytes + 1)
        self.assertIn("co najmniej 65 MiB", self.cli("run", path, "--tensor", "[1]", code=1))
        with patch("aim_lang.net.cli.LIMIT", 100):
            source = np.frombuffer(chain(1).encode() + b" " * 200, np.uint8)
            path.write_bytes(save({"aim.source": source}))
            self.assertIn("Kod programu", self.cli("run", path, "--tensor", "[1]", "--max-weights", "2047MiB", code=1))
        self.assertIn("Neg", self.cli("inspect", path))

    def test_large_limit_does_not_reserve_memory_for_a_small_file(self):
        path = self.root / "maly.bin"
        path.write_bytes(b"abc")
        tracemalloc.start()
        try:
            self.assertEqual(read_limited(path, 64 * MIB), b"abc")
            self.assertLess(tracemalloc.get_traced_memory()[1], MIB)
        finally:
            tracemalloc.stop()
        self.assertEqual(read_limited(path, 3), b"abc")
        with self.assertRaisesRegex(ValueError, "do 2 B"):
            read_limited(path, 2)

    def test_file_that_grows_while_being_read_is_refused(self):
        path = self.root / "rosnie.bin"
        path.write_bytes(b"abc")
        before = path.stat()
        path.write_bytes(b"abcd")
        with patch.object(Path, "is_file", return_value=True), patch.object(Path, "stat", return_value=before):
            with self.assertRaisesRegex(ValueError, "urósł"):
                read_limited(path, 10)

    def test_inspect_recognizes_a_program_with_a_long_header(self):
        path = self.root / "p.safetensors"
        header = json.dumps({"aim.source": {"dtype": "U8", "shape": [0], "data_offsets": [0, 0]},
                             "__metadata__": {"x": "x" * MIB}}, separators=(",", ":")).encode()
        path.write_bytes(len(header).to_bytes(8, "little") + header)
        self.assertNotIn("tylko programów net", self.cli("inspect", path, "--max-steps", "4096", code=1))

    def test_wrong_path_and_missing_tensor_are_named(self):
        for command, name in (("check", "brak.aim"), ("build", "brak.aim"), ("inspect", "brak.onnx")):
            with self.subTest(command=command):
                self.assertIn("brak.", self.cli(command, self.root / name, "--max-weights", "1GiB", code=1))
        path = self.root / "krotki.aim"
        path.write_text(chain(1), encoding="utf-8")
        self.assertIn("--tensor", self.cli("run", path, "--max-steps", "4096", code=1))

    def test_options_are_refused_where_they_would_do_nothing(self):
        plain = self.root / "zwykly.aim"
        plain.write_text('program p { print "a" }', encoding="utf-8")
        for command in ("check", "build", "verify", "inspect"):
            with self.subTest(command=command):
                self.assertIn("tylko programów net", self.cli(command, plain, "--max-weights", "1GiB", code=1))
        model = Path(__file__).resolve().parents[1] / "examples/models/color.onnx"
        target = self.root / "multi.aim"
        self.assertIn("nie dotyczą trybu multi",
                      self.cli("convert", model, "--multi", "-o", target, "--max-steps", "4096", code=2))
        self.cli("convert", model, "--multi", "-o", target)
        self.assertIn("nie dotyczą trybu multi", self.cli("check", target, "--max-weights", "1GiB", code=1))


if __name__ == "__main__":
    unittest.main()
