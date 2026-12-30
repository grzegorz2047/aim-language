"""Scenariusze od ONNX do samodzielnych produktów i lokalizacji błędu."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile
from tokenize import TokenError
import unittest
from unittest.mock import patch

import numpy as np
from onnx import TensorProto, helper, numpy_helper

import aim
from aim_lang.net.cli import _losses, _write_new
from aim_lang.net.convert import read_limited


class Output(io.StringIO):
    def reconfigure(self, **kwargs):
        pass


class NetCommands(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.file = self.root / "kolory.aim"
        self.model = self.root / "źródło.onnx"
        self.model.write_bytes((Path(__file__).resolve().parents[1] / "examples/models/color.onnx").read_bytes())

    def cli(self, *args, code=0):
        out, err = Output(), Output()
        argv = ["aim", *map(str, args)]
        with patch.object(sys, "argv", argv), redirect_stdout(out), redirect_stderr(err):
            with self.assertRaises(SystemExit) as result:
                aim.main()
        self.assertEqual(result.exception.code, code, (argv, out.getvalue(), err.getvalue()))
        return json.loads(out.getvalue()) if "--json" in args else out.getvalue() + err.getvalue()

    def convert(self, *args, code=0):
        return self.cli("convert", self.model, "-o", self.file, "--json", *args, code=code)

    def comparison_commands(self):
        return (("convert", self.model, "-o", self.file),
                ("verify", self.model, "--against", self.model))

    def assert_files(self, report, data):
        self.assertEqual(report["files"], {
            name: {"sha256": sha256(raw).hexdigest(), "bytes": len(raw)}
            for name, raw in data.items()
        })
        self.assertEqual(report["program_bytes"], sum(map(len, data.values())))

    def test_verify_uses_the_bytes_that_were_read(self):
        converted = self.convert()
        self.cli("build", self.file)
        # BOM i komentarz znikają przy parsowaniu. Raport ma identyfikować źródło na dysku.
        self.file.write_bytes(b"\xef\xbb\xbf# OK\r\n" + self.file.read_bytes())
        paths = {self.file: [self.file, self.file.with_suffix(".weights.safetensors")]}
        for ext in (".safetensors", ".onnx"):
            artifact = self.file.with_suffix(ext)
            paths[artifact] = [artifact]
        for source, inputs in paths.items():
            saved = {p.name: p.read_bytes() for p in inputs}

            def swap(path, *args):
                raw = read_limited(path, *args)
                if path in inputs:
                    path.write_bytes(b"changed after read")
                return raw

            with self.subTest(source=source.name), patch("aim_lang.net.cli.read_limited", swap), \
                    patch("aim_lang.net.convert.read_limited", swap):
                result = self.cli("verify", source, "--against", self.model, "--json")
                self.assertTrue(result["ok"])
                self.assert_files(result, saved)
                for p in inputs:
                    self.assertNotEqual(p.read_bytes(), saved[p.name])
                if source == self.file:
                    self.assertNotEqual(result["files"], converted["files"])

    def test_verify_identifies_external_onnx_files_including_unused_bytes(self):
        # Dwa tensory współdzielą jeden plik, każde odwołanie ma własny zakres.
        def tensor(name, offset):
            t = TensorProto(name=name, data_type=TensorProto.FLOAT, dims=[1, 2],
                            data_location=TensorProto.EXTERNAL)
            for k, v in (("location", "dane/w.bin"), ("offset", str(offset)), ("length", "8")):
                t.external_data.add(key=k, value=v)
            return t

        x, y = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 2]) for n in "xy"]
        nodes = [helper.make_node("Add", ["x", "a"], ["h"]),
                 helper.make_node("Add", ["h", "b"], ["y"])]
        graph = helper.make_graph(nodes, "external", [x], [y], [tensor("a", 4), tensor("b", 12)])
        raw = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)],
                                ir_version=8).SerializeToString()
        self.model.write_bytes(raw)
        candidate = self.root / "kopie" / "test.onnx"
        for p in (self.model, candidate):
            (p.parent / "dane").mkdir(parents=True)
            p.write_bytes(raw)
            (p.parent / "dane/w.bin").write_bytes(b"abcd" + np.ones(4, np.float32).tobytes())
        sidecar = candidate.parent / "dane/w.bin"
        for value, code in ((1, 0), (2, 1)):
            data = b"efgh" + np.full(4, value, np.float32).tobytes()
            sidecar.write_bytes(data)
            result = self.cli("verify", candidate, "--against", self.model, "--json", code=code)
            self.assert_files(result, {candidate.name: raw, "dane/w.bin": data})
            self.assertNotEqual(result["files"]["dane/w.bin"]["sha256"],
                                result["reference"]["external"]["dane/w.bin"])
            self.assertEqual(result["ok"], code == 0)

    def test_strict_roundtrip_and_first_edit(self):
        data = self.root / "test.npy"
        np.save(data, np.array([[[255, 0, 0]], [[0, 0, 255]]], np.float32))
        report = self.convert("--strict", "--cases", data)
        self.assertEqual(report, json.loads(self.file.with_suffix(".report.json").read_bytes()))
        self.assertEqual(report["native_ops"], 3)
        self.assertEqual(report["structure"]["layers"], [True] * 3)
        self.assertEqual(report["verification"]["user_cases"], 2)
        self.assertEqual(report["verification"]["generated_cases"], 0)
        self.assertTrue(report["verification"]["exact"])
        self.assertNotIn("warning", report)
        self.assertIn("OK", self.cli("check", self.file))
        text = self.file.read_text("utf-8")
        self.file.write_text(text.replace("relu(", "identity("), "utf-8")
        proof = self.cli("verify", self.file, "--against", self.model, "--json", code=1)
        self.assertNotEqual(proof["files"][self.file.name], report["files"][self.file.name])
        self.assertEqual(proof["verification"]["first_mismatch"]["layer"], 1)
        self.assertEqual(proof["structure"]["first_mismatch"]["reason"], "operator")
        self.assertFalse(proof["ok"])
        self.file.write_text(text.replace("let active = relu(hidden)", "")
                            .replace("gemm(active,", "gemm(hidden,"), "utf-8")
        proof = self.cli("verify", self.file, "--against", self.model, "--json", code=1)
        self.assertFalse(proof["verification"]["layers_compared"])
        self.assertFalse(proof["verification"]["final"]["exact"])
        self.assertNotIn("output", self.cli("run", self.file, "--tensor", "[1,2,3]", "--json", code=1))
        self.cli("run", self.file, "--tensor", "[[true,2,3]]", "--json", code=1)

    def test_conversion_shows_the_suggestion_only_in_the_report_and_terminal(self):
        from tests.test_net_discover25 import branches

        self.model.write_bytes(branches().SerializeToString())
        console = self.cli("convert", self.model, "-o", self.file)
        self.assertIn("Struktura funkcji sugeruje nazwę matmul_silu.", console)
        self.assertIn("fn matmul_sigmoid_mul(", self.file.read_text("utf-8"))
        report = json.loads(self.file.with_suffix(".report.json").read_bytes())
        fn, = report["discovery"]["functions"]
        self.assertEqual((fn["suggested_name"], fn["suggestion_source"]), ("matmul_silu", "structure"))

    def test_discovered_function_roundtrip_and_edit_across_calls(self):
        example = Path(__file__).resolve().parents[1] / "examples/lab2/fields.batch4.onnx"
        self.model.write_bytes(example.read_bytes())
        report = self.convert()
        self.assertEqual(report, json.loads(self.file.with_suffix(".report.json").read_bytes()))
        fn, = report["discovery"]["functions"]
        text = self.file.read_text("utf-8")
        self.assertIn(f"fn {fn['name']}(", text)
        self.assertIn("funkcje fn: 1", self.cli("check", self.file))
        flat = self.root / "plaski.aim"
        plain = self.cli("convert", self.model, "--flat", "-o", flat, "--json")
        self.assertFalse(plain["discovery"]["enabled"])
        self.assertNotIn("fn ", flat.read_text("utf-8"))
        self.cli("build", self.file)
        for source in (flat, self.file.with_suffix(".onnx"), self.file.with_suffix(".safetensors")):
            with self.subTest(source=source.name):
                self.assertTrue(self.cli("verify", source, "--against", self.model, "--json")["ok"])

        # Zmieniamy wyłącznie ReLU wewnątrz fn. Po rozwinięciu zmienią się cztery warstwy.
        self.file.write_text(text.replace(" = relu(", " = identity(", 1), "utf-8")
        proof = self.cli("verify", self.file, "--against", self.model, "--json", code=1)
        changed = [i for i, same in enumerate(proof["structure"]["layers"]) if not same]
        self.assertEqual(changed, [3, 5, 7, 9])
        self.assertEqual(proof["structure"]["first_mismatch"]["layer"], 3)
        self.assertEqual(proof["verification"]["first_mismatch"]["layer"], 3)

    def test_handwritten_cast_and_matrix_product(self):
        example = Path(__file__).resolve().parents[1] / "examples/net/energia.aim"
        source = self.root / "energia.aim"
        source.write_bytes(example.read_bytes())
        self.cli("build", source)
        model = source.with_suffix(".onnx")
        report = self.cli("convert", model, "--strict", "--json")
        self.assertTrue(report["structure"]["exact"])
        decompiled = self.root / "energia-net.aim"
        self.assertIn("f32(pomiar)", decompiled.read_text("utf-8"))
        output = self.cli("run", decompiled, "--tensor", "[[3,4,0]]", "--json")
        self.assertEqual(output["output"], [[25.0]])
        for invalid in ("[[3,4,0.5]]", "[[3,4,256]]", "[[3,4,-1]]"):
            self.cli("run", decompiled, "--tensor", invalid, "--json", code=1)

    def test_run_rejects_output_inconsistent_with_port(self):
        source = Path(__file__).resolve().parents[1] / "examples/net/energia.aim"
        for result in (np.zeros((1, 2), np.float32), np.zeros((1, 1), np.float64)):
            with self.subTest(shape=result.shape, dtype=result.dtype), patch("aim_lang.net.cli.make_session") as make:
                make.return_value.run.return_value = [result]
                report = self.cli("run", source, "--tensor", "[[3,4,0]]", "--json", code=1)
                self.assertFalse(report["ok"])
                self.assertNotIn("output", report)
                self.assertIn("wynik", report["error"].lower())

    def test_hybrid_detached_from_source_and_dependencies(self):
        def tensor(name):
            return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 1, 1, 2])

        nodes = [helper.make_node("Conv", ["x", "k"], ["z"]),
                 helper.make_node("Relu", ["z"], ["out"])]
        kernel = numpy_helper.from_array(np.array([[[[-2]]]], np.float32), "k")
        graph = helper.make_graph(nodes, "tiny", [tensor("x")], [tensor("out")], [kernel])
        self.model.write_bytes(helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8).SerializeToString())
        self.assertFalse(self.convert("--strict", code=2)["ok"])
        self.assertEqual(list(self.root.iterdir()), [self.model])
        report = self.convert()
        self.assertEqual(report["mode"], "hybrid")
        self.assertIn("warning", report)
        self.assertEqual(report["native_weights_bytes"], 0)
        proof = self.cli("verify", self.file, "--against", self.model, "--json")
        self.assertEqual(proof["files"], report["files"])
        self.assert_files(proof, {p.name: p.read_bytes() for p in (
            self.file, self.file.with_suffix(".weights.safetensors"),
            self.root / report["fragments"][0]["file"])})
        self.model.unlink()
        part = self.root / report["fragments"][0]["file"]
        saved = part.read_bytes()
        part.write_bytes(saved + b"!")
        self.assertIn("SHA-256", self.cli("build", self.file, code=1))
        part.write_bytes(saved)
        self.cli("build", self.file)
        part.unlink()
        self.file.unlink()
        self.file.with_suffix(".weights.safetensors").unlink()
        for ext in (".safetensors", ".onnx"):
            artifact = self.file.with_suffix(ext)
            self.assertEqual(self.cli("inspect", artifact, "--json")["kind"], "net")
            output = self.cli("run", artifact, "--tensor", "[[[[-2,5]]]]", "--json")
            self.assertEqual(output["output"], [[[[4, 0]]]])
            artifact.unlink()

    def test_only_opset_with_a_number_starts_a_net_program(self):
        function = "fn opset(a: u8) { print a }\n"
        for text in ("opset (7)\n" + function, "opset\n(7)\n" + function,
                     "opset # komentarz 17\n(7)\n" + function):
            self.file.write_text(text, encoding="utf-8")
            out = Output()
            with self.subTest(text), patch.object(sys, "argv", ["aim", "check", str(self.file)]), \
                    redirect_stdout(out):
                aim.main()
                self.assertIn("OK: ", out.getvalue())
                self.assertNotIn("net", out.getvalue())
        net = "net a(x: [f32; 1]) -> [f32; 1] {\n let y = relu(x)\n return y\n}\n"
        for header in ("opset 17 ir 8\n", "\ufeff# wstęp\n\n// dalej\nopset // wersja\n\n17# x\nir 8\n"):
            self.file.write_text(header + net, encoding="utf-8")
            with self.subTest(header):
                self.assertIn("OK: net a", self.cli("check", self.file))

    def test_no_overwrites_or_partial_files(self):
        conflict = self.file.with_suffix(".report.json")
        conflict.write_bytes(b"old")
        self.assertFalse(self.convert(code=2)["ok"])
        self.assertEqual(conflict.read_bytes(), b"old")
        self.assertEqual(set(self.root.iterdir()), {self.model, conflict})
        # Drugi zapis zawodzi po otwarciu pierwszego.
        with self.assertRaises(OSError):
            _write_new({self.file: b"first", self.root / "missing" / "test": b"second"})
        self.assertFalse(self.file.exists())
        conflict.unlink()
        self.convert()
        self.file.with_suffix(".onnx").write_bytes(b"untouched")
        self.cli("build", self.file, code=1)
        self.assertEqual(self.file.with_suffix(".onnx").read_bytes(), b"untouched")
        self.assertFalse(self.file.with_suffix(".safetensors").exists())

    def test_refuse_constant_and_bad_cases(self):
        sample = self.root / "cases.npy"
        for x in (np.ones((2, 1, 3), np.float64), np.ones((1, 3), np.float32),
                  np.array([object()]), np.empty((0, 1, 3), np.float32)):
            np.save(sample, x)
            self.assertFalse(self.convert("--cases", sample, code=2)["ok"])
        self.assertFalse(self.file.exists())
        nodes = [helper.make_node("Sub", ["x", "x"], ["y"])]
        x, y = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1]) for name in "xy"]
        graph = helper.make_graph(nodes, "const", [x], [y])
        self.model.write_bytes(helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8).SerializeToString())
        self.assertTrue(self.convert(code=2)["verification"]["constant_reference"])
        self.assertEqual(set(self.root.iterdir()), {self.model, sample})

    def test_bad_numpy_header_reports_json_for_both_commands(self):
        sample = self.root / "cases.npy"
        np.save(sample, np.ones((2, 1, 3), dtype="<f4"))
        raw = sample.read_bytes()
        self.assertIn(b"<f4", raw)
        # W części wersji NumPy opis <04 zgłasza SyntaxError podczas czytania typu.
        sample.write_bytes(raw.replace(b"<f4", b"<04", 1))
        for args in self.comparison_commands():
            with self.subTest(command=args[0]):
                report = self.cli(*args, "--cases", sample, "--json", code=2)
                self.assertFalse(report["ok"])
                self.assertIn(".npy", report["error"])
        sample.write_bytes(raw)
        for failure in (SyntaxError(), TokenError("header", (1, 0)), MemoryError()):
            for args in self.comparison_commands():
                with self.subTest(command=args[0], error=type(failure).__name__), patch.object(
                        np.lib.format, "read_array_header_1_0", side_effect=failure):
                    report = self.cli(*args, "--cases", sample, "--json", code=2)
                    self.assertFalse(report["ok"])
                    self.assertRegex(report["error"].lower(), r"\.npy|pamię")
        self.assertEqual(set(self.root.iterdir()), {self.model, sample})

    def test_compare_memory_error_is_an_inconclusive_json_report(self):
        for args in self.comparison_commands():
            with self.subTest(command=args[0]), patch("aim_lang.net.cli.compare", side_effect=MemoryError):
                report = self.cli(*args, "--json", code=2)
                self.assertFalse(report["ok"])
                self.assertIn("pamię", report["error"].lower())
        self.assertEqual(set(self.root.iterdir()), {self.model})

    def test_convert_and_verify_report_renamed_ports_and_lost_metadata(self):
        def source(names, axis=1, **extra):
            x, y = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [2, 3]) for n in names]
            graph = helper.make_graph([helper.make_node("Softmax", [names[0]], [names[1]], axis=axis)], "g", [x], [y])
            model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)], **extra)
            self.model.write_bytes(model.SerializeToString())
            return model

        source(("input", "softmax"))
        output = self.cli("convert", self.model, "-o", self.root / "bez.aim")
        self.assertNotIn("Zmieniona nazwa", output)
        self.assertNotIn("metadane", output)

        model = source(("input.1", "softmax"), doc_string="opis", domain="firma", model_version=3)
        helper.set_model_props(model, {"names": "kot, pies"} | {f"k{i}\x1b": "v" for i in range(6)})
        self.model.write_bytes(model.SerializeToString())
        verify = ("verify", self.file, "--against", self.model)
        for command in (("convert", self.model, "-o", self.file), verify):
            output = self.cli(*command)
            self.assertIn("Zmieniona nazwa wejścia: 'input.1' → 'input_1'.", output)
            self.assertNotIn("nazwa wyjścia", output)
            self.assertIn("Brakujące lub inne metadane niż we wzorcu: names, k0", output)
            self.assertIn("i 5 innych", output)
            self.assertNotIn("\x1b", output)
        report = self.cli(*verify, "--json")
        self.assertTrue(report["ok"])
        self.assertEqual(report["renamed_ports"], {"input": {"reference": "input.1", "program": "input_1"}})
        self.assertEqual(report["missing_metadata"]["fields"], ["doc_string", "domain", "model_version"])
        saved = json.loads(self.file.with_suffix(".report.json").read_text("utf-8"))
        self.assertEqual(saved["missing_metadata"], report["missing_metadata"])

        # Ostrzeżenia są potrzebne także wtedy, gdy samo porównanie się nie powiedzie.
        source(("input.1", "softmax"), axis=0)
        output = self.cli(*verify, code=1)
        self.assertIn("Zmieniona nazwa wejścia: 'input.1' → 'input_1'.", output)

        model = source(("x", "y"))
        model.graph.metadata_props.add(key="a", value="1")
        port = model.graph.input[0]
        port.doc_string = "obraz"
        port.type.tensor_type.shape.dim[0].denotation = "DATA_BATCH"
        model.graph.output[0].metadata_props.add(key="b", value="2")
        self.model.write_bytes(model.SerializeToString())
        report = self.cli("convert", self.model, "-o", self.root / "opisy.aim", "--json")
        self.assertEqual(report["missing_metadata"], {"metadata_props": [], "fields": [
            "graph.metadata_props", "input.doc_string", "input.denotation", "output.metadata_props"]})

        same = self.cli("verify", self.model, "--against", self.model, "--json")
        self.assertEqual(same["renamed_ports"], {})
        self.assertEqual(same["missing_metadata"], {"metadata_props": [], "fields": []})

    def test_explicit_model_version_is_compared_by_presence(self):
        x, y = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1]) for n in "xy"]
        graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "g", [x], [y])

        def fields(*versions):
            models = [helper.make_model(graph, **({} if v is None else {"model_version": v})) for v in versions]
            self.assertEqual([m.HasField("model_version") for m in models], [v is not None for v in versions])
            return _losses(*models)["missing_metadata"]["fields"]

        for before, after in ((0, None), (0, 7), (3, None), (3, 0)):
            with self.subTest(before=before, after=after):
                self.assertEqual(fields(before, after), ["model_version"])
        for before, after in ((None, None), (0, 0), (3, 3), (None, 0)):
            with self.subTest(before=before, after=after):
                self.assertEqual(fields(before, after), [])

    def test_model_names_do_not_emit_terminal_controls(self):
        controls = "\x1b[2J\x07\r"
        x, y = [helper.make_tensor_value_info(n + controls, TensorProto.FLOAT, [1]) for n in "xy"]
        node = helper.make_node("Relu", [x.name], [y.name], name="warstwa" + controls)
        graph = helper.make_graph([node], "sieć" + controls, [x], [y])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)],
                                  ir_version=8, producer_name="AIM.net/23")
        self.model.write_bytes(model.SerializeToString())
        self.assertEqual(self.cli("inspect", self.model, "--json")["name"], graph.name)
        text = self.cli("inspect", self.model)
        self.assertIn("sieć", text)
        self.assertNotRegex(text, r"[\x1b\x07\r]")
        # Checker ONNX umieszcza w diagnostyce także nazwy pochodzące z pliku.
        model.graph.node[0].attribute.append(helper.make_attribute("wrong", 1))
        self.model.write_bytes(model.SerializeToString())
        for args in self.comparison_commands():
            with self.subTest(command=args[0]):
                text = self.cli(*args, code=2)
                self.assertNotRegex(text, r"[\x1b\x07\r]")
                report = self.cli(*args, "--json", code=2)
                self.assertFalse(report["ok"])
                self.assertIn("wrong", report["error"])

    def test_cleanup_continues_after_unlink_error_and_reports_original_failure(self):
        report_path = self.file.with_suffix(".report.json")
        original_open, original_unlink = Path.open, Path.unlink

        def fail_last_write(path, mode="r", *args, **kwargs):
            if path == report_path and mode == "xb":
                raise OSError("pierwotny błąd zapisu")
            return original_open(path, mode, *args, **kwargs)

        def fail_first_unlink(path, *args, **kwargs):
            if path == self.file:
                raise PermissionError("odmowa usunięcia")
            return original_unlink(path, *args, **kwargs)

        with patch.object(Path, "open", fail_last_write), patch.object(Path, "unlink", fail_first_unlink):
            report = self.convert(code=2)
        self.assertFalse(report["ok"])
        self.assertIn("pierwotny błąd zapisu", report["error"])
        self.assertEqual(set(self.root.iterdir()), {self.model, self.file})

    def test_explicit_domain_and_cases_in_log_domain(self):
        x, y = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1]) for name in "xy"]
        log = helper.make_node("Log", ["x"], ["y"], domain="ai.onnx")
        graph = helper.make_graph([log], "log", [x], [y])
        self.model.write_bytes(helper.make_model(
            graph, opset_imports=[helper.make_opsetid("ai.onnx", 17)], ir_version=8).SerializeToString())
        data = self.root / "dodatnie.npy"
        np.save(data, np.array([[0.5], [1.0], [2.0]], np.float32))
        bad = self.convert("--cases", data, "--with-probes", code=2)
        self.assertIn("NaN", bad["error"])
        good = self.convert("--cases", data)
        self.assertTrue(good["structure"]["exact"])
        self.assertEqual(good["verification"]["cases"], 3)
