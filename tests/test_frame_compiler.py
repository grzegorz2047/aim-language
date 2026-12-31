"""AIM 3.2–3.6. Bajty, kod błędu i własności samodzielnych grafów ramek."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort
from safetensors import safe_open
from safetensors.numpy import load

from aim_lang.core.contracts import Contract
from examples.lab2.demo import pixels
from examples.roadmap.frames import exact_reference
from aim_lang.frames.compiler import (check_frames, compile_frames, export_batch, frame_dependencies,
                            prepare_frames, run_batch, run_frames, validate_frames)
from aim_lang.frames.ir import decode_plan, logits
from aim_lang.core.models import export_classifier, load_classifier
from aim_lang.core.network import CompileError


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
HERE = EXAMPLES / "frames"


def graph(raw):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])


def code(name):
    return (HERE / f"{name}.aim").read_text("utf-8")


class Frames(unittest.TestCase):
    def make(self, source, root=HERE, precision="f64"):
        safe, raw = compile_frames(source, root, precision=precision)
        tensors, runtime = load(safe), graph(raw)
        self.assertEqual(validate_frames(tensors), check_frames(source, root, precision=precision))
        self.assertEqual(validate_frames(tensors),
                         json.loads(runtime.get_modelmeta().custom_metadata_map["aim.frames"]))
        return prepare_frames(tensors), runtime

    def compare(self, compiled, batch, expected=None, codes=None):
        safe, runtime = compiled
        a = safe(batch)
        b = runtime.run(["output", "length", "status"], {"input": batch})
        width = runtime.get_outputs()[0].shape[1]
        for x, y, dtype, shape in zip(a, b, (np.uint8, np.int64, np.int64),
                                      ((len(batch), width), (len(batch),), (len(batch),)), strict=True):
            self.assertEqual((x.shape, x.dtype), (shape, dtype))
            self.assertEqual((y.shape, y.dtype), (shape, dtype))
            np.testing.assert_array_equal(x, y)
        data, lengths, status = a
        self.assertTrue(((0 <= lengths) & (lengths <= width)).all())
        self.assertFalse(data[np.arange(width) >= lengths[:, None]].any())
        if expected is not None:
            self.assertEqual([row[:n].tobytes() for row, n in zip(data, lengths)], expected)
        if codes is None:
            codes = np.zeros(len(batch), dtype=np.int64)
        np.testing.assert_array_equal(status, codes)
        return a


class Syntax32Tests(Frames):
    def test_imported_weights_are_dependencies_but_printed_paths_are_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve()
            module = path / "lib" / "classify.aim"
            module.parent.mkdir()
            module.write_text('model m from "../existing.onnx"', encoding="utf-8")
            source = 'import "lib/classify.aim" frame x:[u8;2] output 32 { print "other.onnx" }'
            self.assertEqual(frame_dependencies(source, path), {module, path / "existing.onnx"})

    def test_check_without_training_or_export(self):
        with patch("aim_lang.core.training.fit", side_effect=AssertionError), patch("aim_lang.frames.onnx_graph.export",
                                                                     side_effect=AssertionError):
            result = check_frames(code("signal"), HERE)
        self.assertEqual((result["width"], result["output"]), (1, 2))
        self.assertEqual(result["models"]["sensor"]["schema"]["classes"], ["spoczynek", "ruch"])

    def test_reject_effects_unknown_sizes_and_unsafe_limits(self):
        header = "frame x: [u8;2] output 2 "
        for source in (
            "let a = 0 " + header + "{ print a }",
            "frame x: [u8; 0] output 1 {}",
            "frame x: [u8; 257] output 1 {}",
            "frame x: [u8; 1] output 0 {}",
            "frame x: [u8; 1] output 257 {}",
            "frame x: [u16; 1] output 3 {}",
            'fn update() { learn a(7) = 0 } ' + header + '{ update() }',
            'adaptive model p from "../lab/capacity.safetensors" ' + header + '{ print p(x) }',
            header + '{ for b in input { print b } }',
            header + '{ while true limit 1 {} }',
            header + '{ teach a from b(x) }',
            header + '{ learn a(x) = 0 }',
            header + '{ x[0] = 2 }',
            header + '{ print x[2] }',
            header + '{ print x[x[1]] }',
            header + '{ if false { print "ąa" } }',
            header + '{ print x[0] }',
            header + '{ let n: u1 = x[0] }',
            header + '{ let n = 2147483647 + x[0] }',
            header + '{ let n = x[0] * 256 }',
            header + '{ print true }',
            header + '{} ' + header + '{}',
        ):
            with self.subTest(source=source), self.assertRaisesRegex(CompileError, r"\d+:\d+"):
                check_frames(source, HERE)

    def test_training_feature_count_and_labels(self):
        for source in (code("signal").replace("input 1", "input 2"),
                       code("signal").replace('"ruch"', '"spoczynek"'),
                       code("signal").replace("output 2", "output 3", 1),
                       code("signal").replace("sensor(sample)", "sensor(1,2)")):
            with self.subTest(source=source), self.assertRaises(CompileError):
                check_frames(source, HERE)

    def test_ranges_and_block_scope(self):
        source = """frame x: [u8;2] output 3 {
            let ok: bool = max(x) >= min(x) && len(x) == 2
            if ok { let y = x[0] - 1 print y } else { let y = 0 print y }
        }"""
        self.compare(self.make(source), np.array([[0, 0], [1, 2], [255, 0]], np.uint8),
                     [b"-1", b"0", b"254"])
        with self.assertRaises(CompileError):
            check_frames("frame x:[u8;2] output 2 { if true { let x1 = 0 } print x1 }")


class Batch33Tests(Frames):
    def test_fixed_dynamic_and_exact_weights(self):
        layers, contract = load_classifier(EXAMPLES / "lab/capacity.safetensors")
        for count in (None, 1, 4, 32, 1024):
            safe, raw = export_batch(layers, contract, count)
            tensors, runtime = load(safe), graph(raw)
            self.assertEqual(runtime.get_inputs()[0].shape[0], count or "B")
            initializers = {p.name: onnx.numpy_helper.to_array(p)
                            for p in onnx.load_model_from_string(raw).graph.initializer}
            for i, layer in enumerate(layers):
                for part, t in zip(("weight", "bias"), layer):
                    key = f"layers.{i}.{part}"
                    for data in tensors, initializers:
                        self.assertEqual(data[key].tobytes(), t.tobytes())
            for n in ((0, 1, 4, 32, 1024) if count is None else (count,)):
                x = np.arange(n*2).reshape(n, 2).astype(np.float32) % 16
                got = runtime.run(None, {"input": x})[0]
                self.assertEqual(got.shape, (n, 5))
                np.testing.assert_array_equal(got, run_batch(tensors, x))
        for bad in (0, -1, 65537, True, 1.5):
            with self.assertRaises(ValueError):
                export_batch(layers, contract, bad)
        for bad in (np.empty((1, 2), np.uint8), np.array([[np.inf, 1]], np.float32),
                    np.zeros((2, 1), np.float32)):
            with self.assertRaises(ValueError):
                run_batch(tensors, bad)

    def test_rows_do_not_depend_on_batch_position(self):
        # Prawie remis klas 6 i 8. Właściwa cyfra zależy od CPU, stałość wyniku nie.
        near_tie = [11, 0, 3, 10, 0, 0, 13, 0, 1, 1, 14, 4, 4, 4, 0, 0, 10, 13, 9, 2, 9, 15,
                    3, 2, 0, 0, 0, 0, 14, 1, 0, 0, 0, 0, 0, 11, 11, 15, 1, 1, 2, 0, 10, 6, 0,
                    0, 7, 0, 0, 11, 14, 12, 16, 15, 14, 1, 1, 10, 5, 10, 9, 7, 15, 2]
        rows = np.random.default_rng(7).integers(0, 17, (70, 64), dtype=np.uint8)
        rows[::2] = near_tie
        sizes = 2, 3, 4, 5, 7, 31, 33, 70
        for precision in ("f32", "f64"):
            tensors = load(compile_frames(code("digits"), HERE, precision=precision)[0])
            program = prepare_frames(tensors)
            answers = np.concatenate([program(rows[i:i+1])[0] for i in range(70)])
            for size in sizes:
                with self.subTest(precision=precision, size=size):
                    joined = np.concatenate([program(rows[i:i+size])[0] for i in range(0, 70, size)])
                    np.testing.assert_array_equal(joined, answers)
        # Losowe obrazy rzadko zmieniają cyfrę, dlatego porównaj też bity wyników klas.
        layers = next(iter(decode_plan(tensors)[1].values()))
        single = np.concatenate([logits(layers, rows[i:i+1], "f32") for i in range(70)])
        for size in sizes:
            with self.subTest(logits=size):
                joined = np.concatenate([logits(layers, rows[i:i+size], "f32")
                                         for i in range(0, 70, size)])
                np.testing.assert_array_equal(joined.view("u4"), single.view("u4"))

    def test_ties_and_threshold(self):
        # Logity [0, x/100] leżą po przeciwnych stronach progu zaokrąglenia.
        layers = ((np.array([[0], [0.01]], np.float32), np.zeros(2, np.float32)),)
        with tempfile.TemporaryDirectory() as tmp:
            src = """model m from "weights.onnx"
            frame x: [u8;1] output 5 {
                let (id,score) = m(x)
                if score >= 90 { print id } else { print "?" }
                print "/" print score
            }"""
            model = Path(tmp) / "weights.onnx"
            model.write_bytes(export_batch(layers, Contract(["x"], ["a", "b"]), 4)[1])
            ready = [self.make(src, tmp, p) for p in ("f32", "f64")]
        batch = np.array([[0], [214], [215], [220]], np.uint8)
        for variant in ready:
            self.compare(variant, batch, [b"?/50", b"?/89", b"1/90", b"1/90"])

    def test_tied_classes_select_lowest(self):
        with tempfile.TemporaryDirectory() as tmp:
            layers = ((np.zeros((3, 1), np.float32), np.array([4, 4, 1], np.float32)),)
            (Path(tmp) / "model.onnx").write_bytes(export_classifier(layers)[1])
            compiled = self.make('model m from "model.onnx" frame x:[u8;1] output 1 {print m(x)}', tmp)
        self.compare(compiled, np.array([[0], [255]], np.uint8), [b"0", b"0"])


class Graph34Tests(Frames):
    def test_exact_domain_press(self):
        domain = np.arange(65536, dtype="<u2").view(np.uint8).reshape(-1, 2)
        expected = exact_reference()
        for precision in ("f64", "f32"):
            model = self.make(code("press"), precision=precision)
            out, length, _ = self.compare(model, domain)
            self.assertTrue((length == 2).all())
            self.assertEqual(out.tobytes(), expected)

    def test_unmodified_weights_and_standard_operators(self):
        initial = load((EXAMPLES / "lab/capacity.safetensors").read_bytes())
        safe, raw = compile_frames(code("press"), HERE)
        proto = onnx.load_model_from_string(raw)
        onnx.checker.check_model(proto, full_check=True)
        self.assertEqual([v.name for v in proto.graph.input], ["input"])
        self.assertEqual([v.name for v in proto.graph.output], ["output", "length", "status"])
        self.assertTrue(all(node.domain == "" and node.op_type not in {"Loop", "Scan", "If"}
                            for node in proto.graph.node))
        self.assertFalse(any(t.external_data for t in proto.graph.initializer))
        onnx_tensors = {t.name: onnx.numpy_helper.to_array(t) for t in proto.graph.initializer}
        for key in initial:
            if key.startswith("layers."):
                for tensors in (load(safe), onnx_tensors):
                    np.testing.assert_array_equal(tensors["model.0." + key], initial[key])

    def test_empty_to_1024_and_drawn_digits(self):
        picture = pixels((EXAMPLES / "lab2/year.txt").read_text("utf-8")).astype(np.uint8)
        for precision in ("f64", "f32"):
            for name in ("digits", "review", "signal", "press", "ratio"):
                compiled = self.make(code(name), precision=precision)
                for n in (0, 1, 4, 32, 1024):
                    with self.subTest(precision=precision, name=name, n=n):
                        if name == "digits":
                            data, expected = picture, [b"2", b"0", b"2", b"6"]
                        elif name == "review":
                            data, expected = picture, [b"2\n", b"?\n", b"2\n", b"6\n"]
                        elif name == "signal":
                            data, expected = [[0], [100], [200], [255]], [b"0\n", b"0\n", b"1\n", b"1\n"]
                        elif name == "press":
                            data, expected = [[100, 5], [97, 7], [0, 0], [0, 16]], [b"4\n", b"0\n", b"-\n", b"?\n"]
                        else:
                            data, expected = [[0, 0], [7, 2], [6, 2], [8, 2]], [b"", b"3\n", b"3\n", b"4\n"]
                        order = np.arange(n) % 4
                        self.compare(compiled, np.asarray(data, np.uint8)[order],
                                     [expected[i] for i in order])


class Safe35Tests(Frames):
    def test_metadata_identical_in_onnx_and_safetensors(self):
        source = code("press")
        safe, raw = compile_frames(source, HERE)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            path.write_bytes(safe)
            with safe_open(str(path), framework="numpy") as f:
                details = f.metadata()
        self.assertEqual(details["aim.kind"], "frames")
        self.assertEqual(details["aim.format"], "4")
        self.assertEqual(json.loads(details["aim.frames"]), validate_frames(load(safe)))
        self.assertEqual(validate_frames(load(safe))["models"]["presses"]["policy"], "immutable")
        metadata = graph(raw).get_modelmeta().custom_metadata_map
        self.assertTrue(all(metadata[k] == v for k, v in details.items()))
        self.assertNotIn("frame.plan", metadata)

    def test_bad_plans_fail_before_vector_execution(self):
        safe, _ = compile_frames(code("press"), HERE)
        original = load(safe)
        key = "frame.plan"
        def malformed(edit):
            plan = json.loads(original[key].tobytes())
            edit(plan)
            return dict(original, **{key: np.frombuffer(json.dumps(plan).encode(), np.uint8)})

        for data in (
            {}, {**original, "extra": np.zeros(2)},
            {**original, key: np.array([255], np.uint8)},
            {**original, key: np.zeros(2, np.float32)},
            {**original, key: np.zeros((2, 1), np.uint8)},
            {**original, "model.0.layers.1.weight": np.zeros((2, 2), np.float32)},
            {**original, "model.0.layers.1.bias": np.full(5, np.nan, np.float32)},
            malformed(lambda p: p.update(width=2**31)),
            malformed(lambda p: p.update(output=-1)),
            malformed(lambda p: p.update(version=True)),
            malformed(lambda p: p.update(failure=-1)),
            malformed(lambda p: p.update(precision="float")),
            malformed(lambda p: p.update(slots=[[0, 0]])),
            malformed(lambda p: p.update(slots=p["slots"] * 2)),
            malformed(lambda p: p["ops"].insert(0, ["not", 0])),
            malformed(lambda p: p["ops"].append(["field", 2])),
            malformed(lambda p: p["ops"].append(["call", "missing"])),
            malformed(lambda p: p["ops"].append(["unknown", 0, 0])),
            malformed(lambda p: p["ops"].append(["call", {}])),
        ):
            with patch("aim_lang.frames.ir.execute", side_effect=AssertionError), self.assertRaises(ValueError):
                run_frames(data, np.zeros((1, 2), np.uint8))

    def test_wrong_input_before_allocation(self):
        safe = load(compile_frames(code("digits"), HERE)[0])
        limit = validate_frames(safe)["max_batch"]
        large_view = np.broadcast_to(np.uint8(0), (limit+1, 64))
        for bad in (large_view, np.zeros(64, np.uint8), np.zeros((1, 63), np.uint8),
                    np.zeros((1, 64), np.int8), b"", []):
            with patch("aim_lang.frames.ir.logits", side_effect=AssertionError), self.assertRaises(ValueError):
                run_frames(safe, bad)


class Rows36Tests(Frames):
    def test_empty_utf8_signed_variable_output_and_padding(self):
        compiled = self.make(r'''frame x:[u8;2] output 100 {
            if x[0] != 0 { print "Ł" print x[0]-x[1] print "\u0000" }
            if x[1] != 0 { print "!" }
        }''')
        data = np.array([[0, 0], [1, 2], [255, 0], [0, 1], [1, 2]], np.uint8)
        results = [b"", "Ł-1\0!".encode(), "Ł255\0".encode(), b"!", "Ł-1\0!".encode()]
        self.compare(compiled, data, results)
        self.compare(compiled, data[::-1], results[::-1])
        for i, row in enumerate(data):
            self.compare(compiled, row[None, :], [results[i]])

    def test_short_circuit_and_row_local_error(self):
        src = '''frame x:[u8;2] output 9 {
            print "x"
            if x[1] == 0 || 12 / x[1] >= 2 { print "Y" }
            if x[1] != 0 && 12 % x[1] == 0 { print "!" }
            if x[0] > 0 { print x[0] / x[1] }
        }'''
        compiled = self.make(src)
        batch = np.array([[0, 0], [2, 0], [9, 3], [4, 8], [2, 0]], np.uint8)
        self.compare(compiled, batch, [b"xY", b"", b"xY!3", b"x0", b""], [0, 3, 0, 0, 3])
        self.compare(self.make(code("ratio")), batch, [b"", b"", b"3\n", b"0\n", b""],
                     [0, 3, 0, 0, 3])

    def test_arithmetic_differential(self):
        src = '''frame x:[u8;2] output 24 {
            print x[0] + x[1] print ":" print x[0]*x[1] print ":" print x[0]-x[1]
            print ":" print x[0]/x[1] print ":" print x[0]%x[1]
        }'''
        compiled = self.make(src)
        records = np.random.default_rng(42).integers(0, 256, (4096, 2), dtype=np.uint8)
        answers = [f"{a+b}:{a*b}:{a-b}:{a//b}:{a%b}".encode() if b else b""
                   for a, b in records.tolist()]
        self.compare(compiled, records, answers, np.where(records[:, 1] == 0, 3, 0))

    def test_blank_invalid_and_no_print(self):
        data = np.zeros((3, 64), np.uint8)
        data[1, 63] = 17
        self.compare(self.make(code("review")), data, [b"BLANK\n", b"INVALID\n", b"BLANK\n"])
        self.compare(self.make("frame r:[u8;1] output 1 { let v = 1 / r[0] }"),
                     np.array([[1], [0]], np.uint8), [b"", b""], [0, 3])


if __name__ == "__main__":
    unittest.main()
