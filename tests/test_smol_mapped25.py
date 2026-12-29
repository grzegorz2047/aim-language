"""Tiny mapped body, verified archive, and CPU session tests. No GPU or model download."""

from contextlib import redirect_stderr
import gc
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T
import onnxruntime as ort

from tools.qwen4 import inline_pack, smol_body as body, smol_mapped as mapped


UP = "model.layers.0.up.MatMul.weight"
DOWN = "model.layers.0.down.MatMul.weight"


def _fixture():
    table = np.arange(24, dtype="f4").reshape(6, 4)
    table[0] = [-0., -3., .125, 1.]
    up = np.arange(12, dtype="f4").reshape(4, 3) * .125
    down = up.T.copy()
    down[1, 0] = np.nextafter(np.float32(0.5), np.float32(1.))
    node, port = helper.make_node, helper.make_tensor_value_info
    g = helper.make_graph([
        node("Gather", [body.TABLE, "input_ids"], ["embedding"], axis=0),
        node("Transpose", [body.TABLE], [body.HEAD], perm=[1, 0]),
        node("MatMul", ["embedding", UP], ["up"]),
        node("MatMul", ["up", DOWN], ["last"]),
        node("MatMul", ["last", body.HEAD], ["logits"]),
    ], "tiny", [port("input_ids", T.INT64, ["b", "s"])], [port("logits", T.FLOAT, ["b", "s", 6])],
        [numpy_helper.from_array(x, n) for x, n in ((table, body.TABLE), (up, UP), (down, DOWN))])
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    return model.SerializeToString(), table, up, down


class Mapped(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(gc.collect)
        self.source = Path(tmp.name) / "tiny.onnx"
        self.archive = self.source.with_suffix(".aimon")
        self.output = self.source.with_suffix(".aimmap")
        self.report = self.source.with_suffix(".json")
        self.raw, self.table, self.up, self.down = _fixture()
        self.source.write_bytes(self.raw)
        pin = sha256(self.raw).hexdigest()
        total = self.table.nbytes + self.up.nbytes + self.down.nbytes
        for p in (patch.multiple(body, _WIDTH=4, _VOCAB=6, _PROJECTIONS=2, _TOTAL=total, MODEL=pin),
                  patch.object(body.smol_resident, "MODEL", pin)):
            p.start()
            self.addCleanup(p.stop)

    def test_read_only_mapping_lives_with_each_ortvalue_and_feeds_cpu_session(self):
        report = mapped.pack(self.source, self.output)
        proof = report["mapped"]
        self.assertEqual(proof["sha256"], sha256(self.output.read_bytes()).hexdigest())
        self.assertEqual(proof["bytes"], self.output.stat().st_size)
        self.assertEqual(proof["payload_bytes"], self.table.nbytes//2 + self.up.nbytes + self.down.nbytes)
        self.assertGreater(proof["padding_bytes"], 0)
        refs = []
        factory = ort.OrtValue.ortvalue_from_numpy

        def bind(a):
            self.assertIsInstance(a, np.memmap)
            self.assertFalse(a.flags.writeable)
            self.assertTrue(a.flags.c_contiguous)
            self.assertEqual(a.ctypes.data % proof["alignment"], 0)
            refs.append(weakref.ref(a))
            result = factory(a)
            self.assertEqual(result.data_ptr(), a.ctypes.data)
            return result

        with patch.object(ort.OrtValue, "ortvalue_from_numpy", bind):
            blob, values, table, layout = mapped.load(self.output, proof["sha256"])
        self.assertEqual(report, layout)
        self.assertIsInstance(table, np.memmap)
        self.assertFalse(table.flags.writeable)
        self.assertEqual(table.ctypes.data % proof["alignment"], 0)
        self.assertEqual(table.dtype, np.uint16)
        self.assertEqual((table.astype("u4") << 16).T.tobytes(), self.table.tobytes())
        self.assertEqual(list(values), [UP, DOWN])
        self.assertIsInstance(values[UP], ort.OrtValue)
        self.assertFalse(values[UP].numpy().flags.writeable)
        with patch.object(ort.OrtValue, "update_inplace", side_effect=AssertionError("Unsafe update")):
            with self.assertRaisesRegex(ValueError, "read-only"):
                values[UP].update_inplace(self.up)
        self.assertEqual(values[UP].numpy().tobytes(), self.up.tobytes())
        del table
        gc.collect()
        self.assertTrue(all(r() is not None for r in refs))
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opt.add_external_initializers(list(values), list(values.values()))
        session = ort.InferenceSession(blob, opt, providers=["CPUExecutionProvider"])
        x = self.table[None, :3]
        result, = session.run(None, {"inputs_embeds": x})
        self.assertEqual(result.tobytes(), (x @ self.up @ self.down).tobytes())
        del session, opt
        remaining = values.pop(DOWN)
        del values
        gc.collect()
        self.assertIsNone(refs[0]())
        self.assertIsNotNone(refs[1]())
        self.assertEqual(remaining.numpy().tobytes(), self.down.tobytes())
        array = remaining.numpy()
        del remaining
        gc.collect()
        self.assertIsInstance(array, np.memmap)
        self.assertEqual(array.tobytes(), self.down.tobytes())

    def test_cli_build_from_archive_and_load_without_any_original(self):
        original = body.build(self.source)
        with self.archive.open("wb") as stream:
            proof = inline_pack.measure(self.source, archive=stream)
        self.source.unlink()
        args = [str(self.source), "--archive", str(self.archive), "--output", str(self.output),
                "--report", str(self.report)]
        self.assertEqual(mapped.main(args), 0)
        self.archive.unlink()
        report = json.loads(self.report.read_text("utf8"))
        self.assertEqual(report["source"]["archive_sha256"], proof["archive_sha256"])
        self.assertTrue(report["source"]["exact"])
        blob, matrices, table, layout = mapped.load(self.output, report["mapped"]["sha256"])
        self.assertEqual(layout, report)
        self.assertEqual(original[0], blob)
        self.assertEqual(original[1][UP].numpy().tobytes(), matrices[UP].numpy().tobytes())
        del matrices
        gc.collect()
        self.assertEqual(table.tobytes(), original[2].tobytes())

    def test_external_pin_required_for_payload_before_any_ortvalue(self):
        digest = mapped.pack(self.source, self.output)["mapped"]["sha256"]
        data = bytearray(self.output.read_bytes())
        data[-mapped._ALIGN - self.table.nbytes//2] ^= 1  # Last projection.
        self.output.write_bytes(data)
        with patch.object(ort.OrtValue, "ortvalue_from_numpy") as bind:
            for bad in (None, "", "f" * 63, digest):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    mapped.load(self.output, bad)
            bind.assert_not_called()

    @unittest.skipUnless(os.name == "nt", "Windows sharing modes")
    def test_share_read_blocks_writers_until_last_table_or_ortvalue_is_released(self):
        digest = mapped.pack(self.source, self.output)["mapped"]["sha256"]
        with self.output.open("r+b"), self.assertRaises(PermissionError):
            mapped.load(self.output, digest)
        for owner in ("table", "ortvalue", "numpy"):
            with self.subTest(owner=owner):
                _, matrices, table, _ = mapped.load(self.output, digest)
                keep = {"table": table, "ortvalue": matrices[UP], "numpy": matrices[UP].numpy()}[owner]
                del table, matrices
                gc.collect()
                self.assertEqual(sha256(self.output.read_bytes()).hexdigest(), digest)
                with self.assertRaises(PermissionError), self.output.open("r+b"):
                    self.fail("An active mapping admitted a writer")
                del keep
                gc.collect()
                with self.output.open("r+b") as writer:
                    self.assertTrue(writer.writable())

    def test_malformed_re_pinned_images_refused_before_any_bindings(self):
        mapped.pack(self.source, self.output)
        data = self.output.read_bytes()
        magic, meta, graph = mapped._HEADER.unpack_from(data)
        start = mapped._HEADER.size + meta
        end = start + graph
        bad_graph = onnx.ModelProto.FromString(data[start:end])
        bad_graph.graph.initializer[0].data_type = T.FLOAT16
        changed = bad_graph.SerializeToString()
        forged = data[:start].replace(sha256(data[start:end]).hexdigest().encode(),
                                      sha256(changed).hexdigest().encode()) + changed + data[end:]
        bad_images = [
            b"!" + data[1:], mapped._HEADER.pack(magic, 2**32-1, graph) + data[mapped._HEADER.size:],
            data.replace(body.MODEL.encode(), b"0"*64), data.replace(b'"table_bytes":48', b'"table_bytes":49'),
            forged, data[:end] + b"!" + data[end+1:], data[:-1], data + b"x",
            data[:-1] + bytes([data[-1] ^ 1]),
        ]
        for i, bad in enumerate(bad_images):
            self.assertNotEqual(data, bad)
            self.output.write_bytes(bad)
            with self.subTest(case=i), patch.object(ort.OrtValue, "ortvalue_from_numpy") as bind:
                with self.assertRaises(ValueError):
                    mapped.load(self.output, sha256(bad).hexdigest())
                bind.assert_not_called()

    def test_no_overwrite_on_conflict_or_invalid_archive(self):
        self.archive.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            mapped.pack(self.source, self.output, archive=self.archive)
        self.assertFalse(self.output.exists())
        with self.assertRaises(ValueError):
            mapped.pack(self.source, self.source)
        self.output.write_bytes(b"existing")
        with self.assertRaises(ValueError):
            mapped.pack(self.source, self.output)
        self.assertEqual(self.source.read_bytes(), self.raw)
        self.assertEqual(self.output.read_bytes(), b"existing")

    def test_bad_utf8_projection_name_is_a_validation_error_and_releases_the_file(self):
        mapped.pack(self.source, self.output)
        original = self.output.read_bytes()
        name = UP.encode()
        bad = original.replace(name, b"\xff" + name[1:])
        self.assertNotEqual(bad, original)
        self.output.write_bytes(bad)
        with patch.object(ort.OrtValue, "ortvalue_from_numpy") as bind:
            with self.assertRaises(ValueError):
                mapped.load(self.output, sha256(bad).hexdigest())
            bind.assert_not_called()
        with self.output.open("r+b") as writer:
            self.assertTrue(writer.writable())

    def test_deeply_nested_metadata_rejected_in_both_directions(self):
        mapped.pack(self.source, self.output)
        raw = self.output.read_bytes()
        magic, meta_size, graph_size = mapped._HEADER.unpack_from(raw)
        start = mapped._HEADER.size + meta_size
        end = start + graph_size
        deep = b"[" * 5000 + b"0" + b"]" * 5000
        prefix = mapped._HEADER.pack(magic, len(deep), graph_size) + deep + raw[start:end]
        payload = raw[end + (-end % mapped._ALIGN):]
        bad = prefix + bytes(-len(prefix) % mapped._ALIGN) + payload
        self.output.write_bytes(bad)
        # Some JSON backends parse this depth and reject the schema instead.
        with self.assertRaises(ValueError):
            mapped.load(self.output, sha256(bad).hexdigest())
        with patch.object(mapped.json, "loads", side_effect=RecursionError("too deep")):
            with self.assertRaisesRegex(ValueError, "metadata"):
                mapped.load(self.output, sha256(bad).hexdigest())
        with patch.object(mapped.json, "dumps", side_effect=RecursionError("too deep")):
            with self.assertRaisesRegex(ValueError, "metadata"):
                mapped._json({})

    def test_report_failure_still_prints_the_digest_of_the_published_file(self):
        for i, error in enumerate((OSError("report race"), RecursionError("too deep"))):
            output = self.output.with_suffix(f".{i}.aimmap")
            args = [str(self.source), "--output", str(output), "--report", str(self.report)]
            with (self.subTest(error=error), patch.object(mapped, "write_report", side_effect=error),
                  redirect_stderr(StringIO()) as errors):
                self.assertEqual(mapped.main(args), 2)
                self.assertFalse(self.report.exists())
                self.assertIn(sha256(output.read_bytes()).hexdigest(), errors.getvalue())
                self.assertIn("Verified image published", errors.getvalue())
                self.assertIn(str(error), errors.getvalue())
