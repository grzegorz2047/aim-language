from io import BytesIO
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnxruntime as ort

from aim_lang.core.compiler import compile_source
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.runtime import infer, infer_onnx
from aim_lang.core.streaming import Stream, run_stream


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def session(weights):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(export_onnx(weights, stream=True), opts,
                                providers=["CPUExecutionProvider"])


class StreamingTests(unittest.TestCase):
    def test_splits_early_stop_and_empty_chunks(self):
        for name, data in [("hello", b"xx"), ("parity", b"1101"),
                           ("calc", bytes([11, 12, 0])), ("sort", b"\x04\xff\0\x01"),
                           ("hybrid", bytes([230, 32, 55, 128, 128, 128, 1]))]:
            src = (EXAMPLES / (name + ".aim")).read_text("utf-8")
            for layout in ("dense", "sparse"):
                w = compile_source(src, base_dir=EXAMPLES, optimize=True, layout=layout)
                reference = infer(w, data)
                graph = export_onnx(w, stream=True)
                self.assertEqual(infer_onnx(graph, data), reference)
                for stream in (Stream(w), Stream(session(w))):
                    for cut in range(len(data) + 1):
                        with self.subTest(name=name, layout=layout, cut=cut):
                            stream.reset()
                            self.assertEqual(stream.feed(), b"")
                            first = stream.feed(data[:cut])
                            self.assertEqual(stream.feed(), b"")
                            rest = stream.feed(data[cut:], final=True)
                            self.assertEqual(first + rest, reference)
                            self.assertTrue(stream.halted)
                            self.assertEqual(stream.feed(data, final=True), b"")

    def test_nonfinal_does_not_consume_eof(self):
        w = compile_source('print "[" for b in input { print b } print "]"')
        for s in (Stream(w), Stream(session(w))):
            self.assertEqual(s.feed(), b"")
            self.assertEqual(s.feed(b"ABC"), b"[ABC")
            self.assertEqual(s.feed(), b"")
            self.assertEqual(s.feed(final=True), b"]")
            s.reset()
            self.assertEqual(s.feed(final=True), b"[]")

    def test_fuzz_partitions(self):
        rng = random.Random(12)
        data = rng.randbytes(239)
        source = 'for b in input { if b == 0 { print "zero" } else { print b } }'
        w = compile_source(source, layout="sparse")
        for s in (Stream(w), Stream(session(w))):
            for _ in range(10):
                s.reset()
                cuts = sorted([0, len(data)] + rng.choices(range(len(data)), k=20))
                chunks = [s.feed(data[l:r]) for l, r in zip(cuts, cuts[1:])]
                self.assertEqual(b"".join(chunks) + s.feed(final=True), infer(w, data))

    def test_chunk_failure_requires_reset(self):
        for source, code in [('let a:[u8;1]=[0] for b in input {print b print a[b]}', 1),
                             ('for b in input { print b while b == 1 limit 1 {} }', 2),
                             ('for b in input { print b if b == 1 {print 1 / 0} }', 3)]:
            w = compile_source(source)
            graph = session(w)
            out, status, _, done = graph.run(None, {"input": np.array([0, 1], np.uint8),
                "state": np.empty(0, np.float32), "final": np.array(False)})
            self.assertEqual((out.size, status.item(), done.item()), (0, code, True))
            for s in (Stream(w), Stream(graph)):
                s.feed(b"\0")
                with self.assertRaises(ValueError):
                    s.feed(b"\1")
                with self.assertRaisesRegex(ValueError, "reset"):
                    s.feed(b"\0")
                s.reset()
                self.assertEqual(s.feed(b"\0", final=True), infer(w, b"\0"))

    def test_missing_stop_and_reused_session(self):
        w = compile_source('print "ok"')
        w["V"].fill(0)
        for s in (Stream(w), Stream(session(w))):
            with self.assertRaisesRegex(ValueError, "STOP"):
                s.feed(b"X")
        w = compile_source('for b in input { print b }')
        graph = session(w)
        a, b = Stream(graph), Stream(graph)
        self.assertEqual(a.feed(b"a"), b"a")
        self.assertEqual(b.feed(b"b", final=True), b"b")
        self.assertFalse(a.halted)

    def test_cli_and_atomic_live_output(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "echo.aim"
            path.write_text('for b in input { print b if b == 0 { print 2 / b } }', "utf-8")
            cli = [sys.executable, ROOT / "aim.py"]
            subprocess.check_output([*cli, "build", "--stream", "-O", "--layout", "auto", path])
            path.unlink()
            for ext in ("onnx", "safetensors"):
                model = path.with_suffix(".opt.stream." + ext)
                for live in (False, True):
                    output = BytesIO()
                    with self.assertRaises(ValueError):
                        run_stream(model, BytesIO(b"AB\0"), output, 1, live=live)
                    self.assertEqual(output.getvalue(), b"AB" if live else b"")
                result = subprocess.check_output([*cli, "run", model, "--stdin", "--chunk-size", "2"],
                                                 input=b"abc")
                self.assertEqual(result, b"abc")
            with self.assertRaisesRegex(ValueError, "porcji"):
                run_stream(model, BytesIO(), BytesIO(), 0)
            with self.assertRaisesRegex(ValueError, "--stream"):
                Stream.open(EXAMPLES / "hello.onnx")
