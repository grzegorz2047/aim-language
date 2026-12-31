"""Półka. Sprawdzenie kodu kolejki w obu formatach i rzeczywistym WebAssembly."""
from itertools import product
from pathlib import Path
import random
import subprocess
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[1]))

from aim_lang.records.extensions import compile_pair
from aim_lang.tools.wasm import compile_plan
from aim_lang.frames.program import FrameProgram

TOP = 2**24 - 1
JS = """
const fs=require("fs"), buf=fs.readFileSync(0), off=Number(process.argv[1]);
const end=4+buf.readUInt32LE(0), rows=buf.subarray(end);
const e=new WebAssembly.Instance(new WebAssembly.Module(buf.subarray(4,end))).exports;
const memory=new Uint8Array(e.memory.buffer), out=Buffer.alloc(rows.length/9*3);
for (let i=0, j=0; i<rows.length; i+=9, j+=3) {
  memory.set(rows.subarray(i,i+9));
  const result=e.run(), n=result&65535, code=result>>>16;
  if (n>1 || code) throw Error("Niepoprawna długość albo status Wasm");
  out[j]=memory[off]; out[j+1]=n; out[j+2]=code;
}
process.stdout.write(out);
"""


def pack(status, book, diff, absolute, percent):
    return bytes([status])+book.to_bytes(3, "little")+diff.to_bytes(3, "little")+bytes([absolute, percent])


def reference(status, book, diff, absolute, percent):
    if status > 5 or not absolute or not 1 <= percent <= 100:
        return None
    if status not in (1, 2):
        return {0: 0, 3: 5, 4: 6, 5: 6}[status]
    if diff == 0:
        return None
    if book == 0:
        return 4
    if diff >= absolute:
        return 2
    required = (book * percent + 99) // 100
    return 3 if diff >= required else 1


def trials():
    for absolute, percent in product(range(256), repeat=2):
        yield (1, 100, 10, absolute, percent)
    for status in range(256):
        yield (status, 100, 10, 11, 10)
    for status, gap, limits in product(range(6), (0, 1, TOP), ((0, 5), (1, 0), (1, 101), (1, 1))):
        yield (status, 0, gap, *limits)
    edges = (0, 1, 2, 99, 100, 101, 254, 255, 256, 257, 25400, 25401,
             65535, 65536, 65537, 2**23-1, 2**23, TOP-1, TOP)
    for stock, gap, status in product(edges, edges, (1, 2)):
        yield (status, stock, gap, 255, 100)
    for rate, gap, status in product(range(1, 101), (1, 2, 7, 126, 254), (1, 2)):
        largest_book = 100 * gap // rate
        for book in (largest_book-1, largest_book, largest_book+1):
            yield (status, book, gap, 255, rate)
    rng = random.Random(1515)
    for _ in range(4096):
        yield (rng.randint(1, 2), rng.randint(0, TOP), rng.randint(1, TOP),
               rng.randint(1, 255), rng.randint(1, 100))


class Queue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        safe, onnx = compile_pair((HERE/"kolejka.aim").read_text("utf-8-sig"))
        cls.safe = FrameProgram(safe, ".safetensors")
        cls.onnx = FrameProgram(onnx, ".onnx")
        rows, expected = bytearray(), []
        for args in trials():
            rows.extend(pack(*args))
            label = reference(*args)
            expected.append((label or 0, int(label is not None), 0))
        cls.data = np.frombuffer(bytes(rows), np.uint8).reshape(-1, 9)
        cls.expected = np.asarray(expected, np.uint8)

    def check_model(self, model):
        self.assertEqual(model.width, 9)
        for start in range(0, len(self.data), 4096):
            output, length, status = model.run(self.data[start:start+4096])
            got = np.column_stack((output[:, 0], length, status))
            np.testing.assert_array_equal(got, self.expected[start:start+4096])

    def test_safetensors(self):
        self.check_model(self.safe)

    def test_onnx(self):
        self.check_model(self.onnx)

    def test_webassembly(self):
        module, info = compile_plan(self.safe.plan, self.safe.networks)
        self.assertEqual((info["input"], info["output"]), (9, 1))
        data = len(module).to_bytes(4, "little")+module+self.data.tobytes()
        proc = subprocess.run(["node", "-e", JS, str(info["at"])], input=data, capture_output=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        got = np.frombuffer(proc.stdout, np.uint8).reshape(-1, 3)
        np.testing.assert_array_equal(got, self.expected)

    def test_priority_status_and_contradictions(self):
        cases = [
            ((0, 1, TOP, 1, 1), 0),        # decyzja należy do statusu z programu spis
            ((1, 100, 0, 1, 1), None), ((2, 0, 0, 1, 1), None),
            ((1, 0, 1, 1, 1), 4), ((2, 0, TOP, 1, 1), 4),
            ((3, 0, TOP, 1, 1), 5), ((4, 0, 0, 1, 1), 6), ((5, TOP, TOP, 1, 1), 6),
            ((1, 100, 10, 10, 10), 2), ((2, 100, 10, 11, 10), 3),
            ((1, 101, 10, 11, 10), 1), ((2, TOP, 254, 255, 100), 1),
            ((6, 1, 1, 1, 1), None), ((0, 0, 0, 0, 1), None), ((3, 0, 0, 1, 101), None),
        ]
        rows = np.array([list(pack(*r)) for r, _ in cases], np.uint8)
        for model in (self.safe, self.onnx):
            output, length, status = model.run(rows)
            self.assertFalse(status.any())
            self.assertEqual([int(y[0]) if n else None for y, n in zip(output, length)],
                             [answer for _, answer in cases])


if __name__ == "__main__":
    unittest.main()
