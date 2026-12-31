"""Sprawdzenie pojedynczych rozkładów i pełnych planów bez korzystania z wyniku AIM jako wzorca."""
import base64
import json
from pathlib import Path
import random
import runpy
import shutil
import struct
import subprocess
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
build = runpy.run_path(str(HERE / "build.py"))
from aim_lang.frames.program import FrameProgram

TRIAL = struct.Struct("<14HBB")
RESULT = struct.Struct("<BBHHHI")


def expected(record):
    *sizes, mask, length, kerf, purchase = TRIAL.unpack(record)
    chosen = [size for bit, size in enumerate(sizes) if mask & (1 << bit)]
    if not chosen or not all(chosen) or mask > 4095 or purchase > 1:
        return bytes(12)
    rest = length - sum(chosen)
    cuts = len(chosen) - 1
    rest -= cuts * kerf
    if rest == 0:
        mode = 1
    else:
        mode = 2
        cuts += 1
        rest -= kerf
    if rest < 0:
        return bytes(12)
    return RESULT.pack(mode, cuts, sum(chosen), cuts * kerf, rest,
                       (purchase << 24) + (length << 4) + cuts)


def trials():
    for mask in range(4096):
        yield TRIAL.pack(1, 2, 5, 6, 8, 41, 101, 1000, 2047, 3710, 8200, 24455, mask, 24000, 32, 1)
    rng = random.Random(1601)
    for i in range(4096):
        sizes = [rng.randint(1, 4800) for _ in range(12)]
        if i % 23 == 0:
            sizes[0] = 0
        mask, kerf = rng.randrange(1, 4096), rng.randrange(256)
        used = sum(x for j, x in enumerate(sizes) if mask & (1 << j))
        end = used + (mask.bit_count() - 1) * kerf
        length = max(0, rng.choice([end, end - 1, end + 1, end + kerf - 1,
                                    end + kerf, end + kerf + 1, rng.randrange(65536)]))
        yield TRIAL.pack(*sizes, mask, length, kerf, i % 2)
    for mask, stock, price in ((1, 65535, 1), (4095, 65535, 1), (4096, 65535, 1),
                               (1, 65534, 0), (1, 65535, 2), (65535, 65535, 1)):
        yield TRIAL.pack(*([65535] * 12), mask, stock, 255, price)


def exhaustive(pieces, existing, shop, kerf):
    """Przydzielaj pojedyncze części do wszystkich listew albo otwieraj kolejną.

    Stan obejmuje fizyczne listwy, bez masek i bez tablicy wyników częściowych.
    """
    boards = [[cap, 0, 0] for cap in existing]
    best = None

    def assign(index):
        nonlocal best
        if index == len(pieces):
            length = cuts = 0
            for cap, used, n in boards:
                if n == 0:
                    continue
                gap = cap - used - (n - 1) * kerf
                if gap < 0 or 0 < gap < kerf:
                    return
                length += cap
                cuts += n - 1 if not gap else n
            result = (len(boards) - len(existing), length, cuts)
            if best is None or result < best:
                best = result
            return
        size = pieces[index]
        for i in range(len(boards)):
            board = boards[i]
            if size + board[1] + board[2] * kerf <= board[0]:
                board[1] += size
                board[2] += 1
                assign(index + 1)
                board[1] -= size
                board[2] -= 1
        if shop and size <= shop:
            boards.append([shop, size, 1])
            assign(index + 1)
            boards.pop()

    assign(0)
    return best


class DocinkaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.safe, cls.onnx, cls.wasm, cls.meta = build["models"]()
        records = list(trials())
        cls.stream = b"".join(records)
        cls.reference = b"".join(map(expected, records))

    def test_artifacts(self):
        for ext, raw in (("onnx", self.onnx), ("safetensors", self.safe), ("wasm", self.wasm)):
            self.assertEqual(raw, (HERE / ("listwa." + ext)).read_bytes())
        html = build["render"](self.wasm, self.meta)
        self.assertIn(b"connect-src 'none'", html)
        self.assertNotIn(b"__WASM__", html)
        if (HERE / "Docinka.html").exists():
            self.assertEqual(html, (HERE / "Docinka.html").read_bytes().replace(b"\r\n", b"\n"))

    def test_models(self):
        x = np.frombuffer(self.stream, np.uint8).reshape(-1, TRIAL.size)
        self.assertEqual(len(x), 8198)
        for raw, ext in ((self.onnx, ".onnx"), (self.safe, ".safetensors")):
            out, length, status = FrameProgram(raw, ext).run(x)
            self.assertTrue(np.all(length == RESULT.size))
            self.assertTrue(np.all(status == 0))
            self.assertEqual(out.tobytes(), self.reference)

    @unittest.skipUnless(shutil.which("node"), "Wymagany Node.js do WebAssembly")
    def test_wasm(self):
        script = """
          const fs=require('node:fs');
          const mod=new WebAssembly.Module(fs.readFileSync('listwa.wasm'));
          if(WebAssembly.Module.imports(mod).length)throw Error('Moduł wymaga importów');
          const {memory,run}=new WebAssembly.Instance(mod).exports;
          const x=fs.readFileSync(0),heap=new Uint8Array(memory.buffer),at=Number(process.argv[1]);
          const out=Buffer.alloc(x.length/30*12);
          for(let offset=0;offset<x.length;offset+=30) {
            heap.set(x.subarray(offset,offset+30));
            if(run()!==12)throw Error('status');
            out.set(heap.subarray(at,at+12),offset/30*12);
          }
          process.stdout.write(out);
        """
        proc = subprocess.run(["node", "-e", script, str(self.meta["at"])], input=self.stream,
                              cwd=HERE, capture_output=True, check=True)
        self.assertEqual(proc.stdout, self.reference)

    @unittest.skipUnless(shutil.which("node"), "Wymagany Node.js do sprawdzenia planisty")
    def test_optimum(self):
        cases = [
            ([600, 500, 300, 200, 200, 200], [], 1000, 0),
            ([499, 499], [], 1000, 2),
            ([499, 499], [], 1000, 3),
            ([499], [500], None, 2),
            ([100, 100], [100, 100], None, 30),
            ([100, 100], [100], None, 30),
            ([400, 400, 200], [1000, 201], 1000, 0),
            ([65535], [65535], None, 255),
        ]
        rng = random.Random(1617)
        for _ in range(192):
            cases.append(([rng.randrange(1, 16) for _ in range(rng.randrange(1, 7))],
                          [rng.randrange(5, 34) for _ in range(rng.randrange(4))],
                          rng.choice((None, 10, 15, 20, 33)), rng.randrange(5)))
        script = (HERE / "planner.js").read_text("utf8") + """
          const data=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
          const plan=makePlanner(data.model);
          const results=data.cases.map(args=>plan(...args));
          process.stdout.write(JSON.stringify(results));
        """
        model = dict(self.meta, data=base64.b64encode(self.wasm).decode())
        proc = subprocess.run(["node", "-e", script], input=json.dumps({"cases": cases, "model": model}).encode(),
                              capture_output=True, check=True)
        results = json.loads(proc.stdout)
        self.assertEqual(len(results), len(cases))
        for case, result in zip(cases, results):
            optimum = exhaustive(*case)
            actual = None if result is None else (result["buy"], result["used"], result["cuts"])
            self.assertEqual(optimum, actual, case)
            if not result:
                continue
            bars = result["bars"]
            used = [b["index"] for b in bars if b["index"] is not None]
            self.assertEqual(len(used), len(set(used)))
            self.assertEqual(sorted(i for bar in bars for i in bar["ids"]), list(range(len(case[0]))))
            for bar in bars:
                self.assertEqual(bar["stock"], case[2] if bar["index"] is None else case[1][bar["index"]])
                self.assertEqual(bar["made"] + bar["lost"] + bar["rest"], bar["stock"])


if __name__ == "__main__":
    unittest.main()
