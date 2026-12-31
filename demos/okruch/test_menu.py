"""Niezależne liczenie ilości i sprawdzenie porządku propozycji Okrucha."""
import itertools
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

DATA = json.loads((HERE / "kuchnia.json").read_text("utf8"))
RECORD = struct.Struct("<8H28B")


def candidates():
    dishes = DATA["dishes"]
    # Wszystkie pary, wszystkie dania osobno i dwa przeciwne warianty porcji.
    for pair in itertools.chain(itertools.combinations(dishes, 2), itertools.combinations(dishes, 1)):
        a = pair[0]
        b = pair[1] if len(pair) == 2 else ("", 0, None, {})
        ids = list(dict.fromkeys((*a[3], *b[3])))
        ids.extend([""] * (8 - len(ids)))
        for n in (1, 8):
            yield RECORD.pack(*(DATA["demo"].get(i, 0) for i in ids),
                              *(a[3].get(i, 0) for i in ids), *(b[3].get(i, 0) for i in ids),
                              *(i in DATA["soon"] for i in ids), n - 1, a[1], b[1], 20)
    # Granice arytmetyki, w tym 16-bitowe zapasy spoza zakresu formularza.
    for stock, per, extra in itertools.product((0, 1, 255, 256, 4080, 9999, 65535),
                                               (0, 1, 127, 128, 255), (0, 7)):
        yield RECORD.pack(*([stock] * 8 + [per] * 16 + [1] * 8), extra, 5, 6, 6)
    rng = random.Random(151522)
    for _ in range(3000):
        yield RECORD.pack(*(rng.choice((0, 0, rng.randrange(1, 2048), rng.randrange(65536))) for _ in range(8)),
                          *(rng.choice((0, rng.randrange(256))) for _ in range(16)),
                          *(rng.randrange(2) for _ in range(8)), rng.randrange(8),
                          rng.randrange(256), rng.randrange(256), rng.randrange(256))


def independent(row):
    values = RECORD.unpack(row)
    extra, a, b, limit = values[-4:]
    missing = priorities = finished = used = 0
    amounts = bytearray()
    for have, x, y, star in zip(values[:8], values[8:16], values[16:24], values[24:32]):
        first, second = x * (extra + 1), y * (extra + 1)
        total = first + second
        if have < total:
            missing += 1
        if have and total:
            used += 1
            if star:
                priorities += 1
                if have <= total:
                    finished += 1
        amounts.extend(struct.pack("<4H", first, second, max(total - have, 0), max(have - total, 0)))
    key = missing, -finished, -priorities, -used, a + b
    header = bytes((max(a, b) > limit, missing, finished, priorities, used))
    return header, key, amounts


class Okruch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.safe, cls.onnx, cls.wasm, cls.meta = build["models"]()
        cls.rows = list(candidates())
        cls.stream = b"".join(cls.rows)
        cls.reference = list(map(independent, cls.rows))

    def test_artifacts(self):
        self.assertEqual(self.meta["input"], RECORD.size)
        self.assertEqual(self.meta["output"], 72)
        for ext, raw in (("onnx", self.onnx), ("safetensors", self.safe), ("wasm", self.wasm)):
            self.assertEqual(raw, (HERE / ("menu." + ext)).read_bytes())
        html = build["render"](self.wasm, self.meta)
        self.assertIn(b"connect-src 'none'", html)
        self.assertIn(b"'wasm-unsafe-eval'", html)
        self.assertNotIn(b"__KITCHEN__", html)
        if (HERE / "Okruch.html").is_file():
            self.assertEqual(html, (HERE / "Okruch.html").read_bytes().replace(b"\r\n", b"\n"))

    def test_catalog(self):
        products, dishes = DATA["products"], DATA["dishes"]
        self.assertTrue(set(DATA["soon"]) <= set(DATA["demo"]) <= products.keys())
        self.assertEqual(len(products), 18)
        self.assertEqual(len(dishes), 22)
        self.assertEqual(len({d[0] for d in dishes}), len(dishes))
        self.assertEqual(set(products), set().union(*(d[3].keys() for d in dishes)))
        for name, minutes, art, recipe, *instructions in dishes:
            self.assertIn(art, {"apple", "banana", "wrap", "salad", "toast", "pasta", "pan"})
            self.assertTrue(name and 0 < minutes < 255 and 1 <= len(recipe) <= 4)
            self.assertTrue(all(type(n) is int and 0 < n <= 255 for n in recipe.values()))
            self.assertEqual(len(instructions), 3)

    def check_results(self, data):
        self.assertEqual(len(data), len(self.rows) * 72)
        # Sprawdź równoważność kierunku KAŻDEGO porównania, bez powielania
        # równania klucza. Ten sam zestaw kryteriów musi dawać ten sam klucz.
        score_by_key = {}
        for i, (header, key, amounts) in enumerate(self.reference):
            raw = data[i*72:(i+1)*72]
            self.assertEqual(raw[:5], header, i)
            self.assertEqual(raw[8:], amounts, i)
            score = int.from_bytes(raw[5:8], "little")
            self.assertEqual(score_by_key.setdefault(key, score), score)
        scores = [score_by_key[key] for key in sorted(score_by_key)]
        self.assertEqual(scores, sorted(set(scores)))

    def test_models(self):
        x = np.frombuffer(self.stream, np.uint8).reshape(-1, RECORD.size)
        previous = None
        for raw, ext in ((self.safe, ".safetensors"), (self.onnx, ".onnx")):
            out, length, status = FrameProgram(raw, ext).run(x)
            self.assertTrue(np.all(length == 72))
            self.assertTrue(np.all(status == 0))
            data = out.tobytes()
            self.check_results(data)
            if previous is not None:
                self.assertEqual(previous, data)
            previous = data

    @unittest.skipUnless(shutil.which("node"), "Test WebAssembly wymaga Node.js")
    def test_wasm(self):
        js = """
          const fs=require('node:fs');
          const mod=new WebAssembly.Module(fs.readFileSync('menu.wasm'));
          if(WebAssembly.Module.imports(mod).length)throw Error('Moduł wymaga importów');
          const {memory,run}=new WebAssembly.Instance(mod).exports;
          const rows=fs.readFileSync(0), heap=new Uint8Array(memory.buffer), at=Number(process.argv[1]);
          const out=Buffer.alloc(rows.length/44*72);
          for(let offset=0;offset<rows.length;offset+=44) {
            heap.set(rows.subarray(offset,offset+44));
            if(run()!==72)throw Error('status');
            out.set(heap.subarray(at,at+72),offset/44*72);
          }
          process.stdout.write(out);
        """
        run = subprocess.run(["node", "-e", js, str(self.meta["at"])], input=self.stream, cwd=HERE,
                             capture_output=True, check=True)
        self.check_results(run.stdout)
        x = np.frombuffer(self.stream, np.uint8).reshape(-1, RECORD.size)
        self.assertEqual(run.stdout, FrameProgram(self.safe, ".safetensors").run(x)[0].tobytes())


if __name__ == "__main__":
    unittest.main()
