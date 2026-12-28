"""Sprawdza pokaz po ponownej budowie w niezależnym projekcie tymczasowym."""
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import unittest

HERE = Path(__file__).resolve().parent
build = runpy.run_path(str(HERE / "wykres.py"))


class Pokolenia(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = build["dataset"]()

    def test_build(self):
        raw = build["render"](self.data)
        self.assertEqual(raw, (HERE / "pokolenia.html").read_bytes().replace(b"\r\n", b"\n"))
        self.assertIn(b"connect-src 'none'", raw)
        self.assertEqual(set(self.data), {"models", "deadline", "times"})
        self.assertEqual(self.data["deadline"], 15)
        self.assertEqual(len(self.data["times"]), 342)
        self.assertEqual([(m["errors"], m["changed"], m["proposed"], m["kept"])
                          for m in self.data["models"]], [(66, 0, 0, 0), (41, 25, 26, 1), (18, 23, 24, 1)])

    @unittest.skipUnless(shutil.which("node"), "Wymagany Node.js do uruchomienia WebAssembly")
    def test_wasm(self):
        script = """
          const d=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
          const results=d.models.map(m=>{
            const mod=new WebAssembly.Module(Buffer.from(m.wasm,'base64'));
            if(WebAssembly.Module.imports(mod).length)throw Error('Moduł wymaga importów');
            const {memory,run}=new WebAssembly.Instance(mod).exports;
            const result=[],x=new Uint8Array(memory.buffer);
            for(let key=0;key<=342;key++) {
              x.set([Math.floor(key/49),Math.floor(key/7)%7,key%7,15]);
              if(run()!==Number(key>0))throw Error('Długość wyniku lub status');
              if(key)result.push(x[m.at]);
            }
            return result;
          });
          process.stdout.write(JSON.stringify(results));
        """
        proc = subprocess.run(["node", "-e", script], input=json.dumps(self.data),
                              check=True, capture_output=True, text=True)
        answers = json.loads(proc.stdout)
        target = [n <= 15 for n in self.data["times"]]
        self.assertEqual([sum(a != b for a, b in zip(row, target)) for row in answers], [66, 41, 18])
        self.assertEqual([sum(x != y for x, y in zip(a, b)) for a, b in zip(answers, answers[1:])], [25, 23])
        self.assertEqual([row[29:31] for row in answers], [[1, 1], [0, 1], [0, 1]])
        self.assertEqual(self.data["times"][29:31], [20, 14])


if __name__ == "__main__":
    unittest.main()
