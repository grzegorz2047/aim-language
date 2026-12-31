import json
import unittest

import numpy as np

from build import HERE, build, page
from verify_wasm import cases, oracle
from aim_lang.records.source import compile_record
from aim_lang.records.values import record_layout
from aim_lang.frames.program import FrameProgram, metadata


class Offers(unittest.TestCase):
    def test_engines(self):
        rows = [row for _, row in cases()]
        inputs = np.asarray(rows, dtype="<u2").view(np.uint8)
        pair = compile_record((HERE/"oferty.aim").read_text("utf8"))
        for raw, ext in zip(pair, [".safetensors", ".onnx"], strict=True):
            model = FrameProgram(raw, ext)
            layout = record_layout(metadata(raw, ext))
            values = json.loads((HERE/"przyklad.json").read_text("utf8"))
            self.assertEqual(bytes(layout.encode(values)), bytes([175, 4, 238, 2, 63, 6, 232, 3]))
            for start in range(0, len(rows), model.limit):
                out, lengths, status = model.run(inputs[start:start+model.limit])
                for i, data in enumerate(out):
                    row = rows[start+i]
                    expected = oracle(row)
                    self.assertEqual(status[i], int(expected is None), row)
                    self.assertEqual(data[:lengths[i]].tobytes().decode(), expected or "", row)
                    self.assertFalse(data[lengths[i]:].any(), row)

    def test_mismatched_scale(self):
        source = (HERE / "oferty.aim").read_text("utf8")
        for a,b in (('100 unit "PLN"', '10 unit "PLN"'), ('1000 unit "kg"', '100 unit "kg"')):
            # Zmieniamy też minimum, aby program pozostał poprawny składniowo.
            changed = source.replace(a, b, 1).replace("0.001", "0.010", 1) if "kg" in a else source.replace(a,b,1)
            compile_record(changed)
            with self.assertRaisesRegex(ValueError, "zgodne skale"):
                page(changed)

    def test_standalone(self):
        html = build()
        self.assertIn("raw(p.cenaA)", html)
        self.assertNotIn("__MODEL__", html)
        self.assertNotIn("__SOURCE__", html)
        self.assertEqual(html, build())
