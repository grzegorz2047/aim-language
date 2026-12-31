"""Syntetyczny przykład GGUF 24.0 bez pobierania modeli."""

from contextlib import redirect_stderr
from hashlib import sha256
import io
from pathlib import Path
import struct
import tempfile
import unittest

from aim_lang.weights.archive import pack, unpack
from aim_lang.weights.gguf import read_index
from tools.gguf_demo24 import demo_bytes, main


class Demo24(unittest.TestCase):
    def test_synthetic_tensors(self):
        raw = demo_bytes()
        self.assertEqual(sha256(raw).hexdigest(),
                         "58803b8827129bfe9d13610b30116b42fcd9c9b5416ffa07e502d4e116b1fe0d")
        tensors = read_index(io.BytesIO(raw))
        self.assertEqual([t.typ for t in tensors], [0, 0, 0, 12])
        first = tensors[0]
        self.assertEqual(first.name, "blk.0.ssm_conv1d.weight")
        self.assertEqual(first.shape, (4, 256))
        self.assertEqual(struct.unpack_from("<4f", raw, first.offset), (1 / 256, 1 / 128, -0.5, 0.5))

    def test_generate_and_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            path = folder / "demo.gguf"
            main([str(path)])
            original = path.read_bytes()
            self.assertEqual(original, demo_bytes())
            arc, out = folder / "demo.arc", folder / "restored.gguf"
            pack(path, arc)
            self.assertLess(arc.stat().st_size, len(original))
            unpack(arc, out, reference=path)
            self.assertEqual(out.read_bytes(), original)
            path.write_bytes(b"zachowaj")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                main([str(path)])
            self.assertEqual(exc.exception.code, 2)
            self.assertEqual(path.read_bytes(), b"zachowaj")
