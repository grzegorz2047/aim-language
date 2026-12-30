"""Small offline fixtures for the pinned SmolLM2 SYCL wire formats."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from onnx import ModelProto, numpy_helper

from tools.qwen4 import sycl_prepare as pack


def digest(data):
    return sha256(data).hexdigest()


class Encoding(unittest.TestCase):
    def example(self):
        # The right tile needs literal words (two exponents 127 apart).
        a = np.ones((8, 128), "<f4")
        a[0, 0] = -3.0
        a[0, 64] = -0.0
        expected = np.zeros((15, 32), "<u4")
        expected[0, :2] = [0x7f000001, 0xff000007]
        expected[1, 0] = 0xc0   # sign and mantissa of -3
        expected[5, 0] = 1      # exponent delta
        expected[7:] = 0x3f803f80
        expected[7, 0] = 0x3f808000
        return a, expected

    def test_literal_and_compact_tiles_in_one_projection(self):
        a, expected = self.example()
        image = pack._encode(a)
        self.assertEqual(image.tobytes(), expected.tobytes())
        a[3, 10] = np.nextafter(np.float32(1), np.float32(2))
        with self.assertRaisesRegex(ValueError, "high-word"):
            pack._encode(a)

    def test_onnx_to_archives_without_runtime(self):
        # Pinned model data is not needed to exercise the real index and encoder.
        model = ModelProto()
        model.graph.name = "mini"
        add = model.graph.initializer.append
        roles = ("attn.q", "attn.k", "attn.v", "attn.o", "mlp.gate", "mlp.up", "mlp.down")
        idx = []
        for i in range(30):
            prefix = f"model.layers.{i}."
            for j, role in enumerate(roles):
                exponent = 124 + j
                a = np.full((8, 64), 2.0 ** (exponent - 127), "<f4")
                add(numpy_helper.from_array(a, prefix + role + "_proj.MatMul.weight"))
                idx.append(struct.pack("<I", exponent << 24 | 1) + bytes(7 * 128 - 4))
            add(numpy_helper.from_array(np.array([i], "<f4"), prefix + "input_layernorm.weight"))
            add(numpy_helper.from_array(np.array([-i], "<f4"), prefix + "post_attention_layernorm.weight"))
        add(numpy_helper.from_array(np.array([30], "<f4"), "model.layers.30.final_norm_layernorm.weight"))
        add(numpy_helper.from_array(np.array([[7], [8]], "<f4"), "cos_cache"))
        add(numpy_helper.from_array(np.array([[9], [10]], "<f4"), "sin_cache"))
        # ONNX has tokens as rows. Expect signed zero and the exponent delta
        # in their original positions after transposing back.
        table, expected = self.example()
        add(numpy_helper.from_array(table.T, "model.embed_tokens.weight"))
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            model_file = directory / "model.onnx"
            model_file.write_bytes(model.SerializeToString())
            # Block even a transitive runtime import in a clean interpreter.
            script = """
import sys
class NoRuntime:
    def find_spec(self, name, *args):
        if name == 'onnxruntime':
            raise AssertionError(name)
sys.meta_path.insert(0, NoRuntime())
from pathlib import Path
from tools.qwen4 import sycl_prepare as pack
pack.TABLE_SIZE, pack.TABLE = int(sys.argv[2]), sys.argv[3]
p = Path(sys.argv[1])
with p.open('rb') as f:
    pack._pack(f, p, p.parent)
"""
            proc = subprocess.run([sys.executable, "-B", "-c", script, str(model_file),
                                   str(expected.nbytes), digest(expected)],
                                  cwd=Path(__file__).resolve().parents[1], capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            scales = np.array([[i, -i, i+1] for i in range(30)], "<f4").tobytes()
            tail = struct.pack("<4f", 7, 9, 8, 10) + expected.tobytes()
            self.assertEqual((directory / "extra.bin").read_bytes(), scales + tail)
            image = (directory / "tiles.aiproj").read_bytes()
            self.assertEqual(struct.unpack_from("<8sII", image), (b"AIMPRJ1\n", 2, 210))
            self.assertEqual(image[16:48].hex(), pack._SOURCE_ID)
            self.assertEqual(image[48:80].hex(), pack._PAYLOAD)
            self.assertEqual(image[11904:], b"".join(idx))
            for i, payload in enumerate(idx):
                record = struct.unpack_from("<IIQQ32s", image, 80 + 56*i)
                self.assertEqual(record, (8, 64, 11904 + i*len(payload), len(payload),
                                          sha256(payload).digest()))


class Preparation(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "półka z wagami"
        self.root.mkdir()
        self.model = self.root / "model.onnx"
        self.tokenizer = self.root / "tokenizer.json"
        self.target = self.root / "wyjście"
        self.model.write_bytes(b"model")
        self.tokenizer.write_bytes(b"t" * 2104556)
        pins = patch.multiple(pack, MODEL=digest(b"model"), TOKENIZER=digest(self.tokenizer.read_bytes()),
                              EXTRA=digest(b"extra"), TILES=digest(b"tiles"))
        pins.start()
        self.addCleanup(pins.stop)

    def prepare(self, tiles=b"tiles"):
        def write(source, path, staged):
            (staged / "extra.bin").write_bytes(b"extra")
            (staged / "tiles.aiproj").write_bytes(tiles)

        with patch.object(pack, "_pack", side_effect=write):
            pack.prepare(self.model, self.tokenizer, self.target)

    def test_no_paths_and_pin_checks(self):
        self.prepare()
        pack.validate(self.target)
        manifest = self.target / "manifest.json"
        doc = json.loads(manifest.read_bytes())
        self.assertEqual(doc["format"], "smol-sycl-2")
        self.assertEqual(doc["tied_table"], dict(format="A", sha256=pack.TABLE,
                                                offset=273152, size=43208960, shape=[576, 49152]))
        self.assertEqual(doc["model_sha256"], pack.MODEL)
        names = {"extra.bin", "tiles.aiproj", "tokenizer.json"}
        self.assertEqual(set(doc["files_sha256"]), names)
        self.assertNotIn(str(self.root), json.dumps(doc, ensure_ascii=False))
        for name in sorted(names | {"manifest.json"}):
            with self.subTest(name=name):
                path = self.target / name
                original = path.read_bytes()
                path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
                with self.assertRaises(ValueError):
                    pack.validate(self.target)
                path.unlink()
                with self.assertRaises(ValueError):
                    pack.validate(self.target)
                path.write_bytes(original)
        # Replacing a weight and recording its new hash is not sufficient.
        (self.target / "extra.bin").write_bytes(b"x")
        doc["files_sha256"]["extra.bin"] = digest(b"x")
        manifest.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            pack.validate(self.target)

    def test_dense_or_mislabeled_bundle_requires_new_directory_and_is_left_intact(self):
        self.prepare()
        path = self.target / "manifest.json"
        doc = json.loads(path.read_bytes())
        doc["format"] = "smol-sycl-1"
        for label in ("wrong label", "old dense format"):
            with self.subTest(label=label):
                if label == "old dense format":
                    del doc["tied_table"]
                    doc["files_sha256"]["extra.bin"] = (
                        "966886b415790bb17d8f332db2d3535a32994d119178539e705d5261aa194d8e")
                path.write_bytes((json.dumps(doc, indent=2, sort_keys=True) + "\n").encode())
                original = {f.name: digest(f.read_bytes()) for f in self.target.iterdir()}
                with self.assertRaisesRegex(ValueError, "build and prepare.*new directory"):
                    pack.validate(self.target)
                with self.assertRaises(FileExistsError):
                    self.prepare()
                self.assertEqual({f.name: digest(f.read_bytes()) for f in self.target.iterdir()}, original)

    def test_failure_does_not_publish(self):
        self.model.write_bytes(b"other")
        with patch.object(pack, "_pack") as run:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                pack.prepare(self.model, self.tokenizer, self.target)
            run.assert_not_called()
        self.model.write_bytes(b"model")
        with self.assertRaisesRegex(ValueError, "tiles.aiproj"):
            self.prepare(b"wrong")
        with patch.object(pack, "_pack", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                pack.prepare(self.model, self.tokenizer, self.target)
        self.assertEqual(set(self.root.iterdir()), {self.model, self.tokenizer})

    def test_existing_and_concurrent_empty_destination(self):
        self.target.mkdir()
        with self.assertRaises(FileExistsError):
            self.prepare()
        staged = self.root / "staged"
        staged.mkdir()
        with self.assertRaises(OSError):
            pack._publish(staged, self.target)
        self.assertTrue(staged.is_dir())
        self.assertEqual(list(self.target.iterdir()), [])
