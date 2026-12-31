"""Offline Q0b checks. No model file, network, accelerator, or native inference."""
from collections import Counter
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import replace
from hashlib import sha256
from io import BytesIO, StringIO
import json
from math import prod
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.qwen4 import qwen32_verify as q


def digest(b):
    return sha256(b).hexdigest()


def string(b):
    return pack("<Q", len(b)) + b


def field(key, kind, value):
    return string(key.encode()) + pack("<I", kind) + value


class Layout(unittest.TestCase):
    def test_exact_pinned_inventory_without_weights(self):
        specs = q.expected_tensors()
        self.assertEqual(len(specs), 771)
        self.assertEqual(Counter(k for k, _ in specs.values()),
                         {0: 321, 29: 312, 16: 64, 12: 64, 10: 9, 13: 1})
        self.assertEqual(specs["blk.7.ffn_down.weight"], (10, (27648, 5120)))
        self.assertEqual(specs["blk.8.ffn_down.weight"], (29, (27648, 5120)))
        self.assertEqual(specs["output.weight"], (13, (5120, 152064)))
        self.assertEqual(specs["token_embd.weight"], (10, (5120, 152064)))
        entries = []
        cursor = q.DATA_OFFSET
        for name, (kind, shape) in specs.items():
            block, width = q._BLOCKS[kind]
            size = prod(shape) // block * width
            entries.append(q.gguf.Tensor(name, kind, shape, cursor, size))
            cursor += size
        self.assertEqual(cursor, 7_932_161_440)
        self.assertEqual(q._layout(entries[::-1], specs, q.DATA_OFFSET, q.MODEL_BYTES), entries)
        # Five columns from the independent cloud inventory, excluding digests.
        index = "".join(f"{e.name}\t{e.typ}\t{','.join(map(str, e.shape))}\t{e.offset}\t{e.size}\n"
                        for e in sorted(entries, key=lambda e: e.name))
        self.assertEqual(digest(index.encode()), "3581899c855dcafef5e1dbd7761f6215303e29601452fe0b13348a733964c3a6")
        for changes in (dict(name="alien"), dict(name=entries[1].name), dict(typ=29),
                        dict(shape=(152064, 5120)), dict(size=1), dict(offset=1 << 64),
                        dict(offset=q.DATA_OFFSET + 32)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                q._layout([replace(entries[0], **changes), *entries[1:]], specs, q.DATA_OFFSET, cursor)

    def test_partial_block_rejected_even_with_a_valid_total_size(self):
        t = q.gguf.Tensor("x", 29, (128, 2), 0, 56)
        with self.assertRaisesRegex(ValueError, "Partial"):
            q._layout([t], {"x": (t.typ, t.shape)}, 0, 56)


class TinyModel(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.path = self.root / "mała próbka.gguf"
        self.manifest = self.root / "index.tsv"
        # One 256-weight row of each quantized type. Inter-tensor gaps contain
        # nonzero bytes that count only towards the whole-file hash.
        entries = [(29, 56), (10, 84), (16, 66), (12, 144), (13, 176)] + [(0, 32)] * 766
        specs, info, records, payload = {}, [], [], bytearray()
        for i, (kind, size) in enumerate(entries):
            name = f"tensor.{i}"
            ne = (8,) if kind == 0 else (256, 1)
            specs[name] = kind, ne
            payload.extend(b"\xff" * (-len(payload) % 32))
            info.append(string(name.encode()) + pack("<I", len(ne)) +
                        b"".join(pack("<Q", n) for n in ne) + pack("<IQ", kind, len(payload)))
            data = bytes([i % 251]) * size
            records.append((name, kind, "8" if kind == 0 else "256,1", len(payload), size, digest(data)))
            payload.extend(data)
        fields = [
            field("general.alignment", 4, pack("<I", 32)),
            field("tokenizer.ggml.eos_token_id", 4, pack("<I", 151645)),
            field("tokenizer.ggml.model", 8, string(b"gpt2")),
            field("tokenizer.ggml.tokens", 9, pack("<IQ", 8, 1) + string(b"abc")),
            field("tokenizer.ggml.add_bos_token", 7, b"\x00"),
            field("qwen2.rope.freq_base", 6, pack("<f", 1_000_000.0)),
            field("tokenizer.chat_template", 8, string(b"template")),
        ]
        meta = {k: q._METADATA[k] for k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.model",
                                             "tokenizer.ggml.add_bos_token", "qwen2.rope.freq_base")}
        meta["tokenizer.ggml.tokens"] = (9, (8, 1))
        meta["tokenizer.chat_template"] = (8, digest(b"template"))
        fields.extend(field(str(i), 4, bytes(4)) for i in range(48 - len(fields)))
        prefix = pack("<4sIQQ", b"GGUF", 3, 771, 48) + b"".join(fields + info)
        prefix += bytes(-len(prefix) % 32)
        self.model = prefix + payload
        self.path.write_bytes(self.model)
        self.tsv = "".join(f"{n}\t{k}\t{d}\t{len(prefix)+o}\t{s}\t{h}\n"
                           for n, k, d, o, s, h in sorted(records)).encode()
        stack.enter_context(patch.multiple(q, _METADATA=meta, DATA_OFFSET=len(prefix),
                                           MODEL_BYTES=len(self.model), PREFIX_SHA256=digest(prefix),
                                           MODEL_SHA256=digest(self.model), MANIFEST_SHA256=digest(self.tsv)))
        stack.enter_context(patch.object(q, "expected_tensors", return_value=specs))

    def test_payload_manifest_and_exclusive_output(self):
        args = ["--model", str(self.path), "--write-manifest", str(self.manifest)]
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(q.main(args), 0)
        self.assertEqual(json.loads(out.getvalue())["scope"], "model")
        self.assertEqual(self.manifest.read_bytes(), self.tsv)
        self.manifest.write_bytes(b"old")
        with redirect_stderr(StringIO()):
            self.assertEqual(q.main(args), 2)
        self.assertEqual(self.manifest.read_bytes(), b"old")

    def test_manifest_only_never_claims_to_have_verified_weights(self):
        self.path.unlink()
        self.manifest.write_bytes(self.tsv)
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(q.main(["--manifest", str(self.manifest)]), 0)
        summary = json.loads(out.getvalue())
        self.assertEqual(summary["scope"], "manifest_only")
        self.assertIsNone(summary["model_sha256"])
        for bad in (self.tsv[:-1], self.tsv.replace(b"\n", b"\r\n"), b"\xef\xbb\xbf" + self.tsv,
                    self.tsv.replace(b"256,1", b"256"), self.tsv.replace(b"\t8\t", b"\t8,1\t")):
            with self.assertRaisesRegex(ValueError, "manifest SHA"):
                q.parse_manifest(bad)

    def test_metadata_and_tokenizer_fail_before_payload(self):
        for old, new in ((b"GGUF", b"GGUV"), (b"gpt2", b"gpt3"), (b"template", b"Template"),
                         (pack("<I", 151645), pack("<I", 151643)), (b"abc", b"abx")):
            with self.subTest(old=old), patch.object(q, "_hash_stream") as stream:
                self.path.write_bytes(self.model.replace(old, new, 1))
                with self.assertRaises(ValueError):
                    q.verify_model(self.path)
                stream.assert_not_called()

    def test_truncation_padding_or_packed_weight_corruption(self):
        for offset in (0, 56, 64, 160, -1):
            with self.subTest(offset=offset):
                data = bytearray(self.model)
                data[q.DATA_OFFSET + offset if offset >= 0 else -1] ^= 1
                self.path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "GGUF SHA"):
                    q.verify_model(self.path)
        self.path.write_bytes(self.model[:-1])
        with self.assertRaisesRegex(ValueError, "regular"):
            q.verify_model(self.path)

    def test_bad_aggregate_prevents_publication(self):
        with patch.object(q, "MANIFEST_SHA256", "0" * 64), redirect_stderr(StringIO()):
            self.assertEqual(q.main(["--model", str(self.path), "--write-manifest", str(self.manifest)]), 2)
        self.assertFalse(self.manifest.exists())

    def test_stream_rejects_short_reads_or_trailing_bytes(self):
        t = q.gguf.Tensor("x", 0, (1,), 0, 4)
        for data in (b"abc", b"abcde"):
            with self.assertRaises(ValueError):
                q._hash_stream(BytesIO(data), b"", [t])

    def test_large_tensor_is_streamed_in_bounded_chunks(self):
        sizes = []

        class Observed(BytesIO):
            def readinto(self, dest):
                sizes.append(len(dest))
                return super().readinto(dest)

        data = bytes(1 << 20) + b"last"
        t = q.gguf.Tensor("x", 0, (len(data) // 4,), 0, len(data))
        actual, records = q._hash_stream(Observed(data), b"", [t])
        self.assertEqual(sizes, [1 << 20, 4])
        self.assertEqual(actual, digest(data))
        self.assertEqual(records, f"x\t0\t262145\t0\t1048580\t{actual}\n".encode())
