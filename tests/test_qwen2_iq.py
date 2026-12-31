"""Offline checks for Qwen2 IQ bindings. No GGUF checkpoint or inference required."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from aim_lang.weights.gguf import Tensor
from aim_lang.weights import iq


def _header():
    """Only the fixed profile's metadata, without its 7.9 GB payload."""
    def string(s):
        return struct.pack("<Q", len(s)) + s.encode("ascii")

    data = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 0, len(iq._META)))
    for key, (typ, value) in iq._META.items():
        data.extend(string(key) + struct.pack("<I", typ))
        if typ == 9:
            data.extend(struct.pack("<IQ", *value) + bytes(8 * value[1]))
        elif typ == 8:
            data.extend(string(value))
        else:
            data.extend(struct.pack("<I" if typ == 4 else "<f", value))
    return bytes(data)


def _tensors():
    start = 5979552
    result = []
    for name, typ, shape in iq._layout():
        block, size = iq._BLOCKS[typ]
        length = shape[0] // block * size * (shape[1] if len(shape) == 2 else 1)
        result.append(Tensor(name, typ, shape, start, length))
        start += length
    return result


class QwenIQ(unittest.TestCase):
    def test_sizes_and_layout(self):
        tensors = _tensors()
        iq._check_layout(tensors)
        self.assertEqual(len(tensors), 771)
        self.assertEqual(sum(t.size for t in tensors), 7926181888)
        self.assertEqual(tensors[4].size, 1146880)
        self.assertEqual(tensors[6].size, 6758400)
        self.assertEqual(tensors[-1].size, 30965760)
        for field in [dict(typ=16), dict(offset=1), dict(size=1146881), dict(shape=(1024, 5120))]:
            bad = tensors.copy()
            bad[4] = replace(bad[4], **field)
            with self.subTest(field=field), self.assertRaises(ValueError):
                iq._check_layout(bad)
        with self.assertRaises(ValueError):
            iq._check_layout(tensors[:-1])

    def test_architecture(self):
        header = _header()
        iq._metadata(BytesIO(header))
        for value in (b"qwen2", struct.pack("<f", 1e-6), struct.pack("<f", 1e6)):
            bad = header.replace(value, b"x" * len(value), 1)
            with self.subTest(value=value), self.assertRaises(ValueError):
                iq._metadata(BytesIO(bad))

    def test_pins_exclude_padding(self):
        data = b"headABCD..abc."
        tensors = [Tensor("first", 0, (1,), 4, 4), Tensor("second", 0, (1,), 10, 3)]
        full, pins = iq._hashes(BytesIO(data), tensors, len(data))
        self.assertEqual(full, sha256(data).hexdigest())
        self.assertEqual(pins, {"first": sha256(b"ABCD").hexdigest(),
                                "second": sha256(b"abc").hexdigest()})
        for bad in (data[:-1], data + b"x"):
            with self.assertRaises(ValueError):
                iq._hashes(BytesIO(bad), tensors, len(data))
        with self.assertRaises(ValueError):
            iq._hashes(BytesIO(data), tensors[::-1], len(data))

    def test_lowering_reads_graph_and_pins(self):
        tensors = _tensors()
        graph = iq._graph("q32.gguf", tensors)
        pins = {t.name: sha256(t.name.encode()).hexdigest() for t in tensors}
        text, raw = iq._format(graph, "q32.aimdata", pins)
        self.assertEqual(text.count("aim.iq.QwenBlock("), 64)
        self.assertEqual(len(graph.graph.value_info), 65)
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "q32.aim"
            source.with_suffix(".aimdata").write_bytes(raw)
            source.write_bytes(text.encode())
            lines = iq._lower(source, graph, pins).decode("ascii").splitlines()
            self.assertEqual(len(lines), 772)
            self.assertEqual(lines[0], f"AIMIQ1 q32.gguf 7932161440 {iq.FILE_SHA256} 152064")
            self.assertEqual(lines[2], "output_norm.weight 0 5120 1 541244832 20480 "
                             + pins["output_norm.weight"])
            self.assertEqual(lines[-1], "blk.63.ffn_up.weight 29 5120 27648 7901195680 30965760 "
                             + pins["blk.63.ffn_up.weight"])
            for part in [text.replace(pins["output.weight"], "a" * 64, 1),
                         text.replace("aim.iq.QwenBlock(", "aim.iq.Embedding(", 1)]:
                source.write_bytes(part.encode())
                with self.assertRaises(ValueError):
                    iq._lower(source, graph, pins)

    def test_verify_requires_original_and_complete_sidecars(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "q32.gguf"
            source.write_bytes(b"GGUF")
            with self.assertRaises(ValueError):
                iq.convert(source, verify=True)
            with self.assertRaises(ValueError):
                iq.convert(source)
            self.assertEqual(list(Path(tmp).iterdir()), [source])

    def test_verify_detects_damaged_artifacts_without_repair(self):
        # Exercise the real hashes and file round trip with one byte per role.
        # The fixed GGUF schema and size checks have separate tests above.
        tensors = [replace(t, size=1, offset=i) for i, t in enumerate(_tensors())]
        data = bytes(i % 251 for i in range(len(tensors)))
        with TemporaryDirectory() as tmp, patch.multiple(
                iq, FILE_SIZE=len(data), FILE_SHA256=sha256(data).hexdigest(),
                read_index=lambda f: tensors, _metadata=lambda f: None,
                _check_layout=lambda tensors: None):
            source = Path(tmp) / "q32.gguf"
            source.write_bytes(data)
            report = iq.convert(source)
            self.assertEqual(report["copied_weight_bytes"], 0)
            self.assertEqual(report["plan_sha256"], iq.convert(source, verify=True)["plan_sha256"])
            with self.assertRaises(ValueError):
                iq.convert(source)
            for ext in (".gguf", ".aim", ".aimdata", ".plan"):
                target = source.with_suffix(ext)
                saved = target.read_bytes()
                changed = bytes([saved[0] ^ 1]) + saved[1:]
                target.write_bytes(changed)
                with self.subTest(ext=ext), self.assertRaises(ValueError):
                    iq.convert(source, verify=True)
                self.assertEqual(target.read_bytes(), changed)
                target.write_bytes(saved)

    def test_domain_contract_and_hidden_shapes(self):
        from aim_lang.net.multi import _ranges, _imports
        tensors = _tensors()
        m = iq._graph("q32.gguf", tensors)
        ranges = _ranges(m, Path("q32.onnx"))
        iq._check_graph(m, ranges)
        for field in ("version", "op", "swap", "link", "hidden", "attribute"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                bad = iq._graph("q32.gguf", tensors)
                op = bad.graph.node[5]
                if field == "version":
                    bad.opset_import[1].version = 2
                elif field == "op":
                    op.op_type = "Other"
                elif field == "swap":
                    op.input[2], op.input[3] = op.input[3], op.input[2]
                elif field == "link":
                    op.input[0] = "h0"
                elif field == "hidden":
                    bad.graph.value_info[0].type.tensor_type.shape.dim[1].dim_value = 512
                else:
                    op.attribute.add(name="unexpected", i=1)
                _imports(bad)
                iq._check_graph(bad, ranges)

    def test_cli_must_reject_another_model(self):
        from contextlib import redirect_stdout
        import json
        from io import StringIO
        from aim_lang.weights.cli import main
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "q32.gguf"
            path.write_bytes(b"GGUF")
            with redirect_stdout(StringIO()) as f:
                self.assertEqual(main(["bind-iq", str(path), "--json"]), 2)
            self.assertFalse(json.loads(f.getvalue())["ok"])
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_file_name_rules_and_symlinks(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name in ("bad file.gguf", "model..test.gguf", ".gguf", "no-extension"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    iq.convert(d / name)
            source = d / "q32.gguf"
            try:
                source.symlink_to(d / "other.gguf")
            except OSError:
                self.skipTest("symlinks unavailable")
            with self.assertRaisesRegex(ValueError, "dowiązanie"):
                iq.convert(source)
