"""The fixed IQ ABI is checked even when an inspection cannot open the weights."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from aim_lang.weights import iq
from aim_lang.net import multi
from tests.test_qwen2_iq import _tensors


class BindingContract(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "q32.aim"
        self.tensors = _tensors()
        self.model = iq._graph("q32.gguf", self.tensors)
        self.pins = {t.name: sha256(t.name.encode()).hexdigest() for t in self.tensors}
        self.index = sha256("".join(
            f"{t.name}\t{t.typ}\t{','.join(map(str, t.shape))}\t{t.offset}\t{t.size}\t{self.pins[t.name]}\n"
            for t in sorted(self.tensors, key=lambda x: x.name)).encode()).hexdigest()

    def save(self):
        text, raw = iq._format(self.model, "q32.aimdata", self.pins)
        self.source.write_bytes(text.encode())
        self.source.with_suffix(".aimdata").write_bytes(raw)
        return text

    def test_inspect_pins_and_topology_without_gguf(self):
        text = self.save()
        with self.assertRaisesRegex(ValueError, "skrót"):
            multi.read_multi(text, self.source, inspect=True)
        with patch.object(iq, "MANIFEST_SHA256", self.index), patch.object(iq, "_verify_file") as verify:
            _, report = multi.read_multi(text, self.source, inspect=True)
            self.assertFalse(report["weights_verified"])
            for old, new in (("aim.iq.QwenBlock(", "aim.iq.Unknown("),
                             ("[f32; 152064]", "[f32; 11]"),
                             (self.pins["output.weight"], "0" * 64)):
                with self.subTest(field=old), self.assertRaises(ValueError):
                    multi.read_multi(text.replace(old, new, 1), self.source, inspect=True)
            verify.assert_not_called()

    def test_block_can_live_in_a_function_or_a_module(self):
        text = self.save()
        head, net = text.split("\nnet ", 1)
        size = net.split("aim.iq.QwenBlock(", 1)[1].split(")", 1)[0].count(",")
        names = [f"w{i}" for i in range(size)]
        ports = "".join(f", {name}: [u8; ?]" for name in names)
        block = (f'fn blok(h: [f32; "n", 5120]{ports}) -> [f32; "n", 5120] {{\n'
                 f'    let y = aim.iq.QwenBlock(h, {", ".join(names)})\n    return y\n}}\n')
        self.source.with_name("blok.aim").write_text(block, encoding="utf-8")
        local = f"{head}\n{block}\nnet " + net.replace("aim.iq.QwenBlock(", "blok(")
        module = head.replace("weights ", 'import "blok.aim" as q\nweights ', 1) + "\nnet " + net.replace(
            "aim.iq.QwenBlock(", "q.blok(")
        for name, program in (("blok", local), ("q.blok", module)):
            with (self.subTest(name=name), patch.object(iq, "MANIFEST_SHA256", self.index), patch.object(
                    iq, "_verify_file", return_value=(self.tensors, self.pins, None))):
                model, report = multi.read_multi(program, self.source)
                self.assertEqual(model.SerializeToString(), self.model.SerializeToString())
                self.assertEqual(report["functions"], {name: 64})

    def test_forged_asset_even_with_updated_checksum(self):
        for field in ("description", "offset", "metadata", "symbol", "filename"):
            self.model = iq._graph("q32.gguf", self.tensors)
            w = self.model.graph.initializer[0]
            if field == "description":
                w.doc_string = "GGML 29 5120 152064"
            elif field == "offset":
                w.external_data[1].value = "0"
            elif field == "metadata":
                self.model.metadata_props[0].value = "0" * 64
            elif field == "symbol":
                self.model.graph.value_info[0].type.tensor_type.shape.dim[0].dim_param = "other"
            else:
                w.external_data[0].value = "other.gguf"
            with self.subTest(field=field), patch.object(iq, "MANIFEST_SHA256", self.index):
                with self.assertRaises(ValueError):
                    multi.read_multi(self.save(), self.source, inspect=True)
                model = self.source.with_suffix(".onnx")
                model.write_bytes(self.model.SerializeToString())
                with patch.object(iq, "_verify_file") as verify, self.assertRaises(ValueError):
                    multi.translate_multi(model, self.source)
                verify.assert_not_called()

    def test_build_verifies_whole_gguf(self):
        text = self.save()
        with patch.object(iq, "MANIFEST_SHA256", self.index), patch.object(
                iq, "_verify_file", return_value=(self.tensors, self.pins, None)) as verify:
            _, report = multi.read_multi(text, self.source)
            self.assertTrue(report["weights_verified"])
            verify.assert_called_once_with(self.source.resolve().with_suffix(".gguf"), self.tensors)
            verify.side_effect = ValueError("Wrong GGUF")
            with self.assertRaisesRegex(ValueError, "Wrong GGUF"):
                multi.read_multi(text, self.source)
