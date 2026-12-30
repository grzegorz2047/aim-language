"""AIMIQ1 plan checks use only a synthetic table and two small files."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.qwen4 import qwen32_plan as check


class PlanChecks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tsv = self.root / "tensors.tsv"
        self.plan = self.root / "q32.plan"
        # TSV order differs from file order. A vector needs ne1=1 in the plan.
        manifest = (f"a\t0\t8\t96\t32\t{'a'*64}\n"
                    f"b\t29\t256,1\t32\t56\t{'b'*64}\n").encode()
        self.original = (f"AIMIQ1 q32.gguf 128 {'c'*64} 152064\n"
                         f"b 29 256 1 32 56 {'b'*64}\n"
                         f"a 0 8 1 96 32 {'a'*64}\n").encode()
        self.tsv.write_bytes(manifest)
        self.plan.write_bytes(self.original)
        profile = {"b": (29, (256, 1)), "a": (0, (8,))}
        config = patch.multiple(check.weights, MANIFEST_SHA256=sha256(manifest).hexdigest(),
                                MODEL_SHA256="c"*64, MODEL_BYTES=128, DATA_OFFSET=32,
                                expected_tensors=lambda: profile)
        config.start()
        self.addCleanup(config.stop)
        reference = patch.object(check, "Q32_PLAN_SHA256", sha256(self.original).hexdigest())
        reference.start()
        self.addCleanup(reference.stop)

    def test_exact_and_renamed_basename_no_weights(self):
        expected = sha256(self.original).hexdigest()
        result = check.verify_plan(self.plan, self.tsv)
        self.assertEqual(result["plan_sha256"], expected)
        renamed = self.root / "Qwen2.5-32B-Instruct.i1-IQ1_M.plan"
        renamed.write_bytes(self.original.replace(b"q32.gguf", renamed.with_suffix(".gguf").name.encode()))
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(check.main(["--plan", str(renamed), "--manifest", str(self.tsv)]), 0)
        result = json.loads(out.getvalue())
        self.assertEqual(result["scope"], "plan_and_manifest_only")
        self.assertEqual(result["weight_bytes_read"], 0)
        self.assertEqual(result["normalized_plan_sha256"], expected)
        self.assertEqual(result["plan_sha256"], sha256(renamed.read_bytes()).hexdigest())
        self.assertFalse(any(self.root.glob("*.gguf")))

    def test_header_and_operand_corruption(self):
        for old, new in ((b"AIMIQ1", b"AIMIQ2"), (b"q32.gguf", b"elsewhere.gguf"),
                         (b"q32.gguf", b"../q32.gguf"), (b"128", b"127"), (b"152064", b"152065"),
                         (b"c"*64, b"a"*64), (b"b 29", b"a 29"), (b"29", b"10"),
                         (b"256 1", b"1 256"), (b"32 56", b"33 56"), (b"32 56", b"32 64"),
                         (b"8 1 96", b"8 96"), (b"a"*64, b"f"*64), (b"\n", b"\r\n")):
            with self.subTest(old=old, new=new), self.assertRaisesRegex(ValueError, "line"):
                self.plan.write_bytes(self.original.replace(old, new))
                check.verify_plan(self.plan, self.tsv)

    def test_missing_duplicate_reordered_and_extra_bytes(self):
        header, first, last = self.original.splitlines(keepends=True)
        for data in (header + first, header + first + first, header + last + first,
                     self.original[:-1], self.original + b"\x00", b"\xef\xbb\xbf" + self.original):
            self.plan.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "line"):
                check.verify_plan(self.plan, self.tsv)

    def test_wrong_tsv_or_wrong_reference(self):
        with patch.object(check, "Q32_PLAN_SHA256", "0"*64), self.assertRaisesRegex(ValueError, "digest"):
            check.verify_plan(self.plan, self.tsv)
        self.tsv.write_bytes(self.tsv.read_bytes().replace(b"b"*64, b"c"*64))
        self.plan.write_bytes(self.original.replace(b"b"*64, b"c"*64))
        with redirect_stderr(StringIO()) as err:
            self.assertEqual(check.main(["--plan", str(self.plan), "--manifest", str(self.tsv)]), 2)
        self.assertIn("manifest SHA-256", err.getvalue())

    def test_unsafe_inputs_rejected_before_open(self):
        for name in ("bad file.plan", "a..b.plan", "weights.gguf"):
            with self.assertRaisesRegex(ValueError, "basename"):
                check.verify_plan(self.root / name, self.tsv)
        self.plan.write_bytes(bytes((256 << 10) + 1))
        with self.assertRaisesRegex(ValueError, "small regular file"):
            check.verify_plan(self.plan, self.tsv)
        with patch.object(Path, "is_symlink", return_value=True), self.assertRaisesRegex(ValueError, "link"):
            check.verify_plan(self.plan, self.tsv)
