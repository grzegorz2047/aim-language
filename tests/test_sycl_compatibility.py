"""Use real manifest checks and file handles, with no native loader or GPU."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tools.qwen4 import sycl_build as build, sycl_engine as eng, sycl_prepare as pack


class MixedBundles(TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.library = self.root / "smol.dll"
        self.weights = self.root / "weights"
        self.weights.mkdir()

        def write(path, data):
            path.write_bytes(data)
            return sha256(data).hexdigest()

        runtimes = {name: write(self.root / name, name.encode()) for name in build.RUNTIMES}
        digest = write(self.library, b"packed decoder")
        stack.enter_context(patch.multiple(build, RUNTIMES=runtimes, VERIFIED_DLL=digest))
        record = dict(build._inputs(self.root), library={self.library.name: digest})
        build.manifest_path(self.library).write_bytes(json.dumps(record).encode())
        stack.enter_context(patch.multiple(
            pack, TOKENIZER=write(self.weights / "tokenizer.json", b"t" * 2104556),
            EXTRA=write(self.weights / "extra.bin", b"packed table"),
            TILES=write(self.weights / "tiles.aiproj", b"projections")))
        (self.weights / "manifest.json").write_bytes(pack._manifest())
        self.assertTrue(build.validate(self.library, self.root))
        pack.validate(self.weights)

        # Substitute only host-specific operations. Keep both validators intact.
        self.host = stack.enter_context(patch.object(eng, "os"))
        self.host.name, self.host.environ = "nt", {}
        stack.enter_context(patch.object(eng, "sys")).byteorder = "little"
        stack.enter_context(patch.object(eng, "_read_only", os.open))
        self.native = stack.enter_context(patch.object(eng, "c"))
        self.native.sizeof.return_value = 8

    def assert_rejected(self, reason):
        def snapshot():
            return {p: (p.stat().st_mtime_ns, sha256(p.read_bytes()).digest())
                    for p in self.root.rglob("*") if p.is_file()}

        initial = snapshot()
        for override in (False, True):
            with self.subTest(unverified=override):
                with self.assertRaisesRegex(ValueError, reason + ".*build and prepare.*new directory"):
                    with eng.Engine(self.library, self.root, self.weights, unverified=override):
                        self.fail("Entered an incompatible decoder")
                self.host.add_dll_directory.assert_not_called()
                self.native.WinDLL.assert_not_called()
                self.native.CDLL.assert_not_called()
                self.assertEqual(snapshot(), initial)

    def test_dense_library_and_packed_weights(self):
        self.library.write_bytes(b"dense decoder")
        record = dict(build._inputs(self.root), library={self.library.name: build._digest(self.library)})
        record["schema"] = "smol-sycl-build-v1"
        build.manifest_path(self.library).write_bytes(json.dumps(record).encode())
        self.assert_rejected("SYCL library")

    def test_packed_library_and_dense_weights(self):
        dense = self.weights / "extra.bin"
        dense.write_bytes(b"dense table")
        record = json.loads(pack._manifest())
        record["format"] = "smol-sycl-1"
        del record["tied_table"]
        record["files_sha256"]["extra.bin"] = sha256(dense.read_bytes()).hexdigest()
        (self.weights / "manifest.json").write_bytes((json.dumps(record, indent=2, sort_keys=True) + "\n").encode())
        self.assert_rejected("SYCL weights")
