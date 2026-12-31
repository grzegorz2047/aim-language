"""Small filesystem fixtures for bind-iq. No model or native executor."""
from contextlib import ExitStack
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aim_lang.weights import iq


class BindingFiles(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.path = self.root / "q32.gguf"
        self.path.write_bytes(b"test")
        stack.enter_context(patch.object(iq, "FILE_SIZE", 4))

    def test_open_handle_and_path_match_on_this_filesystem(self):
        with self.path.open("rb") as f:
            self.assertEqual(iq._snapshot(self.path.lstat()), iq._snapshot(os.fstat(f.fileno())))

    def test_only_windows_ignores_different_ctime_between_stat_apis(self):
        original = dict(st_mode=stat.S_IFREG, st_dev=3, st_ino=5, st_size=4,
                        st_mtime_ns=100, st_ctime_ns=15)

        def snap(**update):
            return iq._snapshot(SimpleNamespace(**{**original, **update}))

        for platform in ("nt", "posix"):
            with patch.object(iq, "os", SimpleNamespace(name=platform)):
                self.assertEqual(snap() == snap(st_ctime_ns=-11644473600000000000), platform == "nt")
                self.assertNotEqual(snap(), snap(st_ino=6))
                self.assertNotEqual(snap(), snap(st_dev=4))
                self.assertNotEqual(snap(), snap(st_mtime_ns=101))
                with self.assertRaises(ValueError):
                    snap(st_size=3)
                with self.assertRaises(ValueError):
                    snap(st_mode=stat.S_IFDIR)

    def test_windows_reserved_names_and_overlong_sidecar_fail_before_open(self):
        # The last GGUF basename fits in 255 bytes. Its .aimdata sibling exceeds it.
        for name in ("NUL.gguf", "Con.x.gguf", "LpT1.gguf", "COM9.foo.gguf", "a" * 250 + ".gguf"):
            with self.subTest(name=name), patch.object(Path, "open") as opening:
                with self.assertRaises(ValueError):
                    iq.convert(self.root / name)
                opening.assert_not_called()

    def convert_with_stub_graph(self, lower):
        with ExitStack() as stack:
            for name, result in (("read_index", []), ("_metadata", None), ("_check_layout", None),
                                 ("_hashes", (iq.FILE_SHA256, {})), ("_graph", None),
                                 ("_format", ("source", b"asset"))):
                stack.enter_context(patch.object(iq, name, return_value=result))
            stack.enter_context(patch.object(iq, "_lower", side_effect=lower))
            iq.convert(self.path)

    def test_rollback_leaves_replacement_intact_and_removes_own_file(self):
        source = self.path.with_suffix(".aim")
        asset = self.path.with_suffix(".aimdata")

        def replace_and_fail(*args):
            self.assertEqual(asset.read_bytes(), b"asset")
            other = self.root / "replacement"
            other.write_bytes(b"someone else's data")
            other.replace(asset)
            raise ValueError("lowering failed")

        with self.assertRaisesRegex(ValueError, "lowering failed"):
            self.convert_with_stub_graph(replace_and_fail)
        self.assertEqual(asset.read_bytes(), b"someone else's data")
        self.assertFalse(source.exists())
        self.assertFalse(self.path.with_suffix(".plan").exists())
        self.assertEqual(self.path.read_bytes(), b"test")

    def test_locked_file_does_not_mask_failure_or_block_other_cleanup(self):
        source = self.path.with_suffix(".aim")
        asset = self.path.with_suffix(".aimdata")
        unlink = Path.unlink

        def lock_one(path, *args, **kwargs):
            if path == source:
                raise PermissionError("locked by another process")
            return unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", lock_one):
            with self.assertRaisesRegex(ValueError, "original failure") as failure:
                self.convert_with_stub_graph(ValueError("original failure"))
        if hasattr(failure.exception, "add_note"):
            self.assertIn(source.name, failure.exception.__notes__[0])
        self.assertFalse(asset.exists())
        self.assertEqual(source.read_bytes(), b"source")
        self.assertEqual(self.path.read_bytes(), b"test")

    def test_cli_shows_cleanup_notes_with_original_error(self):
        from contextlib import redirect_stdout
        from io import StringIO
        import json
        from aim_lang.weights.cli import main

        failure = ValueError("conversion failed")
        failure.__notes__ = ["Nie usunięto pliku test.aim"]
        with patch.object(iq, "convert", side_effect=failure), redirect_stdout(StringIO()) as out:
            self.assertEqual(main(["bind-iq", str(self.path), "--json"]), 2)
        error = json.loads(out.getvalue())["error"]
        self.assertIn("conversion failed", error)
        self.assertIn("test.aim", error)

    def test_cli_names_the_missing_or_existing_file(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from aim_lang.weights.cli import main

        def error(*args):
            with redirect_stderr(StringIO()) as err:
                self.assertEqual(main(["bind-iq", *args]), 2)
            return err.getvalue()

        absent = str(self.root / "other.gguf")
        for args in ((absent,), (absent, "--verify")):
            self.assertIn("Nie znaleziono pliku „" + absent, error(*args))
        source = self.path.with_suffix(".aim")
        message = error(str(self.path), "--verify")
        self.assertIn(f"Brak pliku „{source}”", message)
        source.write_bytes(b"mine")
        message = error(str(self.path))
        self.assertIn(f"Plik „{source}” już istnieje", message)
        self.assertEqual(source.read_bytes(), b"mine")

    def test_missing_sidecar_during_rollback_preserves_original_failure(self):
        def remove_and_fail(source, *args):
            source.unlink()
            raise ValueError("conversion interrupted")

        with self.assertRaisesRegex(ValueError, "conversion interrupted"):
            self.convert_with_stub_graph(remove_and_fail)
        self.assertEqual(list(self.root.iterdir()), [self.path])
