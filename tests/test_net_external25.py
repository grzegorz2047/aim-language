"""Zewnętrzne tensory ONNX bez wczytywania całego pliku wag."""

from hashlib import sha256
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from onnx import TensorProto as T

from aim_lang.net.external import (
    ExternalRange, MAX_CHUNK_BYTES, MAX_RANGE_BYTES, MissingExternal, check_external,
    digest_external, external_range, iter_external,
)


def tensor(dtype=T.FLOAT, dims=(2,), name="data.bin", **fields):
    value = T(name="w", data_type=dtype, dims=dims, data_location=T.EXTERNAL)
    if name is not None:
        value.external_data.add(key="location", value=name)
    for k, v in fields.items():
        value.external_data.add(key=k, value=str(v))
    return value


class ExternalDescription(unittest.TestCase):
    def test_sizes_and_packed_tails(self):
        for dtype, dims, size in [
            (T.BOOL, (), 1), (T.FLOAT16, (2, 3), 12), (T.FLOAT, (), 4),
            (T.BFLOAT16, (3,), 6), (T.COMPLEX64, (2,), 16), (T.COMPLEX128, (), 16),
            (17, (3,), 3), (24, (5,), 5), (21, (3, 3), 5), (22, (1,), 1),
            (23, (3,), 2), (25, (5,), 2), (26, (4,), 1),
            (27, (4,), 3), (28, (5,), 4),
        ]:
            with self.subTest(dtype=dtype, dims=dims):
                value = tensor(dtype, dims, length=size)
                self.assertEqual(external_range(value), ExternalRange("data.bin", 0, size))
                with self.assertRaises(ValueError):
                    external_range(tensor(dtype, dims, length=size + 1))

    def test_metadata_only_and_large_offsets(self):
        value = tensor(T.UINT8, (1 << 28,), "model.onnx.data",
                       offset=24_000_000_000, length=1 << 28, checksum="a" * 40)
        with patch("os.open", side_effect=AssertionError), patch.object(
                Path, "stat", side_effect=AssertionError):
            region = external_range(value, model_path="missing/text.onnx")
            self.assertEqual(region, ExternalRange("model.onnx.data", 24_000_000_000, 1 << 28))
            self.assertEqual(external_range(tensor()), ExternalRange("data.bin", 0, 8, True))

    def test_rejects_mixed_invalid_and_unbounded_metadata(self):
        duplicate = tensor()
        duplicate.external_data.add(key="location", value="other.bin")
        raw, embedded, segment, default = (tensor() for _ in range(4))
        raw.raw_data = b""
        embedded.float_data.append(1)
        segment.segment.begin = 0
        default.data_location = T.DEFAULT
        for bad in [
            duplicate, raw, embedded, segment, default, tensor(name=None),
            tensor(T.STRING), tensor(T.UNDEFINED), tensor(255), tensor(dims=(0,)),
            tensor(dims=(-1,)), tensor(dims=(1,) * 33), tensor(dims=(1 << 62, 1 << 62)),
            tensor(basepath="outside"), tensor(checksum="not a hash"),
            tensor(offset=(1 << 63) - 7), tensor(length=0), tensor(length=7), tensor(length=9),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                external_range(bad)
        for text in ["", "+8", "٨", "-1", "8.0", "0x8", " 8", "8\n", "0" * 50]:
            for field in ("offset", "length"):
                with self.subTest(text=text, field=field), self.assertRaises(ValueError):
                    external_range(tensor(**{field: text}))

    def test_rejects_unsafe_paths_on_every_platform(self):
        for location in [
            "", "./weights", "..", "x/../y", "x/./y", "//share/file", "/root/path",
            r"\\server\store", r"\\?\C:\file", r"a\b", "C:/file", "d:path", "file:$DATA",
            "x//file", "x/", "bad\x00", "x\n", "x|y", "a?", "a*", "dir. /x", "dir./x",
            "Nul", "a/CoN.bin", "LPT1 .bin", "com0", "COM¹.bin", "COM²", "lpt³",
            "aux", "PRN", "CONIN$", "conout$.txt", "clock$", "a" * 256, "a/" * 2050,
        ]:
            with self.subTest(location=location), self.assertRaises(ValueError):
                external_range(tensor(name=location))
        with self.assertRaises(ValueError):
            external_range(tensor(name="MOdel.onnx"), model_path=r"C:\test\model.onnx")

    def test_direct_range_construction_keeps_limits(self):
        for args in [
            ("../weights", 0, 2), ("weights", 0, MAX_RANGE_BYTES + 1),
            ("weights", 0, 0), ("weights", -1, 2), ("weights", True, 2),
            ("weights", 1 << 63, 2), ("weights", 0, 1.0), ("weights", 0, 2, 1),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                ExternalRange(*args)


class ExternalReader(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "text.onnx"
        self.model.write_bytes(b"model")
        self.file = self.root / "data.bin"
        self.data = b"head01234567tail"
        self.file.write_bytes(self.data)
        self.part = external_range(tensor(offset=4, length=8))

    def test_chunks_seek_and_digest_only_requested_bytes(self):
        calls = []
        open_fd = os.fdopen

        def observe(fd, *args, **kwargs):
            stream = open_fd(fd, *args, **kwargs)
            read = stream.read

            def limited(size):
                calls.append((stream.tell(), size))
                return read(size)

            stream.read = limited
            return stream

        with patch("os.fdopen", observe):
            check_external(self.model, self.part)
            self.assertEqual(calls, [])
            self.assertEqual(list(iter_external(self.model, self.part, chunk_size=3)),
                             [b"012", b"345", b"67"])
            self.assertEqual(calls, [(4, 3), (7, 3), (10, 2)])
        self.assertEqual(digest_external(self.model, self.part, chunk_size=1),
                         sha256(b"01234567").hexdigest())
        self.assertEqual(self.file.read_bytes(), self.data)

    def test_unicode_subfolder_implicit_length_must_reach_eof(self):
        folder = self.root / "wagi"
        folder.mkdir()
        (folder / "ł.bin").write_bytes(self.data)
        part = external_range(tensor(name="wagi/ł.bin", offset=8))
        self.assertEqual(b"".join(iter_external(self.model, part)), self.data[8:])
        with self.assertRaises(ValueError):
            check_external(self.model, external_range(tensor(offset=4)))

    def test_limits_fail_before_reading(self):
        for kwargs in ({"chunk_size": MAX_CHUNK_BYTES + 1}, {"chunk_size": 0},
                       {"chunk_size": True}, {"max_bytes": 7}, {"max_bytes": 8.0}):
            with self.subTest(kwargs=kwargs), patch("os.open", side_effect=AssertionError):
                with self.assertRaises(ValueError):
                    digest_external(self.model, self.part, **kwargs)

    def test_absence_is_distinct_from_truncation(self):
        self.file.write_bytes(self.data[:11])
        with self.assertRaises(ValueError) as err:
            check_external(self.model, self.part)
        self.assertNotIsInstance(err.exception, MissingExternal)
        self.file.unlink()
        with self.assertRaises(MissingExternal):
            digest_external(self.model, self.part)
        self.file.mkdir()
        with self.assertRaises(ValueError) as err:
            check_external(self.model, self.part)
        self.assertNotIsInstance(err.exception, MissingExternal)

    def test_file_shortened_during_streaming(self):
        chunks = iter_external(self.model, self.part, chunk_size=2)
        self.addCleanup(chunks.close)
        self.assertEqual(next(chunks), b"01")
        with self.file.open("r+b") as output:
            output.truncate(6)
        with self.assertRaises(ValueError):
            next(chunks)

    def test_collision_and_hard_link(self):
        with self.assertRaisesRegex(ValueError, "koliduje"):
            check_external(self.model, ExternalRange("TEXT.ONNX", 0, 1))
        alias = self.root / "alias"
        try:
            os.link(self.model, alias)
        except OSError as exc:
            self.skipTest(str(exc))
        with self.assertRaisesRegex(ValueError, "kolizja"):
            check_external(self.model, ExternalRange(alias.name, 0, 1))

    def test_symbolic_link_in_each_position(self):
        directory = self.root / "dir"
        directory.mkdir()
        (directory / "data.bin").write_bytes(self.data)
        if os.name == "nt":
            # Junction nie wymaga przywileju tworzenia symlinków na Windows.
            import _winapi
            _winapi.CreateJunction(str(directory), str(self.root / "sub"))
        else:
            (self.root / "sub").symlink_to(directory, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "dowiązanie"):
            check_external(self.model, ExternalRange("sub/data.bin", 0, 8))
        alias = self.root / "alias"
        try:
            alias.symlink_to(self.file)
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
            # Bez przywileju sprawdź reakcję na symlink zwrócony przez lstat.
            link = os.stat_result((stat.S_IFLNK, *([0] * 9)))
            with patch.object(Path, "lstat", side_effect=[self.model.stat(), link]):
                with self.assertRaisesRegex(ValueError, "dowiązanie"):
                    check_external(self.model, ExternalRange("alias", 0, 8))
            return
        with self.assertRaisesRegex(ValueError, "dowiązanie"):
            check_external(self.model, ExternalRange("alias", 0, 8))


if __name__ == "__main__":
    unittest.main()
