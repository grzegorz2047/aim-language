"""Sprawdzenie całego archiwum AIMGG24 na małych GGUF bez pobierania modeli."""

from hashlib import sha256
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aim_lang.weights import archive
from aim_lang.weights import gguf as gguf_index


def gguf(*tensors):
    # Pierwsza luka, odwrócona kolejność wpisów, niezerowe wyrównanie i koniec.
    data = bytearray(b"\xda" * 32)
    entries = []
    for kind, width, body in tensors:
        data.extend(b"\x91" * (-len(data) % 32))
        name = f"tensor_{len(entries)}".encode()
        entries.append(struct.pack("<Q", len(name)) + name +
                       struct.pack("<IQIQ", 1, width, kind, len(data)))
        data.extend(body)
    index = struct.pack("<4sIQQ", b"GGUF", 3, len(entries), 0) + b"".join(reversed(entries))
    return index + b"\xe7" * (-len(index) % 32) + data + b"\x02\xa3\x00"


def mixed():
    rng = np.random.default_rng(591)
    f32 = (rng.integers(0x3900, 0x3D00, 4096, dtype="<u4") << 16).astype("<u4")
    f32[24:27] = [0x80000000, 0x7FA00005, 0x7F800000]
    tensors = [(0, f32.size, f32.tobytes()), (100, 7, b"\0other!")]
    # Współczynniki o różnych rozkładach dla różnych przedziałów skali.
    for kind, width in [(12, 144), (13, 176), (14, 210)]:
        blocks = 256
        raw = np.zeros((blocks, width), dtype="u1")
        codes = rng.integers(0, 4, (blocks, 128), dtype="u1")
        codes |= rng.integers(0, 4, (blocks, 128), dtype="u1") << 4
        if kind == 14:
            raw[:, 192:208] = [8, 80] * 8
            codes.reshape(blocks, 8, 16)[:, 1::2] += 0xCC
            raw[:, :128] = codes
        else:
            raw[:, 4:8] = [8, 8, 48, 48]
            codes[:, 32:64] += 0xCC
            codes[:, 64:] += 0x66
            raw[:, -128:] = codes
        tensors.append((kind, 256 * blocks, raw.tobytes()))
    return gguf(*tensors)


def single_item(raw, tag=0, first=None, second=b""):
    """Zbuduj ramkę z poprawnymi skrótami, także dla błędnej treści GGUF."""
    first = raw if first is None else first
    header = struct.pack("<8sQ", b"AIMGG24\n", len(raw))
    item = struct.pack("<BIII", tag, len(raw), len(first), len(second))
    data = header + item + first + second + sha256(raw).digest()
    return data + sha256(data).digest()


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.source = self.folder / "wzorzec.gguf"
        self.source.write_bytes(gguf((0, 1, bytes.fromhex("00 00 80 3f"))))
        self.packed = self.folder / "archiwum"
        self.dest = self.folder / "wynik.gguf"

    def assert_clean(self):
        self.assertFalse(self.dest.exists())
        self.assertEqual(list(self.folder.glob(".aim-gguf-*")), [])

    def test_roundtrip_mixed_deterministic(self):
        raw = mixed()
        self.source.write_bytes(raw)
        report = archive.pack(self.source, self.packed)
        twin = self.folder / "druga kopia"
        self.assertEqual(report, archive.pack(self.source, twin))
        blob = self.packed.read_bytes()
        self.assertEqual(blob, twin.read_bytes())
        self.assertEqual(report["tensors"], 5)
        self.assertEqual(report["chunks"], sum(report["methods"].values()))
        self.assertTrue({"raw", "zstd", "v", "q4_k", "q5_k", "q6_k"} <= report["methods"].keys())
        self.assertEqual(report["original_bytes"], len(raw))
        self.assertEqual(report["archive_bytes"], len(blob))
        self.assertEqual(report["saved_bytes"], len(raw) - len(blob))
        self.assertEqual(report["sha256"], sha256(raw).hexdigest())
        self.assertEqual(report["archive_sha256"], sha256(blob).hexdigest())
        self.assertIs(report["identical"], True)
        self.assertIs(report["integrity"], True)
        self.assertIsNone(archive.verify(self.packed)["identical"])
        verified = archive.verify(self.packed, self.source)
        self.assertIs(verified["identical"], True)
        self.assertIsNone(verified["first_mismatch_byte"])
        self.assertEqual(archive.unpack(self.packed, self.dest, reference=self.source), verified)
        self.assertEqual(self.dest.read_bytes(), raw)

    def test_shuffle_bf16_and_f16_preserves_bits_and_padding(self):
        rng = np.random.default_rng(16)
        words = rng.integers(0x3f00, 0x4000, 32769, dtype="<u2")
        words[:5] = [0x8000, 0x7fff, 0x7c00, 0xff80, 0x0001]
        raw = gguf(*[(typ, words.size, words.tobytes()) for typ in (1, 30)])
        self.source.write_bytes(raw)
        methods = archive.pack(self.source, self.packed)["methods"]
        self.assertEqual(methods["f16_shuffle"], 1)
        self.assertEqual(methods["bf16_shuffle"], 1)
        archive.unpack(self.packed, self.dest)
        self.assertEqual(self.dest.read_bytes(), raw)
        for n in (41, 42):
            with self.assertRaises(ValueError):
                archive._decode(archive.HALVES, n, archive.compress(bytes(41)), b"")

    def test_odd_number_of_q6_k_blocks_with_nonzero_alignment(self):
        raw = gguf((14, 256, bytes(210)), (2, 32, bytes(18)), (8, 32, bytes(34)))
        self.source.write_bytes(raw)
        archive.pack(self.source, self.packed)
        archive.unpack(self.packed, self.dest, reference=self.source)
        self.assertEqual(self.dest.read_bytes(), raw)

    def test_missing_archive_closes_reference(self):
        for fn, args in [(archive.verify, ()), (archive.unpack, (self.dest,))]:
            with self.source.open("rb") as ref:
                orig_open = Path.open
                def opening(path, *a, **kw):
                    return ref if path == self.source else orig_open(path, *a, **kw)
                with patch.object(Path, "open", opening), self.assertRaises(FileNotFoundError):
                    fn(self.packed, *args, reference=self.source)
                self.assertTrue(ref.closed)

    def test_multiple_chunks_and_no_reference(self):
        raw = gguf((0, 65537, bytes(4 * 65536) + bytes.fromhex("01 00 80 7f")))
        self.source.write_bytes(raw)
        archive.pack(self.source, self.packed, limit=len(raw))
        info = archive.unpack(self.packed, self.dest, limit=len(raw))
        self.assertIsNone(info["identical"])
        self.assertGreaterEqual(info["chunks"], 4)
        self.assertEqual(self.dest.read_bytes(), raw)

    def test_gguf_index_spanning_many_archive_chunks(self):
        # Małe fragmenty wymuszają ponowienie parsowania indeksu, także
        # kiedy pierwszy fragment nie mieści całego nagłówka GGUF.
        original = self.source.read_bytes()
        with patch.object(archive, "CHUNK", 13):
            packed = archive.pack(self.source, self.packed)
            self.assertGreater(packed["chunks"], 6)
            with patch.object(archive, "read_index", wraps=archive.read_index) as read:
                self.assertTrue(archive.verify(self.packed, self.source)["identical"])
                archive.unpack(self.packed, self.dest)
                self.assertEqual(read.call_count, 2)
        self.assertEqual(self.dest.read_bytes(), original)

    def test_bad_metadata_length_stops_at_the_first_chunk(self):
        # Mały limit testowy. Za długi napis trzeba odrzucić bez pobierania
        # drugiej ramki także wtedy, gdy jednocześnie przekracza rozmiar GGUF.
        with patch.object(gguf_index, "_MAX_INDEX", 128):
            for length, error in [(100, "przekracza"), (500, "przekracza"), (60, "Urwany")]:
                first = struct.pack("<4sIQQQ1sIQ", b"GGUF", 3, 1, 1, 1, b"x", 8, length)
                second = bytes(150 if length != 60 else 20)
                raw = first + second
                frames = b"".join(archive.ITEM.pack(archive.RAW, len(x), len(x), 0) + x
                                  for x in (first, second))
                content = archive.HEADER.pack(archive.MAGIC, len(raw)) + frames + sha256(raw).digest()
                self.packed.write_bytes(content + sha256(content).digest())
                for fn, args in [(archive.verify, ()), (archive.unpack, (self.dest,))]:
                    with self.subTest(length=length, function=fn.__name__):
                        with patch.object(archive, "_decode", wraps=archive._decode) as decode:
                            with self.assertRaisesRegex(ValueError, error):
                                fn(self.packed, *args)
                            self.assertEqual(decode.call_count, 1)
                        self.assert_clean()

    def test_index_exactly_at_limit_with_tensor_in_same_chunk(self):
        raw = self.source.read_bytes()
        # 24 B nagłówka i 40 B opisu tensora razem z nazwą tensor_0.
        with patch.object(gguf_index, "_MAX_INDEX", 64):
            self.packed.write_bytes(single_item(raw))
            self.assertTrue(archive.verify(self.packed, self.source)["identical"])
            archive.unpack(self.packed, self.dest)
        self.assertEqual(self.dest.read_bytes(), raw)
        with patch.object(gguf_index, "_MAX_INDEX", 63):
            with self.assertRaisesRegex(ValueError, "przekracza"):
                archive.verify(self.packed)

    def test_long_string_skipped_in_stream_across_chunk_boundaries(self):
        value = bytes(200_001)
        header = struct.pack("<4sIQQQ1sIQ", b"GGUF", 3, 1, 1, 1, b"x", 8, len(value))
        index = header + value + self.source.read_bytes()[24:64]
        raw = index + bytes(-len(index) % 32) + self.source.read_bytes()[64:]
        self.source.write_bytes(raw)
        with patch.object(archive, "CHUNK", 10003):
            archive.pack(self.source, self.packed)
            archive.unpack(self.packed, self.dest, reference=self.source)
        self.assertEqual(self.dest.read_bytes(), raw)

    def test_first_mismatch_in_body_padding_and_different_lengths(self):
        archive.pack(self.source, self.packed)
        raw = self.source.read_bytes()
        ref = self.folder / "inny.gguf"
        for at in (0, 7, 37, len(raw) - 5, len(raw) - 1):
            ref.write_bytes(raw[:at] + bytes([raw[at] ^ 1]) + raw[at + 1:])
            self.assert_mismatch(ref, at)
        for other in (raw[:-3], b"", raw + b"more"):
            ref.write_bytes(other)
            self.assert_mismatch(ref, min(len(raw), len(other)))

    def assert_mismatch(self, ref, offset):
        info = archive.verify(self.packed, ref)
        self.assertIs(info["integrity"], True)
        self.assertIs(info["identical"], False)
        self.assertEqual(info["first_mismatch_byte"], offset)
        with self.assertRaises(ValueError):
            archive.unpack(self.packed, self.dest, reference=ref)
        self.assert_clean()

    def test_output_must_be_new_even_if_original_name_is_reused(self):
        archive.pack(self.source, self.packed)
        for target in (self.source, self.packed):
            before = target.read_bytes()
            with self.assertRaises(ValueError):
                archive.pack(self.source, target)
            with self.assertRaises(ValueError):
                archive.unpack(self.packed, target)
            self.assertEqual(before, target.read_bytes())
        self.assert_clean()

    def test_output_created_during_compression_survives(self):
        compress = archive.compress

        def race(data):
            if not self.packed.exists():
                self.packed.write_bytes(b"other writer")
            return compress(data)

        with patch.object(archive, "compress", race), self.assertRaises((ValueError, FileExistsError)):
            archive.pack(self.source, self.packed)
        self.assertEqual(self.packed.read_bytes(), b"other writer")
        self.assert_clean()

    @unittest.skipUnless(os.name == "nt", "Nazwy zastrzeżone i rename w Windows")
    def test_windows_rename_needs_no_hard_links_and_checks_names_early(self):
        with patch.object(archive.os, "link", side_effect=AssertionError("hard link")):
            archive.pack(self.source, self.packed)
            archive.unpack(self.packed, self.dest)
            self.assertEqual(self.dest.read_bytes(), self.source.read_bytes())
        with patch.object(archive, "_encode") as encode:
            for name in ("aux.aimgg", "plik:inne.aimgg", "zly?.aimgg", "a" * 256):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    archive.pack(self.source, self.folder / name)
            encode.assert_not_called()
        self.assertEqual(list(self.folder.glob(".aim-gguf-*")), [])

    def test_inaccessible_output_path_is_rejected_before_encoding(self):
        error = OSError("zbyt długa ścieżka")
        with patch.object(Path, "lstat", side_effect=error) as check, \
                patch.object(archive, "_encode") as encode:
            with self.assertRaisesRegex(ValueError, "ścieżki wyjściowej") as caught:
                archive.pack(self.source, self.packed)
            self.assertIs(caught.exception.__cause__, error)
            check.assert_called_once()
            encode.assert_not_called()
        self.assertFalse(self.packed.exists())
        self.assert_clean()

    @unittest.skipUnless(os.name == "nt", "Usuwanie przy zamknięciu w Windows")
    def test_windows_denied_rename_leaves_no_temporary_file(self):
        before = set(self.folder.iterdir())
        with patch.object(archive.os, "rename", side_effect=PermissionError("rename")), \
                patch.object(archive.os, "unlink", side_effect=PermissionError("unlink")), \
                patch.object(archive, "_encode") as encode:
            with self.assertRaisesRegex(ValueError, "uprawnienia"):
                archive.pack(self.source, self.packed)
            encode.assert_not_called()
        self.assertEqual(set(self.folder.iterdir()), before)

    @unittest.skipUnless(os.name == "nt", "Limit długości ścieżki w Windows")
    def test_windows_staging_does_not_repeat_long_output_name(self):
        rename = os.rename

        def limited_rename(src, dst):
            if max(len(os.fsdecode(p).encode("utf-16-le")) for p in (src, dst)) >= 260 * 2:
                raise OSError("MAX_PATH")
            return rename(src, dst)

        with patch.object(archive.os, "rename", side_effect=limited_rename):
            for length in (240, 241, 259):
                with self.subTest(length=length):
                    target = self.folder / ("x" * (length - len(str(self.folder)) - 1))
                    report = archive.pack(self.source, target)
                    self.assertTrue(report["identical"])
                    self.assertTrue(archive.verify(target, self.source)["identical"])
        self.assert_clean()

    def test_posix_link_probe_before_encoding(self):
        with tempfile.TemporaryDirectory(dir=self.folder) as stage:
            staged = Path(stage) / "plik"
            with patch.object(archive.os, "link", side_effect=OSError("unsupported")):
                with self.assertRaisesRegex(ValueError, "dowiązania twardego"):
                    archive._stage_posix(staged)
            self.assertEqual(staged.stat().st_size, 0)
        self.assert_clean()

    def test_cleanup_error_after_publication_keeps_success(self):
        import shutil
        remove = shutil.rmtree

        def cleanup(path, **kwargs):
            remove(path)
            if not kwargs.get("ignore_errors", False):
                raise PermissionError("test sprzątania")

        with patch.object(tempfile.TemporaryDirectory, "_rmtree", side_effect=cleanup):
            report = archive.pack(self.source, self.packed)
        self.assertTrue(report["identical"])
        self.assertTrue(archive.verify(self.packed, self.source)["identical"])
        self.assert_clean()

    def test_limits_apply_to_pack_unpack_and_verify(self):
        size = self.source.stat().st_size
        with self.assertRaises(ValueError):
            archive.pack(self.source, self.packed, limit=size - 1)
        self.assertFalse(self.packed.exists())
        archive.pack(self.source, self.packed, limit=size)
        with self.assertRaises(ValueError):
            archive.verify(self.packed, limit=size - 1)
        with self.assertRaises(ValueError):
            archive.unpack(self.packed, self.dest, limit=size - 1)
        self.assert_clean()

    def test_failure_during_self_verification_cannot_publish_archive(self):
        with patch.object(archive, "_decode", side_effect=ValueError("test kontroli")):
            with self.assertRaisesRegex(ValueError, "test kontroli"):
                archive.pack(self.source, self.packed)
        self.assertFalse(self.packed.exists())
        self.assert_clean()

    def test_no_model_or_invalid_index_is_refused_even_with_correct_hashes(self):
        bad = [b"FAIL" + bytes(60), b"GGUF" + bytes(60),
               struct.pack("<4sIQQ", b"GGUF", 3, 0, 0),
               struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)]
        for content in bad:
            with self.subTest(header=content):
                self.source.write_bytes(content)
                with self.assertRaises(ValueError):
                    archive.pack(self.source, self.dest)
                self.assert_rejected(single_item(content))

    def assert_rejected(self, content):
        self.packed.write_bytes(content)
        with self.assertRaises(ValueError):
            archive.verify(self.packed)
        with self.assertRaises(ValueError):
            archive.unpack(self.packed, self.dest)
        self.assert_clean()

    def test_first_item_lengths_tags_and_zstd(self):
        raw = self.source.read_bytes()
        comp = archive.compress(raw)
        for tag, a, b in [(255, raw, b""), (0, raw[:-1], b""),
                          (0, raw[:-1], raw[-1:]), (1, b"garbage", b""),
                          (1, comp[:-1], b""), (1, comp + b"!", b""),
                          (1, comp + archive.compress(b""), b""),
                          (1, archive.compress(raw + b"extra"), b""),
                          (2, comp, b""), (12, comp, b"x")]:
            with self.subTest(tag=tag, first=len(a), second=len(b)):
                self.assert_rejected(single_item(raw, tag, a, b))
        valid = single_item(raw)
        for n, a, b in [(0, 0, 0), (1, 0, 0), (1, 2, 0), (len(raw) + 1, 1, 0),
                        (2**32 - 1, 1, 0), (len(raw), 1, 2**32 - 1)]:
            self.assert_rejected(valid[:16] + struct.pack("<BIII", 0, n, a, b) + valid[29:])

    def test_truncation_corruption_and_appended_bytes(self):
        blob = single_item(self.source.read_bytes())
        self.packed.write_bytes(blob)
        self.assertTrue(archive.verify(self.packed, self.source)["identical"])
        for end in (0, 7, 8, 15, 16, 28, 29, len(blob) - 65, len(blob) - 32, len(blob) - 1):
            self.assert_rejected(blob[:end])
        for i in (0, 8, 29, 70, len(blob) - 64, len(blob) - 1):
            self.assert_rejected(blob[:i] + bytes([blob[i] ^ 1]) + blob[i + 1:])
        self.assert_rejected(blob + b"\0")
        self.assert_rejected(blob[:8] + bytes([255]) * 8 + blob[16:])


if __name__ == "__main__":
    unittest.main()
