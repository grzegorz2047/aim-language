"""Niezależne próbki GGUF. Dane i odstępy mogą zawierać dowolne bajty."""

from base64 import b85decode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest

from aim_lang.weights import archive
from aim_lang.weights.gguf import read_index, Tensor


# Zapisane przez wydane AIM 26.0: aim gguf pack. Q2_K, IQ2_XXS i IQ1_M mają wiersze po 128 wag.
ARCHIVE_26_0 = b85decode(
    "K}k(VM=~@DBmn>b000000l)wN08jt`0000004TLD{UE?S0sv$JM@Lmg0{{R31ONeH0ssI2fC36)5C8xGAY&Z>002M("
    "Wo~2vU;qywP{Y&?AR>g_(0nsRGu<;4_HcpSEgS<oIIfT%5&<9p000mG00000001bpFa01OJpcd*r2zmmP6z=Y0000G"
    "000000000ewJ-f3AUyy82&Dl4G)@QsAOHXW5C8xG00000D77#BARs*e00^Z405nbr00aO400aO4000000Hvj+r3Bd^"
    "ZVYn{Wzq~!Xc~4Zr!E>>bMXA235mv`<?n>#J(X5CrhI}<Nd%=D>!UbVnC0`m*TeQ$foe^p^-kek+5")


def string(data):
    return pack("<Q", len(data)) + data


def header(tensors, fields=0):
    return pack("<4sIQQ", b"GGUF", 3, tensors, fields)


def field(key, kind, value):
    return string(key) + pack("<I", kind) + value


def align(n):
    return field(b"general.alignment", 4, pack("<I", n))


def info(name=b"x", typ=0, shape=(1,), offset=0):
    return (string(name) + pack("<I", len(shape)) +
            b"".join(pack("<Q", d) for d in shape) + pack("<IQ", typ, offset))


def model(entries, nbytes, metadata=(), alignment=32):
    raw = header(len(entries), len(metadata)) + b"".join(metadata) + b"".join(entries)
    return raw + b"\x00" * (-len(raw) % alignment) + b"\xa5" * nbytes


class GGUFIndexTests(unittest.TestCase):
    def reject(self, data):
        with self.assertRaisesRegex(ValueError, "GGUF"):
            read_index(BytesIO(data))

    def test_exact_sizes_sorted_no_padding_in_known_tensors(self):
        data = model([
            info(b"q6", 14, (256,), 896), info(b"q4", 12, (512, 2), 64),
            info(b"q5", 13, (256,), 704), info("ż".encode(), 0, (1, 1, 2, 1), 0),
        ], 1106, (align(64),), 64)
        head = len(data) - 1106
        self.assertEqual(head % 64, 0)
        f = BytesIO(data)
        f.seek(9)
        self.assertEqual(read_index(f), [
            Tensor("ż", 0, (1, 1, 2, 1), head, 8),
            Tensor("q4", 12, (512, 2), head + 64, 576),
            Tensor("q5", 13, (256,), head + 704, 176),
            Tensor("q6", 14, (256,), head + 896, 210),
        ])
        self.assertEqual(f.tell(), 0)
        self.assertEqual(f.read(), data)

    def test_unknown_types_use_remaining_interval(self):
        data = model([info(typ=100), info(b"f", offset=32), info(b"y", 101, offset=64)], 157)
        self.assertEqual([x.size for x in read_index(BytesIO(data))], [32, 4, 93])

    def test_types_without_own_coder_stay_bytes_for_any_row_width(self):
        # Ostrzejsza kontrola odcięłaby archiwa .aimgg zapisane przez wydane wersje.
        for typ in (10, 16, 29):
            for width in (128, 256):
                with self.subTest(typ=typ, width=width), TemporaryDirectory() as tmp:
                    data = model([info(b"w", typ, (width, 2)), info(b"end", offset=192)], 196)
                    self.assertEqual([t.size for t in read_index(BytesIO(data))], [192, 4])
                    source, packed, restored = (Path(tmp) / name for name in ("m.gguf", "m.aimgg", "n.gguf"))
                    source.write_bytes(data)
                    self.assertTrue(archive.pack(source, packed)["identical"])
                    archive.unpack(packed, restored)
                    self.assertEqual(restored.read_bytes(), data)

    def test_archive_written_by_release_26_still_opens(self):
        with TemporaryDirectory() as tmp:
            packed, restored = Path(tmp) / "m.aimgg", Path(tmp) / "m.gguf"
            packed.write_bytes(ARCHIVE_26_0)
            archive.unpack(packed, restored)
            self.assertEqual(sha256(restored.read_bytes()).hexdigest(),
                             "04d9206e0c730e65d20c4f681a762aa72e1a5b73f0fca00989c6a1e5ef84e43d")

    def test_metadata_arrays_of_strings_numbers_and_arrays(self):
        tokens = string(b"") + string(b"hello") + string(b"a" * 10000)
        fields = [
            field(b"tokenizer.ggml.tokens", 9, pack("<IQ", 8, 3) + tokens),
            field(b"tokenizer.ggml.scores", 9, pack("<IQ3f", 6, 3, 0.1, 0.2, 0.3)),
            field(b"nested", 9, pack("<IQIQqIQ", 9, 2, 11, 1, -22, 8, 0)),
            field(b"bool", 7, b"\x00"), field(b"title", 8, string(b"demo")),
            field(b"uint64", 10, pack("<Q", 123)), align(8),
        ]
        data = model([info(offset=8)], 12, fields, 8)
        self.assertEqual(read_index(BytesIO(data)), [Tensor("x", 0, (1,), len(data) - 4, 4)])

    def test_no_read_of_tensor_data(self):
        data = model([info()], 4)

        class IndexOnly(BytesIO):
            def read(self, n=-1):
                if n < 0 or self.tell() + n > len(data) - 4:
                    raise AssertionError("Próba odczytu wag")
                return super().read(n)

        self.assertEqual(read_index(IndexOnly(data))[0].size, 4)

    def test_all_truncations_of_minimal_model(self):
        data = model([info()], 4, [field(b"names", 9, pack("<IQ", 8, 1) + string(b"one"))])
        for i in range(len(data)):
            with self.subTest(length=i):
                self.reject(data[:i])

    def test_magic_version_byte_order_and_size_limits(self):
        huge = 2**64 - 1
        for raw in (
            b"OTHER" + header(1), pack("<4sIQQ", b"GGUF", 2, 1, 0),
            pack(">4sIQQ", b"GGUF", 3, 1, 0), header(huge), header(0, huge),
            header(1) + pack("<Q", huge),
            header(0, 1) + field(b"text", 8, pack("<Q", huge)),
            header(0, 1) + field(b"tags", 9, pack("<IQ", 8, huge)),
            header(0, 1) + field(b"invalid", 13, b""),
            header(0, 1) + field(b"nested", 9, pack("<IQ", 9, 1) * 9 + pack("<IQ", 8, 0)),
        ):
            with self.subTest(raw=raw):
                self.reject(raw)

    def test_invalid_or_duplicate_metadata(self):
        for fields in (
            [align(0)], [align(3)], [align(24)], [align(2**30)], [align(8), align(16)],
            [field(b"general.alignment", 5, pack("<i", 32))],
            [field(b"\xff", 7, b"\x00")], [field(b"name", 7, b"\x01")] * 2,
        ):
            with self.subTest(fields=fields):
                self.reject(model([info()], 32, fields))

    def test_invalid_names_shapes_and_offsets(self):
        for entry in (
            info(b""), info(b"\xff"), info(b"a" * 65), info(b"x\x1b"),
            info(shape=()), info(shape=(1,) * 5), info(shape=(1, 0)),
            info(shape=(2**62, 4)), info(offset=1), info(offset=320),
            info(typ=99, offset=2**64 - 32),
            info(typ=12, shape=(128, 2)), info(typ=13, shape=(1, 256)),
            info(typ=14, shape=(255,)),
        ):
            with self.subTest(entry=entry):
                self.reject(model([entry], 320))

    def test_size_overlap_and_duplicates(self):
        for typ, elements, width in [(0, 1, 4), (12, 256, 144), (13, 256, 176), (14, 256, 210)]:
            with self.subTest(typ=typ):
                self.reject(model([info(typ=typ, shape=(elements,))], width - 1))
        for entries in (
            [info(), info(offset=32)], [info(), info(b"y")],
            [info(shape=(9,)), info(b"y", offset=32)],
            [info(typ=12, shape=(256,)), info(b"y", offset=128)],
        ):
            with self.subTest(entries=entries):
                self.reject(model(entries, 256))
