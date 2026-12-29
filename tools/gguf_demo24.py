"""Syntetyczny GGUF v3 LE do analizy wag i kompresji. Nie generuje tekstu."""

import argparse
from decimal import Context, Decimal
from pathlib import Path
import random
import struct


def _name(text):
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _f32(values):
    return b"".join(struct.pack("<f", v) for v in values)


def demo_bytes() -> bytes:
    """Zbuduj przykład z samych liczb syntetycznych, bez plików wejściowych."""
    rng = random.Random(24)
    filters = [(1 / 256, 1 / 128, -0.5, 0.5)]
    patterns = [(0, 0, -1, 1), (0, 0, 0, 1), (1, 1, 1, 1), (1, 3, 3, 1)]
    for i in range(255):
        scale = (1 + rng.getrandbits(6)) / 256
        filters.append(tuple(scale * w for w in patterns[i % len(patterns)]))

    # Odtwarzalne przez reguły 1+v oraz -exp(v), gdzie v mieści się w BF16.
    norm = _f32(
        1 + (128 + rng.getrandbits(7)) * (-1 if rng.getrandbits(1) else 1) / 2**(8 + rng.getrandbits(3))
        for _ in range(1024)
    )
    ctx = Context(prec=70)
    decay = _f32(-float(ctx.exp(Decimal.from_float(-rng.getrandbits(8) / 64))) for _ in range(512))

    # Q4_K z jednostkową skalą, przesunięciem o osiem i większością kodów blisko zera.
    meta = struct.pack("<ee", 1, 8) + bytes([1] * 8 + [17] * 4)
    codes = [5, 6, 6, 7, 7, 7, 8, 8, 8, 8, 8, 9, 9, 9, 10, 11]
    q4 = bytearray()
    for _ in range(256):
        q4.extend(meta)
        q4.extend(codes[rng.getrandbits(4)] | (codes[rng.getrandbits(4)] << 4) for _ in range(128))

    tensors = [
        ("blk.0.ssm_conv1d.weight", (4, 256), 0, _f32(v for row in filters for v in row)),
        ("blk.0.attn_norm.weight", (1024,), 0, norm),
        ("blk.0.ssm_a", (512,), 0, decay),
        ("blk.0.ffn_up.weight", (256, 256), 12, q4),
    ]
    index = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 2))
    for key, value in (("general.architecture", "aim_demo"), ("general.name", "AIM 24 demo")):
        index.extend(_name(key) + struct.pack("<I", 8) + _name(value))
    data = bytearray()
    for name, shape, typ, raw in tensors:
        data.extend(bytes(-len(data) % 32))
        index.extend(_name(name) + struct.pack("<I", len(shape)))
        index.extend(struct.pack("<" + "Q" * len(shape), *shape))
        index.extend(struct.pack("<IQ", typ, len(data)))
        data.extend(raw)
    return bytes(index) + bytes(-len(index) % 32) + bytes(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="ścieżka nowego pliku .gguf")
    args = parser.parse_args(argv)
    raw = demo_bytes()
    try:
        with args.output.open("xb") as out:
            out.write(raw)
    except FileExistsError:
        parser.error("Plik docelowy już istnieje. Podaj inną nazwę.")
    except OSError as exc:
        parser.error(f"Nie można zapisać GGUF. {exc}")


if __name__ == "__main__":
    main()
