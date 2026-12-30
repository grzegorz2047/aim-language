"""Prepare the pinned SmolLM2-135M-Instruct SYCL files without a runtime session.

Only preparation imports NumPy and the ONNX index. Generation can verify every
file with the standard library, without parsing or loading the original model.
"""

from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory


MODEL = "1e790f1d6fac94097a6516ed1f07c29049097271d536d538562cd31ffc011a71"
TOKENIZER = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
EXTRA = "4c6fe00f4b78908f7a2ebaa7fd8fe0f5ac2f03f10a175ef99c53e896516a86ae"
TILES = "5b1acdd035ada9057c77379ff2740cec439bec26cb7a71f94a9492b371148407"
TABLE = "0f0977c90910a970c39cf7923030aad0ab242ee81961aec01b880e95a44c1c27"
TABLE_SIZE = 43_208_960
TABLE_OFFSET = 4 * (30 * 3 * 576 + 257 * 64)  # RMS scales and rotary table
FORMAT = "smol-sycl-2"

# AIMPRJ1 keeps the historical packed-source identifier in its wire format.
# This is a fixed header field, not an input file for prepare.
_SOURCE_ID = "7f668f428f819279f16c92ede7cc4159e5eb6f75b7a0a747d3cd8988a4e86de1"
_PAYLOAD = "5123bdc52b3a5ad1a764ef04c66f3c73bb2adc7dcb19181595925e9d49de615d"
_HEADER = struct.Struct("<8sII32s32s")
_RECORD = struct.Struct("<IIQQ32s")
_ROLES = ("attn.q", "attn.k", "attn.v", "attn.o", "mlp.gate", "mlp.up", "mlp.down")


def _manifest():
    files = {"tokenizer.json": TOKENIZER, "extra.bin": EXTRA, "tiles.aiproj": TILES}
    table = dict(format="A", sha256=TABLE, offset=TABLE_OFFSET, size=TABLE_SIZE, shape=[576, 49152])
    info = dict(format=FORMAT, model_sha256=MODEL, files_sha256=files, tied_table=table)
    return (json.dumps(info, indent=2, sort_keys=True) + "\n").encode("ascii")


def _small(path, size):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Missing or invalid file: {path.name}")
    with path.open("rb") as stream:
        return stream.read(size + 1)


def read_tokenizer(path: Path) -> bytes:
    data = _small(path, 2104556)
    if sha256(data).hexdigest() != TOKENIZER:
        raise ValueError("Unexpected tokenizer SHA-256")
    return data


def _check(stream, digest, name):
    h = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256: {name}")


def validate(weights: Path) -> None:
    """Check against built-in pins, not hashes supplied by the bundle."""
    expected = _manifest()
    try:
        manifest = _small(weights / "manifest.json", len(expected))
        if manifest != expected:
            raise ValueError("Unexpected manifest contents")
    except ValueError as exc:
        raise ValueError(f"Invalid or obsolete SYCL weights. Expected {FORMAT}. "
                         "Run build and prepare again in a new directory.") from exc
    read_tokenizer(weights / "tokenizer.json")
    for name, digest in (("extra.bin", EXTRA), ("tiles.aiproj", TILES)):
        path = weights / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or invalid weight file: {name}")
        with path.open("rb") as stream:
            _check(stream, digest, name)


def _high16(matrix):
    # The pinned FP32 tensors have zero low words. Keep all other bits, even -0.
    words = matrix.view("<u2")
    if words[:, ::2].any():
        raise ValueError("Expected exact high-word weights")
    return words[:, 1::2]


def _encode(matrix):
    """Emit 8 x 64 tiles. Each plane is 32 consecutive little-endian words."""
    import numpy as np

    def planes(values, width):
        # Within each lane pack pairs of columns, then consecutive rows.
        pairs = values[..., 0] | (values[..., 1] << width)
        rows_per_plane = 16 // width
        groups = pairs.reshape(len(values), 8 // rows_per_plane, rows_per_plane, 32)
        shifts = np.arange(rows_per_plane, dtype="<u4")[:, None] * (2 * width)
        return np.bitwise_or.reduce(groups << shifts, axis=2)

    rows, cols = matrix.shape
    grid = _high16(matrix).reshape(rows // 8, 8, cols // 64, 32, 2)
    tile = grid.transpose(0, 2, 1, 3, 4).reshape(-1, 8, 32, 2).astype("<u4")
    exp = (tile >> 7) & 255
    base = np.minimum(exp.min(axis=(1, 2, 3)), 239)
    raw = exp.max(axis=(1, 2, 3)) - base > 15
    # Use 4 bits per exponent delta, or store the entire tile literally.
    # Each descriptor is an 8-bit exponent base (255 = raw) and plane offset.
    lengths = np.where(raw, 8, 6)
    ends = (len(tile) + 31) // 32 + lengths.cumsum()
    start = ends - lengths
    out = np.zeros((ends[-1], 32), "<u4")
    out.ravel()[:len(tile)] = start.astype("<u4") | (np.where(raw, np.uint32(255), base) << 24)
    if raw.any():
        out[start[raw, None] + np.arange(8)] = planes(tile[raw], 16)
    if (~raw).any():
        t = tile[~raw]
        sign_mantissa = (t & 127) | ((t >> 8) & 128)
        delta = exp[~raw] - base[~raw, None, None, None]
        out[start[~raw, None] + np.arange(4)] = planes(sign_mantissa, 8)
        out[start[~raw, None] + np.arange(4, 6)] = planes(delta, 4)
    return out


def _projections(stream, tensor):
    count = 30 * len(_ROLES)
    header = bytearray((_HEADER.size + count * _RECORD.size + 127) & -128)
    _HEADER.pack_into(header, 0, b"AIMPRJ1\n", 2, count, bytes.fromhex(_SOURCE_ID),
                      bytes.fromhex(_PAYLOAD))
    stream.seek(len(header))
    for i in range(count):
        layer, role = divmod(i, len(_ROLES))
        matrix = tensor(f"model.layers.{layer}.{_ROLES[role]}_proj.MatMul.weight")
        data = _encode(matrix)
        _RECORD.pack_into(header, _HEADER.size + i * _RECORD.size, *matrix.shape,
                          stream.tell(), data.nbytes, sha256(data).digest())
        stream.write(memoryview(data).cast("B"))
    stream.seek(0)
    stream.write(header)


def _extra(stream, tensor):
    import numpy as np

    # Each block consumes the input, post-attention and next input norms.
    for i in range(30):
        stream.write(tensor(f"model.layers.{i}.input_layernorm.weight"))
        stream.write(tensor(f"model.layers.{i}.post_attention_layernorm.weight"))
        name = "input_layernorm" if i < 29 else "final_norm_layernorm"
        stream.write(tensor(f"model.layers.{i+1}.{name}.weight"))
    rope = [tensor(name)[:257] for name in ("cos_cache", "sin_cache")]
    stream.write(np.concatenate(rope, axis=1))
    # ONNX stores one row per token. Both GPU consumers use one column per
    # token from the same A packet, produced by the projection encoder.
    table = _encode(np.ascontiguousarray(tensor("model.embed_tokens.weight").T))
    if table.nbytes != TABLE_SIZE or sha256(table).hexdigest() != TABLE:
        raise ValueError("Unexpected packed dictionary size or SHA-256")
    stream.write(memoryview(table).cast("B"))


def _pack(source, path, staged):
    import numpy as np
    from tools.qwen4 import aimonnx_sharing as sharing

    spans, _, skipped, *_ = sharing._index(source, path, os.fstat(source.fileno()).st_size)
    if skipped or any(span.part is not None for span in spans):
        raise ValueError("Expected inline ONNX tensors")
    by_name = {span.name: span for span in spans}

    def tensor(name):
        span = by_name[name]
        if span.dtype != sharing.T.FLOAT or span.encoding != "raw_data":
            raise ValueError(f"Expected dense FP32: {name}")
        data = sharing._read(source, span.offset, span.length)
        return np.frombuffer(data, dtype="<f4").reshape(span.shape)

    with (staged / "extra.bin").open("xb") as out:
        _extra(out, tensor)
    with (staged / "tiles.aiproj").open("xb") as out:
        _projections(out, tensor)


def _publish(source, target):
    """Same no-replace semantics as smol_external_dml, without importing ORT."""
    if os.name == "nt":
        source.rename(target)
        return
    # Ordinary POSIX rename can remove a concurrently created empty destination.
    import ctypes as c
    libc = c.CDLL(None, use_errno=True)
    if sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        rename = libc.renameat2
        rename.argtypes = [c.c_int, c.c_char_p, c.c_int, c.c_char_p, c.c_uint]
        status = rename(-100, os.fsencode(source), -100, os.fsencode(target), 1)
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        rename = libc.renamex_np
        rename.argtypes = [c.c_char_p, c.c_char_p, c.c_uint]
        status = rename(os.fsencode(source), os.fsencode(target), 4)
    else:
        raise OSError("No atomic no-replace directory rename available")
    if status:
        code = c.get_errno()
        raise OSError(code, os.strerror(code), target)


def prepare(model: Path, tokenizer: Path, weights: Path) -> None:
    """Build next to the destination and atomically publish after readback."""
    if weights.exists() or weights.is_symlink():
        raise FileExistsError("Weight directory already exists. Run build and prepare again in a new directory.")
    if not model.is_file():
        raise ValueError("Expected a regular ONNX file")
    token_data = read_tokenizer(tokenizer)
    with model.open("rb") as source:
        _check(source, MODEL, "model.onnx")
        source.seek(0)
        with TemporaryDirectory(prefix=".aim-sycl-", dir=weights.parent) as tmp:
            staged = Path(tmp) / "bundle"
            staged.mkdir()
            _pack(source, model, staged)
            (staged / "tokenizer.json").write_bytes(token_data)
            (staged / "manifest.json").write_bytes(_manifest())
            validate(staged)
            _publish(staged, weights)
