"""Verify the single pinned Qwen2.5-32B-Instruct i1-IQ1_M GGUF or its TSV index.

This tool runs before inference. It neither loads a backend nor executes the chat
template. A manifest check authenticates the index only. Run --model against
each actual file, including after a transfer.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from math import prod
import os
from pathlib import Path
import stat
import struct
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aim_lang.weights import gguf
from tools.qwen4.atomic import publish


# mradermacher/Qwen2.5-32B-Instruct-i1-GGUF at 2a7fc3f329cfb5b8f97a1e528acd78fe7bba2b6d
MODEL_SHA256 = "f844733912ba8e3f70f5ad3e95e913f6e65c4803c66578a4adab487ec8e7e334"
PREFIX_SHA256 = "e12629bf02685d24fe45c9df2c4777eeb9c4bc415a0093ff8eff8914c472e11c"
MANIFEST_SHA256 = "651c1bd282810badcf1a5ba892cd0b82acc9f70e47aaf1289a3c1ecf2f017b0b"
MODEL_BYTES = 7_932_161_440
DATA_OFFSET = 5_979_552
ALIGNMENT = 32
F32, Q2_K, Q4_K, Q5_K, IQ2_XXS, IQ1_M = 0, 10, 12, 13, 16, 29
# GGML block width (weights, bytes). Tensor shape is in ne[] order throughout.
_BLOCKS = {F32: (1, 4), Q2_K: (256, 84), Q4_K: (256, 144), Q5_K: (256, 176),
           IQ2_XXS: (256, 66), IQ1_M: (256, 56)}


def expected_tensors():
    """Model-specific layout, independent of the file's declared tensor types."""
    d, kv, ff, vocab = 5120, 1024, 27648, 152064
    specs = {"output.weight": (Q5_K, (d, vocab)),
             "output_norm.weight": (F32, (d,)),
             "token_embd.weight": (Q2_K, (d, vocab))}
    for i in range(64):
        block = {
            "attn_norm.weight": (F32, (d,)),
            "attn_q.weight": (IQ1_M, (d, d)),
            "attn_k.weight": (IQ1_M, (d, kv)),
            "attn_v.weight": (Q4_K, (d, kv)),
            "attn_q.bias": (F32, (d,)),
            "attn_k.bias": (F32, (kv,)),
            "attn_v.bias": (F32, (kv,)),
            "attn_output.weight": (IQ2_XXS, (d, d)),
            "ffn_norm.weight": (F32, (d,)),
            "ffn_gate.weight": (IQ1_M, (d, ff)),
            "ffn_up.weight": (IQ1_M, (d, ff)),
            "ffn_down.weight": (Q2_K if i < 8 else IQ1_M, (ff, d)),
        }
        specs.update({f"blk.{i}.{name}": block[name] for name in sorted(block)})
    return specs


def _layout(entries, specs, start, end):
    """Recover exact byte lengths even where read_index includes trailing padding."""
    ordered = sorted(entries, key=lambda item: item.offset)
    if [e.name for e in ordered] != list(specs):
        raise ValueError("Unexpected Qwen tensor names or physical ordering")
    cursor = start
    result = []
    for e in ordered:
        if (e.typ, e.shape) != specs[e.name]:
            raise ValueError(f"Incorrect type or ne[] dimensions for {e.name}")
        count, width = _BLOCKS[e.typ]
        if e.shape[0] % count:
            raise ValueError(f"Partial quantization block in {e.name}")
        size = prod(e.shape) // count * width
        if e.offset != cursor or e.offset % ALIGNMENT or size > end - e.offset:
            raise ValueError(f"Invalid GGUF offset or length for {e.name}")
        cursor = e.offset + size
        if cursor < end:
            cursor += (-cursor) % ALIGNMENT
        if e.size not in (size, cursor - e.offset):
            raise ValueError(f"Unexpected GGUF storage span for {e.name}")
        result.append(gguf.Tensor(e.name, e.typ, e.shape, e.offset, size))
    if result[-1].offset + result[-1].size != end:
        raise ValueError("Unexpected GGUF payload end")
    return result


def _canonical(rows):
    lines = []
    for t, digest in sorted(rows, key=lambda row: row[0].name):
        dims = ",".join(map(str, t.shape))
        lines.append(f"{t.name}\t{t.typ}\t{dims}\t{t.offset}\t{t.size}\t{digest}\n")
    return "".join(lines).encode("utf-8")


def parse_manifest(data: bytes) -> list[tuple[gguf.Tensor, str]]:
    """Accept only the independently pinned, path-free TSV, with LF and no BOM."""
    if sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Unexpected Qwen tensor manifest SHA-256")
    rows = []
    for line in data.decode("utf-8").splitlines():
        name, typ, dims, offset, size, digest = line.split("\t")
        t = gguf.Tensor(name, int(typ), tuple(map(int, dims.split(","))), int(offset), int(size))
        rows.append((t, digest))
    exact = _layout([t for t, _ in rows], expected_tensors(), DATA_OFFSET, MODEL_BYTES)
    if sorted((t for t, _ in rows), key=lambda t: t.offset) != exact or _canonical(rows) != data:
        raise ValueError("Noncanonical Qwen tensor manifest")
    return rows


def verify_manifest(path: Path) -> bytes:
    """Verify a TSV alone. Does not read the GGUF it describes."""
    with path.open("rb") as stream:
        data = stream.read((256 << 10) + 1)
    parse_manifest(data)
    return data


_METADATA = {
    "general.architecture": (8, "qwen2"),
    "qwen2.block_count": (4, 64),
    "qwen2.context_length": (4, 32768),
    "qwen2.embedding_length": (4, 5120),
    "qwen2.feed_forward_length": (4, 27648),
    "qwen2.attention.head_count": (4, 40),
    "qwen2.attention.head_count_kv": (4, 8),
    "qwen2.rope.freq_base": (6, 1_000_000.0),
    "qwen2.attention.layer_norm_rms_epsilon": (6, 9.999999974752427e-7),
    "tokenizer.ggml.model": (8, "gpt2"),
    "tokenizer.ggml.pre": (8, "qwen2"),
    "tokenizer.ggml.tokens": (9, (8, 152064)),
    "tokenizer.ggml.token_type": (9, (5, 152064)),
    "tokenizer.ggml.merges": (9, (8, 151387)),
    "tokenizer.ggml.bos_token_id": (4, 151643),
    "tokenizer.ggml.eos_token_id": (4, 151645),
    "tokenizer.ggml.padding_token_id": (4, 151643),
    "tokenizer.ggml.add_bos_token": (7, 0),
    "tokenizer.chat_template": (8, "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"),
}


def _metadata(prefix):
    """Check selected scalar values and array headers without materializing the vocabulary."""
    reader = gguf._Index(BytesIO(prefix), len(prefix))
    if struct.unpack("<4sIQQ", reader.read(24)) != (b"GGUF", 3, 771, 48):
        raise ValueError("Unexpected Qwen GGUF header")
    missing = set(_METADATA)
    for _ in range(48):
        key = reader.name(65535, "ascii")
        kind = reader.number(4)
        if key == "general.alignment":
            if kind != 4 or reader.number(4) != ALIGNMENT:
                raise ValueError("Expected 32-byte GGUF alignment")
        elif key in _METADATA:
            expected_type, expected = _METADATA[key]
            if kind != expected_type:
                raise ValueError(f"Incorrect GGUF metadata type for {key}")
            if kind == 9:
                value = (reader.number(4), reader.number(8))
                if value == expected:
                    reader.metadata(*value, depth=1)
            elif kind == 8:
                raw = reader.read(reader.number(8))
                value = sha256(raw).hexdigest() if key == "tokenizer.chat_template" else raw.decode("utf8")
            elif kind == 6:
                value, = struct.unpack("<f", reader.read(4))
            else:
                value = reader.number(4 if kind == 4 else 1)
            if value != expected:
                raise ValueError(f"Unexpected GGUF metadata for {key}")
            missing.discard(key)
        else:
            reader.metadata(kind)
    if missing:
        raise ValueError(f"Missing GGUF metadata for {sorted(missing)}")


def _hash_stream(stream, prefix, entries):
    """One sequential file pass. Hash inter-tensor padding only in the file digest."""
    whole = sha256(prefix)
    cursor = len(prefix)
    chunk = memoryview(bytearray(1 << 20))
    rows = []
    for t in entries:
        if t.offset > cursor:
            pad = stream.read(t.offset - cursor)
            if len(pad) != t.offset - cursor:
                raise ValueError(f"Truncated GGUF before {t.name}")
            whole.update(pad)
        remaining = t.size
        local = sha256()
        while remaining:
            part = chunk[:remaining]
            if stream.readinto(part) != len(part):
                raise ValueError(f"Truncated GGUF in {t.name}")
            whole.update(part)
            local.update(part)
            remaining -= len(part)
        rows.append((t, local.hexdigest()))
        cursor = t.offset + t.size
    if stream.read(1):
        raise ValueError("Trailing GGUF data")
    return whole.hexdigest(), _canonical(rows)


def verify_model(path: Path) -> bytes:
    """Verify one GGUF on a single open handle. Return its canonical TSV in memory."""
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size != MODEL_BYTES:
            raise ValueError(f"Expected a regular {MODEL_BYTES}-byte GGUF")
        prefix = stream.read(DATA_OFFSET)
        _metadata(prefix)
        if sha256(prefix).hexdigest() != PREFIX_SHA256:
            raise ValueError("Unexpected GGUF metadata and tensor index SHA-256")
        raw = gguf.read_index(BytesIO(prefix), file_size=MODEL_BYTES)
        layout = _layout(raw, expected_tensors(), DATA_OFFSET, MODEL_BYTES)
        digest, data = _hash_stream(stream, prefix, layout)
        after = os.fstat(stream.fileno())
        if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
            raise ValueError("GGUF changed during verification")
    if digest != MODEL_SHA256:
        raise ValueError("Unexpected Qwen GGUF SHA-256")
    parse_manifest(data)
    return data


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="Verify the full GGUF")
    source.add_argument("--manifest", type=Path, help="Check the pinned TSV alone, without weights")
    cli.add_argument("--write-manifest", type=Path, help="New TSV file after full --model verification")
    args = cli.parse_args(argv)
    if args.manifest and args.write_manifest:
        cli.error("--write-manifest requires --model")
    try:
        if args.model:
            data = verify_model(args.model)
            if args.write_manifest:
                publish(args.write_manifest, data)
        else:
            data = verify_manifest(args.manifest)
    except (OSError, ValueError) as exc:
        print(f"Qwen2.5-32B verification failed. {exc}", file=sys.stderr)
        return 2
    print(json.dumps(dict(scope="model" if args.model else "manifest_only",
                          model_sha256=MODEL_SHA256 if args.model else None,
                          manifest_sha256=sha256(data).hexdigest(),
                          tensors=data.count(b"\n"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
