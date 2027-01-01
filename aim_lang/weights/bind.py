"""Dynamic GGUF v3 model fetcher and architecture-driven aim.gguf binder without hardcoded models."""
from __future__ import annotations

from errno import ENOENT
from hashlib import sha256
from math import prod
import json
import os
from pathlib import Path
import re
import stat
import struct
from typing import BinaryIO
import urllib.parse
import urllib.request

from onnx import TensorProto as T, helper as h

from .gguf import Tensor, _Index, read_index
from aim_lang.net.convert import read_limited
from aim_lang.net.external import _location
from aim_lang.net.multi import _Multi, _check_graph, _format

DOMAIN = "aim.gguf"
PLAN_MAGIC = "AIMGGUF1"

# GGML quantization type -> (elements_per_block, bytes_per_block).
GGML_BLOCKS: dict[int, tuple[int, int]] = {
    0: (1, 4),       # F32
    1: (1, 2),       # F16
    2: (32, 18),     # Q4_0
    3: (32, 20),     # Q4_1
    6: (32, 22),     # Q5_0
    7: (32, 24),     # Q5_1
    8: (32, 34),     # Q8_0
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    16: (256, 66),   # IQ2_XXS
    29: (256, 56),   # IQ1_M
    30: (1, 2),      # BF16
}

_SCALAR_FMT = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}


def resolve_gguf_url(spec: str) -> str:
    """Resolve an HTTPS/HTTP URL or an owner/repo/file.gguf HuggingFace shorthand."""
    spec = spec.strip()
    if not spec:
        raise ValueError("Empty GGUF source specification.")
    parsed = urllib.parse.urlparse(spec)
    if parsed.scheme in ("https", "http"):
        if not parsed.netloc:
            raise ValueError(f"Invalid GGUF URL: {spec!r}.")
        return spec
    if parsed.scheme:
        raise ValueError(f"Unsupported URL scheme {parsed.scheme!r}; use https:// or owner/repo/file.gguf.")
    parts = [p for p in spec.split("/") if p]
    if len(parts) < 3 or any(p in (".", "..") for p in parts) or not parts[-1].lower().endswith(".gguf"):
        raise ValueError("Provide a full https:// URL or HuggingFace path 'owner/repo/model.gguf'.")
    owner, repo = parts[0], parts[1]
    rel_file = "/".join(urllib.parse.quote(p, safe="._-") for p in parts[2:])
    return f"https://huggingface.co/{urllib.parse.quote(owner)}/{urllib.parse.quote(repo)}/resolve/main/{rel_file}"


def check_gguf_filename(name: str) -> None:
    _location(name)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.gguf", name) or ".." in name:
        raise ValueError(
            "GGUF filename must start with an ASCII letter or digit, end with .gguf, "
            "and contain only ASCII letters, digits, '_', '-', and single dots."
        )


def fetch_gguf(
    source_spec: str,
    output: Path,
    *,
    expected_sha256: str | None = None,
    chunk_bytes: int = 1 << 20,
    timeout: float = 120.0,
) -> dict:
    """Stream a GGUF file from a dynamic URL into a new local file with SHA-256 verification."""
    output = Path(output)
    check_gguf_filename(output.name)
    if output.exists() or output.is_symlink():
        raise ValueError(f"Target file {str(output)!r} already exists.")
    if expected_sha256 is not None:
        expected_sha256 = expected_sha256.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
            raise ValueError("Expected SHA-256 must be 64 lowercase hexadecimal digits.")
    url = resolve_gguf_url(source_spec)
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256()
    written = 0
    created_stat = None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "AIM-GGUF/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, output.open("xb") as dst:
            created_stat = os.fstat(dst.fileno())
            while True:
                chunk = resp.read(chunk_bytes)
                if not chunk:
                    break
                if not written and len(chunk) >= 4 and chunk[:4] != b"GGUF":
                    raise ValueError("Remote resource does not start with GGUF magic bytes.")
                dst.write(chunk)
                digest.update(chunk)
                written += len(chunk)
        if written < 64:
            raise ValueError("Downloaded GGUF stream is truncated.")
        actual_sha = digest.hexdigest()
        if expected_sha256 is not None and actual_sha != expected_sha256:
            raise ValueError(f"SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}.")
    except BaseException:
        if created_stat is not None:
            try:
                st = output.lstat()
                if stat.S_ISREG(st.st_mode) and os.path.samestat(created_stat, st):
                    output.unlink(missing_ok=True)
            except FileNotFoundError:
                pass
        raise
    return dict(
        action="fetch",
        url=url,
        output=str(output),
        gguf_bytes=written,
        gguf_sha256=actual_sha,
    )


def _read_metadata(stream: BinaryIO, file_size: int, *, include_tokenizer: bool = False) -> dict:
    reader = _Index(stream, file_size)
    magic, version, _, count = struct.unpack("<4sIQQ", reader.read(24))
    if magic != b"GGUF" or version != 3:
        raise ValueError("Expected little-endian GGUF v3 file.")
    meta: dict[str, object] = {}

    def read_scalar(typ: int):
        if typ == 8:
            length = reader.number(8)
            raw = reader.read(length)
            return raw.decode("utf-8", errors="surrogateescape")
        fmt = _SCALAR_FMT.get(typ)
        if fmt is None:
            raise ValueError(f"Unsupported GGUF metadata value type ({typ}).")
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, reader.read(size))[0]

    for _ in range(count):
        key = reader.name(65535, "ascii")
        typ = reader.number(4)
        if typ == 9:
            elem_type, arr_len = struct.unpack("<IQ", reader.read(12))
            if arr_len > reader.remaining_items:
                raise ValueError("GGUF metadata array exceeds item budget.")
            reader.remaining_items -= arr_len
            if key == "tokenizer.ggml.tokens" and elem_type == 8:
                if include_tokenizer:
                    meta[key] = [read_scalar(8) for _ in range(arr_len)]
                else:
                    meta["tokenizer.vocab_size"] = int(arr_len)
                    reader.metadata(elem_type, arr_len, 1)
            elif include_tokenizer and key in ("tokenizer.ggml.merges", "tokenizer.ggml.token_type", "tokenizer.ggml.scores"):
                meta[key] = [read_scalar(elem_type) for _ in range(arr_len)]
            else:
                reader.metadata(elem_type, arr_len, 1)
        else:
            meta[key] = read_scalar(typ)
    return meta


def _exact_tensor(t: Tensor) -> Tensor:
    spec = GGML_BLOCKS.get(t.typ)
    if spec is None:
        raise ValueError(f"Unsupported GGML tensor quantization type {t.typ} on {t.name!r}.")
    block_elems, block_bytes = spec
    if t.shape[0] % block_elems != 0:
        raise ValueError(f"Tensor {t.name!r} dimension {t.shape[0]} is not divisible by block size {block_elems}.")
    logical_bytes = prod(t.shape) // block_elems * block_bytes
    if logical_bytes > t.size:
        raise ValueError(f"Tensor {t.name!r} data is truncated ({t.size} < {logical_bytes}).")
    return Tensor(t.name, t.typ, t.shape, t.offset, logical_bytes)


def extract_architecture(meta: dict, tensors_by_name: dict[str, Tensor]) -> dict:
    """Derive transformer hyperparameters dynamically from GGUF metadata and tensor shapes."""
    arch = meta.get("general.architecture")
    if not isinstance(arch, str) or not re.fullmatch(r"[a-z0-9_]+", arch):
        raise ValueError(f"Missing or invalid general.architecture in GGUF: {arch!r}.")

    def req_int(suffix: str, low: int = 1, high: int = 1 << 24) -> int:
        val = meta.get(f"{arch}.{suffix}")
        if type(val) is not int or not (low <= val <= high):
            raise ValueError(f"Missing or out-of-range GGUF metadata {arch}.{suffix}: {val!r}.")
        return val

    layers = req_int("block_count", 1, 512)
    dim = req_int("embedding_length", 8, 65536)
    inner = req_int("feed_forward_length", 8, 262144)
    heads = req_int("attention.head_count", 1, 1024)
    kv_heads_raw = meta.get(f"{arch}.attention.head_count_kv", heads)
    if type(kv_heads_raw) is not int or not (1 <= kv_heads_raw <= heads) or heads % kv_heads_raw != 0:
        raise ValueError(f"Invalid GGUF head_count_kv {kv_heads_raw!r} for head_count {heads}.")
    if dim % heads != 0 or (dim // heads) % 2 != 0:
        raise ValueError(f"Embedding length {dim} must divide evenly into even-sized heads ({heads}).")
    head_dim = dim // heads
    kv_dim = kv_heads_raw * head_dim

    context_raw = meta.get(f"{arch}.context_length", 2048)
    context_length = int(context_raw) if type(context_raw) is int and context_raw >= 1 else 2048

    rope_raw = meta.get(f"{arch}.rope.freq_base", 10000.0)
    if not isinstance(rope_raw, (int, float)) or rope_raw <= 0:
        raise ValueError(f"Invalid {arch}.rope.freq_base: {rope_raw!r}.")
    eps_raw = meta.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5)
    if not isinstance(eps_raw, (int, float)) or eps_raw <= 0:
        raise ValueError(f"Invalid {arch}.attention.layer_norm_rms_epsilon: {eps_raw!r}.")

    if "token_embd.weight" not in tensors_by_name:
        raise ValueError("GGUF is missing required tensor 'token_embd.weight'.")
    emb_shape = tensors_by_name["token_embd.weight"].shape
    if len(emb_shape) != 2 or emb_shape[0] != dim:
        raise ValueError(f"Unexpected token_embd.weight shape {emb_shape}; expected ({dim}, vocab).")
    vocab = int(emb_shape[1])
    meta_vocab = meta.get("tokenizer.vocab_size")
    if meta_vocab is not None and int(meta_vocab) != vocab:
        if "tokenizer.ggml.tokens" not in meta:
            raise ValueError(f"Tokenizer vocab size {meta_vocab} disagrees with embedding rows {vocab}.")

    tied_output = "output.weight" not in tensors_by_name
    return dict(
        architecture=arch,
        layers=layers,
        dim=dim,
        inner=inner,
        heads=heads,
        kv_heads=kv_heads_raw,
        head_dim=head_dim,
        kv_dim=kv_dim,
        vocab=vocab,
        context_length=context_length,
        rope_base=float(rope_raw),
        rms_norm_eps=float(eps_raw),
        tied_output=tied_output,
        bos_token_id=int(meta.get("tokenizer.ggml.bos_token_id", 0)),
        eos_token_id=int(meta.get("tokenizer.ggml.eos_token_id", 0)),
    )


def ordered_decoder_tensors(cfg: dict, tensors_by_name: dict[str, Tensor]) -> tuple[list[Tensor], list[list[str]]]:
    """Validate and order all causal decoder tensors dynamically for any layer count and bias layout."""
    dim = cfg["dim"]
    inner = cfg["inner"]
    kv_dim = cfg["kv_dim"]
    vocab = cfg["vocab"]
    layers = cfg["layers"]

    used: list[Tensor] = []

    def take(name: str, expected_shape: tuple[int, ...]) -> Tensor:
        t = tensors_by_name.get(name)
        if t is None:
            raise ValueError(f"Missing required GGUF tensor {name!r}.")
        t = _exact_tensor(t)
        if t.shape != expected_shape:
            raise ValueError(f"Tensor {name!r} has shape {t.shape}, expected {expected_shape}.")
        used.append(t)
        return t

    take("token_embd.weight", (dim, vocab))
    block_inputs: list[list[str]] = []
    for i in range(layers):
        p = f"blk.{i}."
        roles: list[str] = []
        for suffix, shape, required in (
            ("attn_norm.weight", (dim,), True),
            ("attn_q.weight", (dim, dim), True),
            ("attn_q.bias", (dim,), False),
            ("attn_k.weight", (dim, kv_dim), True),
            ("attn_k.bias", (kv_dim,), False),
            ("attn_v.weight", (dim, kv_dim), True),
            ("attn_v.bias", (kv_dim,), False),
            ("attn_output.weight", (dim, dim), True),
            ("ffn_norm.weight", (dim,), True),
            ("ffn_gate.weight", (dim, inner), True),
            ("ffn_up.weight", (dim, inner), True),
            ("ffn_down.weight", (inner, dim), True),
        ):
            full = p + suffix
            if full in tensors_by_name or required:
                take(full, shape)
                roles.append(full)
        block_inputs.append(roles)

    take("output_norm.weight", (dim,))
    if not cfg["tied_output"]:
        take("output.weight", (dim, vocab))

    if len(used) != len(tensors_by_name):
        extra = sorted(set(tensors_by_name) - {t.name for t in used})
        raise ValueError(f"Unrecognized extra tensors in GGUF: {', '.join(extra[:5])}.")
    return used, block_inputs


def _manifest_digest(tensors: list[Tensor], pins: dict[str, str]) -> str:
    h_idx = sha256()
    for t in sorted(tensors, key=lambda x: x.name):
        dims = ",".join(map(str, t.shape))
        line = f"{t.name}\t{t.typ}\t{dims}\t{t.offset}\t{t.size}\t{pins.get(t.name)}\n"
        h_idx.update(line.encode("ascii"))
    return h_idx.hexdigest()


def build_gguf_graph(
    filename: str,
    cfg: dict,
    tensors: list[Tensor],
    block_inputs: list[list[str]],
    *,
    file_size: int,
    file_sha256: str,
    manifest_sha256: str,
):
    weights = []
    for t in tensors:
        ne1 = t.shape[1] if len(t.shape) == 2 else 1
        w = T(
            name=t.name,
            data_type=T.UINT8,
            dims=[t.size],
            data_location=T.EXTERNAL,
            doc_string=f"GGML {t.typ} {t.shape[0]} {ne1}",
        )
        for key, value in (("location", filename), ("offset", t.offset), ("length", t.size)):
            w.external_data.add(key=key, value=str(value))
        weights.append(w)

    port = h.make_tensor_value_info
    dim = cfg["dim"]
    vocab = cfg["vocab"]
    layers = cfg["layers"]

    nodes = [h.make_node("Embedding", ["ids", "token_embd.weight"], ["h0"], domain=DOMAIN)]
    for i, roles in enumerate(block_inputs):
        nodes.append(h.make_node("TransformerBlock", [f"h{i}", *roles], [f"h{i + 1}"], domain=DOMAIN))
    head_inputs = [f"h{layers}", "output_norm.weight"]
    if not cfg["tied_output"]:
        head_inputs.append("output.weight")
    nodes.append(h.make_node("Head", head_inputs, ["logits"], domain=DOMAIN))

    graph_name = re.sub(r"[^A-Za-z0-9_]", "_", cfg["architecture"].capitalize()) + "Decoder"
    graph = h.make_graph(
        nodes,
        graph_name,
        [port("ids", T.INT32, ["tokens"])],
        [port("logits", T.FLOAT, [vocab])],
        initializer=weights,
        value_info=[port(f"h{i}", T.FLOAT, ["tokens", dim]) for i in range(layers + 1)],
    )
    model = h.make_model(
        graph,
        opset_imports=[h.make_opsetid("", 17), h.make_opsetid(DOMAIN, 1)],
        ir_version=8,
    )
    h.set_model_props(
        model,
        {
            "gguf.sha256": file_sha256,
            "gguf.manifest_sha256": manifest_sha256,
            "gguf.size": str(file_size),
            "gguf.architecture": cfg["architecture"],
            "gguf.layers": str(layers),
            "gguf.dim": str(dim),
            "gguf.inner": str(cfg["inner"]),
            "gguf.heads": str(cfg["heads"]),
            "gguf.kv_heads": str(cfg["kv_heads"]),
            "gguf.vocab": str(vocab),
            "gguf.context_length": str(cfg["context_length"]),
            "gguf.rope_base": repr(float(cfg["rope_base"])),
            "gguf.rms_norm_eps": repr(float(cfg["rms_norm_eps"])),
            "gguf.tied_output": "1" if cfg["tied_output"] else "0",
            "gguf.bos_token_id": str(cfg["bos_token_id"]),
            "gguf.eos_token_id": str(cfg["eos_token_id"]),
        },
    )
    return model


def _hash_gguf_file(stream: BinaryIO, tensors: list[Tensor], file_size: int) -> tuple[str, dict[str, str]]:
    ordered = sorted(tensors, key=lambda t: t.offset)
    stream.seek(0)
    buf = memoryview(bytearray(4 << 20))
    whole = sha256()
    pins: dict[str, str] = {}

    def consume(length: int, part_hash=None) -> None:
        if length < 0:
            raise ValueError("Overlapping GGUF tensor byte ranges.")
        while length:
            n = stream.readinto(buf[: min(length, len(buf))])
            if not n:
                raise ValueError("Unexpected EOF while hashing GGUF file.")
            whole.update(buf[:n])
            if part_hash is not None:
                part_hash.update(buf[:n])
            length -= n

    for t in ordered:
        consume(t.offset - stream.tell())
        th = sha256()
        consume(t.size, th)
        pins[t.name] = th.hexdigest()
    consume(file_size - stream.tell())
    if stream.read(1):
        raise ValueError("Trailing bytes appended while reading GGUF file.")
    return whole.hexdigest(), pins


def _stat_key(info):
    if not stat.S_ISREG(info.st_mode) or info.st_size < 64:
        raise ValueError("Expected a non-empty regular GGUF file.")
    change = None if os.name == "nt" else info.st_ctime_ns
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, change


def inspect_gguf_file(path: Path, *, include_tokenizer: bool = False):
    if path.is_symlink():
        raise ValueError("Pass a regular GGUF file, not a symbolic link.")
    snap = _stat_key(path.lstat())
    file_size = snap[2]
    with path.open("rb") as f:
        if _stat_key(os.fstat(f.fileno())) != snap:
            raise ValueError("GGUF file changed while opening.")
        raw_tensors = read_index(f, file_size=file_size)
        meta = _read_metadata(f, file_size, include_tokenizer=include_tokenizer)
        by_name = {t.name: t for t in raw_tensors}
        cfg = extract_architecture(meta, by_name)
        tensors, block_inputs = ordered_decoder_tensors(cfg, by_name)
        full_sha, pins = _hash_gguf_file(f, tensors, file_size)
        if _stat_key(os.fstat(f.fileno())) != snap:
            raise ValueError("GGUF file changed while hashing.")
    if _stat_key(path.lstat()) != snap:
        raise ValueError("GGUF file changed during verification.")
    return cfg, tensors, block_inputs, full_sha, pins, file_size, snap, meta


def check_binding(model, ranges, pins=None):
    """Validate an aim.gguf ONNX/Multi graph and tensor inventory without opening external weights."""
    props = {p.key: p.value for p in model.metadata_props}
    required_keys = {
        "gguf.sha256",
        "gguf.manifest_sha256",
        "gguf.size",
        "gguf.architecture",
        "gguf.layers",
        "gguf.dim",
        "gguf.inner",
        "gguf.heads",
        "gguf.kv_heads",
        "gguf.vocab",
        "gguf.context_length",
        "gguf.rope_base",
        "gguf.rms_norm_eps",
        "gguf.tied_output",
        "gguf.bos_token_id",
        "gguf.eos_token_id",
    }
    if set(props) != required_keys:
        raise ValueError("Incomplete or unrecognized aim.gguf metadata properties.")
    for key in ("gguf.sha256", "gguf.manifest_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", props[key]):
            raise ValueError(f"Invalid SHA-256 property {key}.")

    emb_loc = ranges.get("token_embd.weight")
    if emb_loc is None:
        raise ValueError("Missing token_embd.weight in aim.gguf external ranges.")
    filename = emb_loc.location
    check_gguf_filename(filename)
    file_size = int(props["gguf.size"])
    if file_size < 64:
        raise ValueError("Invalid gguf.size in aim.gguf metadata.")

    by_init = {}
    for w in model.graph.initializer:
        part = ranges.get(w.name)
        if part is None or part.location != filename:
            raise ValueError(f"Invalid external binding for weight {w.name!r}.")
        tokens = w.doc_string.split()
        if len(tokens) != 4 or tokens[0] != "GGML":
            raise ValueError(f"Malformed GGML descriptor on weight {w.name!r}.")
        typ, ne0, ne1 = int(tokens[1]), int(tokens[2]), int(tokens[3])
        shape = (ne0,) if w.name.endswith((".bias", "_norm.weight")) and ne1 == 1 else (ne0, ne1)
        if part.offset < 0 or part.length <= 0 or part.offset + part.length > file_size:
            raise ValueError(f"Out-of-bounds byte span on weight {w.name!r}.")
        by_init[w.name] = Tensor(w.name, typ, shape, part.offset, part.length)

    if len(by_init) != len(ranges):
        raise ValueError("Mismatched initializer count in aim.gguf graph.")

    # Check non-overlapping sorted spans.
    sorted_spans = sorted(by_init.values(), key=lambda t: t.offset)
    for prev, cur in zip(sorted_spans, sorted_spans[1:]):
        if prev.offset + prev.size > cur.offset:
            raise ValueError(f"Overlapping tensor spans in aim.gguf: {prev.name} and {cur.name}.")

    fake_meta = {
        "general.architecture": props["gguf.architecture"],
        f"{props['gguf.architecture']}.block_count": int(props["gguf.layers"]),
        f"{props['gguf.architecture']}.embedding_length": int(props["gguf.dim"]),
        f"{props['gguf.architecture']}.feed_forward_length": int(props["gguf.inner"]),
        f"{props['gguf.architecture']}.attention.head_count": int(props["gguf.heads"]),
        f"{props['gguf.architecture']}.attention.head_count_kv": int(props["gguf.kv_heads"]),
        f"{props['gguf.architecture']}.context_length": int(props["gguf.context_length"]),
        f"{props['gguf.architecture']}.rope.freq_base": float(props["gguf.rope_base"]),
        f"{props['gguf.architecture']}.attention.layer_norm_rms_epsilon": float(props["gguf.rms_norm_eps"]),
        "tokenizer.vocab_size": int(props["gguf.vocab"]),
        "tokenizer.ggml.bos_token_id": int(props["gguf.bos_token_id"]),
        "tokenizer.ggml.eos_token_id": int(props["gguf.eos_token_id"]),
    }
    cfg = extract_architecture(fake_meta, by_init)
    if bool(cfg["tied_output"]) != (props["gguf.tied_output"] == "1"):
        raise ValueError("Inconsistent gguf.tied_output flag.")
    tensors, block_inputs = ordered_decoder_tensors(cfg, by_init)
    expected = build_gguf_graph(
        filename,
        cfg,
        tensors,
        block_inputs,
        file_size=file_size,
        file_sha256=props["gguf.sha256"],
        manifest_sha256=props["gguf.manifest_sha256"],
    )
    if expected != model:
        raise ValueError("aim.gguf graph topology or metadata does not match declared GGUF layout.")
    if pins is not None:
        if len(pins) != len(tensors) or _manifest_digest(tensors, pins) != props["gguf.manifest_sha256"]:
            raise ValueError("aim.gguf tensor SHA-256 manifest mismatch.")
    return filename, cfg, tensors


def checked_pins(path: Path, model, ranges) -> dict[str, str]:
    filename, _, expected_tensors = check_binding(model, ranges)
    props = {p.key: p.value for p in model.metadata_props}
    gguf_path = path.parent / filename
    _, tensors, _, full_sha, pins, file_size, _, _ = inspect_gguf_file(gguf_path)
    if (
        file_size != int(props["gguf.size"])
        or full_sha != props["gguf.sha256"]
        or tensors != expected_tensors
        or _manifest_digest(tensors, pins) != props["gguf.manifest_sha256"]
    ):
        raise ValueError("External GGUF file does not match pinned aim.gguf program.")
    return pins


def format_plan(
    filename: str,
    cfg: dict,
    tensors: list[Tensor],
    pins: dict[str, str],
    *,
    file_size: int,
    file_sha256: str,
) -> bytes:
    header = (
        f"{PLAN_MAGIC} {filename} {file_size} {file_sha256} "
        f"arch={cfg['architecture']} layers={cfg['layers']} dim={cfg['dim']} inner={cfg['inner']} "
        f"heads={cfg['heads']} kv_heads={cfg['kv_heads']} vocab={cfg['vocab']} "
        f"ctx={cfg['context_length']} rope={cfg['rope_base']!r} eps={cfg['rms_norm_eps']!r} "
        f"tied={1 if cfg['tied_output'] else 0} bos={cfg['bos_token_id']} eos={cfg['eos_token_id']}"
    )
    lines = [header]
    for t in sorted(tensors, key=lambda x: x.offset):
        ne1 = t.shape[1] if len(t.shape) == 2 else 1
        lines.append(f"{t.name} {t.typ} {t.shape[0]} {ne1} {t.offset} {t.size} {pins[t.name]}")
    return ("\n".join(lines) + "\n").encode("ascii")


def bind_gguf(path: Path, *, output: Path | None = None, verify: bool = False) -> dict:
    """Bind any compatible GGUF causal decoder into .aim + .aimdata + .plan without copying weights."""
    path = Path(path)
    check_gguf_filename(path.name)
    if not path.exists() and not path.is_symlink():
        raise FileNotFoundError(ENOENT, os.strerror(ENOENT), str(path))
    source = Path(output) if output is not None else path.with_suffix(".aim")
    if source.suffix.lower() != ".aim":
        raise ValueError("Output AIM program must end with .aim.")
    if source.parent.resolve() != path.parent.resolve():
        raise ValueError("Bound .aim file must live in the same directory as the GGUF weights.")
    asset = source.with_suffix(".aimdata")
    plan = source.with_suffix(".plan")
    outputs = (source, asset, plan)
    for candidate in outputs:
        _location(candidate.name)
        if candidate.is_symlink():
            raise ValueError(f"{str(candidate)!r} is a symbolic link; expected a regular file.")
        if verify and not candidate.is_file():
            raise ValueError(f"Missing file {str(candidate)!r}; run 'aim gguf bind' without --verify first.")
        if not verify and candidate.exists():
            raise ValueError(f"File {str(candidate)!r} already exists; use --verify or choose a new -o name.")

    cfg, tensors, block_inputs, full_sha, pins, file_size, snap, _ = inspect_gguf_file(path)
    manifest_sha = _manifest_digest(tensors, pins)
    model = build_gguf_graph(
        path.name,
        cfg,
        tensors,
        block_inputs,
        file_size=file_size,
        file_sha256=full_sha,
        manifest_sha256=manifest_sha,
    )
    text, raw_asset = _format(model, asset.name, pins)
    plan_bytes = format_plan(path.name, cfg, tensors, pins, file_size=file_size, file_sha256=full_sha)

    # Roundtrip parse check before writing.
    parsed, ranges, declared = _Multi(text).parse({asset.name: raw_asset}.__getitem__, source)
    check_binding(parsed, ranges, declared)
    _check_graph(parsed, ranges)

    created: list[tuple[Path, os.stat_result]] = []

    def store_or_verify(target: Path, data: bytes) -> None:
        if verify:
            if read_limited(target) != data:
                raise ValueError(f"File {str(target)!r} differs from verified GGUF binding.")
        else:
            with target.open("xb") as f:
                created.append((target, os.fstat(f.fileno())))
                if f.write(data) != len(data):
                    raise OSError(f"Incomplete write to {str(target)!r}.")

    try:
        store_or_verify(asset, raw_asset)
        store_or_verify(source, text.encode("utf-8"))
        if _stat_key(path.lstat()) != snap:
            raise ValueError("GGUF file changed during binding.")
        store_or_verify(plan, plan_bytes)
    except BaseException:
        for target, owner in reversed(created):
            try:
                cur = target.lstat()
                if stat.S_ISREG(cur.st_mode) and os.path.samestat(owner, cur):
                    target.unlink(missing_ok=True)
            except FileNotFoundError:
                continue
        raise

    return dict(
        action="bind",
        program=str(source),
        architecture=cfg["architecture"],
        layers=cfg["layers"],
        dim=cfg["dim"],
        inner=cfg["inner"],
        heads=cfg["heads"],
        kv_heads=cfg["kv_heads"],
        vocab=cfg["vocab"],
        tied_output=cfg["tied_output"],
        gguf_sha256=full_sha,
        gguf_bytes=file_size,
        weight_bytes=sum(t.size for t in tensors),
        tensors=len(tensors),
        native_nodes=len(model.graph.node),
        copied_weight_bytes=0,
        verified_existing=verify,
        plan_sha256=sha256(plan_bytes).hexdigest(),
        sidecar_bytes=sum(p.stat().st_size for p in outputs),
    )
