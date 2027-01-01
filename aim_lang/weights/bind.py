"""Dynamic GGUF v3 model fetcher, strict qwen2 aim.gguf binder, and streaming causal executor."""
from __future__ import annotations

from dataclasses import dataclass
from errno import ENOENT
from functools import lru_cache
from hashlib import sha256
import http.client
import math
from math import prod
import os
from pathlib import Path
import re
import stat
import struct
from typing import BinaryIO
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

from .gguf import Tensor, _Index, read_index
from aim_lang.net.convert import read_limited
from aim_lang.net.external import _location
from aim_lang.net.multi import _Multi, _check_graph, _format
from aim_lang.tools.wasm_gguf import SUPPORTED_GGML_TYPES, dequantize_numpy


@dataclass(frozen=True)
class _Span:
    location: str
    offset: int
    length: int

DOMAIN = "aim.gguf"
PLAN_MAGIC = "AIMGGUF1"

SUPPORTED_ARCHITECTURES: tuple[str, ...] = ("qwen2",)

_ALLOWED_QWEN2_KEYS: frozenset[str] = frozenset({
    "qwen2.block_count",
    "qwen2.embedding_length",
    "qwen2.feed_forward_length",
    "qwen2.attention.head_count",
    "qwen2.attention.head_count_kv",
    "qwen2.attention.layer_norm_rms_epsilon",
    "qwen2.context_length",
    "qwen2.rope.freq_base",
    "qwen2.rope.dimension_count",
    "qwen2.vocab_size",
    "qwen2.attention.causal",
})

_ALLOWED_TOKENIZER_KEYS: frozenset[str] = frozenset({
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.unknown_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_eos_token",
    "tokenizer.ggml.add_space_prefix",
    "tokenizer.chat_template",
    "tokenizer.vocab_size",
})

# Single shared GGML quantization table imported from wasm_gguf.
GGML_BLOCKS: dict[int, tuple[int, int]] = {
    tid: (elems, nbytes) for tid, (_, elems, nbytes) in SUPPORTED_GGML_TYPES.items()
}
_SUPPORTED_TYPE_NAMES = ", ".join(name for _, (name, _, _) in sorted(SUPPORTED_GGML_TYPES.items()))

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
        raise ValueError("Pusty adres źródłowy GGUF.")
    if any(ch.isspace() or ord(ch) < 32 for ch in spec):
        raise ValueError("Adres źródłowy GGUF nie może zawierać spacji ani znaków sterujących.")
    parsed = urllib.parse.urlparse(spec)
    if parsed.scheme in ("https", "http"):
        if not parsed.netloc:
            raise ValueError(f"Nieprawidłowy adres URL GGUF: {spec!r}.")
        return spec
    if parsed.scheme:
        raise ValueError(f"Nieobsługiwany schemat adresu {parsed.scheme!r}; użyj https:// lub właściciel/repo/plik.gguf.")
    parts = [p for p in spec.split("/") if p]
    if len(parts) < 3 or any(p in (".", "..") for p in parts) or not parts[-1].lower().endswith(".gguf"):
        raise ValueError("Podaj pełny adres https:// lub ścieżkę HuggingFace 'właściciel/repo/model.gguf'.")
    owner, repo = parts[0], parts[1]
    rel_file = "/".join(urllib.parse.quote(p, safe="._-") for p in parts[2:])
    return f"https://huggingface.co/{urllib.parse.quote(owner)}/{urllib.parse.quote(repo)}/resolve/main/{rel_file}"


def check_gguf_filename(name: str) -> None:
    _location(name)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.gguf", name) or ".." in name:
        raise ValueError(
            "Nazwa pliku GGUF musi zaczynać się od litery ASCII lub cyfry, kończyć na .gguf "
            "i zawierać wyłącznie litery ASCII, cyfry, '_', '-' oraz pojedyncze kropki."
        )


def fetch_gguf(
    source_spec: str,
    output: Path,
    *,
    expected_sha256: str | None = None,
    chunk_bytes: int = 1 << 20,
    timeout: float = 120.0,
) -> dict:
    """Stream a GGUF file from a dynamic URL into a new local file with truncation and SHA-256 verification."""
    output = Path(output)
    check_gguf_filename(output.name)
    if output.exists() or output.is_symlink():
        raise ValueError(f"Plik docelowy {str(output)!r} już istnieje.")
    if expected_sha256 is not None:
        expected_sha256 = expected_sha256.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
            raise ValueError("Oczekiwany skrót SHA-256 musi składać się z 64 małych cyfr szesnastkowych.")
    url = resolve_gguf_url(source_spec)
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256()
    written = 0
    expected_len: int | None = None
    created_stat = None
    try:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AIM-GGUF/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, output.open("xb") as dst:
                created_stat = os.fstat(dst.fileno())
                raw_cl = resp.headers.get("Content-Length") if resp.headers is not None else None
                if raw_cl is not None:
                    raw_cl = raw_cl.strip()
                    if not raw_cl.isascii() or not raw_cl.isdecimal():
                        raise ValueError(f"Nieprawidłowy nagłówek Content-Length: {raw_cl!r}.")
                    expected_len = int(raw_cl)
                while True:
                    chunk = resp.read(chunk_bytes)
                    if not chunk:
                        break
                    if not written and len(chunk) >= 4 and chunk[:4] != b"GGUF":
                        raise ValueError("Pobierany zasób nie zaczyna się od nagłówka GGUF.")
                    dst.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)
        except http.client.IncompleteRead as exc:
            got = written + len(exc.partial or b"")
            raise ValueError(f"Pobieranie GGUF zostało przerwane (ucięty strumień po {got} B).") from exc
        except http.client.HTTPException as exc:
            raise ValueError(f"Błąd protokołu HTTP podczas pobierania GGUF: {exc}.") from exc
        except urllib.error.HTTPError as exc:
            raise ValueError(f"Błąd HTTP {exc.code} podczas pobierania GGUF z {url}.") from exc
        except urllib.error.URLError as exc:
            raise ValueError(f"Nie udało się połączyć z adresem GGUF: {exc.reason}.") from exc
        if expected_len is not None and written != expected_len:
            raise ValueError(
                f"Pobieranie GGUF zostało przerwane: odebrano {written} z {expected_len} B."
            )
        if written < 64:
            raise ValueError("Pobrany strumień GGUF jest ucięty.")
        actual_sha = digest.hexdigest()
        if expected_sha256 is not None and actual_sha != expected_sha256:
            raise ValueError(f"Niezgodny skrót SHA-256: oczekiwano {expected_sha256}, otrzymano {actual_sha}.")
        with output.open("rb") as verify_f:
            read_index(verify_f, file_size=written)
            _read_metadata(verify_f, written)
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
        raise ValueError("Oczekiwano pliku GGUF w wersji 3 (little-endian).")
    meta: dict[str, object] = {}

    def read_scalar(typ: int):
        if typ == 8:
            length = reader.number(8)
            raw = reader.read(length)
            return raw.decode("utf-8", errors="surrogateescape")
        fmt = _SCALAR_FMT.get(typ)
        if fmt is None:
            raise ValueError(f"Nieobsługiwany typ wartości metadanych GGUF ({typ}).")
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, reader.read(size))[0]

    for _ in range(count):
        key = reader.name(65535, "ascii")
        typ = reader.number(4)
        if typ == 9:
            elem_type, arr_len = struct.unpack("<IQ", reader.read(12))
            if arr_len > reader.remaining_items:
                raise ValueError("Tablica metadanych GGUF przekracza limit elementów.")
            reader.remaining_items -= arr_len
            if key.startswith("tokenizer.") and key not in _ALLOWED_TOKENIZER_KEYS:
                raise ValueError(f"Nieobsługiwane pole metadanych tokenizera GGUF {key!r}.")
            if key == "tokenizer.ggml.tokens" and elem_type == 8:
                if include_tokenizer:
                    meta[key] = [read_scalar(8) for _ in range(arr_len)]
                    meta["tokenizer.vocab_size"] = int(arr_len)
                else:
                    meta["tokenizer.vocab_size"] = int(arr_len)
                    reader.metadata(elem_type, arr_len, 1)
            elif include_tokenizer and key in (
                "tokenizer.ggml.merges",
                "tokenizer.ggml.token_type",
            ):
                meta[key] = [read_scalar(elem_type) for _ in range(arr_len)]
            else:
                reader.metadata(elem_type, arr_len, 1)
        else:
            meta[key] = read_scalar(typ)
    return meta


def validate_tokenizer_metadata(meta: dict, *, require_bpe: bool = False) -> None:
    """Enforce the Qwen2 byte-level BPE tokenizer metadata allow-list."""
    for key in sorted(k for k in meta if k.startswith("tokenizer.")):
        if key not in _ALLOWED_TOKENIZER_KEYS:
            raise ValueError(f"Nieobsługiwane pole metadanych tokenizera GGUF {key!r}.")
    tok_model = meta.get("tokenizer.ggml.model")
    if tok_model is not None and tok_model != "gpt2":
        raise ValueError(f"Nieobsługiwany model tokenizera GGUF {tok_model!r} (wymagany 'gpt2').")
    tok_pre = meta.get("tokenizer.ggml.pre")
    if tok_pre is not None and tok_pre != "qwen2":
        raise ValueError(f"Nieobsługiwany pre-tokenizer GGUF {tok_pre!r} (wymagany 'qwen2').")
    for flag_key in (
        "tokenizer.ggml.add_bos_token",
        "tokenizer.ggml.add_eos_token",
        "tokenizer.ggml.add_space_prefix",
    ):
        if flag_key in meta and meta[flag_key] is not False:
            raise ValueError(f"Nieobsługiwana wartość {flag_key}={meta[flag_key]!r} (wymagane False dla qwen2).")
    if require_bpe:
        if tok_model != "gpt2":
            raise ValueError(
                "Kodowanie tekstu --prompt wymaga tokenizer.ggml.model='gpt2'; użyj --tokens lub --tensor."
            )
        if tok_pre != "qwen2":
            raise ValueError(
                "Kodowanie tekstu --prompt wymaga tokenizer.ggml.pre='qwen2'; użyj --tokens lub --tensor."
            )
        merges = meta.get("tokenizer.ggml.merges")
        if not isinstance(merges, list) or not merges:
            raise ValueError(
                "Tokenizer GGUF nie zawiera reguł BPE (tokenizer.ggml.merges); użyj --tokens lub --tensor."
            )
        tok_types = meta.get("tokenizer.ggml.token_type")
        tokens = meta.get("tokenizer.ggml.tokens")
        if not isinstance(tok_types, list) or not isinstance(tokens, list) or len(tok_types) != len(tokens):
            raise ValueError(
                "Kodowanie tekstu --prompt wymaga pełnej tablicy tokenizer.ggml.token_type zgodnej ze słownikiem."
            )


def _exact_tensor(t: Tensor) -> Tensor:
    spec = GGML_BLOCKS.get(t.typ)
    if spec is None:
        raise ValueError(
            f"Nieobsługiwany typ kwantyzacji GGML ({t.typ}) w tensorze {t.name!r}; "
            f"obsługiwane: {_SUPPORTED_TYPE_NAMES}."
        )
    block_elems, block_bytes = spec
    if t.shape[0] % block_elems != 0:
        raise ValueError(
            f"Wymiar {t.shape[0]} tensora {t.name!r} nie dzieli się przez rozmiar bloku {block_elems}."
        )
    logical_bytes = prod(t.shape) // block_elems * block_bytes
    if logical_bytes > t.size:
        raise ValueError(f"Dane tensora {t.name!r} są ucięte ({t.size} < {logical_bytes}).")
    return Tensor(t.name, t.typ, t.shape, t.offset, logical_bytes)


def extract_architecture(meta: dict, tensors_by_name: dict[str, Tensor]) -> dict:
    """Validate and derive qwen2 transformer hyperparameters from GGUF metadata and tensor shapes."""
    arch = meta.get("general.architecture")
    if not isinstance(arch, str) or not re.fullmatch(r"[a-z0-9_]+", arch):
        raise ValueError(f"Brak lub nieprawidłowe pole general.architecture w GGUF: {arch!r}.")
    if arch not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"Nieobsługiwana architektura GGUF {arch!r}; obsługiwane: {', '.join(SUPPORTED_ARCHITECTURES)}."
        )

    arch_prefix = f"{arch}."
    for key in sorted(k for k in meta if k.startswith(arch_prefix)):
        if key not in _ALLOWED_QWEN2_KEYS:
            raise ValueError(f"Nieobsługiwane pole metadanych GGUF {key!r}.")
    validate_tokenizer_metadata(meta, require_bpe=False)

    def req_int(suffix: str, low: int = 1, high: int = 1 << 24) -> int:
        val = meta.get(f"{arch}.{suffix}")
        if type(val) is not int or not (low <= val <= high):
            raise ValueError(f"Brak lub wartość spoza zakresu w metadanych GGUF {arch}.{suffix}: {val!r}.")
        return val

    layers = req_int("block_count", 1, 512)
    dim = req_int("embedding_length", 8, 65536)
    inner = req_int("feed_forward_length", 8, 262144)
    if inner % 4 != 0:
        raise ValueError(f"Szerokość warstwy FFN ({inner}) musi być wielokrotnością 4 dla SIMD128.")
    heads = req_int("attention.head_count", 1, 1024)
    kv_heads_raw = meta.get(f"{arch}.attention.head_count_kv", heads)
    if type(kv_heads_raw) is not int or not (1 <= kv_heads_raw <= heads) or heads % kv_heads_raw != 0:
        raise ValueError(f"Nieprawidłowa wartość head_count_kv {kv_heads_raw!r} dla head_count {heads}.")
    if dim % heads != 0 or (dim // heads) % 4 != 0:
        raise ValueError(
            f"Wymiar głowicy ({dim} / {heads}) musi być całkowitą wielokrotnością 4 dla RoPE i SIMD128."
        )
    head_dim = dim // heads
    kv_dim = kv_heads_raw * head_dim

    rope_dim_key = f"{arch}.rope.dimension_count"
    if rope_dim_key in meta and meta[rope_dim_key] != head_dim:
        raise ValueError(
            f"Nieobsługiwana wartość {rope_dim_key}={meta[rope_dim_key]!r} (oczekiwano {head_dim})."
        )
    causal_key = f"{arch}.attention.causal"
    if causal_key in meta and meta[causal_key] is not True:
        raise ValueError(f"Nieobsługiwana wartość {causal_key}={meta[causal_key]!r} (wymagane True).")

    context_length = req_int("context_length", 1, 1 << 24)

    rope_key = f"{arch}.rope.freq_base"
    if rope_key not in meta:
        raise ValueError(f"Brak wymaganego pola metadanych GGUF {rope_key!r}.")
    rope_raw = meta[rope_key]
    if isinstance(rope_raw, bool) or not isinstance(rope_raw, (int, float)) or not math.isfinite(rope_raw) or rope_raw <= 0:
        raise ValueError(f"Nieprawidłowa wartość {rope_key}: {rope_raw!r}.")

    eps_key = f"{arch}.attention.layer_norm_rms_epsilon"
    if eps_key not in meta:
        raise ValueError(f"Brak wymaganego pola metadanych GGUF {eps_key!r}.")
    eps_raw = meta[eps_key]
    if isinstance(eps_raw, bool) or not isinstance(eps_raw, (int, float)) or not math.isfinite(eps_raw) or eps_raw <= 0:
        raise ValueError(f"Nieprawidłowa wartość {eps_key}: {eps_raw!r}.")

    if "token_embd.weight" not in tensors_by_name:
        raise ValueError("W pliku GGUF brakuje wymaganego tensora 'token_embd.weight'.")
    emb_shape = tensors_by_name["token_embd.weight"].shape
    if len(emb_shape) != 2 or emb_shape[0] != dim:
        raise ValueError(f"Nieoczekiwany kształt token_embd.weight {emb_shape}; oczekiwano ({dim}, vocab).")
    vocab = int(emb_shape[1])
    vocab_key = f"{arch}.vocab_size"
    if vocab_key in meta and meta[vocab_key] != vocab:
        raise ValueError(f"Pole {vocab_key} ({meta[vocab_key]}) nie zgadza się z liczbą wierszy zanurzeń ({vocab}).")
    meta_vocab = meta.get("tokenizer.vocab_size")
    if meta_vocab is not None and int(meta_vocab) != vocab:
        if "tokenizer.ggml.tokens" not in meta:
            raise ValueError(
                f"Rozmiar słownika tokenizera ({meta_vocab}) nie zgadza się z liczbą wierszy zanurzeń ({vocab})."
            )

    eos_raw = meta.get("tokenizer.ggml.eos_token_id")
    if type(eos_raw) is not int or not (0 <= eos_raw < vocab):
        raise ValueError(
            f"Brak lub nieprawidłowe pole tokenizer.ggml.eos_token_id ({eos_raw!r}); oczekiwano 0…{vocab - 1}."
        )
    bos_raw = meta.get("tokenizer.ggml.bos_token_id", -1)
    if type(bos_raw) is not int or not (-1 <= bos_raw < vocab):
        raise ValueError(
            f"Nieprawidłowe pole tokenizer.ggml.bos_token_id ({bos_raw!r}); oczekiwano -1…{vocab - 1}."
        )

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
        bos_token_id=int(bos_raw),
        eos_token_id=int(eos_raw),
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
            raise ValueError(f"Brak wymaganego tensora GGUF {name!r}.")
        t = _exact_tensor(t)
        if t.shape != expected_shape:
            raise ValueError(f"Tensor {name!r} ma kształt {t.shape}, oczekiwano {expected_shape}.")
        if name.endswith(".bias") and t.typ not in (0, 1):
            raise ValueError(f"Wektor przesunięć {name!r} wymaga typu F32 lub F16 (otrzymano {t.typ}).")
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
        raise ValueError(f"Nierozpoznane dodatkowe tensory w GGUF: {', '.join(extra[:5])}.")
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
            raise ValueError("Nakładające się zakresy bajtów tensorów GGUF.")
        while length:
            n = stream.readinto(buf[: min(length, len(buf))])
            if not n:
                raise ValueError("Nieoczekiwany koniec pliku podczas obliczania skrótu GGUF.")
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
        raise ValueError("Rozmiar pliku GGUF uległ zmianie podczas odczytu.")
    return whole.hexdigest(), pins


def _stat_key(info):
    if not stat.S_ISREG(info.st_mode) or info.st_size < 64:
        raise ValueError("Oczekiwano niepustego zwykłego pliku GGUF.")
    change = None if os.name == "nt" else info.st_ctime_ns
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, change


def inspect_gguf_file(path: Path, *, include_tokenizer: bool = False):
    if path.is_symlink():
        raise ValueError("Podaj zwykły plik GGUF, a nie dowiązanie symboliczne.")
    snap = _stat_key(path.lstat())
    file_size = snap[2]
    with path.open("rb") as f:
        if _stat_key(os.fstat(f.fileno())) != snap:
            raise ValueError("Plik GGUF zmienił się podczas otwierania.")
        raw_tensors = read_index(f, file_size=file_size)
        meta = _read_metadata(f, file_size, include_tokenizer=include_tokenizer)
        by_name = {t.name: t for t in raw_tensors}
        cfg = extract_architecture(meta, by_name)
        tensors, block_inputs = ordered_decoder_tensors(cfg, by_name)
        full_sha, pins = _hash_gguf_file(f, tensors, file_size)
        if _stat_key(os.fstat(f.fileno())) != snap:
            raise ValueError("Plik GGUF zmienił się podczas obliczania skrótów.")
    if _stat_key(path.lstat()) != snap:
        raise ValueError("Plik GGUF zmienił się podczas weryfikacji.")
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
        raise ValueError("Niekompletne lub nierozpoznane metadane programu aim.gguf.")
    for key in ("gguf.sha256", "gguf.manifest_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", props[key]):
            raise ValueError(f"Nieprawidłowy skrót SHA-256 w polu {key}.")

    emb_loc = ranges.get("token_embd.weight")
    if emb_loc is None:
        raise ValueError("Brak token_embd.weight w zewnętrznych zakresach aim.gguf.")
    filename = emb_loc.location
    check_gguf_filename(filename)
    file_size = int(props["gguf.size"])
    if file_size < 64:
        raise ValueError("Nieprawidłowe pole gguf.size w metadanych aim.gguf.")

    by_init = {}
    for w in model.graph.initializer:
        part = ranges.get(w.name)
        if part is None or part.location != filename:
            raise ValueError(f"Nieprawidłowe powiązanie zewnętrzne wagi {w.name!r}.")
        tokens = w.doc_string.split()
        if len(tokens) != 4 or tokens[0] != "GGML":
            raise ValueError(f"Uszkodzony opis GGML przy wadze {w.name!r}.")
        typ, ne0, ne1 = int(tokens[1]), int(tokens[2]), int(tokens[3])
        shape = (ne0,) if w.name.endswith((".bias", "_norm.weight")) and ne1 == 1 else (ne0, ne1)
        if part.offset < 0 or part.length <= 0 or part.offset + part.length > file_size:
            raise ValueError(f"Zakres bajtów wagi {w.name!r} wykracza poza plik GGUF.")
        by_init[w.name] = Tensor(w.name, typ, shape, part.offset, part.length)

    if len(by_init) != len(ranges):
        raise ValueError("Niezgodna liczba inicjalizatorów w grafie aim.gguf.")

    sorted_spans = sorted(by_init.values(), key=lambda t: t.offset)
    for prev, cur in zip(sorted_spans, sorted_spans[1:]):
        if prev.offset + prev.size > cur.offset:
            raise ValueError(f"Nakładające się zakresy tensorów w aim.gguf: {prev.name} oraz {cur.name}.")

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
        raise ValueError("Niespójna flaga gguf.tied_output.")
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
        raise ValueError("Topologia grafu aim.gguf lub metadane nie odpowiadają zadeklarowanemu układowi GGUF.")
    if pins is not None:
        if len(pins) != len(tensors) or _manifest_digest(tensors, pins) != props["gguf.manifest_sha256"]:
            raise ValueError("Niezgodny wykaz skrótów SHA-256 tensorów aim.gguf.")
    return filename, cfg, tensors


def checked_pins(path: Path, model, ranges) -> dict[str, str]:
    filename, cfg, expected_tensors = check_binding(model, ranges)
    props = {p.key: p.value for p in model.metadata_props}
    gguf_path = path.parent / filename
    real_cfg, tensors, _, full_sha, pins, file_size, _, _ = inspect_gguf_file(gguf_path)
    if (
        file_size != int(props["gguf.size"])
        or full_sha != props["gguf.sha256"]
        or real_cfg != cfg
        or tensors != expected_tensors
        or _manifest_digest(tensors, pins) != props["gguf.manifest_sha256"]
    ):
        raise ValueError("Zewnętrzny plik GGUF nie zgadza się z przypiętym programem aim.gguf.")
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
    """Bind a qwen2 GGUF causal decoder into .aim + .aimdata + .plan without copying weights."""
    path = Path(path)
    check_gguf_filename(path.name)
    if not path.exists() and not path.is_symlink():
        raise FileNotFoundError(ENOENT, os.strerror(ENOENT), str(path))
    source = Path(output) if output is not None else path.with_suffix(".aim")
    if source.suffix.lower() != ".aim":
        raise ValueError("Wyjściowy program AIM musi mieć rozszerzenie .aim.")
    if source.parent.resolve() != path.parent.resolve():
        raise ValueError("Powiązany plik .aim musi znajdować się w tym samym katalogu co wagi GGUF.")
    asset = source.with_suffix(".aimdata")
    plan = source.with_suffix(".plan")
    outputs = (source, asset, plan)
    for candidate in outputs:
        _location(candidate.name)
        if candidate.is_symlink():
            raise ValueError(f"{str(candidate)!r} jest dowiązaniem symbolicznym; oczekiwano zwykłego pliku.")
        if verify and not candidate.is_file():
            raise ValueError(f"Brak pliku {str(candidate)!r}; uruchom najpierw 'aim gguf bind' bez --verify.")
        if not verify and candidate.exists():
            raise ValueError(f"Plik {str(candidate)!r} już istnieje; użyj --verify lub wskaż nową nazwę przez -o.")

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

    parsed, ranges, declared = _Multi(text).parse({asset.name: raw_asset}.__getitem__, source)
    check_binding(parsed, ranges, declared)
    _check_graph(parsed, ranges)

    created: list[tuple[Path, os.stat_result]] = []

    def store_or_verify(target: Path, data: bytes) -> None:
        if verify:
            if read_limited(target) != data:
                raise ValueError(f"Plik {str(target)!r} różni się od zweryfikowanego wiązania GGUF.")
        else:
            with target.open("xb") as f:
                created.append((target, os.fstat(f.fileno())))
                if f.write(data) != len(data):
                    raise OSError(f"Niepełny zapis pliku {str(target)!r}.")

    try:
        store_or_verify(asset, raw_asset)
        store_or_verify(source, text.encode("utf-8"))
        if _stat_key(path.lstat()) != snap:
            raise ValueError("Plik GGUF zmienił się podczas zapisywania wiązania.")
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


@lru_cache(maxsize=1)
def _gpt2_byte_maps() -> tuple[dict[int, str], dict[str, int]]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {ch: b for b, ch in b2u.items()}
    return b2u, u2b


_QWEN2_WS = r"\t\n\x0b\x0c\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"


def _compile_qwen2_pre_regex(text: str) -> re.Pattern[str]:
    """Compile the exact Qwen2 Unicode pre-tokenization pattern covering all codepoints in text."""
    extra_l = "".join(
        re.escape(ch)
        for ch in sorted({c for c in text if ord(c) >= 128 and unicodedata.category(c)[0] == "L"})
    )
    extra_n = "".join(
        re.escape(ch)
        for ch in sorted({c for c in text if ord(c) >= 128 and unicodedata.category(c)[0] == "N"})
    )
    pl = "A-Za-z" + extra_l
    pn = "0-9" + extra_n
    ws = _QWEN2_WS
    return re.compile(
        r"(?:(?i:'s|'t|'re|'ve|'m|'ll|'d))"
        rf"|[^\r\n{pl}{pn}]?[{pl}]+"
        rf"|[{pn}]"
        rf"| ?[^{ws}{pl}{pn}]+[\r\n]*"
        rf"|[{ws}]*[\r\n]+"
        rf"|[{ws}]+(?![^{ws}])"
        rf"|[{ws}]+"
    )


def encode_gguf_prompt(meta: dict, text: str) -> list[int]:
    """Encode UTF-8 text into token IDs using the exact Qwen2 byte-level BPE pre-tokenizer and vocabulary."""
    tokens = meta.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or not tokens:
        raise ValueError("Plik GGUF nie zawiera tablicy słownika tokenizer.ggml.tokens; przekaż identyfikatory tokenów.")
    validate_tokenizer_metadata(meta, require_bpe=True)
    tok_to_id = {tok: idx for idx, tok in enumerate(tokens)}
    merges_raw = meta["tokenizer.ggml.merges"]
    tok_types = meta["tokenizer.ggml.token_type"]

    merge_ranks: dict[tuple[str, str], int] = {}
    for rank, line in enumerate(merges_raw):
        if isinstance(line, str):
            sp = line.find(" ")
            if sp > 0:
                merge_ranks[(line[:sp], line[sp + 1 :])] = rank

    b2u, _ = _gpt2_byte_maps()
    # Discover all CONTROL (3) and USER_DEFINED (4) added/special tokens (e.g. <|im_start|>, <tool_call>).
    specials = sorted(
        (tok for idx, tok in enumerate(tokens) if tok and tok_types[idx] in (3, 4)),
        key=lambda t: (-len(t), tok_to_id[t]),
    )

    def bpe_piece(piece: str) -> list[int]:
        if not piece:
            return []
        encoded = "".join(b2u[b] for b in piece.encode("utf-8"))
        word = list(encoded)
        while len(word) > 1:
            best_rank = 1 << 30
            best_pair = None
            for a, b in zip(word, word[1:]):
                r = merge_ranks.get((a, b))
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = (a, b)
            if best_pair is None:
                break
            merged: list[str] = []
            i = 0
            pa, pb = best_pair
            while i < len(word):
                if i + 1 < len(word) and word[i] == pa and word[i + 1] == pb:
                    merged.append(pa + pb)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = merged
        out_ids: list[int] = []
        for sym in word:
            tid = tok_to_id.get(sym)
            if tid is None:
                raise ValueError(f"Brak symbolu BPE {sym!r} w słowniku GGUF.")
            out_ids.append(tid)
        return out_ids

    ids: list[int] = []
    pos = 0
    pat = _compile_qwen2_pre_regex(unicodedata.normalize("NFC", text))
    while pos < len(text):
        hit_spec = None
        hit_at = len(text)
        for sp_tok in specials:
            idx = text.find(sp_tok, pos)
            if idx != -1 and idx < hit_at:
                hit_at = idx
                hit_spec = sp_tok
        segment = unicodedata.normalize("NFC", text[pos:hit_at])
        for m in pat.finditer(segment):
            ids.extend(bpe_piece(m.group(0)))
        if hit_spec is not None:
            ids.append(tok_to_id[hit_spec])
            pos = hit_at + len(hit_spec)
        else:
            break
    if not ids:
        raise ValueError("Tekst wejściowy nie zawiera żadnych tokenów.")
    return ids


def decode_gguf_tokens(meta: dict, token_ids: list[int], *, eos_token_id: int | None = None) -> str:
    tokens = meta.get("tokenizer.ggml.tokens")
    tok_types = meta.get("tokenizer.ggml.token_type")
    has_types = isinstance(tok_types, list) and isinstance(tokens, list) and len(tok_types) == len(tokens)
    eos_id = meta.get("tokenizer.ggml.eos_token_id") if eos_token_id is None else eos_token_id

    def is_skipped_special(tid: int) -> bool:
        if type(eos_id) is int and eos_id >= 0 and tid == eos_id:
            return True
        if has_types and 0 <= tid < len(tok_types) and tok_types[tid] == 3:
            return True
        return False

    filtered_ids = [tid for tid in token_ids if not is_skipped_special(tid)]
    if not isinstance(tokens, list) or not tokens:
        return " ".join(map(str, filtered_ids))
    has_merges = isinstance(meta.get("tokenizer.ggml.merges"), list) and bool(meta.get("tokenizer.ggml.merges"))
    if not has_merges:
        return " ".join(tokens[t] if 0 <= t < len(tokens) else str(t) for t in filtered_ids)
    _, u2b = _gpt2_byte_maps()
    raw = bytearray()
    pieces: list[str] = []
    for tid in filtered_ids:
        if not (0 <= tid < len(tokens)):
            continue
        piece = tokens[tid]
        if has_types and tok_types[tid] in (4, 5):
            if raw:
                pieces.append(raw.decode("utf-8", errors="replace"))
                raw.clear()
            pieces.append(piece)
        elif all(ch in u2b for ch in piece):
            for ch in piece:
                raw.append(u2b[ch])
        else:
            if raw:
                pieces.append(raw.decode("utf-8", errors="replace"))
                raw.clear()
            pieces.append(piece)
    if raw:
        pieces.append(raw.decode("utf-8", errors="replace"))
    return "".join(pieces)


def load_bound_gguf(path: Path, *, include_tokenizer: bool = False) -> tuple[Path, dict, list[Tensor], dict]:
    """Load and cryptographically verify a bound aim.gguf .aim or .onnx program and its GGUF weights."""
    target = Path(path).resolve(strict=True)
    suffix = target.suffix.lower()
    if suffix == ".aim":
        from aim_lang.net.multi import read_multi
        source = read_limited(target).decode("utf-8-sig")
        model, _ = read_multi(source, target, inspect=False)
        ranges = {}
        for w in model.graph.initializer:
            kv = {e.key: e.value for e in w.external_data}
            ranges[w.name] = _Span(kv["location"], int(kv["offset"]), int(kv["length"]))
    elif suffix == ".onnx":
        raw = read_limited(target)
        model = onnx.load_model_from_string(raw)
        if not any(i.domain == DOMAIN for i in model.opset_import):
            raise ValueError("Plik ONNX nie jest powiązanym programem aim.gguf.")
        ranges = {}
        for w in model.graph.initializer:
            kv = {e.key: e.value for e in w.external_data}
            if {"location", "offset", "length"} <= set(kv):
                ranges[w.name] = _Span(kv["location"], int(kv["offset"]), int(kv["length"]))
    else:
        raise ValueError("Podaj powiązany plik .aim lub zbudowany plik .onnx programu aim.gguf.")

    filename, cfg, expected_tensors = check_binding(model, ranges)
    props = {p.key: p.value for p in model.metadata_props}
    gguf_path = target.parent / filename
    real_cfg, tensors, _, full_sha, pins, file_size, _, meta = inspect_gguf_file(
        gguf_path, include_tokenizer=include_tokenizer
    )
    if (
        file_size != int(props["gguf.size"])
        or full_sha != props["gguf.sha256"]
        or real_cfg != cfg
        or tensors != expected_tensors
        or _manifest_digest(tensors, pins) != props["gguf.manifest_sha256"]
    ):
        raise ValueError("Zewnętrzny plik GGUF nie zgadza się z przypiętym programem aim.gguf.")
    return gguf_path, cfg, tensors, meta


def run_gguf_forward(
    gguf_path: Path,
    cfg: dict,
    tensors: list[Tensor],
    token_ids: list[int],
    *,
    max_new_tokens: int = 0,
    stop_on_eos: bool = True,
) -> tuple[np.ndarray, list[int]]:
    """Stream-execute a verified qwen2 GGUF causal transformer in pure NumPy with bounded RAM."""
    if not token_ids:
        raise ValueError("Sekwencja wejściowa tokenów nie może być pusta.")
    if max_new_tokens < 0 or max_new_tokens > 4096:
        raise ValueError("Liczba generowanych tokenów musi mieścić się w zakresie 0…4096.")
    vocab = cfg["vocab"]
    max_ctx = cfg["context_length"]
    total_budget = len(token_ids) + max_new_tokens
    if total_budget > max_ctx:
        raise ValueError(
            f"Przekroczono limit kontekstu modelu ({total_budget} > {max_ctx})."
        )
    for tok in token_ids:
        if type(tok) is not int or not (0 <= tok < vocab):
            raise ValueError(f"Identyfikator tokenu {tok!r} wykracza poza słownik 0…{vocab - 1}.")

    dim = cfg["dim"]
    inner = cfg["inner"]
    heads = cfg["heads"]
    kv_heads = cfg["kv_heads"]
    head_dim = cfg["head_dim"]
    kv_dim = cfg["kv_dim"]
    kv_mul = heads // kv_heads
    layers = cfg["layers"]
    eps = np.float32(cfg["rms_norm_eps"])
    rope_base = float(cfg["rope_base"])
    scale = np.float32(1.0 / math.sqrt(head_dim))

    by_name = {t.name: t for t in tensors}
    t_emb = by_name["token_embd.weight"]
    _, emb_blk_elems, emb_blk_bytes = SUPPORTED_GGML_TYPES[t_emb.typ]
    emb_row_bytes = (dim // emb_blk_elems) * emb_blk_bytes

    t_head = t_emb if cfg["tied_output"] else by_name["output.weight"]
    _, head_blk_elems, head_blk_bytes = SUPPORTED_GGML_TYPES[t_head.typ]
    head_row_bytes = (dim // head_blk_elems) * head_blk_bytes

    half = head_dim // 2
    k_idx = np.arange(half, dtype=np.float64)
    inv_freq = rope_base ** (-2.0 * k_idx / head_dim)

    k_cache = np.zeros((layers, total_budget, kv_dim), dtype=np.float32)
    v_cache = np.zeros((layers, total_budget, kv_dim), dtype=np.float32)

    def rms_batch(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        ss = np.mean(x.astype(np.float32) ** 2, axis=-1, keepdims=True)
        return (x * (1.0 / np.sqrt(ss + eps)).astype(np.float32)) * w

    def rope_batch(v: np.ndarray, n_h: int, positions: np.ndarray) -> np.ndarray:
        n_t = len(positions)
        out = v.reshape(n_t, n_h, head_dim).copy()
        angles = positions[:, None] * inv_freq[None, :]
        c = np.cos(angles).astype(np.float32)[:, None, :]
        s = np.sin(angles).astype(np.float32)[:, None, :]
        x0, x1 = out[:, :, :half].copy(), out[:, :, half:].copy()
        out[:, :, :half] = x0 * c - x1 * s
        out[:, :, half:] = x0 * s + x1 * c
        return out.reshape(n_t, n_h * head_dim)

    with Path(gguf_path).open("rb") as f:
        def load_vec(name: str, length: int) -> np.ndarray:
            t = by_name[name]
            f.seek(t.offset)
            return dequantize_numpy(f.read(t.size), t.typ, length)

        def load_mat(name: str, rows: int, cols: int) -> np.ndarray:
            t = by_name[name]
            f.seek(t.offset)
            return dequantize_numpy(f.read(t.size), t.typ, rows * cols).reshape(rows, cols)

        def load_emb_rows(toks: list[int]) -> np.ndarray:
            out = np.empty((len(toks), dim), dtype=np.float32)
            for idx, tid in enumerate(toks):
                f.seek(t_emb.offset + tid * emb_row_bytes)
                out[idx] = dequantize_numpy(f.read(emb_row_bytes), t_emb.typ, dim)
            return out

        out_norm = load_vec("output_norm.weight", dim)

        def compute_head_logits(xn_1d: np.ndarray) -> np.ndarray:
            logits = np.empty(vocab, dtype=np.float32)
            chunk_rows = 4096
            f.seek(t_head.offset)
            for r0 in range(0, vocab, chunk_rows):
                rc = min(chunk_rows, vocab - r0)
                raw = f.read(rc * head_row_bytes)
                w_chunk = dequantize_numpy(raw, t_head.typ, rc * dim).reshape(rc, dim)
                logits[r0 : r0 + rc] = w_chunk @ xn_1d
            return logits

        def forward_chunk(toks: list[int], start_pos: int) -> np.ndarray:
            n_t = len(toks)
            positions = np.arange(start_pos, start_pos + n_t, dtype=np.float64)
            x = load_emb_rows(toks)
            for l in range(layers):
                p = f"blk.{l}."
                xb = rms_batch(x, load_vec(p + "attn_norm.weight", dim))
                q = xb @ load_mat(p + "attn_q.weight", dim, dim).T
                if p + "attn_q.bias" in by_name:
                    q = q + load_vec(p + "attn_q.bias", dim)
                k = xb @ load_mat(p + "attn_k.weight", kv_dim, dim).T
                if p + "attn_k.bias" in by_name:
                    k = k + load_vec(p + "attn_k.bias", kv_dim)
                v = xb @ load_mat(p + "attn_v.weight", kv_dim, dim).T
                if p + "attn_v.bias" in by_name:
                    v = v + load_vec(p + "attn_v.bias", kv_dim)

                q = rope_batch(q, heads, positions)
                k = rope_batch(k, kv_heads, positions)
                k_cache[l, start_pos : start_pos + n_t] = k
                v_cache[l, start_pos : start_pos + n_t] = v

                att_out = np.zeros((n_t, dim), dtype=np.float32)
                for m_idx in range(n_t):
                    cur_pos = start_pos + m_idx
                    for h_idx in range(heads):
                        qh = q[m_idx, h_idx * head_dim : (h_idx + 1) * head_dim]
                        kvh = h_idx // kv_mul
                        kh = k_cache[l, : cur_pos + 1, kvh * head_dim : (kvh + 1) * head_dim]
                        vh = v_cache[l, : cur_pos + 1, kvh * head_dim : (kvh + 1) * head_dim]
                        scores = (kh @ qh) * scale
                        scores = np.exp(scores - np.max(scores))
                        weights = scores / np.sum(scores)
                        att_out[m_idx, h_idx * head_dim : (h_idx + 1) * head_dim] = weights @ vh

                x = x + (att_out @ load_mat(p + "attn_output.weight", dim, dim).T)
                z = rms_batch(x, load_vec(p + "ffn_norm.weight", dim))
                gate = z @ load_mat(p + "ffn_gate.weight", inner, dim).T
                up = z @ load_mat(p + "ffn_up.weight", inner, dim).T
                silu = (gate / (1.0 + np.exp(np.clip(-gate, -87.3, 88.3)))).astype(np.float32) * up
                x = x + (silu @ load_mat(p + "ffn_down.weight", dim, inner).T)

            xn_last = rms_batch(x[-1:], out_norm)[0]
            return compute_head_logits(xn_last)

        last_logits = forward_chunk(token_ids, 0)
        generated: list[int] = []
        cur_pos = len(token_ids)
        eos_id = cfg["eos_token_id"]
        cur_logits = last_logits
        for _ in range(max_new_tokens):
            next_id = int(np.argmax(cur_logits))
            generated.append(next_id)
            if stop_on_eos and next_id == eos_id:
                break
            if len(generated) < max_new_tokens:
                cur_logits = forward_chunk([next_id], cur_pos)
                cur_pos += 1
        return last_logits, generated


def parse_token_list(spec: str) -> list[int]:
    parts = [p.strip() for p in spec.replace("[", "").replace("]", "").split(",") if p.strip()]
    if not parts:
        raise ValueError("Podaj co najmniej jeden identyfikator tokenu w --tokens.")
    out: list[int] = []
    for p in parts:
        if not p.lstrip("-").isascii() or not p.lstrip("-").isdecimal():
            raise ValueError(f"Nieprawidłowy identyfikator tokenu {p!r}; oczekiwano liczb całkowitych.")
        out.append(int(p))
    return out


def run_gguf_cli(
    program_path: Path,
    *,
    tokens_spec: str | None = None,
    prompt: str | None = None,
    max_tokens: int = 16,
) -> dict:
    """Verify and execute a bound aim.gguf program from the CLI."""
    if (tokens_spec is None) == (prompt is None):
        raise ValueError("Podaj dokładnie jedną z opcji: --tokens albo --prompt.")
    if max_tokens < 0 or max_tokens > 4096:
        raise ValueError("Opcja --max-tokens wymaga liczby z zakresu 0…4096.")
    gguf_path, cfg, tensors, meta = load_bound_gguf(program_path, include_tokenizer=True)
    input_ids = parse_token_list(tokens_spec) if tokens_spec is not None else encode_gguf_prompt(meta, prompt)
    first_logits, gen_ids = run_gguf_forward(
        gguf_path,
        cfg,
        tensors,
        input_ids,
        max_new_tokens=max_tokens,
    )
    top_id = int(np.argmax(first_logits))
    return dict(
        action="run",
        program=str(program_path),
        architecture=cfg["architecture"],
        input_tokens=input_ids,
        next_token=top_id,
        generated_tokens=gen_ids,
        text=decode_gguf_tokens(meta, gen_ids, eos_token_id=cfg["eos_token_id"]),
    )
