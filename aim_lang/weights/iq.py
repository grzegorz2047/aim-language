"""Bind a pinned Qwen2.5-32B IQ1_M GGUF to an experimental AIM native graph.

Usage: python aim.py gguf bind-iq q32.gguf [--verify]
The original GGUF remains the only weight store. The .aim file specifies
the causal decoder using aim.iq v1, not portable ONNX Runtime operators.
Its companion .aimdata holds type annotations and original byte ranges.
The .plan is lowered from the re-read AIM graph for the native GGML backend.
"""
from __future__ import annotations

from errno import ENOENT
from hashlib import sha256
from math import prod
import os
from pathlib import Path
import re
import stat
import struct

from onnx import TensorProto as T, helper as h

from .gguf import Tensor, _Index, read_index
from aim_lang.net.convert import read_limited
from aim_lang.net.external import _location
from aim_lang.net.multi import _Multi, _check_graph, _format


# mradermacher/Qwen2.5-32B-Instruct-i1-GGUF revision
# 2a7fc3f329cfb5b8f97a1e528acd78fe7bba2b6d, Qwen2.5-32B-Instruct.i1-IQ1_M.gguf.
FILE_SIZE = 7932161440
FILE_SHA256 = "f844733912ba8e3f70f5ad3e95e913f6e65c4803c66578a4adab487ec8e7e334"
MANIFEST_SHA256 = "651c1bd282810badcf1a5ba892cd0b82acc9f70e47aaf1289a3c1ecf2f017b0b"
VOCAB = 152064
# GGML type -> parameters in a row block, encoded bytes including scales.
# F32, Q2_K, Q4_K, Q5_K, IQ2_XXS, IQ1_M respectively.
_BLOCKS = {0: (1, 4), 10: (256, 84), 12: (256, 144), 13: (256, 176),
           16: (256, 66), 29: (256, 56)}
_META = {
    "general.architecture": (8, "qwen2"),
    "general.quantization_version": (4, 2),
    "general.file_type": (4, 31),
    "qwen2.block_count": (4, 64),
    "qwen2.context_length": (4, 32768),
    "qwen2.embedding_length": (4, 5120),
    "qwen2.feed_forward_length": (4, 27648),
    "qwen2.attention.head_count": (4, 40),
    "qwen2.attention.head_count_kv": (4, 8),
    "qwen2.rope.freq_base": (6, 1_000_000.0),
    "qwen2.attention.layer_norm_rms_epsilon": (6, 1e-6),
    "tokenizer.ggml.tokens": (9, (8, VOCAB)),
}


def _metadata(f):
    """read_index has already checked all keys, array budgets and bounds."""
    r = _Index(f, FILE_SIZE)
    _, _, _, count = struct.unpack("<4sIQQ", r.read(24))
    seen = set()
    for _ in range(count):
        name, typ = r.name(65535, "ascii"), r.number(4)
        if name not in _META:
            if name.startswith("qwen2."):
                raise ValueError(f"Nieznane metadane architektury: {name}.")
            r.metadata(typ)
            continue
        required, value = _META[name]
        if typ != required or name in seen:
            raise ValueError(f"Inny typ metadanych lub powtórzony klucz: {name}.")
        seen.add(name)
        if typ == 9:
            actual = struct.unpack("<IQ", r.read(12))
            if actual != value:
                raise ValueError(f"Inny słownik tokenizatora: {actual}.")
            r.metadata(*actual)
        elif typ == 8:
            actual = r.name(64, "ascii")
        elif typ == 6:
            actual, value = r.read(4), struct.pack("<f", value)
        else:
            actual = r.number(4)
        if actual != value:
            raise ValueError(f"Inna wartość metadanych {name}.")
    if seen != _META.keys():
        raise ValueError(f"Brakuje metadanych: {', '.join(sorted(_META.keys() - seen))}.")


def _layout():
    yield "output.weight", 13, (5120, VOCAB)
    yield "output_norm.weight", 0, (5120,)
    yield "token_embd.weight", 10, (5120, VOCAB)
    for i in range(64):
        p = f"blk.{i}."
        yield p + "attn_k.bias", 0, (1024,)
        yield p + "attn_k.weight", 29, (5120, 1024)
        yield p + "attn_norm.weight", 0, (5120,)
        yield p + "attn_output.weight", 16, (5120, 5120)
        yield p + "attn_q.bias", 0, (5120,)
        yield p + "attn_q.weight", 29, (5120, 5120)
        yield p + "attn_v.bias", 0, (1024,)
        yield p + "attn_v.weight", 12, (5120, 1024)
        yield p + "ffn_down.weight", 10 if i < 8 else 29, (27648, 5120)
        yield p + "ffn_gate.weight", 29, (5120, 27648)
        yield p + "ffn_norm.weight", 0, (5120,)
        yield p + "ffn_up.weight", 29, (5120, 27648)


def _check_layout(tensors):
    expected = list(_layout())
    if len(tensors) != len(expected):
        raise ValueError("Inna liczba tensorów niż w Qwen2.5 32B IQ1_M.")
    # All tensors of this specific artifact are multiples of its 32-byte
    # alignment. Unrecognized spans reported by read_index cannot hide gaps.
    offset = 5979552
    for t, spec in zip(tensors, expected):
        if (t.name, t.typ, t.shape) != spec:
            raise ValueError(f"Oczekiwano tensora {spec}, jest {(t.name, t.typ, t.shape)}.")
        block, size = _BLOCKS[t.typ]
        if (t.shape[0] % block or t.offset != offset
                or t.size != prod(t.shape) // block * size):
            raise ValueError(f"Niezgodne położenie lub rozmiar wag {t.name}.")
        offset += t.size
    if offset != FILE_SIZE:
        raise ValueError("Dane GGUF kończą się w innym miejscu.")


def _hashes(f, tensors, size):
    """Single sequential pass, one bounded transfer buffer, two hash contexts."""
    f.seek(0)
    buf = memoryview(bytearray(4 << 20))
    whole = sha256()
    pins = {}

    def copy_bytes(length, digest=None):
        if length < 0:
            raise ValueError("Zakresy wag GGUF nachodzą na siebie.")
        while length:
            n = f.readinto(buf[:min(length, len(buf))])
            if not n:
                raise ValueError("Plik GGUF kończy się za wcześnie.")
            whole.update(buf[:n])
            if digest is not None:
                digest.update(buf[:n])
            length -= n

    for t in tensors:
        copy_bytes(t.offset - f.tell())
        digest = sha256()
        copy_bytes(t.size, digest)
        pins[t.name] = digest.hexdigest()
    copy_bytes(size - f.tell())
    if f.read(1):
        raise ValueError("Dodatkowe bajty na końcu GGUF.")
    return whole.hexdigest(), pins


def _graph(filename, tensors):
    weights = []
    for t in tensors:
        # Keep the GGML type and logical shape alongside the packed bytes.
        ne1 = t.shape[1] if len(t.shape) == 2 else 1
        w = T(name=t.name, data_type=T.UINT8, dims=[t.size], data_location=T.EXTERNAL,
              doc_string=f"GGML {t.typ} {t.shape[0]} {ne1}")
        for key, value in (("location", filename), ("offset", t.offset), ("length", t.size)):
            w.external_data.add(key=key, value=str(value))
        weights.append(w)
    port = h.make_tensor_value_info
    nodes = [h.make_node("Embedding", ["ids", "token_embd.weight"], ["h0"], domain="aim.iq")]
    for i in range(64):
        roles = [t.name for t in tensors[3 + i * 12:3 + (i + 1) * 12]]
        nodes.append(h.make_node("QwenBlock", [f"h{i}", *roles], [f"h{i+1}"], domain="aim.iq"))
    nodes.append(h.make_node("Head", ["h64", "output_norm.weight", "output.weight"],
                             ["logits"], domain="aim.iq"))
    graph = h.make_graph(nodes, "Qwen2IQ1", [port("ids", T.INT32, ["tokens"])],
                         [port("logits", T.FLOAT, [VOCAB])], initializer=weights,
                         value_info=[port(f"h{i}", T.FLOAT, ["tokens", 5120]) for i in range(65)])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17), h.make_opsetid("aim.iq", 1)],
                         ir_version=8)
    h.set_model_props(model, {"gguf.sha256": FILE_SHA256, "gguf.size": str(FILE_SIZE),
                              "gguf.architecture": "qwen2", "gguf.rope_base": "1000000",
                              "gguf.rms_norm_eps": "1e-6", "gguf.heads": "40", "gguf.kv_heads": "8"})
    return model


def check_binding(model, ranges, pins=None):
    """Validate the entire native ABI without opening any external file."""
    location = ranges.get("output.weight")
    if location is None or len(ranges) != 771:
        raise ValueError("Brakujące lub dodatkowe wagi aim.iq.")
    name = location.location
    _check_filename(name)
    tensors = []
    for key, typ, shape in _layout():
        part = ranges.get(key)
        if part is None:
            raise ValueError(f"Brak wag {key}.")
        tensors.append(Tensor(key, typ, shape, part.offset, part.length))
    _check_layout(tensors)
    # Exact equality also checks the symbolic dimensions, operator order,
    # metadata, external locations, GGML types, shapes and byte lengths.
    if _graph(name, tensors) != model:
        raise ValueError("Niezgodny graf aim.iq dla Qwen2.5 32B.")
    if pins is not None:
        # Match the independent six-column inventory, including tensor hashes.
        index = sha256()
        for t in sorted(tensors, key=lambda x: x.name):
            dims = ",".join(map(str, t.shape))
            line = f"{t.name}\t{t.typ}\t{dims}\t{t.offset}\t{t.size}\t{pins.get(t.name)}\n"
            index.update(line.encode("ascii"))
        if len(pins) != len(tensors) or index.hexdigest() != MANIFEST_SHA256:
            raise ValueError("Niezgodne skróty wag aim.iq.")
    return name, tensors


def checked_pins(path, model, ranges):
    """Hash the pinned GGUF including the tokenizer and all non-tensor bytes."""
    name, tensors = check_binding(model, ranges)
    _, pins, _ = _verify_file(path.parent / name, tensors)
    return pins


def _lower(source, model, pins):
    """Read the actual AIM files and lower only the exact, pinned decoder."""
    asset = source.with_suffix(".aimdata")

    def get_asset(name):
        if name != asset.name or asset.is_symlink():
            raise ValueError("Program wskazuje inny plik .aimdata.")
        return read_limited(asset)

    if source.is_symlink():
        raise ValueError("Plik .aim nie może być dowiązaniem.")
    parsed, ranges, declared = _Multi(read_limited(source).decode("utf-8")).parse(get_asset, source)
    if parsed != model or declared != pins:
        raise ValueError("Graf lub skróty wag w pliku .aim nie zgadzają się ze sprawdzonym GGUF.")
    _check_graph(parsed, ranges)
    # This profile fixes the operator order and causal KV state. The native
    # executor needs the operand bindings, sorted in file order for streaming.
    by_name = {w.name: w for w in parsed.graph.initializer}
    args = [key for node in parsed.graph.node for key in node.input[1:]]
    if len(args) != len(ranges) or set(args) != set(ranges):
        raise ValueError("Każde wagi muszą być użyte dokładnie raz.")
    filename = ranges[args[0]].location
    lines = [f"AIMIQ1 {filename} {FILE_SIZE} {FILE_SHA256} {VOCAB}"]
    for key in sorted(args, key=lambda x: ranges[x].offset):
        part = ranges[key]
        _, typ, ne0, ne1 = by_name[key].doc_string.split()
        lines.append(f"{key} {typ} {ne0} {ne1} {part.offset} {part.length} {declared[key]}")
    return ("\n".join(lines) + "\n").encode("ascii")


def _snapshot(info):
    if not stat.S_ISREG(info.st_mode) or info.st_size != FILE_SIZE:
        raise ValueError(f"Podaj cały plik Qwen2.5 32B IQ1_M ({FILE_SIZE} B). Ten ma {info.st_size} B.")
    # On Windows lstat and fstat may report different ctimes for the same
    # unchanged file. Keep the inode-change clock where POSIX defines it.
    change = None if os.name == "nt" else info.st_ctime_ns
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, change


def _check_filename(name):
    _location(name)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.gguf", name) or ".." in name:
        raise ValueError("Nazwa pliku musi zaczynać się literą lub cyfrą, kończyć na .gguf "
                         "i mieć tylko litery ASCII, cyfry, _, - i pojedyncze kropki.")


def _verify_file(path, expected=None):
    if path.is_symlink():
        raise ValueError("Podaj oryginalny plik GGUF, nie dowiązanie.")
    snap = _snapshot(path.lstat())
    with path.open("rb") as f:
        if _snapshot(os.fstat(f.fileno())) != snap:
            raise ValueError("Plik GGUF zmienił się podczas otwierania.")
        tensors = read_index(f)
        _metadata(f)
        _check_layout(tensors)
        if expected is not None and tensors != expected:
            raise ValueError("Spis wag GGUF nie zgadza się z programem .aim.")
        full, pins = _hashes(f, tensors, FILE_SIZE)
        if full != FILE_SHA256 or _snapshot(os.fstat(f.fileno())) != snap:
            raise ValueError("To inny plik GGUF niż obsługiwany Qwen2.5 32B IQ1_M albo plik zmienił się podczas odczytu.")
    if _snapshot(path.lstat()) != snap:
        raise ValueError("Plik GGUF zmienił się podczas sprawdzania.")
    return tensors, pins, snap


def convert(path, *, verify=False):
    """Create new adjacent files, or verify an existing trio without rewriting."""
    path = Path(path)
    _check_filename(path.name)
    source, asset, plan = [path.with_suffix(suffix) for suffix in (".aim", ".aimdata", ".plan")]
    outputs = (source, asset, plan)
    for candidate in outputs:
        _location(candidate.name)  # Reject Windows device aliases and overlong sidecars first.
    if not path.exists() and not path.is_symlink():
        raise FileNotFoundError(ENOENT, os.strerror(ENOENT), str(path))
    for target in outputs:
        if target.is_symlink():
            raise ValueError(f"„{target}” jest dowiązaniem. Potrzebny jest zwykły plik.")
        if verify and not target.is_file():
            raise ValueError(f"Brak pliku „{target}”. Najpierw uruchom bind-iq bez --verify.")
        if not verify and target.exists():
            raise ValueError(f"Plik „{target}” już istnieje. Sprawdź go przez bind-iq --verify "
                             "albo przenieś przed ponownym zapisem.")
    tensors, pins, snap = _verify_file(path)
    model = _graph(path.name, tensors)
    text, raw = _format(model, asset.name, pins)
    created = []

    def store_or_verify(target, data):
        if verify:
            if read_limited(target) != data:
                raise ValueError(f"Plik „{target}” różni się od wyniku dla tego GGUF.")
        else:
            with target.open("xb") as file:
                created.append((target, os.fstat(file.fileno())))
                if file.write(data) != len(data):
                    raise OSError(f"Nie zapisano całego pliku „{target}”.")

    try:
        store_or_verify(asset, raw)
        store_or_verify(source, text.encode("utf-8"))
        lowered = _lower(source, model, pins)
        if _snapshot(path.lstat()) != snap:
            raise ValueError("Plik GGUF zmienił się podczas konwersji.")
        store_or_verify(plan, lowered)
    except BaseException as failure:
        for target, owner in reversed(created):
            try:
                current = target.lstat()
                if owner.st_ino and stat.S_ISREG(current.st_mode) and os.path.samestat(owner, current):
                    target.unlink(missing_ok=True)
            except FileNotFoundError:
                continue
            except OSError as cleanup:
                # Windows may lock one sidecar. Retain the original exception
                # and still try to remove the other files created by this call.
                if hasattr(failure, "add_note"):
                    failure.add_note(f"Nie usunięto pliku {target.name}: {cleanup}")
        raise
    return dict(gguf_sha256=FILE_SHA256, gguf_bytes=FILE_SIZE, weight_bytes=sum(t.size for t in tensors),
                tensors=len(pins), native_nodes=len(model.graph.node), copied_weight_bytes=0,
                verified_existing=verify, plan_sha256=sha256(lowered).hexdigest(),
                sidecar_bytes=sum(p.stat().st_size for p in outputs))
