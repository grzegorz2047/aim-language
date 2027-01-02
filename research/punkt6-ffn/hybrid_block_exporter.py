"""Hardened standalone Hybrid Transformer Block (GQA Attention + SwiGLU FFN) AIM/ONNX compiler.

Self-contained compiler and serialized byte auditor using read-only `aim_lang.net.multi.read_multi`
to compile single-layer and multi-layer Attention + FFN hybrid blocks into deterministic:
  - `.safetensors` (`F32` and IEEE-754 RNE `BF16`, sorted JSON header, 8-byte aligned)
  - `.aimdata` (ONNX initializer container in `F32` or native `BF16`)
  - `.multi.aim` (strict LF UTF-8 AIM source with verified SHA-256 weight pin)
  - `.onnx` (compiled via `aim_lang.net.multi.read_multi` and executable in `onnxruntime` CPU)

Supported composable surgical operators:
  1. `active_pos0_bias` (`const_heads`): drops `W_Q^{(h)}` and `W_O^{(h)}`, folding static bias
     vectors into a single per-layer `b_attn_const`.
  2. `sparse_prev_selector` (`prev_heads`): drops `W_Q^{(h)}` and gathers `V_g[max(pos - 1, 0)]`.
  3. `differential_gqa` (`diff_pairs`): replaces an intra-group pair `(h1, h2)` with one shared
     `O_diff` applied to `(a_1 - lam * a_2) @ V_g` (+ optional static `c_pair` bias).
  4. SwiGLU FFN split (`MLP_{S^c} + f_S`): supports `pos0_beacon_branch` (constant or affine),
     `piecewise_rank2`, and `constant` rules.

Hardening guarantees:
  - Strict validation of identifiers, shapes, head/neuron index bounds, and disjointness.
  - Post-cast finiteness enforcement for `F32` (`NaN`, `Inf`, `1e39`) and `BF16` RNE overflow.
  - `overwrite=False` default protection and temp-dir compilation staging (zero orphan files on error).
  - Pure synthetic test fixtures; zero real LLM weights, zero downloads.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper
import onnxruntime as ort


HYBRID_BLOCK_FORMAT = "aim-hybrid-block-export 2.0"
VALID_STORAGE_DTYPES = ("F32", "BF16")
_SAFETENSORS_ITEMSIZE: dict[str, int] = {
    "F32": 4,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "U16": 2,
    "U8": 1,
}
_RESERVED_IDENTS = frozenset({
    "opset", "ir", "weights", "weight", "sha256", "graph", "from", "net", "let", "return", "multi",
})


# ---------------------------------------------------------------------------
# Read-only `aim_lang.net.multi.read_multi` locator (zero private paths)
# ---------------------------------------------------------------------------

def _has_aim_multi(root: Path) -> bool:
    return (root / "aim_lang" / "net" / "multi.py").is_file()


def _has_punkt6_repo(root: Path) -> bool:
    return (
        _has_aim_multi(root)
        and (root / "research" / "punkt6-ffn" / "ffn_controls.py").is_file()
    )


def _locate_aim_repo_root() -> Path:
    env_root = os.environ.get("AIM_REPO_ROOT")
    if env_root:
        p = Path(env_root).resolve()
        if _has_aim_multi(p):
            return p

    roots_to_probe: list[Path] = []
    for base in (Path(__file__).resolve().parent, Path.cwd().resolve(), Path(sys.executable).resolve().parent):
        cur = base
        for _ in range(6):
            if cur not in roots_to_probe:
                roots_to_probe.append(cur)
            if cur.parent == cur:
                break
            cur = cur.parent

    # First pass: prefer repository root containing both aim_lang and research/punkt6-ffn
    for predicate in (_has_punkt6_repo, _has_aim_multi):
        for base in roots_to_probe:
            if predicate(base):
                return base
            try:
                children = sorted(c for c in base.iterdir() if c.is_dir())
            except OSError:
                continue
            for child in children:
                if predicate(child):
                    return child

    raise FileNotFoundError(
        "Unable to locate aim_lang.net.multi; set AIM_REPO_ROOT to the repository root."
    )


_AIM_REPO_ROOT = _locate_aim_repo_root()
if str(_AIM_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_AIM_REPO_ROOT))

from aim_lang.net.multi import read_multi  # noqa: E402


# ---------------------------------------------------------------------------
# Strict validation, numeric helpers & IEEE-754 RNE BF16 conversion
# ---------------------------------------------------------------------------

def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_ascii_ident(name: Any, label: str = "name") -> str:
    if (
        not isinstance(name, str)
        or name in _RESERVED_IDENTS
        or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None
    ):
        raise ValueError(f"Invalid ASCII AIM identifier for {label}: {name!r}.")
    return name


def _fmt_float(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Expected finite float, got bool {value!r}.")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"Expected finite float, got {value!r}.")
    with np.errstate(over="ignore", invalid="ignore"):
        v32 = np.float32(v)
    if not math.isfinite(float(v32)):
        raise ValueError(f"Float32 overflow for scalar value {value!r}.")
    if v == 0.0:
        return "-0.0" if math.copysign(1.0, v) < 0 else "0.0"
    return repr(v)


def _aim_type(dtype_str: str, shape: Sequence[int]) -> str:
    if not shape:
        return f"[{dtype_str}]"
    return f"[{dtype_str}; {', '.join(str(int(s)) for s in shape)}]"


def f32_to_bf16_bits(arr: np.ndarray) -> np.ndarray:
    """Convert float32 array to BF16 uint16 words via IEEE-754 round-to-nearest-even."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = ((u32 & np.uint32(0x7F800000)) == np.uint32(0x7F800000)) & (
        (u32 & np.uint32(0x007FFFFF)) != np.uint32(0)
    )
    rounding_bias = np.uint32(0x00007FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    nan_word = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_word, rounded)


def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    """Decode BF16 uint16 words to exact float32 values."""
    u16 = np.ascontiguousarray(bits, dtype=np.uint16)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def quantize_weight_for_ref(arr: np.ndarray, storage_dtype: str) -> np.ndarray:
    """Round float array to the exact float32 value realized after `storage_dtype` storage."""
    dt = _validate_storage_dtype(storage_dtype)
    a32 = _require_finite_float_array(arr, "ref_weight", dt)
    if dt == "BF16":
        return bf16_bits_to_f32(f32_to_bf16_bits(a32))
    return a32


def _validate_storage_dtype(storage_dtype: str) -> str:
    if not isinstance(storage_dtype, str):
        raise ValueError(f"storage_dtype must be a string, got {type(storage_dtype).__name__}.")
    dt = storage_dtype.upper()
    if dt not in VALID_STORAGE_DTYPES:
        raise ValueError(f"storage_dtype must be one of {VALID_STORAGE_DTYPES}, got {storage_dtype!r}.")
    return dt


def _require_finite_float_array(arr: Any, label: str, storage_dtype: str = "F32") -> np.ndarray:
    """Reject NaN/Inf, FP32 overflow (e.g. 1e39), and BF16 RNE overflow; return contiguous float32."""
    dt = _validate_storage_dtype(storage_dtype)
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or not (
        np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)
    ):
        raise ValueError(f"{label} must be a numeric array, got dtype {raw.dtype}.")
    a64 = np.asarray(raw, dtype=np.float64)
    if not bool(np.all(np.isfinite(a64))):
        raise ValueError(f"Non-finite values in {label}.")
    with np.errstate(over="ignore", invalid="ignore"):
        a32 = np.ascontiguousarray(a64, dtype=np.float32)
    if not bool(np.all(np.isfinite(a32))):
        raise ValueError(f"Post-cast float32 overflow/non-finite values in {label}.")
    if dt == "BF16":
        dec = bf16_bits_to_f32(f32_to_bf16_bits(a32))
        if not bool(np.all(np.isfinite(dec))):
            raise ValueError(f"Post-cast BF16 overflow/non-finite values in {label}.")
    return a32


def _as_strict_int(value: Any, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} must be a strict integer, got {value!r}.")
    return int(value)


def _validate_head_index(h: Any, n_heads: int, label: str) -> int:
    hi = _as_strict_int(h, label)
    if hi < 0 or hi >= n_heads:
        raise ValueError(f"{label} index {hi} out of range [0, {n_heads - 1}].")
    return hi


def _validate_group_indices(group_s: Sequence[int] | np.ndarray, H: int) -> np.ndarray:
    """Strictly validate 1D unique in-range neuron indices in [0, H) (non-empty, < H)."""
    if isinstance(group_s, (str, bytes)):
        raise ValueError("ffn_group_s must be a sequence of integers.")
    if isinstance(group_s, np.ndarray):
        if group_s.ndim != 1:
            raise ValueError("ffn_group_s must be 1D.")
        if group_s.dtype == np.bool_ or (group_s.dtype != object and not np.issubdtype(group_s.dtype, np.integer)):
            raise ValueError(f"ffn_group_s must contain strict integers, got dtype {group_s.dtype}.")
        raw_items = group_s.tolist()
    else:
        raw_items = list(group_s)

    vals = [_as_strict_int(v, "ffn_group_s element") for v in raw_items]
    if not vals:
        raise ValueError("ffn_group_s must be non-empty when ffn_rule is specified.")
    if any(v < 0 or v >= H for v in vals):
        raise ValueError(f"ffn_group_s indices out of range [0, {H - 1}].")
    if len(set(vals)) != len(vals):
        raise ValueError("ffn_group_s must not contain duplicate indices.")
    if len(vals) >= H:
        raise ValueError(f"ffn_group_s size {len(vals)} must be strictly less than H={H}.")
    return np.asarray(sorted(vals), dtype=np.int64)


# ---------------------------------------------------------------------------
# Deterministic pure-Python `.safetensors` writer & strict reader
# ---------------------------------------------------------------------------

def _encode_st_bytes(dtype: str, arr: np.ndarray) -> tuple[bytes, tuple[int, ...]]:
    if dtype not in _SAFETENSORS_ITEMSIZE:
        raise ValueError(f"Unsupported safetensors dtype {dtype!r}.")
    if dtype == "BF16":
        a32 = _require_finite_float_array(arr, "safetensors_bf16", "BF16")
        enc = np.ascontiguousarray(f32_to_bf16_bits(a32), dtype="<u2")
    elif dtype == "F32":
        a32 = _require_finite_float_array(arr, "safetensors_f32", "F32")
        enc = np.ascontiguousarray(a32, dtype="<f4")
    elif dtype == "I64":
        enc = np.ascontiguousarray(arr, dtype="<i8")
    elif dtype == "I32":
        enc = np.ascontiguousarray(arr, dtype="<i4")
    elif dtype == "U16":
        enc = np.ascontiguousarray(arr, dtype="<u2")
    else:
        enc = np.ascontiguousarray(arr, dtype="<u1")
    return enc.tobytes(order="C"), tuple(int(s) for s in enc.shape)


def _decode_st_bytes(dtype: str, raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    np_dt = {
        "F32": "<f4",
        "BF16": "<u2",
        "I64": "<i8",
        "I32": "<i4",
        "U16": "<u2",
        "U8": "<u1",
    }[dtype]
    return np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()


def serialize_safetensors(
    tensors: Mapping[str, np.ndarray],
    *,
    storage_dtype: str = "F32",
    metadata: Mapping[str, str] | None = None,
) -> tuple[bytes, str, dict[str, Any]]:
    """Serialize float tensors in `F32` or RNE `BF16` (and integer tensors in `I64`).

    Uses sorted JSON header keys and 8-byte header alignment for bit-exact determinism.
    """
    dt_float = _validate_storage_dtype(storage_dtype)
    if not tensors:
        raise ValueError("Cannot serialize empty safetensors archive.")

    header: dict[str, Any] = {}
    if metadata is not None:
        clean_meta: dict[str, str] = {}
        for k in sorted(metadata.keys()):
            v = metadata[k]
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError("safetensors metadata must map str -> str.")
            clean_meta[k] = v
        header["__metadata__"] = clean_meta

    payload_parts: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        if not isinstance(name, str) or not name or name == "__metadata__":
            raise ValueError(f"Invalid safetensors tensor name: {name!r}.")
        arr = np.asarray(tensors[name])
        if arr.dtype == np.int64:
            dt = "I64"
        elif arr.dtype == np.int32:
            dt = "I32"
        else:
            dt = dt_float
        raw, shape = _encode_st_bytes(dt, arr)
        end = offset + len(raw)
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [offset, end]}
        payload_parts.append(raw)
        offset = end

    header_bytes = json.dumps(
        header, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    blob = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(payload_parts)
    return blob, _sha256(blob), header


def read_safetensors(
    source: bytes | bytearray | str | Path,
) -> tuple[dict[str, Any], dict[str, tuple[str, np.ndarray]]]:
    """Read and strictly validate a `.safetensors` archive."""
    data = Path(source).read_bytes() if isinstance(source, (str, Path)) else bytes(source)
    if len(data) < 8:
        raise ValueError("Truncated safetensors archive (< 8 bytes).")
    header_len = struct.unpack_from("<Q", data, 0)[0]
    if 8 + header_len > len(data):
        raise ValueError("Truncated safetensors archive (header exceeds buffer).")
    try:
        header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed safetensors JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be a JSON object.")

    payload = data[8 + header_len :]
    spans: list[tuple[int, int, str]] = []
    tensors: dict[str, tuple[str, np.ndarray]] = {}
    for name, entry in header.items():
        if name == "__metadata__":
            if not isinstance(entry, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in entry.items()
            ):
                raise ValueError("Malformed __metadata__ entry.")
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"Malformed tensor entry {name!r}.")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if dtype not in _SAFETENSORS_ITEMSIZE:
            raise ValueError(f"Unsupported dtype {dtype!r} for {name!r}.")
        if not isinstance(shape, list) or any(
            isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in shape
        ):
            raise ValueError(f"Invalid shape {shape!r} for {name!r}.")
        if not isinstance(offsets, list) or len(offsets) != 2 or any(
            isinstance(o, bool) or not isinstance(o, int) or o < 0 for o in offsets
        ):
            raise ValueError(f"Invalid data_offsets {offsets!r} for {name!r}.")
        start, end = offsets
        expected_nbytes = int(math.prod(shape)) * _SAFETENSORS_ITEMSIZE[dtype]
        if end < start or end > len(payload) or (end - start) != expected_nbytes:
            raise ValueError(f"Offset/size mismatch for tensor {name!r}.")
        spans.append((start, end, name))
        tensors[name] = (dtype, _decode_st_bytes(dtype, payload[start:end], tuple(shape)))

    spans.sort()
    cursor = 0
    for start, end, name in spans:
        if start != cursor:
            raise ValueError(f"Non-contiguous safetensors span at {name!r}: expected {cursor}, got {start}.")
        cursor = end
    if cursor != len(payload):
        raise ValueError(f"Trailing bytes in safetensors payload ({len(payload) - cursor} B).")
    return header, tensors


# ---------------------------------------------------------------------------
# ONNX `.aimdata` initializer builders (`F32`, `BF16`, `I64`)
# ---------------------------------------------------------------------------

def _make_init(name: str, arr: np.ndarray, *, storage_dtype: str = "F32", is_int64: bool = False) -> onnx.TensorProto:
    if is_int64:
        return numpy_helper.from_array(np.ascontiguousarray(arr, dtype=np.int64), name=name)
    dt = _validate_storage_dtype(storage_dtype)
    a32 = _require_finite_float_array(arr, name, dt)
    if dt == "F32":
        return numpy_helper.from_array(a32, name=name)
    bf16_u16 = np.ascontiguousarray(f32_to_bf16_bits(a32), dtype="<u2")
    return helper.make_tensor(
        name=name,
        data_type=T.BFLOAT16,
        dims=[int(s) for s in a32.shape],
        vals=bf16_u16.tobytes(order="C"),
        raw=True,
    )


def _build_aimdata(
    name: str,
    initializers: Sequence[onnx.TensorProto],
    *,
    opset: int = 17,
    ir_version: int = 8,
) -> tuple[bytes, str]:
    graph = helper.make_graph([], name, [], [], list(initializers))
    model = helper.make_model(
        graph,
        ir_version=ir_version,
        opset_imports=[helper.make_opsetid("", opset)],
    )
    raw = model.SerializeToString()
    return raw, _sha256(raw)


# ---------------------------------------------------------------------------
# Self-contained NumPy FP32 / BF16-weight references
# ---------------------------------------------------------------------------

def _rms_norm_np(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    w32 = np.asarray(w, dtype=np.float32)
    ms = np.mean(x32 * x32, axis=-1, keepdims=True)
    return (x32 / np.sqrt(ms + np.float32(eps))) * w32


def _softmax_np(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float32)
    m = np.max(s, axis=-1, keepdims=True)
    if not np.all(np.isfinite(m)):
        raise ValueError("Softmax row has no finite allowed logits (all -inf or non-finite).")
    with np.errstate(over="ignore", invalid="ignore"):
        e = np.where(np.isneginf(s), np.float32(0.0), np.exp(s - m)).astype(np.float32)
    den = np.sum(e, axis=-1, keepdims=True, dtype=np.float32)
    if not np.all(den > np.float32(0.0)):
        raise ValueError("Softmax denominator underflowed to zero.")
    return (e / den).astype(np.float32)


def _silu_np(z: np.ndarray) -> np.ndarray:
    z32 = np.asarray(z, dtype=np.float32)
    neg = np.clip(-z32, np.float32(-88.0), np.float32(88.0))
    sig = np.float32(1.0) / (np.float32(1.0) + np.exp(neg))
    return np.where(z32 < np.float32(-88.0), np.float32(0.0), z32 * sig).astype(np.float32)


def make_causal_mask(seq_len: int) -> np.ndarray:
    sl = _as_strict_int(seq_len, "seq_len")
    if sl < 1:
        raise ValueError("seq_len must be >= 1.")
    mask = np.zeros((sl, sl), dtype=np.float32)
    triu = np.triu(np.ones((sl, sl), dtype=bool), k=1)
    mask[triu] = np.float32(-np.inf)
    return mask


def _validate_causal_mask_rows(causal_mask: np.ndarray, seq_len: int) -> np.ndarray:
    cm = np.asarray(causal_mask, dtype=np.float32)
    if cm.shape != (seq_len, seq_len):
        raise ValueError(f"causal_mask shape {cm.shape} != expected ({seq_len}, {seq_len}).")
    if bool(np.isnan(cm).any()) or bool(np.isposinf(cm).any()):
        raise ValueError("causal_mask must not contain NaN or +inf.")
    triu = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    allowed = (~triu) & (cm >= np.float32(0.0))
    if not bool(np.all(np.any(allowed, axis=-1))):
        raise ValueError("causal_mask masks out every causal position (all -inf row); softmax is undefined.")
    return cm


def _apply_causal_mask_np(scores: np.ndarray, causal_mask: np.ndarray) -> np.ndarray:
    sl = scores.shape[0]
    cm = _validate_causal_mask_rows(causal_mask, sl)
    triu = np.triu(np.ones((sl, sl), dtype=bool), k=1)
    mask_bool = triu | (cm < np.float32(0.0))
    return np.where(mask_bool, np.float32(-np.inf), np.asarray(scores, dtype=np.float32))


def eval_ffn_rule(
    rule: Mapping[str, Any],
    x: np.ndarray,
    *,
    pos: np.ndarray | None = None,
    weight_dtype: str = "F32",
) -> np.ndarray:
    """Self-contained NumPy reference for FFN surgical rules matching ORT execution."""
    wd = _validate_storage_dtype(weight_dtype)
    xb = np.asarray(x, dtype=np.float32)
    n, d = xb.shape
    fam = str(rule["family"])

    if fam == "pos0_beacon_branch":
        if pos is None:
            raise ValueError("pos0_beacon_branch requires pos array.")
        pos_arr = np.asarray(pos, dtype=np.int64).reshape(n)
        c0 = quantize_weight_for_ref(np.asarray(rule["c_0"]).reshape(d), wd)
        crest = quantize_weight_for_ref(np.asarray(rule["c_rest"]).reshape(d), wd)
        is0 = pos_arr == 0
        out = np.broadcast_to(crest, (n, d)).copy()
        if np.any(is0):
            if "w_0" in rule and "v_0" in rule:
                w0 = quantize_weight_for_ref(np.asarray(rule["w_0"]).reshape(d), wd)
                v0 = quantize_weight_for_ref(np.asarray(rule["v_0"]).reshape(d), wd)
                out[is0] = (c0[None, :] + (xb[is0] @ w0)[:, None] * v0[None, :]).astype(np.float32)
            else:
                out[is0] = c0
        return out

    if fam == "piecewise_rank2":
        u = quantize_weight_for_ref(np.asarray(rule["u"]).reshape(d), wd)
        tau = np.float32(float(rule["tau"]))
        hi = (xb @ u) > tau
        c_lo = quantize_weight_for_ref(np.asarray(rule["c_lo"]).reshape(d), wd)
        v_lo = quantize_weight_for_ref(np.asarray(rule["v_lo"]), wd)
        u_lo = quantize_weight_for_ref(np.asarray(rule["u_lo"]), wd)
        c_hi = quantize_weight_for_ref(np.asarray(rule["c_hi"]).reshape(d), wd)
        v_hi = quantize_weight_for_ref(np.asarray(rule["v_hi"]), wd)
        u_hi = quantize_weight_for_ref(np.asarray(rule["u_hi"]), wd)
        out = np.empty((n, d), dtype=np.float32)
        if np.any(~hi):
            out[~hi] = (c_lo[None, :] + (xb[~hi] @ v_lo) @ u_lo).astype(np.float32)
        if np.any(hi):
            out[hi] = (c_hi[None, :] + (xb[hi] @ v_hi) @ u_hi).astype(np.float32)
        return out

    if fam == "constant":
        mu = quantize_weight_for_ref(np.asarray(rule["mu"]).reshape(d), wd)
        return np.broadcast_to(mu, (n, d)).copy()

    raise ValueError(f"Unsupported FFN rule family: {fam!r}.")


def _validate_layer_spec(
    weights: Mapping[str, np.ndarray],
    *,
    n_heads: int,
    n_kv: int,
    storage_dtype: str,
    const_heads: Mapping[int, np.ndarray] | None = None,
    prev_heads: Sequence[int] = (),
    diff_pairs: Sequence[Mapping[str, Any]] = (),
    ffn_group_s: Sequence[int] | None = None,
    ffn_rule: Mapping[str, Any] | None = None,
    label_prefix: str = "",
) -> dict[str, Any]:
    """Validate shapes, indices, disjointness, and post-cast finiteness for one block."""
    dt = _validate_storage_dtype(storage_dtype)
    required_w = ("rms1_w", "rms2_w", "w_q", "w_k", "w_v", "w_o", "w_gate", "w_up", "w_down")
    for k in required_w:
        if k not in weights:
            raise ValueError(f"Missing required weight {label_prefix}{k!r}.")

    w_q = _require_finite_float_array(weights["w_q"], f"{label_prefix}w_q", dt)
    w_k = _require_finite_float_array(weights["w_k"], f"{label_prefix}w_k", dt)
    w_v = _require_finite_float_array(weights["w_v"], f"{label_prefix}w_v", dt)
    w_o = _require_finite_float_array(weights["w_o"], f"{label_prefix}w_o", dt)
    w_gate = _require_finite_float_array(weights["w_gate"], f"{label_prefix}w_gate", dt)
    w_up = _require_finite_float_array(weights["w_up"], f"{label_prefix}w_up", dt)
    w_down = _require_finite_float_array(weights["w_down"], f"{label_prefix}w_down", dt)
    rms1_raw = _require_finite_float_array(weights["rms1_w"], f"{label_prefix}rms1_w", dt)
    rms2_raw = _require_finite_float_array(weights["rms2_w"], f"{label_prefix}rms2_w", dt)

    if w_q.ndim != 2 or w_k.ndim != 2 or w_v.ndim != 2 or w_o.ndim != 2:
        raise ValueError(f"{label_prefix}Attention projection matrices must be 2D.")
    if w_gate.ndim != 2 or w_up.ndim != 2 or w_down.ndim != 2:
        raise ValueError(f"{label_prefix}FFN weight matrices must be 2D.")

    d = int(w_q.shape[0])
    H_dim = int(w_gate.shape[1])
    nh = _as_strict_int(n_heads, "n_heads")
    nkv = _as_strict_int(n_kv, "n_kv")
    if d <= 0 or H_dim <= 0 or nh < 1 or nkv < 1 or d % nh != 0 or nh % nkv != 0:
        raise ValueError(f"Invalid block geometry d={d}, H={H_dim}, n_heads={nh}, n_kv={nkv}.")
    d_h = d // nh
    g_size = nh // nkv

    if w_q.shape != (d, nh * d_h):
        raise ValueError(f"{label_prefix}w_q shape {w_q.shape} != ({d}, {nh * d_h}).")
    if w_k.shape != (d, nkv * d_h) or w_v.shape != (d, nkv * d_h):
        raise ValueError(f"{label_prefix}w_k/w_v shape mismatch for ({d}, {nkv * d_h}).")
    if w_o.shape != (nh * d_h, d):
        raise ValueError(f"{label_prefix}w_o shape {w_o.shape} != ({nh * d_h}, {d}).")
    if w_gate.shape != (d, H_dim) or w_up.shape != (d, H_dim) or w_down.shape != (H_dim, d):
        raise ValueError(f"{label_prefix}FFN matrix shape mismatch for d={d}, H={H_dim}.")
    if rms1_raw.size != d or rms2_raw.size != d:
        raise ValueError(f"{label_prefix}rms1_w/rms2_w must contain {d} elements.")
    rms1_w = rms1_raw.reshape(1, d)
    rms2_w = rms2_raw.reshape(1, d)

    const_map: dict[int, np.ndarray] = {}
    for hk, vec in (const_heads or {}).items():
        hi = _validate_head_index(hk, nh, f"{label_prefix}const_heads")
        v32 = _require_finite_float_array(vec, f"{label_prefix}const_heads[{hi}]", dt)
        if v32.size != d:
            raise ValueError(f"{label_prefix}const_heads[{hi}] must have {d} elements, got {v32.size}.")
        const_map[hi] = v32.reshape(1, d)

    prev_list: list[int] = []
    for hp in prev_heads:
        hi = _validate_head_index(hp, nh, f"{label_prefix}prev_heads")
        if hi in prev_list:
            raise ValueError(f"{label_prefix}Duplicate head {hi} in prev_heads.")
        prev_list.append(hi)
    prev_list.sort()

    diff_h1_map: dict[int, dict[str, Any]] = {}
    diff_h2_set: set[int] = set()
    for p_idx, spec in enumerate(diff_pairs):
        if not isinstance(spec, Mapping):
            raise ValueError(f"{label_prefix}diff_pairs[{p_idx}] must be a mapping.")
        h1_i = _validate_head_index(spec["h1"], nh, f"{label_prefix}diff_pairs[{p_idx}].h1")
        h2_i = _validate_head_index(spec["h2"], nh, f"{label_prefix}diff_pairs[{p_idx}].h2")
        if h1_i == h2_i:
            raise ValueError(f"{label_prefix}differential_gqa pair cannot repeat head {h1_i}.")
        if h1_i // g_size != h2_i // g_size:
            raise ValueError(f"{label_prefix}differential_gqa heads ({h1_i}, {h2_i}) must share KV group.")
        if h1_i in diff_h1_map or h2_i in diff_h2_set:
            raise ValueError(f"{label_prefix}Duplicate head in diff_pairs.")
        _fmt_float(spec["lam"])
        o_diff = _require_finite_float_array(spec["o_diff"], f"{label_prefix}diff_pairs[{p_idx}].o_diff", dt)
        if o_diff.shape != (d_h, d):
            raise ValueError(f"{label_prefix}o_diff shape {o_diff.shape} != ({d_h}, {d}).")
        c_pair = None
        if "c_pair" in spec and spec["c_pair"] is not None:
            cp = _require_finite_float_array(spec["c_pair"], f"{label_prefix}diff_pairs[{p_idx}].c_pair", dt)
            if cp.size != d:
                raise ValueError(f"{label_prefix}c_pair must have {d} elements.")
            c_pair = cp.reshape(1, d)
        diff_h1_map[h1_i] = {
            "h1": h1_i,
            "h2": h2_i,
            "lam": float(spec["lam"]),
            "o_diff": o_diff,
            "c_pair": c_pair,
        }
        diff_h2_set.add(h2_i)

    used_special: set[int] = set()
    for s in (set(const_map.keys()), set(prev_list), set(diff_h1_map.keys()), diff_h2_set):
        if used_special & s:
            raise ValueError(f"{label_prefix}Overlapping head assignments: {sorted(used_special & s)}")
        used_special |= s

    has_ffn_s = ffn_group_s is not None and len(ffn_group_s) > 0
    if has_ffn_s and ffn_rule is None:
        raise ValueError(f"{label_prefix}ffn_group_s specified without ffn_rule.")
    if (not has_ffn_s) and ffn_rule is not None:
        raise ValueError(f"{label_prefix}ffn_rule specified without non-empty ffn_group_s.")

    s_idx: np.ndarray | None = None
    validated_rule: dict[str, Any] | None = None
    if has_ffn_s:
        assert ffn_group_s is not None and ffn_rule is not None
        s_idx = _validate_group_indices(ffn_group_s, H_dim)
        fam = str(ffn_rule.get("family", ""))
        if fam == "pos0_beacon_branch":
            c0 = _require_finite_float_array(ffn_rule["c_0"], f"{label_prefix}ffn_rule.c_0", dt)
            crest = _require_finite_float_array(ffn_rule["c_rest"], f"{label_prefix}ffn_rule.c_rest", dt)
            if c0.size != d or crest.size != d:
                raise ValueError(f"{label_prefix}pos0_beacon_branch vectors must have {d} elements.")
            vr: dict[str, Any] = {"family": fam, "c_0": c0.reshape(1, d), "c_rest": crest.reshape(1, d)}
            if ("w_0" in ffn_rule) != ("v_0" in ffn_rule):
                raise ValueError(f"{label_prefix}pos0_beacon_branch affine mode requires both w_0 and v_0.")
            if "w_0" in ffn_rule:
                w0 = _require_finite_float_array(ffn_rule["w_0"], f"{label_prefix}ffn_rule.w_0", dt)
                v0 = _require_finite_float_array(ffn_rule["v_0"], f"{label_prefix}ffn_rule.v_0", dt)
                if w0.size != d or v0.size != d:
                    raise ValueError(f"{label_prefix}w_0/v_0 must have {d} elements.")
                vr["w_0"] = w0.reshape(d, 1)
                vr["v_0"] = v0.reshape(1, d)
            validated_rule = vr
        elif fam == "piecewise_rank2":
            _fmt_float(ffn_rule["tau"])
            u = _require_finite_float_array(ffn_rule["u"], f"{label_prefix}ffn_rule.u", dt)
            c_lo = _require_finite_float_array(ffn_rule["c_lo"], f"{label_prefix}ffn_rule.c_lo", dt)
            v_lo = _require_finite_float_array(ffn_rule["v_lo"], f"{label_prefix}ffn_rule.v_lo", dt)
            u_lo = _require_finite_float_array(ffn_rule["u_lo"], f"{label_prefix}ffn_rule.u_lo", dt)
            c_hi = _require_finite_float_array(ffn_rule["c_hi"], f"{label_prefix}ffn_rule.c_hi", dt)
            v_hi = _require_finite_float_array(ffn_rule["v_hi"], f"{label_prefix}ffn_rule.v_hi", dt)
            u_hi = _require_finite_float_array(ffn_rule["u_hi"], f"{label_prefix}ffn_rule.u_hi", dt)
            if u.size != d or c_lo.size != d or c_hi.size != d:
                raise ValueError(f"{label_prefix}piecewise_rank2 u/c_lo/c_hi must have {d} elements.")
            if v_lo.ndim != 2 or u_lo.ndim != 2 or v_hi.ndim != 2 or u_hi.ndim != 2:
                raise ValueError(f"{label_prefix}piecewise_rank2 v/u factors must be 2D.")
            r_lo, r_hi = int(v_lo.shape[1]), int(v_hi.shape[1])
            if (
                v_lo.shape[0] != d or u_lo.shape != (r_lo, d)
                or v_hi.shape[0] != d or u_hi.shape != (r_hi, d)
                or r_lo < 1 or r_hi < 1
            ):
                raise ValueError(f"{label_prefix}piecewise_rank2 factor shape mismatch.")
            validated_rule = {
                "family": fam,
                "u": u.reshape(d, 1),
                "tau": float(ffn_rule["tau"]),
                "c_lo": c_lo.reshape(1, d),
                "v_lo": v_lo,
                "u_lo": u_lo,
                "c_hi": c_hi.reshape(1, d),
                "v_hi": v_hi,
                "u_hi": u_hi,
            }
        elif fam == "constant":
            mu = _require_finite_float_array(ffn_rule["mu"], f"{label_prefix}ffn_rule.mu", dt)
            if mu.size != d:
                raise ValueError(f"{label_prefix}constant rule mu must have {d} elements.")
            validated_rule = {"family": fam, "mu": mu.reshape(1, d)}
        else:
            raise ValueError(f"{label_prefix}Unsupported FFN rule family: {fam!r}.")

    return {
        "d": d,
        "H": H_dim,
        "n_heads": nh,
        "n_kv": nkv,
        "d_h": d_h,
        "g_size": g_size,
        "rms1_w": rms1_w,
        "rms2_w": rms2_w,
        "w_q": w_q,
        "w_k": w_k,
        "w_v": w_v,
        "w_o": w_o,
        "w_gate": w_gate,
        "w_up": w_up,
        "w_down": w_down,
        "const_map": const_map,
        "prev_list": prev_list,
        "diff_h1_map": diff_h1_map,
        "diff_h2_set": diff_h2_set,
        "s_idx": s_idx,
        "ffn_rule": validated_rule,
    }


def eval_block_reference(
    weights: Mapping[str, np.ndarray],
    x: np.ndarray,
    *,
    pos: np.ndarray,
    causal_mask: np.ndarray,
    n_heads: int,
    n_kv: int,
    rms_eps: float = 1e-5,
    const_heads: Mapping[int, np.ndarray] | None = None,
    prev_heads: Sequence[int] = (),
    diff_pairs: Sequence[Mapping[str, Any]] = (),
    ffn_group_s: Sequence[int] | None = None,
    ffn_rule: Mapping[str, Any] | None = None,
    weight_dtype: str = "F32",
) -> dict[str, np.ndarray]:
    """NumPy reference for one baseline or hybrid GQA+SwiGLU block (matches ORT in F32 & BF16)."""
    wd = _validate_storage_dtype(weight_dtype)
    q = lambda arr: quantize_weight_for_ref(arr, wd)

    x32 = np.asarray(x, dtype=np.float32)
    T_len, d = x32.shape
    d_h = d // n_heads
    g_size = n_heads // n_kv

    const_map = {int(h): np.asarray(v, dtype=np.float32).reshape(d) for h, v in (const_heads or {}).items()}
    prev_set = {int(h) for h in prev_heads}
    diff_h2_to_spec = {int(p["h2"]): p for p in diff_pairs}
    diff_h1_to_spec = {int(p["h1"]): p for p in diff_pairs}

    x_norm1 = _rms_norm_np(x32, q(weights["rms1_w"]).reshape(d), eps=rms_eps)
    w_q = q(weights["w_q"])
    w_k = q(weights["w_k"])
    w_v = q(weights["w_v"])
    w_o = q(weights["w_o"])

    k_all = (x_norm1 @ w_k).reshape(T_len, n_kv, d_h)
    v_all = (x_norm1 @ w_v).reshape(T_len, n_kv, d_h)
    scale = np.float32(1.0 / math.sqrt(d_h))
    lag1_idx = np.maximum(np.asarray(pos, dtype=np.int64) - 1, 0)

    # Accumulate folded static attention bias identically to compiled graph (sum in FP32, then quantize)
    b_attn_const = np.zeros(d, dtype=np.float32)
    has_bias = False
    for vec in const_map.values():
        b_attn_const = b_attn_const + vec
        has_bias = True
    for spec in diff_pairs:
        if "c_pair" in spec and spec["c_pair"] is not None:
            b_attn_const = b_attn_const + np.asarray(spec["c_pair"], dtype=np.float32).reshape(d)
            has_bias = True
    if has_bias:
        b_attn_const = q(b_attn_const)

    attn_proj = np.zeros((T_len, d), dtype=np.float32)
    for h in range(n_heads):
        g = h // g_size
        if h in const_map or h in diff_h2_to_spec:
            continue
        if h in prev_set:
            z_h = v_all[lag1_idx, g, :]
            o_h = w_o[h * d_h : (h + 1) * d_h, :]
            attn_proj = attn_proj + (z_h @ o_h)
            continue
        if h in diff_h1_to_spec:
            spec = diff_h1_to_spec[h]
            h2 = int(spec["h2"])
            if h2 // g_size != g:
                raise ValueError(f"differential_gqa pair ({h}, {h2}) must share KV group.")
            lam = np.float32(spec["lam"])
            o_diff = q(spec["o_diff"])
            q1 = x_norm1 @ w_q[:, h * d_h : (h + 1) * d_h]
            q2 = x_norm1 @ w_q[:, h2 * d_h : (h2 + 1) * d_h]
            a1 = _softmax_np(_apply_causal_mask_np((q1 @ k_all[:, g, :].T) * scale, causal_mask))
            a2 = _softmax_np(_apply_causal_mask_np((q2 @ k_all[:, g, :].T) * scale, causal_mask))
            z_diff = (a1 - lam * a2) @ v_all[:, g, :]
            attn_proj = attn_proj + (z_diff @ o_diff)
            continue
        q_h = x_norm1 @ w_q[:, h * d_h : (h + 1) * d_h]
        a_h = _softmax_np(_apply_causal_mask_np((q_h @ k_all[:, g, :].T) * scale, causal_mask))
        z_h = a_h @ v_all[:, g, :]
        o_h = w_o[h * d_h : (h + 1) * d_h, :]
        attn_proj = attn_proj + (z_h @ o_h)

    attn_out = attn_proj + b_attn_const[None, :] if has_bias else attn_proj
    h1 = x32 + attn_out
    x_norm2 = _rms_norm_np(h1, q(weights["rms2_w"]).reshape(d), eps=rms_eps)

    w_gate = q(weights["w_gate"])
    w_up = q(weights["w_up"])
    w_down = q(weights["w_down"])
    H_dim = w_gate.shape[1]

    if ffn_group_s is not None and len(ffn_group_s) > 0 and ffn_rule is not None:
        s_idx = sorted(set(int(i) for i in ffn_group_s))
        mask = np.ones(H_dim, dtype=bool)
        mask[s_idx] = False
        c_idx = np.nonzero(mask)[0]
        h_sc = _silu_np(x_norm2 @ w_gate[:, c_idx]) * (x_norm2 @ w_up[:, c_idx])
        y_sc = h_sc @ w_down[c_idx, :]
        y_s = eval_ffn_rule(ffn_rule, x_norm2, pos=pos, weight_dtype=wd)
        ffn_out = y_sc + y_s
    else:
        h_all = _silu_np(x_norm2 @ w_gate) * (x_norm2 @ w_up)
        ffn_out = h_all @ w_down

    y_out = h1 + ffn_out
    return {"y_out": y_out, "attn_out": attn_out, "ffn_out": ffn_out}


def eval_stack_reference(
    layers_spec: Sequence[Mapping[str, Any]],
    x: np.ndarray,
    *,
    pos: np.ndarray,
    causal_mask: np.ndarray,
    n_heads: int,
    n_kv: int,
    rms_eps: float = 1e-5,
    weight_dtype: str = "F32",
) -> dict[str, np.ndarray]:
    """NumPy reference for a multi-layer Attention + FFN hybrid stack."""
    if not layers_spec:
        raise ValueError("layers_spec must be non-empty.")
    cur = np.asarray(x, dtype=np.float32)
    last_out: dict[str, np.ndarray] | None = None
    for spec in layers_spec:
        last_out = eval_block_reference(
            spec["weights"],
            cur,
            pos=pos,
            causal_mask=causal_mask,
            n_heads=n_heads,
            n_kv=n_kv,
            rms_eps=rms_eps,
            const_heads=spec.get("const_heads"),
            prev_heads=spec.get("prev_heads", ()),
            diff_pairs=spec.get("diff_pairs", ()),
            ffn_group_s=spec.get("ffn_group_s"),
            ffn_rule=spec.get("ffn_rule"),
            weight_dtype=weight_dtype,
        )
        cur = last_out["y_out"]
    assert last_out is not None
    return last_out


# ---------------------------------------------------------------------------
# Layer & multi-layer stack AIM `.multi.aim` + `.aimdata` + `.safetensors` compiler
# ---------------------------------------------------------------------------

def _emit_single_layer_graph(
    layer_data: Mapping[str, Any],
    *,
    x_in: str,
    prefix: str,
    seq_len: int,
    rms_eps: float,
    storage_dtype: str,
    inits: list[onnx.TensorProto],
    st_tensors: dict[str, np.ndarray],
    weight_decls: list[str],
    nodes: list[str],
) -> dict[str, Any]:
    """Append initializers, weight decls, and ONNX-style AIM nodes for one hybrid block."""
    is_bf16 = storage_dtype == "BF16"
    w_aim_dt = "bf16" if is_bf16 else "f32"

    d = layer_data["d"]
    H_dim = layer_data["H"]
    n_heads = layer_data["n_heads"]
    n_kv = layer_data["n_kv"]
    d_h = layer_data["d_h"]
    g_size = layer_data["g_size"]

    w_q = layer_data["w_q"]
    w_k = layer_data["w_k"]
    w_v = layer_data["w_v"]
    w_o = layer_data["w_o"]
    w_gate = layer_data["w_gate"]
    w_up = layer_data["w_up"]
    w_down = layer_data["w_down"]
    const_map = layer_data["const_map"]
    prev_list = layer_data["prev_list"]
    diff_h1_map = layer_data["diff_h1_map"]
    diff_h2_set = layer_data["diff_h2_set"]
    s_idx = layer_data["s_idx"]
    ffn_rule = layer_data["ffn_rule"]

    p = prefix  # e.g. "" for single layer or "l0_" for multi-layer

    def add_w(short_name: str, arr: np.ndarray) -> str:
        full_name = f"{p}{short_name}"
        inits.append(_make_init(full_name, arr, storage_dtype=storage_dtype))
        st_tensors[full_name] = np.asarray(arr, dtype=np.float32)
        weight_decls.append(f"weight {full_name}: {_aim_type(w_aim_dt, arr.shape)}")
        if is_bf16:
            cast_name = f"{full_name}_f"
            nodes.append(f"    let {cast_name} = Cast({full_name}, to=1)")
            return cast_name
        return full_name

    rms1_ref = add_w("rms1_w", layer_data["rms1_w"])
    rms2_ref = add_w("rms2_w", layer_data["rms2_w"])
    wk_ref = add_w("w_k", w_k)
    wv_ref = add_w("w_v", w_v)

    q_heads = [h for h in range(n_heads) if h not in const_map and h not in prev_list]
    wq_ref: str | None = None
    if q_heads:
        w_q_spliced = np.concatenate([w_q[:, h * d_h : (h + 1) * d_h] for h in q_heads], axis=1)
        wq_ref = add_w("w_q_spliced", w_q_spliced)

    # RMSNorm 1 + shared K/V projections
    nodes += [
        f"    let {p}x_sq = Mul({x_in}, {x_in})",
        f"    let {p}x_ms = ReduceMean({p}x_sq, axes=[-1], keepdims=1)",
        f"    let {p}eps1 = Constant(value=f32 [{_fmt_float(rms_eps)}])",
        f"    let {p}x_ms_eps = Add({p}x_ms, {p}eps1)",
        f"    let {p}x_den = Sqrt({p}x_ms_eps)",
        f"    let {p}x_div = Div({x_in}, {p}x_den)",
        f"    let {p}x_n1 = Mul({p}x_div, {rms1_ref})",
        f"    let {p}k_all = MatMul({p}x_n1, {wk_ref})",
        f"    let {p}v_all = MatMul({p}x_n1, {wv_ref})",
    ]

    if n_kv == 1:
        nodes += [
            f"    let {p}k_0 = Identity({p}k_all)",
            f"    let {p}v_0 = Identity({p}v_all)",
        ]
    else:
        k_outs = ", ".join(f"{p}k_{g}" for g in range(n_kv))
        v_outs = ", ".join(f"{p}v_{g}" for g in range(n_kv))
        nodes += [
            f"    let ({k_outs}) = Split({p}k_all, axis=1)",
            f"    let ({v_outs}) = Split({p}v_all, axis=1)",
        ]

    needed_k_groups = sorted({h // g_size for h in q_heads})
    for g in needed_k_groups:
        nodes.append(f"    let {p}kt_{g} = Transpose({p}k_{g}, perm=[1, 0])")

    if q_heads:
        assert wq_ref is not None
        nodes.append(f"    let {p}q_all = MatMul({p}x_n1, {wq_ref})")
        if len(q_heads) == 1:
            nodes.append(f"    let {p}q_h{q_heads[0]} = Identity({p}q_all)")
        else:
            q_outs = ", ".join(f"{p}q_h{h}" for h in q_heads)
            nodes.append(f"    let ({q_outs}) = Split({p}q_all, axis=1)")
        nodes.append(f"    let {p}inv_sqrt_dh = Constant(value=f32 [{_fmt_float(1.0 / math.sqrt(d_h))}])")

    if prev_list:
        nodes += [
            f"    let {p}one_i64 = Constant(value=i64 1)",
            f"    let {p}zero_i64 = Constant(value=i64 0)",
            f"    let {p}pos_m1 = Sub(pos, {p}one_i64)",
            f"    let {p}lag1_idx = Max({p}pos_m1, {p}zero_i64)",
        ]

    b_attn_const = np.zeros((1, d), dtype=np.float32)
    has_attn_bias = False
    for m_vec in const_map.values():
        b_attn_const = b_attn_const + m_vec
        has_attn_bias = True

    out_slot_names: list[str] = []
    w_o_blocks: list[np.ndarray] = []

    for h in range(n_heads):
        g = h // g_size
        if h in const_map or h in diff_h2_set:
            continue
        if h in prev_list:
            nodes.append(f"    let {p}z_h{h} = Gather({p}v_{g}, {p}lag1_idx, axis=0)")
            out_slot_names.append(f"{p}z_h{h}")
            w_o_blocks.append(w_o[h * d_h : (h + 1) * d_h, :])
            continue
        if h in diff_h1_map:
            spec = diff_h1_map[h]
            h2 = spec["h2"]
            lam = spec["lam"]
            nodes += [
                f"    let {p}qk_h{h} = MatMul({p}q_h{h}, {p}kt_{g})",
                f"    let {p}qks_h{h} = Mul({p}qk_h{h}, {p}inv_sqrt_dh)",
                f"    let {p}s_h{h} = Where(_cm_cond, _cm_neg_inf, {p}qks_h{h})",
                f"    let {p}a_h{h} = Softmax({p}s_h{h}, axis=-1)",
                f"    let {p}qk_h{h2} = MatMul({p}q_h{h2}, {p}kt_{g})",
                f"    let {p}qks_h{h2} = Mul({p}qk_h{h2}, {p}inv_sqrt_dh)",
                f"    let {p}s_h{h2} = Where(_cm_cond, _cm_neg_inf, {p}qks_h{h2})",
                f"    let {p}a_h{h2} = Softmax({p}s_h{h2}, axis=-1)",
                f"    let {p}lam_h{h} = Constant(value=f32 [{_fmt_float(lam)}])",
                f"    let {p}a2_scaled_h{h} = Mul({p}lam_h{h}, {p}a_h{h2})",
                f"    let {p}a_diff_h{h} = Sub({p}a_h{h}, {p}a2_scaled_h{h})",
                f"    let {p}z_diff_h{h} = MatMul({p}a_diff_h{h}, {p}v_{g})",
            ]
            out_slot_names.append(f"{p}z_diff_h{h}")
            w_o_blocks.append(spec["o_diff"])
            if spec["c_pair"] is not None:
                b_attn_const = b_attn_const + spec["c_pair"]
                has_attn_bias = True
            continue
        nodes += [
            f"    let {p}qk_h{h} = MatMul({p}q_h{h}, {p}kt_{g})",
            f"    let {p}qks_h{h} = Mul({p}qk_h{h}, {p}inv_sqrt_dh)",
            f"    let {p}s_h{h} = Where(_cm_cond, _cm_neg_inf, {p}qks_h{h})",
            f"    let {p}a_h{h} = Softmax({p}s_h{h}, axis=-1)",
            f"    let {p}z_h{h} = MatMul({p}a_h{h}, {p}v_{g})",
        ]
        out_slot_names.append(f"{p}z_h{h}")
        w_o_blocks.append(w_o[h * d_h : (h + 1) * d_h, :])

    if out_slot_names:
        w_o_spliced = np.concatenate(w_o_blocks, axis=0)
        wo_ref = add_w("w_o_spliced", w_o_spliced)
        if len(out_slot_names) == 1:
            nodes.append(f"    let {p}z_cat = Identity({out_slot_names[0]})")
        else:
            nodes.append(f"    let {p}z_cat = Concat({', '.join(out_slot_names)}, axis=1)")
        nodes.append(f"    let {p}attn_proj = MatMul({p}z_cat, {wo_ref})")
        if has_attn_bias:
            # Post-cast check on folded static bias sum (e.g. sum of two finite floats overflowing)
            b_ref = add_w("b_attn_const", b_attn_const)
            nodes.append(f"    let {p}attn_out = Add({p}attn_proj, {b_ref})")
        else:
            nodes.append(f"    let {p}attn_out = Identity({p}attn_proj)")
    else:
        b_ref = add_w("b_attn_const", b_attn_const)
        nodes += [
            f"    let {p}attn_shape = Constant(value=i64 [{seq_len}, {d}])",
            f"    let {p}attn_out = Expand({b_ref}, {p}attn_shape)",
        ]

    # Residual 1 + RMSNorm 2
    nodes += [
        f"    let {p}h1 = Add({x_in}, {p}attn_out)",
        f"    let {p}h1_sq = Mul({p}h1, {p}h1)",
        f"    let {p}h1_ms = ReduceMean({p}h1_sq, axes=[-1], keepdims=1)",
        f"    let {p}eps2 = Constant(value=f32 [{_fmt_float(rms_eps)}])",
        f"    let {p}h1_ms_eps = Add({p}h1_ms, {p}eps2)",
        f"    let {p}h1_den = Sqrt({p}h1_ms_eps)",
        f"    let {p}h1_div = Div({p}h1, {p}h1_den)",
        f"    let {p}x_n2 = Mul({p}h1_div, {rms2_ref})",
    ]

    # SwiGLU FFN (baseline or surgical split)
    uses_pos_ffn = False
    if s_idx is not None and ffn_rule is not None:
        mask = np.ones(H_dim, dtype=bool)
        mask[s_idx] = False
        c_idx = np.nonzero(mask)[0]
        gsc_ref = add_w("gate_sc", w_gate[:, c_idx])
        usc_ref = add_w("up_sc", w_up[:, c_idx])
        dsc_ref = add_w("down_sc", w_down[c_idx, :])
        nodes += [
            f"    let {p}g_sc = MatMul({p}x_n2, {gsc_ref})",
            f"    let {p}sg_sc = Sigmoid({p}g_sc)",
            f"    let {p}silu_sc = Mul({p}g_sc, {p}sg_sc)",
            f"    let {p}u_sc = MatMul({p}x_n2, {usc_ref})",
            f"    let {p}h_sc = Mul({p}silu_sc, {p}u_sc)",
            f"    let {p}y_sc = MatMul({p}h_sc, {dsc_ref})",
        ]
        fam = ffn_rule["family"]
        if fam == "pos0_beacon_branch":
            uses_pos_ffn = True
            c0_ref = add_w("f_c0", ffn_rule["c_0"])
            cr_ref = add_w("f_crest", ffn_rule["c_rest"])
            nodes += [
                f"    let {p}f_zero_pos = Constant(value=i64 0)",
                f"    let {p}f_is0_1d = Equal(pos, {p}f_zero_pos)",
                f"    let {p}f_ax1 = Constant(value=i64 [1])",
                f"    let {p}f_is0 = Unsqueeze({p}f_is0_1d, {p}f_ax1)",
            ]
            if "w_0" in ffn_rule:
                w0_ref = add_w("f_w0", ffn_rule["w_0"])
                v0_ref = add_w("f_v0", ffn_rule["v_0"])
                nodes += [
                    f"    let {p}p0_lin = MatMul({p}x_n2, {w0_ref})",
                    f"    let {p}p0_scaled = Mul({p}p0_lin, {v0_ref})",
                    f"    let {p}y_pos0 = Add({p}p0_scaled, {c0_ref})",
                    f"    let {p}y_s = Where({p}f_is0, {p}y_pos0, {cr_ref})",
                ]
            else:
                nodes.append(f"    let {p}y_s = Where({p}f_is0, {c0_ref}, {cr_ref})")
        elif fam == "piecewise_rank2":
            fu_ref = add_w("f_u", ffn_rule["u"])
            clo_ref = add_w("f_c_lo", ffn_rule["c_lo"])
            vlo_ref = add_w("f_v_lo", ffn_rule["v_lo"])
            ulo_ref = add_w("f_u_lo", ffn_rule["u_lo"])
            chi_ref = add_w("f_c_hi", ffn_rule["c_hi"])
            vhi_ref = add_w("f_v_hi", ffn_rule["v_hi"])
            uhi_ref = add_w("f_u_hi", ffn_rule["u_hi"])
            nodes += [
                f"    let {p}f_gproj = MatMul({p}x_n2, {fu_ref})",
                f"    let {p}f_tau = Constant(value=f32 [{_fmt_float(ffn_rule['tau'])}])",
                f"    let {p}f_cond = Greater({p}f_gproj, {p}f_tau)",
                f"    let {p}f_zlo = MatMul({p}x_n2, {vlo_ref})",
                f"    let {p}f_plo = MatMul({p}f_zlo, {ulo_ref})",
                f"    let {p}f_ylo = Add({p}f_plo, {clo_ref})",
                f"    let {p}f_zhi = MatMul({p}x_n2, {vhi_ref})",
                f"    let {p}f_phi = MatMul({p}f_zhi, {uhi_ref})",
                f"    let {p}f_yhi = Add({p}f_phi, {chi_ref})",
                f"    let {p}y_s = Where({p}f_cond, {p}f_yhi, {p}f_ylo)",
            ]
        elif fam == "constant":
            mu_ref = add_w("f_mu", ffn_rule["mu"])
            nodes += [
                f"    let {p}f_shape = Constant(value=i64 [{seq_len}, {d}])",
                f"    let {p}y_s = Expand({mu_ref}, {p}f_shape)",
            ]
        else:
            raise ValueError(f"Unsupported FFN rule family: {fam!r}.")
        nodes.append(f"    let {p}ffn_out = Add({p}y_sc, {p}y_s)")
    else:
        wg_ref = add_w("w_gate", w_gate)
        wu_ref = add_w("w_up", w_up)
        wd_ref = add_w("w_down", w_down)
        nodes += [
            f"    let {p}g_all = MatMul({p}x_n2, {wg_ref})",
            f"    let {p}sg_all = Sigmoid({p}g_all)",
            f"    let {p}silu_all = Mul({p}g_all, {p}sg_all)",
            f"    let {p}u_all = MatMul({p}x_n2, {wu_ref})",
            f"    let {p}h_all = Mul({p}silu_all, {p}u_all)",
            f"    let {p}ffn_out = MatMul({p}h_all, {wd_ref})",
        ]

    nodes.append(f"    let {p}y_out = Add({p}h1, {p}ffn_out)")

    return {
        "y_out_name": f"{p}y_out",
        "attn_out_name": f"{p}attn_out",
        "ffn_out_name": f"{p}ffn_out",
        "uses_pos": bool(prev_list) or uses_pos_ffn,
        "uses_mask": bool(q_heads),
        "q_heads_kept": len(q_heads),
        "o_slots_kept": len(out_slot_names),
    }


def compile_hybrid_stack(
    out_dir: str | Path,
    *,
    name: str,
    layers_spec: Sequence[Mapping[str, Any]],
    seq_len: int,
    n_heads: int,
    n_kv: int,
    rms_eps: float = 1e-5,
    storage_dtype: str = "F32",
    overwrite: bool = False,
    opset: int = 17,
    ir_version: int = 8,
) -> dict[str, Any]:
    """Compile a single- or multi-layer Attention+FFN hybrid stack to `.safetensors`, `.aimdata`, `.multi.aim`, `.onnx`.

    Validates all tensors/post-cast finiteness and compiles in an isolated temporary directory
    BEFORE touching `out_dir`, guaranteeing zero orphan files on error and honoring `overwrite=False`.
    """
    _check_ascii_ident(name, "name")
    dt = _validate_storage_dtype(storage_dtype)
    sl = _as_strict_int(seq_len, "seq_len")
    if sl < 1:
        raise ValueError("seq_len must be >= 1.")
    if not layers_spec:
        raise ValueError("layers_spec must contain at least one layer.")
    _fmt_float(rms_eps)
    if float(rms_eps) <= 0.0:
        raise ValueError(f"rms_eps must be positive, got {rms_eps!r}.")

    # Validate every layer BEFORE touching disk
    validated_layers: list[dict[str, Any]] = []
    d_expected: int | None = None
    for idx, spec in enumerate(layers_spec):
        if not isinstance(spec, Mapping) or "weights" not in spec:
            raise ValueError(f"layers_spec[{idx}] must be a mapping containing 'weights'.")
        ld = _validate_layer_spec(
            spec["weights"],
            n_heads=n_heads,
            n_kv=n_kv,
            storage_dtype=dt,
            const_heads=spec.get("const_heads"),
            prev_heads=spec.get("prev_heads", ()),
            diff_pairs=spec.get("diff_pairs", ()),
            ffn_group_s=spec.get("ffn_group_s"),
            ffn_rule=spec.get("ffn_rule"),
            label_prefix=f"L{idx}.",
        )
        if d_expected is None:
            d_expected = ld["d"]
        elif ld["d"] != d_expected:
            raise ValueError(f"Layer {idx} hidden dim d={ld['d']} != layer 0 d={d_expected}.")
        validated_layers.append(ld)
    assert d_expected is not None
    d = d_expected

    out_path = Path(out_dir)
    aimdata_file = f"{name}.aimdata"
    aim_path = out_path / f"{name}.multi.aim"
    aimdata_path = out_path / aimdata_file
    onnx_path = out_path / f"{name}.onnx"
    st_path = out_path / f"{name}.safetensors"

    if not overwrite:
        existing = [p.name for p in (aimdata_path, aim_path, onnx_path, st_path) if p.exists()]
        if existing:
            raise FileExistsError(
                f"Refusing to overwrite existing file(s) {existing} in {out_path}; pass overwrite=True."
            )

    inits: list[onnx.TensorProto] = []
    st_tensors: dict[str, np.ndarray] = {}
    weight_decls: list[str] = []
    nodes: list[str] = []

    uses_pos = False
    uses_mask = False
    q_kept_per_layer: list[int] = []
    o_kept_per_layer: list[int] = []
    cur_x = "x"
    last_info: dict[str, Any] | None = None
    multi_layer = len(validated_layers) > 1

    for idx, ld in enumerate(validated_layers):
        prefix = f"l{idx}_" if multi_layer else ""
        info = _emit_single_layer_graph(
            ld,
            x_in=cur_x,
            prefix=prefix,
            seq_len=sl,
            rms_eps=rms_eps,
            storage_dtype=dt,
            inits=inits,
            st_tensors=st_tensors,
            weight_decls=weight_decls,
            nodes=nodes,
        )
        cur_x = info["y_out_name"]
        uses_pos = uses_pos or info["uses_pos"]
        uses_mask = uses_mask or info["uses_mask"]
        q_kept_per_layer.append(info["q_heads_kept"])
        o_kept_per_layer.append(info["o_slots_kept"])
        last_info = info

    assert last_info is not None

    # Build deterministic .safetensors & .aimdata in memory
    st_bytes, st_sha, _ = serialize_safetensors(
        st_tensors,
        storage_dtype=dt,
        metadata={"format": HYBRID_BLOCK_FORMAT, "storage_dtype": dt, "n_layers": str(len(validated_layers))},
    )
    aimdata_bytes, aimdata_sha = _build_aimdata(name, inits, opset=opset, ir_version=ir_version)

    inputs_decl = [f"    x: [f32; {sl}, {d}]"]
    if uses_pos:
        inputs_decl.append(f"    pos: [i64; {sl}]")
    if uses_mask:
        inputs_decl.append(f"    causal_mask: [f32; {sl}, {sl}]")
        neg_inf_hex = helper.make_tensor("", T.FLOAT, [1], [float("-inf")]).SerializeToString().hex()
        nodes = [
            "    let _cm_zero_i64 = Constant(value=i64 0)",
            f"    let _cm_limit_i64 = Constant(value=i64 {sl})",
            "    let _cm_step_i64 = Constant(value=i64 1)",
            "    let _cm_range = Range(_cm_zero_i64, _cm_limit_i64, _cm_step_i64)",
            f"    let _cm_row_shape = Constant(value=i64 [{sl}, 1])",
            f"    let _cm_col_shape = Constant(value=i64 [1, {sl}])",
            "    let _cm_rows = Reshape(_cm_range, _cm_row_shape)",
            "    let _cm_cols = Reshape(_cm_range, _cm_col_shape)",
            "    let _cm_future = Greater(_cm_cols, _cm_rows)",
            "    let _cm_zero_f32 = Constant(value=f32 [0.0])",
            "    let _cm_extra = Less(causal_mask, _cm_zero_f32)",
            "    let _cm_cond = Or(_cm_future, _cm_extra)",
            f'    let _cm_neg_inf = Constant(value=tensor "{neg_inf_hex}")',
            *nodes,
        ]

    multi_src = "\n".join([
        f"opset {opset} ir {ir_version} multi",
        f'weights "{aimdata_file}" sha256 "{aimdata_sha}"',
        *weight_decls,
        "",
        f"net {name}(",
        ",\n".join(inputs_decl),
        ") -> (",
        f"    [f32; {sl}, {d}],",
        f"    [f32; {sl}, {d}],",
        f"    [f32; {sl}, {d}]",
        ") {",
        *nodes,
        f"    return ({last_info['y_out_name']}, {last_info['attn_out_name']}, {last_info['ffn_out_name']})",
        "}",
        "",
    ])
    multi_bytes = multi_src.encode("utf-8")

    # Stage and compile in a temp dir first so compilation errors NEVER leave orphan files
    with tempfile.TemporaryDirectory() as stage_dir:
        stage_p = Path(stage_dir)
        (stage_p / aimdata_file).write_bytes(aimdata_bytes)
        stage_aim = stage_p / aim_path.name
        stage_aim.write_bytes(multi_bytes)
        model, report = read_multi(multi_src, stage_aim)

    if not report.get("weights_verified", False):
        raise RuntimeError("aim_lang.net.multi.read_multi did not verify .aimdata weights.")

    onnx_bytes = model.SerializeToString()

    # Graph-only proto (no initializers) to isolate graph protobuf overhead from weight payload
    graph_only = onnx.ModelProto()
    graph_only.CopyFrom(model)
    graph_only.graph.ClearField("initializer")
    graph_only_bytes = graph_only.SerializeToString()

    # Commit all artifacts atomically after compilation & verification succeeded
    out_path.mkdir(parents=True, exist_ok=True)
    aimdata_path.write_bytes(aimdata_bytes)
    aim_path.write_bytes(multi_bytes)
    onnx_path.write_bytes(onnx_bytes)
    st_path.write_bytes(st_bytes)

    return {
        "format": HYBRID_BLOCK_FORMAT,
        "name": name,
        "storage_dtype": dt,
        "n_layers": len(validated_layers),
        "aim_path": str(aim_path),
        "aimdata_path": str(aimdata_path),
        "onnx_path": str(onnx_path),
        "safetensors_path": str(st_path),
        "aim_source_bytes": len(multi_bytes),
        "aimdata_bytes": len(aimdata_bytes),
        "onnx_bytes": len(onnx_bytes),
        "onnx_graph_only_bytes": len(graph_only_bytes),
        "safetensors_bytes": len(st_bytes),
        "safetensors_plus_graph_bytes": len(st_bytes) + len(graph_only_bytes),
        "safetensors_plus_aim_src_bytes": len(st_bytes) + len(multi_bytes),
        "n_nodes": len(model.graph.node),
        "n_initializers": len(model.graph.initializer),
        "q_heads_kept": q_kept_per_layer[0] if not multi_layer else q_kept_per_layer,
        "o_slots_kept": o_kept_per_layer[0] if not multi_layer else o_kept_per_layer,
        "weights_verified": bool(report["weights_verified"]),
        "aim_source_sha256": _sha256(multi_bytes),
        "aimdata_sha256": aimdata_sha,
        "onnx_sha256": _sha256(onnx_bytes),
        "safetensors_sha256": st_sha,
    }


def compile_hybrid_block(
    out_dir: str | Path,
    *,
    name: str,
    weights: Mapping[str, np.ndarray],
    seq_len: int,
    n_heads: int,
    n_kv: int,
    rms_eps: float = 1e-5,
    const_heads: Mapping[int, np.ndarray] | None = None,
    prev_heads: Sequence[int] = (),
    diff_pairs: Sequence[Mapping[str, Any]] = (),
    ffn_group_s: Sequence[int] | None = None,
    ffn_rule: Mapping[str, Any] | None = None,
    storage_dtype: str = "F32",
    overwrite: bool = False,
    opset: int = 17,
    ir_version: int = 8,
) -> dict[str, Any]:
    """Compile one baseline or hybrid GQA+SwiGLU block via `aim_lang.net.multi.read_multi`."""
    layer_spec = {
        "weights": weights,
        "const_heads": const_heads,
        "prev_heads": prev_heads,
        "diff_pairs": diff_pairs,
        "ffn_group_s": ffn_group_s,
        "ffn_rule": ffn_rule,
    }
    return compile_hybrid_stack(
        out_dir,
        name=name,
        layers_spec=[layer_spec],
        seq_len=seq_len,
        n_heads=n_heads,
        n_kv=n_kv,
        rms_eps=rms_eps,
        storage_dtype=storage_dtype,
        overwrite=overwrite,
        opset=opset,
        ir_version=ir_version,
    )


def run_ort_block(
    onnx_path: str | Path,
    x: np.ndarray,
    pos: np.ndarray,
    causal_mask: np.ndarray,
    *,
    opt_level: ort.GraphOptimizationLevel = ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
) -> dict[str, np.ndarray]:
    """Execute a compiled single- or multi-layer hybrid ONNX graph in `onnxruntime` CPU."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = opt_level
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_names = {i.name for i in sess.get_inputs()}
    feed: dict[str, np.ndarray] = {"x": np.ascontiguousarray(x, dtype=np.float32)}
    if "pos" in in_names:
        feed["pos"] = np.ascontiguousarray(pos, dtype=np.int64)
    if "causal_mask" in in_names:
        cm = _validate_causal_mask_rows(causal_mask, int(feed["x"].shape[0]))
        feed["causal_mask"] = np.ascontiguousarray(cm, dtype=np.float32)
    y_out, attn_out, ffn_out = sess.run(None, feed)
    return {"y_out": y_out, "attn_out": attn_out, "ffn_out": ffn_out}


# ---------------------------------------------------------------------------
# Synthetic weight generator & exact analytical / serialized byte audit
# ---------------------------------------------------------------------------

def make_synthetic_block_weights(
    d: int,
    H: int,
    n_heads: int,
    n_kv: int,
    seed: int = 2027,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    d_h = d // n_heads
    scale = 1.0 / math.sqrt(d)
    return {
        "rms1_w": (1.0 + 0.05 * rng.standard_normal(d)).astype(np.float32),
        "rms2_w": (1.0 + 0.05 * rng.standard_normal(d)).astype(np.float32),
        "w_q": (rng.standard_normal((d, n_heads * d_h)) * scale).astype(np.float32),
        "w_k": (rng.standard_normal((d, n_kv * d_h)) * scale).astype(np.float32),
        "w_v": (rng.standard_normal((d, n_kv * d_h)) * scale).astype(np.float32),
        "w_o": (rng.standard_normal((n_heads * d_h, d)) * scale).astype(np.float32),
        "w_gate": (rng.standard_normal((d, H)) * scale).astype(np.float32),
        "w_up": (rng.standard_normal((d, H)) * scale).astype(np.float32),
        "w_down": (rng.standard_normal((H, d)) * (1.0 / math.sqrt(H))).astype(np.float32),
    }


def analytical_layer_payload_delta_bytes(
    *,
    d: int,
    d_h: int,
    n_const_heads: int = 0,
    n_prev_heads: int = 0,
    n_diff_pairs: int = 0,
    has_c_pair: bool = False,
    ffn_k: int = 0,
    ffn_family: str | None = None,
    ffn_rank: int = 2,
    ffn_pos0_affine: bool = False,
    storage_dtype: str = "BF16",
) -> int:
    """Exact closed-form raw tensor payload byte saving (baseline - hybrid) for one layer."""
    dt = _validate_storage_dtype(storage_dtype)
    eb = 2 if dt == "BF16" else 4

    # Attention removed elements:
    # - const head removes W_Q (d*d_h) + W_O (d_h*d) = 2*d*d_h
    # - prev head removes W_Q (d*d_h)
    # - diff pair removes 1 W_O (d_h*d)
    # Folded static bias adds 1 vector b_attn_const (d) iff any const head or c_pair is present.
    attn_removed_elems = (2 * n_const_heads + n_prev_heads + n_diff_pairs) * d * d_h
    attn_added_elems = d if (n_const_heads > 0 or has_c_pair) else 0

    # FFN removed elements: 3 * ffn_k * d (gate, up, down)
    ffn_removed_elems = 3 * ffn_k * d
    if ffn_k == 0 or ffn_family is None:
        ffn_added_elems = 0
    elif ffn_family == "pos0_beacon_branch":
        ffn_added_elems = (4 if ffn_pos0_affine else 2) * d
    elif ffn_family == "piecewise_rank2":
        ffn_added_elems = (3 + 4 * ffn_rank) * d
    elif ffn_family == "constant":
        ffn_added_elems = d
    else:
        raise ValueError(f"Unsupported ffn_family: {ffn_family!r}.")

    return int((attn_removed_elems - attn_added_elems + ffn_removed_elems - ffn_added_elems) * eb)


def audit_serialized_bytes_smollm2_scale(
    out_dir: str | Path,
    *,
    storage_dtype: str = "BF16",
) -> dict[str, Any]:
    """Measure exact physical serialized `.safetensors` + `.onnx` byte deltas at SmolLM2-135M dims.

    Dimensions: d=576, H=1536, n_heads=9, n_kv=3, d_h=64 (100% synthetic tensors, zero real LLM weights).
    Cross-checks every layer's raw `.safetensors` payload delta against the closed-form analytical formula.
    """
    dt = _validate_storage_dtype(storage_dtype)
    d, H, n_heads, n_kv, d_h = 576, 1536, 9, 3, 64
    rng = np.random.default_rng(135)
    base_w = make_synthetic_block_weights(d, H, n_heads, n_kv, seed=135)
    root = Path(out_dir) / f"byte_audit_135m_{dt.lower()}"

    base_meta = compile_hybrid_block(
        root,
        name="layer_baseline",
        weights=base_w,
        seq_len=8,
        n_heads=n_heads,
        n_kv=n_kv,
        storage_dtype=dt,
        overwrite=True,
    )
    base_hdr_len = struct.unpack_from("<Q", Path(base_meta["safetensors_path"]).read_bytes(), 0)[0]
    base_payload_bytes = base_meta["safetensors_bytes"] - 8 - base_hdr_len

    dummy_pos0_rule = {
        "family": "pos0_beacon_branch",
        "c_0": rng.standard_normal(d).astype(np.float32),
        "c_rest": rng.standard_normal(d).astype(np.float32),
    }
    dummy_rank2_rule = {
        "family": "piecewise_rank2",
        "u": rng.standard_normal(d).astype(np.float32),
        "tau": 0.125,
        "c_lo": rng.standard_normal(d).astype(np.float32),
        "v_lo": rng.standard_normal((d, 2)).astype(np.float32),
        "u_lo": rng.standard_normal((2, d)).astype(np.float32),
        "c_hi": rng.standard_normal(d).astype(np.float32),
        "v_hi": rng.standard_normal((d, 2)).astype(np.float32),
        "u_hi": rng.standard_normal((2, d)).astype(np.float32),
    }
    mbar = rng.standard_normal(d).astype(np.float32)
    o_diff = rng.standard_normal((d_h, d)).astype(np.float32)

    specs: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
        "L11_s3": (
            dict(ffn_group_s=list(range(16)), ffn_rule=dummy_pos0_rule),
            dict(ffn_k=16, ffn_family="pos0_beacon_branch"),
        ),
        "L18_s3": (
            dict(const_heads={8: mbar}),
            dict(n_const_heads=1),
        ),
        "L23_s3": (
            dict(ffn_group_s=list(range(32)), ffn_rule=dummy_rank2_rule),
            dict(ffn_k=32, ffn_family="piecewise_rank2", ffn_rank=2),
        ),
        "L24_s3": (
            dict(const_heads={6: mbar, 8: mbar}),
            dict(n_const_heads=2),
        ),
        "L02_prev1": (
            dict(prev_heads=[1]),
            dict(n_prev_heads=1),
        ),
        "L11_s3_plus_prev1": (
            dict(prev_heads=[1], ffn_group_s=list(range(16)), ffn_rule=dummy_pos0_rule),
            dict(n_prev_heads=1, ffn_k=16, ffn_family="pos0_beacon_branch"),
        ),
        "L16_prev1": (
            dict(prev_heads=[0]),
            dict(n_prev_heads=1),
        ),
        "L24_s3_plus_diff1": (
            dict(const_heads={6: mbar, 8: mbar}, diff_pairs=[{"h1": 4, "h2": 5, "lam": 0.85, "o_diff": o_diff}]),
            dict(n_const_heads=2, n_diff_pairs=1),
        ),
        "L29_diff1": (
            dict(diff_pairs=[{"h1": 0, "h2": 1, "lam": 0.90, "o_diff": o_diff}]),
            dict(n_diff_pairs=1),
        ),
    }

    layers: dict[str, dict[str, Any]] = {}
    for lname, (kw, ana_kw) in specs.items():
        m = compile_hybrid_block(
            root,
            name=lname,
            weights=base_w,
            seq_len=8,
            n_heads=n_heads,
            n_kv=n_kv,
            storage_dtype=dt,
            overwrite=True,
            **kw,
        )
        hdr_len = struct.unpack_from("<Q", Path(m["safetensors_path"]).read_bytes(), 0)[0]
        payload_bytes = m["safetensors_bytes"] - 8 - hdr_len
        measured_payload_delta = base_payload_bytes - payload_bytes
        expected_payload_delta = analytical_layer_payload_delta_bytes(
            d=d, d_h=d_h, storage_dtype=dt, **ana_kw
        )
        layers[lname] = {
            "delta_safetensors_bytes": base_meta["safetensors_bytes"] - m["safetensors_bytes"],
            "delta_safetensors_payload_bytes": measured_payload_delta,
            "analytical_payload_delta_bytes": expected_payload_delta,
            "analytical_exact_match": measured_payload_delta == expected_payload_delta,
            "delta_safetensors_plus_graph_bytes": base_meta["safetensors_plus_graph_bytes"] - m["safetensors_plus_graph_bytes"],
            "delta_safetensors_plus_aim_src_bytes": base_meta["safetensors_plus_aim_src_bytes"] - m["safetensors_plus_aim_src_bytes"],
            "delta_onnx_bytes": base_meta["onnx_bytes"] - m["onnx_bytes"],
            "delta_graph_only_bytes": m["onnx_graph_only_bytes"] - base_meta["onnx_graph_only_bytes"],
            "delta_nodes": m["n_nodes"] - base_meta["n_nodes"],
            "safetensors_sha256": m["safetensors_sha256"],
            "onnx_sha256": m["onnx_sha256"],
        }

    s3_keys = ("L11_s3", "L18_s3", "L23_s3", "L24_s3")
    exp_keys = ("L02_prev1", "L11_s3_plus_prev1", "L16_prev1", "L18_s3", "L23_s3", "L24_s3_plus_diff1", "L29_diff1")

    def _agg(keys: Sequence[str]) -> dict[str, Any]:
        return {
            "delta_safetensors_bytes": sum(layers[k]["delta_safetensors_bytes"] for k in keys),
            "delta_safetensors_payload_bytes": sum(layers[k]["delta_safetensors_payload_bytes"] for k in keys),
            "analytical_payload_delta_bytes": sum(layers[k]["analytical_payload_delta_bytes"] for k in keys),
            "all_analytical_exact": all(layers[k]["analytical_exact_match"] for k in keys),
            "delta_safetensors_plus_graph_bytes": sum(layers[k]["delta_safetensors_plus_graph_bytes"] for k in keys),
            "delta_safetensors_plus_aim_src_bytes": sum(layers[k]["delta_safetensors_plus_aim_src_bytes"] for k in keys),
            "delta_onnx_bytes": sum(layers[k]["delta_onnx_bytes"] for k in keys),
            "delta_graph_only_bytes": sum(layers[k]["delta_graph_only_bytes"] for k in keys),
            "delta_nodes": sum(layers[k]["delta_nodes"] for k in keys),
        }

    return {
        "format": HYBRID_BLOCK_FORMAT,
        "storage_dtype": dt,
        "dims": {"d": d, "H": H, "n_heads": n_heads, "n_kv": n_kv, "d_h": d_h},
        "baseline_layer": {
            "safetensors_bytes": base_meta["safetensors_bytes"],
            "safetensors_payload_bytes": base_payload_bytes,
            "onnx_graph_only_bytes": base_meta["onnx_graph_only_bytes"],
            "aim_source_bytes": base_meta["aim_source_bytes"],
            "onnx_bytes": base_meta["onnx_bytes"],
            "n_nodes": base_meta["n_nodes"],
        },
        "layers": layers,
        "S3_total": _agg(s3_keys),
        "S_expanded_total": _agg(exp_keys),
    }
