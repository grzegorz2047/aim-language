"""AIM `net` / `net multi` + pure-Python `.safetensors` exporter for frozen `punkt6-ffn-lock 1.3`.

Strictly read-only consumer of `research/punkt6-ffn/` and `aim_lang/net/`.
Requires only Python stdlib + NumPy for `.safetensors` and `.aimdata` wire encoding (zero external
`safetensors`, `onnx`, or `torch` dependencies required for export).

Weight layout conventions:
  - Input SwiGLU weights match `ffn_controls.SwiGLULayerWeights`:
        w_gate: (d, H), w_up: (d, H), w_down: (d, H)  (column j = neuron j)
    Helper `weights_from_proto_layer` adapts `ffn_aim_proto.SwiGLULayer` (gate/up (H, d), down (d, H)).
  - Exported `.safetensors` residual weights use ONNX `x @ W` layout:
        gate_sc: (d, H - k), up_sc: (d, H - k), down_sc: (H - k, d)
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
from typing import Any, Mapping, Sequence

import numpy as np

# Read-only import of SHA-frozen punkt6_ffn modules (caller should set PYTHONDONTWRITEBYTECODE=1).
_PUNKT6_DIR = Path(__file__).resolve().parent
if str(_PUNKT6_DIR) not in sys.path:
    sys.path.insert(0, str(_PUNKT6_DIR))

import ffn_aim_proto as proto  # noqa: E402
import ffn_controls as controls  # noqa: E402


EXPORTER_FORMAT = "punkt6-export 1.0"
EXPECTED_LOCK_FORMAT = "punkt6-ffn-lock 1.3"
VALID_EXPORT_DTYPES = ("F32", "BF16")
VALID_RULE_KINDS = ("constant", "token_table", "rank1_linear", "piecewise_2way")
_SAFETENSORS_ITEMSIZE: dict[str, int] = {
    "F32": 4,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "U16": 2,
    "U8": 1,
}
_SAFETENSORS_TO_AIM_DTYPE: dict[str, str] = {
    "F32": "f32",
    "BF16": "bf16",
    "I64": "i64",
    "I32": "i32",
    "U16": "u16",
    "U8": "u8",
}
_SAFETENSORS_TO_PROTO_DTYPE: dict[str, str] = {"F32": "fp32", "BF16": "bf16"}
_RESERVED_IDENTS = {
    "opset", "ir", "weights", "weight", "sha256", "graph", "from", "net", "let", "return",
}


# ---------------------------------------------------------------------------
# Strict validation helpers
# ---------------------------------------------------------------------------

def _check_ascii_ident(name: str) -> str:
    if not isinstance(name, str) or name in _RESERVED_IDENTS or re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_]*", name
    ) is None:
        raise ValueError(f"Invalid ASCII AIM identifier: {name!r}.")
    return name


def _validate_sorted_unique_group(group_s: Sequence[int] | np.ndarray, H: int) -> np.ndarray:
    """Strictly validate that `group_s` contains sorted, unique, in-range integers."""
    arr = proto._as_strict_int64_array(group_s, "group_s", require_1d=True)
    if arr.size > 0:
        if np.any(arr < 0) or np.any(arr >= H):
            raise ValueError(f"group_s indices out of range [0, {H - 1}].")
        if arr.size > 1:
            diffs = np.diff(arr)
            if np.any(diffs == 0):
                raise ValueError("group_s must not contain duplicate indices.")
            if np.any(diffs < 0):
                raise ValueError("group_s must be strictly sorted in ascending order.")
    return arr


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _require_finite_float_array(arr: np.ndarray, label: str, dt_tag: str = "F32") -> np.ndarray:
    """Reject NaN/Inf AND values that overflow to Inf upon float32/BF16 casting."""
    a64 = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(a64)):
        raise ValueError(f"Non-finite values in {label}.")
    with np.errstate(over="ignore", invalid="ignore"):
        a32 = a64.astype(np.float32)
    if not np.all(np.isfinite(a32)):
        raise ValueError(f"Float32 overflow/non-finite values in {label}.")
    if dt_tag == "BF16":
        dec = bf16_bits_to_f32(f32_to_bf16_bits(a32))
        if not np.all(np.isfinite(dec)):
            raise ValueError(f"BF16 overflow/non-finite values in {label}.")
    return a64


def _pb_varint(n: int) -> bytes:
    if n < 0:
        n &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_field_varint(field_num: int, val: int) -> bytes:
    return _pb_varint((field_num << 3) | 0) + _pb_varint(val)


def _pb_field_bytes(field_num: int, data: bytes) -> bytes:
    return _pb_varint((field_num << 3) | 2) + _pb_varint(len(data)) + data


_SAFETENSORS_TO_ONNX_DT: dict[str, int] = {
    "F32": 1,    # TensorProto.FLOAT
    "I64": 7,    # TensorProto.INT64
    "BF16": 16,  # TensorProto.BFLOAT16
}


def serialize_aimdata(
    graph_name: str,
    tensors: Mapping[str, tuple[str, np.ndarray]],
    *,
    opset: int = 17,
    ir_version: int = 8,
) -> tuple[bytes, str]:
    """Serialize a real ONNX `.aimdata` initializer container in deterministic pure-Python Protobuf.

    Preserves caller insertion order so initializers align 1-to-1 with `.multi.aim` weight declarations.
    """
    init_chunks: list[bytes] = []
    for name in tensors.keys():
        dt_tag, arr = tensors[name]
        if dt_tag not in _SAFETENSORS_TO_ONNX_DT:
            raise ValueError(f"Unsupported .aimdata dtype {dt_tag!r} for {name!r}.")
        raw_bytes, shape = _encode_tensor_bytes(dt_tag, np.asarray(arr))
        t_parts: list[bytes] = []
        for dim in shape:
            t_parts.append(_pb_field_varint(1, int(dim)))            # TensorProto.dims
        t_parts.append(_pb_field_varint(2, _SAFETENSORS_TO_ONNX_DT[dt_tag]))  # TensorProto.data_type
        t_parts.append(_pb_field_bytes(8, name.encode("utf-8")))     # TensorProto.name
        t_parts.append(_pb_field_bytes(9, raw_bytes))                # TensorProto.raw_data
        init_chunks.append(_pb_field_bytes(5, b"".join(t_parts)))    # GraphProto.initializer

    graph_msg = _pb_field_bytes(2, graph_name.encode("utf-8")) + b"".join(init_chunks)
    opset_msg = _pb_field_bytes(1, b"") + _pb_field_varint(2, int(opset))
    model_msg = (
        _pb_field_varint(1, int(ir_version))
        + _pb_field_bytes(7, graph_msg)
        + _pb_field_bytes(8, opset_msg)
    )
    return model_msg, _sha256_hex(model_msg)


# ---------------------------------------------------------------------------
# Bit-exact FP32 <-> BF16 conversion (round-to-nearest-even)
# ---------------------------------------------------------------------------

def f32_to_bf16_bits(arr: np.ndarray) -> np.ndarray:
    """Convert float32 array to BF16 uint16 words using IEEE round-to-nearest-even."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7F800000) == np.uint32(0x7F800000)) & (
        (u32 & np.uint32(0x007FFFFF)) != np.uint32(0)
    )
    # RNE rounding bias: 0x7FFF + LSB of upper 16 bits.
    rounding_bias = np.uint32(0x00007FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    # Preserve quiet NaN bit when rounding a NaN payload.
    nan_word = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_word, rounded)


def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    """Decode BF16 uint16 words to exact float32 values."""
    u16 = np.ascontiguousarray(bits, dtype=np.uint16)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _encode_tensor_bytes(dtype: str, arr: np.ndarray) -> tuple[bytes, tuple[int, ...]]:
    if dtype not in _SAFETENSORS_ITEMSIZE:
        raise ValueError(f"Unsupported safetensors dtype {dtype!r}.")
    if dtype == "BF16":
        if arr.dtype == np.uint16:
            enc = np.ascontiguousarray(arr, dtype="<u2")
        else:
            enc = np.ascontiguousarray(f32_to_bf16_bits(arr), dtype="<u2")
    elif dtype == "F32":
        enc = np.ascontiguousarray(arr, dtype="<f4")
    elif dtype == "I64":
        enc = np.ascontiguousarray(arr, dtype="<i8")
    elif dtype == "I32":
        enc = np.ascontiguousarray(arr, dtype="<i4")
    elif dtype == "U16":
        enc = np.ascontiguousarray(arr, dtype="<u2")
    else:
        enc = np.ascontiguousarray(arr, dtype="<u1")
    return enc.tobytes(order="C"), tuple(int(s) for s in enc.shape)


def _decode_tensor_bytes(dtype: str, raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    np_dt = {
        "F32": "<f4",
        "BF16": "<u2",
        "I64": "<i8",
        "I32": "<i4",
        "U16": "<u2",
        "U8": "<u1",
    }[dtype]
    return np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()


# ---------------------------------------------------------------------------
# Pure-Python deterministic .safetensors writer & reader
# ---------------------------------------------------------------------------

def serialize_safetensors(
    tensors: Mapping[str, tuple[str, np.ndarray]],
    metadata: Mapping[str, str] | None = None,
) -> tuple[bytes, str, dict[str, Any]]:
    """Serialize tensors to bit-reproducible `.safetensors` bytes (sorted JSON header, 8B pad)."""
    if not tensors:
        raise ValueError("Cannot serialize empty safetensors archive.")
    header: dict[str, Any] = {}
    if metadata is not None:
        clean_meta: dict[str, str] = {}
        for k in sorted(metadata.keys()):
            v = metadata[k]
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError("safetensors __metadata__ entries must be str -> str.")
            clean_meta[k] = v
        header["__metadata__"] = clean_meta

    payload_parts: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        if not isinstance(name, str) or not name or name == "__metadata__":
            raise ValueError(f"Invalid safetensors tensor name: {name!r}.")
        dtype, arr = tensors[name]
        raw, shape = _encode_tensor_bytes(dtype, np.asarray(arr))
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, end],
        }
        payload_parts.append(raw)
        offset = end

    header_bytes = json.dumps(
        header, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    blob = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(payload_parts)
    return blob, _sha256_hex(blob), header


def write_safetensors(
    path: str | Path,
    tensors: Mapping[str, tuple[str, np.ndarray]],
    metadata: Mapping[str, str] | None = None,
) -> tuple[str, int, dict[str, Any]]:
    blob, sha, header = serialize_safetensors(tensors, metadata=metadata)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    return sha, len(blob), header


def read_safetensors(
    source: bytes | bytearray | str | Path,
) -> tuple[dict[str, Any], dict[str, tuple[str, np.ndarray]]]:
    """Read and strictly validate a `.safetensors` buffer or file."""
    data = Path(source).read_bytes() if isinstance(source, (str, Path)) else bytes(source)
    if len(data) < 8:
        raise ValueError("Truncated safetensors: fewer than 8 header-length bytes.")
    header_len = struct.unpack_from("<Q", data, 0)[0]
    if 8 + header_len > len(data):
        raise ValueError("Truncated safetensors: header_len exceeds file size.")
    raw_header = data[8 : 8 + header_len]
    try:
        header = json.loads(raw_header.decode("utf-8"))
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
                raise ValueError("safetensors __metadata__ must map str -> str.")
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"Tensor entry {name!r} must be an object.")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if dtype not in _SAFETENSORS_ITEMSIZE:
            raise ValueError(f"Unsupported dtype {dtype!r} for tensor {name!r}.")
        if (
            not isinstance(shape, list)
            or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in shape)
        ):
            raise ValueError(f"Invalid shape {shape!r} for tensor {name!r}.")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(o, bool) or not isinstance(o, int) or o < 0 for o in offsets)
        ):
            raise ValueError(f"Invalid data_offsets {offsets!r} for tensor {name!r}.")
        start, end = offsets
        expected_nbytes = int(math.prod(shape)) * _SAFETENSORS_ITEMSIZE[dtype]
        if end < start or end > len(payload) or (end - start) != expected_nbytes:
            raise ValueError(
                f"Offset/length mismatch for tensor {name!r}: [{start}, {end}] vs expected {expected_nbytes} B."
            )
        spans.append((start, end, name))
        tensors[name] = (dtype, _decode_tensor_bytes(dtype, payload[start:end], tuple(shape)))

    # Strict non-overlap and contiguous payload coverage check.
    spans.sort()
    cursor = 0
    for start, end, name in spans:
        if start != cursor:
            raise ValueError(
                f"Non-contiguous or overlapping safetensors offset for {name!r}: "
                f"expected {cursor}, got {start}."
            )
        cursor = end
    if cursor != len(payload):
        raise ValueError(f"Trailing unreferenced bytes in safetensors payload ({len(payload) - cursor} B).")
    return header, tensors


# ---------------------------------------------------------------------------
# Compact O(log m) sorted token ID -> tok_idx mapper
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SortedTokenMapper:
    """Compact sorted-array token mapper (`searchsorted`, O(log m)) with explicit fallback."""

    sorted_ids: np.ndarray   # (m,) strictly ascending unique int64 raw token IDs
    fallback_idx: int = 0
    vocab_size: int | None = None

    def __post_init__(self) -> None:
        ids = proto._as_strict_int64_array(self.sorted_ids, "sorted_ids", require_1d=True)
        if ids.size > 1 and np.any(np.diff(ids) <= 0):
            raise ValueError("sorted_ids must be strictly ascending and unique.")
        if isinstance(self.fallback_idx, (bool, np.bool_)) or not isinstance(
            self.fallback_idx, (int, np.integer)
        ):
            raise ValueError("fallback_idx must be an integer.")
        if self.fallback_idx < 0 or self.fallback_idx > ids.size:
            raise ValueError(f"fallback_idx={self.fallback_idx} out of [0, {ids.size}].")
        if self.vocab_size is not None and (
            isinstance(self.vocab_size, (bool, np.bool_))
            or not isinstance(self.vocab_size, (int, np.integer))
            or self.vocab_size <= 0
        ):
            raise ValueError("vocab_size must be a positive integer or None.")
        object.__setattr__(self, "sorted_ids", ids)

    @property
    def m(self) -> int:
        return int(self.sorted_ids.size)

    def map_ids(self, raw_ids: Sequence[int] | np.ndarray, *, reject_oov: bool = False) -> np.ndarray:
        """Map raw token IDs to `[0..m]` row indices via `np.searchsorted` (O(log m))."""
        raw = proto._as_strict_int64_array(raw_ids, "raw_ids", require_1d=False)
        if reject_oov and self.vocab_size is not None:
            if np.any(raw < 0) or np.any(raw >= self.vocab_size):
                raise ValueError(f"OOV token ID outside [0, {self.vocab_size - 1}].")
        if self.m == 0:
            return np.full(raw.shape, self.fallback_idx, dtype=np.int64)
        flat = raw.ravel()
        pos = np.searchsorted(self.sorted_ids, flat)
        in_bounds = pos < self.m
        safe_pos = np.where(in_bounds, pos, 0)
        hit = in_bounds & (self.sorted_ids[safe_pos] == flat)
        # Skip fallback_idx so active rows never collide with fallback row.
        fb = int(self.fallback_idx)
        active_row = np.where(safe_pos < fb, safe_pos, safe_pos + 1)
        out = np.where(hit, active_row, fb).astype(np.int64)
        return out.reshape(raw.shape)


# ---------------------------------------------------------------------------
# Compensated FP32 split summation (Knuth TwoSum + Neumaier dot product)
# ---------------------------------------------------------------------------

def two_sum_f32(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Knuth error-free transformation (s, e) in FP32 such that a + b == s + e exactly."""
    af = np.asarray(a, dtype=np.float32)
    bf = np.asarray(b, dtype=np.float32)
    s = np.float32(0.0) + (af + bf)
    s = s.astype(np.float32)
    bb = (s - af).astype(np.float32)
    e = ((af - (s - bb).astype(np.float32)).astype(np.float32) + (bf - bb).astype(np.float32)).astype(np.float32)
    return s, e


def neumaier_matmul_f32(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Neumaier-compensated FP32 matmul (M, K) @ (K, N) -> (sum_f32, corr_f32)."""
    af = np.asarray(a, dtype=np.float32)
    bf = np.asarray(b, dtype=np.float32)
    if af.ndim != 2 or bf.ndim != 2 or af.shape[1] != bf.shape[0]:
        raise ValueError(f"Incompatible shapes for neumaier_matmul_f32: {af.shape} @ {bf.shape}.")
    m, k = af.shape
    n = bf.shape[1]
    s = np.zeros((m, n), dtype=np.float32)
    c = np.zeros((m, n), dtype=np.float32)
    for j in range(k):
        t = (af[:, j : j + 1] * bf[j : j + 1, :]).astype(np.float32)
        nxt = (s + t).astype(np.float32)
        use_s = np.abs(s) >= np.abs(t)
        delta = np.where(
            use_s,
            ((s - nxt).astype(np.float32) + t).astype(np.float32),
            ((t - nxt).astype(np.float32) + s).astype(np.float32),
        ).astype(np.float32)
        c = (c + delta).astype(np.float32)
        s = nxt
    return s, c


def compensated_split_eval_f32(
    x: np.ndarray,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    group_s: Sequence[int] | np.ndarray,
    f_s_out: np.ndarray,
) -> dict[str, Any]:
    """Compare naive FP32 split sum vs TwoSum/Neumaier compensated sum against FP64 full MLP."""
    d, H = w_gate.shape
    s_idx = _validate_sorted_unique_group(group_s, H)
    mask = np.ones(H, dtype=bool)
    mask[s_idx] = False
    c_idx = np.nonzero(mask)[0]

    xb32 = np.asarray(x, dtype=np.float32)
    if xb32.ndim == 1:
        xb32 = xb32[None, :]
    xb64 = xb32.astype(np.float64)
    f32 = np.asarray(f_s_out, dtype=np.float32)
    if f32.ndim == 1:
        f32 = f32[None, :]
    if f32.shape != xb32.shape:
        raise ValueError(f"f_s_out shape {f32.shape} != expected {xb32.shape}.")

    # Full FP64 reference
    g64 = xb64 @ w_gate.astype(np.float64)
    u64 = xb64 @ w_up.astype(np.float64)
    h64 = proto._silu(g64) * u64
    y_ref64 = h64 @ w_down.astype(np.float64).T
    y_ref32 = y_ref64.astype(np.float32)

    # Full FP32 reference
    g32 = xb32 @ w_gate.astype(np.float32)
    u32 = xb32 @ w_up.astype(np.float32)
    h32 = proto._silu(g32) * u32
    y_full32 = (h32 @ w_down.astype(np.float32).T).astype(np.float32)

    # Residual S^c forward in FP32
    g_sc = xb32 @ w_gate[:, c_idx].astype(np.float32)
    u_sc = xb32 @ w_up[:, c_idx].astype(np.float32)
    h_sc = proto._silu(g_sc) * u_sc
    down_sc = w_down[:, c_idx].astype(np.float32).T  # (H - k, d)
    y_sc_naive = (h_sc @ down_sc).astype(np.float32)
    y_sc_s, y_sc_c = neumaier_matmul_f32(h_sc, down_sc)

    naive_sum = (y_sc_naive + f32).astype(np.float32)
    twosum_s, twosum_e = two_sum_f32(y_sc_naive, f32)
    # Compensated FP32 pair (s, e) evaluated in FP64 only for measurement against ref64
    twosum_pair_f64 = twosum_s.astype(np.float64) + twosum_e.astype(np.float64)
    neumaier_total_s, neumaier_total_e = two_sum_f32(y_sc_s, f32)
    neumaier_pair_f64 = (
        neumaier_total_s.astype(np.float64)
        + neumaier_total_e.astype(np.float64)
        + y_sc_c.astype(np.float64)
    )
    neumaier_rounded_f32 = (neumaier_total_s + (neumaier_total_e + y_sc_c).astype(np.float32)).astype(np.float32)

    def _stats(cand: np.ndarray, ref64: np.ndarray) -> dict[str, Any]:
        diff = cand.astype(np.float64) - ref64
        ref_norm = float(np.linalg.norm(ref64))
        diff_norm = float(np.linalg.norm(diff))
        rel_l2 = (diff_norm / ref_norm) if ref_norm > 0.0 else (0.0 if diff_norm == 0.0 else float("inf"))
        return {
            "max_abs": float(np.max(np.abs(diff))),
            "rms": float(np.sqrt(np.mean(diff * diff))),
            "rel_l2": float(rel_l2),
            "max_ulp_vs_ref32": proto._max_ulp_diff_f32(cand.astype(np.float32), y_ref32),
        }

    return {
        "y_naive_f32": naive_sum,
        "y_twosum_s_f32": twosum_s,
        "y_twosum_e_f32": twosum_e,
        "y_neumaier_f32": neumaier_rounded_f32,
        "metrics_vs_fp64_full": {
            "full_fp32": _stats(y_full32, y_ref64),
            "naive_split_f32": _stats(naive_sum, y_ref64),
            "twosum_pair_exact": _stats(twosum_pair_f64, y_ref64),
            "neumaier_split_f32": _stats(neumaier_rounded_f32, y_ref64),
            "neumaier_pair_exact": _stats(neumaier_pair_f64, y_ref64),
        },
        "twosum_max_abs_err_term": float(np.max(np.abs(twosum_e))),
    }


# ---------------------------------------------------------------------------
# Rule normalization & weight adapter
# ---------------------------------------------------------------------------

def weights_from_proto_layer(layer: proto.SwiGLULayer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert `ffn_aim_proto.SwiGLULayer` to `(w_gate, w_up, w_down)` of shape `(d, H)`."""
    return (
        np.ascontiguousarray(layer.gate.T),
        np.ascontiguousarray(layer.up.T),
        np.ascontiguousarray(layer.down),
    )


def _normalize_rule(rule: Mapping[str, Any], d: int) -> tuple[str, dict[str, Any]]:
    """Normalize rule dict from `punkt6-ffn-lock 1.3` or explicit exporter dict."""
    fam = str(rule.get("family", ""))
    if fam in ("constant", "constant_mean"):
        mu = np.asarray(rule["mu"], dtype=np.float64)
        if mu.shape != (d,):
            raise ValueError(f"constant mu shape {mu.shape} != ({d},).")
        return "constant", {"mu": mu}

    if fam in ("token_table", "token_lookup"):
        tbl_tokens = proto._as_strict_int64_array(rule["table_tokens"], "table_tokens", require_1d=True)
        if np.unique(tbl_tokens).size != tbl_tokens.size:
            raise ValueError("table_tokens must not contain duplicates.")
        default_vec = np.asarray(rule["default_vec"], dtype=np.float64)
        if default_vec.shape != (d,):
            raise ValueError(f"default_vec shape {default_vec.shape} != ({d},).")
        tbl_vecs = np.asarray(rule["table_vecs"], dtype=np.float64)
        if tbl_vecs.shape != (tbl_tokens.size, d):
            raise ValueError(f"table_vecs shape {tbl_vecs.shape} != ({tbl_tokens.size}, {d}).")
        order = np.argsort(tbl_tokens)
        sorted_ids = tbl_tokens[order]
        sorted_vecs = tbl_vecs[order]
        vocab_size = rule.get("vocab_size")
        if vocab_size is not None:
            vocab_size = int(vocab_size)
        return "token_table", {
            "sorted_ids": sorted_ids,
            "table_vecs": sorted_vecs,
            "default_vec": default_vec,
            "vocab_size": vocab_size,
        }

    if fam == "rank1_linear":
        w = np.asarray(rule["w"], dtype=np.float64)
        v = np.asarray(rule["v"], dtype=np.float64)
        b = np.asarray(rule.get("b", np.zeros(d, dtype=np.float64)), dtype=np.float64)
        c = float(rule.get("c", 0.0))
        if w.shape != (d,) or v.shape != (d,) or b.shape != (d,):
            raise ValueError("rank1_linear requires w, v, b of shape (d,).")
        if not math.isfinite(c):
            raise ValueError("rank1_linear c must be finite.")
        return "rank1_linear", {"w": w, "v": v, "b": b, "c": c}

    if fam in ("piecewise_2way", "threshold_rank1"):
        u = np.asarray(rule["u"], dtype=np.float64)
        tau = float(rule["tau"])
        mu_lo = np.asarray(rule["mu_lo"], dtype=np.float64)
        mu_hi = np.asarray(rule["mu_hi"], dtype=np.float64)
        w_hi = np.asarray(rule["w_hi"], dtype=np.float64)
        v_hi = np.asarray(rule["v_hi"], dtype=np.float64)
        for nm, vec in (("u", u), ("mu_lo", mu_lo), ("mu_hi", mu_hi), ("w_hi", w_hi), ("v_hi", v_hi)):
            if vec.shape != (d,):
                raise ValueError(f"piecewise_2way {nm} shape {vec.shape} != ({d},).")
        if not math.isfinite(tau):
            raise ValueError("piecewise_2way tau must be finite.")
        if "x_hi_mean" in rule:
            x_hi_mean = np.asarray(rule["x_hi_mean"], dtype=np.float64)
            if x_hi_mean.shape != (d,):
                raise ValueError(f"x_hi_mean shape {x_hi_mean.shape} != ({d},).")
            c_hi = -float(x_hi_mean @ w_hi)
        else:
            c_hi = float(rule.get("c_hi", 0.0))
        if not math.isfinite(c_hi):
            raise ValueError("piecewise_2way c_hi must be finite.")
        return "piecewise_2way", {
            "u": u,
            "tau": tau,
            "mu_lo": mu_lo,
            "mu_hi": mu_hi,
            "w_hi": w_hi,
            "v_hi": v_hi,
            "c_hi": c_hi,
        }

    raise ValueError(f"Unsupported rule family {fam!r}; expected one of {VALID_RULE_KINDS} or lock alias.")


def eval_normalized_rule(
    kind: str,
    norm_rule: Mapping[str, Any],
    x_norm: np.ndarray,
    tok_ids: np.ndarray | None = None,
    *,
    dtype: np.dtype | str = np.float32,
) -> np.ndarray:
    """Evaluate normalized rule in target dtype (matches emitted AIM programs)."""
    dt = np.dtype(dtype)
    xb = np.asarray(x_norm, dtype=dt)
    was_1d = xb.ndim == 1
    if was_1d:
        xb = xb[None, :]
    n, d = xb.shape
    if kind == "constant":
        mu = norm_rule["mu"].astype(dt)
        out = np.broadcast_to(mu, (n, d)).copy()
    elif kind == "token_table":
        if tok_ids is None:
            raise ValueError("token_table evaluation requires tok_ids.")
        mapper = SortedTokenMapper(
            sorted_ids=norm_rule["sorted_ids"],
            fallback_idx=0,
            vocab_size=norm_rule.get("vocab_size"),
        )
        rows = mapper.map_ids(tok_ids).reshape(n)
        tbl = np.vstack([norm_rule["default_vec"][None, :], norm_rule["table_vecs"]]).astype(dt)
        out = tbl[rows]
    elif kind == "rank1_linear":
        w = norm_rule["w"].astype(dt)
        v = norm_rule["v"].astype(dt)
        b = norm_rule["b"].astype(dt)
        c = dt.type(norm_rule["c"])
        out = ((xb @ w + c)[:, None] * v[None, :] + b[None, :]).astype(dt)
    elif kind == "piecewise_2way":
        u = norm_rule["u"].astype(dt)
        tau = dt.type(norm_rule["tau"])
        mu_lo = norm_rule["mu_lo"].astype(dt)
        mu_hi = norm_rule["mu_hi"].astype(dt)
        w_hi = norm_rule["w_hi"].astype(dt)
        v_hi = norm_rule["v_hi"].astype(dt)
        c_hi = dt.type(norm_rule["c_hi"])
        hi = (xb @ u) > tau
        out = np.broadcast_to(mu_lo, (n, d)).copy()
        if np.any(hi):
            coeff = (xb[hi] @ w_hi + c_hi)[:, None]
            out[hi] = (coeff * v_hi[None, :] + mu_hi[None, :]).astype(dt)
    else:
        raise ValueError(f"Unknown normalized kind {kind!r}.")
    return out[0] if was_1d else out


# ---------------------------------------------------------------------------
# AIM `net` and `net multi` emitters
# ---------------------------------------------------------------------------

def _emit_aim_net_source(
    name: str,
    safetensors_file: str,
    safetensors_sha256: str,
    d: int,
    h_sc: int,
    kind: str,
    norm_rule: Mapping[str, Any],
    *,
    seq_len: int = 1,
    opset: int = 17,
    ir_version: int = 8,
) -> str:
    """Emit standard AIM `net` source (parses with `aim_lang.net.syntax.parse_net`,
    or `origin/claude/net-warunek` `parse_net` for `piecewise_2way`).
    """
    _check_ascii_ident(name)
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1.")

    weight_lines = [
        f"weight gate_sc: [f32; {d}, {h_sc}]",
        f"weight up_sc: [f32; {d}, {h_sc}]",
        f"weight down_sc: [f32; {h_sc}, {d}]",
    ]
    core_lines = [
        "    let g_sc = x @ gate_sc",
        "    let sg_sc = sigmoid(g_sc)",
        "    let silu_sc = g_sc * sg_sc",
        "    let u_sc = x @ up_sc",
        "    let h_sc = silu_sc * u_sc",
        "    let y_sc = h_sc @ down_sc",
    ]

    if kind == "constant":
        weight_lines.append(f"weight f_mu: [f32; 1, {d}]")
        sig = f"net {name}(x: [f32; {seq_len}, {d}]) -> [f32; {seq_len}, {d}] {{"
        body = [*core_lines, "    let y_total = y_sc + f_mu", "    return y_total"]
    elif kind == "rank1_linear":
        c_lit = proto._fmt_float(norm_rule["c"])
        weight_lines += [
            f"weight f_w: [f32; {d}, 1]",
            f"weight f_v: [f32; 1, {d}]",
            f"weight f_b: [f32; 1, {d}]",
        ]
        sig = f"net {name}(x: [f32; {seq_len}, {d}]) -> [f32; {seq_len}, {d}] {{"
        body = [
            *core_lines,
            "    let f_lin = x @ f_w",
            f"    let f_c = vector_f32(values=[{c_lit}])",
            "    let f_shift = f_lin + f_c",
            "    let f_scaled = f_shift * f_v",
            "    let y_s = f_scaled + f_b",
            "    let y_total = y_sc + y_s",
            "    return y_total",
        ]
    elif kind == "piecewise_2way":
        if seq_len != 1:
            raise ValueError(
                "piecewise_2way with `claude/net-warunek` `if` is scalar-per-call (seq_len=1 only); "
                "use emit_aim_multi for token-parallel seq_len > 1."
            )
        tau_lit = proto._fmt_float(norm_rule["tau"])
        c_lit = proto._fmt_float(norm_rule["c_hi"])
        weight_lines += [
            f"weight f_u: [f32; {d}, 1]",
            f"weight f_mu_lo: [f32; 1, {d}]",
            f"weight f_mu_hi: [f32; 1, {d}]",
            f"weight f_w_hi: [f32; {d}, 1]",
            f"weight f_v_hi: [f32; 1, {d}]",
        ]
        sig = f"net {name}(x: [f32; 1, {d}]) -> [f32; 1, {d}] {{"
        body = [
            *core_lines,
            "    let gate_proj = x @ f_u",
            "    let gate_score = reducemax(gate_proj, axes=[1], keepdims=0)",
            f"    let gate_tau = vector_f32(values=[{tau_lit}])",
            f"    let f_c_hi = vector_f32(values=[{c_lit}])",
            "    let y_s = if gate_score > gate_tau {",
            "        let f_lin = x @ f_w_hi",
            "        let f_shift = f_lin + f_c_hi",
            "        let f_scaled = f_shift * f_v_hi",
            "        f_scaled + f_mu_hi",
            "    } else {",
            "        f_mu_lo",
            "    }",
            "    let y_total = y_sc + y_s",
            "    return y_total",
        ]
    elif kind == "token_table":
        m_rows = int(norm_rule["sorted_ids"].size) + 1
        weight_lines.append(f"weight f_tok_table: [f32; {m_rows}, {d}]")
        # Standard single-input `net` emits standalone lookup sub-net (`gather`).
        sig = f"net {name}(tok_idx: [i64; {seq_len}]) -> [f32; {seq_len}, {d}] {{"
        weight_lines = [f"weight f_tok_table: [f32; {m_rows}, {d}]"]
        body = [
            "    let y_s = gather(f_tok_table, tok_idx, axis=0)",
            "    return y_s",
        ]
    else:
        raise ValueError(f"Unsupported kind {kind!r}.")

    return "\n".join([
        f"opset {opset} ir {ir_version}",
        "",
        f'weights "{safetensors_file}" sha256 "{safetensors_sha256}"',
        *weight_lines,
        "",
        sig,
        *body,
        "}",
        "",
    ])


def _emit_aim_multi_source(
    name: str,
    aimdata_file: str,
    aimdata_sha256: str,
    d: int,
    h_sc: int,
    kind: str,
    norm_rule: Mapping[str, Any],
    *,
    storage_dtype: str = "F32",
    seq_len: int = 1,
    opset: int = 17,
    ir_version: int = 8,
) -> str:
    """Emit AIM `net multi` source matching `aim_lang/net/multi.py` grammar.

    Exposes 3 outputs `(y_total, y_sc, y_s)` for diagnostic split verification and runs
    token-parallel across arbitrary `seq_len` (uses `Where(Greater(...), ...)` for `piecewise_2way`
    and in-graph `Equal`/`ArgMax`/`Gather` raw token-ID mapping for `token_table`).
    When `storage_dtype == "BF16"`, declares `bf16` weights and inserts `Cast(..., to=1)` to `f32`.
    """
    _check_ascii_ident(name)
    is_bf16 = storage_dtype.upper() == "BF16"
    w_aim_dt = "bf16" if is_bf16 else "f32"

    weight_lines = [
        f"weight gate_sc: [{w_aim_dt}; {d}, {h_sc}]",
        f"weight up_sc: [{w_aim_dt}; {d}, {h_sc}]",
        f"weight down_sc: [{w_aim_dt}; {h_sc}, {d}]",
    ]
    cast_core = (
        [
            "    let gate_sc_f = Cast(gate_sc, to=1)",
            "    let up_sc_f = Cast(up_sc, to=1)",
            "    let down_sc_f = Cast(down_sc, to=1)",
        ]
        if is_bf16
        else []
    )
    g_w = "gate_sc_f" if is_bf16 else "gate_sc"
    u_w = "up_sc_f" if is_bf16 else "up_sc"
    d_w = "down_sc_f" if is_bf16 else "down_sc"
    core_lines = [
        *cast_core,
        f"    let g_sc = MatMul(x, {g_w})",
        "    let sg_sc = Sigmoid(g_sc)",
        "    let silu_sc = Mul(g_sc, sg_sc)",
        f"    let u_sc = MatMul(x, {u_w})",
        "    let h_sc = Mul(silu_sc, u_sc)",
        f"    let y_sc = MatMul(h_sc, {d_w})",
    ]
    inputs = [f"    x: [f32; {seq_len}, {d}]"]

    def _wref(wname: str) -> tuple[list[str], str]:
        if is_bf16:
            return [f"    let {wname}_f = Cast({wname}, to=1)"], f"{wname}_f"
        return [], wname

    if kind == "constant":
        weight_lines.append(f"weight f_mu: [{w_aim_dt}; 1, {d}]")
        c_lines, mu_ref = _wref("f_mu")
        f_lines = [
            *c_lines,
            f"    let target_shape = Constant(value=i64 [{seq_len}, {d}])",
            f"    let y_s = Expand({mu_ref}, target_shape)",
        ]
    elif kind == "token_table":
        m = int(norm_rule["sorted_ids"].size)
        m_rows = m + 1
        weight_lines.append(f"weight f_tok_table: [{w_aim_dt}; {m_rows}, {d}]")
        c_lines, tbl_ref = _wref("f_tok_table")
        inputs.append(f"    tok_id: [i64; {seq_len}]")
        if m == 0:
            f_lines = [
                *c_lines,
                f"    let zero_idx = Constant(value=i64 {[0] * seq_len})",
                f"    let y_s = Gather({tbl_ref}, zero_idx, axis=0)",
            ]
        else:
            weight_lines.append(f"weight f_tok_sorted_ids: [i64; 1, {m}]")
            f_lines = [
                *c_lines,
                "    let ax_1 = Constant(value=i64 [1])",
                "    let tok_col = Unsqueeze(tok_id, ax_1)",
                "    let hit_mat = Equal(tok_col, f_tok_sorted_ids)",
                "    let hit_i64 = Cast(hit_mat, to=7)",
                "    let any_hit = ReduceMax(hit_i64, axes=[1], keepdims=0)",
                "    let match_pos = ArgMax(hit_i64, axis=1, keepdims=0)",
                "    let one_i64 = Constant(value=i64 1)",
                "    let match_row = Add(match_pos, one_i64)",
                "    let tok_idx = Mul(any_hit, match_row)",
                f"    let y_s = Gather({tbl_ref}, tok_idx, axis=0)",
            ]
    elif kind == "rank1_linear":
        c_lit = proto._fmt_float(norm_rule["c"])
        weight_lines += [
            f"weight f_w: [{w_aim_dt}; {d}, 1]",
            f"weight f_v: [{w_aim_dt}; 1, {d}]",
            f"weight f_b: [{w_aim_dt}; 1, {d}]",
        ]
        cw, fw = _wref("f_w")
        cv, fv = _wref("f_v")
        cb, fb = _wref("f_b")
        f_lines = [
            *cw, *cv, *cb,
            f"    let f_lin = MatMul(x, {fw})",
            f"    let f_c = Constant(value=f32 [{c_lit}])",
            "    let f_shift = Add(f_lin, f_c)",
            f"    let f_scaled = Mul(f_shift, {fv})",
            f"    let y_s = Add(f_scaled, {fb})",
        ]
    elif kind == "piecewise_2way":
        tau_lit = proto._fmt_float(norm_rule["tau"])
        c_lit = proto._fmt_float(norm_rule["c_hi"])
        weight_lines += [
            f"weight f_u: [{w_aim_dt}; {d}, 1]",
            f"weight f_mu_lo: [{w_aim_dt}; 1, {d}]",
            f"weight f_mu_hi: [{w_aim_dt}; 1, {d}]",
            f"weight f_w_hi: [{w_aim_dt}; {d}, 1]",
            f"weight f_v_hi: [{w_aim_dt}; 1, {d}]",
        ]
        cu, fu = _wref("f_u")
        cl, fl = _wref("f_mu_lo")
        ch, fh = _wref("f_mu_hi")
        cwh, fwh = _wref("f_w_hi")
        cvh, fvh = _wref("f_v_hi")
        f_lines = [
            *cu, *cl, *ch, *cwh, *cvh,
            f"    let gate_proj = MatMul(x, {fu})",
            f"    let gate_tau = Constant(value=f32 [{tau_lit}])",
            "    let cond = Greater(gate_proj, gate_tau)",
            f"    let f_lin = MatMul(x, {fwh})",
            f"    let f_c_hi = Constant(value=f32 [{c_lit}])",
            "    let f_shift = Add(f_lin, f_c_hi)",
            f"    let f_scaled = Mul(f_shift, {fvh})",
            f"    let y_hi = Add(f_scaled, {fh})",
            f"    let y_s = Where(cond, y_hi, {fl})",
        ]
    else:
        raise ValueError(f"Unsupported kind {kind!r}.")

    return "\n".join([
        f"opset {opset} ir {ir_version} multi",
        f'weights "{aimdata_file}" sha256 "{aimdata_sha256}"',
        *weight_lines,
        "",
        f"net {name}(",
        ",\n".join(inputs),
        ") -> (",
        f"    [f32; {seq_len}, {d}],",
        f"    [f32; {seq_len}, {d}],",
        f"    [f32; {seq_len}, {d}]",
        ") {",
        *core_lines,
        *f_lines,
        "    let y_total = Add(y_sc, y_s)",
        "    return (y_total, y_sc, y_s)",
        "}",
        "",
    ])


# ---------------------------------------------------------------------------
# Main exporter entry points
# ---------------------------------------------------------------------------

def _verify_lock_integrity(lock: Mapping[str, Any]) -> None:
    if lock.get("format") != EXPECTED_LOCK_FORMAT:
        raise ValueError(
            f"Expected lock format {EXPECTED_LOCK_FORMAT!r}, got {lock.get('format')!r}."
        )
    if "frozen_params" not in lock or "params_sha256" not in lock or "plan_sha256" not in lock:
        raise ValueError("Lock dict missing frozen_params, params_sha256, or plan_sha256.")
    if controls.canonical_sha256(lock["frozen_params"]) != lock["params_sha256"]:
        raise ValueError("Lock params_sha256 mismatch (tampered frozen_params).")
    without_plan = {k: v for k, v in lock.items() if k != "plan_sha256"}
    if controls.canonical_sha256(without_plan) != lock["plan_sha256"]:
        raise ValueError("Lock plan_sha256 mismatch (tampered lock).")


def export_hybrid_bundle(
    out_dir: str | Path,
    *,
    name: str,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    group_s: Sequence[int] | np.ndarray,
    rule: Mapping[str, Any],
    storage_dtype: str = "F32",
    seq_len: int = 1,
    allow_negative_byte_delta: bool = False,
    overwrite: bool = False,
    lock_sha256: str | None = None,
) -> dict[str, Any]:
    """Export residual SwiGLU weights, compact `f_S` params, `.safetensors`, real `.aimdata`,
    `.aim` (when `storage_dtype == 'F32'`), `.multi.aim`, and manifest with LF-exact UTF-8 bytes.
    """
    _check_ascii_ident(name)
    dt_tag = storage_dtype.upper()
    if dt_tag not in VALID_EXPORT_DTYPES:
        raise ValueError(f"storage_dtype must be one of {VALID_EXPORT_DTYPES}, got {storage_dtype!r}.")
    if w_gate.ndim != 2 or w_up.shape != w_gate.shape or w_down.shape != w_gate.shape:
        raise ValueError("Expected w_gate, w_up, w_down of identical shape (d, H).")
    d, H = int(w_gate.shape[0]), int(w_gate.shape[1])
    if d <= 0 or H <= 0:
        raise ValueError("Dimensions d and H must be positive.")

    # Validate finite float32/BF16 values BEFORE any disk I/O
    wg = _require_finite_float_array(w_gate, "w_gate", dt_tag)
    wu = _require_finite_float_array(w_up, "w_up", dt_tag)
    wd = _require_finite_float_array(w_down, "w_down", dt_tag)

    s_idx = _validate_sorted_unique_group(group_s, H)
    k = int(s_idx.size)
    if k == H:
        raise ValueError("group_s cannot cover all H neurons (empty residual S^c).")
    mask = np.ones(H, dtype=bool)
    mask[s_idx] = False
    c_idx = np.nonzero(mask)[0].astype(np.int64)
    h_sc = int(c_idx.size)

    kind, norm_rule = _normalize_rule(rule, d)
    for rk, rv in norm_rule.items():
        if isinstance(rv, np.ndarray) and np.issubdtype(rv.dtype, np.floating):
            _require_finite_float_array(rv, f"rule[{rk}]", dt_tag)
        elif isinstance(rv, float):
            _require_finite_float_array(np.array([rv], dtype=np.float64), f"rule[{rk}]", "F32")

    # Slice residual weights in ONNX x @ W layout
    gate_sc = np.ascontiguousarray(wg[:, c_idx])
    up_sc = np.ascontiguousarray(wu[:, c_idx])
    down_sc = np.ascontiguousarray(wd[:, c_idx].T)  # (H - k, d)

    tensors: dict[str, tuple[str, np.ndarray]] = {
        "gate_sc": (dt_tag, gate_sc),
        "up_sc": (dt_tag, up_sc),
        "down_sc": (dt_tag, down_sc),
    }
    f_tensors_only: dict[str, tuple[str, np.ndarray]] = {}
    if kind == "constant":
        f_tensors_only["f_mu"] = (dt_tag, norm_rule["mu"].reshape(1, d))
    elif kind == "token_table":
        tbl = np.vstack([norm_rule["default_vec"][None, :], norm_rule["table_vecs"]])
        f_tensors_only["f_tok_table"] = (dt_tag, tbl)
        if norm_rule["sorted_ids"].size > 0:
            f_tensors_only["f_tok_sorted_ids"] = ("I64", norm_rule["sorted_ids"].reshape(1, -1))
    elif kind == "rank1_linear":
        f_tensors_only["f_w"] = (dt_tag, norm_rule["w"].reshape(d, 1))
        f_tensors_only["f_v"] = (dt_tag, norm_rule["v"].reshape(1, d))
        f_tensors_only["f_b"] = (dt_tag, norm_rule["b"].reshape(1, d))
    elif kind == "piecewise_2way":
        f_tensors_only["f_u"] = (dt_tag, norm_rule["u"].reshape(d, 1))
        f_tensors_only["f_mu_lo"] = (dt_tag, norm_rule["mu_lo"].reshape(1, d))
        f_tensors_only["f_mu_hi"] = (dt_tag, norm_rule["mu_hi"].reshape(1, d))
        f_tensors_only["f_w_hi"] = (dt_tag, norm_rule["w_hi"].reshape(d, 1))
        f_tensors_only["f_v_hi"] = (dt_tag, norm_rule["v_hi"].reshape(1, d))
    tensors.update(f_tensors_only)

    # Exact baseline full-MLP safetensors size vs exported hybrid safetensors size
    orig_blob, orig_sha, _ = serialize_safetensors({
        "gate": (dt_tag, wg),
        "up": (dt_tag, wu),
        "down": (dt_tag, wd.T),
    })
    metadata = {
        "format": EXPORTER_FORMAT,
        "name": name,
        "rule_kind": kind,
        "storage_dtype": dt_tag,
        "d": str(d),
        "H": str(H),
        "k": str(k),
    }
    if lock_sha256 is not None:
        metadata["lock_sha256"] = lock_sha256
    bundle_blob, bundle_sha, bundle_header = serialize_safetensors(tensors, metadata=metadata)

    # Exact proto-style byte accounting
    proto_dt = _SAFETENSORS_TO_PROTO_DTYPE[dt_tag]
    removed_payload = proto.bytes_removed(d, k, dtype=proto_dt)
    added_payload = sum(
        int(math.prod(arr.shape)) * _SAFETENSORS_ITEMSIZE[dt]
        for dt, arr in f_tensors_only.values()
    )
    if kind == "rank1_linear":
        added_scalar_f32 = 4  # c
    elif kind == "piecewise_2way":
        added_scalar_f32 = 8  # tau, c_hi
    else:
        added_scalar_f32 = 0
    actual_file_delta = len(orig_blob) - len(bundle_blob)  # >0 means smaller file
    payload_delta = removed_payload - (added_payload + added_scalar_f32)

    if actual_file_delta < 0 and not allow_negative_byte_delta:
        raise ValueError(
            f"Negative byte delta ({actual_file_delta} B): hybrid bundle ({len(bundle_blob)} B) "
            f"is larger than original ({len(orig_blob)} B). Pass allow_negative_byte_delta=True to override."
        )

    # Build ALL artifacts in memory BEFORE writing to disk (zero orphans on error!)
    st_file = f"{name}.safetensors"
    aimdata_file = f"{name}.aimdata"
    aimdata_blob, aimdata_sha = serialize_aimdata(name, tensors)

    aim_net_src: str | None = None
    aim_file: str | None = None
    lookup_st_file: str | None = None
    lookup_st_blob: bytes | None = None
    lookup_st_sha: str | None = None

    # `aim_lang.net.build.build_net` supports F32/I64 safetensors (not BF16); only emit `.aim` for F32.
    if dt_tag == "F32":
        aim_file = f"{name}.aim"
        if kind == "token_table":
            # Dedicated lookup-only safetensors containing ONLY declared `f_tok_table` for `build_net`.
            lookup_st_file = f"{name}.lookup.safetensors"
            lookup_st_blob, lookup_st_sha, _ = serialize_safetensors(
                {"f_tok_table": ("F32", f_tensors_only["f_tok_table"][1])}
            )
            aim_st_ref, aim_sha_ref = lookup_st_file, lookup_st_sha
        else:
            aim_st_ref, aim_sha_ref = st_file, bundle_sha
        aim_net_src = _emit_aim_net_source(
            name=name,
            safetensors_file=aim_st_ref,
            safetensors_sha256=aim_sha_ref,
            d=d,
            h_sc=h_sc,
            kind=kind,
            norm_rule=norm_rule,
            seq_len=seq_len,
        )

    aim_multi_src = _emit_aim_multi_source(
        name=name,
        aimdata_file=aimdata_file,
        aimdata_sha256=aimdata_sha,
        d=d,
        h_sc=h_sc,
        kind=kind,
        norm_rule=norm_rule,
        storage_dtype=dt_tag,
        seq_len=seq_len,
    )
    multi_file = f"{name}.multi.aim"
    manifest_file = f"{name}.manifest.json"

    aim_bytes = aim_net_src.encode("utf-8") if aim_net_src is not None else b""
    multi_bytes = aim_multi_src.encode("utf-8")

    sha_map: dict[str, str] = {
        "orig_safetensors": orig_sha,
        st_file: bundle_sha,
        aimdata_file: aimdata_sha,
        multi_file: _sha256_hex(multi_bytes),
    }
    if aim_file is not None:
        sha_map[aim_file] = _sha256_hex(aim_bytes)
    if lookup_st_file is not None and lookup_st_sha is not None:
        sha_map[lookup_st_file] = lookup_st_sha

    manifest: dict[str, Any] = {
        "format": EXPORTER_FORMAT,
        "name": name,
        "d": d,
        "H": H,
        "k": k,
        "h_sc": h_sc,
        "group_s": [int(i) for i in s_idx],
        "rule_kind": kind,
        "storage_dtype": dt_tag,
        "aim_file": aim_file,
        "lookup_safetensors_file": lookup_st_file,
        "aimdata_file": aimdata_file,
        "multi_aim_file": multi_file,
        "lock_sha256": lock_sha256,
        "scalars_f32": (
            {"c": float(norm_rule["c"])}
            if kind == "rank1_linear"
            else (
                {"tau": float(norm_rule["tau"]), "c_hi": float(norm_rule["c_hi"])}
                if kind == "piecewise_2way"
                else {}
            )
        ),
        "bytes": {
            "orig_safetensors_bytes": len(orig_blob),
            "hybrid_safetensors_bytes": len(bundle_blob),
            "aimdata_bytes": len(aimdata_blob),
            "actual_file_savings_bytes": actual_file_delta,
            "removed_payload_bytes": removed_payload,
            "added_f_payload_bytes": added_payload,
            "added_scalar_f32_bytes": added_scalar_f32,
            "payload_savings_bytes": payload_delta,
            "aim_net_text_bytes": len(aim_bytes),
            "aim_multi_text_bytes": len(multi_bytes),
        },
        "sha256": sha_map,
        "header_tensors": sorted(k_name for k_name in bundle_header if k_name != "__metadata__"),
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    # Check overwrite guard BEFORE touching disk
    out_path = Path(out_dir)
    planned_files: list[tuple[Path, bytes]] = [
        (out_path / st_file, bundle_blob),
        (out_path / aimdata_file, aimdata_blob),
        (out_path / multi_file, multi_bytes),
        (out_path / manifest_file, manifest_bytes),
    ]
    if aim_file is not None:
        planned_files.append((out_path / aim_file, aim_bytes))
    if lookup_st_file is not None and lookup_st_blob is not None:
        planned_files.append((out_path / lookup_st_file, lookup_st_blob))

    if not overwrite:
        existing = [str(p.name) for p, _ in planned_files if p.exists()]
        if existing:
            raise FileExistsError(
                f"Refusing to overwrite existing export file(s) {existing} in {out_path}; pass overwrite=True."
            )

    out_path.mkdir(parents=True, exist_ok=True)
    for fpath, payload in planned_files:
        fpath.write_bytes(payload)
    return manifest


def export_from_lock(
    out_dir: str | Path,
    lock: Mapping[str, Any],
    model: controls.MiniTransformer,
    *,
    name: str = "ffn_hybrid",
    storage_dtype: str = "F32",
    seq_len: int = 1,
    allow_negative_byte_delta: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export a frozen `punkt6-ffn-lock 1.3` + `MiniTransformer` into an AIM hybrid bundle."""
    _verify_lock_integrity(lock)
    if model.weights_sha256() != lock["model_sha256"]:
        raise ValueError("model.weights_sha256() does not match lock['model_sha256'].")
    layer_idx = int(lock["target_layer"])
    lw = model.layers[layer_idx]
    group_s = sorted(int(i) for i in lock["group_s"])
    rule = lock["frozen_params"]["aim_params_s"]
    return export_hybrid_bundle(
        out_dir,
        name=name,
        w_gate=lw.w_gate,
        w_up=lw.w_up,
        w_down=lw.w_down,
        group_s=group_s,
        rule=rule,
        storage_dtype=storage_dtype,
        seq_len=seq_len,
        allow_negative_byte_delta=allow_negative_byte_delta,
        overwrite=overwrite,
        lock_sha256=str(lock["plan_sha256"]),
    )
