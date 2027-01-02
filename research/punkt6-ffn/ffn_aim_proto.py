"""Prototype utilities for Point 6 (FFN / SwiGLU -> AIM net replacements).

Pure NumPy module (no torch/onnxruntime/protobuf/real weights required).

Matrix convention (matching standard math for SwiGLU without bias, e.g. SmolLM2):
    gate: (H, d), up: (H, d), down: (d, H)
    h(x) = SiLU(gate @ x) * (up @ x)      in R^H
    MLP(x) = down @ h(x)                  in R^d

For batched inputs x of shape (B, d):
    h(X) = SiLU(X @ gate.T) * (X @ up.T)  in R^{B x H}
    MLP(X) = h(X) @ down.T                in R^{B x d}

In emitted AIM `net` programs, weights follow the ONNX SmolLM2 layout:
    w_gate: (d, H), w_up: (d, H), w_down: (H, d), so y = x @ w.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np


DTYPE_BYTES: dict[str, float] = {
    "fp64": 8.0,
    "f64": 8.0,
    "fp32": 4.0,
    "f32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "f16": 2.0,
    "int8": 1.0,
    "i8": 1.0,
    "uint8": 1.0,
    "u8": 1.0,
    "int4": 0.5,
    "i4": 0.5,
    "uint4": 0.5,
    "u4": 0.5,
}

VALID_COMPARE_OPS: tuple[str, ...] = (">", ">=", "<", "<=", "==")

# Transparent, overridable header/metadata estimates (bytes) matching AIM/ONNX/safetensors.
DEFAULT_HEADERS: dict[str, int] = {
    "safetensors_header_bytes_per_tensor": 80,
    "onnx_node_bytes": 48,
    "onnx_init_bytes_per_tensor": 48,
    "onnx_if_overhead_bytes": 128,
    "aim_text_bytes": 0,
    "fixed_overhead_bytes": 0,
    "group_split_overhead_bytes": 0,
}

SMOLLM2_SPECS: dict[str, dict[str, int]] = {
    "SmolLM2-135M": {"d": 576, "H": 1536, "vocab_size": 49152, "layers": 30},
    "SmolLM2-360M": {"d": 960, "H": 2560, "vocab_size": 49152, "layers": 32},
}


def _silu(z: np.ndarray) -> np.ndarray:
    """Numerically stable SiLU(z) = z * sigmoid(z) in input dtype."""
    dtype = z.dtype
    zf = z.astype(np.float64, copy=False) if dtype == np.float64 else z
    if dtype == np.float32:
        # Clamp only to prevent exp overflow warning while preserving exact float32 values.
        neg = np.clip(-zf, np.float32(-88.0), np.float32(88.0))
        sig = np.float32(1.0) / (np.float32(1.0) + np.exp(neg))
        out = zf * sig
        # For z < -88, float32 sigmoid underflows to 0.0 anyway.
        return np.where(zf < np.float32(-88.0), np.float32(0.0), out).astype(np.float32)
    neg = np.clip(-zf, -709.0, 709.0)
    sig = 1.0 / (1.0 + np.exp(neg))
    return np.where(zf < -709.0, 0.0, zf * sig).astype(np.float64)


def _as_batch(x: np.ndarray, d: int, dtype: np.dtype) -> tuple[np.ndarray, bool]:
    arr = np.asarray(x, dtype=dtype)
    if arr.ndim == 1:
        if arr.shape != (d,):
            raise ValueError(f"Expected vector of shape ({d},), got {arr.shape}.")
        return arr[None, :], True
    if arr.ndim == 2:
        if arr.shape[1] != d:
            raise ValueError(f"Expected batch of shape (B, {d}), got {arr.shape}.")
        return arr, False
    raise ValueError(f"Expected 1D or 2D input x, got {arr.ndim}D.")


def _as_strict_int64_array(values: Sequence[int] | np.ndarray, label: str, *, require_1d: bool = False) -> np.ndarray:
    """Convert to int64 rejecting booleans, floats, strings, and object non-integers BEFORE int()."""
    if isinstance(values, np.ndarray):
        if values.dtype == np.bool_ or (values.dtype != object and not np.issubdtype(values.dtype, np.integer)):
            raise ValueError(f"{label} must contain only integers (got dtype {values.dtype}).")
        if values.dtype == object:
            for item in values.ravel():
                if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                    raise ValueError(f"{label} must contain only integers (got {item!r} of type {type(item).__name__}).")
        arr = values.astype(np.int64, copy=False)
    else:
        if isinstance(values, (str, bytes)):
            raise ValueError(f"{label} must be a sequence of integers, not {type(values).__name__}.")
        if isinstance(values, (bool, np.bool_)) or isinstance(values, (int, np.integer)):
            arr = np.asarray(values, dtype=np.int64)
        else:
            raw = np.asarray(values, dtype=object)
            for item in raw.ravel():
                if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                    raise ValueError(f"{label} must contain only integers (got {item!r} of type {type(item).__name__}).")
            arr = raw.astype(np.int64)
    if require_1d and arr.ndim != 1:
        raise ValueError(f"{label} must be a 1D sequence of integers.")
    return arr


def _validate_group_indices(indices: Sequence[int] | np.ndarray, H: int) -> tuple[np.ndarray, np.ndarray]:
    idx = _as_strict_int64_array(indices, "Group indices S", require_1d=True)
    if idx.size > 0:
        if np.any(idx < 0) or np.any(idx >= H):
            raise ValueError(f"Group indices out of bounds for H={H}.")
        if np.unique(idx).size != idx.size:
            raise ValueError("Group indices S must not contain duplicates.")
    mask = np.ones(H, dtype=bool)
    mask[idx] = False
    comp = np.nonzero(mask)[0].astype(np.int64)
    return np.sort(idx), comp


def _fmt_float(value: float) -> str:
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"Expected finite float, got {value!r}.")
    # Avoid scientific notation weirdness only where unnecessary; repr is exact and valid.
    if v == 0.0:
        return "0.0" if not math.copysign(1.0, v) < 0 else "-0.0"
    s = repr(v)
    return s


def _placeholder_sha256(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _validate_sha256(digest: str) -> str:
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("weights_sha256 must be 64 lowercase hex characters.")
    return digest


def _validate_dtype(dtype: str) -> float:
    key = dtype.lower()
    if key not in DTYPE_BYTES:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(DTYPE_BYTES)}.")
    return DTYPE_BYTES[key]


def _check_ident(name: str) -> str:
    reserved = {"opset", "ir", "weights", "weight", "sha256", "graph", "from", "net", "let", "return"}
    if not isinstance(name, str) or name in reserved or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None:
        raise ValueError(f"Invalid AIM identifier (ASCII [A-Za-z_][A-Za-z0-9_]* required): {name!r}.")
    return name


# ---------------------------------------------------------------------------
# (1) Exact SwiGLU layer & partition MLP(x) = MLP_{S^c}(x) + MLP_S(x)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SwiGLULayer:
    """Bias-free SwiGLU FFN layer stored in canonical FP64/FP32 arrays."""

    gate: np.ndarray  # (H, d)
    up: np.ndarray    # (H, d)
    down: np.ndarray  # (d, H)

    def __post_init__(self) -> None:
        if self.gate.ndim != 2 or self.up.ndim != 2 or self.down.ndim != 2:
            raise ValueError("gate, up, down must be 2D matrices.")
        H, d = self.gate.shape
        if self.up.shape != (H, d):
            raise ValueError(f"up shape {self.up.shape} != gate shape {self.gate.shape}.")
        if self.down.shape != (d, H):
            raise ValueError(f"down shape {self.down.shape} != expected ({d}, {H}).")
        if H == 0 or d == 0:
            raise ValueError("Dimensions d and H must be positive.")

    @property
    def d(self) -> int:
        return int(self.gate.shape[1])

    @property
    def H(self) -> int:
        return int(self.gate.shape[0])

    @classmethod
    def random(
        cls,
        d: int,
        H: int,
        seed: int = 0,
        dtype: np.dtype | str = np.float32,
        scale: float | None = None,
    ) -> "SwiGLULayer":
        """Create a synthetic SwiGLU layer with Xavier-like scaling."""
        rng = np.random.default_rng(seed)
        dt = np.dtype(dtype)
        s_in = (1.0 / math.sqrt(d)) if scale is None else scale
        s_out = (1.0 / math.sqrt(H)) if scale is None else scale
        gate = (rng.standard_normal((H, d)) * s_in).astype(dt)
        up = (rng.standard_normal((H, d)) * s_in).astype(dt)
        down = (rng.standard_normal((d, H)) * s_out).astype(dt)
        return cls(gate=gate, up=up, down=down)

    def astype(self, dtype: np.dtype | str) -> "SwiGLULayer":
        dt = np.dtype(dtype)
        return SwiGLULayer(
            gate=self.gate.astype(dt, copy=True),
            up=self.up.astype(dt, copy=True),
            down=self.down.astype(dt, copy=True),
        )

    def hidden(self, x: np.ndarray, dtype: np.dtype | str = np.float32) -> np.ndarray:
        dt = np.dtype(dtype)
        xb, was_1d = _as_batch(x, self.d, dt)
        g = xb @ self.gate.astype(dt, copy=False).T
        u = xb @ self.up.astype(dt, copy=False).T
        h = _silu(g) * u
        return h[0] if was_1d else h

    def forward(self, x: np.ndarray, dtype: np.dtype | str = np.float32) -> np.ndarray:
        dt = np.dtype(dtype)
        xb, was_1d = _as_batch(x, self.d, dt)
        g = xb @ self.gate.astype(dt, copy=False).T
        u = xb @ self.up.astype(dt, copy=False).T
        h = _silu(g) * u
        y = h @ self.down.astype(dt, copy=False).T
        return y[0] if was_1d else y

    def partition(self, group_S: Sequence[int] | np.ndarray) -> tuple["SwiGLUPart", "SwiGLUPart"]:
        """Split layer into disjoint complement MLP_{S^c} and target group MLP_S."""
        s_idx, c_idx = _validate_group_indices(group_S, self.H)
        comp = SwiGLUPart(
            indices=c_idx,
            gate=self.gate[c_idx],
            up=self.up[c_idx],
            down=self.down[:, c_idx],
        )
        grp = SwiGLUPart(
            indices=s_idx,
            gate=self.gate[s_idx],
            up=self.up[s_idx],
            down=self.down[:, s_idx],
        )
        return comp, grp

    def sign_flip_up_down(self, group_S: Sequence[int] | np.ndarray) -> "SwiGLULayer":
        """Exact SwiGLU symmetry: flip signs of up[S] and down[:, S] (leaves MLP invariant)."""
        s_idx, _ = _validate_group_indices(group_S, self.H)
        up = self.up.copy()
        down = self.down.copy()
        up[s_idx] = -up[s_idx]
        down[:, s_idx] = -down[:, s_idx]
        return SwiGLULayer(gate=self.gate.copy(), up=up, down=down)


@dataclass(frozen=True)
class SwiGLUPart:
    """One subset of intermediate SwiGLU neurons S (size k = len(indices))."""

    indices: np.ndarray  # (k,)
    gate: np.ndarray     # (k, d)
    up: np.ndarray       # (k, d)
    down: np.ndarray     # (d, k)

    @property
    def k(self) -> int:
        return int(self.indices.size)

    @property
    def d(self) -> int:
        return int(self.down.shape[0])

    def hidden(self, x: np.ndarray, dtype: np.dtype | str = np.float32) -> np.ndarray:
        dt = np.dtype(dtype)
        xb, was_1d = _as_batch(x, self.d, dt)
        if self.k == 0:
            out = np.zeros((xb.shape[0], 0), dtype=dt)
            return out[0] if was_1d else out
        g = xb @ self.gate.astype(dt, copy=False).T
        u = xb @ self.up.astype(dt, copy=False).T
        h = _silu(g) * u
        return h[0] if was_1d else h

    def forward(self, x: np.ndarray, dtype: np.dtype | str = np.float32) -> np.ndarray:
        dt = np.dtype(dtype)
        xb, was_1d = _as_batch(x, self.d, dt)
        if self.k == 0:
            out = np.zeros((xb.shape[0], self.d), dtype=dt)
            return out[0] if was_1d else out
        h = self.hidden(xb, dtype=dt)
        y = h @ self.down.astype(dt, copy=False).T
        return y[0] if was_1d else y


@dataclass(frozen=True)
class DriftReport:
    """Summation-order and precision drift metrics for MLP_{S^c} + MLP_S vs down @ h."""

    group_size: int
    H: int
    d: int
    n_samples: int
    # Split (down[:,S^c]@h_{S^c} + down[:,S]@h_S) vs original (down@h) in FP32
    fp32_split_max_abs: float
    fp32_split_rms: float
    fp32_split_rel_l2: float
    fp32_split_max_ulp: int
    fp32_split_min_cos: float
    # Split vs original in FP64
    fp64_split_max_abs: float
    fp64_split_rms: float
    fp64_split_rel_l2: float
    # Both FP32 variants vs FP64 reference (separates split drift from base FP32 rounding)
    fp32_orig_vs_fp64_max_abs: float
    fp32_split_vs_fp64_max_abs: float
    fp32_orig_vs_fp64_rms: float
    fp32_split_vs_fp64_rms: float


def _max_ulp_diff_f32(a: np.ndarray, b: np.ndarray) -> int:
    """Compute exact max ULP distance between two finite float32 arrays."""
    af = np.asarray(a, dtype=np.float32)
    bf = np.asarray(b, dtype=np.float32)
    if not (np.all(np.isfinite(af)) and np.all(np.isfinite(bf))):
        raise ValueError("Non-finite values encountered in ULP calculation.")

    def to_ordered_int64(arr: np.ndarray) -> np.ndarray:
        bits = arr.view(np.int32).astype(np.int64)
        # Map signed-magnitude IEEE-754 float32 bits to monotonic integer order.
        return np.where(bits < 0, (-2147483648) - bits, bits)

    # Note: -0.0 has bits -2147483648 -> mapped to 0, matching +0.0!
    oa = to_ordered_int64(af)
    ob = to_ordered_int64(bf)
    return int(np.max(np.abs(oa - ob)))


def _row_min_cos(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if not (np.all(np.isfinite(a64)) and np.all(np.isfinite(b64))):
        raise ValueError("Non-finite values encountered in _row_min_cos.")
    if a64.ndim == 1:
        a64 = a64[None, :]
        b64 = b64[None, :]
    if a64.shape[0] == 0:
        return 1.0
    na = np.linalg.norm(a64, axis=1)
    nb = np.linalg.norm(b64, axis=1)
    one_zero = (na == 0.0) ^ (nb == 0.0)
    valid = (na > 0.0) & (nb > 0.0)
    cos = np.ones(a64.shape[0], dtype=np.float64)
    cos[one_zero] = 0.0
    if np.any(valid):
        cos[valid] = np.sum(a64[valid] * b64[valid], axis=1) / (na[valid] * nb[valid])
    return float(np.min(cos))


def measure_partition_drift(
    layer: SwiGLULayer,
    group_S: Sequence[int] | np.ndarray,
    x: np.ndarray,
) -> DriftReport:
    """Measure exact FP32 and FP64 summation-order drift from splitting MLP into S^c + S."""
    xb32, _ = _as_batch(x, layer.d, np.float32)
    xb64 = xb32.astype(np.float64)
    comp, grp = layer.partition(group_S)

    orig32 = layer.forward(xb32, dtype=np.float32)
    split32 = (comp.forward(xb32, dtype=np.float32) + grp.forward(xb32, dtype=np.float32)).astype(np.float32)

    orig64 = layer.forward(xb64, dtype=np.float64)
    split64 = comp.forward(xb64, dtype=np.float64) + grp.forward(xb64, dtype=np.float64)

    diff32 = (split32 - orig32).astype(np.float64)
    diff32_norm = float(np.linalg.norm(diff32))
    norm_orig32 = float(np.linalg.norm(orig32.astype(np.float64)))
    diff64 = split64 - orig64
    diff64_norm = float(np.linalg.norm(diff64))
    norm_orig64 = float(np.linalg.norm(orig64))

    orig32_vs_64 = orig32.astype(np.float64) - orig64
    split32_vs_64 = split32.astype(np.float64) - orig64

    return DriftReport(
        group_size=grp.k,
        H=layer.H,
        d=layer.d,
        n_samples=int(xb32.shape[0]),
        fp32_split_max_abs=float(np.max(np.abs(diff32))),
        fp32_split_rms=float(np.sqrt(np.mean(diff32 * diff32))),
        fp32_split_rel_l2=(diff32_norm / norm_orig32) if norm_orig32 > 0 else (0.0 if diff32_norm == 0.0 else float("inf")),
        fp32_split_max_ulp=_max_ulp_diff_f32(orig32, split32),
        fp32_split_min_cos=_row_min_cos(orig32, split32),
        fp64_split_max_abs=float(np.max(np.abs(diff64))),
        fp64_split_rms=float(np.sqrt(np.mean(diff64 * diff64))),
        fp64_split_rel_l2=(diff64_norm / norm_orig64) if norm_orig64 > 0 else (0.0 if diff64_norm == 0.0 else float("inf")),
        fp32_orig_vs_fp64_max_abs=float(np.max(np.abs(orig32_vs_64))),
        fp32_split_vs_fp64_max_abs=float(np.max(np.abs(split32_vs_64))),
        fp32_orig_vs_fp64_rms=float(np.sqrt(np.mean(orig32_vs_64 * orig32_vs_64))),
        fp32_split_vs_fp64_rms=float(np.sqrt(np.mean(split32_vs_64 * split32_vs_64))),
    )


@dataclass(frozen=True)
class PairDiffMetrics:
    """Error/drift summary between two arrays (candidate - reference)."""

    max_abs: float
    rms: float
    rel_l2: float
    min_cos: float
    max_ulp: int | None  # populated for float32 arrays


@dataclass(frozen=True)
class ThreeWayReport:
    """Three-way comparison separating split-order drift from replacement error.

    Pairs:
        - orig_vs_split: (MLP_{S^c} + MLP_S) vs original MLP (pure dual-path split drift)
        - rep_vs_split:  (MLP_{S^c} + f_S)   vs (MLP_{S^c} + MLP_S) (post-addition replacement error)
        - rep_vs_orig:   (MLP_{S^c} + f_S)   vs original MLP (end-to-end error)
        - split_only_down_drift: (down[:,S^c]@h_{S^c} + down[:,S]@h_S) vs (down@h) with h computed once
        - f_S_error:     f_S vs MLP_S measured standalone BEFORE adding MLP_{S^c}
                         (catches FP32 absorption like 2^24 + 1 == 2^24 + 0)
    """

    group_size: int
    dtype: str
    n_samples: int
    orig_vs_split: PairDiffMetrics
    rep_vs_split: PairDiffMetrics
    rep_vs_orig: PairDiffMetrics
    split_only_down_drift: PairDiffMetrics
    f_S_error: PairDiffMetrics


def _pair_diff(candidate: np.ndarray, reference: np.ndarray) -> PairDiffMetrics:
    diff = candidate.astype(np.float64) - reference.astype(np.float64)
    diff_norm = float(np.linalg.norm(diff))
    ref_norm = float(np.linalg.norm(reference.astype(np.float64)))
    if ref_norm > 0.0:
        rel_l2 = diff_norm / ref_norm
    else:
        # Zero reference with non-zero error has infinite relative error (never 0.0).
        rel_l2 = 0.0 if diff_norm == 0.0 else float("inf")
    ulp = (
        _max_ulp_diff_f32(candidate, reference)
        if candidate.dtype == np.float32 and reference.dtype == np.float32
        else None
    )
    return PairDiffMetrics(
        max_abs=float(np.max(np.abs(diff))),
        rms=float(np.sqrt(np.mean(diff * diff))),
        rel_l2=float(rel_l2),
        min_cos=_row_min_cos(candidate, reference),
        max_ulp=ulp,
    )


def compare_three_way(
    layer: SwiGLULayer,
    group_S: Sequence[int] | np.ndarray,
    x: np.ndarray,
    replacement_y: np.ndarray,
    dtype: np.dtype | str = np.float32,
) -> ThreeWayReport:
    """Compare original MLP, split-only (S^c + S), replaced (S^c + f_S), and pre-addition f_S."""
    dt = np.dtype(dtype)
    xb, _ = _as_batch(x, layer.d, dt)
    rep = np.asarray(replacement_y, dtype=dt)
    if rep.ndim == 1:
        rep = rep[None, :]
    if rep.shape != (xb.shape[0], layer.d):
        raise ValueError(f"replacement_y shape {rep.shape} != expected ({xb.shape[0]}, {layer.d}).")
    comp, grp = layer.partition(group_S)
    h_full = layer.hidden(xb, dtype=dt)
    down_dt = layer.down.astype(dt, copy=False)
    y_orig = (h_full @ down_dt.T).astype(dt)
    # Single-h split isolates down summation-order drift from dual-path gate/up/SiLU recomputation.
    y_down_split = (
        (h_full[:, comp.indices] @ down_dt[:, comp.indices].T)
        + (h_full[:, grp.indices] @ down_dt[:, grp.indices].T)
    ).astype(dt)
    y_comp = comp.forward(xb, dtype=dt)
    y_grp = grp.forward(xb, dtype=dt)
    y_split = (y_comp + y_grp).astype(dt)
    y_rep = (y_comp + rep).astype(dt)
    return ThreeWayReport(
        group_size=grp.k,
        dtype=str(dt),
        n_samples=int(xb.shape[0]),
        orig_vs_split=_pair_diff(y_split, y_orig),
        rep_vs_split=_pair_diff(y_rep, y_split),
        rep_vs_orig=_pair_diff(y_rep, y_orig),
        split_only_down_drift=_pair_diff(y_down_split, y_orig),
        f_S_error=_pair_diff(rep, y_grp),
    )


def partition_with_replacement(
    layer: SwiGLULayer,
    group_S: Sequence[int] | np.ndarray,
    x: np.ndarray,
    replacement_y: np.ndarray,
    dtype: np.dtype | str = np.float32,
) -> np.ndarray:
    """Compute MLP_{S^c}(x) + f_S(x) using a precomputed replacement output f_S(x)."""
    dt = np.dtype(dtype)
    xb, was_1d = _as_batch(x, layer.d, dt)
    rep = np.asarray(replacement_y, dtype=dt)
    if rep.ndim == 1:
        rep = rep[None, :]
    if rep.shape != (xb.shape[0], layer.d):
        raise ValueError(f"replacement_y shape {rep.shape} != expected ({xb.shape[0]}, {layer.d}).")
    comp, _ = layer.partition(group_S)
    out = (comp.forward(xb, dtype=dt) + rep).astype(dt)
    return out[0] if was_1d else out


# ---------------------------------------------------------------------------
# (2A) Family A: Sparse token-ID / low-rank lookup table (L0.MLP lexical)
# ---------------------------------------------------------------------------

def build_token_lookup_mapper(
    raw_ids: Sequence[int] | np.ndarray,
    table_tokens: Sequence[int] | np.ndarray,
    fallback_idx: int = 0,
) -> np.ndarray:
    """Map raw integer token IDs to compact table row indices with explicit fallback index.

    `table_tokens` must be unique 1D integers. Active rows are assigned sequentially in
    `[0, len(table_tokens)]` skipping `fallback_idx` (so when `fallback_idx == 0`,
    `table_tokens[i] -> i + 1`, matching `TokenLookupReplacement`).
    """
    if isinstance(fallback_idx, (bool, np.bool_)) or not isinstance(fallback_idx, (int, np.integer)):
        raise ValueError(f"fallback_idx must be an integer, got {fallback_idx!r}.")
    fb = int(fallback_idx)
    tbl = _as_strict_int64_array(table_tokens, "table_tokens", require_1d=True)
    if np.unique(tbl).size != tbl.size:
        raise ValueError("table_tokens must not contain duplicates.")
    if fb < 0 or fb > tbl.size:
        raise ValueError(f"fallback_idx={fb} out of valid range [0, {tbl.size}].")
    raw = _as_strict_int64_array(raw_ids, "raw_ids", require_1d=False)
    id_to_row = {int(tid): (i if i < fb else i + 1) for i, tid in enumerate(tbl)}
    rows = np.fromiter(
        (id_to_row.get(int(t), fb) for t in raw.ravel()),
        dtype=np.int64,
        count=raw.size,
    )
    return rows.reshape(raw.shape)


@dataclass
class TokenLookupReplacement:
    """Sparse token-ID lookup table (full or low-rank r) for L0.MLP-style features.

    Row 0 is reserved for the fallback (unseen tokens) when `has_fallback_row=True`.
    In low-rank mode, active rows are centered around `baseline` before truncated SVD,
    so unseen tokens (row 0 of U = 0) emit `baseline` exactly.
    """

    token_ids: np.ndarray        # (m,) sorted unique int64 token IDs
    d: int
    baseline: np.ndarray         # (d,) fallback/mean vector
    table: np.ndarray | None = None  # (m_rows, d) for full mode
    u_table: np.ndarray | None = None  # (m_rows, r) for low-rank mode
    v_proj: np.ndarray | None = None   # (r, d) for low-rank mode
    rank: int | None = None
    _id_to_row: dict[int, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        ids = _as_strict_int64_array(self.token_ids, "token_ids", require_1d=True)
        if np.unique(ids).size != ids.size:
            raise ValueError("token_ids must be a 1D array of unique integers.")
        self.token_ids = ids
        self.baseline = np.asarray(self.baseline, dtype=np.float64)
        if self.baseline.shape != (self.d,):
            raise ValueError(f"baseline shape {self.baseline.shape} != ({self.d},).")
        self._id_to_row = {int(tid): i + 1 for i, tid in enumerate(self.token_ids)}
        expected_rows = int(self.token_ids.size) + 1
        if self.rank is None:
            if self.table is None or self.table.shape != (expected_rows, self.d):
                raise ValueError(f"Full table must have shape ({expected_rows}, {self.d}).")
        else:
            if self.rank < 1:
                raise ValueError("Low-rank r must be >= 1 (or None for full table).")
            if self.u_table is None or self.u_table.shape != (expected_rows, self.rank):
                raise ValueError(f"u_table must have shape ({expected_rows}, {self.rank}).")
            if self.v_proj is None or self.v_proj.shape != (self.rank, self.d):
                raise ValueError(f"v_proj must have shape ({self.rank}, {self.d}).")

    @property
    def m(self) -> int:
        return int(self.token_ids.size)

    @property
    def is_low_rank(self) -> bool:
        return self.rank is not None

    def map_token_ids(self, tok_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        """Map raw vocab token IDs to compact table row indices (0 = fallback)."""
        arr = _as_strict_int64_array(tok_ids, "tok_ids", require_1d=False)
        rows = np.fromiter(
            (self._id_to_row.get(int(t), 0) for t in arr.ravel()),
            dtype=np.int64,
            count=arr.size,
        )
        return rows.reshape(arr.shape)

    def forward(self, tok_ids: Sequence[int] | np.ndarray, dtype: np.dtype | str = np.float32) -> np.ndarray:
        dt = np.dtype(dtype)
        rows = self.map_token_ids(tok_ids)
        if not self.is_low_rank:
            assert self.table is not None
            return self.table.astype(dt, copy=False)[rows]
        assert self.u_table is not None and self.v_proj is not None
        z = self.u_table.astype(dt, copy=False)[rows]
        v = self.v_proj.astype(dt, copy=False)
        b = self.baseline.astype(dt, copy=False)
        return (z @ v + b).astype(dt)

    __call__ = forward

    @classmethod
    def fit(
        cls,
        token_ids: Sequence[int] | np.ndarray,
        y_S: np.ndarray,
        selected_ids: Sequence[int] | np.ndarray | None = None,
        *,
        rank: int | None = None,
        baseline: np.ndarray | None = None,
    ) -> "TokenLookupReplacement":
        """Fit a sparse token-ID lookup table (optionally rank-r) from calibration pairs."""
        tids = _as_strict_int64_array(token_ids, "token_ids", require_1d=True)
        ys = np.asarray(y_S, dtype=np.float64)
        if ys.ndim != 2 or ys.shape[0] != tids.size:
            raise ValueError("Expected token_ids (N,) and y_S (N, d).")
        if tids.size == 0:
            raise ValueError("Calibration data must be non-empty.")
        d = int(ys.shape[1])

        if selected_ids is None:
            sel = np.unique(tids)
        else:
            sel = np.unique(_as_strict_int64_array(selected_ids, "selected_ids", require_1d=True))

        sel_set = set(int(t) for t in sel)
        bg_mask = np.array([int(t) not in sel_set for t in tids], dtype=bool)
        if baseline is not None:
            base = np.asarray(baseline, dtype=np.float64)
        elif np.any(bg_mask):
            base = ys[bg_mask].mean(axis=0)
        else:
            base = ys.mean(axis=0)

        active = np.zeros((sel.size, d), dtype=np.float64)
        for i, tid in enumerate(sel):
            mask = tids == tid
            active[i] = ys[mask].mean(axis=0) if np.any(mask) else base

        if rank is None:
            table = np.vstack([base[None, :], active])
            return cls(token_ids=sel, d=d, baseline=base, table=table, rank=None)

        max_r = min(int(sel.size), d)
        if max_r == 0:
            raise ValueError("Cannot fit low-rank lookup with 0 selected tokens.")
        r = int(rank)
        if r < 1 or r > max_r:
            raise ValueError(f"rank={r} out of valid range [1, {max_r}].")

        centered = active - base[None, :]
        u_full, s_vals, vt_full = np.linalg.svd(centered, full_matrices=False)
        u_act = u_full[:, :r] * s_vals[:r][None, :]
        v_proj = vt_full[:r, :]
        u_table = np.vstack([np.zeros((1, r), dtype=np.float64), u_act])
        return cls(
            token_ids=sel,
            d=d,
            baseline=base,
            u_table=u_table,
            v_proj=v_proj,
            rank=r,
        )

    def byte_params(
        self,
        *,
        table_dtype: str = "bf16",
        index_mode: str = "sparse_ids",
        id_bytes: int = 4,
        vocab_size: int | None = None,
    ) -> dict[str, Any]:
        return {
            "m": self.m,
            "d": self.d,
            "rank": self.rank,
            "table_dtype": table_dtype,
            "has_fallback_row": True,
            "include_baseline": self.is_low_rank,
            "index_mode": index_mode,
            "id_bytes": id_bytes,
            "vocab_size": vocab_size,
        }

    def emit_aim_net(
        self,
        name: str = "ffn_group_tok",
        *,
        weights_file: str | None = None,
        weights_sha256: str | None = None,
        opset: int = 17,
        ir_version: int = 8,
    ) -> str:
        """Emit valid base AIM `net` source text using `gather` (and matmul if low-rank)."""
        _check_ident(name)
        wfile = weights_file or f"{name}.safetensors"
        sha = _validate_sha256(weights_sha256) if weights_sha256 else _placeholder_sha256(wfile)
        m_rows = self.m + 1

        if not self.is_low_rank:
            return "\n".join([
                f"opset {opset} ir {ir_version}",
                "",
                f'weights "{wfile}" sha256 "{sha}"',
                f"weight tok_table: [f32; {m_rows}, {self.d}]",
                "",
                f"net {name}(tok_idx: [i64; 1]) -> [f32; 1, {self.d}] {{",
                "    let y = gather(tok_table, tok_idx, axis=0)",
                "    return y",
                "}",
                "",
            ])

        r = self.rank
        return "\n".join([
            f"opset {opset} ir {ir_version}",
            "",
            f'weights "{wfile}" sha256 "{sha}"',
            f"weight tok_u: [f32; {m_rows}, {r}]",
            f"weight tok_v: [f32; {r}, {self.d}]",
            f"weight tok_baseline: [f32; 1, {self.d}]",
            "",
            f"net {name}(tok_idx: [i64; 1]) -> [f32; 1, {self.d}] {{",
            "    let z = gather(tok_u, tok_idx, axis=0)",
            "    let delta = z @ tok_v",
            "    let y = delta + tok_baseline",
            "    return y",
            "}",
            "",
        ])


# ---------------------------------------------------------------------------
# (2B) Family B: Directional threshold gate (origin/claude/net-warunek grammar)
# ---------------------------------------------------------------------------

@dataclass
class DirectionalGateReplacement:
    """Directional threshold gate `if u^T x <op> tau { branch(x) } else { baseline }`.

    IMPORTANT (`claude/net-warunek` runtime semantics):
        `if` in `origin/claude/net-warunek` evaluates ONE scalar condition per forward call
        (NOT per-position across a token sequence `(T, d)`) and is disallowed inside `fn` and
        `net multi`. Use `DirectionalGateReplacement` only for single-token / single-decision
        `if` sketches. For token-parallel v1 replacements compatible with base `net`, `fn`,
        and `net multi`, use `BranchlessGateReplacement` (`relu(x @ g + c_g) * (x @ v + c_v) * w_out + baseline`).

    Modes:
        - "rank1":    ((x @ v_in) + c_in) * w_out + b_out
        - "affine":   (x @ a_proj) @ b_proj + b_out   (low-rank r)
        - "constant": b_out
    """

    u: np.ndarray                 # (d,)
    tau: float
    baseline: np.ndarray          # (d,)
    mode: str = "rank1"
    op: str = ">"
    v_in: np.ndarray | None = None    # (d,) for rank1
    c_in: float = 0.0                 # scalar shift for rank1
    w_out: np.ndarray | None = None   # (d,) for rank1
    a_proj: np.ndarray | None = None  # (d, r) for affine
    b_proj: np.ndarray | None = None  # (r, d) for affine
    b_out: np.ndarray | None = None   # (d,) output bias / constant branch value
    rank: int | None = None

    def __post_init__(self) -> None:
        self.u = np.asarray(self.u, dtype=np.float64)
        self.baseline = np.asarray(self.baseline, dtype=np.float64)
        if self.u.ndim != 1 or self.u.size == 0:
            raise ValueError("u must be a non-empty 1D vector.")
        d = int(self.u.size)
        if self.baseline.shape != (d,):
            raise ValueError(f"baseline shape {self.baseline.shape} != ({d},).")
        if self.op not in VALID_COMPARE_OPS:
            raise ValueError(f"Unsupported comparison operator {self.op!r}.")
        if not math.isfinite(float(self.tau)):
            raise ValueError("tau must be finite.")
        self.tau = float(self.tau)
        self.c_in = float(self.c_in)
        if self.b_out is None:
            self.b_out = np.zeros(d, dtype=np.float64)
        else:
            self.b_out = np.asarray(self.b_out, dtype=np.float64)
            if self.b_out.shape != (d,):
                raise ValueError(f"b_out shape {self.b_out.shape} != ({d},).")

        if self.mode == "rank1":
            if self.v_in is None or self.w_out is None:
                raise ValueError("mode='rank1' requires v_in and w_out.")
            self.v_in = np.asarray(self.v_in, dtype=np.float64)
            self.w_out = np.asarray(self.w_out, dtype=np.float64)
            if self.v_in.shape != (d,) or self.w_out.shape != (d,):
                raise ValueError("v_in and w_out must have shape (d,).")
        elif self.mode == "affine":
            if self.a_proj is None or self.b_proj is None:
                raise ValueError("mode='affine' requires a_proj and b_proj.")
            self.a_proj = np.asarray(self.a_proj, dtype=np.float64)
            self.b_proj = np.asarray(self.b_proj, dtype=np.float64)
            if self.a_proj.ndim != 2 or self.b_proj.ndim != 2:
                raise ValueError("a_proj and b_proj must be 2D.")
            if self.a_proj.shape[0] != d or self.b_proj.shape[1] != d:
                raise ValueError("a_proj must be (d, r) and b_proj must be (r, d).")
            if self.a_proj.shape[1] != self.b_proj.shape[0] or self.a_proj.shape[1] < 1:
                raise ValueError("Incompatible inner rank between a_proj and b_proj.")
            self.rank = int(self.a_proj.shape[1])
        elif self.mode == "constant":
            pass
        else:
            raise ValueError(f"Unsupported mode {self.mode!r}; expected 'rank1', 'affine', or 'constant'.")

    @property
    def d(self) -> int:
        return int(self.u.size)

    def _compare(self, score: np.ndarray, tau: float) -> np.ndarray:
        if self.op == ">":
            return score > tau
        if self.op == ">=":
            return score >= tau
        if self.op == "<":
            return score < tau
        if self.op == "<=":
            return score <= tau
        return score == tau

    def gate_mask(self, x: np.ndarray, dtype: np.dtype | str = np.float32) -> np.ndarray:
        dt = np.dtype(dtype)
        xb, was_1d = _as_batch(x, self.d, dt)
        score = xb @ self.u.astype(dt, copy=False)
        tau = dt.type(self.tau)
        mask = self._compare(score, tau)
        return mask[0] if was_1d else mask

    def forward(self, x: np.ndarray, dtype: np.dtype | str = np.float32) -> np.ndarray:
        dt = np.dtype(dtype)
        xb, was_1d = _as_batch(x, self.d, dt)
        u = self.u.astype(dt, copy=False)
        tau = dt.type(self.tau)
        base = self.baseline.astype(dt, copy=False)
        b_out = self.b_out.astype(dt, copy=False)
        score = xb @ u
        mask = self._compare(score, tau)

        out = np.broadcast_to(base, (xb.shape[0], self.d)).copy()
        if np.any(mask):
            xa = xb[mask]
            if self.mode == "rank1":
                assert self.v_in is not None and self.w_out is not None
                v = self.v_in.astype(dt, copy=False)
                w = self.w_out.astype(dt, copy=False)
                c = dt.type(self.c_in)
                s = (xa @ v + c)[:, None]
                out[mask] = (s * w[None, :] + b_out[None, :]).astype(dt)
            elif self.mode == "affine":
                assert self.a_proj is not None and self.b_proj is not None
                a = self.a_proj.astype(dt, copy=False)
                b = self.b_proj.astype(dt, copy=False)
                out[mask] = ((xa @ a) @ b + b_out[None, :]).astype(dt)
            else:
                out[mask] = np.broadcast_to(b_out, (xa.shape[0], self.d))
        return out[0] if was_1d else out

    __call__ = forward

    @staticmethod
    def _ridge_lstsq(X: np.ndarray, Y: np.ndarray, ridge: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
        """Fit X @ W + b ≈ Y robustly (handles underdetermined active sets)."""
        n, d = X.shape
        x_mean = X.mean(axis=0)
        y_mean = Y.mean(axis=0)
        Xc = X - x_mean[None, :]
        Yc = Y - y_mean[None, :]
        if n == 0:
            W = np.zeros((d, Y.shape[1]), dtype=np.float64)
            return W, y_mean
        gram = Xc.T @ Xc + ridge * np.eye(d, dtype=np.float64)
        W = np.linalg.solve(gram, Xc.T @ Yc)
        b = y_mean - x_mean @ W
        return W, b

    @classmethod
    def _fit_branch(
        cls,
        X_act: np.ndarray,
        Y_act: np.ndarray,
        mode: str,
        rank: int,
        ridge: float,
    ) -> tuple[dict[str, Any], np.ndarray]:
        d = X_act.shape[1]
        y_mean = Y_act.mean(axis=0)
        if mode == "constant":
            pred = np.broadcast_to(y_mean, Y_act.shape)
            return {"b_out": y_mean}, pred
        Yc = Y_act - y_mean[None, :]
        if float(np.linalg.norm(Yc)) == 0.0:
            if mode == "rank1":
                return {
                    "v_in": np.zeros(d, dtype=np.float64),
                    "c_in": 0.0,
                    "w_out": np.zeros(d, dtype=np.float64),
                    "b_out": y_mean,
                }, np.broadcast_to(y_mean, Y_act.shape)
            r = min(rank, d)
            return {
                "a_proj": np.zeros((d, r), dtype=np.float64),
                "b_proj": np.zeros((r, d), dtype=np.float64),
                "b_out": y_mean,
            }, np.broadcast_to(y_mean, Y_act.shape)

        _, _, vt = np.linalg.svd(Yc, full_matrices=False)
        if mode == "rank1":
            w_out = vt[0]
            target = (Yc @ w_out)[:, None]
            W, c = cls._ridge_lstsq(X_act, target, ridge=ridge)
            v_in = W[:, 0]
            c_in = float(c[0])
            pred = (X_act @ v_in + c_in)[:, None] * w_out[None, :] + y_mean[None, :]
            return {"v_in": v_in, "c_in": c_in, "w_out": w_out, "b_out": y_mean}, pred
        if mode == "affine":
            r = min(rank, vt.shape[0], d)
            b_proj = vt[:r, :]
            target = Yc @ b_proj.T
            a_proj, bias_t = cls._ridge_lstsq(X_act, target, ridge=ridge)
            b_out = y_mean + bias_t @ b_proj
            pred = (X_act @ a_proj) @ b_proj + b_out[None, :]
            return {"a_proj": a_proj, "b_proj": b_proj, "b_out": b_out}, pred
        raise ValueError(f"Unsupported mode {mode!r}.")

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y_S: np.ndarray,
        *,
        u: np.ndarray | None = None,
        tau: float | None = None,
        mode: str = "rank1",
        rank: int = 1,
        op: str = ">",
        quantiles: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
        ridge: float = 1e-6,
    ) -> "DirectionalGateReplacement":
        """Fit a directional threshold gate on calibration (Stage-A) activations only."""
        Xa = np.asarray(X, dtype=np.float64)
        Ya = np.asarray(y_S, dtype=np.float64)
        if Xa.ndim != 2 or Ya.ndim != 2 or Xa.shape != Ya.shape:
            raise ValueError("Expected X and y_S of matching shape (N, d).")
        n, d = Xa.shape
        if n < 2:
            raise ValueError("Need at least 2 calibration samples to fit a directional gate.")

        if u is not None:
            u_vec = np.asarray(u, dtype=np.float64)
            norm = float(np.linalg.norm(u_vec))
            if norm == 0.0:
                raise ValueError("Provided direction u must be non-zero.")
            u_candidates = [u_vec / norm]
        else:
            Xc = Xa - Xa.mean(axis=0, keepdims=True)
            Yc = Ya - Ya.mean(axis=0, keepdims=True)
            energy = np.linalg.norm(Yc, axis=1)
            e_c = energy - energy.mean()
            u_candidates = []
            # Candidate 1: energy-correlation direction (Stein's lemma estimator for 1[u^T x > tau])
            corr = Xc.T @ e_c
            if np.linalg.norm(corr) > 0:
                u_candidates.append(corr / np.linalg.norm(corr))
            # Candidate 2: top right singular vector of energy-weighted X
            w_sqrt = np.sqrt(np.maximum(energy, 0.0))
            if np.linalg.norm(w_sqrt) > 0:
                _, _, vx = np.linalg.svd(Xc * w_sqrt[:, None], full_matrices=False)
                u_candidates.append(vx[0])
                u_candidates.append(-vx[0])
            # Candidate 3: uncentered energy correlation
            corr_raw = Xa.T @ energy
            if np.linalg.norm(corr_raw) > 0:
                u_candidates.append(corr_raw / np.linalg.norm(corr_raw))
            if not u_candidates:
                e0 = np.zeros(d, dtype=np.float64)
                e0[0] = 1.0
                u_candidates.append(e0)

        best_mse = float("inf")
        best_obj: DirectionalGateReplacement | None = None

        def _cmp(scores_arr: np.ndarray, threshold: float) -> np.ndarray:
            if op == ">":
                return scores_arr > threshold
            if op == ">=":
                return scores_arr >= threshold
            if op == "<":
                return scores_arr < threshold
            if op == "<=":
                return scores_arr <= threshold
            return scores_arr == threshold

        for uc in u_candidates:
            scores = Xa @ uc
            if tau is not None:
                tau_grid = [float(tau)]
            else:
                tau_grid = [float(np.quantile(scores, q)) for q in quantiles]
                uniq_s = np.unique(scores)
                if uniq_s.size >= 2:
                    mids = 0.5 * (uniq_s[:-1] + uniq_s[1:])
                    if mids.size > 32:
                        idx_m = np.linspace(0, mids.size - 1, 32, dtype=np.int64)
                        mids = mids[idx_m]
                    tau_grid.extend(float(m) for m in mids)
            seen_tau: set[float] = set()
            for t in tau_grid:
                if t in seen_tau:
                    continue
                seen_tau.add(t)
                mask = _cmp(scores, t)

                n_act = int(np.sum(mask))
                if tau is None and (n_act == 0 or n_act == n):
                    continue
                base = Ya[~mask].mean(axis=0) if n_act < n else Ya.mean(axis=0)
                if n_act > 0:
                    params, pred_act = cls._fit_branch(Xa[mask], Ya[mask], mode=mode, rank=rank, ridge=ridge)
                else:
                    params, _ = cls._fit_branch(Xa[:1], Ya[:1] * 0.0, mode=mode, rank=rank, ridge=ridge)
                    pred_act = np.empty((0, d), dtype=np.float64)
                mse_act = float(np.sum((Ya[mask] - pred_act) ** 2)) if n_act > 0 else 0.0
                mse_else = float(np.sum((Ya[~mask] - base[None, :]) ** 2)) if n_act < n else 0.0
                mse = (mse_act + mse_else) / n
                if mse < best_mse:
                    best_mse = mse
                    best_obj = cls(u=uc, tau=t, baseline=base, mode=mode, op=op, **params)

        if best_obj is None:
            # Degenerate case where every candidate threshold separated 0 or all points.
            uc = u_candidates[0]
            scores = Xa @ uc
            t = float(np.median(scores)) if tau is None else float(tau)
            mask = _cmp(scores, t)
            y_mean = Ya.mean(axis=0)
            if np.any(mask) and np.any(~mask):
                base = Ya[~mask].mean(axis=0)
                params, _ = cls._fit_branch(Xa[mask], Ya[mask], mode=mode, rank=rank, ridge=ridge)
            else:
                base = y_mean
                params, _ = cls._fit_branch(Xa, np.broadcast_to(y_mean, Ya.shape), mode=mode, rank=rank, ridge=ridge)
            best_obj = cls(u=uc, tau=t, baseline=base, mode=mode, op=op, **params)
        return best_obj

    def byte_params(
        self,
        *,
        param_dtype: str = "bf16",
        include_bias: bool = True,
        include_baseline: bool = True,
        include_c_in: bool = True,
    ) -> dict[str, Any]:
        return {
            "d": self.d,
            "mode": self.mode,
            "rank": self.rank if self.mode == "affine" else 1,
            "param_dtype": param_dtype,
            "include_bias": include_bias,
            "include_baseline": include_baseline,
            "include_c_in": include_c_in if self.mode == "rank1" else False,
        }

    def emit_aim_net(
        self,
        name: str = "ffn_group_gate",
        *,
        weights_file: str | None = None,
        weights_sha256: str | None = None,
        opset: int = 17,
        ir_version: int = 8,
    ) -> str:
        """Emit valid AIM `net` source text conforming to `origin/claude/net-warunek` grammar.

        Constraints respected:
        - `if` appears only inside `net` (never in `fn`, `net multi`, or nested `if`).
        - Condition is scalar-per-call (1 decision per forward, NOT per sequence position).
        - All `weight` and `vector_f32` declarations stay outside branches.
        - Condition compares two defined identifiers (no inline numeric literal).
        - Branches end with an expression or identifier (no `return`).
        """
        _check_ident(name)
        wfile = weights_file or f"{name}.safetensors"
        sha = _validate_sha256(weights_sha256) if weights_sha256 else _placeholder_sha256(wfile)
        d = self.d
        tau_lit = _fmt_float(self.tau)

        weight_lines = [f"weight u_gate: [f32; {d}, 1]"]
        pre_lines = [
            "    let gate_proj = x @ u_gate",
            "    let gate_score = reducemax(gate_proj, axes=[1], keepdims=0)",
            f"    let gate_tau = vector_f32(values=[{tau_lit}])",
        ]

        if self.mode == "rank1":
            c_lit = _fmt_float(self.c_in)
            weight_lines += [
                f"weight v_in: [f32; {d}, 1]",
                f"weight w_out: [f32; 1, {d}]",
                f"weight b_out: [f32; 1, {d}]",
                f"weight baseline: [f32; 1, {d}]",
            ]
            pre_lines.append(f"    let c_in = vector_f32(values=[{c_lit}])")
            then_lines = [
                "        let s_raw = x @ v_in",
                "        let s_shift = s_raw + c_in",
                "        let scaled = s_shift * w_out",
                "        scaled + b_out",
            ]
        elif self.mode == "affine":
            r = self.rank
            weight_lines += [
                f"weight a_proj: [f32; {d}, {r}]",
                f"weight b_proj: [f32; {r}, {d}]",
                f"weight b_out: [f32; 1, {d}]",
                f"weight baseline: [f32; 1, {d}]",
            ]
            then_lines = [
                "        let z = x @ a_proj",
                "        let proj = z @ b_proj",
                "        proj + b_out",
            ]
        else:
            weight_lines += [
                f"weight b_then: [f32; 1, {d}]",
                f"weight baseline: [f32; 1, {d}]",
            ]
            then_lines = ["        b_then"]

        if self.mode == "constant":
            if_block = [
                f"    let y = if gate_score {self.op} gate_tau {{ b_then }} else {{ baseline }}",
            ]
        else:
            if_block = [
                f"    let y = if gate_score {self.op} gate_tau {{",
                *then_lines,
                "    } else {",
                "        baseline",
                "    }",
            ]

        return "\n".join([
            f"opset {opset} ir {ir_version}",
            "",
            f'weights "{wfile}" sha256 "{sha}"',
            *weight_lines,
            "",
            f"net {name}(x: [f32; 1, {d}]) -> [f32; 1, {d}] {{",
            *pre_lines,
            *if_block,
            "    return y",
            "}",
            "",
        ])


# ---------------------------------------------------------------------------
# (2C) Family B (branchless v1): Multiplicative ReLU gate for net / net multi
# ---------------------------------------------------------------------------

@dataclass
class BranchlessGateReplacement:
    """Token-parallel branchless multiplicative gate for base AIM `net`, `fn`, and `net multi`.

    Computes for every token position independently (no `if`, no scalar-per-call restriction):
        y(x) = max(0, x @ g_vec + c_g) * (x @ v_vec + c_v) * w_out + baseline

    This v1 family generalizes `max(0, a * gate(x)) * up(x) * w_out` directly on 1D `(d,)`,
    2D `(T, d)`, and 3D `(B, T, d)` tensors, preserving opposite-sign `up(x)` amplitude/sign
    and compiling cleanly inside base `aim_lang.net` without `claude/net-warunek`.
    """

    g_vec: np.ndarray     # (d,) scaled gate direction (a * g)
    v_vec: np.ndarray     # (d,) up projection direction
    w_out: np.ndarray     # (d,) write direction
    baseline: np.ndarray  # (d,) fallback/bias vector
    c_g: float = 0.0      # scalar gate shift
    c_v: float = 0.0      # scalar up shift

    def __post_init__(self) -> None:
        self.g_vec = np.asarray(self.g_vec, dtype=np.float64)
        self.v_vec = np.asarray(self.v_vec, dtype=np.float64)
        self.w_out = np.asarray(self.w_out, dtype=np.float64)
        self.baseline = np.asarray(self.baseline, dtype=np.float64)
        if self.g_vec.ndim != 1 or self.g_vec.size == 0:
            raise ValueError("g_vec must be a non-empty 1D vector.")
        d = int(self.g_vec.size)
        for name, vec in (("v_vec", self.v_vec), ("w_out", self.w_out), ("baseline", self.baseline)):
            if vec.shape != (d,):
                raise ValueError(f"{name} shape {vec.shape} != ({d},).")
        self.c_g = float(self.c_g)
        self.c_v = float(self.c_v)
        if not (math.isfinite(self.c_g) and math.isfinite(self.c_v)):
            raise ValueError("c_g and c_v must be finite.")

    @property
    def d(self) -> int:
        return int(self.g_vec.size)

    def forward(self, x: np.ndarray, dtype: np.dtype | str = np.float32) -> np.ndarray:
        """Evaluate elementwise over `(d,)`, `(T, d)`, or `(B, T, d)` inputs."""
        dt = np.dtype(dtype)
        arr = np.asarray(x, dtype=dt)
        if arr.ndim < 1 or arr.shape[-1] != self.d:
            raise ValueError(f"Expected last dimension {self.d}, got shape {arr.shape}.")
        g = self.g_vec.astype(dt, copy=False)
        v = self.v_vec.astype(dt, copy=False)
        w = self.w_out.astype(dt, copy=False)
        b = self.baseline.astype(dt, copy=False)
        cg = dt.type(self.c_g)
        cv = dt.type(self.c_v)
        gate_act = np.maximum(dt.type(0.0), arr @ g + cg)
        up_val = arr @ v + cv
        coeff = (gate_act * up_val)[..., None]
        return (coeff * w + b).astype(dt)

    __call__ = forward

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y_S: np.ndarray,
        *,
        baseline: np.ndarray | None = None,
        g_init: np.ndarray | None = None,
        c_g_init: float = 0.0,
        n_iters: int = 25,
        ridge: float = 1e-6,
    ) -> "BranchlessGateReplacement":
        """Fit `max(0, x @ g + c_g) * (x @ v + c_v) * w_out + baseline` on Stage-A data via ALS."""
        Xa = np.asarray(X, dtype=np.float64)
        Ya = np.asarray(y_S, dtype=np.float64)
        if Xa.ndim != 2 or Ya.ndim != 2 or Xa.shape != Ya.shape:
            raise ValueError("Expected X and y_S of matching shape (N, d).")
        n, d = Xa.shape
        if n < 2:
            raise ValueError("Need at least 2 calibration samples.")

        base = np.zeros(d, dtype=np.float64) if baseline is None else np.asarray(baseline, dtype=np.float64)
        Yc = Ya - base[None, :]
        if float(np.linalg.norm(Yc)) == 0.0:
            z = np.zeros(d, dtype=np.float64)
            return cls(g_vec=z, v_vec=z, w_out=z, baseline=base)

        # Rank-1 output write direction from SVD of centered residual.
        _, _, vt = np.linalg.svd(Yc, full_matrices=False)
        w_out = vt[0]
        target = Yc @ w_out

        # Build augmented design [X, 1] for joint (vec, scalar_shift) ridge solves.
        X_aug = np.hstack([Xa, np.ones((n, 1), dtype=np.float64)])
        reg = ridge * np.eye(d + 1, dtype=np.float64)
        reg[d, d] = 0.0  # do not shrink intercept

        def _solve_weighted(weight_vec: np.ndarray, y_tgt: np.ndarray) -> np.ndarray:
            Xw = X_aug * weight_vec[:, None]
            return np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ y_tgt)

        if g_init is not None:
            g_cur = np.asarray(g_init, dtype=np.float64).copy()
            c_g = float(c_g_init)
        else:
            # Energy-correlation initializer (Stein's lemma) biased slightly positive to avoid dead ReLU.
            energy = np.abs(target)
            ec = energy - energy.mean()
            corr = (Xa - Xa.mean(axis=0)).T @ ec
            if float(np.linalg.norm(corr)) > 0.0:
                g_cur = corr / np.linalg.norm(corr)
            else:
                g_cur = np.zeros(d, dtype=np.float64)
                g_cur[0] = 1.0
            c_g = float(-np.quantile(Xa @ g_cur, 0.25))

        v_cur = np.zeros(d, dtype=np.float64)
        c_v = 0.0
        for _ in range(max(1, n_iters)):
            a = np.maximum(0.0, Xa @ g_cur + c_g)
            if not np.any(a > 0.0):
                # Re-center gate bias so at least half the samples are active.
                c_g = float(-np.median(Xa @ g_cur))
                a = np.maximum(0.0, Xa @ g_cur + c_g)
            theta_v = _solve_weighted(a, target)
            v_cur = theta_v[:d]
            c_v = float(theta_v[d])

            # Keep gate scale unit-norm (absorb scale into v_cur, c_v) for conditioning.
            b = Xa @ v_cur + c_v
            active = (Xa @ g_cur + c_g) > 0.0
            if np.sum(active) >= 2:
                Xw = X_aug[active] * b[active, None]
                theta_g = np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ target[active])
                g_norm = float(np.linalg.norm(theta_g[:d]))
                if g_norm > 0.0:
                    g_cur = theta_g[:d] / g_norm
                    c_g = float(theta_g[d] / g_norm)
                    v_cur = v_cur * g_norm
                    c_v = c_v * g_norm

        # Final closed-form v update aligned with normalized gate.
        a = np.maximum(0.0, Xa @ g_cur + c_g)
        if np.any(a > 0.0):
            theta_v = _solve_weighted(a, target)
            v_cur = theta_v[:d]
            c_v = float(theta_v[d])

        return cls(g_vec=g_cur, v_vec=v_cur, w_out=w_out, baseline=base, c_g=c_g, c_v=c_v)

    def byte_params(
        self,
        *,
        param_dtype: str = "bf16",
        include_baseline: bool = True,
        include_shifts: bool = True,
    ) -> dict[str, Any]:
        return {
            "d": self.d,
            "param_dtype": param_dtype,
            "include_baseline": include_baseline,
            "include_shifts": include_shifts,
        }

    def emit_aim_net(
        self,
        name: str = "ffn_group_mul_gate",
        *,
        seq_len: int = 1,
        weights_file: str | None = None,
        weights_sha256: str | None = None,
        opset: int = 17,
        ir_version: int = 8,
    ) -> str:
        """Emit valid base AIM `net` (NO `if`) supporting token-parallel `(seq_len, d)` tensors."""
        _check_ident(name)
        if seq_len < 1:
            raise ValueError("seq_len must be >= 1.")
        wfile = weights_file or f"{name}.safetensors"
        sha = _validate_sha256(weights_sha256) if weights_sha256 else _placeholder_sha256(wfile)
        d = self.d
        cg_lit = _fmt_float(self.c_g)
        cv_lit = _fmt_float(self.c_v)
        return "\n".join([
            f"opset {opset} ir {ir_version}",
            "",
            f'weights "{wfile}" sha256 "{sha}"',
            f"weight g_vec: [f32; {d}, 1]",
            f"weight v_vec: [f32; {d}, 1]",
            f"weight w_out: [f32; 1, {d}]",
            f"weight baseline: [f32; 1, {d}]",
            "",
            f"net {name}(x: [f32; {seq_len}, {d}]) -> [f32; {seq_len}, {d}] {{",
            "    let g_lin = x @ g_vec",
            f"    let c_g = vector_f32(values=[{cg_lit}])",
            "    let g_shift = g_lin + c_g",
            "    let g_act = relu(g_shift)",
            "    let v_lin = x @ v_vec",
            f"    let c_v = vector_f32(values=[{cv_lit}])",
            "    let v_shift = v_lin + c_v",
            "    let coeff = g_act * v_shift",
            "    let scaled = coeff * w_out",
            "    let y = scaled + baseline",
            "    return y",
            "}",
            "",
        ])


# ---------------------------------------------------------------------------
# (3) Exact byte-accounting calculator & k_min break-even
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ByteBreakdown:
    """Itemized byte cost of an AIM replacement for one SwiGLU group S."""

    family: str
    payload_bytes: int
    index_bytes: int
    header_bytes: int
    total_bytes: int
    details: dict[str, int | str] = field(default_factory=dict)


def bytes_removed(
    d: int,
    k: int,
    dtype: str = "bf16",
    *,
    include_bias: bool = False,
    down_kept: bool = False,
) -> int:
    """Exact bytes removed when pruning/extracting k SwiGLU neurons of width d.

    For bias-free SwiGLU (SmolLM2):
        - down_kept=False (default): removes gate[S], up[S], down[:, S] => 3 * k * d elements.
        - down_kept=True: keeps down[:, S] (replacement outputs k activations) => 2 * k * d elements.
    With MLP biases (`include_bias=True`):
        also removes gate_bias[S] (k) and up_bias[S] (k) => + 2 * k elements.
    """
    if d <= 0:
        raise ValueError("d must be positive.")
    if k < 0:
        raise ValueError("k must be non-negative.")
    eb = _validate_dtype(dtype)
    factor = 2 if down_kept else 3
    elems = factor * k * d + (2 * k if include_bias else 0)
    return int(math.ceil(elems * eb))


def _merge_headers(headers: Mapping[str, int] | None) -> dict[str, int]:
    merged = dict(DEFAULT_HEADERS)
    if headers is not None:
        for key, val in headers.items():
            if val < 0:
                raise ValueError(f"Header overhead {key!r} must be non-negative.")
            merged[key] = int(val)
    return merged


def bytes_added(
    family: str,
    params: Mapping[str, Any],
    headers: Mapping[str, int] | None = None,
) -> ByteBreakdown:
    """Compute exact byte cost of replacing MLP_S with an AIM family.

    Supported `family` values:
        - "token_lookup": full sparse token table (m rows x d)
        - "token_lookup_low_rank": low-rank token table (m rows x r + r x d)
        - "directional_gate_rank1": if u^T x > tau { ((x@v_in)+c_in)*w_out + b_out } else { baseline }
        - "directional_gate_affine": if u^T x > tau { (x@A)@B + b_out } else { baseline }
        - "directional_gate_constant": if u^T x > tau { b_then } else { baseline }
        - "custom": explicit num_params, param_dtype, index_bytes, num_tensors, num_nodes, has_if
    """
    hdr = _merge_headers(headers)
    index_bytes = 0
    num_tensors = 0
    num_nodes = 0
    has_if = False
    details: dict[str, int | str] = {}

    if family in ("token_lookup", "token_lookup_low_rank"):
        m = int(params["m"])
        d = int(params["d"])
        if m < 0 or d <= 0:
            raise ValueError("Require m >= 0 and d > 0.")
        eb = _validate_dtype(str(params.get("table_dtype", "bf16")))
        has_fallback_row = bool(params.get("has_fallback_row", True))
        m_rows = m + (1 if has_fallback_row else 0)
        index_mode = str(params.get("index_mode", "sparse_ids"))

        if index_mode == "sparse_ids":
            id_bytes = int(params.get("id_bytes", 4))
            index_bytes = m * id_bytes
        elif index_mode == "dense_map":
            vocab_size = int(params["vocab_size"])
            id_bytes = int(params.get("id_bytes", 2))
            index_bytes = vocab_size * id_bytes
        elif index_mode == "none":
            index_bytes = 0
        else:
            raise ValueError(f"Unknown index_mode {index_mode!r}.")

        if family == "token_lookup":
            payload_elems = m_rows * d
            num_tensors = 1 + (1 if index_bytes > 0 else 0)
            num_nodes = 2  # gather + add into MLP_{S^c}
            details["table_elems"] = m_rows * d
        else:
            r = int(params["rank"])
            if r < 1:
                raise ValueError("Low-rank token table requires rank >= 1.")
            include_baseline = bool(params.get("include_baseline", True))
            base_elems = d if include_baseline else 0
            payload_elems = m_rows * r + r * d + base_elems
            num_tensors = 2 + (1 if include_baseline else 0) + (1 if index_bytes > 0 else 0)
            # gather, matmul, optional add(baseline), add into MLP_{S^c}
            num_nodes = 3 + (1 if include_baseline else 0)
            details["u_elems"] = m_rows * r
            details["v_elems"] = r * d
            details["baseline_elems"] = base_elems
        payload_bytes = int(math.ceil(payload_elems * eb))
        details["param_dtype_bytes"] = str(eb) if eb != int(eb) else int(eb)
        details["m_rows"] = m_rows
        details["index_mode"] = index_mode

    elif family == "directional_gate_rank1":
        d = int(params["d"])
        if d <= 0:
            raise ValueError("Require d > 0.")
        eb = _validate_dtype(str(params.get("param_dtype", "bf16")))
        include_bias = bool(params.get("include_bias", True))
        include_baseline = bool(params.get("include_baseline", True))
        include_c_in = bool(params.get("include_c_in", True))
        # u (d), v_in (d), w_out (d), optional b_out (d), optional baseline (d)
        # Note tau and c_in are vector_f32 scalar constants (4 bytes each in ONNX Constant FP32).
        vec_elems = 3 * d + (d if include_bias else 0) + (d if include_baseline else 0)
        scalar_f32_count = 1 + (1 if include_c_in else 0)
        payload_bytes = int(math.ceil(vec_elems * eb)) + scalar_f32_count * 4
        num_tensors = 3 + int(include_bias) + int(include_baseline)
        # matmul(u), reducemax, const(tau), Greater, If, matmul(v_in), [const(c_in), add(c_in)], mul(w_out), [add(b_out)], add(MLP_{S^c})
        num_nodes = 8 + 2 * int(include_c_in) + int(include_bias)
        has_if = True
        details["vec_elems"] = vec_elems
        details["scalar_f32_constants"] = scalar_f32_count
        details["param_dtype_bytes"] = str(eb) if eb != int(eb) else int(eb)

    elif family == "directional_gate_affine":
        d = int(params["d"])
        r = int(params.get("rank", 1))
        if d <= 0 or r < 1:
            raise ValueError("Require d > 0 and rank >= 1.")
        eb = _validate_dtype(str(params.get("param_dtype", "bf16")))
        include_bias = bool(params.get("include_bias", True))
        include_baseline = bool(params.get("include_baseline", True))
        vec_elems = d + 2 * r * d + (d if include_bias else 0) + (d if include_baseline else 0)
        scalar_f32_count = 1  # tau
        payload_bytes = int(math.ceil(vec_elems * eb)) + scalar_f32_count * 4
        num_tensors = 3 + int(include_bias) + int(include_baseline)
        num_nodes = 8 + int(include_bias)
        has_if = True
        details["vec_elems"] = vec_elems
        details["rank"] = r
        details["scalar_f32_constants"] = scalar_f32_count
        details["param_dtype_bytes"] = str(eb) if eb != int(eb) else int(eb)

    elif family == "directional_gate_constant":
        d = int(params["d"])
        if d <= 0:
            raise ValueError("Require d > 0.")
        eb = _validate_dtype(str(params.get("param_dtype", "bf16")))
        include_baseline = bool(params.get("include_baseline", True))
        vec_elems = 2 * d + (d if include_baseline else 0)
        scalar_f32_count = 1  # tau
        payload_bytes = int(math.ceil(vec_elems * eb)) + scalar_f32_count * 4
        num_tensors = 2 + int(include_baseline)
        num_nodes = 6
        has_if = True
        details["vec_elems"] = vec_elems
        details["scalar_f32_constants"] = scalar_f32_count
        details["param_dtype_bytes"] = str(eb) if eb != int(eb) else int(eb)

    elif family == "branchless_mul_gate":
        d = int(params["d"])
        if d <= 0:
            raise ValueError("Require d > 0.")
        eb = _validate_dtype(str(params.get("param_dtype", "bf16")))
        include_baseline = bool(params.get("include_baseline", True))
        include_shifts = bool(params.get("include_shifts", True))
        # g_vec (d), v_vec (d), w_out (d), optional baseline (d), optional scalar f32 shifts (c_g, c_v)
        vec_elems = 3 * d + (d if include_baseline else 0)
        scalar_f32_count = 2 if include_shifts else 0
        payload_bytes = int(math.ceil(vec_elems * eb)) + scalar_f32_count * 4
        num_tensors = 3 + int(include_baseline)
        # matmul(g), relu, matmul(v), mul(g,v), mul(w_out), add(MLP_{S^c})
        # + optional [const(c_g), add(c_g), const(c_v), add(c_v)] + optional add(baseline)
        num_nodes = 6 + (4 if include_shifts else 0) + int(include_baseline)
        has_if = False
        details["vec_elems"] = vec_elems
        details["scalar_f32_constants"] = scalar_f32_count
        details["param_dtype_bytes"] = str(eb) if eb != int(eb) else int(eb)

    elif family == "custom":
        eb = _validate_dtype(str(params.get("param_dtype", "bf16")))
        payload_bytes = int(math.ceil(int(params["num_params"]) * eb))
        index_bytes = int(params.get("index_bytes", 0))
        num_tensors = int(params.get("num_tensors", 1))
        num_nodes = int(params.get("num_nodes", 1))
        has_if = bool(params.get("has_if", False))
        details["num_params"] = int(params["num_params"])
        details["param_dtype_bytes"] = str(eb) if eb != int(eb) else int(eb)
    else:
        raise ValueError(f"Unknown family {family!r}.")

    header_bytes = (
        num_tensors * (hdr["safetensors_header_bytes_per_tensor"] + hdr["onnx_init_bytes_per_tensor"])
        + num_nodes * hdr["onnx_node_bytes"]
        + (hdr["onnx_if_overhead_bytes"] if has_if else 0)
        + hdr["aim_text_bytes"]
        + hdr["fixed_overhead_bytes"]
        + hdr["group_split_overhead_bytes"]
    )
    details["num_tensors"] = num_tensors
    details["num_nodes"] = num_nodes
    details["has_if"] = int(has_if)
    details["header_bytes"] = header_bytes

    total = payload_bytes + index_bytes + header_bytes
    return ByteBreakdown(
        family=family,
        payload_bytes=int(payload_bytes),
        index_bytes=int(index_bytes),
        header_bytes=int(header_bytes),
        total_bytes=int(total),
        details=details,
    )


def min_profitable_k(
    d: int,
    H: int,
    family: str,
    params: Mapping[str, Any],
    *,
    dtype: str = "bf16",
    headers: Mapping[str, int] | None = None,
    include_bias: bool = False,
    down_kept: bool = False,
    linear_cost_per_neuron_bytes: float = 0.0,
    require_strict: bool = True,
) -> dict[str, Any]:
    """Compute minimum SwiGLU group size k_min where replacement pays for itself in bytes.

    General break-even with fixed cost F = bytes_added and linear per-neuron cost c:
        removed(k) - (F + c * k) > 0   <=>   k * (b_rem_per_neuron - c) > F
        For strict profitability (b_rem_per_neuron > c):
            k_min = floor(F / (b_rem_per_neuron - c)) + 1
    where b_rem_per_neuron = (2 if down_kept else 3) * d * elem_bytes (+ 2 * elem_bytes if bias).
    Arithmetic uses exact `fractions.Fraction` so non-dyadic decimal `c` never violates strict ΔB > 0.

    Note: when `down_kept=True`, the built-in Family A/B byte formulas still bill `d`-dim output
    vectors (appropriate only when returning full width); pass `family="custom"` to price `k`-dim
    intermediate-space replacement outputs directly.
    """
    if d <= 0 or H <= 0:
        raise ValueError("d and H must be positive.")
    if linear_cost_per_neuron_bytes < 0:
        raise ValueError("linear_cost_per_neuron_bytes must be non-negative.")
    eb = _validate_dtype(dtype)
    added = bytes_added(family, params, headers=headers)
    factor = 2 if down_kept else 3
    bytes_per_neuron_f = (factor * d + (2 if include_bias else 0)) * eb
    if bytes_per_neuron_f != int(bytes_per_neuron_f):
        raise ValueError(f"Non-integer bytes per neuron ({bytes_per_neuron_f}) for d={d}, dtype={dtype}.")
    bytes_per_neuron = int(bytes_per_neuron_f)
    c_frac = Fraction(str(linear_cost_per_neuron_bytes))
    c = float(linear_cost_per_neuron_bytes)
    net_per_neuron_frac = Fraction(bytes_per_neuron) - c_frac
    net_per_neuron = float(net_per_neuron_frac)
    full_mlp_bytes = bytes_removed(d, H, dtype=dtype, include_bias=include_bias, down_kept=False)

    if net_per_neuron_frac <= 0:
        return {
            "d": d,
            "H": H,
            "dtype": dtype,
            "family": family,
            "down_kept": down_kept,
            "bytes_per_neuron": bytes_per_neuron,
            "linear_cost_per_neuron_bytes": c,
            "net_per_neuron_bytes": net_per_neuron,
            "bytes_added": added,
            "k_min": None,
            "k_min_payload_only": None,
            "feasible": False,
            "reason": "non_positive_net_saving_per_neuron",
            "bytes_removed_at_k_min": None,
            "bytes_added_total_at_k_min": None,
            "net_savings_bytes_at_k_min": None,
            "gross_neuron_fraction_of_H": None,
            "group_fraction_of_H": None,
            "net_layer_saving_fraction": None,
            "full_mlp_bytes": full_mlp_bytes,
        }

    def _solve_k(fixed_cost: int) -> int:
        f_frac = Fraction(fixed_cost)
        if require_strict:
            q = f_frac // net_per_neuron_frac
            return int(q) + 1
        if f_frac <= 0:
            return 0
        q, rem = divmod(f_frac.numerator * net_per_neuron_frac.denominator, f_frac.denominator * net_per_neuron_frac.numerator)
        return int(q) + (1 if rem else 0)

    k_min = _solve_k(added.total_bytes)
    k_param_only = _solve_k(added.payload_bytes)
    removed_at_k = bytes_removed(d, k_min, dtype=dtype, include_bias=include_bias, down_kept=down_kept)
    total_added_at_k_frac = Fraction(added.total_bytes) + c_frac * k_min
    net_savings_frac = Fraction(removed_at_k) - total_added_at_k_frac
    total_added_at_k = float(total_added_at_k_frac)
    net_savings = float(net_savings_frac)

    return {
        "d": d,
        "H": H,
        "dtype": dtype,
        "family": family,
        "down_kept": down_kept,
        "bytes_per_neuron": bytes_per_neuron,
        "linear_cost_per_neuron_bytes": c,
        "net_per_neuron_bytes": net_per_neuron,
        "bytes_added": added,
        "k_min": int(k_min),
        "k_min_payload_only": int(k_param_only),
        "feasible": bool(k_min <= H),
        "bytes_removed_at_k_min": removed_at_k,
        "bytes_added_total_at_k_min": total_added_at_k,
        "net_savings_bytes_at_k_min": net_savings,
        "gross_neuron_fraction_of_H": float(k_min / H),
        "group_fraction_of_H": float(k_min / H),
        "net_layer_saving_fraction": float(net_savings / full_mlp_bytes),
        "full_mlp_bytes": full_mlp_bytes,
    }


def smollm2_breakeven_table(
    *,
    dtype: str = "bf16",
    headers: Mapping[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Compute k_min break-even table for SmolLM2-135M and SmolLM2-360M."""
    rows: list[dict[str, Any]] = []
    for model_name, spec in SMOLLM2_SPECS.items():
        d = spec["d"]
        H = spec["H"]
        vocab = spec["vocab_size"]
        configs: list[tuple[str, str, dict[str, Any]]] = [
            ("A: tok_lookup m=16 full", "token_lookup", {"m": 16, "d": d, "table_dtype": dtype, "index_mode": "sparse_ids", "id_bytes": 4}),
            ("A: tok_lookup m=64 full", "token_lookup", {"m": 64, "d": d, "table_dtype": dtype, "index_mode": "sparse_ids", "id_bytes": 4}),
            ("A: tok_lookup m=64 r=4", "token_lookup_low_rank", {"m": 64, "d": d, "rank": 4, "table_dtype": dtype, "index_mode": "sparse_ids", "id_bytes": 4}),
            ("A: tok_lookup m=128 r=8", "token_lookup_low_rank", {"m": 128, "d": d, "rank": 8, "table_dtype": dtype, "index_mode": "sparse_ids", "id_bytes": 4}),
            ("A: tok_lookup m=64 r=4 (dense map)", "token_lookup_low_rank", {"m": 64, "d": d, "rank": 4, "table_dtype": dtype, "index_mode": "dense_map", "id_bytes": 1, "vocab_size": vocab}),
            ("B: dir_gate constant", "directional_gate_constant", {"d": d, "param_dtype": dtype}),
            ("B: dir_gate rank1", "directional_gate_rank1", {"d": d, "param_dtype": dtype}),
            ("B: dir_gate affine r=2", "directional_gate_affine", {"d": d, "rank": 2, "param_dtype": dtype}),
            ("B: dir_gate affine r=4", "directional_gate_affine", {"d": d, "rank": 4, "param_dtype": dtype}),
        ]
        for label, fam, params in configs:
            entry = min_profitable_k(d, H, fam, params, dtype=dtype, headers=headers)
            entry["model"] = model_name
            entry["label"] = label
            rows.append(entry)
    return rows


def _format_cli_summary() -> str:
    lines = ["SmolLM2 byte break-even summary (strict net savings, default headers):"]
    for dt in ("bf16", "fp32"):
        lines.append(f"\n=== dtype = {dt} ===")
        for row in smollm2_breakeven_table(dtype=dt):
            b = row["bytes_added"]
            lines.append(
                f"{row['model']:13s} | {row['label']:34s} | "
                f"added={b.total_bytes:7d} B (pay={b.payload_bytes:6d}, idx={b.index_bytes:5d}, hdr={b.header_bytes:4d}) | "
                f"3d*B={row['bytes_per_neuron']:5d} B | k_min={row['k_min']:3d} "
                f"(pay_only={row['k_min_payload_only']:3d}) | feasible={row['feasible']}"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    print(_format_cli_summary())
