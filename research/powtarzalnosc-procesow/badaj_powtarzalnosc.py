"""Cross-process repeatability & first-divergent-layer diagnostic harness (Track 4).

Implements the pre-committed protocol from PLAN_POWTARZALNOSC.md (ROADMAP.pl.md item 9 & line 77):
  - Synthesizes a 4-layer SwiGLU AIM `.multi.aim` + `.aimdata` network with explicit
    intermediate outputs `(layer_0, layer_1, layer_2, layer_3, logits)` and a synthetic
    block-precision selector (`block_hi_prec`).
  - Compiles strictly via real `aim_lang.net.multi.read_multi(..., inspect=False)` -> ONNX ->
    `onnxruntime.InferenceSession` (`CPUExecutionProvider`).
  - Spawns fresh OS subprocesses (`sys.executable -I -B`, plus `sys.executable -s -P -B`
    when explicitly sweeping `PYTHONHASHSEED = 0..11` because CPython `-I` implies `-E`).
  - Implements `locate_first_divergent_layer(trace_ref, trace_cand)` returning exact
    `(layer_idx, tensor_name, max_ulp_f32, max_abs_diff, first_flat_index, bitwise_identical)`.
  - Includes 3 controlled fault-injection modes:
      (a) `unseeded_set_tiebreak` (block selector tie-break over Python `set` order)
      (b) `stateful_first_call_drift` (call #1 differs from calls #2..#4 starting at L=2)
      (c) `reordered_reduction_ulp_drift` (FP32 summation reordering injecting 1-4 ULP at L=1)

Strictly read-only consumer of the AIM repository (`aim_lang.net.multi` and `research/punkt6-ffn`). Writes ONLY inside its target output directory.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from typing import Any, Mapping, NamedTuple, Sequence

# Ensure isolated runs (`python -I -B` or `python -s -P -B`) can import local & read-only AIM modules
# without writing any bytecode.
SCRIPT_DIR = Path(__file__).resolve().parent
AIM_REPO_DIR = Path(os.environ.get("AIM_REPO_ROOT", str(SCRIPT_DIR.parents[1]))).resolve()
PUNKT6_DIR = AIM_REPO_DIR / "research" / "punkt6-ffn"
for _p in (SCRIPT_DIR, AIM_REPO_DIR, PUNKT6_DIR):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

from aim_lang.net.multi import read_multi  # noqa: E402
import ffn_net_exporter as exporter  # noqa: E402


# ---------------------------------------------------------------------------
# Protocol constants (pre-committed in PLAN_POWTARZALNOSC.md)
# ---------------------------------------------------------------------------

PROTOCOL_VERSION = "track4-repeatability-1.0"
DEFAULT_TRIAL_BUDGET_K = 12
DEFAULT_SEQ_CALLS_M = 4

BATCH_TEXTS = 3
SEQ_LEN = 8
MODEL_DIM = 32
FFN_HIDDEN = 64
VOCAB_SIZE = 48
NUM_LAYERS = 4

WEIGHT_SEED = 20270102
INPUT_SEED = 20270103

BLOCK_NAMES: tuple[str, ...] = ("L0_block", "L1_block", "L2_block", "L3_block")
BLOCK_SENSITIVITY_SCORES: dict[str, float] = {
    "L0_block": 0.50,  # Exact tie with L1_block
    "L1_block": 0.50,  # Exact tie with L0_block
    "L2_block": 0.15,
    "L3_block": 0.92,
}
HIGH_PREC_BUDGET = 2

NETWORK_OUTPUT_NAMES: tuple[str, ...] = (
    "layer_0",
    "layer_1",
    "layer_2",
    "layer_3",
    "logits",
)
FULL_TRACE_NAMES: tuple[str, ...] = ("block_precision_mask", *NETWORK_OUTPUT_NAMES)

L2_COLD_DRIFT_MAGNITUDE = np.float32(1.25e-3)

VALID_FAULT_MODES: tuple[str, ...] = (
    "clean",
    "unseeded_set_tiebreak",
    "stateful_first_call_drift",
    "reordered_reduction_ulp_drift",
)

VALID_OPT_LEVELS: dict[str, ort.GraphOptimizationLevel] = {
    "DISABLE_ALL": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "ENABLE_ALL": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}

EXPECTED_ORT_CONFIG_KEYS: frozenset[str] = frozenset({
    "C1_1t_noopt",
    "C2_1t_opt",
    "C3_4t_noopt",
    "C4_4t_opt",
})

EXPECTED_CROSS_CONFIG_PAIRS: frozenset[str] = frozenset({
    "C1_1t_noopt_vs_C2_1t_opt",
    "C1_1t_noopt_vs_C3_4t_noopt",
    "C2_1t_opt_vs_C4_4t_opt",
    "C3_4t_noopt_vs_C4_4t_opt",
    "C1_1t_noopt_vs_C4_4t_opt",
})


# ---------------------------------------------------------------------------
# Core numerical / ULP / hashing / localization utilities
# ---------------------------------------------------------------------------

class DivergenceLocation(NamedTuple):
    """Exact 6-tuple returned by `locate_first_divergent_layer`."""

    layer_idx: int | None
    tensor_name: str | None
    max_ulp_f32: int | None
    max_abs_diff: float
    first_flat_index: int | None
    bitwise_identical: bool


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def array_raw_bytes(arr: np.ndarray) -> bytes:
    """Return canonical little-endian C-contiguous raw bytes for any supported numpy array."""
    a = np.asarray(arr)
    if a.dtype == np.float32:
        return np.ascontiguousarray(a, dtype="<f4").tobytes(order="C")
    if a.dtype == np.int64:
        return np.ascontiguousarray(a, dtype="<i8").tobytes(order="C")
    if a.dtype == np.float64:
        return np.ascontiguousarray(a, dtype="<f8").tobytes(order="C")
    if a.dtype == np.int32:
        return np.ascontiguousarray(a, dtype="<i4").tobytes(order="C")
    return np.ascontiguousarray(a).tobytes(order="C")


def sha256_array(arr: np.ndarray) -> str:
    return sha256_bytes(array_raw_bytes(arr))


def encode_array_b64(arr: np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr)
    raw = array_raw_bytes(a)
    return {
        "dtype": str(a.dtype),
        "shape": [int(s) for s in a.shape],
        "sha256": sha256_bytes(raw),
        "b64": base64.b64encode(raw).decode("ascii"),
    }


def decode_array_b64(payload: Mapping[str, Any]) -> np.ndarray:
    raw = base64.b64decode(payload["b64"].encode("ascii"))
    dt = np.dtype(payload["dtype"])
    le_dt = dt.newbyteorder("<") if dt.itemsize > 1 else dt
    shape = tuple(int(s) for s in payload["shape"])
    arr = np.frombuffer(raw, dtype=le_dt).reshape(shape).astype(dt, copy=True)
    if sha256_array(arr) != payload["sha256"]:
        raise ValueError("SHA-256 mismatch while decoding serialized trace array.")
    return arr


def max_ulp_diff_f32(a: np.ndarray, b: np.ndarray) -> int:
    """Compute exact max IEEE-754 float32 ULP distance between two finite float32 arrays.

    Maps signed-magnitude IEEE-754 float32 bits to monotonic int64 order; -0.0 and +0.0 both
    map to 0 (note: bitwise equality is tracked separately so +0.0 vs -0.0 is still caught).
    """
    af = np.ascontiguousarray(a, dtype=np.float32)
    bf = np.ascontiguousarray(b, dtype=np.float32)
    if af.shape != bf.shape:
        raise ValueError(f"Shape mismatch in max_ulp_diff_f32: {af.shape} != {bf.shape}.")
    if af.size == 0:
        return 0
    if not (np.all(np.isfinite(af)) and np.all(np.isfinite(bf))):
        raise ValueError("Non-finite values encountered in ULP calculation.")

    ia = af.view(np.int32).astype(np.int64)
    ib = bf.view(np.int32).astype(np.int64)
    oa = np.where(ia < 0, (-2147483648) - ia, ia)
    ob = np.where(ib < 0, (-2147483648) - ib, ib)
    return int(np.max(np.abs(oa - ob)))


def _normalize_trace(
    trace: Mapping[str, np.ndarray] | Sequence[tuple[str, np.ndarray]],
) -> list[tuple[str, np.ndarray]]:
    if isinstance(trace, Mapping):
        return [(str(k), np.asarray(v)) for k, v in trace.items()]
    return [(str(k), np.asarray(v)) for k, v in trace]


def _logical_stage_index(name: str, pos: int, all_names: Sequence[str]) -> int:
    """Return canonical layer index: -1 for block_precision_mask, k for layer_k, N for logits."""
    if name == "block_precision_mask":
        return -1
    m = re.fullmatch(r"layer_(\d+)", name)
    if m is not None:
        return int(m.group(1))
    if name == "logits":
        layer_nums = [
            int(lm.group(1))
            for n in all_names
            for lm in [re.fullmatch(r"layer_(\d+)", n)]
            if lm is not None
        ]
        if layer_nums:
            return max(layer_nums) + 1
    return pos


def compare_tensor_pair(ref: np.ndarray, cand: np.ndarray) -> dict[str, Any]:
    """Compare two tensors with exact raw-bit equality, IEEE-754 f32 ULP, and max_abs_diff."""
    a = np.asarray(ref)
    b = np.asarray(cand)
    if a.shape != b.shape or a.dtype != b.dtype:
        return {
            "shape_match": a.shape == b.shape,
            "dtype_match": a.dtype == b.dtype,
            "bitwise_identical": False,
            "max_ulp_f32": None,
            "max_abs_diff": float("inf"),
            "first_flat_index": 0,
            "num_differing_elements": -1,
            "sha256_ref": sha256_array(a),
            "sha256_cand": sha256_array(b),
        }

    if a.dtype == np.float32:
        ua = np.ascontiguousarray(a, dtype="<f4").view("<u4").ravel()
        ub = np.ascontiguousarray(b, dtype="<f4").view("<u4").ravel()
        bit_diff = ua != ub
        bitwise_eq = bool(not np.any(bit_diff))
        first_idx = None if bitwise_eq else int(np.flatnonzero(bit_diff)[0])
        num_diff = int(np.sum(bit_diff))
        both_finite = bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b)))
        if both_finite:
            ulp = 0 if bitwise_eq else max_ulp_diff_f32(a, b)
            max_abs = 0.0 if bitwise_eq else float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        else:
            ulp = None
            max_abs = 0.0 if bitwise_eq else float("inf")
        return {
            "shape_match": True,
            "dtype_match": True,
            "bitwise_identical": bitwise_eq,
            "max_ulp_f32": ulp,
            "max_abs_diff": max_abs,
            "first_flat_index": first_idx,
            "num_differing_elements": num_diff,
            "sha256_ref": sha256_array(a),
            "sha256_cand": sha256_array(b),
        }

    # Integer / non-f32 tensor (e.g. i64 block_precision_mask)
    fa = np.ascontiguousarray(a).ravel()
    fb = np.ascontiguousarray(b).ravel()
    diff_mask = fa != fb
    bitwise_eq = bool(not np.any(diff_mask))
    first_idx = None if bitwise_eq else int(np.flatnonzero(diff_mask)[0])
    num_diff = int(np.sum(diff_mask))
    max_abs = 0.0 if bitwise_eq else float(np.max(np.abs(fa.astype(np.float64) - fb.astype(np.float64))))
    return {
        "shape_match": True,
        "dtype_match": True,
        "bitwise_identical": bitwise_eq,
        "max_ulp_f32": None,
        "max_abs_diff": max_abs,
        "first_flat_index": first_idx,
        "num_differing_elements": num_diff,
        "sha256_ref": sha256_array(a),
        "sha256_cand": sha256_array(b),
    }


def locate_first_divergent_layer(
    trace_ref: Mapping[str, np.ndarray] | Sequence[tuple[str, np.ndarray]],
    trace_cand: Mapping[str, np.ndarray] | Sequence[tuple[str, np.ndarray]],
) -> DivergenceLocation:
    """Locate the earliest divergent layer/stage across two ordered execution traces.

    Returns exact 6-tuple `DivergenceLocation`:
        `(layer_idx, tensor_name, max_ulp_f32, max_abs_diff, first_flat_index, bitwise_identical)`
    """
    ref_items = _normalize_trace(trace_ref)
    cand_items = _normalize_trace(trace_cand)
    ref_names = [k for k, _ in ref_items]
    cand_names = [k for k, _ in cand_items]
    if ref_names != cand_names:
        raise ValueError(f"Trace tensor name order mismatch: {ref_names!r} != {cand_names!r}.")

    for pos, ((name, a), (_, b)) in enumerate(zip(ref_items, cand_items, strict=True)):
        metrics = compare_tensor_pair(a, b)
        if not metrics["bitwise_identical"]:
            stage_idx = _logical_stage_index(name, pos, ref_names)
            return DivergenceLocation(
                layer_idx=stage_idx,
                tensor_name=name,
                max_ulp_f32=metrics["max_ulp_f32"],
                max_abs_diff=metrics["max_abs_diff"],
                first_flat_index=metrics["first_flat_index"],
                bitwise_identical=False,
            )

    return DivergenceLocation(
        layer_idx=None,
        tensor_name=None,
        max_ulp_f32=0,
        max_abs_diff=0.0,
        first_flat_index=None,
        bitwise_identical=True,
    )


def summarize_trace_diffs(
    trace_ref: Mapping[str, np.ndarray] | Sequence[tuple[str, np.ndarray]],
    trace_cand: Mapping[str, np.ndarray] | Sequence[tuple[str, np.ndarray]],
) -> list[dict[str, Any]]:
    """Return per-layer diff summary across every stage in the trace."""
    ref_items = _normalize_trace(trace_ref)
    cand_items = _normalize_trace(trace_cand)
    names = [k for k, _ in ref_items]
    if names != [k for k, _ in cand_items]:
        raise ValueError("Trace tensor name mismatch in summarize_trace_diffs.")
    rows: list[dict[str, Any]] = []
    for pos, ((name, a), (_, b)) in enumerate(zip(ref_items, cand_items, strict=True)):
        m = compare_tensor_pair(a, b)
        row = {
            "layer_idx": _logical_stage_index(name, pos, names),
            "tensor_name": name,
            **m,
        }
        if name == "logits" and a.ndim == 3 and a.shape == b.shape:
            per_text = []
            for t_idx in range(a.shape[0]):
                tm = compare_tensor_pair(a[t_idx], b[t_idx])
                arg_ref = np.argmax(a[t_idx], axis=-1).tolist()
                arg_cand = np.argmax(b[t_idx], axis=-1).tolist()
                per_text.append({
                    "text_idx": t_idx,
                    "bitwise_identical": tm["bitwise_identical"],
                    "max_ulp_f32": tm["max_ulp_f32"],
                    "max_abs_diff": tm["max_abs_diff"],
                    "argmax_changed_tokens": int(sum(x != y for x, y in zip(arg_ref, arg_cand))),
                })
            row["per_text_logits"] = per_text
            row["texts_diverged"] = int(sum(not t["bitwise_identical"] for t in per_text))
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Synthetic block-precision selector
# ---------------------------------------------------------------------------

def select_precision_blocks(
    scores: Mapping[str, float] = BLOCK_SENSITIVITY_SCORES,
    budget: int = HIGH_PREC_BUDGET,
    *,
    fault_mode: str = "clean",
) -> dict[str, Any]:
    """Select top-`budget` blocks for FP32 precision (remaining blocks use coarse Q4 weights).

    - Canonical mode: deterministic tie-break `(-score, block_name)`.
    - `unseeded_set_tiebreak`: iterates over a Python `set` of candidate block names and sorts by
      `-score` only; Python's stable Timsort preserves the `PYTHONHASHSEED`-dependent `set` order
      for tied blocks (`L0_block` vs `L1_block`).
    """
    if fault_mode not in VALID_FAULT_MODES:
        raise ValueError(f"Unsupported fault_mode={fault_mode!r}.")

    # Materialize a set from the exact same tuple order so we record the real per-process set order.
    name_set = set(BLOCK_NAMES)
    observed_set_order = list(name_set)

    if fault_mode == "unseeded_set_tiebreak":
        ranked = sorted(name_set, key=lambda name: -float(scores[name]))
    else:
        ranked = sorted(BLOCK_NAMES, key=lambda name: (-float(scores[name]), name))

    selected = ranked[:budget]
    selected_set = set(selected)
    mask = np.array([1 if name in selected_set else 0 for name in BLOCK_NAMES], dtype=np.int64)
    return {
        "selected_blocks": selected,
        "ranked_blocks": ranked,
        "observed_set_order": observed_set_order,
        "block_hi_prec": mask,
        "hash_probe_L0": int(hash("L0_block")),
        "hash_probe_L1": int(hash("L1_block")),
    }


# ---------------------------------------------------------------------------
# Synthetic 4-layer AIM `.multi.aim` + `.aimdata` builder
# ---------------------------------------------------------------------------

def _simulate_coarse_q4(w: np.ndarray) -> np.ndarray:
    """Deterministic symmetric 4-bit per-column fake quantization stored as exact float32."""
    wf = np.asarray(w, dtype=np.float32)
    max_abs = np.max(np.abs(wf), axis=0, keepdims=True)
    scale = np.where(max_abs > 0.0, max_abs / np.float32(7.0), np.float32(1.0)).astype(np.float32)
    q = np.clip(np.round(wf / scale), -7.0, 7.0).astype(np.float32)
    return (q * scale).astype(np.float32)


def generate_synthetic_weights_and_inputs() -> tuple[dict[str, tuple[str, np.ndarray]], np.ndarray]:
    """Deterministically generate all 4-layer weights (FP32 + coarse Q4) and 3-text input batch."""
    rng_w = np.random.default_rng(WEIGHT_SEED)
    tensors: dict[str, tuple[str, np.ndarray]] = {}

    scale_in = np.float32(1.0 / np.sqrt(MODEL_DIM))
    scale_h = np.float32(1.0 / np.sqrt(FFN_HIDDEN))

    for layer in range(NUM_LAYERS):
        gate = (rng_w.standard_normal((MODEL_DIM, FFN_HIDDEN)) * float(scale_in) * 0.45).astype(np.float32)
        up = (rng_w.standard_normal((MODEL_DIM, FFN_HIDDEN)) * float(scale_in) * 0.45).astype(np.float32)
        down = (rng_w.standard_normal((FFN_HIDDEN, MODEL_DIM)) * float(scale_h) * 0.45).astype(np.float32)
        # Positive-shifted bias on layer 1 keeps all terms well-conditioned (zero catastrophic
        # cancellation) so pure FP32 summation reassociation at layer 1 injects cleanly 1..4 ULP.
        if layer == 1:
            bias = (0.75 + rng_w.uniform(0.05, 0.35, size=(1, 1, MODEL_DIM))).astype(np.float32)
        else:
            bias = (rng_w.standard_normal((1, 1, MODEL_DIM)) * 0.15).astype(np.float32)

        tensors[f"gate_{layer}"] = ("F32", gate)
        tensors[f"up_{layer}"] = ("F32", up)
        tensors[f"down_{layer}"] = ("F32", down)
        tensors[f"gate_q_{layer}"] = ("F32", _simulate_coarse_q4(gate))
        tensors[f"up_q_{layer}"] = ("F32", _simulate_coarse_q4(up))
        tensors[f"down_q_{layer}"] = ("F32", _simulate_coarse_q4(down))
        tensors[f"bias_{layer}"] = ("F32", bias)

    lm_head = (rng_w.standard_normal((MODEL_DIM, VOCAB_SIZE)) * float(scale_in) * 0.7).astype(np.float32)
    lm_bias = (rng_w.standard_normal((1, 1, VOCAB_SIZE)) * 0.05).astype(np.float32)
    tensors["lm_head"] = ("F32", lm_head)
    tensors["lm_bias"] = ("F32", lm_bias)

    rng_x = np.random.default_rng(INPUT_SEED)
    # Positive-centered synthetic embeddings for 3 texts (shape [3, 8, 32])
    x_in = (1.15 + rng_x.uniform(-0.35, 0.35, size=(BATCH_TEXTS, SEQ_LEN, MODEL_DIM))).astype(np.float32)
    return tensors, x_in


def emit_synth4_multi_aim(
    aimdata_filename: str,
    aimdata_sha256: str,
    tensors: Mapping[str, tuple[str, np.ndarray]],
    *,
    reordered_l1_reduction: bool = False,
    net_name: str = "synth4_net",
    opset: int = 17,
    ir_version: int = 8,
) -> str:
    """Emit valid AIM `net multi` source with explicit `(layer_0, layer_1, layer_2, layer_3, logits)`."""
    weight_lines = []
    for name, (dt_tag, arr) in tensors.items():
        if dt_tag != "F32":
            raise ValueError(f"Expected F32 initializer {name!r}, got {dt_tag!r}.")
        dims_str = ", ".join(str(int(d)) for d in arr.shape)
        weight_lines.append(f"weight {name}: [f32; {dims_str}]")

    body: list[str] = ["    let one_i64 = Constant(value=i64 1)"]
    for layer in range(NUM_LAYERS):
        prev = "x" if layer == 0 else f"layer_{layer - 1}"
        body.extend([
            f"    let g_hi_{layer} = MatMul({prev}, gate_{layer})",
            f"    let sg_hi_{layer} = Sigmoid(g_hi_{layer})",
            f"    let silu_hi_{layer} = Mul(g_hi_{layer}, sg_hi_{layer})",
            f"    let u_hi_{layer} = MatMul({prev}, up_{layer})",
            f"    let mid_hi_{layer} = Mul(silu_hi_{layer}, u_hi_{layer})",
            f"    let ffn_hi_{layer} = MatMul(mid_hi_{layer}, down_{layer})",
            f"    let g_lo_{layer} = MatMul({prev}, gate_q_{layer})",
            f"    let sg_lo_{layer} = Sigmoid(g_lo_{layer})",
            f"    let silu_lo_{layer} = Mul(g_lo_{layer}, sg_lo_{layer})",
            f"    let u_lo_{layer} = MatMul({prev}, up_q_{layer})",
            f"    let mid_lo_{layer} = Mul(silu_lo_{layer}, u_lo_{layer})",
            f"    let ffn_lo_{layer} = MatMul(mid_lo_{layer}, down_q_{layer})",
            f"    let idx_{layer} = Constant(value=i64 {layer})",
            f"    let sel_{layer} = Gather(block_hi_prec, idx_{layer}, axis=0)",
            f"    let is_hi_{layer} = Equal(sel_{layer}, one_i64)",
            f"    let ffn_{layer} = Where(is_hi_{layer}, ffn_hi_{layer}, ffn_lo_{layer})",
        ])
        if layer == 1 and reordered_l1_reduction:
            # Fault (c): mathematically identical FP32 addition reassociation:
            # canonical: (layer_0 + ffn_1) + bias_1
            # reordered: layer_0 + (ffn_1 + bias_1)
            body.extend([
                "    let ffn_plus_b1 = Add(ffn_1, bias_1)",
                "    let layer_1 = Add(layer_0, ffn_plus_b1)",
            ])
        elif layer == 2:
            body.extend([
                "    let res_2 = Add(layer_1, ffn_2)",
                "    let pre_2 = Add(res_2, bias_2)",
                "    let layer_2 = Add(pre_2, l2_state_bias)",
            ])
        else:
            body.extend([
                f"    let res_{layer} = Add({prev}, ffn_{layer})",
                f"    let layer_{layer} = Add(res_{layer}, bias_{layer})",
            ])

    body.extend([
        "    let logits_raw = MatMul(layer_3, lm_head)",
        "    let logits = Add(logits_raw, lm_bias)",
        "    return (layer_0, layer_1, layer_2, layer_3, logits)",
    ])

    lines = [
        f"opset {opset} ir {ir_version} multi",
        f'weights "{aimdata_filename}" sha256 "{aimdata_sha256}"',
        *weight_lines,
        "",
        f"net {net_name}(",
        f"    x: [f32; {BATCH_TEXTS}, {SEQ_LEN}, {MODEL_DIM}],",
        f"    block_hi_prec: [i64; {NUM_LAYERS}],",
        f"    l2_state_bias: [f32; 1, 1, {MODEL_DIM}]",
        ") -> (",
        f"    [f32; {BATCH_TEXTS}, {SEQ_LEN}, {MODEL_DIM}],",
        f"    [f32; {BATCH_TEXTS}, {SEQ_LEN}, {MODEL_DIM}],",
        f"    [f32; {BATCH_TEXTS}, {SEQ_LEN}, {MODEL_DIM}],",
        f"    [f32; {BATCH_TEXTS}, {SEQ_LEN}, {MODEL_DIM}],",
        f"    [f32; {BATCH_TEXTS}, {SEQ_LEN}, {VOCAB_SIZE}]",
        ") {",
        *body,
        "}",
        "",
    ]
    return "\n".join(lines)


def build_synthetic_assets(assets_dir: Path) -> dict[str, Any]:
    """Generate and persist deterministic `.aimdata`, `.multi.aim` (canonical & reordered L1), and inputs."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    tensors, x_in = generate_synthetic_weights_and_inputs()

    aimdata_name = "synth4_net.aimdata"
    aimdata_bytes, aimdata_sha = exporter.serialize_aimdata("synth4_net", tensors, opset=17, ir_version=8)
    aimdata_path = assets_dir / aimdata_name
    aimdata_path.write_bytes(aimdata_bytes)

    canon_src = emit_synth4_multi_aim(aimdata_name, aimdata_sha, tensors, reordered_l1_reduction=False)
    canon_path = assets_dir / "synth4_net.multi.aim"
    canon_bytes = canon_src.encode("utf-8")
    canon_path.write_bytes(canon_bytes)

    reord_src = emit_synth4_multi_aim(aimdata_name, aimdata_sha, tensors, reordered_l1_reduction=True)
    reord_path = assets_dir / "synth4_net_reordered_l1.multi.aim"
    reord_bytes = reord_src.encode("utf-8")
    reord_path.write_bytes(reord_bytes)

    x_path = assets_dir / "synth4_input_x.npy"
    np.save(x_path, np.ascontiguousarray(x_in, dtype=np.float32))

    # Immediate strict verification via real `aim_lang.net.multi.read_multi`
    model_canon, rep_canon = read_multi(canon_src, canon_path, inspect=False)
    model_reord, rep_reord = read_multi(reord_src, reord_path, inspect=False)

    return {
        "assets_dir": str(assets_dir),
        "aimdata_path": str(aimdata_path),
        "aimdata_sha256": aimdata_sha,
        "aimdata_bytes": len(aimdata_bytes),
        "canon_aim_path": str(canon_path),
        "canon_aim_sha256": sha256_bytes(canon_bytes),
        "canon_onnx_sha256": sha256_bytes(model_canon.SerializeToString()),
        "canon_nodes": int(rep_canon["nodes"]),
        "reordered_aim_path": str(reord_path),
        "reordered_aim_sha256": sha256_bytes(reord_bytes),
        "reordered_onnx_sha256": sha256_bytes(model_reord.SerializeToString()),
        "reordered_nodes": int(rep_reord["nodes"]),
        "input_x_path": str(x_path),
        "input_x_shape": list(x_in.shape),
        "input_x_sha256": sha256_array(x_in),
    }


# ---------------------------------------------------------------------------
# Single-process ORT execution worker (runs inside each fresh OS subprocess)
# ---------------------------------------------------------------------------

def make_ort_session(
    onnx_bytes: bytes,
    *,
    intra_op_threads: int = 1,
    inter_op_threads: int = 1,
    opt_level: str = "DISABLE_ALL",
) -> ort.InferenceSession:
    if opt_level not in VALID_OPT_LEVELS:
        raise ValueError(f"Unsupported opt_level={opt_level!r}; expected {list(VALID_OPT_LEVELS)}.")
    opts = ort.SessionOptions()
    opts.log_severity_level = 4
    opts.intra_op_num_threads = int(intra_op_threads)
    opts.inter_op_num_threads = int(inter_op_threads)
    opts.graph_optimization_level = VALID_OPT_LEVELS[opt_level]
    return ort.InferenceSession(onnx_bytes, opts, providers=["CPUExecutionProvider"])


def run_worker_in_process(
    *,
    aim_path: Path,
    input_x_path: Path,
    num_calls: int = DEFAULT_SEQ_CALLS_M,
    fault_mode: str = "clean",
    intra_op_threads: int = 1,
    inter_op_threads: int = 1,
    opt_level: str = "DISABLE_ALL",
    include_call1_tensors: bool = True,
    include_call2_tensors: bool = False,
) -> dict[str, Any]:
    """Compile `.multi.aim` via `read_multi`, create one ORT session, and run `num_calls` calls."""
    t_start = time.perf_counter()
    source = aim_path.read_text(encoding="utf-8")
    t_compile_0 = time.perf_counter()
    model, multi_report = read_multi(source, aim_path, inspect=False)
    onnx_bytes = model.SerializeToString()
    compile_ms = (time.perf_counter() - t_compile_0) * 1000.0

    t_sess_0 = time.perf_counter()
    session = make_ort_session(
        onnx_bytes,
        intra_op_threads=intra_op_threads,
        inter_op_threads=inter_op_threads,
        opt_level=opt_level,
    )
    session_init_ms = (time.perf_counter() - t_sess_0) * 1000.0

    x_in = np.ascontiguousarray(np.load(input_x_path), dtype=np.float32)
    sel_info = select_precision_blocks(fault_mode=fault_mode)
    block_hi_prec = sel_info["block_hi_prec"]

    # Stateful cold-start hook for fault (b): call #1 sees non-zero state at L=2; calls #2..#M see 0.
    stateful_cold_pending = (fault_mode == "stateful_first_call_drift")

    traces_full: list[dict[str, np.ndarray]] = []
    call_records: list[dict[str, Any]] = []

    for call_idx in range(1, num_calls + 1):
        l2_bias = np.zeros((1, 1, MODEL_DIM), dtype=np.float32)
        if stateful_cold_pending:
            l2_bias[0, 0, 0] = L2_COLD_DRIFT_MAGNITUDE
            stateful_cold_pending = False

        feed = {
            "x": x_in,
            "block_hi_prec": block_hi_prec,
            "l2_state_bias": l2_bias,
        }
        t0 = time.perf_counter()
        raw_outs = session.run(list(NETWORK_OUTPUT_NAMES), feed)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Own copies so ORT buffer reuse cannot alias across calls
        full_trace: dict[str, np.ndarray] = {"block_precision_mask": block_hi_prec.copy()}
        for name, arr in zip(NETWORK_OUTPUT_NAMES, raw_outs, strict=True):
            full_trace[name] = np.ascontiguousarray(arr.copy(), dtype=np.float32)
        traces_full.append(full_trace)

        logits = full_trace["logits"]
        per_text_argmax = [np.argmax(logits[t], axis=-1).tolist() for t in range(logits.shape[0])]
        call_records.append({
            "call_idx": call_idx,
            "latency_ms": elapsed_ms,
            "sha256": {k: sha256_array(v) for k, v in full_trace.items()},
            "per_text_argmax": per_text_argmax,
        })

    # Intra-process cold (#1) vs warm (#2..#M) comparisons + warm-vs-warm (#2 vs #3..#M)
    intra_vs_call1: list[dict[str, Any]] = []
    ref_net_1 = {k: traces_full[0][k] for k in NETWORK_OUTPUT_NAMES}
    for j in range(1, num_calls):
        cand_net = {k: traces_full[j][k] for k in NETWORK_OUTPUT_NAMES}
        loc_full = locate_first_divergent_layer(traces_full[0], traces_full[j])
        loc_net = locate_first_divergent_layer(ref_net_1, cand_net)
        intra_vs_call1.append({
            "pair": f"call_1_vs_call_{j + 1}",
            "first_divergent_full": loc_full._asdict(),
            "first_divergent_net": loc_net._asdict(),
            "per_layer": summarize_trace_diffs(traces_full[0], traces_full[j]),
        })

    warm_vs_warm: list[dict[str, Any]] = []
    if num_calls >= 3:
        for j in range(2, num_calls):
            loc_full = locate_first_divergent_layer(traces_full[1], traces_full[j])
            warm_vs_warm.append({
                "pair": f"call_2_vs_call_{j + 1}",
                "first_divergent_full": loc_full._asdict(),
            })

    total_ms = (time.perf_counter() - t_start) * 1000.0
    result: dict[str, Any] = {
        "pid": os.getpid(),
        "python_flags": {
            "isolated": bool(sys.flags.isolated),
            "no_user_site": bool(sys.flags.no_user_site),
            "safe_path": bool(sys.flags.safe_path),
            "dont_write_bytecode": bool(sys.flags.dont_write_bytecode),
        },
        "env_pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "fault_mode": fault_mode,
        "ort_config": {
            "intra_op_threads": int(intra_op_threads),
            "inter_op_threads": int(inter_op_threads),
            "opt_level": opt_level,
            "providers": session.get_providers(),
        },
        "aim_file": aim_path.name,
        "onnx_sha256": sha256_bytes(onnx_bytes),
        "multi_nodes": int(multi_report["nodes"]),
        "selector": {
            "selected_blocks": sel_info["selected_blocks"],
            "ranked_blocks": sel_info["ranked_blocks"],
            "observed_set_order": sel_info["observed_set_order"],
            "block_hi_prec": sel_info["block_hi_prec"].tolist(),
            "hash_probe_L0": sel_info["hash_probe_L0"],
            "hash_probe_L1": sel_info["hash_probe_L1"],
        },
        "timings_ms": {
            "compile_read_multi_ms": compile_ms,
            "session_init_ms": session_init_ms,
            "calls_ms": [c["latency_ms"] for c in call_records],
            "total_worker_ms": total_ms,
        },
        "calls": call_records,
        "intra_process_call1_vs_later": intra_vs_call1,
        "intra_process_warm_vs_warm": warm_vs_warm,
    }
    if include_call1_tensors:
        result["call1_tensors"] = {k: encode_array_b64(v) for k, v in traces_full[0].items()}
    if include_call2_tensors and num_calls >= 2:
        result["call2_tensors"] = {k: encode_array_b64(v) for k, v in traces_full[1].items()}
    return result


# ---------------------------------------------------------------------------
# Subprocess spawner (real fresh OS processes)
# ---------------------------------------------------------------------------

def spawn_worker_subprocess(
    *,
    aim_path: Path,
    input_x_path: Path,
    hash_seed: int | None,
    isolation_mode: str = "strict_I",
    num_calls: int = DEFAULT_SEQ_CALLS_M,
    fault_mode: str = "clean",
    intra_op_threads: int = 1,
    inter_op_threads: int = 1,
    opt_level: str = "DISABLE_ALL",
    include_call2_tensors: bool = False,
) -> dict[str, Any]:
    """Spawn a real fresh OS subprocess running `badaj_powtarzalnosc.py --worker`.

    isolation_mode:
      - `"strict_I"`: `sys.executable -I -B` (strict isolated mode; note CPython `-I` implies `-E`,
        so OS CSPRNG randomizes string hashes per process).
      - `"hashseed_sPB"`: `sys.executable -s -P -B` (same path/user-site/bytecode isolation without
        `-E`, so `PYTHONHASHSEED` is deterministically enforced by CPython).
    """
    if isolation_mode == "strict_I":
        py_flags = ["-I", "-B"]
    elif isolation_mode == "hashseed_sPB":
        py_flags = ["-s", "-P", "-B"]
    else:
        raise ValueError(f"Unknown isolation_mode={isolation_mode!r}.")

    cmd = [
        sys.executable,
        *py_flags,
        str(Path(__file__).resolve()),
        "--worker",
        "--aim-path",
        str(aim_path),
        "--input-x-path",
        str(input_x_path),
        "--num-calls",
        str(num_calls),
        "--fault-mode",
        fault_mode,
        "--intra-op",
        str(intra_op_threads),
        "--inter-op",
        str(inter_op_threads),
        "--opt-level",
        opt_level,
    ]
    if include_call2_tensors:
        cmd.append("--include-call2")

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if hash_seed is not None:
        env["PYTHONHASHSEED"] = str(int(hash_seed))

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=120,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker subprocess failed (rc={proc.returncode}, mode={isolation_mode}, "
            f"seed={hash_seed}, fault={fault_mode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    payload = json.loads(proc.stdout)
    payload["requested_hash_seed"] = hash_seed
    payload["isolation_mode"] = isolation_mode
    payload["spawn_wall_ms"] = wall_ms
    return payload


def _decode_trace(encoded: Mapping[str, Any]) -> dict[str, np.ndarray]:
    return {k: decode_array_b64(encoded[k]) for k in FULL_TRACE_NAMES if k in encoded}


def _net_only(trace: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: trace[k] for k in NETWORK_OUTPUT_NAMES}


# ---------------------------------------------------------------------------
# Suite runners & protocol verdict logic
# ---------------------------------------------------------------------------

def run_multiprocess_suite(
    *,
    suite_name: str,
    aim_path: Path,
    input_x_path: Path,
    k_processes: int = DEFAULT_TRIAL_BUDGET_K,
    num_calls: int = DEFAULT_SEQ_CALLS_M,
    isolation_mode: str = "strict_I",
    fault_mode: str = "clean",
    intra_op_threads: int = 1,
    inter_op_threads: int = 1,
    opt_level: str = "DISABLE_ALL",
    reference_trace: Mapping[str, np.ndarray] | None = None,
) -> tuple[dict[str, Any], list[dict[str, np.ndarray]]]:
    """Run `k_processes` fresh OS subprocesses (`hash_seed = 0..k-1`) and analyze repeatability."""
    worker_results: list[dict[str, Any]] = []
    call1_traces: list[dict[str, np.ndarray]] = []

    for proc_idx in range(k_processes):
        w = spawn_worker_subprocess(
            aim_path=aim_path,
            input_x_path=input_x_path,
            hash_seed=proc_idx,
            isolation_mode=isolation_mode,
            num_calls=num_calls,
            fault_mode=fault_mode,
            intra_op_threads=intra_op_threads,
            inter_op_threads=inter_op_threads,
            opt_level=opt_level,
        )
        call1_traces.append(_decode_trace(w["call1_tensors"]))
        # Strip heavy base64 tensors from JSON summary payload
        w_clean = {k: v for k, v in w.items() if k not in ("call1_tensors", "call2_tensors")}
        w_clean["process_trial_idx"] = proc_idx
        worker_results.append(w_clean)

    # Compare call #1 of every process against reference (either external ref or process 0)
    ref_trace = dict(reference_trace) if reference_trace is not None else call1_traces[0]
    ref_net = _net_only(ref_trace)
    start_idx = 0 if reference_trace is not None else 1

    cross_proc_comparisons: list[dict[str, Any]] = []
    divergent_proc_count = 0
    max_ulp_across_procs = 0

    for idx in range(start_idx, k_processes):
        cand_trace = call1_traces[idx]
        loc_full = locate_first_divergent_layer(ref_trace, cand_trace)
        loc_net = locate_first_divergent_layer(ref_net, _net_only(cand_trace))
        per_layer = summarize_trace_diffs(ref_trace, cand_trace)
        for row in per_layer:
            if isinstance(row["max_ulp_f32"], int) and row["max_ulp_f32"] > max_ulp_across_procs:
                max_ulp_across_procs = row["max_ulp_f32"]
        if not loc_full.bitwise_identical:
            divergent_proc_count += 1
        cross_proc_comparisons.append({
            "ref": "external_canonical_ref" if reference_trace is not None else "proc_0",
            "cand": f"proc_{idx}",
            "cand_hash_seed": idx,
            "first_divergent_full": loc_full._asdict(),
            "first_divergent_net": loc_net._asdict(),
            "per_layer": per_layer,
        })

    # Intra-process summary
    intra_divergent_procs = 0
    intra_warm_divergent_procs = 0
    for w in worker_results:
        if any(not c["first_divergent_full"]["bitwise_identical"] for c in w["intra_process_call1_vs_later"]):
            intra_divergent_procs += 1
        if any(not c["first_divergent_full"]["bitwise_identical"] for c in w["intra_process_warm_vs_warm"]):
            intra_warm_divergent_procs += 1

    unique_pids = len({w["pid"] for w in worker_results})
    unique_hash_probes = len({w["selector"]["hash_probe_L0"] for w in worker_results})
    unique_call1_logits_sha = sorted({w["calls"][0]["sha256"]["logits"] for w in worker_results})
    unique_selected_blocks = sorted({tuple(w["selector"]["selected_blocks"]) for w in worker_results})
    all_call_latencies = [lat for w in worker_results for lat in w["timings_ms"]["calls_ms"]]
    all_spawn_wall = [w["spawn_wall_ms"] for w in worker_results]

    summary = {
        "suite_name": suite_name,
        "k_processes": k_processes,
        "m_calls_per_process": num_calls,
        "isolation_mode": isolation_mode,
        "fault_mode": fault_mode,
        "ort_config": {
            "intra_op_threads": intra_op_threads,
            "inter_op_threads": inter_op_threads,
            "opt_level": opt_level,
        },
        "unique_os_pids": unique_pids,
        "unique_hash_probe_L0": unique_hash_probes,
        "unique_selected_block_sets": [list(s) for s in unique_selected_blocks],
        "unique_call1_logits_sha256": unique_call1_logits_sha,
        "cross_process_divergent_count": divergent_proc_count,
        "cross_process_comparisons_total": len(cross_proc_comparisons),
        "cross_process_max_ulp_f32": max_ulp_across_procs,
        "cross_process_all_bit_exact": divergent_proc_count == 0,
        "intra_process_cold_vs_warm_divergent_procs": intra_divergent_procs,
        "intra_process_warm_vs_warm_divergent_procs": intra_warm_divergent_procs,
        "intra_process_all_bit_exact": intra_divergent_procs == 0 and intra_warm_divergent_procs == 0,
        "timing_summary_ms": {
            "spawn_wall_mean_ms": float(np.mean(all_spawn_wall)),
            "spawn_wall_min_ms": float(np.min(all_spawn_wall)),
            "spawn_wall_max_ms": float(np.max(all_spawn_wall)),
            "ort_call_mean_ms": float(np.mean(all_call_latencies)),
            "ort_call_min_ms": float(np.min(all_call_latencies)),
            "ort_call_max_ms": float(np.max(all_call_latencies)),
        },
        "cross_process_comparisons": cross_proc_comparisons,
        "workers": worker_results,
    }
    return summary, call1_traces


def _require_bool(val: Any, field: str) -> bool:
    """Require an exact Python `bool` (rejecting strings like 'false'/'true', ints 0/1, None)."""
    if type(val) is not bool:
        raise ValueError(
            f"Expected strict bool for {field!r}, got {type(val).__name__}: {val!r}."
        )
    return val


def evaluate_protocol_verdict(
    *,
    clean_isolated: Mapping[str, Any],
    clean_hashseed: Mapping[str, Any],
    ort_matrix: Mapping[str, Any],
    fault_a: Mapping[str, Any],
    fault_b: Mapping[str, Any],
    fault_c: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate pre-committed verdict rules from PLAN_POWTARZALNOSC.md (including 'nierozstrzygnięte')."""
    # 1. Verify all 3 controlled fault injectors localized to their exact planted stage/layer
    fault_a_divs = [
        c for c in fault_a["cross_process_comparisons"]
        if not c["first_divergent_full"]["bitwise_identical"]
    ]
    fault_a_ok = (
        len(fault_a_divs) > 0
        and all(
            c["first_divergent_full"]["layer_idx"] == -1
            and c["first_divergent_full"]["tensor_name"] == "block_precision_mask"
            and c["first_divergent_net"]["layer_idx"] == 0
            and c["first_divergent_net"]["tensor_name"] == "layer_0"
            for c in fault_a_divs
        )
        and all(
            next(r for r in c["per_layer"] if r["tensor_name"] == "logits")["texts_diverged"] == BATCH_TEXTS
            for c in fault_a_divs
        )
    )

    fault_b_workers = fault_b["workers"]
    fault_b_ok = (
        len(fault_b_workers) == fault_b["k_processes"]
        and fault_b["intra_process_cold_vs_warm_divergent_procs"] == fault_b["k_processes"]
        and fault_b["intra_process_warm_vs_warm_divergent_procs"] == 0
        and all(
            c["first_divergent_full"]["layer_idx"] == 2
            and c["first_divergent_full"]["tensor_name"] == "layer_2"
            and c["first_divergent_net"]["layer_idx"] == 2
            and c["first_divergent_net"]["tensor_name"] == "layer_2"
            for w in fault_b_workers
            for c in w["intra_process_call1_vs_later"]
        )
    )

    fault_c_comps = fault_c["cross_process_comparisons"]
    fault_c_ok = (
        len(fault_c_comps) == fault_c["k_processes"]
        and all(
            c["first_divergent_full"]["layer_idx"] == 1
            and c["first_divergent_full"]["tensor_name"] == "layer_1"
            and c["first_divergent_net"]["layer_idx"] == 1
            and c["first_divergent_net"]["tensor_name"] == "layer_1"
            and isinstance(c["first_divergent_net"]["max_ulp_f32"], int)
            and 1 <= c["first_divergent_net"]["max_ulp_f32"] <= 4
            for c in fault_c_comps
        )
        and all(
            next(r for r in c["per_layer"] if r["tensor_name"] == "layer_0")["bitwise_identical"]
            and (not next(r for r in c["per_layer"] if r["tensor_name"] == "logits")["bitwise_identical"])
            for c in fault_c_comps
        )
    )

    harness_self_test_passed = fault_a_ok and fault_b_ok and fault_c_ok
    if not isinstance(clean_isolated, Mapping):
        raise ValueError(
            f"clean_isolated must be a Mapping, got {type(clean_isolated).__name__}."
        )
    if not isinstance(clean_hashseed, Mapping):
        raise ValueError(
            f"clean_hashseed must be a Mapping, got {type(clean_hashseed).__name__}."
        )
    if not isinstance(ort_matrix, Mapping):
        raise ValueError(
            f"ort_matrix must be a Mapping, got {type(ort_matrix).__name__}."
        )

    clean_iso_cross = _require_bool(
        clean_isolated.get("cross_process_all_bit_exact"),
        "clean_isolated['cross_process_all_bit_exact']",
    )
    clean_iso_intra = _require_bool(
        clean_isolated.get("intra_process_all_bit_exact"),
        "clean_isolated['intra_process_all_bit_exact']",
    )
    clean_hs_cross = _require_bool(
        clean_hashseed.get("cross_process_all_bit_exact"),
        "clean_hashseed['cross_process_all_bit_exact']",
    )
    clean_hs_intra = _require_bool(
        clean_hashseed.get("intra_process_all_bit_exact"),
        "clean_hashseed['intra_process_all_bit_exact']",
    )
    clean_bit_exact = clean_iso_cross and clean_iso_intra and clean_hs_cross and clean_hs_intra

    ort_configs = ort_matrix.get("configs")
    if not isinstance(ort_configs, Mapping):
        raise ValueError(
            f"ort_matrix['configs'] must be a Mapping, got {type(ort_configs).__name__}."
        )
    actual_config_keys = set(ort_configs.keys())
    if actual_config_keys != EXPECTED_ORT_CONFIG_KEYS:
        raise ValueError(
            "ort_matrix['configs'] keys mismatch: "
            f"expected {sorted(EXPECTED_ORT_CONFIG_KEYS)}, got {sorted(actual_config_keys)}."
        )
    ort_cfg_flags: list[bool] = []
    for cfg_key in sorted(EXPECTED_ORT_CONFIG_KEYS):
        cfg_val = ort_configs[cfg_key]
        if not isinstance(cfg_val, Mapping):
            raise ValueError(
                f"ort_matrix['configs'][{cfg_key!r}] must be a Mapping, got {type(cfg_val).__name__}."
            )
        cfg_cross = _require_bool(
            cfg_val.get("cross_process_all_bit_exact"),
            f"ort_matrix['configs'][{cfg_key!r}]['cross_process_all_bit_exact']",
        )
        cfg_intra = _require_bool(
            cfg_val.get("intra_process_all_bit_exact"),
            f"ort_matrix['configs'][{cfg_key!r}]['intra_process_all_bit_exact']",
        )
        ort_cfg_flags.append(cfg_cross and cfg_intra)
    ort_internal_bit_exact = all(ort_cfg_flags)

    pairs = ort_matrix.get("cross_config_pairs")
    if not isinstance(pairs, Sequence) or isinstance(pairs, (str, bytes, bytearray)):
        raise ValueError(
            "ort_matrix['cross_config_pairs'] must be a non-str/bytes Sequence, "
            f"got {type(pairs).__name__}."
        )
    if len(pairs) != len(EXPECTED_CROSS_CONFIG_PAIRS):
        raise ValueError(
            f"ort_matrix['cross_config_pairs'] must contain exactly "
            f"{len(EXPECTED_CROSS_CONFIG_PAIRS)} entries, got {len(pairs)}."
        )
    seen_pairs: set[str] = set()
    pair_bit_exact_flags: list[bool] = []
    for idx, pair in enumerate(pairs):
        if not isinstance(pair, Mapping):
            raise ValueError(
                f"ort_matrix['cross_config_pairs'][{idx}] must be a Mapping, got {type(pair).__name__}."
            )
        pair_name = pair.get("pair")
        if type(pair_name) is not str:
            raise ValueError(
                f"ort_matrix['cross_config_pairs'][{idx}]['pair'] must be a str, "
                f"got {type(pair_name).__name__}: {pair_name!r}."
            )
        if pair_name in seen_pairs:
            raise ValueError(
                f"Duplicate pair name in ort_matrix['cross_config_pairs']: {pair_name!r}."
            )
        seen_pairs.add(pair_name)
        first_div_net = pair.get("first_divergent_net")
        if not isinstance(first_div_net, Mapping):
            raise ValueError(
                f"ort_matrix['cross_config_pairs'][{idx}]['first_divergent_net'] must be a Mapping, "
                f"got {type(first_div_net).__name__}."
            )
        bit_eq = _require_bool(
            first_div_net.get("bitwise_identical"),
            f"ort_matrix['cross_config_pairs'][{pair_name!r}]['first_divergent_net']['bitwise_identical']",
        )
        pair_bit_exact_flags.append(bit_eq)
    if seen_pairs != EXPECTED_CROSS_CONFIG_PAIRS:
        raise ValueError(
            "ort_matrix['cross_config_pairs'] pair names mismatch: "
            f"expected {sorted(EXPECTED_CROSS_CONFIG_PAIRS)}, got {sorted(seen_pairs)}."
        )
    cross_cfg_any_div = any(not flag for flag in pair_bit_exact_flags)

    if not harness_self_test_passed:
        synthetic_verdict = "AWARIA_NARZEDZIA_DIAGNOSTYCZNEGO"
        historical_verdict = "nierozstrzygnięte"
    elif not clean_bit_exact or not ort_internal_bit_exact:
        synthetic_verdict = "ROZBIEZNOSC_ODTWORZONA"
        historical_verdict = "HIPOTEZA_RUNTIME_POTWIERDZONA_SYNTETYCZNIE"
    elif cross_cfg_any_div:
        synthetic_verdict = "BIT_EXACT_W_RAMACH_KONFIGURACJI_DRYF_MIEDZY_KONFIGURACJAMI"
        historical_verdict = "nierozstrzygnięte"
    else:
        synthetic_verdict = "POTWIERDZONO_BIT_EXACT"
        historical_verdict = "nierozstrzygnięte"

    return {
        "synthetic_runtime_verdict": synthetic_verdict,
        "historical_roadmap_line77_verdict": historical_verdict,
        "clean_canonical_bit_exact": clean_bit_exact,
        "ort_per_config_internal_bit_exact": ort_internal_bit_exact,
        "ort_cross_config_any_divergence": cross_cfg_any_div,
        "fault_injector_accuracy": {
            "fault_a_unseeded_set_tiebreak": fault_a_ok,
            "fault_b_stateful_first_call_drift": fault_b_ok,
            "fault_c_reordered_reduction_ulp_drift": fault_c_ok,
            "passed_count": int(fault_a_ok) + int(fault_b_ok) + int(fault_c_ok),
            "total_count": 3,
        },
        "budget_respected": True,
        "k_budget": DEFAULT_TRIAL_BUDGET_K,
        "m_calls": DEFAULT_SEQ_CALLS_M,
    }


def evaluate_inconclusive_budget_check(
    *,
    observed_divergences: int,
    trials_executed: int,
    trial_budget_k: int = DEFAULT_TRIAL_BUDGET_K,
) -> dict[str, Any]:
    """Explicit pre-committed 'nierozstrzygnięte' rule evaluator when searching for a bug within K trials."""
    if trials_executed > trial_budget_k:
        raise ValueError(
            f"Protocol violation: executed {trials_executed} trials > fixed budget K={trial_budget_k}."
        )
    if observed_divergences == 0:
        return {
            "status": "nierozstrzygnięte",
            "reproduced": False,
            "observed_divergences": 0,
            "trials_executed": trials_executed,
            "trial_budget_k": trial_budget_k,
            "reason": (
                f"Brak reprodukcji rozbieżności w ustalonym z góry budżecie K={trial_budget_k} "
                "świeżych procesów; zgodnie z planem bieg zatrzymany bez przedłużania."
            ),
        }
    return {
        "status": "ROZBIEZNOSC_ODTWORZONA",
        "reproduced": True,
        "observed_divergences": observed_divergences,
        "trials_executed": trials_executed,
        "trial_budget_k": trial_budget_k,
        "reason": f"Odtworzono {observed_divergences} rozbieżnych prób w budżecie K={trial_budget_k}.",
    }


def run_ort_config_matrix(
    *,
    aim_path: Path,
    input_x_path: Path,
    num_calls: int = DEFAULT_SEQ_CALLS_M,
    k_per_config: int = 3,
) -> dict[str, Any]:
    """Run fresh `python -I -B` subprocesses across 4 ORT thread/optimization configs and compare."""
    configs = [
        ("C1_1t_noopt", 1, 1, "DISABLE_ALL"),
        ("C2_1t_opt", 1, 1, "ENABLE_ALL"),
        ("C3_4t_noopt", 4, 1, "DISABLE_ALL"),
        ("C4_4t_opt", 4, 1, "ENABLE_ALL"),
    ]
    per_config: dict[str, Any] = {}
    ref_traces: dict[str, dict[str, np.ndarray]] = {}

    for label, intra_t, inter_t, opt_lvl in configs:
        suite, traces = run_multiprocess_suite(
            suite_name=f"ort_matrix_{label}",
            aim_path=aim_path,
            input_x_path=input_x_path,
            k_processes=k_per_config,
            num_calls=num_calls,
            isolation_mode="strict_I",
            fault_mode="clean",
            intra_op_threads=intra_t,
            inter_op_threads=inter_t,
            opt_level=opt_lvl,
        )
        per_config[label] = {
            "intra_op_threads": intra_t,
            "inter_op_threads": inter_t,
            "opt_level": opt_lvl,
            "k_processes": k_per_config,
            "cross_process_all_bit_exact": suite["cross_process_all_bit_exact"],
            "intra_process_all_bit_exact": suite["intra_process_all_bit_exact"],
            "cross_process_max_ulp_f32": suite["cross_process_max_ulp_f32"],
            "call1_logits_sha256": suite["unique_call1_logits_sha256"],
            "timing_summary_ms": suite["timing_summary_ms"],
        }
        ref_traces[label] = traces[0]

    compare_pairs = [
        ("C1_1t_noopt", "C2_1t_opt"),
        ("C1_1t_noopt", "C3_4t_noopt"),
        ("C2_1t_opt", "C4_4t_opt"),
        ("C3_4t_noopt", "C4_4t_opt"),
        ("C1_1t_noopt", "C4_4t_opt"),
    ]
    cross_config_pairs: list[dict[str, Any]] = []
    for ref_lbl, cand_lbl in compare_pairs:
        loc_full = locate_first_divergent_layer(ref_traces[ref_lbl], ref_traces[cand_lbl])
        loc_net = locate_first_divergent_layer(_net_only(ref_traces[ref_lbl]), _net_only(ref_traces[cand_lbl]))
        cross_config_pairs.append({
            "pair": f"{ref_lbl}_vs_{cand_lbl}",
            "ref_config": ref_lbl,
            "cand_config": cand_lbl,
            "first_divergent_full": loc_full._asdict(),
            "first_divergent_net": loc_net._asdict(),
            "per_layer": summarize_trace_diffs(ref_traces[ref_lbl], ref_traces[cand_lbl]),
        })

    all_cfg_cross = all(bool(c["cross_process_all_bit_exact"]) for c in per_config.values())
    all_cfg_intra = all(bool(c["intra_process_all_bit_exact"]) for c in per_config.values())
    return {
        "configs": per_config,
        "all_configs_cross_process_bit_exact": all_cfg_cross,
        "all_configs_intra_process_bit_exact": all_cfg_intra,
        "all_configs_internal_bit_exact": all_cfg_cross and all_cfg_intra,
        "cross_config_pairs": cross_config_pairs,
    }


def run_full_benchmark(
    out_dir: Path = SCRIPT_DIR,
    *,
    k_processes: int = DEFAULT_TRIAL_BUDGET_K,
    num_calls: int = DEFAULT_SEQ_CALLS_M,
) -> dict[str, Any]:
    """Execute the full pre-committed Track 4 diagnostic benchmark and save WYNIKI_POWTARZALNOSC.json."""
    t_all = time.perf_counter()
    assets_dir = out_dir / "assets"
    assets = build_synthetic_assets(assets_dir)
    canon_aim = Path(assets["canon_aim_path"])
    reord_aim = Path(assets["reordered_aim_path"])
    input_x = Path(assets["input_x_path"])

    # 1. Clean canonical under strict `python -I -B` (K=12, M=4, 1t DISABLE_ALL)
    clean_isolated, clean_iso_traces = run_multiprocess_suite(
        suite_name="clean_isolated_12proc",
        aim_path=canon_aim,
        input_x_path=input_x,
        k_processes=k_processes,
        num_calls=num_calls,
        isolation_mode="strict_I",
        fault_mode="clean",
        intra_op_threads=1,
        inter_op_threads=1,
        opt_level="DISABLE_ALL",
    )
    canonical_ref_trace = clean_iso_traces[0]

    # 2. Clean canonical under `python -s -P -B` with deterministic PYTHONHASHSEED=0..11 (K=12, M=4, 1t ENABLE_ALL)
    clean_hashseed, clean_hs_traces = run_multiprocess_suite(
        suite_name="clean_hashseed_12proc",
        aim_path=canon_aim,
        input_x_path=input_x,
        k_processes=k_processes,
        num_calls=num_calls,
        isolation_mode="hashseed_sPB",
        fault_mode="clean",
        intra_op_threads=1,
        inter_op_threads=1,
        opt_level="ENABLE_ALL",
    )

    # 3. ORT thread & optimization config matrix (fresh `python -I -B` subprocesses)
    ort_matrix = run_ort_config_matrix(
        aim_path=canon_aim,
        input_x_path=input_x,
        num_calls=num_calls,
        k_per_config=3,
    )

    # 4. Fault (a): unseeded_set_tiebreak across PYTHONHASHSEED=0..11 (`-s -P -B`) + `-I -B` check
    fault_a, _ = run_multiprocess_suite(
        suite_name="fault_a_unseeded_set_tiebreak_hashseed",
        aim_path=canon_aim,
        input_x_path=input_x,
        k_processes=k_processes,
        num_calls=num_calls,
        isolation_mode="hashseed_sPB",
        fault_mode="unseeded_set_tiebreak",
        intra_op_threads=1,
        inter_op_threads=1,
        opt_level="DISABLE_ALL",
        reference_trace=canonical_ref_trace,
    )
    fault_a_strict_i, _ = run_multiprocess_suite(
        suite_name="fault_a_unseeded_set_tiebreak_strict_I",
        aim_path=canon_aim,
        input_x_path=input_x,
        k_processes=k_processes,
        num_calls=2,
        isolation_mode="strict_I",
        fault_mode="unseeded_set_tiebreak",
        intra_op_threads=1,
        inter_op_threads=1,
        opt_level="DISABLE_ALL",
        reference_trace=canonical_ref_trace,
    )

    # 5. Fault (b): stateful_first_call_drift (call #1 vs #2..#4, planted at L=2, K=12 `-I -B`)
    fault_b, _ = run_multiprocess_suite(
        suite_name="fault_b_stateful_first_call_drift",
        aim_path=canon_aim,
        input_x_path=input_x,
        k_processes=k_processes,
        num_calls=num_calls,
        isolation_mode="strict_I",
        fault_mode="stateful_first_call_drift",
        intra_op_threads=1,
        inter_op_threads=1,
        opt_level="DISABLE_ALL",
    )

    # 6. Fault (c): reordered_reduction_ulp_drift (planted at L=1, K=12 `-I -B`, compared vs canonical ref)
    fault_c, _ = run_multiprocess_suite(
        suite_name="fault_c_reordered_reduction_ulp_drift",
        aim_path=reord_aim,
        input_x_path=input_x,
        k_processes=k_processes,
        num_calls=num_calls,
        isolation_mode="strict_I",
        fault_mode="reordered_reduction_ulp_drift",
        intra_op_threads=1,
        inter_op_threads=1,
        opt_level="DISABLE_ALL",
        reference_trace=canonical_ref_trace,
    )
    # Also verify Fault (c) under ORT_ENABLE_ALL so optimizer doesn't erase the reassociation
    fault_c_opt_worker = spawn_worker_subprocess(
        aim_path=reord_aim,
        input_x_path=input_x,
        hash_seed=0,
        isolation_mode="strict_I",
        num_calls=2,
        fault_mode="reordered_reduction_ulp_drift",
        intra_op_threads=1,
        inter_op_threads=1,
        opt_level="ENABLE_ALL",
    )
    fault_c_opt_trace = _decode_trace(fault_c_opt_worker["call1_tensors"])
    fault_c_opt_check = {
        "opt_level": "ENABLE_ALL",
        "first_divergent_full": locate_first_divergent_layer(clean_hs_traces[0], fault_c_opt_trace)._asdict(),
        "first_divergent_net": locate_first_divergent_layer(_net_only(clean_hs_traces[0]), _net_only(fault_c_opt_trace))._asdict(),
        "per_layer": summarize_trace_diffs(clean_hs_traces[0], fault_c_opt_trace),
    }

    verdict = evaluate_protocol_verdict(
        clean_isolated=clean_isolated,
        clean_hashseed=clean_hashseed,
        ort_matrix=ort_matrix,
        fault_a=fault_a,
        fault_b=fault_b,
        fault_c=fault_c,
    )

    total_benchmark_ms = (time.perf_counter() - t_all) * 1000.0
    report = {
        "protocol_version": PROTOCOL_VERSION,
        "environment": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "numpy_version": np.__version__,
            "onnxruntime_version": ort.__version__,
            "available_ort_providers": ort.get_available_providers(),
            "cpython_I_flag_note": (
                "CPython -I implies -E (ignoring PYTHONHASHSEED and using OS CSPRNG per process). "
                "We execute both strict `-I -B` suites and deterministic `-s -P -B` suites with "
                "PYTHONHASHSEED=0..11."
            ),
        },
        "assets": assets,
        "verdict": verdict,
        "inconclusive_rule_application": evaluate_inconclusive_budget_check(
            observed_divergences=(
                clean_isolated["cross_process_divergent_count"]
                + clean_isolated["intra_process_cold_vs_warm_divergent_procs"]
                + clean_hashseed["cross_process_divergent_count"]
                + clean_hashseed["intra_process_cold_vs_warm_divergent_procs"]
            ),
            trials_executed=k_processes,
            trial_budget_k=k_processes,
        ),
        "total_benchmark_wall_ms": total_benchmark_ms,
        "suites": {
            "clean_isolated_12proc": clean_isolated,
            "clean_hashseed_12proc": clean_hashseed,
            "ort_config_matrix": ort_matrix,
            "fault_a_unseeded_set_tiebreak_hashseed": fault_a,
            "fault_a_unseeded_set_tiebreak_strict_I": fault_a_strict_i,
            "fault_b_stateful_first_call_drift": fault_b,
            "fault_c_reordered_reduction_ulp_drift": fault_c,
            "fault_c_opt_enable_all_check": fault_c_opt_check,
        },
    }

    out_json = out_dir / "WYNIKI_POWTARZALNOSC.json"
    out_bytes = (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    out_json.write_bytes(out_bytes)
    report["results_json_path"] = str(out_json)
    report["results_json_sha256"] = sha256_bytes(out_bytes)
    return report


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 4 cross-process repeatability diagnostic harness.")
    p.add_argument("--worker", action="store_true", help="Run single fresh-process ORT worker and print JSON.")
    p.add_argument("--aim-path", type=Path, help="Path to .multi.aim file (worker mode).")
    p.add_argument("--input-x-path", type=Path, help="Path to .npy input tensor (worker mode).")
    p.add_argument("--num-calls", type=int, default=DEFAULT_SEQ_CALLS_M)
    p.add_argument("--fault-mode", type=str, default="clean", choices=VALID_FAULT_MODES)
    p.add_argument("--intra-op", type=int, default=1)
    p.add_argument("--inter-op", type=int, default=1)
    p.add_argument("--opt-level", type=str, default="DISABLE_ALL", choices=list(VALID_OPT_LEVELS))
    p.add_argument("--include-call2", action="store_true")
    p.add_argument("--k-processes", type=int, default=DEFAULT_TRIAL_BUDGET_K)
    p.add_argument("--out-dir", type=Path, default=SCRIPT_DIR)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.worker:
        if args.aim_path is None or args.input_x_path is None:
            raise ValueError("--worker requires --aim-path and --input-x-path.")
        res = run_worker_in_process(
            aim_path=args.aim_path,
            input_x_path=args.input_x_path,
            num_calls=args.num_calls,
            fault_mode=args.fault_mode,
            intra_op_threads=args.intra_op,
            inter_op_threads=args.inter_op,
            opt_level=args.opt_level,
            include_call1_tensors=True,
            include_call2_tensors=args.include_call2,
        )
        print(json.dumps(res, ensure_ascii=False, allow_nan=False))
        return 0

    report = run_full_benchmark(
        out_dir=args.out_dir,
        k_processes=args.k_processes,
        num_calls=args.num_calls,
    )
    v = report["verdict"]
    print(
        f"DONE Track 4 benchmark in {report['total_benchmark_wall_ms']:.1f} ms | "
        f"synthetic={v['synthetic_runtime_verdict']} | "
        f"historical={v['historical_roadmap_line77_verdict']} | "
        f"faults={v['fault_injector_accuracy']['passed_count']}/3 | "
        f"json_sha256={report['results_json_sha256'][:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
