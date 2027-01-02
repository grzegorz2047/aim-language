"""AIM `net` / `net multi` v2 exporter with real `origin/main` `aim_lang`, real `.aimdata`, and ORT 1.32.0.

Requires Python 3.12+ with ONNX, ONNX Runtime, and safetensors.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper
import onnxruntime as ort

_V2_DIR = Path(__file__).resolve().parent
_AIM_REF_DIR = _V2_DIR.parents[1]
_PUNKT6_FFN_DIR = _V2_DIR
_PUNKT6_EXP_DIR = _V2_DIR

for _p in (_AIM_REF_DIR, _V2_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from aim_lang.net.build import build_net  # noqa: E402
from aim_lang.net.multi import read_multi  # noqa: E402
from aim_lang.net.syntax import parse_net  # noqa: E402
import ffn_aim_proto as proto  # noqa: E402
import ffn_net_exporter as exp1  # noqa: E402


V2_FORMAT = "punkt6-v2-export 1.0"
VALID_V2_RULE_KINDS = (
    "constant",
    "token_table",
    "rank1_linear",
    "piecewise_2way",
    "pos0_beacon_branch",
    "piecewise_rank2",
    "piecewise_4way_2gate",
)
_SAFETENSORS_DTYPE_TO_ORT = {
    "F32": T.FLOAT,
    "BF16": T.BFLOAT16,
    "I64": T.INT64,
    "I32": T.INT32,
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_init(name: str, arr: np.ndarray, onnx_dtype: int = T.FLOAT) -> onnx.TensorProto:
    if onnx_dtype == T.FLOAT:
        exp1._require_finite_float_array(np.asarray(arr), name, "F32")
        np_arr = np.ascontiguousarray(arr, dtype=np.float32)
    elif onnx_dtype == T.INT64:
        np_arr = np.ascontiguousarray(arr, dtype=np.int64)
    else:
        raise ValueError(f"Unsupported initializer dtype code: {onnx_dtype}")
    return numpy_helper.from_array(np_arr, name=name)


def _aim_type(dtype_str: str, shape: Sequence[int]) -> str:
    if not shape:
        return f"[{dtype_str}]"
    return f"[{dtype_str}; {', '.join(str(int(s)) for s in shape)}]"


def _build_aimdata(
    name: str,
    initializers: Sequence[onnx.TensorProto],
    *,
    opset: int = 17,
    ir_version: int = 8,
) -> tuple[bytes, str]:
    """Create a real `.aimdata` container matching `aim_lang.net.multi.read_multi` rules."""
    graph = helper.make_graph([], name, [], [], list(initializers))
    model = helper.make_model(
        graph,
        ir_version=ir_version,
        opset_imports=[helper.make_opsetid("", opset)],
    )
    raw = model.SerializeToString()
    return raw, _sha256(raw)


# ---------------------------------------------------------------------------
# Fitting helpers for new Wave-2 rule families
# ---------------------------------------------------------------------------

def _ridge_affine(X: np.ndarray, Y: np.ndarray, rank: int, ridge: float = 1e-6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit `Y ≈ c + (X @ V) @ U` with `V: (d, r)`, `U: (r, d)`, `c: (d,)`."""
    n, d = X.shape
    c_mean = Y.mean(axis=0)
    if n < 2:
        r = max(1, min(rank, d))
        return c_mean, np.zeros((d, r), dtype=np.float64), np.zeros((r, d), dtype=np.float64)
    Yc = Y - c_mean[None, :]
    if float(np.linalg.norm(Yc)) <= 1e-15:
        r = max(1, min(rank, d))
        return c_mean, np.zeros((d, r), dtype=np.float64), np.zeros((r, d), dtype=np.float64)
    _, _, vt = np.linalg.svd(Yc, full_matrices=False)
    r = max(1, min(rank, vt.shape[0], d))
    U = vt[:r, :]  # (r, d)
    T_tgt = Yc @ U.T  # (n, r)
    x_mean = X.mean(axis=0)
    Xc = X - x_mean[None, :]
    gram = Xc.T @ Xc + (ridge * max(n, 1)) * np.eye(d, dtype=np.float64)
    V = np.linalg.solve(gram, Xc.T @ T_tgt)  # (d, r)
    # Fold (-x_mean @ V) @ U directly into c to avoid storing x_mean
    c = c_mean - (x_mean @ V) @ U
    # Pad V/U to exact target rank if sample count < rank
    if r < rank:
        Vp = np.zeros((d, rank), dtype=np.float64)
        Up = np.zeros((rank, d), dtype=np.float64)
        Vp[:, :r] = V
        Up[:r, :] = U
        return c, Vp, Up
    return c, V, U


def _candidate_triggers(X: np.ndarray, Y: np.ndarray) -> list[np.ndarray]:
    """Deterministic Stage-A trigger direction candidates for gated clusters."""
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    energy = np.linalg.norm(Yc, axis=1)
    ec = energy - energy.mean()
    cands: list[np.ndarray] = []
    # 1) Energy-correlation direction (Stein's lemma estimator)
    corr = Xc.T @ ec
    if float(np.linalg.norm(corr)) > 0:
        cands.append(corr / np.linalg.norm(corr))
    # 2) Linear hyperplane separating active (high-energy) vs inactive rows (sharp for 1[u^T x > tau])
    med_e = float(np.median(energy))
    is_hi = (energy > med_e).astype(np.float64)
    if 0 < int(np.sum(is_hi)) < X.shape[0]:
        yh = is_hi - is_hi.mean()
        gram = Xc.T @ Xc + (1e-3 * max(X.shape[0], 1)) * np.eye(X.shape[1], dtype=np.float64)
        u_sep = np.linalg.solve(gram, Xc.T @ yh)
        if float(np.linalg.norm(u_sep)) > 0:
            cands.append(u_sep / np.linalg.norm(u_sep))
    # 3) Exact zero-vs-nonzero indicator when a group is truly sparse
    raw_e = np.linalg.norm(Y, axis=1)
    is_nz = (raw_e > 1e-9).astype(np.float64)
    n_nz = int(np.sum(is_nz))
    if 2 <= n_nz <= X.shape[0] - 2:
        yn = is_nz - is_nz.mean()
        gram = Xc.T @ Xc + (1e-3 * max(X.shape[0], 1)) * np.eye(X.shape[1], dtype=np.float64)
        u_nz = np.linalg.solve(gram, Xc.T @ yn)
        if float(np.linalg.norm(u_nz)) > 0:
            cands.append(u_nz / np.linalg.norm(u_nz))
    # 4) Top right singular vector of energy-weighted X
    w_sqrt = np.sqrt(np.maximum(energy, 0.0))
    if float(np.linalg.norm(w_sqrt)) > 0:
        _, _, vx = np.linalg.svd(Xc * w_sqrt[:, None], full_matrices=False)
        cands.append(vx[0])
        cands.append(-vx[0])
    if not cands:
        e0 = np.zeros(X.shape[1], dtype=np.float64)
        e0[0] = 1.0
        cands.append(e0)
    return cands


def fit_piecewise_rank2(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    u_fixed: np.ndarray | None = None,
    quantiles: Sequence[float] = (0.2, 0.35, 0.5, 0.65, 0.8),
    rank: int = 2,
    ridge: float = 1e-6,
) -> dict[str, Any]:
    """Fit 1D-trigger piecewise rank-`rank` affine rule: `c_lo + (X@V_lo)@U_lo` vs `c_hi + (X@V_hi)@U_hi`."""
    Xa = np.asarray(X, dtype=np.float64)
    Ya = np.asarray(Y, dtype=np.float64)
    n, d = Xa.shape
    if u_fixed is not None:
        uf = np.asarray(u_fixed, dtype=np.float64)
        nrm = float(np.linalg.norm(uf))
        u_cands = [uf / nrm] if nrm > 0 else _candidate_triggers(Xa, Ya)
    else:
        u_cands = _candidate_triggers(Xa, Ya)

    best_mse = float("inf")
    best: dict[str, Any] | None = None
    for u in u_cands:
        proj = Xa @ u
        for q in quantiles:
            tau = float(np.quantile(proj, q))
            hi = proj > tau
            n_hi = int(np.sum(hi))
            if n_hi < 2 or (n - n_hi) < 2:
                continue
            c_lo, V_lo, U_lo = _ridge_affine(Xa[~hi], Ya[~hi], rank=rank, ridge=ridge)
            c_hi, V_hi, U_hi = _ridge_affine(Xa[hi], Ya[hi], rank=rank, ridge=ridge)
            pred = np.empty_like(Ya)
            pred[~hi] = c_lo + (Xa[~hi] @ V_lo) @ U_lo
            pred[hi] = c_hi + (Xa[hi] @ V_hi) @ U_hi
            mse = float(np.mean((Ya - pred) ** 2))
            if mse < best_mse:
                best_mse = mse
                best = {
                    "family": "piecewise_rank2",
                    "u": u,
                    "tau": tau,
                    "c_lo": c_lo,
                    "v_lo": V_lo,
                    "u_lo": U_lo,
                    "c_hi": c_hi,
                    "v_hi": V_hi,
                    "u_hi": U_hi,
                    "rank": int(rank),
                    "stage_a_mse": mse,
                }
    if best is None:
        c0, V0, U0 = _ridge_affine(Xa, Ya, rank=rank, ridge=ridge)
        u0 = u_cands[0]
        best = {
            "family": "piecewise_rank2",
            "u": u0,
            "tau": float(np.median(Xa @ u0)),
            "c_lo": c0,
            "v_lo": V0,
            "u_lo": U0,
            "c_hi": c0.copy(),
            "v_hi": V0.copy(),
            "u_hi": U0.copy(),
            "rank": int(rank),
            "stage_a_mse": float(np.mean((Ya - (c0 + (Xa @ V0) @ U0)) ** 2)),
        }
    return best


def fit_piecewise_4way_2gate(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    u1_fixed: np.ndarray | None = None,
    u2_fixed: np.ndarray | None = None,
    rank: int = 1,
    ridge: float = 1e-6,
) -> dict[str, Any]:
    """Fit 2-trigger 4-region piecewise affine rule (regions 00, 01, 10, 11)."""
    Xa = np.asarray(X, dtype=np.float64)
    Ya = np.asarray(Y, dtype=np.float64)
    n, d = Xa.shape
    cands = _candidate_triggers(Xa, Ya)
    if u1_fixed is not None:
        u1 = np.asarray(u1_fixed, dtype=np.float64)
        u1 = u1 / np.linalg.norm(u1)
    else:
        u1 = cands[0]
    if u2_fixed is not None:
        u2 = np.asarray(u2_fixed, dtype=np.float64)
        u2 = u2 / np.linalg.norm(u2)
    else:
        # Second orthogonalized energy-PCA direction
        Xc = Xa - Xa.mean(axis=0, keepdims=True)
        energy = np.linalg.norm(Ya - Ya.mean(axis=0, keepdims=True), axis=1)
        w_sqrt = np.sqrt(np.maximum(energy, 0.0))
        if float(np.linalg.norm(w_sqrt)) > 0:
            _, _, vx = np.linalg.svd(Xc * w_sqrt[:, None], full_matrices=False)
            proj_out = vx - np.outer(vx @ u1, u1)
            norms = np.linalg.norm(proj_out, axis=1)
            best_i = int(np.argmax(norms))
            u2 = proj_out[best_i] / norms[best_i] if norms[best_i] > 1e-9 else cands[-1]
        else:
            u2 = cands[-1]

    tau1 = float(np.median(Xa @ u1))
    tau2 = float(np.median(Xa @ u2))
    g1 = (Xa @ u1) > tau1
    g2 = (Xa @ u2) > tau2
    regions: dict[str, dict[str, np.ndarray]] = {}
    pred = np.empty_like(Ya)
    for key, mask in (("00", (~g1) & (~g2)), ("01", (~g1) & g2), ("10", g1 & (~g2)), ("11", g1 & g2)):
        if int(np.sum(mask)) >= 2:
            c, V, U = _ridge_affine(Xa[mask], Ya[mask], rank=rank, ridge=ridge)
        else:
            c, V, U = _ridge_affine(Xa, Ya, rank=rank, ridge=ridge)
        regions[key] = {"c": c, "v": V, "u": U}
        if np.any(mask):
            pred[mask] = c + (Xa[mask] @ V) @ U
    return {
        "family": "piecewise_4way_2gate",
        "u1": u1,
        "tau1": tau1,
        "u2": u2,
        "tau2": tau2,
        "rank": int(rank),
        "regions": regions,
        "stage_a_mse": float(np.mean((Ya - pred) ** 2)),
    }


def eval_v2_rule(
    rule: Mapping[str, Any],
    x: np.ndarray,
    *,
    pos: np.ndarray | None = None,
    tok_ids: np.ndarray | None = None,
    dtype: np.dtype | str = np.float32,
) -> np.ndarray:
    """Evaluate any Wave-2 rule family in target dtype (matches compiled ORT outputs)."""
    dt = np.dtype(dtype)
    xb = np.asarray(x, dtype=dt)
    was_1d = xb.ndim == 1
    if was_1d:
        xb = xb[None, :]
    n, d = xb.shape
    fam = str(rule["family"])

    if fam in ("constant", "token_table", "rank1_linear", "piecewise_2way", "constant_mean", "token_lookup", "threshold_rank1"):
        norm_kind, norm_rule = exp1._normalize_rule(rule, d)
        out = exp1.eval_normalized_rule(norm_kind, norm_rule, xb, tok_ids=tok_ids, dtype=dt)
    elif fam == "pos0_beacon_branch":
        if pos is None:
            raise ValueError("pos0_beacon_branch requires pos array.")
        pos_arr = np.asarray(pos, dtype=np.int64).reshape(n)
        c_0 = np.asarray(rule["c_0"], dtype=dt)
        c_rest = np.asarray(rule["c_rest"], dtype=dt)
        is0 = pos_arr == 0
        out = np.broadcast_to(c_rest, (n, d)).copy()
        if np.any(is0):
            if "w_0" in rule and "v_0" in rule:
                w0 = np.asarray(rule["w_0"], dtype=dt)
                v0 = np.asarray(rule["v_0"], dtype=dt)
                out[is0] = (c_0[None, :] + (xb[is0] @ w0)[:, None] * v0[None, :]).astype(dt)
            else:
                out[is0] = c_0
    elif fam == "piecewise_rank2":
        u = np.asarray(rule["u"], dtype=dt)
        tau = dt.type(rule["tau"])
        hi = (xb @ u) > tau
        c_lo = np.asarray(rule["c_lo"], dtype=dt)
        v_lo = np.asarray(rule["v_lo"], dtype=dt)
        u_lo = np.asarray(rule["u_lo"], dtype=dt)
        c_hi = np.asarray(rule["c_hi"], dtype=dt)
        v_hi = np.asarray(rule["v_hi"], dtype=dt)
        u_hi = np.asarray(rule["u_hi"], dtype=dt)
        out = np.empty((n, d), dtype=dt)
        if np.any(~hi):
            out[~hi] = (c_lo[None, :] + (xb[~hi] @ v_lo) @ u_lo).astype(dt)
        if np.any(hi):
            out[hi] = (c_hi[None, :] + (xb[hi] @ v_hi) @ u_hi).astype(dt)
    elif fam == "piecewise_4way_2gate":
        u1 = np.asarray(rule["u1"], dtype=dt)
        u2 = np.asarray(rule["u2"], dtype=dt)
        g1 = (xb @ u1) > dt.type(rule["tau1"])
        g2 = (xb @ u2) > dt.type(rule["tau2"])
        out = np.empty((n, d), dtype=dt)
        for key, mask in (("00", (~g1) & (~g2)), ("01", (~g1) & g2), ("10", g1 & (~g2)), ("11", g1 & g2)):
            if np.any(mask):
                reg = rule["regions"][key]
                c = np.asarray(reg["c"], dtype=dt)
                V = np.asarray(reg["v"], dtype=dt)
                U = np.asarray(reg["u"], dtype=dt)
                out[mask] = (c[None, :] + (xb[mask] @ V) @ U).astype(dt)
    else:
        raise ValueError(f"Unsupported rule family: {fam!r}.")
    return out[0] if was_1d else out


def v2_rule_byte_budget(
    d: int,
    H: int,
    rule: Mapping[str, Any],
    *,
    dtype: str = "bf16",
    program_overhead_bytes: int = 256,
) -> dict[str, Any]:
    """Exact payload + program byte accounting and `min_profitable_k` for Wave-2 families."""
    fam = str(rule["family"])
    eb = proto._validate_dtype(dtype)
    if fam == "pos0_beacon_branch":
        has_aff = "w_0" in rule and "v_0" in rule
        elems = 4 * d if has_aff else 2 * d
        scalar_bytes = 0
    elif fam == "piecewise_rank2":
        r = int(rule.get("rank", rule["v_lo"].shape[1]))
        # u (d) + c_lo (d) + c_hi (d) + V_lo/U_lo (2*r*d) + V_hi/U_hi (2*r*d) + tau (f32)
        elems = (3 + 4 * r) * d
        scalar_bytes = 4
    elif fam == "piecewise_4way_2gate":
        r = int(rule.get("rank", rule["regions"]["00"]["v"].shape[1]))
        # u1 (d) + u2 (d) + 4 * (c (d) + V (d*r) + U (r*d)) + tau1/tau2 (2*f32)
        elems = (2 + 4 * (1 + 2 * r)) * d
        scalar_bytes = 8
    elif fam in ("constant", "constant_mean"):
        elems = d
        scalar_bytes = 0
    elif fam == "rank1_linear":
        elems = 3 * d
        scalar_bytes = 4
    elif fam in ("piecewise_2way", "threshold_rank1"):
        elems = 5 * d
        scalar_bytes = 8
    elif fam in ("token_table", "token_lookup"):
        m = len(rule["table_tokens"])
        elems = (m + 1) * d
        scalar_bytes = m * 8  # sorted I64 token IDs
    else:
        raise ValueError(f"Unknown family {fam!r}.")

    payload_bytes = int(math.ceil(elems * eb)) + scalar_bytes
    total_added = payload_bytes + int(program_overhead_bytes)
    res = proto.min_profitable_k(
        d,
        H,
        "custom",
        {"num_params": elems, "param_dtype": dtype, "index_bytes": scalar_bytes, "num_tensors": 1, "num_nodes": 1},
        dtype=dtype,
        headers={k: 0 for k in proto.DEFAULT_HEADERS} | {"fixed_overhead_bytes": int(program_overhead_bytes)},
    )
    res["rule_family"] = fam
    res["total_added_bytes"] = total_added
    res["payload_bytes"] = payload_bytes
    res["program_overhead_bytes"] = int(program_overhead_bytes)
    return res


# ---------------------------------------------------------------------------
# Real origin/main aim_lang compiler + ORT 1.32.0 execution
# ---------------------------------------------------------------------------

def compile_and_export_multi(
    out_dir: str | Path,
    *,
    name: str,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    group_s: Sequence[int] | np.ndarray,
    rule: Mapping[str, Any],
    seq_len: int = 4,
    raw_token_ids: bool = True,
    overwrite: bool = False,
    opset: int = 17,
    ir_version: int = 8,
) -> dict[str, Any]:
    """Export real `.aimdata` + `.multi.aim` and compile with `origin/main` `aim_lang.net.multi.read_multi`."""
    exp1._check_ascii_ident(name)
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1.")
    wg = np.asarray(w_gate)
    wu = np.asarray(w_up)
    wd = np.asarray(w_down)
    if wg.ndim != 2 or wu.shape != wg.shape or wd.shape != wg.shape:
        raise ValueError("Expected w_gate, w_up, w_down of identical 2D shape (d, H).")
    d, H = int(wg.shape[0]), int(wg.shape[1])
    if d <= 0 or H <= 0:
        raise ValueError("Dimensions d and H must be positive.")
    exp1._require_finite_float_array(wg, "w_gate", "F32")
    exp1._require_finite_float_array(wu, "w_up", "F32")
    exp1._require_finite_float_array(wd, "w_down", "F32")

    s_idx = exp1._validate_sorted_unique_group(group_s, H)
    if int(s_idx.size) >= H:
        raise ValueError("group_s cannot cover all H neurons (empty residual S^c).")
    mask = np.ones(H, dtype=bool)
    mask[s_idx] = False
    c_idx = np.nonzero(mask)[0]
    fam = str(rule["family"])

    gate_sc = wg[:, c_idx]
    up_sc = wu[:, c_idx]
    down_sc = wd[:, c_idx].T  # (H - k, d)

    inits: list[onnx.TensorProto] = [
        _make_init("gate_sc", gate_sc),
        _make_init("up_sc", up_sc),
        _make_init("down_sc", down_sc),
    ]
    weight_decls = [
        f"weight gate_sc: {_aim_type('f32', gate_sc.shape)}",
        f"weight up_sc: {_aim_type('f32', up_sc.shape)}",
        f"weight down_sc: {_aim_type('f32', down_sc.shape)}",
    ]
    inputs = [f"    x: [f32; {seq_len}, {d}]"]
    core_lines = [
        "    let g_sc = MatMul(x, gate_sc)",
        "    let sg_sc = Sigmoid(g_sc)",
        "    let silu_sc = Mul(g_sc, sg_sc)",
        "    let u_sc = MatMul(x, up_sc)",
        "    let h_sc = Mul(silu_sc, u_sc)",
        "    let y_sc = MatMul(h_sc, down_sc)",
    ]
    f_lines: list[str] = []

    def add_w(wname: str, arr: np.ndarray, onnx_dt: int = T.FLOAT, aim_dt: str = "f32") -> None:
        inits.append(_make_init(wname, arr, onnx_dtype=onnx_dt))
        weight_decls.append(f"weight {wname}: {_aim_type(aim_dt, arr.shape)}")

    if fam in ("constant", "constant_mean"):
        _, nr = exp1._normalize_rule(rule, d)
        add_w("f_mu", nr["mu"].reshape(1, d))
        f_lines = [
            f"    let target_shape = Constant(value=i64 [{seq_len}, {d}])",
            "    let y_s = Expand(f_mu, target_shape)",
        ]
    elif fam in ("token_table", "token_lookup"):
        _, nr = exp1._normalize_rule(rule, d)
        tbl = np.vstack([nr["default_vec"][None, :], nr["table_vecs"]])
        add_w("f_tok_table", tbl)
        if raw_token_ids:
            m = int(nr["sorted_ids"].size)
            inputs.append(f"    tok_id: [i64; {seq_len}]")
            if m == 0:
                f_lines = [
                    f"    let zero_idx = Constant(value=i64 {[0] * seq_len})",
                    "    let y_s = Gather(f_tok_table, zero_idx, axis=0)",
                ]
            else:
                add_w("f_tok_sorted_ids", nr["sorted_ids"].reshape(1, m), onnx_dt=T.INT64, aim_dt="i64")
                f_lines = [
                    "    let ax_1 = Constant(value=i64 [1])",
                    "    let tok_col = Unsqueeze(tok_id, ax_1)",
                    "    let hit_mat = Equal(tok_col, f_tok_sorted_ids)",
                    "    let hit_i64 = Cast(hit_mat, to=7)",
                    "    let any_hit = ReduceMax(hit_i64, axes=[1], keepdims=0)",
                    "    let match_pos = ArgMax(hit_i64, axis=1, keepdims=0)",
                    "    let one_i64 = Constant(value=i64 1)",
                    "    let match_row = Add(match_pos, one_i64)",
                    "    let tok_idx = Mul(any_hit, match_row)",
                    "    let y_s = Gather(f_tok_table, tok_idx, axis=0)",
                ]
        else:
            inputs.append(f"    tok_idx: [i64; {seq_len}]")
            f_lines = ["    let y_s = Gather(f_tok_table, tok_idx, axis=0)"]
    elif fam == "rank1_linear":
        _, nr = exp1._normalize_rule(rule, d)
        add_w("f_w", nr["w"].reshape(d, 1))
        add_w("f_v", nr["v"].reshape(1, d))
        add_w("f_b", nr["b"].reshape(1, d))
        f_lines = [
            "    let f_lin = MatMul(x, f_w)",
            f"    let f_c = Constant(value=f32 [{proto._fmt_float(nr['c'])}])",
            "    let f_shift = Add(f_lin, f_c)",
            "    let f_scaled = Mul(f_shift, f_v)",
            "    let y_s = Add(f_scaled, f_b)",
        ]
    elif fam in ("piecewise_2way", "threshold_rank1"):
        _, nr = exp1._normalize_rule(rule, d)
        add_w("f_u", nr["u"].reshape(d, 1))
        add_w("f_mu_lo", nr["mu_lo"].reshape(1, d))
        add_w("f_mu_hi", nr["mu_hi"].reshape(1, d))
        add_w("f_w_hi", nr["w_hi"].reshape(d, 1))
        add_w("f_v_hi", nr["v_hi"].reshape(1, d))
        f_lines = [
            "    let gate_proj = MatMul(x, f_u)",
            f"    let gate_tau = Constant(value=f32 [{proto._fmt_float(nr['tau'])}])",
            "    let cond = Greater(gate_proj, gate_tau)",
            "    let f_lin = MatMul(x, f_w_hi)",
            f"    let f_c_hi = Constant(value=f32 [{proto._fmt_float(nr['c_hi'])}])",
            "    let f_shift = Add(f_lin, f_c_hi)",
            "    let f_scaled = Mul(f_shift, f_v_hi)",
            "    let y_hi = Add(f_scaled, f_mu_hi)",
            "    let y_s = Where(cond, y_hi, f_mu_lo)",
        ]
    elif fam == "pos0_beacon_branch":
        c0 = np.asarray(rule["c_0"], dtype=np.float64).reshape(1, d)
        crest = np.asarray(rule["c_rest"], dtype=np.float64).reshape(1, d)
        add_w("f_c0", c0)
        add_w("f_crest", crest)
        inputs.append(f"    pos: [i64; {seq_len}]")
        f_lines = [
            "    let zero_pos = Constant(value=i64 0)",
            "    let is_pos0_1d = Equal(pos, zero_pos)",
            "    let ax_last = Constant(value=i64 [1])",
            "    let is_pos0 = Unsqueeze(is_pos0_1d, ax_last)",
        ]
        if "w_0" in rule and "v_0" in rule:
            add_w("f_w0", np.asarray(rule["w_0"], dtype=np.float64).reshape(d, 1))
            add_w("f_v0", np.asarray(rule["v_0"], dtype=np.float64).reshape(1, d))
            f_lines += [
                "    let p0_lin = MatMul(x, f_w0)",
                "    let p0_scaled = Mul(p0_lin, f_v0)",
                "    let y_pos0 = Add(p0_scaled, f_c0)",
                "    let y_s = Where(is_pos0, y_pos0, f_crest)",
            ]
        else:
            f_lines.append("    let y_s = Where(is_pos0, f_c0, f_crest)")
    elif fam == "piecewise_rank2":
        add_w("f_u", np.asarray(rule["u"], dtype=np.float64).reshape(d, 1))
        add_w("f_c_lo", np.asarray(rule["c_lo"], dtype=np.float64).reshape(1, d))
        add_w("f_v_lo", np.asarray(rule["v_lo"], dtype=np.float64))
        add_w("f_u_lo", np.asarray(rule["u_lo"], dtype=np.float64))
        add_w("f_c_hi", np.asarray(rule["c_hi"], dtype=np.float64).reshape(1, d))
        add_w("f_v_hi", np.asarray(rule["v_hi"], dtype=np.float64))
        add_w("f_u_hi", np.asarray(rule["u_hi"], dtype=np.float64))
        f_lines = [
            "    let gate_proj = MatMul(x, f_u)",
            f"    let gate_tau = Constant(value=f32 [{proto._fmt_float(rule['tau'])}])",
            "    let cond = Greater(gate_proj, gate_tau)",
            "    let z_lo = MatMul(x, f_v_lo)",
            "    let p_lo = MatMul(z_lo, f_u_lo)",
            "    let y_lo = Add(p_lo, f_c_lo)",
            "    let z_hi = MatMul(x, f_v_hi)",
            "    let p_hi = MatMul(z_hi, f_u_hi)",
            "    let y_hi = Add(p_hi, f_c_hi)",
            "    let y_s = Where(cond, y_hi, y_lo)",
        ]
    elif fam == "piecewise_4way_2gate":
        add_w("f_u1", np.asarray(rule["u1"], dtype=np.float64).reshape(d, 1))
        add_w("f_u2", np.asarray(rule["u2"], dtype=np.float64).reshape(d, 1))
        for key in ("00", "01", "10", "11"):
            reg = rule["regions"][key]
            add_w(f"f_c_{key}", np.asarray(reg["c"], dtype=np.float64).reshape(1, d))
            add_w(f"f_v_{key}", np.asarray(reg["v"], dtype=np.float64))
            add_w(f"f_u_{key}", np.asarray(reg["u"], dtype=np.float64))
        f_lines = [
            "    let g1_proj = MatMul(x, f_u1)",
            f"    let g1_tau = Constant(value=f32 [{proto._fmt_float(rule['tau1'])}])",
            "    let g1 = Greater(g1_proj, g1_tau)",
            "    let g2_proj = MatMul(x, f_u2)",
            f"    let g2_tau = Constant(value=f32 [{proto._fmt_float(rule['tau2'])}])",
            "    let g2 = Greater(g2_proj, g2_tau)",
        ]
        for key in ("00", "01", "10", "11"):
            f_lines += [
                f"    let z_{key} = MatMul(x, f_v_{key})",
                f"    let p_{key} = MatMul(z_{key}, f_u_{key})",
                f"    let y_{key} = Add(p_{key}, f_c_{key})",
            ]
        f_lines += [
            "    let y_lo = Where(g2, y_01, y_00)",
            "    let y_hi = Where(g2, y_11, y_10)",
            "    let y_s = Where(g1, y_hi, y_lo)",
        ]
    else:
        raise ValueError(f"Unsupported family {fam!r}.")

    # Build REAL .aimdata container with exact SHA-256 (all validation happens BEFORE touching disk)
    aimdata_bytes, aimdata_sha = _build_aimdata(name, inits, opset=opset, ir_version=ir_version)
    out_path = Path(out_dir)
    aimdata_file = f"{name}.aimdata"
    multi_path = out_path / f"{name}.multi.aim"
    onnx_path = out_path / f"{name}.multi.onnx"
    aimdata_path = out_path / aimdata_file

    if not overwrite:
        existing = [p.name for p in (aimdata_path, multi_path, onnx_path) if p.exists()]
        if existing:
            raise FileExistsError(
                f"Refusing to overwrite existing export file(s) {existing} in {out_path}; pass overwrite=True."
            )

    multi_src = "\n".join([
        f"opset {opset} ir {ir_version} multi",
        f'weights "{aimdata_file}" sha256 "{aimdata_sha}"',
        *weight_decls,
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
    multi_bytes = multi_src.encode("utf-8")

    # Compile with REAL origin/main aim_lang.net.multi.read_multi in a temp dir first so
    # any compilation error leaves zero orphan files in `out_dir`.
    import tempfile
    with tempfile.TemporaryDirectory() as stage_dir:
        stage_p = Path(stage_dir)
        (stage_p / aimdata_file).write_bytes(aimdata_bytes)
        stage_multi = stage_p / multi_path.name
        stage_multi.write_bytes(multi_bytes)
        onnx_model, report = read_multi(multi_src, stage_multi)
    onnx_bytes = onnx_model.SerializeToString()

    out_path.mkdir(parents=True, exist_ok=True)
    aimdata_path.write_bytes(aimdata_bytes)
    multi_path.write_bytes(multi_bytes)
    onnx_path.write_bytes(onnx_bytes)

    return {
        "name": name,
        "family": fam,
        "aimdata_file": aimdata_file,
        "aimdata_sha256": aimdata_sha,
        "aimdata_bytes": len(aimdata_bytes),
        "multi_aim_file": multi_path.name,
        "multi_aim_bytes": len(multi_bytes),
        "multi_aim_sha256": _sha256(multi_bytes),
        "onnx_file": onnx_path.name,
        "onnx_bytes": len(onnx_bytes),
        "onnx_sha256": _sha256(onnx_bytes),
        "onnx_model": onnx_model,
        "multi_report": report,
    }


def compile_and_export_if_net(
    out_dir: str | Path,
    *,
    name: str,
    rule: Mapping[str, Any],
    overwrite: bool = False,
    opset: int = 17,
    ir_version: int = 8,
) -> dict[str, Any]:
    """Compile real `origin/main` `net` (with merged `if`) to ONNX.

    Supports constant `pos0_beacon_branch` (single-input `pos_f32: [f32; 1]`; rejects affine
    `w_0`/`v_0` variants rather than silently dropping them) and `piecewise_rank2`
    (single-token `x: [f32; 1, d]`) with real `.safetensors` weights.
    """
    exp1._check_ascii_ident(name)
    fam = str(rule["family"])
    tensors: dict[str, tuple[str, np.ndarray]] = {}
    weight_lines: list[str] = []
    out_path = Path(out_dir)

    if fam == "pos0_beacon_branch":
        if "w_0" in rule or "v_0" in rule:
            raise ValueError(
                "compile_and_export_if_net supports constant pos0_beacon_branch only; "
                "affine branches with w_0/v_0 require compile_and_export_multi."
            )
        exp1._require_finite_float_array(np.asarray(rule["c_0"]), "c_0", "F32")
        exp1._require_finite_float_array(np.asarray(rule["c_rest"]), "c_rest", "F32")
        c0 = np.asarray(rule["c_0"], dtype=np.float32).reshape(1, -1)
        crest = np.asarray(rule["c_rest"], dtype=np.float32).reshape(1, -1)
        d = int(c0.shape[1])
        tensors["f_c0"] = ("F32", c0)
        tensors["f_crest"] = ("F32", crest)
        weight_lines = [f"weight f_c0: [f32; 1, {d}]", f"weight f_crest: [f32; 1, {d}]"]
        src_body = [
            f"net {name}(pos_f32: [f32; 1]) -> [f32; 1, {d}] {{",
            "    let zero_f32 = vector_f32(values=[0.0])",
            "    let y_s = if pos_f32 == zero_f32 { f_c0 } else { f_crest }",
            "    return y_s",
            "}",
        ]
    elif fam == "piecewise_rank2":
        for rk in ("u", "c_lo", "v_lo", "u_lo", "c_hi", "v_hi", "u_hi"):
            exp1._require_finite_float_array(np.asarray(rule[rk]), rk, "F32")
        exp1._require_finite_float_array(np.array([float(rule["tau"])]), "tau", "F32")
        u = np.asarray(rule["u"], dtype=np.float32).reshape(-1, 1)
        d = int(u.shape[0])
        c_lo = np.asarray(rule["c_lo"], dtype=np.float32).reshape(1, d)
        v_lo = np.asarray(rule["v_lo"], dtype=np.float32)
        u_lo = np.asarray(rule["u_lo"], dtype=np.float32)
        c_hi = np.asarray(rule["c_hi"], dtype=np.float32).reshape(1, d)
        v_hi = np.asarray(rule["v_hi"], dtype=np.float32)
        u_hi = np.asarray(rule["u_hi"], dtype=np.float32)
        for k, arr in (
            ("f_u", u), ("f_c_lo", c_lo), ("f_v_lo", v_lo), ("f_u_lo", u_lo),
            ("f_c_hi", c_hi), ("f_v_hi", v_hi), ("f_u_hi", u_hi),
        ):
            tensors[k] = ("F32", arr)
            weight_lines.append(f"weight {k}: {_aim_type('f32', arr.shape)}")
        src_body = [
            f"net {name}(x: [f32; 1, {d}]) -> [f32; 1, {d}] {{",
            "    let gate_proj = x @ f_u",
            "    let gate_score = reducemax(gate_proj, axes=[1], keepdims=0)",
            f"    let gate_tau = vector_f32(values=[{proto._fmt_float(rule['tau'])}])",
            "    let y_s = if gate_score > gate_tau {",
            "        let z_hi = x @ f_v_hi",
            "        let p_hi = z_hi @ f_u_hi",
            "        p_hi + f_c_hi",
            "    } else {",
            "        let z_lo = x @ f_v_lo",
            "        let p_lo = z_lo @ f_u_lo",
            "        p_lo + f_c_lo",
            "    }",
            "    return y_s",
            "}",
        ]
    else:
        raise ValueError(f"compile_and_export_if_net supports pos0_beacon_branch or piecewise_rank2, got {fam!r}.")

    st_blob, st_sha, _ = exp1.serialize_safetensors(tensors)
    st_file = f"{name}.safetensors"
    aim_src = "\n".join([
        f"opset {opset} ir {ir_version}",
        "",
        f'weights "{st_file}" sha256 "{st_sha}"',
        *weight_lines,
        "",
        *src_body,
        "",
    ])
    aim_bytes = aim_src.encode("utf-8")
    # Compile in memory BEFORE writing any files to disk
    parsed = parse_net(aim_src)
    onnx_model = build_net(parsed, {st_file: st_blob})

    st_path = out_path / st_file
    aim_path = out_path / f"{name}.aim"
    if not overwrite:
        existing = [p.name for p in (st_path, aim_path) if p.exists()]
        if existing:
            raise FileExistsError(
                f"Refusing to overwrite existing export file(s) {existing} in {out_path}; pass overwrite=True."
            )

    out_path.mkdir(parents=True, exist_ok=True)
    st_path.write_bytes(st_blob)
    aim_path.write_bytes(aim_bytes)
    return {
        "name": name,
        "family": fam,
        "safetensors_file": st_file,
        "safetensors_sha256": st_sha,
        "safetensors_bytes": len(st_blob),
        "aim_file": aim_path.name,
        "aim_bytes": len(aim_bytes),
        "aim_sha256": _sha256(aim_bytes),
        "onnx_model": onnx_model,
        "onnx_sha256": _sha256(onnx_model.SerializeToString()),
    }


def run_ort_and_compare(
    onnx_model: onnx.ModelProto,
    feeds: Mapping[str, np.ndarray],
    expected_outputs: Sequence[np.ndarray],
    *,
    optimize: bool = True,
) -> dict[str, Any]:
    """Execute compiled ONNX model in `onnxruntime` CPUExecutionProvider and compare vs NumPy."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimize else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    )
    sess = ort.InferenceSession(onnx_model.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"])
    got = sess.run(None, {k: np.ascontiguousarray(v) for k, v in feeds.items()})
    if len(got) != len(expected_outputs):
        raise AssertionError(f"Output count mismatch: ORT {len(got)} vs expected {len(expected_outputs)}.")
    metrics = []
    for i, (g, e) in enumerate(zip(got, expected_outputs, strict=True)):
        gf = np.asarray(g, dtype=np.float32)
        ef = np.asarray(e, dtype=np.float32)
        diff = gf.astype(np.float64) - ef.astype(np.float64)
        e_norm = float(np.linalg.norm(ef.astype(np.float64)))
        d_norm = float(np.linalg.norm(diff))
        metrics.append({
            "index": i,
            "shape": list(gf.shape),
            "max_abs": float(np.max(np.abs(diff))),
            "rms": float(np.sqrt(np.mean(diff * diff))),
            "rel_l2": (d_norm / e_norm) if e_norm > 0 else (0.0 if d_norm == 0 else float("inf")),
            "max_ulp": proto._max_ulp_diff_f32(gf, ef),
        })
    return {"outputs": got, "metrics": metrics, "ort_version": ort.__version__, "optimized": optimize}
