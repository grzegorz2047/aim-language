"""Punkt 6 Discovery & 5-Control Falsification Harness for SwiGLU FFN neuron groups.

Pure NumPy implementation on synthetic 3-layer SwiGLU+RMSNorm mini-transformers
(zero real LLM weights, zero downloads). Follows conventions from:
  - netdbg/conditional.py (paired P/R decomposition, fixed-scale control, replay checks)
  - netdbg/control_match.py (canonical SHA-256 lock, disjoint A/B splits, explicit refusal)
  - ROADMAP.pl.md Punkt 6 (zero, calib_mean, foreign_fn, matched random groups R_1..R_M)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any

import numpy as np


LOCK_FORMAT = "punkt6-ffn-lock 1.3"
REPORT_FORMAT = "punkt6-ffn-report 1.3"
ENGINE_IO_SCHEMA_VERSION = "punkt6-ffn-io-1.2"
VALID_FAMILIES = ("threshold_rank1", "token_lookup")
VALID_DISCOVERY_MODES = ("coactivation", "rank1_write", "token_triggered")
VALID_PRIMARY_METRICS = ("both", "kl", "nll")

# Documented external I/O contract (enables blind synthetic suites without touching internals)
ENGINE_IO_SCHEMA: dict[str, Any] = {
    "version": ENGINE_IO_SCHEMA_VERSION,
    "model_dict": {
        "config": "dict(vocab_size, d_model, d_ff, n_layers, n_heads, rms_eps)",
        "embed": "float64 ndarray (vocab_size, d_model)",
        "final_gamma": "float64 ndarray (d_model,)",
        "lm_head": "float64 ndarray (d_model, vocab_size)",
        "layers": "list of dicts(gamma_attn, w_q, w_k, w_v, w_o, gamma_mlp, w_gate, w_up, w_down); w_down shape (d_model, d_ff)",
    },
    "dataset_dict": {
        "ids": "list[str] unique non-empty trimmed sequence IDs (A and B strictly disjoint)",
        "tokens": "int64 ndarray (n_seqs, seq_len >= 2); full rows AND seq[:-1] contexts strictly unique within A, within B, and across A<->B",
    },
    "thresholds": (
        "REQUIRED in blind mode (`run_blind_suite_case`); pass FalsificationThresholds "
        "(e.g. PROTOCOL_THRESHOLDS_80). Pass enforce_sop_protocol=True to require "
        "min_recovery_vs_mean_* >= 0.80. Note: min_recovery_vs_zero_* (default 0.50) "
        "is enforced as a hard gate alongside min_recovery_vs_mean_* for active metrics."
    ),
    "verdicts": [
        "PASS",
        "PASS_OVERRIDE",
        "REJECTED",
        "REJECTED_SCALE_ONLY",
        "insufficient_signal",
        "insufficient_matched_controls",
        "INVALID_REPLAY",
    ],
    "controls": [
        "zero",
        "calib_mean",
        "foreign_fn",
        "foreign_wrong_trigger",
        "foreign_wrong_direction",
        "matched_random_R_1..R_M (full f refit at identical budget)",
    ],
    "metrics": ["nll", "delta_nll", "kl (nats, KL(clean || variant))", "rmsnorm_inv_rms_ratio", "P/R + coax closure"],
}


class StageALockError(ValueError):
    """Raised when Stage-A -> Stage-B cryptographic lock or split invariants fail."""


# ---------------------------------------------------------------------------
# Canonical hashing & validation helpers (control_match.py conventions)
# ---------------------------------------------------------------------------

def _to_jsonable(obj: Any) -> Any:
    """Convert nested structures (including NumPy arrays) into bit-exact JSON."""
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        return {
            "__ndarray__": True,
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
            "data_hex": arr.tobytes().hex(),
        }
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError("Non-finite float in canonical payload")
        return {"__f64__": val.hex()}
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("Non-finite float in canonical payload")
        return {"__f64__": obj.hex()}
    if isinstance(obj, (int, bool, str)) or obj is None:
        return obj
    if isinstance(obj, tuple):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, list):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    raise TypeError(f"Unsupported type for canonical hashing: {type(obj).__name__}")


def canonical_sha256(payload: Any) -> str:
    """Deterministic SHA-256 digest of arbitrary JSON/NumPy payloads."""
    encoded = json.dumps(
        _to_jsonable(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _check_id(value: Any, label: str = "id") -> str:
    if type(value) is not str or not value or value != value.strip():
        raise StageALockError(f"{label} must be a non-empty string without outer whitespace")
    return value


def verify_disjoint_splits(stage_a_ids: list[str], stage_b_ids: list[str], min_seqs: int = 2) -> None:
    """Enforce strictly disjoint, unique, non-empty Stage-A and Stage-B sequence IDs."""
    for name, ids in (("stage_a_ids", stage_a_ids), ("stage_b_ids", stage_b_ids)):
        if type(ids) is not list or len(ids) < min_seqs:
            raise StageALockError(f"{name} must be a list of at least {min_seqs} IDs")
        for key in ids:
            _check_id(key, name)
        if len(set(ids)) != len(ids):
            raise StageALockError(f"Duplicate ID in {name}")
    overlap = set(stage_a_ids) & set(stage_b_ids)
    if overlap:
        raise StageALockError(f"Stage-A / Stage-B data leakage detected: overlapping IDs {sorted(overlap)[:5]}")


# ---------------------------------------------------------------------------
# Pure-NumPy 3-layer SwiGLU + RMSNorm mini-transformer
# ---------------------------------------------------------------------------

def silu(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    # Numerically stable sigmoid(x)
    pos = x64 >= 0
    out = np.empty_like(x64)
    exp_neg = np.exp(-x64[pos])
    out[pos] = x64[pos] / (1.0 + exp_neg)
    exp_pos = np.exp(x64[~pos])
    out[~pos] = x64[~pos] * exp_pos / (1.0 + exp_pos)
    return out


def rmsnorm(
    x: np.ndarray,
    gamma: np.ndarray,
    eps: float,
    fixed_inv_rms: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (normed_x, inv_rms) where inv_rms has shape x.shape[:-1] + (1,)."""
    x64 = np.asarray(x, dtype=np.float64)
    if fixed_inv_rms is None:
        inv_rms = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    else:
        inv_rms = np.asarray(fixed_inv_rms, dtype=np.float64)
    return x64 * inv_rms * gamma, inv_rms


def log_softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    return z_shift - np.log(np.sum(np.exp(z_shift), axis=-1, keepdims=True))


def sequence_nll_and_kl(
    logits_clean: np.ndarray,
    logits_test: np.ndarray,
    targets: np.ndarray,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Compute exact FP64 per-token NLL and full-distribution KL(p_clean || p_test).

    Returns (mean_nll, mean_kl, per_token_nll, per_token_kl).
    """
    log_p = log_softmax(logits_clean)
    log_q = log_softmax(logits_test)
    if log_p.shape != log_q.shape or log_q.ndim != 2:
        raise ValueError("logits_clean and logits_test must have matching 2D shapes (T, vocab_size)")
    t_arr = _validate_token_vector(
        targets,
        min_len=1,
        vocab_size=int(log_q.shape[-1]),
        err_cls=ValueError,
        label="targets",
    )
    if t_arr.shape[0] != log_q.shape[0]:
        raise ValueError(f"targets length {t_arr.shape[0]} != logits length {log_q.shape[0]}")
    p = np.exp(log_p)
    # Full-distribution KL in nats, clamped only against -1e-16 roundoff
    kl_tok = np.sum(p * (log_p - log_q), axis=-1)
    kl_tok = np.maximum(kl_tok, 0.0)
    idx = np.arange(t_arr.shape[0])
    nll_tok = -log_q[idx, t_arr]
    return float(np.mean(nll_tok)), float(np.mean(kl_tok)), nll_tok, kl_tok


@dataclass
class MiniTransformerConfig:
    vocab_size: int = 32
    d_model: int = 24
    d_ff: int = 64
    n_layers: int = 3
    n_heads: int = 2
    rms_eps: float = 1e-6


@dataclass
class SwiGLULayerWeights:
    gamma_attn: np.ndarray   # (d_model,)
    w_q: np.ndarray          # (d_model, d_model)
    w_k: np.ndarray          # (d_model, d_model)
    w_v: np.ndarray          # (d_model, d_model)
    w_o: np.ndarray          # (d_model, d_model)
    gamma_mlp: np.ndarray    # (d_model,)
    w_gate: np.ndarray       # (d_model, d_ff)
    w_up: np.ndarray         # (d_model, d_ff)
    w_down: np.ndarray       # (d_model, d_ff)  -- column j is write vector for neuron j


@dataclass
class MiniTransformer:
    config: MiniTransformerConfig
    embed: np.ndarray                  # (vocab_size, d_model)
    layers: list[SwiGLULayerWeights]   # length == n_layers (3)
    final_gamma: np.ndarray            # (d_model,)
    lm_head: np.ndarray                # (d_model, vocab_size)

    def weights_sha256(self) -> str:
        payload = {
            "config": {
                "vocab_size": self.config.vocab_size,
                "d_model": self.config.d_model,
                "d_ff": self.config.d_ff,
                "n_layers": self.config.n_layers,
                "n_heads": self.config.n_heads,
                "rms_eps": self.config.rms_eps,
            },
            "embed": self.embed,
            "final_gamma": self.final_gamma,
            "lm_head": self.lm_head,
            "layers": [
                {
                    "gamma_attn": lw.gamma_attn,
                    "w_q": lw.w_q,
                    "w_k": lw.w_k,
                    "w_v": lw.w_v,
                    "w_o": lw.w_o,
                    "gamma_mlp": lw.gamma_mlp,
                    "w_gate": lw.w_gate,
                    "w_up": lw.w_up,
                    "w_down": lw.w_down,
                }
                for lw in self.layers
            ],
        }
        return canonical_sha256(payload)


def init_random_transformer(config: MiniTransformerConfig, seed: int = 0) -> MiniTransformer:
    """Isotropic random 3-layer SwiGLU+RMSNorm mini-transformer (pure NumPy)."""
    if config.d_model % config.n_heads != 0:
        raise ValueError("d_model must be divisible by n_heads")
    rng = np.random.default_rng(seed)
    d, h, v = config.d_model, config.d_ff, config.vocab_size
    s_d = 1.0 / math.sqrt(d)
    s_h = 1.0 / math.sqrt(h)
    embed = rng.normal(0.0, 0.5, size=(v, d)).astype(np.float64)
    layers = []
    for _ in range(config.n_layers):
        layers.append(
            SwiGLULayerWeights(
                gamma_attn=np.ones(d, dtype=np.float64),
                w_q=rng.normal(0.0, s_d, size=(d, d)).astype(np.float64),
                w_k=rng.normal(0.0, s_d, size=(d, d)).astype(np.float64),
                w_v=rng.normal(0.0, s_d, size=(d, d)).astype(np.float64),
                w_o=rng.normal(0.0, s_d * 0.5, size=(d, d)).astype(np.float64),
                gamma_mlp=np.ones(d, dtype=np.float64),
                w_gate=rng.normal(0.0, s_d, size=(d, h)).astype(np.float64),
                w_up=rng.normal(0.0, s_d, size=(d, h)).astype(np.float64),
                w_down=rng.normal(0.0, s_h * 0.8, size=(d, h)).astype(np.float64),
            )
        )
    final_gamma = np.ones(d, dtype=np.float64)
    lm_head = rng.normal(0.0, s_d, size=(d, v)).astype(np.float64)
    return MiniTransformer(config=config, embed=embed, layers=layers, final_gamma=final_gamma, lm_head=lm_head)


def _validate_model_vocab(model: MiniTransformer, err_cls: type[Exception] = ValueError) -> int:
    """Validate model.config.vocab_size consistency against embed and lm_head shapes."""
    v = model.config.vocab_size
    if type(v) is not int or v < 2:
        raise err_cls(f"Invalid model vocab_size: {v!r}")
    if model.embed.ndim != 2 or model.embed.shape[0] != v:
        raise err_cls(f"model.embed shape {model.embed.shape} inconsistent with vocab_size={v}")
    if model.lm_head.ndim != 2 or model.lm_head.shape[1] != v:
        raise err_cls(f"model.lm_head shape {model.lm_head.shape} inconsistent with vocab_size={v}")
    return v


def _validate_token_vector(
    raw_row: Any,
    *,
    min_len: int = 2,
    vocab_size: int | None = None,
    err_cls: type[Exception] = ValueError,
    label: str = "row",
) -> np.ndarray:
    """Strictly validate a 1D integer token-ID vector (no bool/float, >= 0, < vocab_size) BEFORE casting."""
    if isinstance(raw_row, np.ndarray):
        if raw_row.ndim != 1 or raw_row.shape[0] < min_len:
            raise err_cls(f"{label} must be 1D with length >= {min_len}")
        if raw_row.dtype.kind not in ("i", "u"):
            raise err_cls(
                f"{label} must contain strict integer token IDs (no bool or float), got dtype {raw_row.dtype}"
            )
        if raw_row.dtype == np.uint64 and bool(np.any(raw_row > np.iinfo(np.int64).max)):
            raise err_cls(f"{label} contains uint64 token ID exceeding int64 range")
        arr = np.asarray(raw_row, dtype=np.int64)
    elif isinstance(raw_row, (list, tuple)):
        if len(raw_row) < min_len:
            raise err_cls(f"{label} must have length >= {min_len}")
        vals: list[int] = []
        i64_max = (1 << 63) - 1
        i64_min = -(1 << 63)
        for t in raw_row:
            if isinstance(t, bool) or not isinstance(t, (int, np.integer)):
                raise err_cls(f"{label} contains non-integer token ID {t!r}")
            ti = int(t)
            if ti < i64_min or ti > i64_max:
                raise err_cls(f"{label} contains token ID {ti} outside int64 range")
            vals.append(ti)
        arr = np.asarray(vals, dtype=np.int64)
    else:
        raise err_cls(f"{label} must be a 1D integer sequence")

    if bool(np.any(arr < 0)):
        raise err_cls(f"{label} contains negative token ID(s) < 0")
    if vocab_size is not None:
        if type(vocab_size) is not int or vocab_size < 2:
            raise err_cls(f"Invalid vocab_size {vocab_size!r}")
        if bool(np.any(arr >= vocab_size)):
            raise err_cls(f"{label} contains token ID(s) >= vocab_size ({vocab_size})")
    return arr


def _validate_token_matrix(
    raw_tokens: Any,
    *,
    n_ids: int | None = None,
    vocab_size: int | None = None,
    err_cls: type[Exception] = ValueError,
    label: str = "tokens",
) -> np.ndarray:
    """Strictly validate a 2D integer token-ID matrix (no bool/float, [0, vocab_size)) BEFORE casting."""
    if isinstance(raw_tokens, np.ndarray):
        if raw_tokens.ndim != 2 or raw_tokens.shape[0] < 1 or raw_tokens.shape[1] < 2:
            raise err_cls(f"{label} must have shape (n_seqs>=1, seq_len>=2)")
        if n_ids is not None and raw_tokens.shape[0] != n_ids:
            raise err_cls(f"{label} row count {raw_tokens.shape[0]} != len(ids) {n_ids}")
        if raw_tokens.dtype.kind not in ("i", "u"):
            raise err_cls(
                f"{label} must contain strict integer token IDs (no bool or float), got dtype {raw_tokens.dtype}"
            )
        if raw_tokens.dtype == np.uint64 and bool(np.any(raw_tokens > np.iinfo(np.int64).max)):
            raise err_cls(f"{label} contains uint64 token ID exceeding int64 range")
        arr = np.asarray(raw_tokens, dtype=np.int64)
    elif isinstance(raw_tokens, (list, tuple)):
        if len(raw_tokens) < 1 or (n_ids is not None and len(raw_tokens) != n_ids):
            raise err_cls(f"{label} row count does not match expected n_ids={n_ids}")
        rows = [
            _validate_token_vector(r, min_len=2, vocab_size=vocab_size, err_cls=err_cls, label=label)
            for r in raw_tokens
        ]
        seq_len = rows[0].shape[0]
        if any(r.shape[0] != seq_len for r in rows):
            raise err_cls(f"{label} rows must all have identical sequence length")
        arr = np.stack(rows, axis=0)
    else:
        raise err_cls(f"{label} must be a 2D integer token matrix")

    if bool(np.any(arr < 0)):
        raise err_cls(f"{label} contains negative token ID(s) < 0")
    if vocab_size is not None:
        if type(vocab_size) is not int or vocab_size < 2:
            raise err_cls(f"Invalid vocab_size {vocab_size!r}")
        if bool(np.any(arr >= vocab_size)):
            raise err_cls(f"{label} contains token ID(s) >= vocab_size ({vocab_size})")
    return arr


def row_sha256(row: np.ndarray) -> str:
    """Canonical SHA-256 of one token sequence encoded as little-endian int64 bytes."""
    arr = _validate_token_vector(row, min_len=2, err_cls=ValueError, label="row")
    return hashlib.sha256(np.asarray(arr, dtype="<i8").tobytes()).hexdigest()


def context_sha256(row: np.ndarray) -> str:
    """Canonical SHA-256 of KL evaluation context `seq[:-1]` (little-endian int64 bytes)."""
    arr = _validate_token_vector(row, min_len=2, err_cls=ValueError, label="row")
    return hashlib.sha256(np.asarray(arr[:-1], dtype="<i8").tobytes()).hexdigest()


def causal_prefix_sha256s(row: np.ndarray, min_prefix_len: int = 5) -> list[str]:
    """Canonical SHA-256 digests of causal prefixes `row[:L]` for L in [min_L, len(row)-1]."""
    arr = _validate_token_vector(row, min_len=2, err_cls=ValueError, label="row")
    arr_le = np.asarray(arr, dtype="<i8")
    t_ctx = int(arr_le.shape[0]) - 1
    start_l = min(max(2, int(min_prefix_len)), t_ctx)
    return [hashlib.sha256(arr_le[:L].tobytes()).hexdigest() for L in range(start_l, t_ctx + 1)]


def _is_hex_sha256(value: Any) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


@dataclass
class TokenDataset:
    """Collection of named token sequences for Stage A (selection) or Stage B (evaluation)."""
    ids: list[str]
    tokens: np.ndarray  # shape (n_seqs, seq_len), dtype int64, non-negative strict integers

    def __post_init__(self) -> None:
        if type(self.ids) is not list or not self.ids:
            raise ValueError("Dataset ids must be a non-empty list")
        for key in self.ids:
            _check_id(key, "dataset id")
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Duplicate dataset id")
        arr = _validate_token_matrix(
            self.tokens, n_ids=len(self.ids), vocab_size=None, err_cls=ValueError, label="tokens"
        )
        row_hashes = [row_sha256(arr[i]) for i in range(arr.shape[0])]
        if len(set(row_hashes)) != len(row_hashes):
            raise ValueError("Duplicate token sequence row within dataset")
        ctx_hashes = [context_sha256(arr[i]) for i in range(arr.shape[0])]
        if len(set(ctx_hashes)) != len(ctx_hashes):
            raise ValueError("Duplicate evaluation context (seq[:-1]) within dataset")
        self.tokens = arr

    def row_sha256s(self) -> list[str]:
        return [row_sha256(self.tokens[i]) for i in range(self.tokens.shape[0])]

    def context_sha256s(self) -> list[str]:
        return [context_sha256(self.tokens[i]) for i in range(self.tokens.shape[0])]

    def prefix_sha256s(self, min_prefix_len: int = 5) -> list[str]:
        out: set[str] = set()
        for i in range(self.tokens.shape[0]):
            out.update(causal_prefix_sha256s(self.tokens[i], min_prefix_len=min_prefix_len))
        return sorted(out)

    def sha256(self) -> str:
        # Order-invariant hash over (id, token_row) pairs
        rows = sorted(
            (seq_id, [int(t) for t in self.tokens[i]])
            for i, seq_id in enumerate(self.ids)
        )
        return canonical_sha256(rows)


def _causal_attention(
    x_norm: np.ndarray,
    lw: SwiGLULayerWeights,
    n_heads: int,
) -> np.ndarray:
    """Causal multi-head self-attention for a single sequence (T, d)."""
    t_len, d = x_norm.shape
    head_dim = d // n_heads
    q = (x_norm @ lw.w_q).reshape(t_len, n_heads, head_dim)
    k = (x_norm @ lw.w_k).reshape(t_len, n_heads, head_dim)
    v = (x_norm @ lw.w_v).reshape(t_len, n_heads, head_dim)
    scale = 1.0 / math.sqrt(head_dim)
    mask = np.triu(np.ones((t_len, t_len), dtype=bool), k=1)
    out = np.empty_like(q)
    for hd in range(n_heads):
        scores = (q[:, hd, :] @ k[:, hd, :].T) * scale
        scores = np.where(mask, -1e30, scores)
        scores -= np.max(scores, axis=-1, keepdims=True)
        attn = np.exp(scores)
        attn /= np.sum(attn, axis=-1, keepdims=True)
        out[:, hd, :] = attn @ v[:, hd, :]
    return out.reshape(t_len, d) @ lw.w_o


def _swiglu_split(
    x_norm: np.ndarray,
    lw: SwiGLULayerWeights,
    group_s: tuple[int, ...] | list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute h, mlp_Sc, mlp_S for a single sequence (T, d)."""
    h = silu(x_norm @ lw.w_gate) * (x_norm @ lw.w_up)
    if not group_s:
        return h, h @ lw.w_down.T, np.zeros_like(x_norm)
    idx_s = np.asarray(group_s, dtype=np.int64)
    mask_sc = np.ones(lw.w_down.shape[1], dtype=bool)
    mask_sc[idx_s] = False
    mlp_sc = h[:, mask_sc] @ lw.w_down[:, mask_sc].T
    mlp_s = h[:, idx_s] @ lw.w_down[:, idx_s].T
    return h, mlp_sc, mlp_s


def forward_sequence(
    model: MiniTransformer,
    tokens: np.ndarray,
    *,
    target_layer: int | None = None,
    group_s: tuple[int, ...] | list[int] | None = None,
    replacement_fn: Any = None,
    capture_clean_cache: bool = False,
    fixed_inv_rms: dict[str, np.ndarray] | None = None,
    downstream_layer: int | None = None,
    downstream_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact FP64 forward pass on one token sequence (T,) with optional interventions.

    If `fixed_inv_rms` is provided, every RMSNorm AFTER `target_layer`'s MLP
    (and `final_norm`) uses the frozen clean `inv_rms` values.
    If `downstream_layer` and `downstream_override` are provided, that layer's
    MLP output is replaced by `downstream_override` (used for P/R freeze & f01/f11).
    """
    cfg = model.config
    v_sz = _validate_model_vocab(model, err_cls=ValueError)
    tokens = _validate_token_vector(tokens, min_len=2, vocab_size=v_sz, err_cls=ValueError, label="tokens")
    eps = cfg.rms_eps
    x = model.embed[tokens].astype(np.float64, copy=True)

    inv_rms_map: dict[str, np.ndarray] = {}
    mlp_outputs: dict[int, np.ndarray] = {}
    layer_x_norm: dict[int, np.ndarray] = {}
    layer_h: dict[int, np.ndarray] = {}
    layer_y_s: dict[int, np.ndarray] = {}

    for ell, lw in enumerate(model.layers):
        use_fixed = fixed_inv_rms is not None and (target_layer is None or ell > target_layer)
        # Attention sublayer
        k_attn = f"L{ell}.attn_norm"
        x_an, ir_a = rmsnorm(
            x,
            lw.gamma_attn,
            eps,
            fixed_inv_rms[k_attn] if use_fixed and k_attn in fixed_inv_rms else None,
        )
        inv_rms_map[k_attn] = ir_a
        x = x + _causal_attention(x_an, lw, cfg.n_heads)

        # MLP sublayer
        k_mlp = f"L{ell}.mlp_norm"
        use_fixed_mlp = fixed_inv_rms is not None and (target_layer is not None and ell > target_layer)
        x_mn, ir_m = rmsnorm(
            x,
            lw.gamma_mlp,
            eps,
            fixed_inv_rms[k_mlp] if use_fixed_mlp and k_mlp in fixed_inv_rms else None,
        )
        inv_rms_map[k_mlp] = ir_m
        if capture_clean_cache:
            layer_x_norm[ell] = x_mn

        if target_layer is not None and ell == target_layer and group_s is not None:
            h, mlp_sc, mlp_s = _swiglu_split(x_mn, lw, group_s)
            if capture_clean_cache:
                layer_h[ell] = h
                layer_y_s[ell] = mlp_s
            if replacement_fn is not None:
                rep_write = np.asarray(replacement_fn(tokens, x_mn, mlp_s), dtype=np.float64)
                if rep_write.shape != mlp_s.shape:
                    raise ValueError(f"replacement_fn returned shape {rep_write.shape}, expected {mlp_s.shape}")
                mlp_out = mlp_sc + rep_write
            else:
                mlp_out = mlp_sc + mlp_s
        elif downstream_layer is not None and ell == downstream_layer and downstream_override is not None:
            if capture_clean_cache:
                h, mlp_out_orig, _ = _swiglu_split(x_mn, lw, None)
                layer_h[ell] = h
                mlp_outputs[ell] = mlp_out_orig
            mlp_out = np.asarray(downstream_override, dtype=np.float64)
        else:
            h, mlp_out, _ = _swiglu_split(x_mn, lw, None)
            if capture_clean_cache:
                layer_h[ell] = h

        if capture_clean_cache and ell not in mlp_outputs:
            mlp_outputs[ell] = mlp_out
        x = x + mlp_out

    k_final = "final_norm"
    x_fn, ir_f = rmsnorm(
        x,
        model.final_gamma,
        eps,
        fixed_inv_rms[k_final] if fixed_inv_rms is not None and k_final in fixed_inv_rms else None,
    )
    inv_rms_map[k_final] = ir_f
    logits = x_fn @ model.lm_head

    out: dict[str, Any] = {
        "logits": logits,
        "inv_rms": inv_rms_map,
    }
    if capture_clean_cache:
        out["x_norm"] = layer_x_norm
        out["h"] = layer_h
        out["mlp_outputs"] = mlp_outputs
        out["y_s"] = layer_y_s
    return out


# ---------------------------------------------------------------------------
# Replacement rule families (AIM-ready: threshold_rank1 & token_lookup)
# ---------------------------------------------------------------------------

def fit_calib_mean(y_s: np.ndarray) -> np.ndarray:
    """Stage-A calibration mean vector for group output Y_S (N, d)."""
    return np.mean(y_s, axis=0).astype(np.float64)


def fit_threshold_rank1(
    tokens: np.ndarray,
    x_norm: np.ndarray,
    y_s: np.ndarray,
    *,
    n_quantiles: int = 19,
    ridge: float = 1e-4,
    precomputed_u: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit Family B directional threshold gate on Stage-A activations only.

    Model:
        if u^T x > tau:
            mu_hi + (x @ w_hi) * v_hi
        else:
            mu_lo
    where v_hi is unit vector (principal output direction of active branch) and
    w_hi is a ridge-regularized scalar projection on the active branch.
    """
    n, d = x_norm.shape
    mu_all = np.mean(y_s, axis=0)
    yc = y_s - mu_all

    # Candidate gate directions u:
    #   1) optional caller-provided direction
    #   2) energy-weighted / ridge map from x to scalar energy ||y_s||
    #   3) leading output PC -> ridge map back into x
    #   4) energy-weighted mean x direction
    candidates_u: list[np.ndarray] = []
    if precomputed_u is not None:
        u0 = np.asarray(precomputed_u, dtype=np.float64)
        norm_u0 = np.linalg.norm(u0)
        if norm_u0 > 1e-12:
            candidates_u.append(u0 / norm_u0)

    norms = np.linalg.norm(y_s, axis=1)
    # 1) Ridge linear map from x to scalar energy ||y_s||
    en_c = norms - np.mean(norms)
    x_c = x_norm - np.mean(x_norm, axis=0, keepdims=True)
    if np.linalg.norm(en_c) > 1e-12:
        gram = x_c.T @ x_c + (ridge * n) * np.eye(d)
        u_en = np.linalg.solve(gram, x_c.T @ en_c)
        if np.linalg.norm(u_en) > 1e-12:
            candidates_u.append(u_en / np.linalg.norm(u_en))

    # 2) Leading output PC -> ridge map back into x
    if np.linalg.norm(yc) > 1e-12:
        _, _, vt_y = np.linalg.svd(yc, full_matrices=False)
        v_dom = vt_y[0]
        score_y = yc @ v_dom
        gram = x_c.T @ x_c + (ridge * n) * np.eye(d)
        u_pc = np.linalg.solve(gram, x_c.T @ score_y)
        if np.linalg.norm(u_pc) > 1e-12:
            candidates_u.append(u_pc / np.linalg.norm(u_pc))
            candidates_u.append(-u_pc / np.linalg.norm(u_pc))

    # 3) Energy-weighted mean x direction
    w_norm = np.sum(norms)
    if w_norm > 1e-12:
        u_wm = np.sum(x_norm * norms[:, None], axis=0) / w_norm
        if np.linalg.norm(u_wm) > 1e-12:
            candidates_u.append(u_wm / np.linalg.norm(u_wm))

    if not candidates_u:
        u_fallback = np.zeros(d, dtype=np.float64)
        u_fallback[0] = 1.0
        candidates_u.append(u_fallback)

    best_mse = math.inf
    best_params: dict[str, Any] | None = None

    qs = np.linspace(0.10, 0.90, max(3, n_quantiles))
    for u in candidates_u:
        proj = x_norm @ u
        # Include 0.0 explicitly (natural bias-free SwiGLU threshold)
        taus = np.unique(np.concatenate([np.quantile(proj, qs), np.array([0.0])]))
        for tau in taus:
            hi = proj > tau
            n_hi = int(np.sum(hi))
            n_lo = n - n_hi
            if n_hi < max(4, d // 4) or n_lo < 2:
                continue
            y_hi = y_s[hi]
            y_lo = y_s[~hi]
            mu_lo = np.mean(y_lo, axis=0)
            mu_hi = np.mean(y_hi, axis=0)
            y_hi_c = y_hi - mu_hi
            x_hi = x_norm[hi]
            x_hi_c = x_hi - np.mean(x_hi, axis=0, keepdims=True)
            x_hi_mean = np.mean(x_hi, axis=0)

            # Rank-1 output direction on active branch
            if np.linalg.norm(y_hi_c) > 1e-12:
                _, _, vt = np.linalg.svd(y_hi_c, full_matrices=False)
                v_hi = vt[0]
                t_hi = y_hi_c @ v_hi
                gram_hi = x_hi_c.T @ x_hi_c + (ridge * n_hi) * np.eye(d)
                w_hi = np.linalg.solve(gram_hi, x_hi_c.T @ t_hi)
            else:
                v_hi = np.zeros(d, dtype=np.float64)
                w_hi = np.zeros(d, dtype=np.float64)

            pred = np.empty_like(y_s)
            pred[~hi] = mu_lo
            pred[hi] = mu_hi + np.outer((x_hi - x_hi_mean) @ w_hi, v_hi)
            mse = float(np.mean((y_s - pred) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_params = {
                    "family": "threshold_rank1",
                    "u": u.astype(np.float64),
                    "tau": float(tau),
                    "mu_lo": mu_lo.astype(np.float64),
                    "mu_hi": mu_hi.astype(np.float64),
                    "x_hi_mean": x_hi_mean.astype(np.float64),
                    "w_hi": w_hi.astype(np.float64),
                    "v_hi": v_hi.astype(np.float64),
                    "stage_a_mse": mse,
                    "stage_a_active_frac": float(n_hi / n),
                }

    if best_params is None:
        # Degenerate fallback: constant mean (never leaks Stage B)
        u0 = np.zeros(d, dtype=np.float64)
        u0[0] = 1.0
        best_params = {
            "family": "threshold_rank1",
            "u": u0,
            "tau": 0.0,
            "mu_lo": mu_all.astype(np.float64),
            "mu_hi": mu_all.astype(np.float64),
            "x_hi_mean": np.mean(x_norm, axis=0).astype(np.float64),
            "w_hi": np.zeros(d, dtype=np.float64),
            "v_hi": np.zeros(d, dtype=np.float64),
            "stage_a_mse": float(np.mean((y_s - mu_all) ** 2)),
            "stage_a_active_frac": 0.0,
        }
    return best_params


def fit_token_lookup(
    tokens: np.ndarray,
    x_norm: np.ndarray,
    y_s: np.ndarray,
    *,
    vocab_size: int,
    max_entries: int = 8,
    min_count: int = 2,
) -> dict[str, Any]:
    """Fit Family A sparse token-ID lookup table on Stage-A activations only.

    Model:
        if token in table:
            table[token]
        else:
            default_vec
    """
    n, d = y_s.shape
    mu_all = np.mean(y_s, axis=0)
    uniq, counts = np.unique(tokens, return_counts=True)
    # Score each token by Stage-A sum of squared residual reduction vs mu_all
    scored: list[tuple[float, int, np.ndarray]] = []
    for tok, cnt in zip(uniq, counts):
        if int(cnt) < min_count:
            continue
        mask = tokens == tok
        tok_mean = np.mean(y_s[mask], axis=0)
        gain = float(cnt) * float(np.sum((tok_mean - mu_all) ** 2))
        scored.append((gain, int(tok), tok_mean))
    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen = scored[:max_entries]
    table_tokens = [tok for _, tok, _ in chosen]
    if table_tokens:
        table_vecs = np.stack([vec for _, _, vec in chosen], axis=0).astype(np.float64)
        covered = np.isin(tokens, table_tokens)
        default_vec = np.mean(y_s[~covered], axis=0) if np.any(~covered) else mu_all.copy()
    else:
        table_vecs = np.zeros((0, d), dtype=np.float64)
        default_vec = mu_all.copy()

    pred = np.broadcast_to(default_vec, (n, d)).copy()
    for i, tok in enumerate(table_tokens):
        pred[tokens == tok] = table_vecs[i]
    mse = float(np.mean((y_s - pred) ** 2))
    return {
        "family": "token_lookup",
        "vocab_size": int(vocab_size),
        "table_tokens": table_tokens,
        "table_vecs": table_vecs,
        "default_vec": default_vec.astype(np.float64),
        "stage_a_mse": mse,
    }


def apply_rule(params: dict[str, Any], tokens: np.ndarray, x_norm: np.ndarray) -> np.ndarray:
    """Evaluate a frozen replacement rule on one sequence."""
    family = params["family"]
    if family == "threshold_rank1":
        proj = x_norm @ params["u"]
        hi = proj > params["tau"]
        out = np.empty_like(x_norm, dtype=np.float64)
        out[~hi] = params["mu_lo"]
        if np.any(hi):
            coeff = (x_norm[hi] - params["x_hi_mean"]) @ params["w_hi"]
            out[hi] = params["mu_hi"] + np.outer(coeff, params["v_hi"])
        return out
    if family == "token_lookup":
        out = np.broadcast_to(params["default_vec"], x_norm.shape).copy().astype(np.float64)
        for i, tok in enumerate(params["table_tokens"]):
            out[tokens == tok] = params["table_vecs"][i]
        return out
    if family == "constant_mean":
        return np.broadcast_to(params["mu"], x_norm.shape).copy().astype(np.float64)
    if family == "foreign_composite":
        # Combines a centered scalar trigger envelope from one rule with a direction vector from another
        trig = np.asarray(apply_rule(params["trigger_rule"], tokens, x_norm), dtype=np.float64)
        trig_centered = trig - params["trigger_mu"][None, :]
        scalar = trig_centered @ params["trigger_proj"]
        if params["match_scale"] is not None:
            cur_rms = float(np.sqrt(np.mean(scalar * scalar)))
            if cur_rms > 1e-12:
                scalar = scalar * (params["match_scale"] / cur_rms)
        else:
            scalar = scalar * params["scale_factor"]
        return params["mu_base"][None, :] + np.outer(scalar, params["out_dir"])
    if family == "gate_only_threshold":
        proj = x_norm @ params["u"]
        hi = proj > params["tau"]
        out = np.empty_like(x_norm, dtype=np.float64)
        out[~hi] = params["mu_lo"]
        out[hi] = params["mu_hi"]
        return out
    raise ValueError(f"Unknown rule family: {family!r}")


def fit_gate_only_threshold(
    tokens: np.ndarray,
    x_norm: np.ndarray,
    y_s: np.ndarray,
    u_gate: np.ndarray,
    *,
    n_quantiles: int = 19,
) -> dict[str, Any]:
    """Deliberately naive gate-only threshold rule (no up(x) sign/amplitude branch).

    Model:
        if u_gate^T x > tau: mu_hi else: mu_lo
    Used by Canary 4 to verify the harness rejects a gate-only approximation
    when up(x) flips sign under identical gate(x).
    """
    n, d = x_norm.shape
    u = np.asarray(u_gate, dtype=np.float64)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    proj = x_norm @ u
    qs = np.linspace(0.10, 0.90, max(3, n_quantiles))
    taus = np.unique(np.concatenate([np.quantile(proj, qs), np.array([0.0])]))
    best_mse = math.inf
    best = None
    for tau in taus:
        hi = proj > tau
        n_hi = int(np.sum(hi))
        if n_hi < 2 or n - n_hi < 2:
            continue
        mu_hi = np.mean(y_s[hi], axis=0)
        mu_lo = np.mean(y_s[~hi], axis=0)
        pred = np.empty_like(y_s)
        pred[hi] = mu_hi
        pred[~hi] = mu_lo
        mse = float(np.mean((y_s - pred) ** 2))
        if mse < best_mse:
            best_mse = mse
            best = (float(tau), mu_lo, mu_hi)
    if best is None:
        mu_all = np.mean(y_s, axis=0)
        best = (0.0, mu_all, mu_all)
        best_mse = float(np.mean((y_s - mu_all) ** 2))
    tau_b, mu_lo_b, mu_hi_b = best
    return {
        "family": "gate_only_threshold",
        "u": u,
        "tau": tau_b,
        "mu_lo": mu_lo_b.astype(np.float64),
        "mu_hi": mu_hi_b.astype(np.float64),
        "stage_a_mse": best_mse,
    }


def fit_rule(
    family: str,
    tokens: np.ndarray,
    x_norm: np.ndarray,
    y_s: np.ndarray,
    *,
    vocab_size: int,
    max_lookup_entries: int = 8,
    precomputed_u: np.ndarray | None = None,
) -> dict[str, Any]:
    if family == "threshold_rank1":
        return fit_threshold_rank1(tokens, x_norm, y_s, precomputed_u=precomputed_u)
    if family == "token_lookup":
        return fit_token_lookup(tokens, x_norm, y_s, vocab_size=vocab_size, max_entries=max_lookup_entries)
    raise ValueError(f"Unsupported family {family!r}; expected one of {VALID_FAMILIES}")


# ---------------------------------------------------------------------------
# Stage-A activation collection, neuron statistics & group discovery
# ---------------------------------------------------------------------------

def _dominant_output_dir(y_s: np.ndarray, mu_s: np.ndarray) -> np.ndarray:
    """Unit leading principal output direction of centered Stage-A writes (d,)."""
    yc = y_s - mu_s[None, :]
    if float(np.linalg.norm(yc)) <= 1e-12:
        d = y_s.shape[1]
        v = np.zeros(d, dtype=np.float64)
        v[0] = 1.0
        return v
    _, _, vt = np.linalg.svd(yc, full_matrices=False)
    return vt[0].astype(np.float64)


def _build_norm_matched_foreign_controls(
    tokens_a: np.ndarray,
    x_norm_a: np.ndarray,
    y_s: np.ndarray,
    mu_s: np.ndarray,
    y_donor: np.ndarray,
    aim_params_s: dict[str, Any],
    foreign_params: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build two norm-matched foreign controls strictly on Stage A:
      1) foreign_wrong_trigger: donor's trigger/activity (read along un-orthogonalized `v_d_read`),
         writing along recipient S's output direction `v_s`
      2) foreign_wrong_direction: recipient S's trigger/activity (read along `v_s`),
         writing along an orthogonalized donor output direction `v_d_write`

    Never overwrites donor's read axis when orthogonalizing the write direction.
    Flags `degraded_to_mean=True` explicitly if a trigger collapses to zero variance.
    Reports BOTH `stage_a_target_rms` (centered `y_s`) and `stage_a_f_s_rms` (centered `f_S`).
    """
    mu_d = np.mean(y_donor, axis=0)
    v_s = _dominant_output_dir(y_s, mu_s)
    v_d_read = _dominant_output_dir(y_donor, mu_d)

    # Separate write direction from read axis so donor trigger projection is NEVER corrupted
    orthogonalized = False
    v_d_write = v_d_read.copy()
    if abs(float(np.dot(v_s, v_d_write))) > 0.7:
        orthogonalized = True
        v_d_write = v_d_write - float(np.dot(v_s, v_d_write)) * v_s
        n_vd = float(np.linalg.norm(v_d_write))
        if n_vd > 1e-12:
            v_d_write = v_d_write / n_vd
        else:
            # Exact collinear case (e.g. v_d = v_s = e1): pick canonical orthogonal basis vector
            d = v_s.shape[0]
            best_vec = None
            for ax in range(d):
                e = np.zeros(d, dtype=np.float64)
                e[ax] = 1.0
                cand = e - float(np.dot(v_s, e)) * v_s
                nc = float(np.linalg.norm(cand))
                if nc > 1e-12:
                    best_vec = cand / nc
                    break
            v_d_write = best_vec if best_vec is not None else np.roll(v_s, 1)

    # Target RMS of centered output of S (y_s) AND centered f_S(x) for transparency
    y_s_c = y_s - mu_s[None, :]
    target_rms = float(np.sqrt(np.mean(np.sum(y_s_c ** 2, axis=1))))

    s_raw_a = apply_rule(aim_params_s, tokens_a, x_norm_a)
    s_raw_mu = np.mean(s_raw_a, axis=0)
    s_raw_c = s_raw_a - s_raw_mu[None, :]
    f_s_rms = float(np.sqrt(np.mean(np.sum(s_raw_c ** 2, axis=1))))

    # Measure Stage-A scalar trigger RMS using the UN-ORTHOGONALIZED read axes
    d_out_a = apply_rule(foreign_params, tokens_a, x_norm_a) - mu_d[None, :]
    s_out_a = s_raw_a - mu_s[None, :]
    trig_d = d_out_a @ v_d_read
    trig_s = s_out_a @ v_s
    rms_d = float(np.sqrt(np.mean(trig_d * trig_d)))
    rms_s = float(np.sqrt(np.mean(trig_s * trig_s)))
    rw_cos = float(np.dot(v_d_read, v_d_write))

    wrong_trigger = {
        "family": "foreign_composite",
        "trigger_rule": foreign_params,
        "trigger_mu": mu_d.astype(np.float64),
        "trigger_proj": v_d_read.astype(np.float64),
        "out_dir": v_s.astype(np.float64),
        "mu_base": mu_s.astype(np.float64),
        "match_scale": None,
        "scale_factor": (target_rms / rms_d) if rms_d > 1e-12 else 0.0,
        "degraded_to_mean": bool(rms_d <= 1e-12),
        "donor_read_write_orthogonalized": orthogonalized,
        "read_write_cos": rw_cos,
        "stage_a_target_rms": target_rms,
        "stage_a_f_s_rms": f_s_rms,
    }
    wrong_direction = {
        "family": "foreign_composite",
        "trigger_rule": aim_params_s,
        "trigger_mu": mu_s.astype(np.float64),
        "trigger_proj": v_s.astype(np.float64),
        "out_dir": v_d_write.astype(np.float64),
        "mu_base": mu_s.astype(np.float64),
        "match_scale": None,
        "scale_factor": (target_rms / rms_s) if rms_s > 1e-12 else 0.0,
        "degraded_to_mean": bool(rms_s <= 1e-12),
        "donor_read_write_orthogonalized": orthogonalized,
        "read_write_cos": rw_cos,
        "stage_a_target_rms": target_rms,
        "stage_a_f_s_rms": f_s_rms,
    }
    return wrong_trigger, wrong_direction


def collect_stage_a_activations(
    model: MiniTransformer,
    stage_a: TokenDataset,
    target_layer: int,
) -> dict[str, np.ndarray]:
    """Run clean forward passes on Stage A only and flatten across tokens."""
    if not (0 <= target_layer < model.config.n_layers):
        raise ValueError(f"Invalid target_layer {target_layer}")
    v_sz = _validate_model_vocab(model, err_cls=ValueError)
    _validate_token_matrix(
        stage_a.tokens, n_ids=len(stage_a.ids), vocab_size=v_sz, err_cls=ValueError, label="stage_a.tokens"
    )
    tok_list, x_list, h_list, pos_list = [], [], [], []
    for i in range(stage_a.tokens.shape[0]):
        seq = stage_a.tokens[i]
        res = forward_sequence(model, seq, target_layer=target_layer, capture_clean_cache=True)
        t_len = seq.shape[0] - 1
        tok_list.append(seq[:-1])
        x_list.append(res["x_norm"][target_layer][:-1])
        h_list.append(res["h"][target_layer][:-1])
        pos_list.append(np.arange(t_len, dtype=np.int64))
    return {
        "tokens": np.concatenate(tok_list, axis=0),
        "x_norm": np.concatenate(x_list, axis=0),
        "h": np.concatenate(h_list, axis=0),
        "positions": np.concatenate(pos_list, axis=0),
    }


def compute_neuron_stats(
    h_flat: np.ndarray,
    w_down: np.ndarray,
    fire_threshold: float = 0.05,
) -> dict[str, np.ndarray]:
    """Per-neuron Stage-A write energy and firing rate."""
    col_norms = np.linalg.norm(w_down, axis=0)  # (H,)
    write_mag = np.abs(h_flat) * col_norms[None, :]  # (N, H)
    mean_l2_write = np.mean(write_mag, axis=0)
    rms_l2_write = np.sqrt(np.mean(write_mag ** 2, axis=0))
    fire_rate = np.mean(np.abs(h_flat) > fire_threshold, axis=0)
    return {
        "col_norms": col_norms,
        "mean_l2_write": mean_l2_write,
        "rms_l2_write": rms_l2_write,
        "fire_rate": fire_rate,
    }


def compute_group_activity(
    h_flat: np.ndarray,
    w_down: np.ndarray,
    group: list[int] | tuple[int, ...],
    neuron_stats: dict[str, np.ndarray],
) -> dict[str, float]:
    """Group-level Stage-A L2 write energy and mean member firing rate."""
    idx = np.asarray(group, dtype=np.int64)
    y_g = h_flat[:, idx] @ w_down[:, idx].T
    group_l2_mean = float(np.mean(np.linalg.norm(y_g, axis=1)))
    group_l2_rms = float(np.sqrt(np.mean(np.sum(y_g ** 2, axis=1))))
    member_fire_mean = float(np.mean(neuron_stats["fire_rate"][idx]))
    member_l2_sum = float(np.sum(neuron_stats["mean_l2_write"][idx]))
    return {
        "group_l2_mean": group_l2_mean,
        "group_l2_rms": group_l2_rms,
        "member_fire_mean": member_fire_mean,
        "member_l2_sum": member_l2_sum,
    }


def _rank1_ratio(y_g: np.ndarray) -> float:
    if y_g.size == 0:
        return 0.0
    s = np.linalg.svd(y_g, compute_uv=False)
    total = float(np.sum(s * s))
    if total <= 1e-24:
        return 0.0
    return float((s[0] * s[0]) / total)


def discover_neuron_group(
    stage_a_acts: dict[str, np.ndarray],
    w_down: np.ndarray,
    *,
    group_size: int,
    discovery_mode: str = "coactivation",
    fire_threshold: float = 0.05,
    min_fire_rate: float = 0.01,
    excluded_neurons: set[int] | None = None,
    vocab_size: int | None = None,
) -> dict[str, Any]:
    """Stage-A-only deterministic discovery of a co-activating neuron group S of size k.

    Modes:
      - "coactivation": cosine similarity of non-negative |h_j| across Stage-A tokens.
      - "rank1_write": co-activation + rank-1 write energy ratio sigma_1^2 / sum(sigma^2).
      - "token_triggered": token-conditional activation variance ratio across Stage-A token IDs.
    """
    if discovery_mode not in VALID_DISCOVERY_MODES:
        raise ValueError(f"Invalid discovery_mode {discovery_mode!r}")
    h_flat = stage_a_acts["h"]
    tokens = stage_a_acts["tokens"]
    h_dim = h_flat.shape[1]
    if group_size < 1 or group_size > h_dim:
        raise ValueError(f"group_size {group_size} out of range [1, {h_dim}]")
    excluded = set() if excluded_neurons is None else set(excluded_neurons)

    stats = compute_neuron_stats(h_flat, w_down, fire_threshold=fire_threshold)
    eligible = [
        j for j in range(h_dim)
        if j not in excluded and stats["fire_rate"][j] >= min_fire_rate and stats["mean_l2_write"][j] > 1e-12
    ]
    if len(eligible) < group_size:
        raise ValueError(
            f"Only {len(eligible)} eligible active neurons available for group_size={group_size}"
        )

    # Non-negative activation magnitude vectors normalized per neuron
    h_abs = np.abs(h_flat[:, eligible])
    if discovery_mode == "token_triggered":
        # Token-conditional mean profile per neuron (captures lexical clusters!)
        uniq_tok = np.unique(tokens)
        tok_profiles = np.zeros((len(uniq_tok), len(eligible)), dtype=np.float64)
        tok_selectivity = np.zeros(len(eligible), dtype=np.float64)
        global_var = np.var(h_abs, axis=0)
        for ti, tok in enumerate(uniq_tok):
            mask = tokens == tok
            tok_profiles[ti] = np.mean(h_abs[mask], axis=0)
        # Between-token variance fraction (eta^2)
        between_var = np.zeros(len(eligible), dtype=np.float64)
        n_total = float(len(tokens))
        global_mean = np.mean(h_abs, axis=0)
        for ti, tok in enumerate(uniq_tok):
            cnt = float(np.sum(tokens == tok))
            between_var += (cnt / n_total) * (tok_profiles[ti] - global_mean) ** 2
        tok_selectivity = np.where(global_var > 1e-16, between_var / global_var, 0.0)
        # Profile similarity (cosine of centered token-mean profiles)
        prof_c = tok_profiles - np.mean(tok_profiles, axis=0, keepdims=True)
        norms = np.linalg.norm(prof_c, axis=0, keepdims=True)
        prof_n = np.where(norms > 1e-12, prof_c / np.maximum(norms, 1e-12), 0.0)
        sim = prof_n.T @ prof_n
        seed_scores = tok_selectivity
    else:
        norms = np.linalg.norm(h_abs, axis=0, keepdims=True)
        h_n = np.where(norms > 1e-12, h_abs / np.maximum(norms, 1e-12), 0.0)
        sim = h_n.T @ h_n
        seed_scores = stats["mean_l2_write"][eligible]

    # Deterministic greedy expansion from top seeds (bounded for speed)
    order = sorted(range(len(eligible)), key=lambda i: (-float(seed_scores[i]), eligible[i]))
    seed_limit = min(len(order), 32)
    best_score = -math.inf
    best_group: list[int] | None = None
    best_meta: dict[str, float] = {}

    for seed_pos in order[:seed_limit]:
        chosen = [seed_pos]
        chosen_set = {seed_pos}
        while len(chosen) < group_size:
            best_next = None
            best_gain = -math.inf
            for cand in range(len(eligible)):
                if cand in chosen_set:
                    continue
                avg_sim = float(np.mean([sim[cand, c] for c in chosen]))
                if avg_sim > best_gain + 1e-15 or (
                    abs(avg_sim - best_gain) <= 1e-15
                    and (best_next is None or eligible[cand] < eligible[best_next])
                ):
                    best_gain = avg_sim
                    best_next = cand
            assert best_next is not None
            chosen.append(best_next)
            chosen_set.add(best_next)

        neurons = sorted(eligible[p] for p in chosen)
        # Pairwise mean co-activation similarity inside group
        if group_size > 1:
            pairs = [
                float(sim[chosen[a], chosen[b]])
                for a in range(group_size)
                for b in range(a + 1, group_size)
            ]
            mean_coact = float(np.mean(pairs))
        else:
            mean_coact = 1.0

        y_g = h_flat[:, neurons] @ w_down[:, neurons].T
        r1 = _rank1_ratio(y_g)
        if discovery_mode == "rank1_write":
            score = 0.5 * mean_coact + 0.5 * r1
        elif discovery_mode == "token_triggered":
            mean_sel = float(np.mean([tok_selectivity[p] for p in chosen]))
            score = 0.5 * mean_coact + 0.5 * mean_sel
        else:
            score = mean_coact + 1e-6 * r1

        if score > best_score + 1e-15 or (
            abs(score - best_score) <= 1e-15 and (best_group is None or neurons < best_group)
        ):
            best_score = score
            best_group = neurons
            best_meta = {
                "score": float(score),
                "mean_coact": mean_coact,
                "rank1_ratio": r1,
            }

    assert best_group is not None
    activity = compute_group_activity(h_flat, w_down, best_group, stats)
    return {
        "neurons": best_group,
        "discovery_mode": discovery_mode,
        "discovery_metrics": best_meta,
        "activity": activity,
    }


# ---------------------------------------------------------------------------
# Matched-size & matched-activity random neuron-group sampler
# ---------------------------------------------------------------------------

def sample_matched_random_groups(
    stage_a_acts: dict[str, np.ndarray],
    w_down: np.ndarray,
    target_group: list[int],
    *,
    num_controls: int = 4,
    l2_rel_tol: float = 0.30,
    fire_rel_tol: float = 0.30,
    fire_threshold: float = 0.05,
    excluded_neurons: set[int] | None = None,
    seed: int = 0,
    max_attempts_per_control: int = 2000,
) -> dict[str, Any]:
    """Sample M disjoint random groups R_1..R_M with |R_m|=|S| and matched Stage-A activity.

    Explicitly returns status="insufficient_matched_controls" if fewer than M
    pairwise-disjoint matching groups can be found within tolerance.
    """
    if num_controls < 1:
        raise ValueError("num_controls must be >= 1")
    if l2_rel_tol <= 0 or fire_rel_tol <= 0:
        raise ValueError("l2_rel_tol and fire_rel_tol must be positive")
    h_flat = stage_a_acts["h"]
    h_dim = h_flat.shape[1]
    k = len(target_group)
    if k < 1:
        raise ValueError("target_group must be non-empty")

    stats = compute_neuron_stats(h_flat, w_down, fire_threshold=fire_threshold)
    target_act = compute_group_activity(h_flat, w_down, target_group, stats)
    t_l2 = target_act["group_l2_mean"]
    t_fire = target_act["member_fire_mean"]

    blocked = set(target_group)
    if excluded_neurons:
        blocked |= set(excluded_neurons)
    pool = [j for j in range(h_dim) if j not in blocked]

    if len(pool) < num_controls * k:
        return {
            "status": "insufficient_matched_controls",
            "reason": "insufficient_disjoint_neurons",
            "requested_controls": int(num_controls),
            "found_controls": 0,
            "target_activity": target_act,
            "l2_rel_tol": float(l2_rel_tol),
            "fire_rel_tol": float(fire_rel_tol),
            "groups": [],
        }

    # Activity-stratified order helpers so matching doesn't starve on moderate pools
    rng = np.random.default_rng(seed)
    used = set(blocked)
    matched: list[dict[str, Any]] = []
    eps = 1e-12

    for slot in range(num_controls):
        remaining = [j for j in range(h_dim) if j not in used]
        if len(remaining) < k:
            break
        found: dict[str, Any] | None = None
        for attempt in range(max_attempts_per_control):
            if attempt < max_attempts_per_control // 2:
                # Uniform random draw from remaining disjoint neurons
                cand = sorted(int(x) for x in rng.choice(remaining, size=k, replace=False))
            else:
                # Activity-weighted draw favoring neurons closer to target per-neuron fire rate
                rem_arr = np.asarray(remaining, dtype=np.int64)
                fire_diff = np.abs(stats["fire_rate"][rem_arr] - t_fire)
                weights = np.exp(-fire_diff / max(t_fire * fire_rel_tol, 0.05))
                weights /= np.sum(weights)
                cand = sorted(int(x) for x in rng.choice(rem_arr, size=k, replace=False, p=weights))

            act = compute_group_activity(h_flat, w_down, cand, stats)
            l2_rel_err = abs(act["group_l2_mean"] - t_l2) / max(t_l2, eps)
            fire_rel_err = abs(act["member_fire_mean"] - t_fire) / max(t_fire, eps)
            if l2_rel_err <= l2_rel_tol and fire_rel_err <= fire_rel_tol:
                found = {
                    "slot": slot,
                    "neurons": cand,
                    "activity": act,
                    "l2_rel_err": float(l2_rel_err),
                    "fire_rel_err": float(fire_rel_err),
                    "attempts": attempt + 1,
                }
                break

        if found is None:
            return {
                "status": "insufficient_matched_controls",
                "reason": f"no_activity_match_within_tolerance_at_slot_{slot}",
                "requested_controls": int(num_controls),
                "found_controls": len(matched),
                "target_activity": target_act,
                "l2_rel_tol": float(l2_rel_tol),
                "fire_rel_tol": float(fire_rel_tol),
                "groups": matched,
            }
        used.update(found["neurons"])
        matched.append(found)

    if len(matched) < num_controls:
        return {
            "status": "insufficient_matched_controls",
            "reason": "exhausted_disjoint_pool",
            "requested_controls": int(num_controls),
            "found_controls": len(matched),
            "target_activity": target_act,
            "l2_rel_tol": float(l2_rel_tol),
            "fire_rel_tol": float(fire_rel_tol),
            "groups": matched,
        }

    return {
        "status": "matched",
        "reason": None,
        "requested_controls": int(num_controls),
        "found_controls": len(matched),
        "target_activity": target_act,
        "l2_rel_tol": float(l2_rel_tol),
        "fire_rel_tol": float(fire_rel_tol),
        "groups": matched,
    }


# ---------------------------------------------------------------------------
# Thresholds & Stage-A fit / cryptographic SHA-256 lock
# ---------------------------------------------------------------------------

@dataclass
class FalsificationThresholds:
    """Decision thresholds frozen inside Stage-A SHA-256 lock before Stage B opens.

    Note: `min_recovery_vs_mean_*` defaults to `0.30` on the bare dataclass;
    `PROTOCOL_THRESHOLDS_80` (used as the default in `build_stage_a_lock`) sets
    both to `0.80` to match the stricter protocol rule.
    """
    min_recovery_vs_zero_nll: float = 0.50
    min_recovery_vs_mean_nll: float = 0.30
    min_recovery_vs_zero_kl: float = 0.50
    min_recovery_vs_mean_kl: float = 0.30
    min_mean_deficit_nll: float = 1e-4
    min_mean_deficit_kl: float = 1e-4
    min_random_recovery_margin: float = 0.10
    scale_explosion_threshold: float = 1.50
    replay_tol: float = 1e-9
    require_controls_matched: bool = True
    max_causal_prefix_overlap: float = 0.0
    max_unseen_to_seen_mse_ratio: float | None = None
    min_valid_random_controls: int | None = None


PROTOCOL_THRESHOLDS_80 = FalsificationThresholds(
    min_recovery_vs_mean_nll=0.80,
    min_recovery_vs_mean_kl=0.80,
)


def assert_sop_thresholds(
    th: FalsificationThresholds,
    *,
    expected_num_controls: int | None = None,
) -> None:
    """Enforce ALL SOP protocol invariants (never allows weakening secondary gates)."""
    _thresholds_to_dict(th)
    if th.min_recovery_vs_mean_kl < 0.80 or th.min_recovery_vs_mean_nll < 0.80:
        raise ValueError(
            "SOP protocol requires min_recovery_vs_mean_kl >= 0.80 and min_recovery_vs_mean_nll >= 0.80"
        )
    if th.min_recovery_vs_zero_kl < 0.50 or th.min_recovery_vs_zero_nll < 0.50:
        raise ValueError(
            "SOP protocol requires min_recovery_vs_zero_kl >= 0.50 and min_recovery_vs_zero_nll >= 0.50"
        )
    if not th.require_controls_matched:
        raise ValueError("SOP protocol requires require_controls_matched=True")
    if th.min_valid_random_controls is not None:
        if (
            expected_num_controls is None
            or type(expected_num_controls) is not int
            or expected_num_controls < 1
            or th.min_valid_random_controls < expected_num_controls
        ):
            raise ValueError(
                "SOP protocol requires the full matched random-control pool "
                "(min_valid_random_controls must be None or >= expected_num_controls)"
            )
    if th.min_random_recovery_margin < 0.10:
        raise ValueError("SOP protocol requires min_random_recovery_margin >= 0.10")
    if th.min_mean_deficit_kl < 1e-4 or th.min_mean_deficit_nll < 1e-4:
        raise ValueError("SOP protocol requires min_mean_deficit_kl >= 1e-4 and min_mean_deficit_nll >= 1e-4")
    if th.replay_tol <= 0.0 or th.replay_tol > 1e-7:
        raise ValueError("SOP protocol requires 0 < replay_tol <= 1e-7")
    if th.scale_explosion_threshold > 2.0:
        raise ValueError("SOP protocol requires scale_explosion_threshold <= 2.0")
    if th.max_causal_prefix_overlap > 0.05:
        raise ValueError("SOP protocol requires max_causal_prefix_overlap <= 0.05")


def _validate_strict_neuron_indices(
    indices: Any,
    *,
    expected_k: int | None,
    d_ff: int | None,
    err_cls: type[Exception],
    name: str,
    require_python_int: bool = False,
) -> list[int]:
    """Validate neuron index sequence strictly within [0, d_ff) before set/disjointness checks."""
    if isinstance(indices, np.ndarray):
        if indices.ndim != 1:
            raise err_cls(f"Invalid {name}: must be a 1D sequence of neuron indices")
        raw_items = indices.tolist()
    elif isinstance(indices, (list, tuple)):
        raw_items = list(indices)
    else:
        raise err_cls(f"Invalid {name}: must be a list, tuple, or 1D array of neuron indices")
    if len(raw_items) == 0 or (expected_k is not None and len(raw_items) != expected_k):
        raise err_cls(f"Invalid {name}: unexpected group size {len(raw_items)}")
    out: list[int] = []
    for j in raw_items:
        if require_python_int:
            if type(j) is not int:
                raise err_cls(f"Invalid {name}: neuron index {j!r} must be an int")
            ji = j
        else:
            if isinstance(j, bool) or not isinstance(j, (int, np.integer)):
                raise err_cls(f"Invalid {name}: neuron index {j!r} must be an integer")
            ji = int(j)
        if ji < 0 or (d_ff is not None and ji >= d_ff):
            raise err_cls(f"Invalid {name}: neuron index {ji} out of range [0, {d_ff})")
        out.append(ji)
    if len(set(out)) != len(out):
        raise err_cls(f"Invalid {name}: duplicate neuron indices")
    return out

_THRESHOLD_FLOAT_KEYS = (
    "min_recovery_vs_zero_nll",
    "min_recovery_vs_mean_nll",
    "min_recovery_vs_zero_kl",
    "min_recovery_vs_mean_kl",
    "min_mean_deficit_nll",
    "min_mean_deficit_kl",
    "min_random_recovery_margin",
    "scale_explosion_threshold",
    "replay_tol",
    "max_causal_prefix_overlap",
)
_THRESHOLD_KEYS = set(_THRESHOLD_FLOAT_KEYS) | {
    "require_controls_matched",
    "max_unseen_to_seen_mse_ratio",
    "min_valid_random_controls",
}


def _thresholds_to_dict(th: FalsificationThresholds) -> dict[str, Any]:
    if not isinstance(th, FalsificationThresholds):
        raise ValueError("thresholds must be a FalsificationThresholds instance")
    out: dict[str, Any] = {}
    for k in _THRESHOLD_FLOAT_KEYS:
        v = getattr(th, k)
        if type(v) not in (int, float) or not math.isfinite(float(v)) or float(v) < 0.0:
            raise ValueError(f"Invalid threshold {k}={v!r}: must be a finite non-negative number")
        out[k] = float(v)
    if out["max_causal_prefix_overlap"] > 1.0:
        raise ValueError("max_causal_prefix_overlap must lie in [0, 1]")
    if type(th.require_controls_matched) is not bool:
        raise ValueError("require_controls_matched must be a bool")
    out["require_controls_matched"] = th.require_controls_matched
    if th.max_unseen_to_seen_mse_ratio is not None:
        v = th.max_unseen_to_seen_mse_ratio
        if type(v) not in (int, float) or not math.isfinite(float(v)) or float(v) <= 0.0:
            raise ValueError("max_unseen_to_seen_mse_ratio must be None or a positive finite float")
        out["max_unseen_to_seen_mse_ratio"] = float(v)
    else:
        out["max_unseen_to_seen_mse_ratio"] = None
    if th.min_valid_random_controls is not None:
        mv = th.min_valid_random_controls
        if type(mv) is not int or mv < 1:
            raise ValueError("min_valid_random_controls must be None or a positive int")
        out["min_valid_random_controls"] = int(mv)
    else:
        out["min_valid_random_controls"] = None
    return out


def _thresholds_from_dict(data: Any) -> FalsificationThresholds:
    if type(data) is not dict or set(data.keys()) != _THRESHOLD_KEYS:
        raise StageALockError("Invalid locked thresholds schema")
    kwargs: dict[str, Any] = {}
    for k in _THRESHOLD_FLOAT_KEYS:
        v = data[k]
        if type(v) not in (int, float) or not math.isfinite(float(v)) or float(v) < 0.0:
            raise StageALockError(f"Invalid locked threshold {k}={v!r}")
        kwargs[k] = float(v)
    if kwargs["max_causal_prefix_overlap"] > 1.0:
        raise StageALockError("Invalid locked max_causal_prefix_overlap")
    if type(data["require_controls_matched"]) is not bool:
        raise StageALockError("Invalid locked require_controls_matched flag")
    kwargs["require_controls_matched"] = data["require_controls_matched"]
    ur = data["max_unseen_to_seen_mse_ratio"]
    if ur is not None and (type(ur) not in (int, float) or not math.isfinite(float(ur)) or float(ur) <= 0.0):
        raise StageALockError("Invalid locked max_unseen_to_seen_mse_ratio")
    kwargs["max_unseen_to_seen_mse_ratio"] = float(ur) if ur is not None else None
    mv = data["min_valid_random_controls"]
    if mv is not None and (type(mv) is not int or mv < 1):
        raise StageALockError("Invalid locked min_valid_random_controls")
    kwargs["min_valid_random_controls"] = int(mv) if mv is not None else None
    return FalsificationThresholds(**kwargs)


def _validate_rule_params(
    params: Any,
    *,
    vocab_size: int | None,
    d_model: int | None,
    err_cls: type[Exception],
    label: str,
    _depth: int = 0,
) -> None:
    """Recursively validate replacement rule parameters (shared by builder and lock verifier)."""
    if _depth > 4:
        raise err_cls(f"{label}: excessive nesting depth in rule parameters")
    if type(params) is not dict or type(params.get("family")) is not str:
        raise err_cls(f"{label}: rule parameters must be a dict with string 'family'")
    fam = params["family"]

    def _is_finite_scalar(val: Any) -> bool:
        return (
            not isinstance(val, bool)
            and isinstance(val, (int, float, np.integer, np.floating))
            and math.isfinite(float(val))
        )

    def _check_vec(key: str, expected_d: int | None) -> int:
        if key not in params:
            raise err_cls(f"{label}: missing vector field {key!r}")
        arr = np.asarray(params[key], dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] < 1 or not bool(np.all(np.isfinite(arr))):
            raise err_cls(f"{label}.{key}: must be a non-empty finite 1D float array")
        if expected_d is not None and int(arr.shape[0]) != expected_d:
            raise err_cls(f"{label}.{key}: length {arr.shape[0]} != expected d_model={expected_d}")
        return int(arr.shape[0])

    if fam == "token_lookup":
        for req in ("vocab_size", "table_tokens", "table_vecs", "default_vec"):
            if req not in params:
                raise err_cls(f"{label}: missing required field {req!r} for token_lookup")
        p_vocab = params["vocab_size"]
        if isinstance(p_vocab, bool) or not isinstance(p_vocab, (int, np.integer)) or int(p_vocab) < 2:
            raise err_cls(f"{label}.vocab_size: must be an integer >= 2")
        p_vocab_i = int(p_vocab)
        if vocab_size is not None and p_vocab_i != vocab_size:
            raise err_cls(f"{label}.vocab_size ({p_vocab_i}) != model vocab_size ({vocab_size})")
        eff_vocab = vocab_size if vocab_size is not None else p_vocab_i
        tt = _validate_token_vector(
            params["table_tokens"],
            min_len=0,
            vocab_size=eff_vocab,
            err_cls=err_cls,
            label=f"{label}.table_tokens",
        )
        if len(set(tt.tolist())) != int(tt.shape[0]):
            raise err_cls(f"{label}.table_tokens contains duplicate token IDs")
        d_eff = _check_vec("default_vec", d_model)
        tv = np.asarray(params["table_vecs"], dtype=np.float64)
        if tv.ndim != 2 or tv.shape != (int(tt.shape[0]), d_eff) or not bool(np.all(np.isfinite(tv))):
            raise err_cls(
                f"{label}.table_vecs: expected finite 2D array of shape ({tt.shape[0]}, {d_eff}), got {tv.shape}"
            )
    elif fam == "threshold_rank1":
        if "tau" not in params or not _is_finite_scalar(params["tau"]):
            raise err_cls(f"{label}.tau: must be a finite scalar")
        d_eff = d_model
        for vk in ("u", "mu_lo", "mu_hi", "x_hi_mean", "w_hi", "v_hi"):
            d_eff = _check_vec(vk, d_eff)
    elif fam == "constant_mean":
        _check_vec("mu", d_model)
    elif fam == "gate_only_threshold":
        if "tau" not in params or not _is_finite_scalar(params["tau"]):
            raise err_cls(f"{label}.tau: must be a finite scalar")
        d_eff = d_model
        for vk in ("u", "mu_lo", "mu_hi"):
            d_eff = _check_vec(vk, d_eff)
    elif fam == "foreign_composite":
        for req in ("trigger_rule", "trigger_mu", "trigger_proj", "out_dir", "mu_base", "match_scale", "scale_factor"):
            if req not in params:
                raise err_cls(f"{label}: missing required field {req!r} for foreign_composite")
        _validate_rule_params(
            params["trigger_rule"],
            vocab_size=vocab_size,
            d_model=d_model,
            err_cls=err_cls,
            label=f"{label}.trigger_rule",
            _depth=_depth + 1,
        )
        d_eff = d_model
        for vk in ("trigger_mu", "trigger_proj", "out_dir", "mu_base"):
            d_eff = _check_vec(vk, d_eff)
        if not _is_finite_scalar(params["scale_factor"]):
            raise err_cls(f"{label}.scale_factor: must be a finite scalar")
        if params["match_scale"] is not None and not _is_finite_scalar(params["match_scale"]):
            raise err_cls(f"{label}.match_scale: must be None or a finite scalar")
    else:
        raise err_cls(f"{label}: unknown rule family {fam!r}")


def build_stage_a_lock(
    model: MiniTransformer,
    stage_a: TokenDataset,
    stage_b_ids: list[str],
    *,
    target_layer: int = 0,
    group_size: int = 4,
    family: str = "threshold_rank1",
    discovery_mode: str = "coactivation",
    num_controls: int = 4,
    l2_rel_tol: float = 0.30,
    fire_rel_tol: float = 0.30,
    fire_threshold: float = 0.05,
    min_fire_rate: float = 0.01,
    max_lookup_entries: int = 8,
    separate_pos0_calib: bool = True,
    primary_metric: str = "both",
    thresholds: FalsificationThresholds | None = None,
    forced_group_s: list[int] | None = None,
    forced_donor_s: list[int] | None = None,
    aim_params_override: dict[str, Any] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Run Stage-A-only discovery, control matching, and frozen rule fitting, then SHA-256 lock.

    Stage B tokens are NEVER passed to this function — only their IDs, solely
    to enforce disjointness and lock the exact held-out set before Stage B opens.
    Thresholds are frozen inside the lock (defaulting to PROTOCOL_THRESHOLDS_80).
    """
    if family not in VALID_FAMILIES:
        raise ValueError(f"Invalid family {family!r}; expected {VALID_FAMILIES}")
    if discovery_mode not in VALID_DISCOVERY_MODES:
        raise ValueError(f"Invalid discovery_mode {discovery_mode!r}; expected {VALID_DISCOVERY_MODES}")
    if primary_metric not in VALID_PRIMARY_METRICS:
        raise ValueError(f"Invalid primary_metric {primary_metric!r}; expected {VALID_PRIMARY_METRICS}")
    v_sz = _validate_model_vocab(model, err_cls=ValueError)
    _validate_token_matrix(
        stage_a.tokens, n_ids=len(stage_a.ids), vocab_size=v_sz, err_cls=ValueError, label="stage_a.tokens"
    )
    verify_disjoint_splits(stage_a.ids, stage_b_ids)
    stage_a_row_hashes = stage_a.row_sha256s()
    if len(set(stage_a_row_hashes)) != len(stage_a_row_hashes):
        raise StageALockError("Duplicate token sequence row within Stage A")
    stage_a_ctx_hashes = stage_a.context_sha256s()
    if len(set(stage_a_ctx_hashes)) != len(stage_a_ctx_hashes):
        raise StageALockError("Duplicate evaluation context (seq[:-1]) within Stage A")
    th_dict = _thresholds_to_dict(thresholds if thresholds is not None else PROTOCOL_THRESHOLDS_80)
    if not (0 <= target_layer < model.config.n_layers):
        raise ValueError(f"target_layer {target_layer} out of range")

    lw = model.layers[target_layer]
    acts = collect_stage_a_activations(model, stage_a, target_layer)
    h_flat = acts["h"]
    tokens_a = acts["tokens"]
    x_norm_a = acts["x_norm"]
    stats = compute_neuron_stats(h_flat, lw.w_down, fire_threshold=fire_threshold)

    # 1) Target group S (Stage-A discovery or explicit test override)
    if forced_group_s is not None:
        group_s = sorted(
            _validate_strict_neuron_indices(
                forced_group_s,
                expected_k=None,
                d_ff=model.config.d_ff,
                err_cls=ValueError,
                name="forced_group_s",
            )
        )
        s_discovery = {
            "neurons": group_s,
            "discovery_mode": "forced",
            "discovery_metrics": {"score": None, "mean_coact": None, "rank1_ratio": _rank1_ratio(h_flat[:, group_s] @ lw.w_down[:, group_s].T)},
            "activity": compute_group_activity(h_flat, lw.w_down, group_s, stats),
        }
    else:
        s_discovery = discover_neuron_group(
            acts,
            lw.w_down,
            group_size=group_size,
            discovery_mode=discovery_mode,
            fire_threshold=fire_threshold,
            min_fire_rate=min_fire_rate,
            vocab_size=model.config.vocab_size,
        )
        group_s = s_discovery["neurons"]

    k = len(group_s)

    # 2) Disjoint donor group S' for foreign_fn(S)
    if forced_donor_s is not None:
        donor_s = sorted(
            _validate_strict_neuron_indices(
                forced_donor_s,
                expected_k=k,
                d_ff=model.config.d_ff,
                err_cls=ValueError,
                name="forced_donor_s",
            )
        )
        if set(donor_s) & set(group_s):
            raise ValueError("forced_donor_s must be disjoint from S and have size |S|")
        donor_discovery = {
            "neurons": donor_s,
            "discovery_mode": "forced",
            "activity": compute_group_activity(h_flat, lw.w_down, donor_s, stats),
        }
    else:
        donor_discovery = discover_neuron_group(
            acts,
            lw.w_down,
            group_size=k,
            discovery_mode=discovery_mode,
            fire_threshold=fire_threshold,
            min_fire_rate=min_fire_rate,
            excluded_neurons=set(group_s),
            vocab_size=model.config.vocab_size,
        )
        donor_s = donor_discovery["neurons"]

    # 3) Matched-size & matched-activity random neuron groups R_1..R_M
    controls = sample_matched_random_groups(
        acts,
        lw.w_down,
        group_s,
        num_controls=num_controls,
        l2_rel_tol=l2_rel_tol,
        fire_rel_tol=fire_rel_tol,
        fire_threshold=fire_threshold,
        excluded_neurons=set(donor_s),
        seed=seed,
    )

    # 4) Stage-A frozen fits for S, donor S', norm-matched foreign controls, and each R_m
    positions_a = acts["positions"]
    pos0_mask = positions_a == 0
    rest_mask = ~pos0_mask

    def _split_calib_mean(y_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu_pool = fit_calib_mean(y_arr)
        if separate_pos0_calib and np.any(pos0_mask) and np.any(rest_mask):
            return mu_pool, fit_calib_mean(y_arr[pos0_mask]), fit_calib_mean(y_arr[rest_mask])
        return mu_pool, mu_pool.copy(), mu_pool.copy()

    y_s = h_flat[:, group_s] @ lw.w_down[:, group_s].T
    calib_mean_s, calib_mean_s_pos0, calib_mean_s_rest = _split_calib_mean(y_s)
    if aim_params_override is not None:
        # Caller-supplied Stage-A rule (e.g. scale-only impostor in Canary 3a or gate-only in Canary 4)
        aim_params_s = dict(aim_params_override)
        _validate_rule_params(
            aim_params_s,
            vocab_size=v_sz,
            d_model=model.config.d_model,
            err_cls=ValueError,
            label="aim_params_override",
        )
    else:
        aim_params_s = fit_rule(
            family,
            tokens_a,
            x_norm_a,
            y_s,
            vocab_size=model.config.vocab_size,
            max_lookup_entries=max_lookup_entries,
        )

    y_donor = h_flat[:, donor_s] @ lw.w_down[:, donor_s].T
    foreign_params = fit_rule(
        family,
        tokens_a,
        x_norm_a,
        y_donor,
        vocab_size=model.config.vocab_size,
        max_lookup_entries=max_lookup_entries,
    )
    foreign_wrong_trigger, foreign_wrong_direction = _build_norm_matched_foreign_controls(
        tokens_a, x_norm_a, y_s, calib_mean_s, y_donor, aim_params_s, foreign_params
    )

    random_fits: list[dict[str, Any]] = []
    for entry in controls["groups"]:
        r_neurons = entry["neurons"]
        y_r = h_flat[:, r_neurons] @ lw.w_down[:, r_neurons].T
        mu_r_pool, mu_r_pos0, mu_r_rest = _split_calib_mean(y_r)
        random_fits.append({
            "slot": entry["slot"],
            "neurons": r_neurons,
            "calib_mean": mu_r_pool,
            "calib_mean_pos0": mu_r_pos0,
            "calib_mean_rest": mu_r_rest,
            # Re-run FULL f fitting procedure on R_m at identical description budget
            "aim_params": fit_rule(
                family,
                tokens_a,
                x_norm_a,
                y_r,
                vocab_size=model.config.vocab_size,
                max_lookup_entries=max_lookup_entries,
            ),
        })

    frozen_params = {
        "calib_mean_s": calib_mean_s,
        "calib_mean_s_pos0": calib_mean_s_pos0,
        "calib_mean_s_rest": calib_mean_s_rest,
        "aim_params_s": aim_params_s,
        "foreign_params": foreign_params,
        "foreign_wrong_trigger": foreign_wrong_trigger,
        "foreign_wrong_direction": foreign_wrong_direction,
        "random_fits": random_fits,
    }

    lock: dict[str, Any] = {
        "format": LOCK_FORMAT,
        "stage_a_ids": sorted(stage_a.ids),
        "stage_b_ids": sorted(stage_b_ids),
        "stage_a_row_sha256": sorted(stage_a_row_hashes),
        "stage_a_context_sha256": sorted(stage_a_ctx_hashes),
        "stage_a_prefix_sha256": stage_a.prefix_sha256s(min_prefix_len=5),
        "stage_a_unique_token_ids": sorted(int(t) for t in np.unique(tokens_a)),
        "model_sha256": model.weights_sha256(),
        "stage_a_data_sha256": stage_a.sha256(),
        "target_layer": int(target_layer),
        "group_size": int(k),
        "family": family,
        "discovery_mode": discovery_mode,
        "primary_metric": primary_metric,
        "thresholds": th_dict,
        "separate_pos0_calib": bool(separate_pos0_calib),
        "random_fit_same_budget": bool(aim_params_override is None),
        "aim_params_source": "override" if aim_params_override is not None else "stage_a_fit",
        "forced_group_s_used": bool(forced_group_s is not None),
        "forced_donor_s_used": bool(forced_donor_s is not None),
        "fire_threshold": float(fire_threshold),
        "seed": int(seed),
        "group_s": group_s,
        "donor_s": donor_s,
        "s_discovery": s_discovery,
        "donor_discovery": donor_discovery,
        "matched_controls": controls,
        "frozen_params": frozen_params,
        "params_sha256": canonical_sha256(frozen_params),
    }
    lock["plan_sha256"] = canonical_sha256(lock)
    return lock


_LOCK_KEYS = {
    "format",
    "stage_a_ids",
    "stage_b_ids",
    "stage_a_row_sha256",
    "stage_a_context_sha256",
    "stage_a_prefix_sha256",
    "stage_a_unique_token_ids",
    "model_sha256",
    "stage_a_data_sha256",
    "target_layer",
    "group_size",
    "family",
    "discovery_mode",
    "primary_metric",
    "thresholds",
    "separate_pos0_calib",
    "random_fit_same_budget",
    "aim_params_source",
    "forced_group_s_used",
    "forced_donor_s_used",
    "fire_threshold",
    "seed",
    "group_s",
    "donor_s",
    "s_discovery",
    "donor_discovery",
    "matched_controls",
    "frozen_params",
    "params_sha256",
    "plan_sha256",
}


def verify_stage_a_lock(
    lock: dict[str, Any],
    *,
    model: MiniTransformer | None = None,
    stage_a: TokenDataset | None = None,
    stage_b: TokenDataset | None = None,
) -> None:
    """Verify cryptographic integrity, disjointness, and exact Stage-B binding."""
    if type(lock) is not dict or set(lock.keys()) != _LOCK_KEYS:
        raise StageALockError("Invalid Stage-A lock schema")
    if lock["format"] != LOCK_FORMAT:
        raise StageALockError(f"Unsupported lock format: {lock['format']!r}")
    verify_disjoint_splits(lock["stage_a_ids"], lock["stage_b_ids"])
    if lock["stage_a_ids"] != sorted(lock["stage_a_ids"]) or lock["stage_b_ids"] != sorted(lock["stage_b_ids"]):
        raise StageALockError("Lock sequence IDs must be sorted")

    # Validate locked enum fields, flags, hashes, and thresholds schema & values
    th_locked = _thresholds_from_dict(lock["thresholds"])
    if lock["family"] not in VALID_FAMILIES:
        raise StageALockError(f"Invalid family in lock: {lock['family']!r}")
    if lock["discovery_mode"] not in VALID_DISCOVERY_MODES:
        raise StageALockError(f"Invalid discovery_mode in lock: {lock['discovery_mode']!r}")
    if lock["primary_metric"] not in VALID_PRIMARY_METRICS:
        raise StageALockError(f"Invalid primary_metric in lock: {lock['primary_metric']!r}")
    if lock["aim_params_source"] not in ("stage_a_fit", "override"):
        raise StageALockError("Invalid aim_params_source in lock")
    if (
        type(lock["forced_group_s_used"]) is not bool
        or type(lock["forced_donor_s_used"]) is not bool
        or type(lock["separate_pos0_calib"]) is not bool
        or type(lock["random_fit_same_budget"]) is not bool
    ):
        raise StageALockError("Invalid boolean metadata flags in lock")
    if type(lock["seed"]) is not int:
        raise StageALockError("Invalid seed in lock")
    ft = lock["fire_threshold"]
    if type(ft) not in (int, float) or not math.isfinite(float(ft)) or float(ft) < 0.0:
        raise StageALockError("Invalid fire_threshold in lock")
    if not _is_hex_sha256(lock["model_sha256"]) or not _is_hex_sha256(lock["stage_a_data_sha256"]):
        raise StageALockError("Invalid model_sha256 or stage_a_data_sha256 in lock")

    v_bound = _validate_model_vocab(model, err_cls=StageALockError) if model is not None else None

    # Validate canonical Stage-A per-row content hashes
    row_hashes_a = lock["stage_a_row_sha256"]
    if (
        type(row_hashes_a) is not list
        or len(row_hashes_a) != len(lock["stage_a_ids"])
        or not all(_is_hex_sha256(h) for h in row_hashes_a)
        or row_hashes_a != sorted(row_hashes_a)
        or len(set(row_hashes_a)) != len(row_hashes_a)
    ):
        raise StageALockError("Invalid or duplicate stage_a_row_sha256 in lock")

    ctx_hashes_a = lock["stage_a_context_sha256"]
    if (
        type(ctx_hashes_a) is not list
        or len(ctx_hashes_a) != len(lock["stage_a_ids"])
        or not all(_is_hex_sha256(h) for h in ctx_hashes_a)
        or ctx_hashes_a != sorted(ctx_hashes_a)
        or len(set(ctx_hashes_a)) != len(ctx_hashes_a)
    ):
        raise StageALockError("Invalid or duplicate stage_a_context_sha256 in lock")

    prefix_hashes_a = lock["stage_a_prefix_sha256"]
    if (
        type(prefix_hashes_a) is not list
        or not all(_is_hex_sha256(h) for h in prefix_hashes_a)
        or prefix_hashes_a != sorted(prefix_hashes_a)
        or len(set(prefix_hashes_a)) != len(prefix_hashes_a)
    ):
        raise StageALockError("Invalid stage_a_prefix_sha256 in lock")

    tok_ids_a = lock["stage_a_unique_token_ids"]
    if (
        type(tok_ids_a) is not list
        or not all(type(t) is int and t >= 0 and (v_bound is None or t < v_bound) for t in tok_ids_a)
        or tok_ids_a != sorted(tok_ids_a)
        or len(set(tok_ids_a)) != len(tok_ids_a)
    ):
        raise StageALockError("Invalid stage_a_unique_token_ids in lock")

    # Verify params and full plan SHA-256 digests
    if type(lock["frozen_params"]) is not dict:
        raise StageALockError("Invalid frozen_params schema in lock")
    if lock["params_sha256"] != canonical_sha256(lock["frozen_params"]):
        raise StageALockError("params_sha256 mismatch: Stage-A frozen parameters were tampered with")
    body = {k: v for k, v in lock.items() if k != "plan_sha256"}
    if lock["plan_sha256"] != canonical_sha256(body):
        raise StageALockError("plan_sha256 mismatch: Stage-A lock was tampered with")

    # Validate all locked rule parameters (including nested foreign_composite.trigger_rule)
    fp_lock = lock["frozen_params"]
    req_fp_keys = {
        "calib_mean_s",
        "calib_mean_s_pos0",
        "calib_mean_s_rest",
        "aim_params_s",
        "foreign_params",
        "foreign_wrong_trigger",
        "foreign_wrong_direction",
        "random_fits",
    }
    if not req_fp_keys <= set(fp_lock.keys()):
        raise StageALockError("Invalid frozen_params keys in lock")
    d_bound = model.config.d_model if model is not None else None
    for cm_key in ("calib_mean_s", "calib_mean_s_pos0", "calib_mean_s_rest"):
        cm_arr = np.asarray(fp_lock[cm_key], dtype=np.float64)
        if cm_arr.ndim != 1 or cm_arr.shape[0] < 1 or not bool(np.all(np.isfinite(cm_arr))):
            raise StageALockError(f"Invalid {cm_key} vector in lock")
        if d_bound is not None and int(cm_arr.shape[0]) != d_bound:
            raise StageALockError(f"{cm_key} dimension mismatch in lock")
    for fp_key in ("aim_params_s", "foreign_params", "foreign_wrong_trigger", "foreign_wrong_direction"):
        _validate_rule_params(
            fp_lock[fp_key],
            vocab_size=v_bound,
            d_model=d_bound,
            err_cls=StageALockError,
            label=fp_key,
        )
    if lock["aim_params_source"] == "stage_a_fit" and fp_lock["aim_params_s"]["family"] != lock["family"]:
        raise StageALockError("aim_params_s.family does not match lock['family']")
    if fp_lock["foreign_params"]["family"] != lock["family"]:
        raise StageALockError("foreign_params.family does not match lock['family']")
    if fp_lock["foreign_wrong_trigger"]["family"] != "foreign_composite":
        raise StageALockError("foreign_wrong_trigger must have family 'foreign_composite'")
    if fp_lock["foreign_wrong_direction"]["family"] != "foreign_composite":
        raise StageALockError("foreign_wrong_direction must have family 'foreign_composite'")

    # Verify strict index bounds [0, d_ff) and disjointness between S, donor S', and all R_m
    k = lock["group_size"]
    if type(k) is not int or k < 1:
        raise StageALockError("Invalid group_size in lock")
    target_layer = lock["target_layer"]
    if type(target_layer) is not int or target_layer < 0 or (model is not None and target_layer >= model.config.n_layers):
        raise StageALockError("Invalid target_layer in lock")
    d_ff_bound = model.config.d_ff if model is not None else None
    group_s = _validate_strict_neuron_indices(
        lock["group_s"],
        expected_k=k,
        d_ff=d_ff_bound,
        err_cls=StageALockError,
        name="group_s",
        require_python_int=True,
    )
    donor_s = _validate_strict_neuron_indices(
        lock["donor_s"],
        expected_k=k,
        d_ff=d_ff_bound,
        err_cls=StageALockError,
        name="donor_s",
        require_python_int=True,
    )
    if set(group_s) & set(donor_s):
        raise StageALockError("group_s and donor_s must be disjoint")
    seen_neurons = set(group_s) | set(donor_s)
    controls = lock["matched_controls"]
    if (
        type(controls) is not dict
        or controls.get("status") not in ("matched", "insufficient_matched_controls")
        or type(controls.get("groups")) is not list
    ):
        raise StageALockError("Invalid matched_controls schema in lock")
    if controls.get("status") == "matched":
        req_c = controls.get("requested_controls")
        if type(req_c) is not int or req_c < 1 or len(controls["groups"]) != req_c:
            raise StageALockError("Matched controls count does not match requested_controls")
    for g in controls["groups"]:
        rn = _validate_strict_neuron_indices(
            g["neurons"],
            expected_k=k,
            d_ff=d_ff_bound,
            err_cls=StageALockError,
            name="matched_controls.neurons",
            require_python_int=True,
        )
        if seen_neurons & set(rn):
            raise StageALockError("Matched random control overlaps S, donor S', or another control")
        if g["l2_rel_err"] > controls["l2_rel_tol"] + 1e-12:
            raise StageALockError("Matched random control violates l2_rel_tol")
        if g["fire_rel_err"] > controls["fire_rel_tol"] + 1e-12:
            raise StageALockError("Matched random control violates fire_rel_tol")
        seen_neurons.update(rn)

    random_fits = lock["frozen_params"].get("random_fits", [])
    if type(random_fits) is not list or len(random_fits) != len(controls["groups"]):
        raise StageALockError("random_fits count does not match matched_controls groups count")
    for rf, grp in zip(random_fits, controls["groups"]):
        if type(rf) is not dict or rf.get("slot") != grp["slot"] or rf.get("neurons") != grp["neurons"]:
            raise StageALockError("random_fits slot/neurons do not match matched_controls")
        for cm_key in ("calib_mean", "calib_mean_pos0", "calib_mean_rest"):
            if cm_key not in rf:
                raise StageALockError(f"random_fits missing {cm_key}")
            cm_arr = np.asarray(rf[cm_key], dtype=np.float64)
            if cm_arr.ndim != 1 or cm_arr.shape[0] < 1 or not bool(np.all(np.isfinite(cm_arr))):
                raise StageALockError(f"Invalid random_fits.{cm_key}")
            if d_bound is not None and int(cm_arr.shape[0]) != d_bound:
                raise StageALockError(f"random_fits.{cm_key} dimension mismatch")
        _validate_rule_params(
            rf.get("aim_params"),
            vocab_size=v_bound,
            d_model=d_bound,
            err_cls=StageALockError,
            label=f"random_fits[{rf['slot']}].aim_params",
        )
        if rf["aim_params"]["family"] != lock["family"]:
            raise StageALockError("random_fits.aim_params.family does not match lock['family']")

    if model is not None and lock["model_sha256"] != model.weights_sha256():
        raise StageALockError("model_sha256 mismatch: model weights changed after Stage-A lock")
    if stage_a is not None:
        _validate_token_matrix(
            stage_a.tokens, n_ids=len(stage_a.ids), vocab_size=v_bound, err_cls=StageALockError, label="stage_a.tokens"
        )
        if sorted(stage_a.ids) != lock["stage_a_ids"]:
            raise StageALockError("Stage-A dataset IDs do not match lock")
        if lock["stage_a_data_sha256"] != stage_a.sha256():
            raise StageALockError("stage_a_data_sha256 mismatch")
        if sorted(stage_a.row_sha256s()) != row_hashes_a:
            raise StageALockError("stage_a_row_sha256 mismatch")
        if sorted(stage_a.context_sha256s()) != ctx_hashes_a:
            raise StageALockError("stage_a_context_sha256 mismatch")
        if stage_a.prefix_sha256s(min_prefix_len=5) != prefix_hashes_a:
            raise StageALockError("stage_a_prefix_sha256 mismatch")
        expected_tok_ids_a = sorted(int(t) for t in np.unique(stage_a.tokens[:, :-1]))
        if expected_tok_ids_a != tok_ids_a:
            raise StageALockError("stage_a_unique_token_ids mismatch")
    if stage_b is not None:
        _validate_token_matrix(
            stage_b.tokens, n_ids=len(stage_b.ids), vocab_size=v_bound, err_cls=StageALockError, label="stage_b.tokens"
        )
        if sorted(stage_b.ids) != lock["stage_b_ids"]:
            raise StageALockError(
                "Stage-B dataset IDs do not match locked stage_b_ids (cannot swap held-out set)"
            )
        if set(stage_b.ids) & set(lock["stage_a_ids"]):
            raise StageALockError("Stage-B overlaps locked Stage-A IDs")
        b_row_hashes = stage_b.row_sha256s()
        if len(set(b_row_hashes)) != len(b_row_hashes):
            raise StageALockError("Duplicate token sequence row within Stage B")
        content_overlap = set(b_row_hashes) & set(row_hashes_a)
        if content_overlap:
            raise StageALockError(
                f"Stage-A / Stage-B token-content leakage detected: {len(content_overlap)} duplicate row(s)"
            )
        b_ctx_hashes = stage_b.context_sha256s()
        if len(set(b_ctx_hashes)) != len(b_ctx_hashes):
            raise StageALockError("Duplicate evaluation context (seq[:-1]) within Stage B")
        ctx_overlap = set(b_ctx_hashes) & set(ctx_hashes_a)
        if ctx_overlap:
            raise StageALockError(
                f"Stage-A / Stage-B context leakage detected: {len(ctx_overlap)} duplicate seq[:-1] context(s)"
            )
        prefix_set_a = set(prefix_hashes_a)
        n_b_rows = stage_b.tokens.shape[0]
        leaked_prefix_rows = sum(
            1
            for i in range(n_b_rows)
            if set(causal_prefix_sha256s(stage_b.tokens[i], min_prefix_len=5)) & prefix_set_a
        )
        prefix_overlap_frac = leaked_prefix_rows / max(1, n_b_rows)
        if prefix_overlap_frac > th_locked.max_causal_prefix_overlap + 1e-12:
            raise StageALockError(
                f"Stage-A / Stage-B causal prefix leakage detected: {leaked_prefix_rows}/{n_b_rows} "
                f"Stage-B sequences share a >=5-token causal prefix with Stage A "
                f"(allowed <= {th_locked.max_causal_prefix_overlap:.3f})"
            )


# ---------------------------------------------------------------------------
# Stage-B evaluation, RMSNorm scale ratios, and P/R decomposition
# ---------------------------------------------------------------------------


def _safe_recovery(baseline_loss: float, aim_loss: float, floor: float = 1e-12) -> float | None:
    if not math.isfinite(baseline_loss) or baseline_loss <= floor:
        return None
    return float((baseline_loss - aim_loss) / baseline_loss)


def _eval_intervention(
    model: MiniTransformer,
    stage_b: TokenDataset,
    clean_cache: list[dict[str, Any]],
    *,
    target_layer: int,
    group_s: list[int],
    replacement_fn: Any,
    downstream_norm_key: str,
    final_norm_key: str = "final_norm",
    fixed_scale: bool = False,
) -> dict[str, Any]:
    """Evaluate one intervention over all Stage-B sequences."""
    nll_toks, kl_toks = [], []
    nll_seqs, kl_seqs = [], []
    inv_rms_ratios_down, rms_ratios_down = [], []
    inv_rms_ratios_final = []

    for i in range(stage_b.tokens.shape[0]):
        seq = stage_b.tokens[i]
        targets = seq[1:]
        cc = clean_cache[i]
        res = forward_sequence(
            model,
            seq,
            target_layer=target_layer,
            group_s=group_s,
            replacement_fn=replacement_fn,
            fixed_inv_rms=cc["inv_rms"] if fixed_scale else None,
        )
        m_nll, m_kl, t_nll, t_kl = sequence_nll_and_kl(
            cc["logits"][:-1], res["logits"][:-1], targets
        )
        nll_seqs.append(m_nll)
        kl_seqs.append(m_kl)
        nll_toks.append(t_nll)
        kl_toks.append(t_kl)

        ir_down_c = cc["inv_rms"][downstream_norm_key][:-1, 0]
        ir_down_t = res["inv_rms"][downstream_norm_key][:-1, 0]
        ratio_ir = ir_down_t / np.maximum(ir_down_c, 1e-30)
        inv_rms_ratios_down.append(ratio_ir)
        rms_ratios_down.append(1.0 / np.maximum(ratio_ir, 1e-30))

        ir_fin_c = cc["inv_rms"][final_norm_key][:-1, 0]
        ir_fin_t = res["inv_rms"][final_norm_key][:-1, 0]
        inv_rms_ratios_final.append(ir_fin_t / np.maximum(ir_fin_c, 1e-30))

    nll_all = np.concatenate(nll_toks, axis=0)
    kl_all = np.concatenate(kl_toks, axis=0)
    ir_down_all = np.concatenate(inv_rms_ratios_down, axis=0)
    rms_down_all = np.concatenate(rms_ratios_down, axis=0)
    ir_fin_all = np.concatenate(inv_rms_ratios_final, axis=0)

    clean_nll_all = np.concatenate([cc["nll_tok"] for cc in clean_cache], axis=0)
    clean_nll_seqs = np.asarray([cc["nll_seq"] for cc in clean_cache], dtype=np.float64)

    mean_nll = float(np.mean(nll_all))
    mean_nll_clean = float(np.mean(clean_nll_all))
    abs_delta_nll_tok = float(np.mean(np.abs(nll_all - clean_nll_all)))
    return {
        "nll": mean_nll,
        "delta_nll": mean_nll - mean_nll_clean,
        "abs_delta_nll_tok": abs_delta_nll_tok,
        "kl": float(np.mean(kl_all)),
        "per_seq_nll": np.asarray(nll_seqs, dtype=np.float64),
        "per_seq_delta_nll": np.asarray(nll_seqs, dtype=np.float64) - clean_nll_seqs,
        "per_seq_kl": np.asarray(kl_seqs, dtype=np.float64),
        "rmsnorm": {
            "downstream_norm_key": downstream_norm_key,
            "downstream_inv_rms_ratio_mean": float(np.mean(ir_down_all)),
            "downstream_inv_rms_ratio_max": float(np.max(ir_down_all)),
            "downstream_inv_rms_ratio_min": float(np.min(ir_down_all)),
            "downstream_rms_ratio_mean": float(np.mean(rms_down_all)),
            "downstream_rms_ratio_min": float(np.min(rms_down_all)),
            "downstream_rms_ratio_max": float(np.max(rms_down_all)),
            "final_inv_rms_ratio_mean": float(np.mean(ir_fin_all)),
            "final_inv_rms_ratio_max": float(np.max(ir_fin_all)),
        },
    }


def _compute_pr_decomposition(
    model: MiniTransformer,
    stage_b: TokenDataset,
    clean_cache: list[dict[str, Any]],
    *,
    target_layer: int,
    group_s: list[int],
    replacement_fn: Any,
    replay_tol: float,
) -> dict[str, Any]:
    """Frozen-scale P vs active-reaction R decomposition (netdbg/conditional.py algebra).

    Uses higher-is-better score s = -NLL (and mirrors for -KL).
    Downstream candidate D is the next layer's MLP sublayer when target_layer < n_layers - 1.
    """
    has_downstream = target_layer + 1 < model.config.n_layers
    d_layer = target_layer + 1 if has_downstream else None

    rows = []
    max_alg_err = 0.0
    max_replay_err = 0.0
    closure_ok = True

    for i in range(stage_b.tokens.shape[0]):
        seq = stage_b.tokens[i]
        targets = seq[1:]
        cc = clean_cache[i]
        logits00 = cc["logits"][:-1]
        log_p00 = log_softmax(logits00)
        idx = np.arange(targets.shape[0])
        f00 = float(np.mean(log_p00[idx, targets]))  # -NLL (higher is better)

        def _score_from_logits(logits: np.ndarray) -> float:
            lq = log_softmax(logits[:-1])
            return float(np.mean(lq[idx, targets]))

        # Self-replay check: reinsert clean Y_S and clean RMSNorm scales
        rep00_res = forward_sequence(
            model,
            seq,
            target_layer=target_layer,
            group_s=group_s,
            replacement_fn=lambda _t, _x, y_s: y_s,
        )
        replay00 = _score_from_logits(rep00_res["logits"])
        fixed00_res = forward_sequence(
            model,
            seq,
            target_layer=target_layer,
            group_s=group_s,
            replacement_fn=lambda _t, _x, y_s: y_s,
            fixed_inv_rms=cc["inv_rms"],
        )
        fixed00 = _score_from_logits(fixed00_res["logits"])
        max_replay_err = max(max_replay_err, abs(replay00 - f00), abs(fixed00 - f00))

        # f10: S replaced, active downstream RMSNorm + active downstream D
        res10 = forward_sequence(
            model,
            seq,
            target_layer=target_layer,
            group_s=group_s,
            replacement_fn=replacement_fn,
        )
        f10 = _score_from_logits(res10["logits"])

        # fixed10: S replaced, frozen clean downstream RMSNorm, active downstream D
        res_fix10 = forward_sequence(
            model,
            seq,
            target_layer=target_layer,
            group_s=group_s,
            replacement_fn=replacement_fn,
            fixed_inv_rms=cc["inv_rms"],
        )
        fixed10 = _score_from_logits(res_fix10["logits"])

        if has_downstream and d_layer is not None:
            w_d_clean = cc["mlp_outputs"][d_layer]
            zero_d = np.zeros_like(w_d_clean)
            f01 = _score_from_logits(
                forward_sequence(
                    model, seq, downstream_layer=d_layer, downstream_override=zero_d
                )["logits"]
            )
            f11 = _score_from_logits(
                forward_sequence(
                    model, seq,
                    target_layer=target_layer, group_s=group_s, replacement_fn=replacement_fn,
                    downstream_layer=d_layer, downstream_override=zero_d,
                )["logits"]
            )
            freeze = _score_from_logits(
                forward_sequence(
                    model, seq,
                    target_layer=target_layer, group_s=group_s, replacement_fn=replacement_fn,
                    downstream_layer=d_layer, downstream_override=w_d_clean,
                )["logits"]
            )
            fixed_freeze = _score_from_logits(
                forward_sequence(
                    model, seq,
                    target_layer=target_layer, group_s=group_s, replacement_fn=replacement_fn,
                    fixed_inv_rms=cc["inv_rms"],
                    downstream_layer=d_layer, downstream_override=w_d_clean,
                )["logits"]
            )
            p_val = f00 - freeze            # frozen_loss (P)
            r_val = f10 - freeze            # active reaction (R)
            r_fixed = fixed10 - fixed_freeze  # fixed-scale reaction (R_fixed)
            coax = math.fsum((f10, -f11, -f00, f01))
            frozen_coax = math.fsum((freeze, -f11, -f00, f01))
            alg_err = abs(math.fsum((coax, -r_val, -frozen_coax)))
            scale = max(abs(coax), abs(r_val), abs(frozen_coax))
            if alg_err > 8.0 * math.ulp(scale):
                closure_ok = False
            max_alg_err = max(max_alg_err, alg_err)
        else:
            p_val = f00 - fixed10
            r_val = fixed10 - f10
            r_fixed = 0.0
            coax = 0.0
            frozen_coax = 0.0

        scale_shift_loss = fixed10 - f10  # active_loss - fixed_loss (positive => RMSNorm shift hurts)
        rows.append((p_val, r_val, r_fixed, coax, frozen_coax, f00 - f10, f00 - fixed10, scale_shift_loss))

    arr = np.asarray(rows, dtype=np.float64)
    mean_p, mean_r, mean_r_fix, mean_coax, mean_fcoax, mean_loss_act, mean_loss_fix, mean_scale_shift = (
        float(x) for x in np.mean(arr, axis=0)
    )
    fixed_ratio = (mean_r_fix / mean_r) if abs(mean_r) > 1e-12 else None
    scale_only_share = (1.0 - fixed_ratio) if fixed_ratio is not None else None
    return {
        "has_downstream_layer": has_downstream,
        "downstream_layer": d_layer,
        "P_frozen_loss": mean_p,
        "R_reaction": mean_r,
        "R_fixed_reaction": mean_r_fix,
        "coax": mean_coax,
        "frozen_coax": mean_fcoax,
        "fixed_ratio": fixed_ratio,
        "scale_only_share": scale_only_share,
        "loss_active": mean_loss_act,
        "loss_fixed_scale": mean_loss_fix,
        "scale_shift_loss": mean_scale_shift,
        "max_algebra_residual": float(max_alg_err),
        "closure_ok": bool(closure_ok),
        "max_replay_error": float(max_replay_err),
        "replay_ok": bool(max_replay_err <= replay_tol),
    }


def _compute_split_check(
    model: MiniTransformer,
    stage_b: TokenDataset,
    clean_cache: list[dict[str, Any]],
    *,
    target_layer: int,
    group_s: list[int],
    aim_fn: Any,
) -> dict[str, Any]:
    """3-way summation-order split check: original vs split-only vs aim_fn(S).

    - original: monolithic `h @ W_down.T`
    - split_only: `h[:, S^c] @ W_down[:, S^c].T + h[:, S] @ W_down[:, S].T`
    - aim_fn: `h[:, S^c] @ W_down[:, S^c].T + aim_fn(x)`
    """
    orig_vs_split_kl_seq, aim_vs_split_kl_seq, aim_vs_orig_kl_seq = [], [], []
    orig_vs_split_nll_diff = []
    max_logit_abs_diff = 0.0

    for i in range(stage_b.tokens.shape[0]):
        seq = stage_b.tokens[i]
        targets = seq[1:]
        cc = clean_cache[i]
        orig_logits = cc["logits"][:-1]

        # Monolithic forward (group_s=None uses h @ W_down.T directly)
        res_orig = forward_sequence(model, seq, target_layer=None)
        mono_logits = res_orig["logits"][:-1]

        # Split-only forward (group_s set, replacement_fn=None computes mlp_sc + mlp_s)
        res_split = forward_sequence(
            model, seq, target_layer=target_layer, group_s=group_s, replacement_fn=None
        )
        split_logits = res_split["logits"][:-1]

        # aim_fn forward
        res_aim = forward_sequence(
            model, seq, target_layer=target_layer, group_s=group_s, replacement_fn=aim_fn
        )
        aim_logits = res_aim["logits"][:-1]

        max_logit_abs_diff = max(max_logit_abs_diff, float(np.max(np.abs(mono_logits - split_logits))))
        nll_o, _, _, _ = sequence_nll_and_kl(mono_logits, mono_logits, targets)
        nll_s, kl_os, _, _ = sequence_nll_and_kl(mono_logits, split_logits, targets)
        _, kl_as, _, _ = sequence_nll_and_kl(split_logits, aim_logits, targets)
        _, kl_ao, _, _ = sequence_nll_and_kl(mono_logits, aim_logits, targets)

        orig_vs_split_kl_seq.append(kl_os)
        aim_vs_split_kl_seq.append(kl_as)
        aim_vs_orig_kl_seq.append(kl_ao)
        orig_vs_split_nll_diff.append(nll_s - nll_o)

    return {
        "max_logit_abs_diff_orig_vs_split": float(max_logit_abs_diff),
        "orig_vs_split_mean_nll_diff": float(np.mean(orig_vs_split_nll_diff)),
        "orig_vs_split_max_abs_nll_diff": float(np.max(np.abs(orig_vs_split_nll_diff))),
        "orig_vs_split_mean_kl": float(np.mean(orig_vs_split_kl_seq)),
        "aim_vs_split_mean_kl": float(np.mean(aim_vs_split_kl_seq)),
        "aim_vs_orig_mean_kl": float(np.mean(aim_vs_orig_kl_seq)),
        "per_seq_kl_orig_vs_split": [float(x) for x in orig_vs_split_kl_seq],
        "per_seq_kl_aim_vs_split": [float(x) for x in aim_vs_split_kl_seq],
        "per_seq_kl_aim_vs_orig": [float(x) for x in aim_vs_orig_kl_seq],
    }


def _compute_token_context_audit(
    model: MiniTransformer,
    stage_b: TokenDataset,
    clean_cache: list[dict[str, Any]],
    *,
    target_layer: int,
    group_s: list[int],
    aim_fn: Any,
    stage_a_token_ids: list[int],
    table_tokens: list[int] | None = None,
) -> dict[str, Any]:
    """Stratify Stage-B writes by token ID and preceding context (L0.MLP caveat).

    Explicitly separates:
      - `in_table` vs `out_of_table` (top-k token_lookup table membership)
      - `seen_in_stage_a` vs `unseen_in_stage_a` (full Stage-A token vocabulary)
    """
    v_sz = _validate_model_vocab(model, err_cls=ValueError)
    _validate_token_matrix(
        stage_b.tokens, n_ids=len(stage_b.ids), vocab_size=v_sz, err_cls=ValueError, label="stage_b.tokens"
    )
    _validate_token_vector(
        stage_a_token_ids, min_len=0, vocab_size=v_sz, err_cls=ValueError, label="stage_a_token_ids"
    )
    if table_tokens is not None:
        _validate_token_vector(
            table_tokens, min_len=0, vocab_size=v_sz, err_cls=ValueError, label="table_tokens"
        )
    toks_all, ctx_sigs, y_true_all, y_pred_all = [], [], [], []
    for i in range(stage_b.tokens.shape[0]):
        seq = stage_b.tokens[i]
        cc = clean_cache[i]
        t_pos = seq[:-1]
        x_mn = cc["x_norm"][target_layer][:-1]
        y_s = cc["y_s"][target_layer][:-1]
        y_p = np.asarray(aim_fn(t_pos, x_mn, y_s), dtype=np.float64)
        for pos in range(t_pos.shape[0]):
            toks_all.append(int(t_pos[pos]))
            ctx_sigs.append(tuple(int(z) for z in seq[:pos]))
        y_true_all.append(y_s)
        y_pred_all.append(y_p)

    tok_arr = np.asarray(toks_all, dtype=np.int64)
    y_true = np.concatenate(y_true_all, axis=0)
    y_pred = np.concatenate(y_pred_all, axis=0)
    total_rms = float(np.sqrt(np.mean(np.sum((y_true - np.mean(y_true, axis=0)) ** 2, axis=1))))

    within_sq_diffs = []
    pair_spreads = []
    n_shared_ids = 0
    for tok in np.unique(tok_arr):
        idxs = np.where(tok_arr == tok)[0]
        if len(idxs) < 2:
            continue
        ys_tok = y_true[idxs]
        mu_tok = np.mean(ys_tok, axis=0)
        within_sq_diffs.append(np.sum((ys_tok - mu_tok) ** 2, axis=1))
        distinct_ctxs: dict[tuple[int, ...], list[int]] = {}
        for pos_i in idxs:
            distinct_ctxs.setdefault(ctx_sigs[int(pos_i)], []).append(int(pos_i))
        if len(distinct_ctxs) >= 2:
            n_shared_ids += 1
            ctx_means = [np.mean(y_true[p_list], axis=0) for p_list in distinct_ctxs.values()]
            limit = min(len(ctx_means), 16)
            for a in range(limit):
                for b in range(a + 1, limit):
                    pair_spreads.append(float(np.linalg.norm(ctx_means[a] - ctx_means[b])))

    if within_sq_diffs:
        within_rms = float(np.sqrt(np.mean(np.concatenate(within_sq_diffs, axis=0))))
    else:
        within_rms = 0.0
    ctx_ratio = within_rms / max(total_rms, 1e-12)
    err_sq = np.mean((y_true - y_pred) ** 2, axis=1)

    # 1) Full Stage-A seen vs unseen token IDs (true OOV generalization!)
    seen_a_set = set(int(t) for t in stage_a_token_ids)
    is_seen_a = np.asarray([int(t) in seen_a_set for t in tok_arr], dtype=bool)
    seen_a_mse = float(np.mean(err_sq[is_seen_a])) if np.any(is_seen_a) else None
    unseen_a_mse = float(np.mean(err_sq[~is_seen_a])) if np.any(~is_seen_a) else None
    n_seen_a = int(np.sum(is_seen_a))
    n_unseen_a = int(np.sum(~is_seen_a))

    def _subset_r2(mask_arr: np.ndarray) -> float | None:
        if not np.any(mask_arr):
            return None
        yt = y_true[mask_arr]
        yp = y_pred[mask_arr]
        var_t = float(np.mean((yt - np.mean(yt, axis=0, keepdims=True)) ** 2))
        if var_t <= 1e-12:
            return None
        return float(1.0 - float(np.mean((yt - yp) ** 2)) / var_t)

    seen_a_r2 = _subset_r2(is_seen_a)
    unseen_a_r2 = _subset_r2(~is_seen_a)

    # 2) Lookup table membership (in_table vs out_of_table — distinct from unseen_in_stage_a!)
    if table_tokens is not None:
        table_set = set(int(t) for t in table_tokens)
        is_in_table = np.asarray([int(t) in table_set for t in tok_arr], dtype=bool)
        in_table_mse = float(np.mean(err_sq[is_in_table])) if np.any(is_in_table) else None
        out_of_table_mse = float(np.mean(err_sq[~is_in_table])) if np.any(~is_in_table) else None
        n_in_table = int(np.sum(is_in_table))
        n_out_of_table = int(np.sum(~is_in_table))
        n_out_but_seen = int(np.sum((~is_in_table) & is_seen_a))
    else:
        in_table_mse = None
        out_of_table_mse = None
        n_in_table = None
        n_out_of_table = None
        n_out_but_seen = None

    return {
        "n_unique_stage_b_ids": int(len(np.unique(tok_arr))),
        "n_ids_with_changed_context": int(n_shared_ids),
        "within_id_write_rms": within_rms,
        "total_centered_write_rms": total_rms,
        "context_sensitivity_ratio": float(ctx_ratio),
        "mean_same_id_diff_ctx_l2_spread": float(np.mean(pair_spreads)) if pair_spreads else 0.0,
        "max_same_id_diff_ctx_l2_spread": float(np.max(pair_spreads)) if pair_spreads else 0.0,
        "n_stage_b_positions_seen_in_stage_a": n_seen_a,
        "n_stage_b_positions_unseen_in_stage_a": n_unseen_a,
        "seen_in_stage_a_mse": seen_a_mse,
        "unseen_in_stage_a_mse": unseen_a_mse,
        "seen_in_stage_a_r2": seen_a_r2,
        "unseen_in_stage_a_r2": unseen_a_r2,
        "n_stage_b_positions_in_table": n_in_table,
        "n_stage_b_positions_out_of_table": n_out_of_table,
        "n_stage_b_positions_out_of_table_but_seen_in_stage_a": n_out_but_seen,
        "in_table_mse": in_table_mse,
        "out_of_table_mse": out_of_table_mse,
        # Aliases pointing to TRUE Stage-A seen/unseen vocabulary (not table_tokens!)
        "n_stage_b_positions_seen_id": n_seen_a,
        "n_stage_b_positions_unseen_id": n_unseen_a,
        "seen_id_mse": seen_a_mse,
        "unseen_id_mse": unseen_a_mse,
    }


def _strip_arrays(eval_res: dict[str, Any]) -> dict[str, Any]:
    """Return JSON-friendly copy without large per-sequence NumPy arrays."""
    return {
        "nll": eval_res["nll"],
        "delta_nll": eval_res["delta_nll"],
        "abs_delta_nll_tok": eval_res["abs_delta_nll_tok"],
        "kl": eval_res["kl"],
        "rmsnorm": eval_res["rmsnorm"],
    }


def evaluate_stage_b(
    model: MiniTransformer,
    lock: dict[str, Any],
    stage_b: TokenDataset,
    *,
    thresholds: FalsificationThresholds | None = None,
) -> dict[str, Any]:
    """Open Stage B strictly AFTER verifying the SHA-256 Stage-A lock.

    Evaluates aim_fn(S) against ALL 4 ROADMAP controls:
      1. zero(S)
      2. calib_mean(S)
      3. foreign_fn(S) from disjoint donor group S'
      4. matched random groups R_1..R_M with paired true(R_m) / aim_fn(R_m) / zero(R_m) / calib_mean(R_m)
    using BOTH NLL and full-distribution KL divergence, plus downstream RMSNorm
    scale ratio and frozen-scale P vs active-reaction R decomposition.
    """
    verify_stage_a_lock(lock, model=model, stage_b=stage_b)
    th = _thresholds_from_dict(lock["thresholds"])
    if thresholds is not None:
        caller_th_dict = _thresholds_to_dict(thresholds)
        if canonical_sha256(caller_th_dict) != canonical_sha256(lock["thresholds"]):
            raise StageALockError(
                "thresholds mismatch: Stage-B thresholds differ from SHA-256 locked Stage-A thresholds"
            )

    controls_meta = lock["matched_controls"]
    if th.require_controls_matched and controls_meta["status"] != "matched":
        return {
            "format": REPORT_FORMAT,
            "verdict": "insufficient_matched_controls",
            "reason": controls_meta["reason"],
            "requested_controls": controls_meta["requested_controls"],
            "found_controls": controls_meta["found_controls"],
            "plan_sha256": lock["plan_sha256"],
            "stage_b_data_sha256": stage_b.sha256(),
            "failure_reasons": ["insufficient_matched_controls"],
        }

    target_layer = lock["target_layer"]
    group_s = lock["group_s"]
    donor_s = lock["donor_s"]
    fp = lock["frozen_params"]

    downstream_norm_key = (
        f"L{target_layer + 1}.attn_norm"
        if target_layer + 1 < model.config.n_layers
        else "final_norm"
    )

    # Precompute clean forward cache on Stage B (true(S) == true(R_m) == clean)
    clean_cache: list[dict[str, Any]] = []
    for i in range(stage_b.tokens.shape[0]):
        seq = stage_b.tokens[i]
        targets = seq[1:]
        cc = forward_sequence(
            model, seq, target_layer=target_layer, group_s=group_s, capture_clean_cache=True
        )
        m_nll, _, t_nll, _ = sequence_nll_and_kl(cc["logits"][:-1], cc["logits"][:-1], targets)
        cc["nll_seq"] = m_nll
        cc["nll_tok"] = t_nll
        clean_cache.append(cc)
    clean_nll = float(np.mean(np.concatenate([cc["nll_tok"] for cc in clean_cache], axis=0)))

    # Replacement functions for S (with optional separate position-0 calibration mean)
    mu_s_pos0 = fp["calib_mean_s_pos0"]
    mu_s_rest = fp["calib_mean_s_rest"]

    def _make_mean_fn(mu0: np.ndarray, mu_r: np.ndarray):
        def _fn(_t: np.ndarray, x: np.ndarray, _y: np.ndarray) -> np.ndarray:
            out = np.broadcast_to(mu_r, x.shape).copy().astype(np.float64)
            if x.shape[0] > 0:
                out[0] = mu0
            return out
        return _fn

    zero_fn = lambda _t, x, _y: np.zeros_like(x, dtype=np.float64)
    mean_fn = _make_mean_fn(mu_s_pos0, mu_s_rest)
    aim_fn = lambda t, x, _y: apply_rule(fp["aim_params_s"], t, x)
    foreign_fn = lambda t, x, _y: apply_rule(fp["foreign_params"], t, x)
    foreign_wt_fn = lambda t, x, _y: apply_rule(fp["foreign_wrong_trigger"], t, x)
    foreign_wd_fn = lambda t, x, _y: apply_rule(fp["foreign_wrong_direction"], t, x)

    # Evaluate S across all arms (raw donor + norm-matched wrong-trigger & wrong-direction)
    s_evals = {
        "zero": _eval_intervention(
            model, stage_b, clean_cache, target_layer=target_layer, group_s=group_s,
            replacement_fn=zero_fn, downstream_norm_key=downstream_norm_key,
        ),
        "calib_mean": _eval_intervention(
            model, stage_b, clean_cache, target_layer=target_layer, group_s=group_s,
            replacement_fn=mean_fn, downstream_norm_key=downstream_norm_key,
        ),
        "foreign_fn": _eval_intervention(
            model, stage_b, clean_cache, target_layer=target_layer, group_s=group_s,
            replacement_fn=foreign_fn, downstream_norm_key=downstream_norm_key,
        ),
        "foreign_wrong_trigger": _eval_intervention(
            model, stage_b, clean_cache, target_layer=target_layer, group_s=group_s,
            replacement_fn=foreign_wt_fn, downstream_norm_key=downstream_norm_key,
        ),
        "foreign_wrong_direction": _eval_intervention(
            model, stage_b, clean_cache, target_layer=target_layer, group_s=group_s,
            replacement_fn=foreign_wd_fn, downstream_norm_key=downstream_norm_key,
        ),
        "aim_fn": _eval_intervention(
            model, stage_b, clean_cache, target_layer=target_layer, group_s=group_s,
            replacement_fn=aim_fn, downstream_norm_key=downstream_norm_key,
        ),
    }

    # P vs R decomposition for core S arms
    pr_decomp = {
        name: _compute_pr_decomposition(
            model, stage_b, clean_cache, target_layer=target_layer, group_s=group_s,
            replacement_fn=fn, replay_tol=th.replay_tol,
        )
        for name, fn in (
            ("zero", zero_fn),
            ("calib_mean", mean_fn),
            ("foreign_fn", foreign_fn),
            ("foreign_wrong_trigger", foreign_wt_fn),
            ("foreign_wrong_direction", foreign_wd_fn),
            ("aim_fn", aim_fn),
        )
    }

    # Flag RMSNorm scale explosion on zero(S) (and record on every arm)
    scale_explosion_flags = {
        name: bool(ev["rmsnorm"]["downstream_inv_rms_ratio_max"] > th.scale_explosion_threshold)
        for name, ev in s_evals.items()
    }
    scale_explosion_detected = scale_explosion_flags["zero"]

    # 3-way summation-order split check (original vs split-only vs aim_fn)
    split_check = _compute_split_check(
        model, stage_b, clean_cache, target_layer=target_layer, group_s=group_s, aim_fn=aim_fn
    )

    # Token-ID & changed-preceding-context stratification (L0.MLP caveat)
    table_tokens = fp["aim_params_s"].get("table_tokens")
    token_context_audit = _compute_token_context_audit(
        model, stage_b, clean_cache,
        target_layer=target_layer, group_s=group_s, aim_fn=aim_fn,
        stage_a_token_ids=lock["stage_a_unique_token_ids"],
        table_tokens=table_tokens,
    )

    # Paired per-document KL(original || variant)
    paired_per_doc_kl = {
        "stage_b_ids": list(stage_b.ids),
        "split_only": split_check["per_seq_kl_orig_vs_split"],
        "zero": [float(x) for x in s_evals["zero"]["per_seq_kl"]],
        "calib_mean": [float(x) for x in s_evals["calib_mean"]["per_seq_kl"]],
        "foreign_fn": [float(x) for x in s_evals["foreign_fn"]["per_seq_kl"]],
        "foreign_wrong_trigger": [float(x) for x in s_evals["foreign_wrong_trigger"]["per_seq_kl"]],
        "foreign_wrong_direction": [float(x) for x in s_evals["foreign_wrong_direction"]["per_seq_kl"]],
        "aim_fn": [float(x) for x in s_evals["aim_fn"]["per_seq_kl"]],
    }

    # Recovery ratios for S (use non-negative per-token |nll - clean_nll| for NLL fidelity so
    # zero-sum/negative finite-sample NLL noise cannot produce >100% artificial recovery)
    rec_vs_zero_nll = _safe_recovery(s_evals["zero"]["abs_delta_nll_tok"], s_evals["aim_fn"]["abs_delta_nll_tok"])
    rec_vs_mean_nll = _safe_recovery(s_evals["calib_mean"]["abs_delta_nll_tok"], s_evals["aim_fn"]["abs_delta_nll_tok"])
    rec_vs_zero_kl = _safe_recovery(s_evals["zero"]["kl"], s_evals["aim_fn"]["kl"])
    rec_vs_mean_kl = _safe_recovery(s_evals["calib_mean"]["kl"], s_evals["aim_fn"]["kl"])
    # Also compute mean's apparent recovery vs zero (exposes scale-only trap!)
    mean_rec_vs_zero_kl = _safe_recovery(s_evals["zero"]["kl"], s_evals["calib_mean"]["kl"])
    mean_rec_vs_zero_nll = _safe_recovery(s_evals["zero"]["abs_delta_nll_tok"], s_evals["calib_mean"]["abs_delta_nll_tok"])

    # Per-sequence paired win rates of aim_fn(S)
    win_rates = {}
    for ctrl in ("zero", "calib_mean", "foreign_fn", "foreign_wrong_trigger", "foreign_wrong_direction"):
        win_rates[f"vs_{ctrl}_nll"] = float(np.mean(s_evals["aim_fn"]["per_seq_nll"] < s_evals[ctrl]["per_seq_nll"]))
        win_rates[f"vs_{ctrl}_kl"] = float(np.mean(s_evals["aim_fn"]["per_seq_kl"] < s_evals[ctrl]["per_seq_kl"]))

    # Control 4: Matched random groups R_1..R_M with paired true(R_m) / aim_fn(R_m) / zero(R_m) / calib_mean(R_m)
    random_results: list[dict[str, Any]] = []
    for rf in fp["random_fits"]:
        r_neurons = rf["neurons"]
        r_zero_fn = lambda _t, x, _y: np.zeros_like(x, dtype=np.float64)
        r_mean_fn = _make_mean_fn(rf["calib_mean_pos0"], rf["calib_mean_rest"])
        r_aim_fn = lambda t, x, _y, _p=rf["aim_params"]: apply_rule(_p, t, x)

        r_zero = _eval_intervention(
            model, stage_b, clean_cache, target_layer=target_layer, group_s=r_neurons,
            replacement_fn=r_zero_fn, downstream_norm_key=downstream_norm_key,
        )
        r_mean = _eval_intervention(
            model, stage_b, clean_cache, target_layer=target_layer, group_s=r_neurons,
            replacement_fn=r_mean_fn, downstream_norm_key=downstream_norm_key,
        )
        r_aim = _eval_intervention(
            model, stage_b, clean_cache, target_layer=target_layer, group_s=r_neurons,
            replacement_fn=r_aim_fn, downstream_norm_key=downstream_norm_key,
        )
        r_rec_z_nll = _safe_recovery(r_zero["abs_delta_nll_tok"], r_aim["abs_delta_nll_tok"])
        r_rec_m_nll = _safe_recovery(r_mean["abs_delta_nll_tok"], r_aim["abs_delta_nll_tok"])
        r_rec_z_kl = _safe_recovery(r_zero["kl"], r_aim["kl"])
        r_rec_m_kl = _safe_recovery(r_mean["kl"], r_aim["kl"])
        valid_kl = bool(r_mean["kl"] >= th.min_mean_deficit_kl and r_rec_m_kl is not None)
        valid_nll = bool(r_mean["abs_delta_nll_tok"] >= th.min_mean_deficit_nll and r_rec_m_nll is not None)
        random_results.append({
            "slot": rf["slot"],
            "neurons": r_neurons,
            "true_nll": clean_nll,
            "zero": _strip_arrays(r_zero),
            "calib_mean": _strip_arrays(r_mean),
            "aim_fn": _strip_arrays(r_aim),
            "recovery_vs_zero_nll": r_rec_z_nll,
            "recovery_vs_mean_nll": r_rec_m_nll,
            "recovery_vs_zero_kl": r_rec_z_kl,
            "recovery_vs_mean_kl": r_rec_m_kl,
            "valid_for_kl": valid_kl,
            "valid_for_nll": valid_nll,
            "degenerate_kl": not valid_kl,
            "degenerate_nll": not valid_nll,
        })

    # Aggregate ONLY valid matched random groups (never substitute 0.0 for degenerate R_m!)
    r_valid_mean_kl = [r["recovery_vs_mean_kl"] for r in random_results if r["valid_for_kl"]]
    r_valid_zero_kl = [
        r["recovery_vs_zero_kl"] for r in random_results
        if r["valid_for_kl"] and r["recovery_vs_zero_kl"] is not None
    ]
    r_valid_mean_nll = [r["recovery_vs_mean_nll"] for r in random_results if r["valid_for_nll"]]
    r_valid_zero_nll = [
        r["recovery_vs_zero_nll"] for r in random_results
        if r["valid_for_nll"] and r["recovery_vs_zero_nll"] is not None
    ]
    degenerate_slots_kl = [r["slot"] for r in random_results if r["degenerate_kl"]]
    degenerate_slots_nll = [r["slot"] for r in random_results if r["degenerate_nll"]]
    r_aim_kls = [r["aim_fn"]["kl"] for r in random_results]

    rand_summary = {
        "n_controls": len(random_results),
        "n_valid_controls_kl": len(r_valid_mean_kl),
        "n_valid_controls_nll": len(r_valid_mean_nll),
        "degenerate_slots_kl": degenerate_slots_kl,
        "degenerate_slots_nll": degenerate_slots_nll,
        "mean_aim_kl": float(np.mean(r_aim_kls)) if r_aim_kls else None,
        "mean_recovery_vs_mean_kl": float(np.mean(r_valid_mean_kl)) if r_valid_mean_kl else None,
        "max_recovery_vs_mean_kl": float(np.max(r_valid_mean_kl)) if r_valid_mean_kl else None,
        "mean_recovery_vs_zero_kl": float(np.mean(r_valid_zero_kl)) if r_valid_zero_kl else None,
        "max_recovery_vs_zero_kl": float(np.max(r_valid_zero_kl)) if r_valid_zero_kl else None,
        "mean_recovery_vs_mean_nll": float(np.mean(r_valid_mean_nll)) if r_valid_mean_nll else None,
        "max_recovery_vs_mean_nll": float(np.max(r_valid_mean_nll)) if r_valid_mean_nll else None,
        "mean_recovery_vs_zero_nll": float(np.mean(r_valid_zero_nll)) if r_valid_zero_nll else None,
        "max_recovery_vs_zero_nll": float(np.max(r_valid_zero_nll)) if r_valid_zero_nll else None,
    }

    # Gate checks (honoring pre-committed primary_metric in lock)
    primary = lock["primary_metric"]
    if primary not in VALID_PRIMARY_METRICS:
        raise StageALockError(f"Invalid primary_metric in lock: {primary!r}")
    use_nll = primary in ("both", "nll")
    use_kl = primary in ("both", "kl")
    if not (use_nll or use_kl):
        raise StageALockError(f"No active primary metric for primary_metric={primary!r}")

    replay_ok = all(d["replay_ok"] for d in pr_decomp.values())
    closure_ok = all(d["closure_ok"] for d in pr_decomp.values())

    def _beats(ctrl_name: str) -> bool:
        ok = True
        if use_nll:
            ok = ok and s_evals["aim_fn"]["abs_delta_nll_tok"] < s_evals[ctrl_name]["abs_delta_nll_tok"]
        if use_kl:
            ok = ok and s_evals["aim_fn"]["kl"] < s_evals[ctrl_name]["kl"]
        return ok

    beats_zero = _beats("zero")
    beats_mean = _beats("calib_mean")
    beats_foreign_raw = _beats("foreign_fn")
    beats_foreign_wt = _beats("foreign_wrong_trigger")
    beats_foreign_wd = _beats("foreign_wrong_direction")
    beats_foreign = beats_foreign_raw and beats_foreign_wt and beats_foreign_wd

    measurable_deficit = True
    if use_nll:
        measurable_deficit = measurable_deficit and s_evals["calib_mean"]["abs_delta_nll_tok"] >= th.min_mean_deficit_nll
    if use_kl:
        measurable_deficit = measurable_deficit and s_evals["calib_mean"]["kl"] >= th.min_mean_deficit_kl

    ok_rec_zero_nll = rec_vs_zero_nll is not None and rec_vs_zero_nll >= th.min_recovery_vs_zero_nll
    ok_rec_mean_nll = rec_vs_mean_nll is not None and rec_vs_mean_nll >= th.min_recovery_vs_mean_nll
    ok_rec_zero_kl = rec_vs_zero_kl is not None and rec_vs_zero_kl >= th.min_recovery_vs_zero_kl
    ok_rec_mean_kl = rec_vs_mean_kl is not None and rec_vs_mean_kl >= th.min_recovery_vs_mean_kl

    foreign_controls_non_degenerate = (
        not fp["foreign_wrong_trigger"].get("degraded_to_mean", False)
        and not fp["foreign_wrong_direction"].get("degraded_to_mean", False)
    )
    req_valid_controls = (
        th.min_valid_random_controls
        if th.min_valid_random_controls is not None
        else len(random_results)
    )
    has_valid_random_kl = len(r_valid_mean_kl) >= max(1, req_valid_controls)
    has_valid_random_nll = len(r_valid_mean_nll) >= max(1, req_valid_controls)
    has_valid_random = (has_valid_random_kl if use_kl else True) and (has_valid_random_nll if use_nll else True)

    unseen_data_available = True
    if th.max_unseen_to_seen_mse_ratio is None:
        unseen_generalization_ok = True
        unseen_gate_status = "disabled"
    else:
        n_unseen_pos = token_context_audit["n_stage_b_positions_unseen_in_stage_a"]
        n_seen_pos = token_context_audit["n_stage_b_positions_seen_in_stage_a"]
        seen_mse = token_context_audit["seen_in_stage_a_mse"]
        unseen_mse = token_context_audit["unseen_in_stage_a_mse"]
        if n_unseen_pos <= 0 or n_seen_pos <= 0 or seen_mse is None or unseen_mse is None:
            unseen_data_available = False
            unseen_generalization_ok = False
            unseen_gate_status = "missing_seen_or_unseen_data"
        elif (
            not math.isfinite(float(seen_mse))
            or not math.isfinite(float(unseen_mse))
            or float(seen_mse) < 0.0
            or float(unseen_mse) < 0.0
        ):
            unseen_generalization_ok = False
            unseen_gate_status = "invalid_mse"
        else:
            unseen_generalization_ok = float(unseen_mse) <= float(th.max_unseen_to_seen_mse_ratio) * float(seen_mse)
            unseen_gate_status = "passed" if unseen_generalization_ok else "failed_ratio_limit"
    token_context_audit["unseen_gate_status"] = unseen_gate_status

    beats_random_kl = (
        has_valid_random_kl
        and rec_vs_mean_kl is not None
        and rec_vs_mean_kl > rand_summary["mean_recovery_vs_mean_kl"] + th.min_random_recovery_margin
        and rec_vs_mean_kl > rand_summary["max_recovery_vs_mean_kl"]
    )
    beats_random_nll = (
        has_valid_random_nll
        and rec_vs_mean_nll is not None
        and rec_vs_mean_nll > rand_summary["mean_recovery_vs_mean_nll"] + th.min_random_recovery_margin
        and rec_vs_mean_nll > rand_summary["max_recovery_vs_mean_nll"]
    )
    beats_random = (beats_random_kl if use_kl else True) and (beats_random_nll if use_nll else True)

    failure_reasons: list[str] = []
    if not replay_ok:
        failure_reasons.append("replay_check_failed")
    if not closure_ok:
        failure_reasons.append("pr_closure_failed")
    if not measurable_deficit:
        failure_reasons.append("no_measurable_deficit_beyond_calib_mean")
    if not foreign_controls_non_degenerate:
        failure_reasons.append("degraded_foreign_control")
    if not has_valid_random:
        failure_reasons.append("insufficient_valid_random_controls")
    if not beats_zero:
        failure_reasons.append("did_not_beat_zero")
    if not beats_mean:
        failure_reasons.append("did_not_beat_calib_mean")
    if not beats_foreign_raw:
        failure_reasons.append("did_not_beat_foreign_fn")
    if not beats_foreign_wt:
        failure_reasons.append("did_not_beat_foreign_wrong_trigger")
    if not beats_foreign_wd:
        failure_reasons.append("did_not_beat_foreign_wrong_direction")
    if use_nll and not ok_rec_zero_nll:
        failure_reasons.append("low_recovery_vs_zero_nll")
    if use_nll and not ok_rec_mean_nll:
        failure_reasons.append("low_recovery_vs_mean_nll")
    if use_kl and not ok_rec_zero_kl:
        failure_reasons.append("low_recovery_vs_zero_kl")
    if use_kl and not ok_rec_mean_kl:
        failure_reasons.append("low_recovery_vs_mean_kl")
    if not beats_random:
        failure_reasons.append("did_not_beat_matched_random_groups")
    if not unseen_data_available:
        failure_reasons.append("missing_unseen_or_seen_data_for_ratio_gate")
    elif not unseen_generalization_ok:
        failure_reasons.append("poor_unseen_id_generalization")

    # Classify verdict — distinguish scale-only preservation, override provenance, and insufficient signal!
    ok_zero_primary = (ok_rec_zero_kl if use_kl else True) and (ok_rec_zero_nll if use_nll else True)
    failed_mean_primary = (not beats_mean) or (use_kl and not ok_rec_mean_kl) or (use_nll and not ok_rec_mean_nll)
    _signal_only_reasons = {
        "no_measurable_deficit_beyond_calib_mean",
        "insufficient_valid_random_controls",
        "missing_unseen_or_seen_data_for_ratio_gate",
    }
    if not replay_ok or not closure_ok:
        verdict = "INVALID_REPLAY"
    elif not failure_reasons:
        verdict = "PASS_OVERRIDE" if lock["aim_params_source"] == "override" else "PASS"
    elif scale_explosion_detected and ok_zero_primary and failed_mean_primary:
        verdict = "REJECTED_SCALE_ONLY"
    elif (not measurable_deficit or not has_valid_random) or (
        not unseen_data_available and set(failure_reasons) <= _signal_only_reasons
    ):
        verdict = "insufficient_signal"
    else:
        verdict = "REJECTED"

    return {
        "format": REPORT_FORMAT,
        "verdict": verdict,
        "failure_reasons": failure_reasons,
        "plan_sha256": lock["plan_sha256"],
        "stage_b_data_sha256": stage_b.sha256(),
        "target_layer": target_layer,
        "group_s": group_s,
        "donor_s": donor_s,
        "family": lock["family"],
        "clean_nll": clean_nll,
        "target_evals": {k: _strip_arrays(v) for k, v in s_evals.items()},
        "recovery": {
            "vs_zero_nll": rec_vs_zero_nll,
            "vs_mean_nll": rec_vs_mean_nll,
            "vs_zero_kl": rec_vs_zero_kl,
            "vs_mean_kl": rec_vs_mean_kl,
            "calib_mean_vs_zero_nll": mean_rec_vs_zero_nll,
            "calib_mean_vs_zero_kl": mean_rec_vs_zero_kl,
        },
        "win_rates": win_rates,
        "metadata": {
            "io_schema_version": ENGINE_IO_SCHEMA_VERSION,
            "primary_metric": primary,
            "separate_pos0_calib": bool(lock["separate_pos0_calib"]),
            "random_fit_same_budget": bool(lock["random_fit_same_budget"]),
            "aim_params_source": lock["aim_params_source"],
            "forced_group_s_used": bool(lock["forced_group_s_used"]),
            "forced_donor_s_used": bool(lock["forced_donor_s_used"]),
            "foreign_fn_applied_on": "recipient_x_norm_post_down",
            "donor_s": donor_s,
            "target_s": group_s,
            "n_docs": int(stage_b.tokens.shape[0]),
            "verdict_pl": "nierozstrzygnięte" if verdict in ("insufficient_signal", "insufficient_matched_controls") else verdict,
        },
        "checks": {
            "replay_ok": replay_ok,
            "pr_closure_ok": closure_ok,
            "measurable_deficit_beyond_mean": measurable_deficit,
            "beats_zero": beats_zero,
            "beats_calib_mean": beats_mean,
            "beats_foreign_fn": beats_foreign,
            "beats_foreign_wrong_trigger": beats_foreign_wt,
            "beats_foreign_wrong_direction": beats_foreign_wd,
            "foreign_controls_non_degenerate": foreign_controls_non_degenerate,
            "has_valid_random_controls": has_valid_random,
            "beats_matched_random": beats_random,
            "unseen_id_generalization_ok": unseen_generalization_ok,
            "unseen_gate_status": unseen_gate_status,
            "scale_explosion_detected": scale_explosion_detected,
            "mechanism_beyond_scale": bool(
                beats_mean and (ok_rec_mean_kl if use_kl else True) and (ok_rec_mean_nll if use_nll else True)
            ),
        },
        "scale_explosion_flags": scale_explosion_flags,
        "split_check": split_check,
        "token_context_audit": token_context_audit,
        "paired_per_doc_kl": paired_per_doc_kl,
        "pr_decomposition": pr_decomp,
        "matched_random_summary": rand_summary,
        "matched_random_evals": random_results,
    }


def run_blind_suite_case(
    model_dict: dict[str, Any],
    stage_a_dict: dict[str, Any],
    stage_b_dict: dict[str, Any],
    *,
    lock_kwargs: dict[str, Any] | None = None,
    thresholds: FalsificationThresholds | None = None,
    enforce_sop_protocol: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Schema-stable entry point for blind external SwiGLU+RMSNorm test suites.

    Accepts pure NumPy/JSON dicts matching ENGINE_IO_SCHEMA and returns (lock, report).
    Requires explicit `thresholds` (e.g. PROTOCOL_THRESHOLDS_80), locked inside SHA-256.
    When `enforce_sop_protocol=True`, also validates `min_recovery_vs_mean_* >= 0.80`.
    """
    if thresholds is None:
        raise ValueError("thresholds must be explicitly supplied in blind mode (e.g. PROTOCOL_THRESHOLDS_80)")
    th_dict = _thresholds_to_dict(thresholds)
    lk_kw = dict(lock_kwargs or {})
    num_ctrl = lk_kw.get("num_controls", 4)
    if type(num_ctrl) is not int or num_ctrl < 1:
        raise ValueError("num_controls must be a positive int")
    if enforce_sop_protocol:
        assert_sop_thresholds(thresholds, expected_num_controls=num_ctrl)
    if "thresholds" in lk_kw and lk_kw["thresholds"] is not None:
        if canonical_sha256(_thresholds_to_dict(lk_kw["thresholds"])) != canonical_sha256(th_dict):
            raise ValueError("lock_kwargs['thresholds'] must match explicit thresholds argument")
    lk_kw["thresholds"] = thresholds

    cfg = MiniTransformerConfig(**model_dict["config"])
    layers = [SwiGLULayerWeights(**lw) for lw in model_dict["layers"]]
    model = MiniTransformer(
        config=cfg,
        embed=np.asarray(model_dict["embed"], dtype=np.float64),
        layers=layers,
        final_gamma=np.asarray(model_dict["final_gamma"], dtype=np.float64),
        lm_head=np.asarray(model_dict["lm_head"], dtype=np.float64),
    )
    v_sz = _validate_model_vocab(model, err_cls=ValueError)
    ids_a = list(stage_a_dict["ids"])
    ids_b = list(stage_b_dict["ids"])
    tok_a = _validate_token_matrix(
        stage_a_dict["tokens"], n_ids=len(ids_a), vocab_size=v_sz, err_cls=ValueError, label="stage_a_dict['tokens']"
    )
    tok_b = _validate_token_matrix(
        stage_b_dict["tokens"], n_ids=len(ids_b), vocab_size=v_sz, err_cls=ValueError, label="stage_b_dict['tokens']"
    )
    stage_a = TokenDataset(ids=ids_a, tokens=tok_a)
    stage_b = TokenDataset(ids=ids_b, tokens=tok_b)
    lock = build_stage_a_lock(model, stage_a, stage_b.ids, **lk_kw)
    report = evaluate_stage_b(model, lock, stage_b, thresholds=thresholds)
    return lock, report
