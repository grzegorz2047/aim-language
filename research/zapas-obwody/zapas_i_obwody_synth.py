"""Synthetic FP64 Transformer Circuit Testbed for Track 3 (debugger-zapas & circuits).

Pure-NumPy multi-layer Pre-RMSNorm Attention + no-bias SwiGLU testbed implementing:
- Exact FP64 forward pass with component ablation, component freezing, residual
  perturbation hooks, and RMSNorm scale freezing (`freeze_rmsnorm=True`).
- Exact FP64 analytical logit Jacobian backward pass (`backward_logit_jacobians`)
  supporting both normal and frozen-RMSNorm differentiation.
- Exact conditional 1.2 decomposition (`I = P + R`, where `I = f00 - f10 - f01 + f11`).
- 4 planted circuit archetypes evaluated across N = 30 deterministic seeds:
    (a) rmsnorm_scale_decoy
    (b) dormant_hydra_backup
    (c) anti_canceling_pair (L15.H7/H8 -> L17.H0.Q archetype + constructive control)
    (d) selective_vs_universal_late_mlp (L29.MLP archetype + hybrid calibration control)
- Unified M = 25 multi-circuit benchmark comparing 4 backup seed-selection algorithms:
    1. naive_single_kl
    2. write_l2_norm
    3. frozen_scale_p_filter
    4. two_stage_p_plus_jacobian_cosine
  against the exact O(M^2) brute-force oracle.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import heapq
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Constants & Canonical Component Indexing
# ---------------------------------------------------------------------------

N_LAYERS = 5
N_HEADS = 4
D_MODEL = 64
D_HEAD = 16
V_VOCAB = 16
N_CLASSES = 4
SEQ_LEN = 6
BATCH_SIZE = 8
RMS_EPS = 1e-8

DEFAULT_SEED_START = 20270300
DEFAULT_N_SEEDS = 30


def component_names(n_layers: int = N_LAYERS, n_heads: int = N_HEADS) -> List[str]:
    names: List[str] = []
    for l in range(n_layers):
        for h in range(n_heads):
            names.append(f"L{l}.H{h}")
        names.append(f"L{l}.MLP")
    return names


def component_stage(name: str) -> int:
    layer_str, part = name.split(".")
    layer = int(layer_str[1:])
    return 2 * layer if part.startswith("H") else 2 * layer + 1


def canonical_pair(a: str, b: str, order_map: Dict[str, int]) -> Tuple[str, str]:
    return (a, b) if order_map[a] < order_map[b] else (b, a)


def all_candidate_pairs(names: Sequence[str]) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pairs.append((names[i], names[j]))
    return pairs


# ---------------------------------------------------------------------------
# Stable Math Primitives (FP64)
# ---------------------------------------------------------------------------

def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def kl_divergence(logits_clean: np.ndarray, logits_run: np.ndarray) -> float:
    """Mean batch D_KL(p_clean || p_run) in nats (FP64)."""
    log_p = log_softmax(logits_clean, axis=-1)
    log_q = log_softmax(logits_run, axis=-1)
    p = np.exp(log_p)
    kl_per_item = np.sum(p * (log_p - log_q), axis=-1)
    return float(np.mean(np.maximum(kl_per_item, 0.0)))


def cosine_sim(u: np.ndarray, v: np.ndarray, eps: float = 1e-12) -> float:
    u_flat = u.reshape(-1)
    v_flat = v.reshape(-1)
    nu = float(np.linalg.norm(u_flat))
    nv = float(np.linalg.norm(v_flat))
    if nu < eps or nv < eps:
        return 0.0
    return float(np.dot(u_flat, v_flat) / (nu * nv))


def fisher_cov_and_cos(
    probs: np.ndarray, da: np.ndarray, db: np.ndarray, eps: float = 1e-12
) -> Tuple[float, float]:
    """Mean batch Fisher-Rao covariance & cosine under clean probs p (B, V)."""
    mean_a = np.sum(probs * da, axis=-1, keepdims=True)
    mean_b = np.sum(probs * db, axis=-1, keepdims=True)
    ca = da - mean_a
    cb = db - mean_b
    cov_b = np.sum(probs * ca * cb, axis=-1)
    var_a_b = np.sum(probs * ca * ca, axis=-1)
    var_b_b = np.sum(probs * cb * cb, axis=-1)
    cov = float(np.mean(cov_b))
    denom = float(np.sqrt(np.mean(var_a_b) * np.mean(var_b_b)))
    cos = 0.0 if denom < eps else float(cov / denom)
    return cov, cos


def random_orthogonal_basis(rng: np.random.Generator, d: int = D_MODEL) -> np.ndarray:
    """Haar-distributed random orthogonal matrix Q in O(d) via signed QR."""
    g = rng.standard_normal((d, d))
    q, r = np.linalg.qr(g)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q = q * signs[None, :]
    return np.asarray(q, dtype=np.float64)


# ---------------------------------------------------------------------------
# Subspace Layout (Mutually Orthogonal Columns of Q in O(64))
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SubspaceBasis:
    q: np.ndarray  # (64, 64), columns are orthonormal basis vectors

    @property
    def e_const(self) -> np.ndarray:
        return self.q[:, 0]

    @property
    def e_pos(self) -> np.ndarray:
        return self.q[:, 1:7]  # (64, 6)

    @property
    def e_cue(self) -> np.ndarray:
        return self.q[:, 7:11]  # (64, 4)

    @property
    def e_logit(self) -> np.ndarray:
        return self.q[:, 11:27]  # (64, 16)

    @property
    def v_sup_hydra(self) -> np.ndarray:
        return self.q[:, 27]

    @property
    def v_tag_late(self) -> np.ndarray:
        return self.q[:, 28]

    @property
    def e_anti(self) -> np.ndarray:
        return self.q[:, 29]

    @property
    def e_ctrl(self) -> np.ndarray:
        return self.q[:, 30]

    @property
    def e_decoy1(self) -> np.ndarray:
        return self.q[:, 31:33]  # (64, 2)

    @property
    def e_decoy2(self) -> np.ndarray:
        return self.q[:, 33:35]  # (64, 2)

    @property
    def e_key_flag(self) -> np.ndarray:
        return self.q[:, 35]

    @property
    def e_bg(self) -> np.ndarray:
        return self.q[:, 36:64]  # (64, 28) strictly orthogonal background/random space


# ---------------------------------------------------------------------------
# Transformer Model & Forward/Backward Cache
# ---------------------------------------------------------------------------

@dataclass
class LayerWeights:
    # Attention: (H, d_model, d_head) for Q, K, V; (H, d_head, d_model) for O
    w_q: np.ndarray
    w_k: np.ndarray
    w_v: np.ndarray
    w_o: np.ndarray
    # SwiGLU MLP: (d_model, d_ff), (d_model, d_ff), (d_ff, d_model)
    w_gate: np.ndarray
    w_up: np.ndarray
    w_down: np.ndarray


@dataclass
class ForwardCache:
    logits: np.ndarray  # (B, V)
    probs: np.ndarray  # (B, V)
    rms: Dict[str, np.ndarray]  # key -> (B, T, 1)
    comp_outputs: Dict[str, np.ndarray]  # name -> (B, T, d_model)
    head_q: Dict[str, np.ndarray]  # name -> (B, T, d_head)
    head_k: Dict[str, np.ndarray]  # name -> (B, T, d_head)
    head_v: Dict[str, np.ndarray]  # name -> (B, T, d_head)
    head_attn: Dict[str, np.ndarray]  # name -> (B, T, T)
    pre_attn_x: List[np.ndarray]
    pre_mlp_x: List[np.ndarray]
    pre_final_x: np.ndarray
    mlp_g_pre: List[np.ndarray]
    mlp_u_pre: List[np.ndarray]
    mlp_silu_g: List[np.ndarray]


class SyntheticTransformer:
    """Exact FP64 Pre-RMSNorm Attention + no-bias SwiGLU Transformer."""

    def __init__(self, layers: List[LayerWeights], w_u: np.ndarray, rms_eps: float = RMS_EPS):
        self.layers = layers
        self.w_u = np.asarray(w_u, dtype=np.float64)  # (V, d_model)
        self.rms_eps = float(rms_eps)
        self.n_layers = len(layers)
        self.n_heads = layers[0].w_q.shape[0]
        self.d_model = self.w_u.shape[1]
        self.d_head = layers[0].w_q.shape[2]
        self.names = component_names(self.n_layers, self.n_heads)
        self.order_map = {n: idx for idx, n in enumerate(self.names)}
        self.forward_passes = 0
        self.backward_passes = 0

    def reset_counters(self) -> None:
        self.forward_passes = 0
        self.backward_passes = 0

    def _rmsnorm(
        self,
        x: np.ndarray,
        key: str,
        freeze_rmsnorm: bool,
        clean_cache: Optional[ForwardCache],
    ) -> Tuple[np.ndarray, np.ndarray]:
        if freeze_rmsnorm and clean_cache is not None:
            r = clean_cache.rms[key]
        else:
            r = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.rms_eps)
        return x / r, r

    def forward(
        self,
        x_in: np.ndarray,
        ablate: Optional[Sequence[str]] = None,
        freeze_components: Optional[Sequence[str]] = None,
        freeze_rmsnorm: bool = False,
        clean_cache: Optional[ForwardCache] = None,
        residual_perturb: Optional[Dict[str, np.ndarray]] = None,
        count_pass: bool = True,
    ) -> ForwardCache:
        if count_pass:
            self.forward_passes += 1

        ablate_set = set(ablate or ())
        freeze_set = set(freeze_components or ())
        perturb_map = residual_perturb or {}

        x = np.asarray(x_in, dtype=np.float64).copy()
        _, seq_len, _ = x.shape
        causal_mask = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float64), k=1)
        scale = 1.0 / math.sqrt(self.d_head)

        rms_dict: Dict[str, np.ndarray] = {}
        comp_outputs: Dict[str, np.ndarray] = {}
        head_q: Dict[str, np.ndarray] = {}
        head_k: Dict[str, np.ndarray] = {}
        head_v: Dict[str, np.ndarray] = {}
        head_attn: Dict[str, np.ndarray] = {}
        pre_attn_x: List[np.ndarray] = []
        pre_mlp_x: List[np.ndarray] = []
        mlp_g_pre: List[np.ndarray] = []
        mlp_u_pre: List[np.ndarray] = []
        mlp_silu_g: List[np.ndarray] = []

        for l, lw in enumerate(self.layers):
            pre_attn_key = f"pre_L{l}.Attn"
            if pre_attn_key in perturb_map:
                x = x + perturb_map[pre_attn_key]
            pre_attn_x.append(x.copy())

            attn_rms_key = f"L{l}.attn_rms"
            xn, r_attn = self._rmsnorm(x, attn_rms_key, freeze_rmsnorm, clean_cache)
            rms_dict[attn_rms_key] = r_attn

            attn_sum = np.zeros_like(x)
            for h in range(self.n_heads):
                name = f"L{l}.H{h}"
                q = xn @ lw.w_q[h]
                k = xn @ lw.w_k[h]
                v = xn @ lw.w_v[h]
                scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale + causal_mask
                attn = softmax(scores, axis=-1)
                ctx = np.matmul(attn, v)
                u_head = ctx @ lw.w_o[h]

                head_q[name] = q
                head_k[name] = k
                head_v[name] = v
                head_attn[name] = attn

                if name in ablate_set:
                    u_head = np.zeros_like(u_head)
                elif name in freeze_set and clean_cache is not None:
                    u_head = clean_cache.comp_outputs[name].copy()

                comp_outputs[name] = u_head
                attn_sum = attn_sum + u_head

            x = x + attn_sum

            pre_mlp_key = f"pre_L{l}.MLP"
            if pre_mlp_key in perturb_map:
                x = x + perturb_map[pre_mlp_key]
            pre_mlp_x.append(x.copy())

            mlp_rms_key = f"L{l}.mlp_rms"
            xn_mlp, r_mlp = self._rmsnorm(x, mlp_rms_key, freeze_rmsnorm, clean_cache)
            rms_dict[mlp_rms_key] = r_mlp

            g_pre = xn_mlp @ lw.w_gate
            u_pre = xn_mlp @ lw.w_up
            silu_g = g_pre * sigmoid(g_pre)
            u_mlp = (silu_g * u_pre) @ lw.w_down

            mlp_g_pre.append(g_pre)
            mlp_u_pre.append(u_pre)
            mlp_silu_g.append(silu_g)

            mlp_name = f"L{l}.MLP"
            if mlp_name in ablate_set:
                u_mlp = np.zeros_like(u_mlp)
            elif mlp_name in freeze_set and clean_cache is not None:
                u_mlp = clean_cache.comp_outputs[mlp_name].copy()

            comp_outputs[mlp_name] = u_mlp
            x = x + u_mlp

        pre_final_x = x.copy()
        xn_final, r_final = self._rmsnorm(x, "final_rms", freeze_rmsnorm, clean_cache)
        rms_dict["final_rms"] = r_final

        logits = xn_final[:, -1, :] @ self.w_u.T
        probs = softmax(logits, axis=-1)

        return ForwardCache(
            logits=logits,
            probs=probs,
            rms=rms_dict,
            comp_outputs=comp_outputs,
            head_q=head_q,
            head_k=head_k,
            head_v=head_v,
            head_attn=head_attn,
            pre_attn_x=pre_attn_x,
            pre_mlp_x=pre_mlp_x,
            pre_final_x=pre_final_x,
            mlp_g_pre=mlp_g_pre,
            mlp_u_pre=mlp_u_pre,
            mlp_silu_g=mlp_silu_g,
        )

    def _rmsnorm_backward(
        self,
        grad_y: np.ndarray,  # (B, V, T, d)
        x: np.ndarray,  # (B, T, d)
        r: np.ndarray,  # (B, T, 1)
        freeze_rmsnorm: bool,
    ) -> np.ndarray:
        r4 = r[:, None, :, :]
        if freeze_rmsnorm:
            return grad_y / r4
        x4 = x[:, None, :, :]
        dot = np.sum(grad_y * x4, axis=-1, keepdims=True)
        return (grad_y / r4) - (dot / (self.d_model * (r4 ** 3))) * x4

    def backward_logit_jacobians(
        self,
        clean_cache: ForwardCache,
        freeze_rmsnorm: bool = True,
        count_pass: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Exact FP64 Jacobian d(logits[b, v]) / d(u_m[b, t, d]) for all M components.

        Returns dict mapping component name -> array of shape (B, V, T, d_model).
        """
        if count_pass:
            self.backward_passes += 1

        bsz, vocab = clean_cache.logits.shape
        seq_len = clean_cache.pre_final_x.shape[1]
        scale = 1.0 / math.sqrt(self.d_head)

        d_xn_final = np.zeros((bsz, vocab, seq_len, self.d_model), dtype=np.float64)
        d_xn_final[:, :, -1, :] = self.w_u[None, :, :]
        dx = self._rmsnorm_backward(
            d_xn_final,
            clean_cache.pre_final_x,
            clean_cache.rms["final_rms"],
            freeze_rmsnorm,
        )

        jacobians: Dict[str, np.ndarray] = {}

        for l in range(self.n_layers - 1, -1, -1):
            lw = self.layers[l]
            mlp_name = f"L{l}.MLP"
            jacobians[mlp_name] = dx.copy()

            # Backward through SwiGLU MLP
            g_pre = clean_cache.mlp_g_pre[l]  # (B, T, d_ff)
            u_pre = clean_cache.mlp_u_pre[l]
            silu_g = clean_cache.mlp_silu_g[l]
            sig = sigmoid(g_pre)
            dsilu = sig * (1.0 + g_pre * (1.0 - sig))

            d_h = dx @ lw.w_down.T  # (B, V, T, d_ff)
            d_g_pre = d_h * u_pre[:, None, :, :] * dsilu[:, None, :, :]
            d_u_pre = d_h * silu_g[:, None, :, :]
            d_xn_mlp = d_g_pre @ lw.w_gate.T + d_u_pre @ lw.w_up.T
            dx_mlp_in = self._rmsnorm_backward(
                d_xn_mlp,
                clean_cache.pre_mlp_x[l],
                clean_cache.rms[f"L{l}.mlp_rms"],
                freeze_rmsnorm,
            )
            dx = dx + dx_mlp_in

            # Backward through Multi-Head Attention
            d_xn_attn = np.zeros_like(dx)
            for h in range(self.n_heads):
                name = f"L{l}.H{h}"
                jacobians[name] = dx.copy()

                q = clean_cache.head_q[name]  # (B, T, d_h)
                k = clean_cache.head_k[name]
                v = clean_cache.head_v[name]
                attn = clean_cache.head_attn[name]  # (B, T, T)

                d_ctx = dx @ lw.w_o[h].T  # (B, V, T, d_h)
                d_attn = np.einsum("bvtd,bsd->bvts", d_ctx, v)
                d_v = np.einsum("bts,bvtd->bvsd", attn, d_ctx)

                attn4 = attn[:, None, :, :]
                dot_a = np.sum(d_attn * attn4, axis=-1, keepdims=True)
                d_scores = attn4 * (d_attn - dot_a)

                d_q = scale * np.einsum("bvts,bsd->bvtd", d_scores, k)
                d_k = scale * np.einsum("bvts,btd->bvsd", d_scores, q)

                d_xn_attn += (
                    d_q @ lw.w_q[h].T + d_k @ lw.w_k[h].T + d_v @ lw.w_v[h].T
                )

            dx_attn_in = self._rmsnorm_backward(
                d_xn_attn,
                clean_cache.pre_attn_x[l],
                clean_cache.rms[f"L{l}.attn_rms"],
                freeze_rmsnorm,
            )
            dx = dx + dx_attn_in

        return jacobians


# ---------------------------------------------------------------------------
# Decomposition: conditional 1.2 (I, P, R)
# ---------------------------------------------------------------------------

def compute_pair_decomposition(
    model: SyntheticTransformer,
    x_in: np.ndarray,
    clean_cache: ForwardCache,
    src: str,
    dst: str,
    freeze_rmsnorm: bool = False,
    f10_cached: Optional[float] = None,
    f01_cached: Optional[float] = None,
) -> Dict[str, float]:
    """Compute exact conditional 1.2 decomposition I = P + R for pair (src, dst).

    f00 = 0.0 (KL relative to clean)
    f10 = KL(src off)
    f01 = KL(dst off)
    f11 = KL(src off, dst off)
    f10_freeze_dst = KL(src off, dst frozen to clean)
    I = f00 - f10 - f01 + f11
    P = f00 - f10_freeze_dst - f01 + f11
    R = f10_freeze_dst - f10
    """
    f00 = 0.0
    if f10_cached is None:
        c10 = model.forward(
            x_in, ablate=[src], freeze_rmsnorm=freeze_rmsnorm, clean_cache=clean_cache
        )
        f10 = kl_divergence(clean_cache.logits, c10.logits)
    else:
        f10 = float(f10_cached)

    if f01_cached is None:
        c01 = model.forward(
            x_in, ablate=[dst], freeze_rmsnorm=freeze_rmsnorm, clean_cache=clean_cache
        )
        f01 = kl_divergence(clean_cache.logits, c01.logits)
    else:
        f01 = float(f01_cached)

    c11 = model.forward(
        x_in, ablate=[src, dst], freeze_rmsnorm=freeze_rmsnorm, clean_cache=clean_cache
    )
    f11 = kl_divergence(clean_cache.logits, c11.logits)

    if component_stage(src) < component_stage(dst):
        c10_frz = model.forward(
            x_in,
            ablate=[src],
            freeze_components=[dst],
            freeze_rmsnorm=freeze_rmsnorm,
            clean_cache=clean_cache,
        )
        f10_frz = kl_divergence(clean_cache.logits, c10_frz.logits)
    else:
        # Same-layer heads cannot react to each other; frozen output equals clean output.
        f10_frz = f10

    interaction_i = f00 - f10 - f01 + f11
    passive_p = f00 - f10_frz - f01 + f11
    reaction_r = f10_frz - f10
    cancel_ratio = f11 / (f10 + f01 + 1e-12)
    return {
        "f00": f00,
        "f10": f10,
        "f01": f01,
        "f11": f11,
        "f10_freeze_dst": f10_frz,
        "I": interaction_i,
        "P": passive_p,
        "R": reaction_r,
        "cancel_ratio": cancel_ratio,
    }


# ---------------------------------------------------------------------------
# Prompt & Circuit Planted Builders
# ---------------------------------------------------------------------------

def build_prompt_batch(
    basis: SubspaceBasis, rng: np.random.Generator, batch_size: int = BATCH_SIZE
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a batch of prompts (B, T, d_model) with random classes and key positions."""
    classes = np.tile(np.arange(N_CLASSES), (batch_size + N_CLASSES - 1) // N_CLASSES)[
        :batch_size
    ].copy()
    rng.shuffle(classes)
    key_positions = rng.integers(3, 5, size=batch_size)  # t_key in {3, 4}

    x = np.zeros((batch_size, SEQ_LEN, D_MODEL), dtype=np.float64)
    for b in range(batch_size):
        y = int(classes[b])
        tk = int(key_positions[b])
        for t in range(SEQ_LEN):
            x[b, t] += 2.0 * basis.e_const
            x[b, t] += 1.0 * basis.e_pos[:, t]
            bg_noise = rng.normal(0.0, 0.06, size=basis.e_bg.shape[1])
            x[b, t] += basis.e_bg @ bg_noise
        # Content cue at key position tk and residual cue at prediction position T-1
        x[b, tk] += 2.0 * basis.e_cue[:, y]
        x[b, tk] += 2.0 * basis.e_key_flag
        x[b, SEQ_LEN - 1] += 2.0 * basis.e_cue[:, y]
    return x, classes, key_positions


def _empty_layers(d_ff: int = 32) -> List[LayerWeights]:
    layers: List[LayerWeights] = []
    for _ in range(N_LAYERS):
        layers.append(
            LayerWeights(
                w_q=np.zeros((N_HEADS, D_MODEL, D_HEAD), dtype=np.float64),
                w_k=np.zeros((N_HEADS, D_MODEL, D_HEAD), dtype=np.float64),
                w_v=np.zeros((N_HEADS, D_MODEL, D_HEAD), dtype=np.float64),
                w_o=np.zeros((N_HEADS, D_HEAD, D_MODEL), dtype=np.float64),
                w_gate=np.zeros((D_MODEL, d_ff), dtype=np.float64),
                w_up=np.zeros((D_MODEL, d_ff), dtype=np.float64),
                w_down=np.zeros((d_ff, D_MODEL), dtype=np.float64),
            )
        )
    return layers


def _add_background_activity(
    layers: List[LayerWeights],
    basis: SubspaceBasis,
    rng: np.random.Generator,
    active_heads: set,
    active_mlps: set,
) -> None:
    """Populate unused heads/MLPs with small benign orthogonal background writes."""
    e_bg = basis.e_bg  # (64, 28)
    n_bg = e_bg.shape[1]
    for l in range(N_LAYERS):
        lw = layers[l]
        for h in range(N_HEADS):
            if (l, h) in active_heads:
                continue
            bg_idx = (l * N_HEADS + h) % n_bg
            dir_v = e_bg[:, bg_idx]
            dir_o = e_bg[:, (bg_idx + 7) % n_bg]
            amp = float(rng.uniform(0.15, 0.35))
            lw.w_q[h, :, 0] = 2.0 * basis.e_const
            lw.w_k[h, :, 0] = 2.0 * basis.e_pos[:, (h % SEQ_LEN)]
            lw.w_v[h, :, 0] = basis.e_const + 0.3 * dir_v
            lw.w_o[h, 0, :] = amp * dir_o
        if l not in active_mlps:
            d_ff = lw.w_gate.shape[1]
            idx = d_ff - 1
            bg_dir = e_bg[:, (20 + l) % n_bg]
            amp = float(rng.uniform(0.15, 0.30))
            lw.w_gate[:, idx] = 1.5 * basis.e_const
            lw.w_up[:, idx] = 1.0 * basis.e_const
            lw.w_down[idx, :] = amp * bg_dir


def _plant_rmsnorm_decoy(
    lw: LayerWeights,
    basis: SubspaceBasis,
    decoy_cols: np.ndarray,
    ballast_norm: float,
    rng: np.random.Generator,
) -> None:
    """Plant a no-bias SwiGLU RMSNorm scale decoy strictly in decoy_cols."""
    # Two orthogonal ballast neurons driven by e_const
    # At clean L0/L1, e_const / rms is positive (~0.5..3.0); we calibrate dynamically later.
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    d_vec = math.cos(angle) * decoy_cols[:, 0] + math.sin(angle) * decoy_cols[:, 1]
    lw.w_gate[:, 0] = 4.0 * basis.e_const
    lw.w_up[:, 0] = 1.0 * basis.e_const
    lw.w_down[0, :] = ballast_norm * d_vec


def _calibrate_mlp_output_norm(
    model: SyntheticTransformer,
    x_in: np.ndarray,
    layer_idx: int,
    target_norm: float,
) -> None:
    """Scale W_down of a planted decoy MLP so its clean write L2 norm at T-1 equals target_norm."""
    cache = model.forward(x_in, count_pass=False)
    cur_norm = float(np.mean(np.linalg.norm(cache.comp_outputs[f"L{layer_idx}.MLP"][:, -1, :], axis=-1)))
    if cur_norm > 1e-12:
        model.layers[layer_idx].w_down *= target_norm / cur_norm


def _plant_cue_reader_head(
    lw: LayerWeights,
    h: int,
    basis: SubspaceBasis,
    logit_amp: float,
    tag_vec: Optional[np.ndarray] = None,
    tag_amp: float = 0.0,
) -> None:
    """Plant an attention head that attends to t_key via e_key_flag and writes cue->logit + optional tag."""
    # Attention matching: Q reads e_const, K reads e_key_flag -> sharp attention on t_key
    lw.w_q[h, :, 0] = 12.0 * basis.e_const
    lw.w_k[h, :, 0] = 12.0 * basis.e_key_flag
    # Values copy the 4 class cue channels + optional constant tag channel
    for c in range(N_CLASSES):
        lw.w_v[h, :, c] = basis.e_cue[:, c]
        lw.w_o[h, c, :] = logit_amp * basis.e_logit[:, c]
    if tag_vec is not None and abs(tag_amp) > 0.0:
        lw.w_v[h, :, N_CLASSES] = basis.e_const
        lw.w_o[h, N_CLASSES, :] = tag_amp * tag_vec


def _plant_fixed_token_head(
    lw: LayerWeights,
    h: int,
    basis: SubspaceBasis,
    token_idx: int,
    logit_amp: float,
) -> None:
    """Plant a no-backup distractor head that boosts one non-target logit token_idx."""
    lw.w_q[h, :, 0] = 10.0 * basis.e_const
    lw.w_k[h, :, 0] = 10.0 * basis.e_pos[:, 0]
    lw.w_v[h, :, 0] = basis.e_const
    lw.w_o[h, 0, :] = logit_amp * basis.e_logit[:, token_idx]


def _plant_anti_canceling_circuit(
    layers: List[LayerWeights],
    basis: SubspaceBasis,
    rng: np.random.Generator,
    src_layer: int = 1,
    h_a: int = 2,
    h_b: int = 3,
    reader_layer: int = 3,
    h_target: int = 0,
    write_amp: float = 5.0,
    poison_amp: float = 22.0,
) -> None:
    """Plant L1.H2 & L1.H3 writing nearly opposite vectors (cos <= -0.98) into L3.H0.Q."""
    # Tiny orthogonal residual jitter and slight amplitude asymmetry (1-3%) for realism
    jitter_dir_a = basis.e_bg[:, 0]
    jitter_dir_b = basis.e_bg[:, 1]
    eps_a = float(rng.uniform(0.05, 0.11))
    eps_b = float(rng.uniform(0.05, 0.11))
    asym = float(rng.uniform(0.01, 0.025))

    lw_src = layers[src_layer]
    # Both attend to pos 0 (shared context) and write nearly opposite vectors along e_anti
    for h, scale_sign, jdir, jeps in (
        (h_a, +(1.0 + asym), jitter_dir_a, eps_a),
        (h_b, -(1.0 - asym), jitter_dir_b, eps_b),
    ):
        lw_src.w_q[h, :, 0] = 10.0 * basis.e_const
        lw_src.w_k[h, :, 0] = 10.0 * basis.e_pos[:, 0]
        lw_src.w_v[h, :, 0] = basis.e_const
        lw_src.w_o[h, 0, :] = write_amp * (scale_sign * basis.e_anti + jeps * jdir)

    # Downstream reader H_target in reader_layer:
    # Query dim 0: baseline routing to pos 0 (safe) with moderate strength so pos1/pos2 have
    # small non-zero clean gradient, while dim 1 reads e_anti strongly!
    # Key dim 0: pos 0 has +1; Key dim 1: pos 1 has +1, pos 2 has -1.
    lw_rd = layers[reader_layer]
    lw_rd.w_q[h_target, :, 0] = 14.0 * basis.e_const
    lw_rd.w_q[h_target, :, 1] = 42.0 * basis.e_anti

    lw_rd.w_k[h_target, :, 0] = 14.0 * basis.e_pos[:, 0]
    lw_rd.w_k[h_target, :, 1] = 16.0 * (basis.e_pos[:, 1] - basis.e_pos[:, 2])

    # Values: pos 0 -> 0 (benign); pos 1 -> poison token 4; pos 2 -> poison token 5.
    lw_rd.w_v[h_target, :, 0] = basis.e_pos[:, 1]
    lw_rd.w_v[h_target, :, 1] = basis.e_pos[:, 2]
    lw_rd.w_o[h_target, 0, :] = poison_amp * basis.e_logit[:, 4]
    lw_rd.w_o[h_target, 1, :] = poison_amp * basis.e_logit[:, 5]


def _plant_constructive_control_pair(
    layers: List[LayerWeights],
    basis: SubspaceBasis,
    rng: np.random.Generator,
    layer_idx: int = 2,
    h_a: int = 0,
    h_b: int = 1,
    logit_amp: float = 1.6,
) -> None:
    """Plant a constructive pair (cos >= +0.95) both boosting target class logits."""
    eps_a = float(rng.uniform(0.03, 0.08))
    eps_b = float(rng.uniform(0.03, 0.08))
    lw = layers[layer_idx]
    for h, jcol, jeps in ((h_a, 2, eps_a), (h_b, 3, eps_b)):
        lw.w_q[h, :, 0] = 12.0 * basis.e_const
        lw.w_k[h, :, 0] = 12.0 * basis.e_key_flag
        for c in range(N_CLASSES):
            lw.w_v[h, :, c] = basis.e_cue[:, c]
            lw.w_o[h, c, :] = logit_amp * basis.e_logit[:, c]
        lw.w_v[h, :, N_CLASSES] = basis.e_const
        lw.w_o[h, N_CLASSES, :] = logit_amp * jeps * basis.e_bg[:, jcol]


def _plant_dormant_hydra_mlp(
    model: SyntheticTransformer,
    x_in: np.ndarray,
    mlp_layer: int,
    src_name: str,
    basis: SubspaceBasis,
    tag_vec: np.ndarray,
    restore_scale: float = 0.96,
    use_logit_up: bool = False,
) -> None:
    """Calibrate a no-bias SwiGLU dormant Hydra backup in `mlp_layer` triggered when `src_name` is off."""
    # First measure clean pre-MLP state & exact src contribution to E_logit[y*] and tag_vec
    clean_pre = model.forward(x_in, count_pass=False)
    ab_pre = model.forward(x_in, ablate=[src_name], freeze_rmsnorm=True, clean_cache=clean_pre, count_pass=False)

    x_clean = clean_pre.pre_mlp_x[mlp_layer][:, -1, :]  # (B, d)
    r_clean = clean_pre.rms[f"L{mlp_layer}.mlp_rms"][:, -1, :]  # (B, 1)
    xn_clean = x_clean / r_clean

    x_ab = ab_pre.pre_mlp_x[mlp_layer][:, -1, :]
    xn_ab = x_ab / r_clean  # frozen scale reference

    c_hat_clean = float(np.mean(xn_clean @ basis.e_const))
    tag_hat_clean = float(np.mean(xn_clean @ tag_vec))
    tag_hat_ab = float(np.mean(xn_ab @ tag_vec))

    # Deficit in raw residual along class logit directions
    raw_delta = x_clean - x_ab  # (B, d)
    logit_deficits = raw_delta @ basis.e_logit[:, :N_CLASSES]  # (B, 4)
    # Match each prompt's active class amplitude
    target_amp = float(np.mean(np.max(logit_deficits, axis=-1)))

    # Gate: beta * (thresh * e_const - tag_vec) where thresh = 0.45 * (tag_hat_clean / c_hat_clean)
    ratio_tag = tag_hat_clean / max(c_hat_clean, 1e-8)
    thresh = 0.45 * ratio_tag
    beta = 16.0 / max(tag_hat_clean, 1e-8)

    # Gate value when ablated (tag drops to tag_hat_ab ~ 0):
    g_ab_val = beta * (thresh * c_hat_clean - tag_hat_ab)
    silu_ab = float(g_ab_val * sigmoid(np.array([g_ab_val]))[0])

    lw = model.layers[mlp_layer]
    lw.w_gate[:] = 0.0
    lw.w_up[:] = 0.0
    lw.w_down[:] = 0.0

    for c in range(N_CLASSES):
        lw.w_gate[:, c] = beta * (thresh * basis.e_const - tag_vec)
        if use_logit_up:
            up_vec = basis.e_logit[:, c]
            up_ab_val = float(np.mean(np.max(xn_ab @ basis.e_logit[:, :N_CLASSES], axis=-1)))
        else:
            up_vec = basis.e_cue[:, c]
            up_ab_val = float(np.mean(np.max(xn_ab @ basis.e_cue, axis=-1)))
        lw.w_up[:, c] = up_vec
        denom = max(silu_ab * up_ab_val, 1e-8)
        lw.w_down[c, :] = (restore_scale * target_amp / denom) * basis.e_logit[:, c]


def _plant_universal_or_hybrid_late_mlp(
    model: SyntheticTransformer,
    x_in: np.ndarray,
    mlp_layer: int,
    src_name: str,
    basis: SubspaceBasis,
    tag_vec: np.ndarray,
    variant: str,
    restore_scale: float = 0.96,
) -> None:
    """Plant `selective`, `universal`, or `hybrid_50_50` SwiGLU repair in final `mlp_layer`."""
    if variant == "selective":
        _plant_dormant_hydra_mlp(
            model,
            x_in,
            mlp_layer=mlp_layer,
            src_name=src_name,
            basis=basis,
            tag_vec=tag_vec,
            restore_scale=restore_scale,
            use_logit_up=False,
        )
        return

    clean_pre = model.forward(x_in, count_pass=False)
    ab_pre = model.forward(x_in, ablate=[src_name], freeze_rmsnorm=True, clean_cache=clean_pre, count_pass=False)

    x_clean = clean_pre.pre_mlp_x[mlp_layer][:, -1, :]
    r_clean = clean_pre.rms[f"L{mlp_layer}.mlp_rms"][:, -1, :]
    xn_clean = x_clean / r_clean
    x_ab = ab_pre.pre_mlp_x[mlp_layer][:, -1, :]
    xn_ab = x_ab / r_clean

    c_hat = float(np.mean(xn_clean @ basis.e_const))
    s_clean = float(np.mean(np.max(xn_clean @ basis.e_logit[:, :N_CLASSES], axis=-1)))
    s_weak = float(np.mean(np.max(xn_ab @ basis.e_logit[:, :N_CLASSES], axis=-1)))
    raw_delta = x_clean - x_ab
    target_amp = float(np.mean(np.max(raw_delta @ basis.e_logit[:, :N_CLASSES], axis=-1)))

    # Dimensionless tent ratios relative to e_const (scale-invariant!)
    r_clean_ratio = s_clean / c_hat
    r_weak_ratio = s_weak / c_hat
    # Center tent at r_weak_ratio with half-width hw = 0.65 * (r_clean_ratio - r_weak_ratio)
    hw = 0.65 * max(r_clean_ratio - r_weak_ratio, 0.25)
    a_r = max(0.20 * r_weak_ratio, r_weak_ratio - hw)
    m_r = r_weak_ratio
    b_r = m_r + (m_r - a_r)  # symmetric tent so exact linear tail cancels at r >= r_clean_ratio!
    beta = 18.0 / max((m_r - a_r) * c_hat, 1e-8)

    # Tent height at s_weak:
    z1 = beta * (s_weak - a_r * c_hat)
    z2 = 0.0
    z3 = beta * (s_weak - b_r * c_hat)
    tent_peak = float(
        z1 * sigmoid(np.array([z1]))[0]
        - 2.0 * z2 * sigmoid(np.array([z2]))[0]
        + z3 * sigmoid(np.array([z3]))[0]
    )

    if variant == "universal":
        w_univ, w_sel = 1.0, 0.0
    elif variant == "hybrid_50_50":
        # 35% universal + 65% selective -> puts KL selectivity index S_sel cleanly inside (0.15, 0.50)
        w_univ, w_sel = 0.35, 0.65
    else:
        raise ValueError(f"Unknown late-MLP variant: {variant}")

    lw = model.layers[mlp_layer]
    lw.w_gate[:] = 0.0
    lw.w_up[:] = 0.0
    lw.w_down[:] = 0.0

    # Neurons 0..11: 3-neuron universal tent per class (4 * 3 = 12 neurons)
    kappa = (w_univ * restore_scale * target_amp) / max(tent_peak * c_hat, 1e-8)
    for c in range(N_CLASSES):
        base = 3 * c
        u_c = basis.e_logit[:, c]
        lw.w_gate[:, base + 0] = beta * (u_c - a_r * basis.e_const)
        lw.w_gate[:, base + 1] = beta * (u_c - m_r * basis.e_const)
        lw.w_gate[:, base + 2] = beta * (u_c - b_r * basis.e_const)
        for j in range(3):
            lw.w_up[:, base + j] = basis.e_const
        lw.w_down[base + 0, :] = +kappa * u_c
        lw.w_down[base + 1, :] = -2.0 * kappa * u_c
        lw.w_down[base + 2, :] = +kappa * u_c

    if w_sel > 0.0:
        # Neurons 12..15: selective subspace repair triggered by tag_vec drop
        tag_hat_clean = float(np.mean(xn_clean @ tag_vec))
        tag_hat_ab = float(np.mean(xn_ab @ tag_vec))
        ratio_tag = tag_hat_clean / max(c_hat, 1e-8)
        thresh_tag = 0.45 * ratio_tag
        beta_tag = 16.0 / max(tag_hat_clean, 1e-8)
        g_ab_val = beta_tag * (thresh_tag * c_hat - tag_hat_ab)
        silu_ab = float(g_ab_val * sigmoid(np.array([g_ab_val]))[0])
        up_ab_val = float(np.mean(np.max(xn_ab @ basis.e_cue, axis=-1)))
        sel_scale = (w_sel * restore_scale * target_amp) / max(silu_ab * up_ab_val, 1e-8)
        for c in range(N_CLASSES):
            idx = 12 + c
            lw.w_gate[:, idx] = beta_tag * (thresh_tag * basis.e_const - tag_vec)
            lw.w_up[:, idx] = basis.e_cue[:, c]
            lw.w_down[idx, :] = sel_scale * basis.e_logit[:, c]


def _calibrate_unembedding(
    model: SyntheticTransformer,
    x_in: np.ndarray,
    basis: SubspaceBasis,
    target_logit_val: float = 4.6,
) -> None:
    """Scale W_U along E_logit so clean target class logit equals target_logit_val."""
    cache = model.forward(x_in, count_pass=False)
    xn_final = cache.pre_final_x[:, -1, :] / cache.rms["final_rms"][:, -1, :]
    cur_proj = float(np.mean(np.max(xn_final @ basis.e_logit[:, :N_CLASSES], axis=-1)))
    gain = target_logit_val / max(cur_proj, 1e-8)
    model.w_u = gain * basis.e_logit.T  # (V, d_model)


# ---------------------------------------------------------------------------
# Archetype Constructors
# ---------------------------------------------------------------------------

def build_archetype_rmsnorm_decoy(
    seed: int,
) -> Tuple[SyntheticTransformer, np.ndarray, SubspaceBasis, Dict]:
    """Archetype (a): RMSNorm scale decoy L0.MLP, zero true backup."""
    rng = np.random.default_rng(seed)
    basis = SubspaceBasis(random_orthogonal_basis(rng, D_MODEL))
    x_in, classes, _ = build_prompt_batch(basis, rng)
    layers = _empty_layers(d_ff=24)

    # Plant L0.MLP decoy + main answer head L1.H0 + two clean distractor logits (L1.H1, L2.H0)
    _plant_rmsnorm_decoy(layers[0], basis, basis.e_decoy1, ballast_norm=30.0, rng=rng)
    _plant_cue_reader_head(layers[1], 0, basis, logit_amp=4.2)
    _plant_fixed_token_head(layers[1], 1, basis, token_idx=6, logit_amp=2.6)
    _plant_fixed_token_head(layers[2], 0, basis, token_idx=8, logit_amp=2.6)
    _add_background_activity(layers, basis, rng, active_heads={(1, 0), (1, 1), (2, 0)}, active_mlps={0})

    model = SyntheticTransformer(layers, basis.e_logit.T)
    _calibrate_mlp_output_norm(model, x_in, layer_idx=0, target_norm=36.0)
    _calibrate_unembedding(model, x_in, basis, target_logit_val=4.4)
    model.reset_counters()
    meta = {
        "archetype": "rmsnorm_scale_decoy",
        "decoy_components": ["L0.MLP"],
        "ground_truth_pairs": [],
        "classes": classes.tolist(),
    }
    return model, x_in, basis, meta


def build_archetype_dormant_hydra(
    seed: int,
) -> Tuple[SyntheticTransformer, np.ndarray, SubspaceBasis, Dict]:
    """Archetype (b): Dormant Hydra backup (L1.H1 -> L3.MLP) + RMSNorm decoy L0.MLP + distractor L2.H2."""
    rng = np.random.default_rng(seed)
    basis = SubspaceBasis(random_orthogonal_basis(rng, D_MODEL))
    x_in, classes, _ = build_prompt_batch(basis, rng)
    layers = _empty_layers(d_ff=24)

    _plant_rmsnorm_decoy(layers[0], basis, basis.e_decoy1, ballast_norm=30.0, rng=rng)
    # Primary Hydra head L1.H1 writes target logit + suppression tag
    _plant_cue_reader_head(layers[1], 1, basis, logit_amp=4.8, tag_vec=basis.v_sup_hydra, tag_amp=3.5)
    # Two no-backup active distractors with moderate P_frozen (~0.25)
    _plant_fixed_token_head(layers[1], 0, basis, token_idx=6, logit_amp=2.9)
    _plant_fixed_token_head(layers[2], 2, basis, token_idx=8, logit_amp=3.0)
    _add_background_activity(layers, basis, rng, active_heads={(1, 0), (1, 1), (2, 2)}, active_mlps={0, 3})

    model = SyntheticTransformer(layers, basis.e_logit.T)
    _calibrate_mlp_output_norm(model, x_in, layer_idx=0, target_norm=36.0)
    _plant_dormant_hydra_mlp(
        model, x_in, mlp_layer=3, src_name="L1.H1", basis=basis, tag_vec=basis.v_sup_hydra, restore_scale=0.96
    )
    _calibrate_unembedding(model, x_in, basis, target_logit_val=4.6)
    model.reset_counters()
    meta = {
        "archetype": "dormant_hydra_backup",
        "decoy_components": ["L0.MLP"],
        "ground_truth_pairs": [("L1.H1", "L3.MLP")],
        "classes": classes.tolist(),
    }
    return model, x_in, basis, meta


def build_archetype_anti_canceling(
    seed: int,
) -> Tuple[SyntheticTransformer, np.ndarray, SubspaceBasis, Dict]:
    """Archetype (c): Anti-canceling pair (L1.H2, L1.H3) -> L3.H0.Q + constructive control (L2.H0, L2.H1)."""
    rng = np.random.default_rng(seed)
    basis = SubspaceBasis(random_orthogonal_basis(rng, D_MODEL))
    x_in, classes, _ = build_prompt_batch(basis, rng)
    layers = _empty_layers(d_ff=24)

    _plant_rmsnorm_decoy(layers[0], basis, basis.e_decoy1, ballast_norm=30.0, rng=rng)
    # Constructive control pair L2.H0, L2.H1 provides the clean answer logit
    _plant_constructive_control_pair(layers, basis, rng, layer_idx=2, h_a=0, h_b=1, logit_amp=2.6)
    _plant_fixed_token_head(layers[1], 0, basis, token_idx=6, logit_amp=2.8)
    _plant_fixed_token_head(layers[2], 2, basis, token_idx=8, logit_amp=2.8)
    # Anti-canceling pair L1.H2, L1.H3 -> L3.H0.Q
    _plant_anti_canceling_circuit(
        layers,
        basis,
        rng,
        src_layer=1,
        h_a=2,
        h_b=3,
        reader_layer=3,
        h_target=0,
        write_amp=5.2,
        poison_amp=22.0,
    )
    _add_background_activity(
        layers,
        basis,
        rng,
        active_heads={(1, 0), (1, 2), (1, 3), (2, 0), (2, 1), (2, 2), (3, 0)},
        active_mlps={0},
    )

    model = SyntheticTransformer(layers, basis.e_logit.T)
    _calibrate_mlp_output_norm(model, x_in, layer_idx=0, target_norm=36.0)
    _calibrate_unembedding(model, x_in, basis, target_logit_val=4.5)
    model.reset_counters()
    meta = {
        "archetype": "anti_canceling_pair",
        "decoy_components": ["L0.MLP"],
        "ground_truth_pairs": [("L1.H2", "L1.H3")],
        "reader_head": "L3.H0",
        "constructive_pair": ("L2.H0", "L2.H1"),
        "classes": classes.tolist(),
    }
    return model, x_in, basis, meta


def build_archetype_late_mlp_variant(
    seed: int,
    variant: str,
) -> Tuple[SyntheticTransformer, np.ndarray, SubspaceBasis, Dict]:
    """Archetype (d): Identical upstream network with `selective`, `universal`, or `hybrid_50_50` L4.MLP."""
    rng = np.random.default_rng(seed)
    basis = SubspaceBasis(random_orthogonal_basis(rng, D_MODEL))
    x_in, classes, _ = build_prompt_batch(basis, rng)
    layers = _empty_layers(d_ff=24)

    # Mild ballast anchor so residual norm stays well-conditioned under equal-L2 perturbations
    _plant_rmsnorm_decoy(layers[0], basis, basis.e_decoy1, ballast_norm=18.0, rng=rng)
    # Base answer head L1.H0 supplies half the target logit (so weakened leader remains positive!)
    _plant_cue_reader_head(layers[1], 0, basis, logit_amp=2.6)
    # Targeted upstream source L2.H0 supplies the other half + specific subspace tag v_tag_late
    _plant_cue_reader_head(layers[2], 0, basis, logit_amp=2.6, tag_vec=basis.v_tag_late, tag_amp=2.2)
    # Non-target distractor logits so weakened answer creates clear KL damage
    _plant_fixed_token_head(layers[1], 1, basis, token_idx=6, logit_amp=3.1)
    _plant_fixed_token_head(layers[2], 2, basis, token_idx=8, logit_amp=3.1)
    _add_background_activity(
        layers, basis, rng, active_heads={(1, 0), (1, 1), (2, 0), (2, 2)}, active_mlps={0, 4}
    )

    model = SyntheticTransformer(layers, basis.e_logit.T)
    _calibrate_mlp_output_norm(model, x_in, layer_idx=0, target_norm=20.0)
    _plant_universal_or_hybrid_late_mlp(
        model,
        x_in,
        mlp_layer=4,
        src_name="L2.H0",
        basis=basis,
        tag_vec=basis.v_tag_late,
        variant=variant,
        restore_scale=0.96,
    )
    _calibrate_unembedding(model, x_in, basis, target_logit_val=5.2)
    model.reset_counters()
    meta = {
        "archetype": f"late_mlp_{variant}",
        "variant": variant,
        "upstream_source": "L2.H0",
        "late_mlp": "L4.MLP",
        "classes": classes.tolist(),
    }
    return model, x_in, basis, meta


def build_unified_multicircuit_network(
    seed: int,
) -> Tuple[SyntheticTransformer, np.ndarray, SubspaceBasis, Dict]:
    """Unified M = 25 multi-circuit network for 4-algorithm seed-selection benchmark.

    Planted circuits coexisting in ONE Transformer:
      - Decoys: L0.MLP (large RMSNorm ballast), L1.MLP (medium RMSNorm ballast)
      - Ground-truth pair 1: (L1.H1, L3.MLP) -> dormant_hydra_backup
      - Ground-truth pair 2: (L1.H2, L1.H3) -> anti_canceling_pair (via L3.H0.Q)
      - Ground-truth pair 3: (L2.H0, L4.MLP) -> selective_subspace_repair late MLP
      - No-backup active distractors: L1.H0 (token 6), L2.H2 (token 8)
    """
    rng = np.random.default_rng(seed)
    basis = SubspaceBasis(random_orthogonal_basis(rng, D_MODEL))
    x_in, classes, _ = build_prompt_batch(basis, rng)
    layers = _empty_layers(d_ff=24)

    # Two RMSNorm scale decoys (strictly orthogonal to all functional subspaces)
    _plant_rmsnorm_decoy(layers[0], basis, basis.e_decoy1, ballast_norm=34.0, rng=rng)
    _plant_rmsnorm_decoy(layers[1], basis, basis.e_decoy2, ballast_norm=14.0, rng=rng)

    # Circuit 1: Dormant Hydra primary L1.H1 -> L3.MLP
    _plant_cue_reader_head(layers[1], 1, basis, logit_amp=3.4, tag_vec=basis.v_sup_hydra, tag_amp=3.0)
    # Circuit 3: Selective late-MLP primary L2.H0 -> L4.MLP
    _plant_cue_reader_head(layers[2], 0, basis, logit_amp=3.0, tag_vec=basis.v_tag_late, tag_amp=2.6)

    # Circuit 2: Anti-canceling pair (L1.H2, L1.H3) -> L3.H0.Q
    _plant_anti_canceling_circuit(
        layers,
        basis,
        rng,
        src_layer=1,
        h_a=2,
        h_b=3,
        reader_layer=3,
        h_target=0,
        write_amp=5.0,
        poison_amp=26.0,
    )

    # Two no-backup active distractors with moderate P_frozen (~0.25) > Hydra single P_frozen (~0.01)
    _plant_fixed_token_head(layers[1], 0, basis, token_idx=6, logit_amp=3.9)
    _plant_fixed_token_head(layers[2], 2, basis, token_idx=8, logit_amp=4.0)

    _add_background_activity(
        layers,
        basis,
        rng,
        active_heads={(1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (2, 2), (3, 0)},
        active_mlps={0, 1, 3, 4},
    )

    model = SyntheticTransformer(layers, basis.e_logit.T)
    _calibrate_mlp_output_norm(model, x_in, layer_idx=0, target_norm=38.0)
    _calibrate_mlp_output_norm(model, x_in, layer_idx=1, target_norm=13.5)

    # Calibrate L3.MLP (Hydra backup for L1.H1) and L4.MLP (selective backup for L2.H0)
    _plant_dormant_hydra_mlp(
        model, x_in, mlp_layer=3, src_name="L1.H1", basis=basis, tag_vec=basis.v_sup_hydra, restore_scale=0.96
    )
    _plant_dormant_hydra_mlp(
        model, x_in, mlp_layer=4, src_name="L2.H0", basis=basis, tag_vec=basis.v_tag_late, restore_scale=0.96
    )
    _calibrate_unembedding(model, x_in, basis, target_logit_val=5.4)
    model.reset_counters()

    meta = {
        "archetype": "unified_multicircuit",
        "decoy_components": ["L0.MLP", "L1.MLP"],
        "ground_truth_pairs": [
            ("L1.H1", "L3.MLP"),
            ("L1.H2", "L1.H3"),
            ("L2.H0", "L4.MLP"),
        ],
        "distractor_components": ["L1.H0", "L2.H2"],
        "reader_head": "L3.H0",
        "classes": classes.tolist(),
    }
    return model, x_in, basis, meta


# ---------------------------------------------------------------------------
# 4 Backup Seed-Selection Algorithms + O(M^2) Oracle
# ---------------------------------------------------------------------------

@dataclass
class AlgoResult:
    name: str
    ranked_pairs: List[Tuple[str, str]]
    pair_scores: Dict[Tuple[str, str], float]
    forward_passes: int
    backward_passes: int
    stage1_top_pairs: Optional[List[Tuple[str, str]]] = None
    verified_details: Dict[Tuple[str, str], Dict[str, float]] = field(default_factory=dict)


def run_algo_naive_single_kl(
    model: SyntheticTransformer, x_in: np.ndarray
) -> AlgoResult:
    """Algorithm 1: Naive single-ablation |Delta KL| seed ranking (1 + M passes)."""
    model.reset_counters()
    clean = model.forward(x_in)
    single_kl: Dict[str, float] = {}
    for m in model.names:
        c = model.forward(x_in, ablate=[m])
        single_kl[m] = kl_divergence(clean.logits, c.logits)

    pairs = all_candidate_pairs(model.names)
    scores = {p: single_kl[p[0]] + single_kl[p[1]] for p in pairs}
    ranked = sorted(pairs, key=lambda p: (-scores[p], p))
    return AlgoResult(
        name="naive_single_kl",
        ranked_pairs=ranked,
        pair_scores=scores,
        forward_passes=model.forward_passes,
        backward_passes=model.backward_passes,
    )


def run_algo_write_l2_norm(
    model: SyntheticTransformer, x_in: np.ndarray
) -> AlgoResult:
    """Algorithm 2: Clean write L2 norm ranking (1 pass)."""
    model.reset_counters()
    clean = model.forward(x_in)
    norms: Dict[str, float] = {}
    for m in model.names:
        norms[m] = float(np.mean(np.linalg.norm(clean.comp_outputs[m][:, -1, :], axis=-1)))

    pairs = all_candidate_pairs(model.names)
    scores = {p: norms[p[0]] + norms[p[1]] for p in pairs}
    ranked = sorted(pairs, key=lambda p: (-scores[p], p))
    return AlgoResult(
        name="write_l2_norm",
        ranked_pairs=ranked,
        pair_scores=scores,
        forward_passes=model.forward_passes,
        backward_passes=model.backward_passes,
    )


def run_algo_frozen_scale_p_filter(
    model: SyntheticTransformer, x_in: np.ndarray
) -> AlgoResult:
    """Algorithm 3: Frozen-RMSNorm single-ablation P_frozen ranking (1 + M passes)."""
    model.reset_counters()
    clean = model.forward(x_in)
    p_frozen: Dict[str, float] = {}
    for m in model.names:
        c = model.forward(x_in, ablate=[m], freeze_rmsnorm=True, clean_cache=clean)
        p_frozen[m] = kl_divergence(clean.logits, c.logits)

    pairs = all_candidate_pairs(model.names)
    scores = {p: p_frozen[p[0]] + p_frozen[p[1]] for p in pairs}
    ranked = sorted(pairs, key=lambda p: (-scores[p], p))
    return AlgoResult(
        name="frozen_scale_p_filter",
        ranked_pairs=ranked,
        pair_scores=scores,
        forward_passes=model.forward_passes,
        backward_passes=model.backward_passes,
    )


class _ReversePair:
    """Order wrapper so a min-heap evicts lexicographically larger pairs on exact score ties."""

    __slots__ = ("pair",)

    def __init__(self, pair: Tuple[str, str]) -> None:
        self.pair = pair

    def __lt__(self, other: "_ReversePair") -> bool:
        return self.pair > other.pair

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ReversePair) and self.pair == other.pair


def _heap_push_topk(
    heap: List[Tuple[float, _ReversePair, Tuple[str, str]]],
    score: float,
    pair: Tuple[str, str],
    k_cap: int,
) -> None:
    item = (float(score), _ReversePair(pair), pair)
    if len(heap) < k_cap:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)


def run_algo_two_stage_p_plus_jacobian_cosine(
    model: SyntheticTransformer,
    x_in: np.ndarray,
    k_verify: int = 6,
) -> AlgoResult:
    """Algorithm 4: 2-stage O(M) forward passes & O(M + k_verify) streaming heap memory.

    Stage 1: 1 clean fwd + 1 analytical frozen-RMSNorm backward + M frozen-RMSNorm single ablations.
             Reactions Delta u_D^(S) are scored streamingly inside each single ablation and never
             retained across ablations; bounded top-k_verify min-heaps avoid O(M^2) pair storage.
    Stage 2: Verify only top k_verify candidate pairs with exact frozen-scale 2x2 decomposition.
    """
    k_cap = max(1, int(k_verify))
    model.reset_counters()
    clean = model.forward(x_in)
    jacs = model.backward_logit_jacobians(clean, freeze_rmsnorm=True)

    # Precompute O(M) clean linearized logit contributions delta_m = sum_t J_m * u_m^clean (B, V)
    clean_delta_z: Dict[str, np.ndarray] = {}
    last_writes: Dict[str, np.ndarray] = {}
    for m in model.names:
        clean_delta_z[m] = np.einsum("bvtd,btd->bv", jacs[m], clean.comp_outputs[m])
        last_writes[m] = clean.comp_outputs[m][:, -1, :]

    # Stage 1: M frozen-RMSNorm single ablations with streaming Hydra & anti-cancellation top-K heaps
    p_frozen: Dict[str, float] = {}
    hydra_heap: List[Tuple[float, _ReversePair, Tuple[str, str]]] = []
    anti_heap: List[Tuple[float, _ReversePair, Tuple[str, str]]] = []
    for idx_s, src in enumerate(model.names):
        c_s = model.forward(x_in, ablate=[src], freeze_rmsnorm=True, clean_cache=clean)
        p_s = kl_divergence(clean.logits, c_s.logits)
        p_frozen[src] = p_s
        st_s = component_stage(src)

        # Stream downstream Hydra scores immediately inside this ablation (zero O(M^2) reaction dict!)
        for dst in model.names[idx_s + 1 :]:
            s_hydra = 0.0
            if component_stage(dst) > st_s:
                delta_u = c_s.comp_outputs[dst] - clean.comp_outputs[dst]
                delta_react_z = np.einsum("bvtd,btd->bv", jacs[dst], delta_u)
                cov, cos_f = fisher_cov_and_cos(clean.probs, clean_delta_z[src], delta_react_z)
                if cov > 0.0 and cos_f > 0.0:
                    s_hydra = cov * cos_f
            _heap_push_topk(hydra_heap, s_hydra, (src, dst), k_cap)

        # Stream anti-cancellation scores against all earlier components (both p_frozen now known)
        u_s = last_writes[src]
        for prev in model.names[:idx_s]:
            w_cos = cosine_sim(last_writes[prev], u_s)
            s_anti = (w_cos * w_cos) * min(p_frozen[prev], p_s) if w_cos < 0.0 else 0.0
            _heap_push_topk(anti_heap, s_anti, (prev, src), k_cap)

    # Merge <= 2 * k_verify heap survivors (exact top-k_verify of max(s_hydra, s_anti))
    cand_scores: Dict[Tuple[str, str], float] = {}
    for sc, _, pair in hydra_heap:
        prev_sc = cand_scores.get(pair, -1.0)
        if sc > prev_sc:
            cand_scores[pair] = sc
    for sc, _, pair in anti_heap:
        prev_sc = cand_scores.get(pair, -1.0)
        if sc > prev_sc:
            cand_scores[pair] = sc
    # Ensure exact max(s_hydra, s_anti) for every survivor even if only one heap kept it
    for pair in list(cand_scores.keys()):
        a, b = pair
        w_cos = cosine_sim(last_writes[a], last_writes[b])
        s_anti = (w_cos * w_cos) * min(p_frozen[a], p_frozen[b]) if w_cos < 0.0 else 0.0
        if s_anti > cand_scores[pair]:
            cand_scores[pair] = s_anti

    shortlist = sorted(cand_scores.keys(), key=lambda p: (-cand_scores[p], p))[:k_cap]

    # Stage 2: Exact frozen-scale 2x2 decomposition ONLY on top k_verify pairs
    verified_details: Dict[Tuple[str, str], Dict[str, float]] = {}
    stage2_scores: Dict[Tuple[str, str], float] = {}

    for a, b in shortlist:
        dec = compute_pair_decomposition(
            model,
            x_in,
            clean,
            src=a,
            dst=b,
            freeze_rmsnorm=True,
            f10_cached=p_frozen[a],
            f01_cached=p_frozen[b],
        )
        w_cos = cosine_sim(last_writes[a], last_writes[b])
        dec["write_cos"] = w_cos
        verified_details[(a, b)] = dec

        # Unified verified circuit score: positive backup synergy I > 0 OR anti-cancellation (cos <= -0.5, cancel < 0.5)
        backup_score = max(0.0, dec["I"])
        anti_score = (
            max(0.0, -dec["I"])
            if (w_cos <= -0.50 and dec["cancel_ratio"] < 0.50)
            else 0.0
        )
        stage2_scores[(a, b)] = max(backup_score, anti_score)

    shortlist_sorted = sorted(shortlist, key=lambda p: (-stage2_scores[p], -cand_scores[p], p))
    final_scores = {p: stage2_scores[p] for p in shortlist_sorted}

    return AlgoResult(
        name="two_stage_p_plus_jacobian_cosine",
        ranked_pairs=shortlist_sorted,
        pair_scores=final_scores,
        forward_passes=model.forward_passes,
        backward_passes=model.backward_passes,
        stage1_top_pairs=shortlist,
        verified_details=verified_details,
    )


def run_oracle_bruteforce_ipr(
    model: SyntheticTransformer, x_in: np.ndarray
) -> AlgoResult:
    """Reference O(M^2) brute-force oracle computing exact frozen-scale I, P, R for all 300 pairs."""
    model.reset_counters()
    clean = model.forward(x_in)
    p_frozen: Dict[str, float] = {}
    for m in model.names:
        c = model.forward(x_in, ablate=[m], freeze_rmsnorm=True, clean_cache=clean)
        p_frozen[m] = kl_divergence(clean.logits, c.logits)

    pairs = all_candidate_pairs(model.names)
    scores: Dict[Tuple[str, str], float] = {}
    details: Dict[Tuple[str, str], Dict[str, float]] = {}
    for a, b in pairs:
        dec = compute_pair_decomposition(
            model,
            x_in,
            clean,
            src=a,
            dst=b,
            freeze_rmsnorm=True,
            f10_cached=p_frozen[a],
            f01_cached=p_frozen[b],
        )
        w_cos = cosine_sim(clean.comp_outputs[a][:, -1, :], clean.comp_outputs[b][:, -1, :])
        dec["write_cos"] = w_cos
        details[(a, b)] = dec
        backup_score = max(0.0, dec["I"])
        anti_score = (
            max(0.0, -dec["I"])
            if (w_cos <= -0.50 and dec["cancel_ratio"] < 0.50)
            else 0.0
        )
        scores[(a, b)] = max(backup_score, anti_score)

    ranked = sorted(pairs, key=lambda p: (-scores[p], p))
    return AlgoResult(
        name="bruteforce_oracle_ipr",
        ranked_pairs=ranked,
        pair_scores=scores,
        forward_passes=model.forward_passes,
        backward_passes=model.backward_passes,
        verified_details=details,
    )


# ---------------------------------------------------------------------------
# Evaluation Routines for Q1, Q2, Q3
# ---------------------------------------------------------------------------

def evaluate_seed_selection_metrics(
    result: AlgoResult,
    ground_truth_pairs: Sequence[Tuple[str, str]],
    decoy_components: Sequence[str],
    order_map: Dict[str, int],
) -> Dict[str, float]:
    gt_set = {canonical_pair(a, b, order_map) for a, b in ground_truth_pairs}
    decoy_set = set(decoy_components)
    top1 = result.ranked_pairs[0]
    top3 = result.ranked_pairs[:3]

    top1_hit = 1.0 if top1 in gt_set else 0.0
    if len(gt_set) > 0:
        top3_recall = sum(1.0 for p in top3 if p in gt_set) / float(len(gt_set))
    else:
        top3_recall = 0.0

    top1_decoy = 1.0 if (top1[0] in decoy_set or top1[1] in decoy_set) else 0.0
    top3_decoy_frac = sum(
        1.0 for p in top3 if (p[0] in decoy_set or p[1] in decoy_set)
    ) / 3.0

    return {
        "top1_hit": top1_hit,
        "top3_recall": top3_recall,
        "top1_decoy_false_selection": top1_decoy,
        "top3_decoy_fraction": top3_decoy_frac,
        "forward_passes": float(result.forward_passes),
        "backward_passes": float(result.backward_passes),
    }


def evaluate_archetype_rmsnorm_decoy(seed: int) -> Dict:
    model, x_in, _, meta = build_archetype_rmsnorm_decoy(seed)
    clean = model.forward(x_in, count_pass=False)
    decoy = "L0.MLP"

    c_norm = model.forward(x_in, ablate=[decoy], freeze_rmsnorm=False, count_pass=False)
    kl_norm = kl_divergence(clean.logits, c_norm.logits)

    c_frz = model.forward(
        x_in, ablate=[decoy], freeze_rmsnorm=True, clean_cache=clean, count_pass=False
    )
    p_frozen = kl_divergence(clean.logits, c_frz.logits)
    rho_scale = 1.0 - (p_frozen / (kl_norm + 1e-12))
    write_norm = float(np.mean(np.linalg.norm(clean.comp_outputs[decoy][:, -1, :], axis=-1)))

    # Check maximum frozen-scale interaction |I_frozen(decoy, D)| across all downstream D
    max_abs_i_frozen = 0.0
    max_abs_r_frozen = 0.0
    for dst in model.names:
        if component_stage(dst) > component_stage(decoy):
            dec = compute_pair_decomposition(
                model, x_in, clean, src=decoy, dst=dst, freeze_rmsnorm=True, f10_cached=p_frozen
            )
            max_abs_i_frozen = max(max_abs_i_frozen, abs(dec["I"]))
            max_abs_r_frozen = max(max_abs_r_frozen, abs(dec["R"]))

    algo_metrics: Dict[str, Dict[str, float]] = {}
    for fn in (
        run_algo_naive_single_kl,
        run_algo_write_l2_norm,
        run_algo_frozen_scale_p_filter,
        run_algo_two_stage_p_plus_jacobian_cosine,
    ):
        res = fn(model, x_in)
        algo_metrics[res.name] = evaluate_seed_selection_metrics(
            res, meta["ground_truth_pairs"], meta["decoy_components"], model.order_map
        )

    return {
        "seed": seed,
        "kl_normal": kl_norm,
        "p_frozen": p_frozen,
        "rho_scale": rho_scale,
        "write_norm": write_norm,
        "max_abs_I_frozen": max_abs_i_frozen,
        "max_abs_R_frozen": max_abs_r_frozen,
        "algorithms": algo_metrics,
    }


def evaluate_archetype_dormant_hydra(seed: int) -> Dict:
    model, x_in, _, meta = build_archetype_dormant_hydra(seed)
    clean = model.forward(x_in, count_pass=False)
    src, dst = "L1.H1", "L3.MLP"

    dec_norm = compute_pair_decomposition(model, x_in, clean, src=src, dst=dst, freeze_rmsnorm=False)
    dec_frz = compute_pair_decomposition(model, x_in, clean, src=src, dst=dst, freeze_rmsnorm=True)
    active_share = dec_norm["R"] / (dec_norm["I"] + 1e-12)
    dormant_norm_clean = float(np.mean(np.linalg.norm(clean.comp_outputs[dst][:, -1, :], axis=-1)))
    c_src_off = model.forward(x_in, ablate=[src], freeze_rmsnorm=True, clean_cache=clean, count_pass=False)
    awake_norm_ablate = float(np.mean(np.linalg.norm(c_src_off.comp_outputs[dst][:, -1, :], axis=-1)))

    algo_metrics: Dict[str, Dict[str, float]] = {}
    for fn in (
        run_algo_naive_single_kl,
        run_algo_write_l2_norm,
        run_algo_frozen_scale_p_filter,
        run_algo_two_stage_p_plus_jacobian_cosine,
    ):
        res = fn(model, x_in)
        algo_metrics[res.name] = evaluate_seed_selection_metrics(
            res, meta["ground_truth_pairs"], meta["decoy_components"], model.order_map
        )

    return {
        "seed": seed,
        "decomp_normal": dec_norm,
        "decomp_frozen": dec_frz,
        "active_share_R_over_I": active_share,
        "dormant_norm_clean": dormant_norm_clean,
        "awake_norm_ablate": awake_norm_ablate,
        "algorithms": algo_metrics,
    }


def evaluate_archetype_anti_canceling(seed: int) -> Dict:
    model, x_in, _, meta = build_archetype_anti_canceling(seed)
    clean = model.forward(x_in, count_pass=False)
    h_a, h_b = "L1.H2", "L1.H3"
    reader = meta["reader_head"]
    ctrl_a, ctrl_b = meta["constructive_pair"]

    write_cos = cosine_sim(clean.comp_outputs[h_a][:, -1, :], clean.comp_outputs[h_b][:, -1, :])

    # Measure downstream reader Query shift Delta Q_{L3.H0} under single ablations
    c_a = model.forward(x_in, ablate=[h_a], freeze_rmsnorm=False, count_pass=False)
    c_b = model.forward(x_in, ablate=[h_b], freeze_rmsnorm=False, count_pass=False)
    dq_a = c_a.head_q[reader][:, -1, :] - clean.head_q[reader][:, -1, :]
    dq_b = c_b.head_q[reader][:, -1, :] - clean.head_q[reader][:, -1, :]
    reader_q_cos = cosine_sim(dq_a, dq_b)

    dec_anti_norm = compute_pair_decomposition(model, x_in, clean, src=h_a, dst=h_b, freeze_rmsnorm=False)
    dec_anti_frz = compute_pair_decomposition(model, x_in, clean, src=h_a, dst=h_b, freeze_rmsnorm=True)

    # Causal mediation test: freeze reader head during single ablations of h_a and h_b
    c_a_med = model.forward(
        x_in, ablate=[h_a], freeze_components=[reader], freeze_rmsnorm=False, clean_cache=clean, count_pass=False
    )
    c_b_med = model.forward(
        x_in, ablate=[h_b], freeze_components=[reader], freeze_rmsnorm=False, clean_cache=clean, count_pass=False
    )
    kl_a_med = kl_divergence(clean.logits, c_a_med.logits)
    kl_b_med = kl_divergence(clean.logits, c_b_med.logits)
    mediation_drop = 1.0 - (kl_a_med + kl_b_med) / (dec_anti_norm["f10"] + dec_anti_norm["f01"] + 1e-12)

    # Positive control: constructive pair
    ctrl_cos = cosine_sim(clean.comp_outputs[ctrl_a][:, -1, :], clean.comp_outputs[ctrl_b][:, -1, :])
    dec_ctrl = compute_pair_decomposition(model, x_in, clean, src=ctrl_a, dst=ctrl_b, freeze_rmsnorm=False)

    algo_metrics: Dict[str, Dict[str, float]] = {}
    for fn in (
        run_algo_naive_single_kl,
        run_algo_write_l2_norm,
        run_algo_frozen_scale_p_filter,
        run_algo_two_stage_p_plus_jacobian_cosine,
    ):
        res = fn(model, x_in)
        algo_metrics[res.name] = evaluate_seed_selection_metrics(
            res, meta["ground_truth_pairs"], meta["decoy_components"], model.order_map
        )

    return {
        "seed": seed,
        "write_cos": write_cos,
        "reader_q_cos": reader_q_cos,
        "decomp_normal": dec_anti_norm,
        "decomp_frozen": dec_anti_frz,
        "kl_a_reader_frozen": kl_a_med,
        "kl_b_reader_frozen": kl_b_med,
        "mediation_drop": mediation_drop,
        "constructive_write_cos": ctrl_cos,
        "constructive_cancel_ratio": dec_ctrl["cancel_ratio"],
        "constructive_I": dec_ctrl["I"],
        "algorithms": algo_metrics,
    }


def classify_late_mlp_selectivity(
    rec_targeted: float,
    rec_rand_orth: float,
    s_sel: float,
    rho_sel: float,
) -> str:
    """Apply pre-registered Q3 decision thresholds (including 'nierozstrzygnięte')."""
    if rec_targeted < 0.30:
        return "nierozstrzygnięte"
    if rec_targeted >= 0.65 and rec_rand_orth <= 0.15 and s_sel >= 0.50 and rho_sel <= 0.25:
        return "selective_subspace_repair"
    if rec_targeted >= 0.65 and rec_rand_orth >= 0.65 and abs(s_sel) <= 0.15 and rho_sel >= 0.80:
        return "universal_sharpening"
    return "nierozstrzygnięte"


def evaluate_late_mlp_variant(
    seed: int,
    variant: str,
    n_rand_dirs: int = 8,
) -> Dict:
    """Evaluate Q3 paired equal-L2-norm targeted vs random-orthogonal perturbation recovery."""
    model, x_in, basis, meta = build_archetype_late_mlp_variant(seed, variant=variant)
    clean = model.forward(x_in, count_pass=False)
    src = meta["upstream_source"]  # L2.H0
    late_mlp = meta["late_mlp"]  # L4.MLP

    # Measure exact targeted perturbation at pre_L4.MLP caused by ablating L2.H0 (frozen RMSNorm)
    ab_src = model.forward(x_in, ablate=[src], freeze_rmsnorm=True, clean_cache=clean, count_pass=False)
    delta_targeted = np.zeros_like(x_in)
    delta_targeted[:, -1, :] = ab_src.pre_mlp_x[4][:, -1, :] - clean.pre_mlp_x[4][:, -1, :]

    # Decompose delta_targeted into logit-subspace projection + orthogonal remainder
    e_logit = basis.e_logit  # (64, 16)
    proj_logit = (delta_targeted[:, -1, :] @ e_logit) @ e_logit.T  # (B, 64)
    rem_targeted = delta_targeted[:, -1, :] - proj_logit
    rem_norms = np.linalg.norm(rem_targeted, axis=-1, keepdims=True)  # (B, 1)
    targeted_norms = np.linalg.norm(delta_targeted[:, -1, :], axis=-1)  # (B,)

    # Generate n_rand_dirs random perturbations strictly in E_bg matching exact L2 norm per prompt!
    rng_pert = np.random.default_rng(seed * 1009 + 17)
    rand_perturbs: List[np.ndarray] = []
    max_rel_norm_diff = 0.0
    for _ in range(n_rand_dirs):
        coeffs = rng_pert.standard_normal((x_in.shape[0], basis.e_bg.shape[1]))
        r_vec = coeffs @ basis.e_bg.T  # strictly orthogonal to E_logit, E_sup, E_const, E_cue, etc.
        r_unit = r_vec / np.linalg.norm(r_vec, axis=-1, keepdims=True)
        d_rand = np.zeros_like(x_in)
        d_rand[:, -1, :] = proj_logit + rem_norms * r_unit
        rand_norms = np.linalg.norm(d_rand[:, -1, :], axis=-1)
        rel_diff = float(np.max(np.abs(rand_norms - targeted_norms) / np.maximum(targeted_norms, 1e-12)))
        max_rel_norm_diff = max(max_rel_norm_diff, rel_diff)
        rand_perturbs.append(d_rand)

    def _eval_mode(freeze_rms: bool) -> Dict[str, float]:
        # Targeted perturbation with L4.MLP frozen vs free
        c_t_frz = model.forward(
            x_in,
            freeze_components=[late_mlp],
            freeze_rmsnorm=freeze_rms,
            clean_cache=clean,
            residual_perturb={"pre_L4.MLP": delta_targeted},
            count_pass=False,
        )
        c_t_free = model.forward(
            x_in,
            freeze_rmsnorm=freeze_rms,
            clean_cache=clean,
            residual_perturb={"pre_L4.MLP": delta_targeted},
            count_pass=False,
        )
        kl_t_frz = kl_divergence(clean.logits, c_t_frz.logits)
        kl_t_free = kl_divergence(clean.logits, c_t_free.logits)
        rec_t = (kl_t_frz - kl_t_free) / max(kl_t_frz, 1e-12)

        recs_r: List[float] = []
        kls_r_frz: List[float] = []
        kls_r_free: List[float] = []
        for d_rand in rand_perturbs:
            c_r_frz = model.forward(
                x_in,
                freeze_components=[late_mlp],
                freeze_rmsnorm=freeze_rms,
                clean_cache=clean,
                residual_perturb={"pre_L4.MLP": d_rand},
                count_pass=False,
            )
            c_r_free = model.forward(
                x_in,
                freeze_rmsnorm=freeze_rms,
                clean_cache=clean,
                residual_perturb={"pre_L4.MLP": d_rand},
                count_pass=False,
            )
            kl_rf = kl_divergence(clean.logits, c_r_frz.logits)
            kl_rfree = kl_divergence(clean.logits, c_r_free.logits)
            kls_r_frz.append(kl_rf)
            kls_r_free.append(kl_rfree)
            recs_r.append((kl_rf - kl_rfree) / max(kl_rf, 1e-12))

        rec_r_mean = float(np.mean(recs_r))
        kl_r_frz_mean = float(np.mean(kls_r_frz))
        s_sel = rec_t - rec_r_mean
        rho_sel = rec_r_mean / max(rec_t, 1e-12)
        baseline_kl_rel_diff = abs(kl_t_frz - kl_r_frz_mean) / max(kl_t_frz, 1e-12)
        verdict = classify_late_mlp_selectivity(rec_t, rec_r_mean, s_sel, rho_sel)
        return {
            "kl_targeted_frozen": kl_t_frz,
            "kl_targeted_free": kl_t_free,
            "rec_targeted": rec_t,
            "kl_rand_orth_frozen": kl_r_frz_mean,
            "kl_rand_orth_free": float(np.mean(kls_r_free)),
            "rec_rand_orth": rec_r_mean,
            "s_sel": s_sel,
            "rho_sel": rho_sel,
            "baseline_kl_rel_diff": baseline_kl_rel_diff,
            "verdict": verdict,
        }

    # Also compute exact 2x2 decomposition of (L2.H0, L4.MLP)
    dec_pair = compute_pair_decomposition(model, x_in, clean, src=src, dst=late_mlp, freeze_rmsnorm=False)

    return {
        "seed": seed,
        "variant": variant,
        "max_rel_l2_norm_diff": max_rel_norm_diff,
        "normal_rmsnorm": _eval_mode(freeze_rms=False),
        "frozen_rmsnorm": _eval_mode(freeze_rms=True),
        "pair_decomp_normal": dec_pair,
    }


def evaluate_unified_multicircuit(seed: int, run_oracle: bool = True) -> Dict:
    model, x_in, _, meta = build_unified_multicircuit_network(seed)
    clean = model.forward(x_in, count_pass=False)

    # Record per-pair exact ground-truth diagnostics
    gt_diagnostics: Dict[str, Dict[str, float]] = {}
    for a, b in meta["ground_truth_pairs"]:
        dec = compute_pair_decomposition(model, x_in, clean, src=a, dst=b, freeze_rmsnorm=True)
        dec["write_cos"] = cosine_sim(clean.comp_outputs[a][:, -1, :], clean.comp_outputs[b][:, -1, :])
        gt_diagnostics[f"{a}__{b}"] = dec

    algos = [
        run_algo_naive_single_kl,
        run_algo_write_l2_norm,
        run_algo_frozen_scale_p_filter,
        run_algo_two_stage_p_plus_jacobian_cosine,
    ]
    if run_oracle:
        algos.append(run_oracle_bruteforce_ipr)

    algo_out: Dict[str, Dict] = {}
    for fn in algos:
        res = fn(model, x_in)
        metrics = evaluate_seed_selection_metrics(
            res, meta["ground_truth_pairs"], meta["decoy_components"], model.order_map
        )
        metrics["top3_pairs"] = [list(p) for p in res.ranked_pairs[:3]]
        if res.stage1_top_pairs is not None:
            gt_set = {canonical_pair(a, b, model.order_map) for a, b in meta["ground_truth_pairs"]}
            metrics["stage1_top3_recall"] = sum(
                1.0 for p in res.stage1_top_pairs[:3] if p in gt_set
            ) / float(len(gt_set))
            metrics["stage1_top6_recall"] = sum(
                1.0 for p in res.stage1_top_pairs[:6] if p in gt_set
            ) / float(len(gt_set))
        algo_out[res.name] = metrics

    return {
        "seed": seed,
        "ground_truth_diagnostics": gt_diagnostics,
        "algorithms": algo_out,
    }


# ---------------------------------------------------------------------------
# Bootstrap & Wilson Confidence Intervals
# ---------------------------------------------------------------------------

def bootstrap_mean_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    seed: int = 20270399,
) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    if len(arr) <= 1 or std_v == 0.0:
        return {
            "mean": mean_v,
            "std": std_v,
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "ci95_low": mean_v,
            "ci95_high": mean_v,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": mean_v,
        "std": std_v,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> Dict[str, float]:
    if total == 0:
        return {"rate": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    p = successes / float(total)
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return {
        "rate": p,
        "ci95_low": max(0.0, center - half),
        "ci95_high": min(1.0, center + half),
    }


# ---------------------------------------------------------------------------
# Full 30-Seed Benchmark Orchestrator
# ---------------------------------------------------------------------------

def run_full_benchmark(
    n_seeds: int = DEFAULT_N_SEEDS,
    seed_start: int = DEFAULT_SEED_START,
    run_oracle_all_seeds: bool = True,
) -> Dict:
    seeds = [seed_start + i for i in range(n_seeds)]

    rows_decoy = [evaluate_archetype_rmsnorm_decoy(s) for s in seeds]
    rows_hydra = [evaluate_archetype_dormant_hydra(s) for s in seeds]
    rows_anti = [evaluate_archetype_anti_canceling(s) for s in seeds]
    rows_mlp_sel = [evaluate_late_mlp_variant(s, variant="selective") for s in seeds]
    rows_mlp_uni = [evaluate_late_mlp_variant(s, variant="universal") for s in seeds]
    rows_mlp_hyb = [evaluate_late_mlp_variant(s, variant="hybrid_50_50") for s in seeds]
    rows_unified = [
        evaluate_unified_multicircuit(s, run_oracle=run_oracle_all_seeds) for s in seeds
    ]

    # Aggregate summaries
    def _agg_algos(rows: List[Dict], algo_names: Sequence[str]) -> Dict[str, Dict]:
        out: Dict[str, Dict] = {}
        for aname in algo_names:
            t1 = [r["algorithms"][aname]["top1_hit"] for r in rows]
            t3 = [r["algorithms"][aname]["top3_recall"] for r in rows]
            d1 = [r["algorithms"][aname]["top1_decoy_false_selection"] for r in rows]
            d3 = [r["algorithms"][aname]["top3_decoy_fraction"] for r in rows]
            fwd = [r["algorithms"][aname]["forward_passes"] for r in rows]
            bwd = [r["algorithms"][aname]["backward_passes"] for r in rows]
            entry = {
                "top1_hit": bootstrap_mean_ci(t1),
                "top1_hit_wilson": wilson_ci(int(round(sum(t1))), len(t1)),
                "top3_recall": bootstrap_mean_ci(t3),
                "top1_decoy_rate": bootstrap_mean_ci(d1),
                "top1_decoy_wilson": wilson_ci(int(round(sum(d1))), len(d1)),
                "top3_decoy_fraction": bootstrap_mean_ci(d3),
                "forward_passes": bootstrap_mean_ci(fwd),
                "backward_passes": bootstrap_mean_ci(bwd),
            }
            if "stage1_top3_recall" in rows[0]["algorithms"][aname]:
                entry["stage1_top3_recall"] = bootstrap_mean_ci(
                    [r["algorithms"][aname]["stage1_top3_recall"] for r in rows]
                )
                entry["stage1_top6_recall"] = bootstrap_mean_ci(
                    [r["algorithms"][aname]["stage1_top6_recall"] for r in rows]
                )
            out[aname] = entry
        return out

    four_algos = [
        "naive_single_kl",
        "write_l2_norm",
        "frozen_scale_p_filter",
        "two_stage_p_plus_jacobian_cosine",
    ]
    five_algos = four_algos + (["bruteforce_oracle_ipr"] if run_oracle_all_seeds else [])

    # Paired recall difference CI: two_stage vs frozen_scale_p_filter on unified benchmark
    diff_t3 = [
        r["algorithms"]["two_stage_p_plus_jacobian_cosine"]["top3_recall"]
        - r["algorithms"]["frozen_scale_p_filter"]["top3_recall"]
        for r in rows_unified
    ]
    unified_agg = _agg_algos(rows_unified, five_algos)

    summary = {
        "config": {
            "n_seeds": n_seeds,
            "seed_start": seed_start,
            "seed_end": seeds[-1],
            "n_layers": N_LAYERS,
            "n_heads": N_HEADS,
            "n_components": N_LAYERS * (N_HEADS + 1),
            "n_candidate_pairs": (N_LAYERS * (N_HEADS + 1)) * (N_LAYERS * (N_HEADS + 1) - 1) // 2,
            "d_model": D_MODEL,
            "d_head": D_HEAD,
            "vocab_size": V_VOCAB,
            "seq_len": SEQ_LEN,
            "batch_size": BATCH_SIZE,
            "dtype": "float64",
        },
        "archetype_a_rmsnorm_scale_decoy": {
            "kl_normal": bootstrap_mean_ci([r["kl_normal"] for r in rows_decoy]),
            "p_frozen": bootstrap_mean_ci([r["p_frozen"] for r in rows_decoy]),
            "rho_scale": bootstrap_mean_ci([r["rho_scale"] for r in rows_decoy]),
            "write_norm": bootstrap_mean_ci([r["write_norm"] for r in rows_decoy]),
            "max_abs_I_frozen": bootstrap_mean_ci([r["max_abs_I_frozen"] for r in rows_decoy]),
            "max_abs_R_frozen": bootstrap_mean_ci([r["max_abs_R_frozen"] for r in rows_decoy]),
            "algorithms": _agg_algos(rows_decoy, four_algos),
        },
        "archetype_b_dormant_hydra_backup": {
            "f10_single_S": bootstrap_mean_ci([r["decomp_normal"]["f10"] for r in rows_hydra]),
            "f01_single_D": bootstrap_mean_ci([r["decomp_normal"]["f01"] for r in rows_hydra]),
            "f11_joint_SD": bootstrap_mean_ci([r["decomp_normal"]["f11"] for r in rows_hydra]),
            "I_normal": bootstrap_mean_ci([r["decomp_normal"]["I"] for r in rows_hydra]),
            "P_normal": bootstrap_mean_ci([r["decomp_normal"]["P"] for r in rows_hydra]),
            "R_normal": bootstrap_mean_ci([r["decomp_normal"]["R"] for r in rows_hydra]),
            "active_share_R_over_I": bootstrap_mean_ci([r["active_share_R_over_I"] for r in rows_hydra]),
            "dormant_norm_clean": bootstrap_mean_ci([r["dormant_norm_clean"] for r in rows_hydra]),
            "awake_norm_ablate": bootstrap_mean_ci([r["awake_norm_ablate"] for r in rows_hydra]),
            "algorithms": _agg_algos(rows_hydra, four_algos),
        },
        "archetype_c_anti_canceling_pair": {
            "write_cos": bootstrap_mean_ci([r["write_cos"] for r in rows_anti]),
            "reader_q_cos": bootstrap_mean_ci([r["reader_q_cos"] for r in rows_anti]),
            "kl_single_a": bootstrap_mean_ci([r["decomp_normal"]["f10"] for r in rows_anti]),
            "kl_single_b": bootstrap_mean_ci([r["decomp_normal"]["f01"] for r in rows_anti]),
            "kl_joint_ab": bootstrap_mean_ci([r["decomp_normal"]["f11"] for r in rows_anti]),
            "cancel_ratio": bootstrap_mean_ci([r["decomp_normal"]["cancel_ratio"] for r in rows_anti]),
            "I_normal": bootstrap_mean_ci([r["decomp_normal"]["I"] for r in rows_anti]),
            "mediation_drop": bootstrap_mean_ci([r["mediation_drop"] for r in rows_anti]),
            "constructive_write_cos": bootstrap_mean_ci([r["constructive_write_cos"] for r in rows_anti]),
            "constructive_cancel_ratio": bootstrap_mean_ci([r["constructive_cancel_ratio"] for r in rows_anti]),
            "algorithms": _agg_algos(rows_anti, four_algos),
        },
        "archetype_d_late_mlp": {
            variant_name: {
                "max_rel_l2_norm_diff": float(max(r["max_rel_l2_norm_diff"] for r in v_rows)),
                "normal_rmsnorm": {
                    "rec_targeted": bootstrap_mean_ci([r["normal_rmsnorm"]["rec_targeted"] for r in v_rows]),
                    "rec_rand_orth": bootstrap_mean_ci([r["normal_rmsnorm"]["rec_rand_orth"] for r in v_rows]),
                    "s_sel": bootstrap_mean_ci([r["normal_rmsnorm"]["s_sel"] for r in v_rows]),
                    "rho_sel": bootstrap_mean_ci([r["normal_rmsnorm"]["rho_sel"] for r in v_rows]),
                    "baseline_kl_rel_diff": bootstrap_mean_ci(
                        [r["normal_rmsnorm"]["baseline_kl_rel_diff"] for r in v_rows]
                    ),
                    "verdict_counts": {
                        v: sum(1 for r in v_rows if r["normal_rmsnorm"]["verdict"] == v)
                        for v in ("selective_subspace_repair", "universal_sharpening", "nierozstrzygnięte")
                    },
                },
                "frozen_rmsnorm": {
                    "rec_targeted": bootstrap_mean_ci([r["frozen_rmsnorm"]["rec_targeted"] for r in v_rows]),
                    "rec_rand_orth": bootstrap_mean_ci([r["frozen_rmsnorm"]["rec_rand_orth"] for r in v_rows]),
                    "s_sel": bootstrap_mean_ci([r["frozen_rmsnorm"]["s_sel"] for r in v_rows]),
                    "rho_sel": bootstrap_mean_ci([r["frozen_rmsnorm"]["rho_sel"] for r in v_rows]),
                    "baseline_kl_rel_diff": bootstrap_mean_ci(
                        [r["frozen_rmsnorm"]["baseline_kl_rel_diff"] for r in v_rows]
                    ),
                    "verdict_counts": {
                        v: sum(1 for r in v_rows if r["frozen_rmsnorm"]["verdict"] == v)
                        for v in ("selective_subspace_repair", "universal_sharpening", "nierozstrzygnięte")
                    },
                },
            }
            for variant_name, v_rows in (
                ("selective", rows_mlp_sel),
                ("universal", rows_mlp_uni),
                ("hybrid_50_50", rows_mlp_hyb),
            )
        },
        "unified_multicircuit_benchmark": {
            "algorithms": unified_agg,
            "paired_diff_top3_two_stage_minus_frozen_p": bootstrap_mean_ci(diff_t3),
            "speedup_vs_oracle_fwd": (
                unified_agg["bruteforce_oracle_ipr"]["forward_passes"]["mean"]
                / unified_agg["two_stage_p_plus_jacobian_cosine"]["forward_passes"]["mean"]
                if run_oracle_all_seeds
                else None
            ),
        },
    }

    # Pre-registered verdict evaluator
    verdicts = evaluate_preregistered_verdicts(summary)

    return {
        "summary": summary,
        "verdicts": verdicts,
        "per_seed": {
            "archetype_a_rmsnorm_scale_decoy": rows_decoy,
            "archetype_b_dormant_hydra_backup": rows_hydra,
            "archetype_c_anti_canceling_pair": rows_anti,
            "archetype_d_late_mlp_selective": rows_mlp_sel,
            "archetype_d_late_mlp_universal": rows_mlp_uni,
            "archetype_d_late_mlp_hybrid_50_50": rows_mlp_hyb,
            "unified_multicircuit_benchmark": rows_unified,
        },
    }


def evaluate_preregistered_verdicts(summary: Dict) -> Dict[str, str]:
    """Evaluate exact pre-registered thresholds from PLAN_ZAPAS_I_OBWODY.md."""
    a = summary["archetype_a_rmsnorm_scale_decoy"]
    b = summary["archetype_b_dormant_hydra_backup"]
    c = summary["archetype_c_anti_canceling_pair"]
    d = summary["archetype_d_late_mlp"]
    u = summary["unified_multicircuit_benchmark"]

    # Q1a: Decoy resistance — evaluate ALL 4 methods x BOTH datasets (a, u) with 95% Wilson CI rules.
    # Under PLAN_ZAPAS_I_OBWODY.md §4.2, any 95% CI crossing a threshold yields NIEROZSTRZYGNIĘTE
    # (e.g. 0/30 has Wilson 95% CI [0.0%, 11.35%], crossing the 5% threshold at N = 30).
    decoy_sig_ok = (
        a["kl_normal"]["ci95_low"] >= 0.50
        and a["p_frozen"]["ci95_high"] <= 0.02
        and a["rho_scale"]["ci95_low"] >= 0.95
        and a["max_abs_I_frozen"]["ci95_high"] <= 0.02
    )
    naive_rates = [
        ds["algorithms"][m]["top1_decoy_wilson"]
        for ds in (a, u)
        for m in ("naive_single_kl", "write_l2_norm")
    ]
    safe_rates = [
        ds["algorithms"][m]["top1_decoy_wilson"]
        for ds in (a, u)
        for m in ("frozen_scale_p_filter", "two_stage_p_plus_jacobian_cosine")
    ]
    # Refutation requires the ENTIRE 95% Wilson CI to clear the 0.20 threshold
    # (boundary equality ci95_low == 0.20 for safe methods or ci95_high == 0.20 for naive
    # methods counts as OBALONE; intervals straddling 0.20 such as 6/30 [0.0951, 0.3731]
    # yield NIEROZSTRZYGNIĘTE).
    q1a_refuted = (
        any(r["ci95_low"] >= 0.20 for r in safe_rates)
        or any(r["ci95_high"] <= 0.20 for r in naive_rates)
    )
    q1a_confirmed = (
        decoy_sig_ok
        and all(r["rate"] >= 0.80 and r["ci95_low"] >= 0.80 for r in naive_rates)
        and all(r["rate"] <= 0.05 and r["ci95_high"] <= 0.05 for r in safe_rates)
    )
    if q1a_refuted:
        v_q1a = "OBALONE"
    elif q1a_confirmed:
        v_q1a = "POTWIERDZONE"
    else:
        v_q1a = "NIEROZSTRZYGNIĘTE"

    # Q1b: Two-stage recall, explicit 95% CI disjointness vs frozen_P, and >= 8x forward-pass reduction
    ts_u = u["algorithms"]["two_stage_p_plus_jacobian_cosine"]
    fp_u = u["algorithms"]["frozen_scale_p_filter"]
    diff_ci = u["paired_diff_top3_two_stage_minus_frozen_p"]
    oracle_u = u["algorithms"].get("bruteforce_oracle_ipr")
    fwd_ratio = (
        oracle_u["forward_passes"]["mean"] / max(ts_u["forward_passes"]["mean"], 1e-12)
        if oracle_u is not None
        else u.get("speedup_vs_oracle_fwd")
    )
    fwd_ratio_ok = fwd_ratio is not None and float(fwd_ratio) >= 8.0
    ci_disjoint_ok = ts_u["top3_recall"]["ci95_low"] > fp_u["top3_recall"]["ci95_high"]
    hydra_ok = (
        b["R_normal"]["ci95_low"] >= 0.70
        and b["active_share_R_over_I"]["ci95_low"] >= 0.80
        and b["algorithms"]["two_stage_p_plus_jacobian_cosine"]["top1_hit"]["mean"] >= 0.90
    )
    budget_ok = ts_u["forward_passes"]["max"] <= 45.0
    if (
        budget_ok
        and fwd_ratio_ok
        and ci_disjoint_ok
        and hydra_ok
        and ts_u["top1_hit"]["mean"] >= 0.90
        and ts_u["top3_recall"]["mean"] >= 0.90
        and ts_u["top3_recall"]["ci95_low"] >= 0.90
        and fp_u["top3_recall"]["mean"] <= 0.50
        and fp_u["top3_recall"]["ci95_high"] <= 0.50
        and diff_ci["ci95_low"] > 0.20
    ):
        v_q1b = "POTWIERDZONE"
    elif (
        ts_u["top3_recall"]["mean"] < 0.70
        or ts_u["top3_recall"]["mean"] <= fp_u["top3_recall"]["mean"]
        or not budget_ok
    ):
        v_q1b = "OBALONE"
    else:
        v_q1b = "NIEROZSTRZYGNIĘTE"

    # Q2: Anti-canceling pair
    if (
        c["write_cos"]["ci95_high"] <= -0.95
        and c["reader_q_cos"]["ci95_high"] <= -0.95
        and c["kl_single_a"]["mean"] >= 0.50
        and c["kl_single_b"]["mean"] >= 0.50
        and c["cancel_ratio"]["ci95_high"] < 0.15
        and c["I_normal"]["mean"] < -0.80
        and c["mediation_drop"]["ci95_low"] >= 0.85
        and c["constructive_write_cos"]["mean"] >= 0.90
        and c["constructive_cancel_ratio"]["mean"] > 1.00
    ):
        v_q2 = "POTWIERDZONE"
    elif (
        c["write_cos"]["mean"] > -0.80
        or c["cancel_ratio"]["ci95_low"] >= 0.30
        or c["mediation_drop"]["mean"] < 0.50
    ):
        v_q2 = "OBALONE"
    else:
        v_q2 = "NIEROZSTRZYGNIĘTE"

    # Q3: Selective vs universal late MLP (+ hybrid calibration control)
    sel_n = d["selective"]["normal_rmsnorm"]
    sel_f = d["selective"]["frozen_rmsnorm"]
    uni_n = d["universal"]["normal_rmsnorm"]
    uni_f = d["universal"]["frozen_rmsnorm"]
    hyb_n = d["hybrid_50_50"]["normal_rmsnorm"]
    hyb_f = d["hybrid_50_50"]["frozen_rmsnorm"]

    norm_eq_ok = (
        d["selective"]["max_rel_l2_norm_diff"] < 1e-12
        and d["universal"]["max_rel_l2_norm_diff"] < 1e-12
        and sel_n["baseline_kl_rel_diff"]["max"] < 0.10
        and uni_n["baseline_kl_rel_diff"]["max"] < 0.10
    )
    sel_ok = all(
        m["rec_targeted"]["mean"] >= 0.65
        and m["rec_rand_orth"]["mean"] <= 0.15
        and m["s_sel"]["ci95_low"] >= 0.50
        and m["rho_sel"]["mean"] <= 0.25
        for m in (sel_n, sel_f)
    )
    uni_ok = all(
        m["rec_targeted"]["mean"] >= 0.65
        and m["rec_rand_orth"]["mean"] >= 0.65
        and m["s_sel"]["ci95_low"] >= -0.15
        and m["s_sel"]["ci95_high"] <= 0.15
        and m["rho_sel"]["mean"] >= 0.80
        for m in (uni_n, uni_f)
    )
    hyb_inconclusive_ok = (
        hyb_n["verdict_counts"]["nierozstrzygnięte"] == summary["config"]["n_seeds"]
        and hyb_f["verdict_counts"]["nierozstrzygnięte"] == summary["config"]["n_seeds"]
    )
    if norm_eq_ok and sel_ok and uni_ok and hyb_inconclusive_ok:
        v_q3 = "POTWIERDZONE"
    elif (sel_n["s_sel"]["mean"] < uni_n["s_sel"]["mean"]) or not hyb_inconclusive_ok:
        v_q3 = "OBALONE"
    else:
        v_q3 = "NIEROZSTRZYGNIĘTE"

    return {
        "Q1a_decoy_resistance": v_q1a,
        "Q1b_two_stage_om_recall": v_q1b,
        "Q2_anti_canceling_pair": v_q2,
        "Q3_selective_vs_universal_late_mlp": v_q3,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 3 synthetic circuits & backup-search benchmark.")
    parser.add_argument("--seeds", type=int, default=DEFAULT_N_SEEDS)
    parser.add_argument("--seed-start", type=int, default=DEFAULT_SEED_START)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    results = run_full_benchmark(
        n_seeds=args.seeds,
        seed_start=args.seed_start,
        run_oracle_all_seeds=True,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(results, indent=2, ensure_ascii=False)
    payload_bytes = payload.encode("utf-8")
    args.output.write_bytes(payload_bytes)
    digest = hashlib.sha256(payload_bytes).hexdigest()
    print(f"Saved {args.output} ({len(payload_bytes)} bytes, SHA-256={digest})")
    print("Verdicts:", json.dumps(results["verdicts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
