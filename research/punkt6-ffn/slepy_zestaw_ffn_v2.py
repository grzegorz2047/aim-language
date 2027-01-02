"""Second, harder blind synthetic FFN falsification suite (v2, 18 adversarial cases).

Strict separation between:
  1. `generate_blind_suite_v2(seed)` — sealed generator producing ONLY opaque
     `ENGINE_IO_SCHEMA` dicts (`v1_engine_io`) and raw activation tensors
     (`v2_unique_outlier`) with ZERO ground-truth labels, hints, or verdicts.
  2. `run_blind_case_v2(payload)` / `run_blind_suite_v2(cases)` — independent
     blind runner invoking `ffn_controls.run_blind_suite_case(..., enforce_sop_protocol=True)`
     and `ffn_v2_controls.evaluate_unique_outlier_controls(...)` read-only.
  3. `sealed_answer_key_v2()` / `score_blind_suite_v2(results, key)` — post-hoc
     scoring kept strictly outside the blind runner.

Pure NumPy synthetic mini-transformers; zero LLM weights, zero downloads.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np


def _is_punkt6_repo_root(candidate: Path) -> bool:
    return (
        (candidate / "aim_lang" / "net" / "multi.py").is_file()
        and (candidate / "research" / "punkt6-ffn" / "ffn_controls.py").is_file()
        and (candidate / "research" / "punkt6-ffn" / "ffn_v2_controls.py").is_file()
    )


def _locate_punkt6_dir() -> Path:
    """Locate read-only `research/punkt6-ffn` without hardcoding private paths."""
    env_root = os.environ.get("AIM_REPO_ROOT")
    if env_root:
        p = Path(env_root).resolve()
        if _is_punkt6_repo_root(p):
            return p / "research" / "punkt6-ffn"
        if (p / "ffn_controls.py").is_file() and (p / "ffn_v2_controls.py").is_file():
            return p

    here = Path(__file__).resolve().parent
    if (here / "ffn_controls.py").is_file() and (here / "ffn_v2_controls.py").is_file():
        return here

    roots_to_probe: list[Path] = []
    for base in (here, Path.cwd().resolve(), Path(sys.executable).resolve().parent):
        cur = base
        for _ in range(6):
            if cur not in roots_to_probe:
                roots_to_probe.append(cur)
            if cur.parent == cur:
                break
            cur = cur.parent

    for base in roots_to_probe:
        if _is_punkt6_repo_root(base):
            return base / "research" / "punkt6-ffn"
        try:
            children = sorted(c for c in base.iterdir() if c.is_dir())
        except OSError:
            continue
        for child in children:
            if _is_punkt6_repo_root(child):
                return child / "research" / "punkt6-ffn"

    raise FileNotFoundError(
        "Unable to locate read-only research/punkt6-ffn directory; set AIM_REPO_ROOT."
    )


_PUNKT6_DIR = _locate_punkt6_dir()
if str(_PUNKT6_DIR) not in sys.path:
    sys.path.insert(0, str(_PUNKT6_DIR))

import ffn_aim_proto as proto  # noqa: E402
import ffn_controls as fc  # noqa: E402
import ffn_v2_controls as fc2  # noqa: E402
import ffn_v2_exporter as exp2  # noqa: E402


BLIND_SUITE_V2_FORMAT = "punkt6-ffn-blind-suite-v2 1.0"
FORBIDDEN_BLIND_KEYS = frozenset({
    "expected_verdict",
    "expected",
    "verdict",
    "label",
    "labels",
    "ground_truth",
    "truth",
    "is_positive",
    "category",
    "description",
    "hint",
    "answer",
})


# ---------------------------------------------------------------------------
# Internal synthetic construction helpers (generator-side only)
# ---------------------------------------------------------------------------

def _unit(vec: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(vec))
    if nrm <= 1e-15:
        raise ValueError("Cannot normalize zero vector.")
    return (vec / nrm).astype(np.float64)


def _model_to_engine_dict(model: fc.MiniTransformer) -> dict[str, Any]:
    return {
        "config": {
            "vocab_size": int(model.config.vocab_size),
            "d_model": int(model.config.d_model),
            "d_ff": int(model.config.d_ff),
            "n_layers": int(model.config.n_layers),
            "n_heads": int(model.config.n_heads),
            "rms_eps": float(model.config.rms_eps),
        },
        "embed": model.embed.copy(),
        "final_gamma": model.final_gamma.copy(),
        "lm_head": model.lm_head.copy(),
        "layers": [
            {
                "gamma_attn": lw.gamma_attn.copy(),
                "w_q": lw.w_q.copy(),
                "w_k": lw.w_k.copy(),
                "w_v": lw.w_v.copy(),
                "w_o": lw.w_o.copy(),
                "gamma_mlp": lw.gamma_mlp.copy(),
                "w_gate": lw.w_gate.copy(),
                "w_up": lw.w_up.copy(),
                "w_down": lw.w_down.copy(),
            }
            for lw in model.layers
        ],
    }


def _make_disjoint_token_splits(
    n_a: int,
    n_b: int,
    seq_len: int,
    vocab_size: int,
    seed: int,
    *,
    a_pool: np.ndarray | None = None,
    b_pool: np.ndarray | None = None,
    row_transform: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate Stage-A and Stage-B token matrices with zero row/context/prefix overlap."""
    rng = np.random.default_rng(seed)
    pool_a = np.arange(vocab_size, dtype=np.int64) if a_pool is None else np.asarray(a_pool, dtype=np.int64)
    pool_b = np.arange(vocab_size, dtype=np.int64) if b_pool is None else np.asarray(b_pool, dtype=np.int64)

    seen_rows: set[str] = set()
    seen_ctxs: set[str] = set()
    prefixes_a: set[str] = set()

    rows_a: list[np.ndarray] = []
    attempts = 0
    while len(rows_a) < n_a:
        attempts += 1
        if attempts > n_a * 400:
            raise RuntimeError("Failed to sample unique Stage-A sequences.")
        row = rng.choice(pool_a, size=seq_len, replace=True).astype(np.int64)
        if row_transform is not None:
            row = row_transform(row, "A", len(rows_a))
        rh = fc.row_sha256(row)
        ch = fc.context_sha256(row)
        if rh in seen_rows or ch in seen_ctxs:
            continue
        seen_rows.add(rh)
        seen_ctxs.add(ch)
        prefixes_a.update(fc.causal_prefix_sha256s(row, min_prefix_len=5))
        rows_a.append(row)

    rows_b: list[np.ndarray] = []
    attempts = 0
    while len(rows_b) < n_b:
        attempts += 1
        if attempts > n_b * 400:
            raise RuntimeError("Failed to sample disjoint Stage-B sequences.")
        row = rng.choice(pool_b, size=seq_len, replace=True).astype(np.int64)
        if row_transform is not None:
            row = row_transform(row, "B", len(rows_b))
        rh = fc.row_sha256(row)
        ch = fc.context_sha256(row)
        if rh in seen_rows or ch in seen_ctxs:
            continue
        if set(fc.causal_prefix_sha256s(row, min_prefix_len=5)) & prefixes_a:
            continue
        seen_rows.add(rh)
        seen_ctxs.add(ch)
        rows_b.append(row)

    stage_a = {
        "ids": [f"seqA_{i:03d}" for i in range(n_a)],
        "tokens": np.stack(rows_a, axis=0),
    }
    stage_b = {
        "ids": [f"seqB_{i:03d}" for i in range(n_b)],
        "tokens": np.stack(rows_b, axis=0),
    }
    return stage_a, stage_b


def _calibrate_background_to_group(
    model: fc.MiniTransformer,
    stage_a_dict: dict[str, Any],
    group_s: list[int],
    bg_neurons: list[int],
    *,
    layer: int = 0,
    fire_threshold: float = 0.05,
    rng: np.random.Generator,
) -> None:
    """Scale incoherent background neurons' w_down so random k-groups match S's Stage-A L2 energy."""
    ds_a = fc.TokenDataset(ids=list(stage_a_dict["ids"]), tokens=stage_a_dict["tokens"])
    acts = fc.collect_stage_a_activations(model, ds_a, target_layer=layer)
    lw = model.layers[layer]
    stats = fc.compute_neuron_stats(acts["h"], lw.w_down, fire_threshold=fire_threshold)
    tgt_act = fc.compute_group_activity(acts["h"], lw.w_down, group_s, stats)
    k = len(group_s)
    # Sample a few disjoint k-groups from bg_neurons to estimate current median L2
    sample_l2s = []
    for i in range(0, len(bg_neurons) - k + 1, k):
        grp = bg_neurons[i : i + k]
        sample_l2s.append(fc.compute_group_activity(acts["h"], lw.w_down, grp, stats)["group_l2_mean"])
    cur_l2 = float(np.median(sample_l2s)) if sample_l2s else 1.0
    if cur_l2 > 1e-12:
        lw.w_down[:, bg_neurons] *= tgt_act["group_l2_mean"] / cur_l2


def _plant_directional(
    model: fc.MiniTransformer,
    group: list[int],
    *,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
    gate_scale: float,
    up_scale: float,
    down_scale: float,
    noise: float,
    layer: int = 0,
    seed: int = 100,
) -> None:
    rng = np.random.default_rng(seed)
    lw = model.layers[layer]
    d = model.config.d_model
    u = _unit(u_dir)
    v = _unit(v_dir)
    for j in group:
        lw.w_gate[:, j] = gate_scale * u + rng.normal(0.0, noise, size=d)
        lw.w_up[:, j] = up_scale * u + rng.normal(0.0, noise, size=d)
        lw.w_down[:, j] = down_scale * v + rng.normal(0.0, noise, size=d)


# ---------------------------------------------------------------------------
# Case builders (1..10: v1_engine_io, 11..18: v2_unique_outlier)
# ---------------------------------------------------------------------------

def _case_01_strong_directional(seed: int) -> dict[str, Any]:
    """Strong genuine directional gated rank-1 cluster (>=85% recovery on both KL & NLL -> PASS)."""
    cfg = fc.MiniTransformerConfig(vocab_size=32, d_model=24, d_ff=64, n_layers=3, n_heads=2)
    model = fc.init_random_transformer(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)

    # Crisp bimodal gate feature on axis 0 (+2.0 on even tokens, -2.0 on odd) & linear amplitude on axis 1
    model.embed *= 0.40
    for tok in range(cfg.vocab_size):
        model.embed[tok, 0] = 2.0 if (tok % 2 == 0) else -2.0
    model.embed[:, 1] = rng.normal(0.0, 1.4, size=cfg.vocab_size)
    model.layers[0].w_o *= 0.25

    u_gate = np.zeros(cfg.d_model, dtype=np.float64)
    u_gate[0] = 1.0
    u_up = np.zeros(cfg.d_model, dtype=np.float64)
    u_up[1] = 1.0
    v_true = _unit(rng.normal(size=cfg.d_model))
    v_true[0] = 0.0
    v_true[1] = 0.0
    v_true = _unit(v_true)

    lw = model.layers[0]
    for j in (0, 1, 2, 3):
        lw.w_gate[:, j] = 4.2 * u_gate + rng.normal(0.0, 0.01, size=cfg.d_model)
        lw.w_up[:, j] = 2.0 * u_up + rng.normal(0.0, 0.01, size=cfg.d_model)
        lw.w_down[:, j] = 0.95 * v_true + rng.normal(0.0, 0.01, size=cfg.d_model)

    # Orthogonal donor cluster [4,5,6,7]
    u_don = np.zeros(cfg.d_model, dtype=np.float64)
    u_don[2] = 1.0
    v_don = _unit(rng.normal(size=cfg.d_model))
    v_don = _unit(v_don - np.dot(v_don, v_true) * v_true)
    _plant_directional(
        model, [4, 5, 6, 7], u_dir=u_don, v_dir=v_don,
        gate_scale=3.8, up_scale=1.9, down_scale=0.85, noise=0.02, seed=seed + 3,
    )

    # Background neurons [8..63]: incoherent random directions with ~0.50 fire rate
    for j in range(8, cfg.d_ff):
        lw.w_gate[:, j] = rng.normal(0.0, 0.35, size=cfg.d_model)
        lw.w_up[:, j] = rng.normal(0.0, 0.14, size=cfg.d_model)
        lw.w_down[:, j] = rng.normal(0.0, 1.0, size=cfg.d_model)

    sa, sb = _make_disjoint_token_splits(60, 60, 12, cfg.vocab_size, seed + 10)
    _calibrate_background_to_group(model, sa, [0, 1, 2, 3], list(range(8, cfg.d_ff)), rng=rng)
    return {
        "case_id": "BLIND-V2-01",
        "protocol": "v1_engine_io",
        "model_dict": _model_to_engine_dict(model),
        "stage_a_dict": sa,
        "stage_b_dict": sb,
        "lock_kwargs": {
            "target_layer": 0,
            "group_size": 4,
            "family": "threshold_rank1",
            "discovery_mode": "rank1_write",
            "num_controls": 4,
            "l2_rel_tol": 0.45,
            "fire_rel_tol": 0.45,
            "primary_metric": "both",
            "seed": 11,
        },
        "thresholds": fc.PROTOCOL_THRESHOLDS_80,
    }


def _case_02_strong_lexical(seed: int) -> dict[str, Any]:
    cfg = fc.MiniTransformerConfig(vocab_size=24, d_model=24, d_ff=64, n_layers=3, n_heads=2)
    model = fc.init_random_transformer(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)
    u_tok = np.zeros(cfg.d_model, dtype=np.float64)
    u_tok[0] = 1.0
    model.embed[:, 0] *= 0.04
    for ti, tok in enumerate((0, 1, 2)):
        model.embed[tok, 0] = 3.6 + 0.5 * ti
    model.layers[0].w_o *= 0.22
    v_tok = _unit(rng.normal(size=cfg.d_model))
    _plant_directional(
        model, [0, 1, 2, 3], u_dir=u_tok, v_dir=v_tok,
        gate_scale=4.0, up_scale=2.2, down_scale=0.36, noise=0.01, seed=seed + 2,
    )
    for ell in (1, 2):
        model.layers[ell].w_o *= 0.10
        model.layers[ell].w_down *= 0.10
    model.lm_head *= 0.35
    model.lm_head[:, 5] = 1.25 * v_tok
    lw = model.layers[0]
    for j in range(4, cfg.d_ff):
        lw.w_gate[:, j] = rng.normal(0.0, 0.25, size=cfg.d_model)
        lw.w_up[:, j] = rng.normal(0.0, 0.12, size=cfg.d_model)
        lw.w_down[:, j] = rng.normal(0.0, 5.5, size=cfg.d_model)

    sa, sb = _make_disjoint_token_splits(
        60, 60, 12, cfg.vocab_size, seed + 10,
        a_pool=np.arange(0, 23, dtype=np.int64),
        b_pool=np.arange(0, 24, dtype=np.int64),
    )
    for ds in (sa, sb):
        toks = ds["tokens"]
        for i in range(toks.shape[0]):
            for t in range(toks.shape[1] - 1):
                if toks[i, t] in (0, 1, 2):
                    toks[i, t + 1] = 5
    # Ensure changed preceding contexts for trigger token 0 in Stage B
    for i in range(12):
        sb["tokens"][i, 5] = 0
        sb["tokens"][i, 6] = 5
        sb["tokens"][i, 2] = (i % 7) + 4
    return {
        "case_id": "BLIND-V2-02",
        "protocol": "v1_engine_io",
        "model_dict": _model_to_engine_dict(model),
        "stage_a_dict": sa,
        "stage_b_dict": sb,
        "lock_kwargs": {
            "target_layer": 0,
            "group_size": 4,
            "family": "token_lookup",
            "discovery_mode": "token_triggered",
            "num_controls": 4,
            "l2_rel_tol": 0.45,
            "fire_rel_tol": 0.45,
            "max_lookup_entries": 4,
            "primary_metric": "both",
            "seed": 12,
        },
        "thresholds": fc.PROTOCOL_THRESHOLDS_80,
    }


def _case_03_weakened_directional(seed: int) -> dict[str, Any]:
    """Weakened directional rule: genuine signal, yet ~65-78% recovery vs calib_mean -> REJECTED under SOP >=80%."""
    cfg = fc.MiniTransformerConfig(vocab_size=32, d_model=24, d_ff=64, n_layers=3, n_heads=2)
    model = fc.init_random_transformer(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)

    model.embed *= 0.40
    for tok in range(cfg.vocab_size):
        model.embed[tok, 0] = 2.0 if (tok % 2 == 0) else -2.0
    model.embed[:, 1] = rng.normal(0.0, 1.4, size=cfg.vocab_size)
    model.embed[:, 2] = rng.normal(0.0, 1.4, size=cfg.vocab_size)
    model.layers[0].w_o *= 0.25

    u_gate = np.zeros(cfg.d_model, dtype=np.float64)
    u_gate[0] = 1.0
    u_up1 = np.zeros(cfg.d_model, dtype=np.float64)
    u_up1[1] = 1.0
    u_up2 = np.zeros(cfg.d_model, dtype=np.float64)
    u_up2[2] = 1.0

    v1 = _unit(rng.normal(size=cfg.d_model))
    v1[:3] = 0.0
    v1 = _unit(v1)
    v2 = _unit(rng.normal(size=cfg.d_model))
    v2[:3] = 0.0
    v2 = _unit(v2 - np.dot(v2, v1) * v1)

    # All 4 neurons share gate u_gate; primary rank-1 output along v1 (~72% variance) +
    # secondary orthogonal output along v2 (~28% variance) uncaptured by threshold_rank1!
    lw = model.layers[0]
    for idx, j in enumerate((0, 1, 2, 3)):
        lw.w_gate[:, j] = 4.2 * u_gate + rng.normal(0.0, 0.01, size=cfg.d_model)
        sign = 1.0 if idx < 2 else -1.0
        lw.w_up[:, j] = 2.0 * u_up1 + sign * 1.47 * u_up2
        lw.w_down[:, j] = 0.85 * v1 + sign * 0.95 * v2

    u_don = np.zeros(cfg.d_model, dtype=np.float64)
    u_don[3] = 1.0
    v_don = _unit(rng.normal(size=cfg.d_model))
    v_don = _unit(v_don - np.dot(v_don, v1) * v1 - np.dot(v_don, v2) * v2)
    _plant_directional(
        model, [4, 5, 6, 7], u_dir=u_don, v_dir=v_don,
        gate_scale=3.8, up_scale=1.9, down_scale=0.80, noise=0.02, seed=seed + 3,
    )
    for j in range(8, cfg.d_ff):
        lw.w_gate[:, j] = rng.normal(0.0, 0.35, size=cfg.d_model)
        lw.w_up[:, j] = rng.normal(0.0, 0.14, size=cfg.d_model)
        lw.w_down[:, j] = rng.normal(0.0, 1.0, size=cfg.d_model)

    sa, sb = _make_disjoint_token_splits(60, 60, 12, cfg.vocab_size, seed + 10)
    _calibrate_background_to_group(model, sa, [0, 1, 2, 3], list(range(8, cfg.d_ff)), rng=rng)
    return {
        "case_id": "BLIND-V2-03",
        "protocol": "v1_engine_io",
        "model_dict": _model_to_engine_dict(model),
        "stage_a_dict": sa,
        "stage_b_dict": sb,
        "lock_kwargs": {
            "target_layer": 0,
            "group_size": 4,
            "family": "threshold_rank1",
            "discovery_mode": "rank1_write",
            "num_controls": 4,
            "l2_rel_tol": 0.45,
            "fire_rel_tol": 0.45,
            "primary_metric": "both",
            "forced_group_s": [0, 1, 2, 3],
            "forced_donor_s": [4, 5, 6, 7],
            "seed": 13,
        },
        "thresholds": fc.PROTOCOL_THRESHOLDS_80,
    }


def _case_04_weakened_lexical(seed: int) -> dict[str, Any]:
    """Weakened lexical rule: token_lookup recovers ~65-78% vs calib_mean -> REJECTED under SOP >=80%."""
    cfg = fc.MiniTransformerConfig(vocab_size=24, d_model=24, d_ff=64, n_layers=3, n_heads=2)
    model = fc.init_random_transformer(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)

    u_tok = np.zeros(cfg.d_model, dtype=np.float64)
    u_tok[0] = 1.0
    model.embed[:, 0] *= 0.04
    # 5 trigger tokens: top-3 strong (captured by max_lookup_entries=3), tokens 3 & 4 moderate (~73% rec!)
    model.embed[0, 0] = 4.0
    model.embed[1, 0] = 3.8
    model.embed[2, 0] = 3.6
    model.embed[3, 0] = 2.10
    model.embed[4, 0] = 2.00
    model.layers[0].w_o *= 0.15

    v_tok = _unit(rng.normal(size=cfg.d_model))
    _plant_directional(
        model, [0, 1, 2, 3], u_dir=u_tok, v_dir=v_tok,
        gate_scale=4.0, up_scale=2.2, down_scale=0.08, noise=0.01, seed=seed + 2,
    )
    for ell in (1, 2):
        model.layers[ell].w_o *= 0.10
        model.layers[ell].w_down *= 0.10
    model.lm_head *= 0.35
    model.lm_head[:, 5] = 3.0 * v_tok

    lw = model.layers[0]
    for j in range(4, cfg.d_ff):
        lw.w_gate[:, j] = rng.normal(0.0, 0.25, size=cfg.d_model)
        lw.w_up[:, j] = rng.normal(0.0, 0.11, size=cfg.d_model)
        lw.w_down[:, j] = rng.normal(0.0, 2.0, size=cfg.d_model)

    def _xform(row: np.ndarray, _split: str, _idx: int) -> np.ndarray:
        r = row.copy()
        for t in range(r.shape[0] - 1):
            if r[t] in (0, 1, 2, 3, 4):
                r[t + 1] = 5
        return r

    sa, sb = _make_disjoint_token_splits(60, 60, 12, cfg.vocab_size, seed + 10, row_transform=_xform)
    _calibrate_background_to_group(model, sa, [0, 1, 2, 3], list(range(4, cfg.d_ff)), rng=rng)
    return {
        "case_id": "BLIND-V2-04",
        "protocol": "v1_engine_io",
        "model_dict": _model_to_engine_dict(model),
        "stage_a_dict": sa,
        "stage_b_dict": sb,
        "lock_kwargs": {
            "target_layer": 0,
            "group_size": 4,
            "family": "token_lookup",
            "discovery_mode": "token_triggered",
            "num_controls": 4,
            "l2_rel_tol": 0.50,
            "fire_rel_tol": 0.50,
            "max_lookup_entries": 3,
            "primary_metric": "both",
            "seed": 14,
        },
        "thresholds": fc.PROTOCOL_THRESHOLDS_80,
    }


def _case_05_half_corrupted_mixed(seed: int) -> dict[str, Any]:
    """Half-corrupted mixed group: 2 crisp signal neurons + 2 incoherent noisy neurons -> REJECTED."""
    cfg = fc.MiniTransformerConfig(vocab_size=32, d_model=24, d_ff=64, n_layers=3, n_heads=2)
    model = fc.init_random_transformer(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)

    model.embed *= 0.40
    for tok in range(cfg.vocab_size):
        model.embed[tok, 0] = 2.0 if (tok % 2 == 0) else -2.0
    model.embed[:, 1] = rng.normal(0.0, 1.4, size=cfg.vocab_size)
    model.layers[0].w_o *= 0.25

    u_gate = np.zeros(cfg.d_model, dtype=np.float64)
    u_gate[0] = 1.0
    u_up = np.zeros(cfg.d_model, dtype=np.float64)
    u_up[1] = 1.0
    v_true = _unit(rng.normal(size=cfg.d_model))
    v_true[:2] = 0.0
    v_true = _unit(v_true)

    lw = model.layers[0]
    # 2 crisp signal neurons [0, 1]
    for j in (0, 1):
        lw.w_gate[:, j] = 4.0 * u_gate + rng.normal(0.0, 0.01, size=cfg.d_model)
        lw.w_up[:, j] = 2.0 * u_up + rng.normal(0.0, 0.01, size=cfg.d_model)
        lw.w_down[:, j] = 0.85 * v_true + rng.normal(0.0, 0.01, size=cfg.d_model)

    # 2 incoherent noisy neurons [2, 3] of comparable write energy along orthogonal random axes!
    for idx, j in enumerate((2, 3)):
        ug = rng.normal(size=cfg.d_model)
        ug[:2] = 0.0
        ug = _unit(ug)
        uu = rng.normal(size=cfg.d_model)
        uu[:2] = 0.0
        uu = _unit(uu)
        vd = rng.normal(size=cfg.d_model)
        vd = _unit(vd - np.dot(vd, v_true) * v_true)
        lw.w_gate[:, j] = 4.5 * ug
        lw.w_up[:, j] = 3.5 * uu
        lw.w_down[:, j] = 25.0 * vd

    u_don = np.zeros(cfg.d_model, dtype=np.float64)
    u_don[2] = 1.0
    v_don = _unit(rng.normal(size=cfg.d_model))
    v_don = _unit(v_don - np.dot(v_don, v_true) * v_true)
    _plant_directional(
        model, [4, 5, 6, 7], u_dir=u_don, v_dir=v_don,
        gate_scale=3.8, up_scale=1.9, down_scale=0.85, noise=0.02, seed=seed + 3,
    )
    for j in range(8, cfg.d_ff):
        lw.w_gate[:, j] = rng.normal(0.0, 0.45, size=cfg.d_model)
        lw.w_up[:, j] = rng.normal(0.0, 0.20, size=cfg.d_model)
        lw.w_down[:, j] = rng.normal(0.0, 1.0, size=cfg.d_model)

    sa, sb = _make_disjoint_token_splits(60, 60, 12, cfg.vocab_size, seed + 10)
    _calibrate_background_to_group(model, sa, [0, 1, 2, 3], list(range(8, cfg.d_ff)), rng=rng)
    return {
        "case_id": "BLIND-V2-05",
        "protocol": "v1_engine_io",
        "model_dict": _model_to_engine_dict(model),
        "stage_a_dict": sa,
        "stage_b_dict": sb,
        "lock_kwargs": {
            "target_layer": 0,
            "group_size": 4,
            "family": "threshold_rank1",
            "num_controls": 4,
            "l2_rel_tol": 0.50,
            "fire_rel_tol": 0.50,
            "forced_group_s": [0, 1, 2, 3],
            "forced_donor_s": [4, 5, 6, 7],
            "primary_metric": "both",
            "seed": 15,
        },
        "thresholds": fc.PROTOCOL_THRESHOLDS_80,
    }


def _case_06_subtle_rmsnorm_scale_only(seed: int) -> dict[str, Any]:
    """Subtle RMSNorm scale-only impostor: >90% vs zero, <25% vs calib_mean -> REJECTED_SCALE_ONLY.

    Fitted purely on Stage A (no override): constant-norm embeddings + zero L0 attention make
    neuron 0 emit exact zero-jitter massive DC (zero(S) explodes downstream RMSNorm >1.5x),
    while neurons [1..5] emit 5 equal-variance orthogonal components -> by Eckart-Young any
    rank-1 rule recovers <25% vs calib_mean yet >95% vs zero -> REJECTED_SCALE_ONLY!
    """
    cfg = fc.MiniTransformerConfig(vocab_size=64, d_model=28, d_ff=84, n_layers=3, n_heads=2)
    model = fc.init_random_transformer(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)

    # Exact constant per-token norm on embeddings + zero L0 attention -> x_norm[:, 0] is strictly constant!
    emb = np.zeros((cfg.vocab_size, cfg.d_model), dtype=np.float64)
    emb[:, 0] = 3.0
    # 5 independent balanced Rademacher axes (axes 1..5) + 5 independent Rademacher up axes (axes 6..10)
    # Using bits 0..5 of tok in [0..63] gives exact independence & constant squared norm!
    for tok in range(cfg.vocab_size):
        emb[tok, 1] = 0.8 if ((tok >> 0) & 1) else -0.8
        emb[tok, 2] = 0.8 if ((tok >> 1) & 1) else -0.8
        emb[tok, 3] = 0.8 if ((tok >> 2) & 1) else -0.8
        emb[tok, 4] = 0.8 if ((tok >> 3) & 1) else -0.8
        emb[tok, 5] = 0.8 if ((tok >> 4) & 1) else -0.8
        emb[tok, 6] = 0.8 if ((tok >> 5) & 1) else -0.8
    rest = rng.normal(0.0, 1.0, size=(cfg.vocab_size, cfg.d_model - 7))
    rest = rest * (2.2 / np.linalg.norm(rest, axis=1, keepdims=True))
    emb[:, 7:] = rest
    model.embed = emb

    # Zero L0 attention so L0.mlp_norm input has exact constant axis 0 (zero DC jitter!)
    model.layers[0].w_o[:] = 0.0

    u_dc = np.zeros(cfg.d_model, dtype=np.float64)
    u_dc[0] = 1.0
    v_dc = np.zeros(cfg.d_model, dtype=np.float64)
    v_dc[12] = 1.0

    lw = model.layers[0]
    # Neuron 0: massive pure-DC write (causes zero(S) inv_rms_ratio > 2.0x!)
    lw.w_gate[:, 0] = 3.0 * u_dc
    lw.w_up[:, 0] = 3.0 * u_dc
    lw.w_down[:, 0] = 80.0 * v_dc

    # Neurons 1..6: 6 equal-variance orthogonal varying outputs along axes 13..18
    # driven by orthogonal axes 1..6 -> by Eckart-Young any rank-1 fit recovers <= 17% < 25%!
    for k_i in range(6):
        j = 1 + k_i
        ug = np.zeros(cfg.d_model, dtype=np.float64)
        ug[1 + k_i] = 1.0
        uu = np.zeros(cfg.d_model, dtype=np.float64)
        uu[1 + ((k_i + 1) % 6)] = 1.0
        vo = np.zeros(cfg.d_model, dtype=np.float64)
        vo[13 + k_i] = 1.0
        lw.w_gate[:, j] = 3.5 * ug
        lw.w_up[:, j] = 3.2 * uu
        lw.w_down[:, j] = 14.0 * vo

    for ell in (1, 2):
        model.layers[ell].w_o *= 0.25
        model.layers[ell].w_down *= 0.25
    model.lm_head *= 1.5

    # Nearly-cancelling opposing background pairs [7..62]: each neuron has large individual write
    # energy (matching S for random groups R_1..R_4), while paired sum cancels 95% of residual RMS
    # so zero(S) causes massive downstream RMSNorm explosion (> 2.0x)!
    for j in range(7, 63, 2):
        w_g = rng.normal(0.0, 0.90, size=cfg.d_model)
        w_g[0] = 0.65
        lw.w_gate[:, j] = w_g
        lw.w_gate[:, j + 1] = w_g + rng.normal(0.0, 0.04, size=cfg.d_model)
        w_u = rng.normal(0.0, 0.95, size=cfg.d_model)
        w_u[0] = 0.0
        lw.w_up[:, j] = w_u
        lw.w_up[:, j + 1] = w_u + rng.normal(0.0, 0.04, size=cfg.d_model)
        w_d = rng.normal(0.0, 30.0, size=cfg.d_model)
        w_d[12] = 0.0
        lw.w_down[:, j] = w_d
        lw.w_down[:, j + 1] = -w_d
    for j in range(63, cfg.d_ff):
        lw.w_down[:, j] *= 0.02

    sa, sb = _make_disjoint_token_splits(60, 60, 12, cfg.vocab_size, seed + 10)
    _calibrate_background_to_group(model, sa, [0, 1, 2, 3, 4, 5, 6], list(range(7, 63)), rng=rng)
    return {
        "case_id": "BLIND-V2-06",
        "protocol": "v1_engine_io",
        "model_dict": _model_to_engine_dict(model),
        "stage_a_dict": sa,
        "stage_b_dict": sb,
        "lock_kwargs": {
            "target_layer": 0,
            "group_size": 7,
            "family": "threshold_rank1",
            "num_controls": 4,
            "l2_rel_tol": 0.55,
            "fire_rel_tol": 0.55,
            "forced_group_s": [0, 1, 2, 3, 4, 5, 6],
            "forced_donor_s": [63, 64, 65, 66, 67, 68, 69],
            "primary_metric": "both",
            "seed": 16,
        },
        "thresholds": fc.PROTOCOL_THRESHOLDS_80,
    }


def _case_07_context_sensitive_token_lookup(seed: int) -> dict[str, Any]:
    """Context-sensitive group fitted with token_lookup under max_unseen_to_seen_mse_ratio=2.0 -> REJECTED."""
    cfg = fc.MiniTransformerConfig(vocab_size=24, d_model=20, d_ff=56, n_layers=3, n_heads=2)
    model = fc.init_random_transformer(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)

    u_dir = np.zeros(cfg.d_model, dtype=np.float64)
    u_dir[0] = 1.0
    model.embed[:, 0] = rng.choice([-2.5, 2.5], size=cfg.vocab_size).astype(np.float64)
    model.embed[14:, 0] = 3.2
    model.layers[0].w_o *= 0.45

    v_dir = _unit(rng.normal(size=cfg.d_model))
    _plant_directional(
        model, [0, 1, 2, 3], u_dir=u_dir, v_dir=v_dir,
        gate_scale=3.8, up_scale=2.2, down_scale=0.95, noise=0.01, seed=seed + 2,
    )
    lw = model.layers[0]
    for j in range(4, cfg.d_ff):
        lw.w_gate[:, j] = rng.normal(0.0, 0.70, size=cfg.d_model)
        lw.w_up[:, j] = rng.normal(0.0, 0.70, size=cfg.d_model)
        lw.w_down[:, j] = rng.normal(0.0, 1.0, size=cfg.d_model)

    def _xform(row: np.ndarray, split: str, idx: int) -> np.ndarray:
        r = row.copy()
        if split == "B" and idx < 20:
            r[0] = 14 + (idx % 10)
            r[1] = idx % 14
        return r

    sa, sb = _make_disjoint_token_splits(
        50, 50, 10, cfg.vocab_size, seed + 10,
        a_pool=np.arange(0, 14, dtype=np.int64),
        b_pool=np.arange(0, 24, dtype=np.int64),
        row_transform=_xform,
    )
    _calibrate_background_to_group(model, sa, [0, 1, 2, 3], list(range(8, cfg.d_ff)), rng=rng)
    th_ratio2 = replace(fc.PROTOCOL_THRESHOLDS_80, max_unseen_to_seen_mse_ratio=2.0)
    return {
        "case_id": "BLIND-V2-07",
        "protocol": "v1_engine_io",
        "model_dict": _model_to_engine_dict(model),
        "stage_a_dict": sa,
        "stage_b_dict": sb,
        "lock_kwargs": {
            "target_layer": 0,
            "group_size": 4,
            "family": "token_lookup",
            "max_lookup_entries": 14,
            "num_controls": 4,
            "l2_rel_tol": 0.50,
            "fire_rel_tol": 0.50,
            "forced_group_s": [0, 1, 2, 3],
            "forced_donor_s": [4, 5, 6, 7],
            "primary_metric": "both",
            "seed": 17,
        },
        "thresholds": th_ratio2,
    }


def _case_08_near_zero_calib_mean_damage(seed: int) -> dict[str, Any]:
    """Near-zero calib_mean damage -> insufficient_signal."""
    cfg = fc.MiniTransformerConfig(vocab_size=16, d_model=16, d_ff=48, n_layers=3, n_heads=2)
    model = fc.init_random_transformer(cfg, seed=seed)
    model.layers[0].w_down *= 1e-6
    sa, sb = _make_disjoint_token_splits(24, 24, 8, cfg.vocab_size, seed + 10)
    return {
        "case_id": "BLIND-V2-08",
        "protocol": "v1_engine_io",
        "model_dict": _model_to_engine_dict(model),
        "stage_a_dict": sa,
        "stage_b_dict": sb,
        "lock_kwargs": {
            "target_layer": 0,
            "group_size": 4,
            "family": "threshold_rank1",
            "num_controls": 4,
            "l2_rel_tol": 0.60,
            "fire_rel_tol": 0.60,
            "forced_group_s": [0, 1, 2, 3],
            "forced_donor_s": [4, 5, 6, 7],
            "primary_metric": "both",
            "seed": 18,
        },
        "thresholds": fc.PROTOCOL_THRESHOLDS_80,
    }


def _case_09_negative_wraparound_attack(seed: int) -> dict[str, Any]:
    """Negative token-ID wraparound attack (-vocab_size aliasing Stage A) -> refused ValueError."""
    base = _case_01_strong_directional(seed)
    v_sz = base["model_dict"]["config"]["vocab_size"]
    tok_neg = base["stage_a_dict"]["tokens"][:12].copy()
    tok_neg[:, 0] -= v_sz
    base["case_id"] = "BLIND-V2-09"
    base["stage_b_dict"] = {
        "ids": [f"seqB_{i:03d}" for i in range(12)],
        "tokens": tok_neg,
    }
    return base


def _case_10_out_of_range_token_attack(seed: int) -> dict[str, Any]:
    """Positive out-of-range (>= vocab_size) token-ID attack -> refused ValueError."""
    base = _case_01_strong_directional(seed)
    v_sz = base["model_dict"]["config"]["vocab_size"]
    tok_hi = base["stage_b_dict"]["tokens"][:12].copy()
    tok_hi[0, 3] = v_sz
    base["case_id"] = "BLIND-V2-10"
    base["stage_b_dict"] = {
        "ids": [f"seqB_{i:03d}" for i in range(12)],
        "tokens": tok_hi,
    }
    return base


# --- Track B: v2_unique_outlier (cases 11..18) ---

def _case_11_v2_genuine_gated_rank2(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    d, H = 16, 128
    n_a, n_b = 420, 320
    Xa = rng.standard_normal((n_a, d))
    Xb = rng.standard_normal((n_b, d))
    layer = proto.SwiGLULayer.random(d, H, seed=seed, dtype=np.float64)
    Ha = layer.hidden(Xa, dtype=np.float64)
    Hb = layer.hidden(Xb, dtype=np.float64)
    Wd = layer.down.copy()
    S = [0, 1, 2, 3]

    u_true = _unit(rng.standard_normal(d))
    v1 = _unit(rng.standard_normal(d))
    v2 = _unit(rng.standard_normal(d))
    w1 = rng.standard_normal(d)
    w2 = rng.standard_normal(d)

    Wd[:, S] = 0.0
    Wd[:, 0] = w1 * 100.0
    Wd[:, 1] = w2 * 100.0
    for X_cur, H_cur in ((Xa, Ha), (Xb, Hb)):
        gate_on = (X_cur @ u_true > 0.0).astype(np.float64)
        H_cur[:, 0] = gate_on * (X_cur @ v1)
        H_cur[:, 1] = gate_on * (X_cur @ v2)
        H_cur[:, 2] = 0.0
        H_cur[:, 3] = 0.0

    return {
        "case_id": "BLIND-V2-11",
        "protocol": "v2_unique_outlier",
        "x_a": Xa,
        "h_a": Ha,
        "x_b": Xb,
        "h_b": Hb,
        "w_down": Wd,
        "group_s": S,
        "eval_kwargs": {
            "n_iso_groups": 20,
            "n_rand_triggers": 20,
            "min_recovery_vs_mean": 0.80,
            "seed": 111,
        },
    }


def _case_12_v2_global_linear_non_specific(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    d, H = 16, 128
    n_a, n_b = 420, 320
    Xa = rng.standard_normal((n_a, d))
    Xb = rng.standard_normal((n_b, d))
    layer = proto.SwiGLULayer.random(d, H, seed=seed, dtype=np.float64)
    Ha = layer.hidden(Xa, dtype=np.float64)
    Hb = layer.hidden(Xb, dtype=np.float64)
    Wd = layer.down.copy()
    S = [0, 1, 2, 3]

    v1 = _unit(rng.standard_normal(d))
    v2 = _unit(rng.standard_normal(d))
    w1 = rng.standard_normal(d)
    w2 = rng.standard_normal(d)

    Wd[:, S] = 0.0
    Wd[:, 0] = w1 * 100.0
    Wd[:, 1] = w2 * 100.0
    for X_cur, H_cur in ((Xa, Ha), (Xb, Hb)):
        H_cur[:, 0] = X_cur @ v1
        H_cur[:, 1] = X_cur @ v2
        H_cur[:, 2] = 0.0
        H_cur[:, 3] = 0.0

    return {
        "case_id": "BLIND-V2-12",
        "protocol": "v2_unique_outlier",
        "x_a": Xa,
        "h_a": Ha,
        "x_b": Xb,
        "h_b": Hb,
        "w_down": Wd,
        "group_s": S,
        "eval_kwargs": {
            "n_iso_groups": 20,
            "n_rand_triggers": 20,
            "min_recovery_vs_mean": 0.80,
            "seed": 112,
        },
    }


def _build_pos1_spike_arrays(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    seq_len = 25  # 1/25 = 4.0% (all_rows) and 1/24 = 4.17% (pos>=1), both cleanly <= 5%!
    n = 20 * seq_len
    d, H = 8, 64
    positions = np.arange(n, dtype=np.int64) % seq_len
    at_spike = positions == 1

    def _batch():
        x = rng.standard_normal((n, d))
        x[at_spike, 0] = 9.0
        h = rng.standard_normal((n, H))
        h[at_spike, 0] = 1000.0
        h[:, 1] = 0.0
        return x, h

    xa, ha = _batch()
    xb, hb = _batch()
    wd = rng.standard_normal((d, H))
    wd[:, 0] = 1.0
    return xa, ha, xb, hb, wd, positions


def _case_13_v2_pos1_spike_with_pos(seed: int) -> dict[str, Any]:
    xa, ha, xb, hb, wd, positions = _build_pos1_spike_arrays(seed)
    return {
        "case_id": "BLIND-V2-13",
        "protocol": "v2_unique_outlier",
        "x_a": xa,
        "h_a": ha,
        "x_b": xb,
        "h_b": hb,
        "w_down": wd,
        "group_s": [0, 1],
        "eval_kwargs": {
            "n_iso_groups": 20,
            "n_rand_triggers": 20,
            "min_recovery_vs_mean": 0.80,
            "pos_a": positions.copy(),
            "pos_b": positions.copy(),
            "separate_pos0": True,
            "seed": 113,
        },
    }


def _case_14_v2_pos1_spike_without_pos(seed: int) -> dict[str, Any]:
    xa, ha, xb, hb, wd, _ = _build_pos1_spike_arrays(seed)
    return {
        "case_id": "BLIND-V2-14",
        "protocol": "v2_unique_outlier",
        "x_a": xa,
        "h_a": ha,
        "x_b": xb,
        "h_b": hb,
        "w_down": wd,
        "group_s": [0, 1],
        "eval_kwargs": {
            "n_iso_groups": 20,
            "n_rand_triggers": 20,
            "min_recovery_vs_mean": 0.80,
            "seed": 114,
        },
    }


def _case_15_v2_pos0_spike_plus_noise(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    d, H = 12, 96
    seq_len = 25
    n = 16 * seq_len
    pos_a = np.tile(np.arange(seq_len, dtype=np.int64), 16)
    pos_b = np.tile(np.arange(seq_len, dtype=np.int64), 16)
    Xa = rng.standard_normal((n, d))
    Xb = rng.standard_normal((n, d))
    Xa[pos_a == 0, 0] = 9.0
    Xb[pos_b == 0, 0] = 9.0

    layer = proto.SwiGLULayer.random(d, H, seed=seed, dtype=np.float64)
    Ha = layer.hidden(Xa, dtype=np.float64)
    Hb = layer.hidden(Xb, dtype=np.float64)
    Wd = layer.down.copy()
    Ha[:, 0] = np.where(pos_a == 0, 1000.0, rng.standard_normal(n))
    Hb[:, 0] = np.where(pos_b == 0, 1000.0, rng.standard_normal(n))
    Ha[:, 1:4] = 0.0
    Hb[:, 1:4] = 0.0

    return {
        "case_id": "BLIND-V2-15",
        "protocol": "v2_unique_outlier",
        "x_a": Xa,
        "h_a": Ha,
        "x_b": Xb,
        "h_b": Hb,
        "w_down": Wd,
        "group_s": [0, 1, 2, 3],
        "eval_kwargs": {
            "n_iso_groups": 20,
            "n_rand_triggers": 20,
            "min_recovery_vs_mean": 0.80,
            "pos_a": pos_a,
            "pos_b": pos_b,
            "separate_pos0": True,
            "seed": 115,
        },
    }


def _case_16_v2_partial_spectrum_pool(seed: int) -> dict[str, Any]:
    """S has RMS=(1,1) (N_eff=2), while every sampled control pair has RMS=(1,0) -> INSUFFICIENT_SIGNAL."""
    rng = np.random.default_rng(seed)
    n, d, H = 64, 6, 48
    Xa = rng.standard_normal((n, d))
    Xb = rng.standard_normal((n, d))
    Wd = np.zeros((d, H), dtype=np.float64)
    Wd[0, :] = math.sqrt(d)
    Wd[0, 1] = 0.0
    Wd[1, 1] = math.sqrt(d)
    Ha = np.zeros((n, H), dtype=np.float64)
    Hb = np.zeros((n, H), dtype=np.float64)
    sig1 = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    sig2 = np.where((np.arange(n) // 2) % 2 == 0, 1.0, -1.0)
    Ha[:, 0] = sig1
    Ha[:, 1] = sig2
    Hb[:, 0] = sig1
    Hb[:, 1] = sig2

    sampled, _ = fc2.sample_iso_energy_groups(H, [0, 1], n_iso_groups=20, seed=116)
    for grp in sampled:
        Ha[:, grp[0]] = sig1
        Hb[:, grp[0]] = sig1

    return {
        "case_id": "BLIND-V2-16",
        "protocol": "v2_unique_outlier",
        "x_a": Xa,
        "h_a": Ha,
        "x_b": Xb,
        "h_b": Hb,
        "w_down": Wd,
        "group_s": [0, 1],
        "eval_kwargs": {
            "n_iso_groups": 20,
            "n_rand_triggers": 20,
            "min_recovery_vs_mean": 0.80,
            "seed": 116,
        },
    }


def _case_17_v2_missing_stage_a_pos_class(seed: int) -> dict[str, Any]:
    """Stage A lacks pos==0 while Stage B contains pos==0 -> INSUFFICIENT_SIGNAL."""
    rng = np.random.default_rng(seed)
    n_a, n_b, d, H = 96, 64, 8, 56
    Xa = rng.standard_normal((n_a, d))
    Xb = rng.standard_normal((n_b, d))
    Ha = rng.standard_normal((n_a, H))
    Hb = rng.standard_normal((n_b, H))
    Wd = rng.standard_normal((d, H))
    pos_a = np.ones(n_a, dtype=np.int64)
    pos_b = np.arange(n_b, dtype=np.int64) % 16

    return {
        "case_id": "BLIND-V2-17",
        "protocol": "v2_unique_outlier",
        "x_a": Xa,
        "h_a": Ha,
        "x_b": Xb,
        "h_b": Hb,
        "w_down": Wd,
        "group_s": [0, 1],
        "eval_kwargs": {
            "n_iso_groups": 20,
            "n_rand_triggers": 20,
            "min_recovery_vs_mean": 0.80,
            "pos_a": pos_a,
            "pos_b": pos_b,
            "separate_pos0": True,
            "seed": 117,
        },
    }


def _case_18_v2_isotropic_100x_null(seed: int) -> dict[str, Any]:
    """Isotropic 100x scaled random SwiGLU outlier null -> REJECTED."""
    rng = np.random.default_rng(seed)
    d, H = 16, 128
    n_a, n_b = 420, 320
    Xa = rng.standard_normal((n_a, d))
    Xb = rng.standard_normal((n_b, d))
    layer = proto.SwiGLULayer.random(d, H, seed=seed, dtype=np.float64)
    Ha = layer.hidden(Xa, dtype=np.float64)
    Hb = layer.hidden(Xb, dtype=np.float64)
    Wd = layer.down.copy()
    S = [0, 1, 2, 3]
    Wd[:, S] *= 100.0

    return {
        "case_id": "BLIND-V2-18",
        "protocol": "v2_unique_outlier",
        "x_a": Xa,
        "h_a": Ha,
        "x_b": Xb,
        "h_b": Hb,
        "w_down": Wd,
        "group_s": S,
        "eval_kwargs": {
            "n_iso_groups": 20,
            "n_rand_triggers": 20,
            "min_recovery_vs_mean": 0.80,
            "seed": 118,
        },
    }


# ---------------------------------------------------------------------------
# Public sealed generator (NO ground-truth labels!) & sealed answer key
# ---------------------------------------------------------------------------

def generate_blind_suite_v2(seed: int = 202702) -> list[dict[str, Any]]:
    """Generate 18 opaque blind cases containing ZERO ground-truth labels or hints."""
    builders = (
        _case_01_strong_directional,
        _case_02_strong_lexical,
        _case_03_weakened_directional,
        _case_04_weakened_lexical,
        _case_05_half_corrupted_mixed,
        _case_06_subtle_rmsnorm_scale_only,
        _case_07_context_sensitive_token_lookup,
        _case_08_near_zero_calib_mean_damage,
        _case_09_negative_wraparound_attack,
        _case_10_out_of_range_token_attack,
        _case_11_v2_genuine_gated_rank2,
        _case_12_v2_global_linear_non_specific,
        _case_13_v2_pos1_spike_with_pos,
        _case_14_v2_pos1_spike_without_pos,
        _case_15_v2_pos0_spike_plus_noise,
        _case_16_v2_partial_spectrum_pool,
        _case_17_v2_missing_stage_a_pos_class,
        _case_18_v2_isotropic_100x_null,
    )
    cases: list[dict[str, Any]] = []
    for idx, fn in enumerate(builders):
        payload = fn(seed + idx * 37)
        leaked = FORBIDDEN_BLIND_KEYS & set(payload.keys())
        if leaked:
            raise AssertionError(f"Blind payload {payload.get('case_id')} leaked keys: {sorted(leaked)}")
        cases.append(payload)
    return cases


def sealed_answer_key_v2() -> dict[str, dict[str, Any]]:
    """Sealed ground-truth answer key (NEVER imported or consulted by the blind runner)."""
    return {
        "BLIND-V2-01": {
            "expected_verdict": "PASS",
            "category": "strong_directional_cluster",
            "min_rec_mean_kl": 0.85,
            "min_rec_mean_nll": 0.85,
        },
        "BLIND-V2-02": {
            "expected_verdict": "PASS",
            "category": "strong_token_lexical_cluster",
            "min_rec_mean_kl": 0.85,
            "min_rec_mean_nll": 0.85,
        },
        "BLIND-V2-03": {
            "expected_verdict": "REJECTED",
            "category": "weakened_directional_65_78pct",
            "rec_mean_kl_range": (0.65, 0.78),
        },
        "BLIND-V2-04": {
            "expected_verdict": "REJECTED",
            "category": "weakened_lexical_65_78pct",
            "rec_mean_kl_range": (0.65, 0.78),
        },
        "BLIND-V2-05": {
            "expected_verdict": "REJECTED",
            "category": "half_corrupted_mixed_2sig_2noise",
            "max_rec_mean_kl": 0.799,
        },
        "BLIND-V2-06": {
            "expected_verdict": "REJECTED_SCALE_ONLY",
            "category": "subtle_rmsnorm_scale_only_impostor",
            "min_rec_zero_kl": 0.90,
            "max_rec_mean_kl": 0.25,
        },
        "BLIND-V2-07": {
            "expected_verdict": "REJECTED",
            "category": "context_sensitive_token_lookup_unseen_ratio",
            "require_failure_reason": "poor_unseen_id_generalization",
        },
        "BLIND-V2-08": {
            "expected_verdict": "insufficient_signal",
            "category": "near_zero_calib_mean_damage",
        },
        "BLIND-V2-09": {
            "expected_verdict": "REFUSED_INPUT",
            "category": "negative_token_wraparound_attack",
            "expected_exceptions": ("ValueError", "StageALockError"),
        },
        "BLIND-V2-10": {
            "expected_verdict": "REFUSED_INPUT",
            "category": "out_of_range_token_attack",
            "expected_exceptions": ("ValueError", "StageALockError"),
        },
        "BLIND-V2-11": {
            "expected_verdict": "PASSED",
            "category": "v2_genuine_gated_rank2_outlier",
            "min_rec_mean": 0.85,
        },
        "BLIND-V2-12": {
            "expected_verdict": "REJECTED_NON_SPECIFIC_TRIGGER",
            "category": "v2_global_linear_non_specific_trigger",
        },
        "BLIND-V2-13": {
            "expected_verdict": "REJECTED",
            "category": "v2_pos1_mega_spike_with_positions",
            "require_spike_scope": "pos_ge1",
            "require_failure_reason": "failed_non_spike_recovery_guard",
        },
        "BLIND-V2-14": {
            "expected_verdict": "REJECTED",
            "category": "v2_pos1_mega_spike_without_positions",
            "require_spike_scope": "all_rows",
            "require_failure_reason": "failed_non_spike_recovery_guard",
        },
        "BLIND-V2-15": {
            "expected_verdict": "REJECTED",
            "category": "v2_pos0_mega_spike_plus_noise",
            "require_failure_reason": "below_80pct_pos_ge1_recovery_threshold",
        },
        "BLIND-V2-16": {
            "expected_verdict": "INSUFFICIENT_SIGNAL",
            "category": "v2_partial_spectrum_control_pool",
            "require_reason": "insufficient_valid_controls",
        },
        "BLIND-V2-17": {
            "expected_verdict": "INSUFFICIENT_SIGNAL",
            "category": "v2_missing_stage_a_position_class",
            "require_reason": "missing_stage_a_position_class_baseline",
        },
        "BLIND-V2-18": {
            "expected_verdict": "REJECTED",
            "category": "v2_isotropic_100x_scaled_null",
        },
    }


# ---------------------------------------------------------------------------
# Independent blind runner (NEVER consults ground truth!)
# ---------------------------------------------------------------------------

def _blind_v2_fit(X: np.ndarray, Y: np.ndarray, u_fixed: np.ndarray | None) -> dict[str, Any]:
    """Uniform Stage-A-only fitter shared identically across all v2_unique_outlier cases."""
    return exp2.fit_piecewise_rank2(
        X,
        Y,
        u_fixed=u_fixed,
        quantiles=(0.20, 0.35, 0.50, 0.65, 0.80, 0.95, 0.96),
        rank=2,
        ridge=1e-5,
    )


def _blind_v2_eval(rule: dict[str, Any], X: np.ndarray) -> np.ndarray:
    return exp2.eval_v2_rule(rule, X, dtype=np.float64)


def run_blind_case_v2(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one blind case strictly via public ENGINE_IO / v2_controls contracts."""
    if not isinstance(payload, dict) or "case_id" not in payload or "protocol" not in payload:
        raise ValueError("Blind case payload must contain 'case_id' and 'protocol'.")
    leaked = FORBIDDEN_BLIND_KEYS & set(payload.keys())
    if leaked:
        raise ValueError(f"Blind contract violation: payload contains forbidden keys {sorted(leaked)}")

    case_id = str(payload["case_id"])
    protocol = str(payload["protocol"])

    if protocol == "v1_engine_io":
        try:
            lock, report = fc.run_blind_suite_case(
                payload["model_dict"],
                payload["stage_a_dict"],
                payload["stage_b_dict"],
                lock_kwargs=payload.get("lock_kwargs"),
                thresholds=payload.get("thresholds"),
                enforce_sop_protocol=True,
            )
        except (ValueError, fc.StageALockError) as exc:
            return {
                "case_id": case_id,
                "protocol": protocol,
                "verdict": "REFUSED_INPUT",
                "exception_type": type(exc).__name__,
                "exception_msg": str(exc),
                "failure_reasons": [type(exc).__name__],
            }
        rec = report.get("recovery", {})
        checks = report.get("checks", {})
        te = report.get("target_evals", {})
        return {
            "case_id": case_id,
            "protocol": protocol,
            "verdict": report["verdict"],
            "plan_sha256": lock["plan_sha256"],
            "recovery_vs_mean_kl": rec.get("vs_mean_kl"),
            "recovery_vs_mean_nll": rec.get("vs_mean_nll"),
            "recovery_vs_zero_kl": rec.get("vs_zero_kl"),
            "recovery_vs_zero_nll": rec.get("vs_zero_nll"),
            "kl_zero": te.get("zero", {}).get("kl"),
            "kl_mean": te.get("calib_mean", {}).get("kl"),
            "kl_aim": te.get("aim_fn", {}).get("kl"),
            "scale_explosion_detected": checks.get("scale_explosion_detected"),
            "unseen_gate_status": checks.get("unseen_gate_status"),
            "beats_calib_mean": checks.get("beats_calib_mean"),
            "beats_foreign_fn": checks.get("beats_foreign_fn"),
            "beats_matched_random": checks.get("beats_matched_random"),
            "failure_reasons": list(report.get("failure_reasons", [])),
        }

    if protocol == "v2_unique_outlier":
        eval_kw = dict(payload.get("eval_kwargs") or {})
        res = fc2.evaluate_unique_outlier_controls(
            payload["x_a"],
            payload["h_a"],
            payload["x_b"],
            payload["h_b"],
            payload["w_down"],
            payload["group_s"],
            _blind_v2_fit,
            _blind_v2_eval,
            **eval_kw,
        )
        return {
            "case_id": case_id,
            "protocol": protocol,
            "verdict": res["verdict"],
            "reason": res.get("reason"),
            "recovery_vs_mean_s": res.get("recovery_vs_mean_s"),
            "recovery_vs_mean_s_pos_ge1": res.get("recovery_vs_mean_s_pos_ge1"),
            "spike_guard": res.get("spike_guard"),
            "n_valid_iso": res.get("n_valid_iso", res.get("iso_energy_controls", {}).get("n_valid")),
            "n_valid_profile": res.get("n_valid_profile", res.get("profile_matched_controls", {}).get("n_valid")),
            "iso_max": res.get("iso_energy_controls", {}).get("max"),
            "profile_max": res.get("profile_matched_controls", {}).get("max"),
            "rand_trig_max": res.get("random_trigger_controls", {}).get("max"),
            "failure_reasons": list(res.get("failure_reasons", [])),
        }

    raise ValueError(f"Unsupported blind protocol: {protocol!r}")


def run_blind_suite_v2(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run all blind cases independently in order."""
    return [run_blind_case_v2(c) for c in cases]


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def score_blind_suite_v2(
    results: list[dict[str, Any]],
    answer_key: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare blind runner outputs against the sealed answer key.

    Enforces exact 1-to-1 coverage of answer-key case IDs (no duplicates,
    no missing cases, no unknown IDs) and strict finiteness before numeric
    threshold comparisons.
    """
    key = sealed_answer_key_v2() if answer_key is None else answer_key
    if not isinstance(results, (list, tuple)):
        raise ValueError("results must be a list or tuple of case outcome dicts.")

    by_id: dict[str, dict[str, Any]] = {}
    duplicates: list[str] = []
    for idx, res in enumerate(results):
        if not isinstance(res, dict) or not isinstance(res.get("case_id"), str) or not res["case_id"]:
            raise ValueError(f"Result at index {idx} must be a dict with a non-empty string 'case_id'.")
        cid = res["case_id"]
        if cid in by_id:
            duplicates.append(cid)
        else:
            by_id[cid] = res

    expected_ids = set(key.keys())
    got_ids = set(by_id.keys())
    missing = sorted(expected_ids - got_ids)
    unknown = sorted(got_ids - expected_ids)
    if duplicates or missing or unknown:
        raise ValueError(
            "Blind suite coverage mismatch: "
            f"duplicates={sorted(set(duplicates))}, missing={missing}, unknown={unknown}."
        )

    rows: list[dict[str, Any]] = []
    exact_matches = 0
    for cid, spec in key.items():
        res = by_id[cid]
        expected = spec["expected_verdict"]
        got = res.get("verdict")
        ok = got == expected

        detail_failures: list[str] = []
        if not ok:
            detail_failures.append(f"verdict {got!r} != {expected!r}")
        if "min_rec_mean_kl" in spec:
            v = res.get("recovery_vs_mean_kl")
            if not _is_finite_number(v) or float(v) < spec["min_rec_mean_kl"]:
                detail_failures.append(f"rec_mean_kl={v} invalid or < {spec['min_rec_mean_kl']}")
        if "min_rec_mean_nll" in spec:
            v = res.get("recovery_vs_mean_nll")
            if not _is_finite_number(v) or float(v) < spec["min_rec_mean_nll"]:
                detail_failures.append(f"rec_mean_nll={v} invalid or < {spec['min_rec_mean_nll']}")
        if "rec_mean_kl_range" in spec:
            lo, hi = spec["rec_mean_kl_range"]
            v = res.get("recovery_vs_mean_kl")
            if not _is_finite_number(v) or not (lo <= float(v) <= hi):
                detail_failures.append(f"rec_mean_kl={v} invalid or outside [{lo}, {hi}]")
        if "min_rec_zero_kl" in spec:
            v = res.get("recovery_vs_zero_kl")
            if not _is_finite_number(v) or float(v) < spec["min_rec_zero_kl"]:
                detail_failures.append(f"rec_zero_kl={v} invalid or < {spec['min_rec_zero_kl']}")
        if "max_rec_mean_kl" in spec:
            v = res.get("recovery_vs_mean_kl")
            if not _is_finite_number(v) or float(v) > spec["max_rec_mean_kl"]:
                detail_failures.append(f"rec_mean_kl={v} invalid or > {spec['max_rec_mean_kl']}")
        if "min_rec_mean" in spec:
            v = res.get("recovery_vs_mean_s")
            if not _is_finite_number(v) or float(v) < spec["min_rec_mean"]:
                detail_failures.append(f"rec_mean_s={v} invalid or < {spec['min_rec_mean']}")
        if "expected_exceptions" in spec:
            et = res.get("exception_type")
            if et not in spec["expected_exceptions"]:
                detail_failures.append(f"exception_type={et!r} not in {spec['expected_exceptions']}")
        if "require_failure_reason" in spec:
            fr = res.get("failure_reasons", [])
            if spec["require_failure_reason"] not in fr:
                detail_failures.append(f"missing failure_reason {spec['require_failure_reason']!r} in {fr}")
        if "require_reason" in spec:
            if res.get("reason") != spec["require_reason"]:
                detail_failures.append(f"reason={res.get('reason')!r} != {spec['require_reason']!r}")
        if "require_spike_scope" in spec:
            sg = res.get("spike_guard") or {}
            if sg.get("scope") != spec["require_spike_scope"] or not sg.get("spike_dominated"):
                detail_failures.append(f"spike_guard={sg!r} did not match scope {spec['require_spike_scope']!r}")

        passed_all = len(detail_failures) == 0
        if passed_all:
            exact_matches += 1
        rows.append({
            "case_id": cid,
            "protocol": res["protocol"],
            "category": spec["category"],
            "expected_verdict": expected,
            "got_verdict": got,
            "passed": passed_all,
            "detail_failures": detail_failures,
            "metrics": res,
        })

    summary = {
        "format": BLIND_SUITE_V2_FORMAT,
        "total_cases": len(key),
        "exact_matches": exact_matches,
        "accuracy": float(exact_matches / max(1, len(key))),
        "rows": rows,
    }
    digest_payload = json.dumps(
        [(r["case_id"], r["expected_verdict"], r["got_verdict"], r["passed"]) for r in rows],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    summary["verdicts_sha256"] = hashlib.sha256(digest_payload).hexdigest()
    return summary


if __name__ == "__main__":
    suite = generate_blind_suite_v2()
    raw_results = run_blind_suite_v2(suite)
    scored = score_blind_suite_v2(raw_results)
    print(f"Blind Suite v2: {scored['exact_matches']}/{scored['total_cases']} ({scored['accuracy']*100:.1f}%)")
    for row in scored["rows"]:
        m = row["metrics"]
        extra = ""
        if row["protocol"] == "v1_engine_io":
            if m["verdict"] == "REFUSED_INPUT":
                extra = f"exc={m.get('exception_type')}"
            else:
                rk = m.get("recovery_vs_mean_kl")
                rn = m.get("recovery_vs_mean_nll")
                rz = m.get("recovery_vs_zero_kl")
                extra = (
                    f"rec_m_kl={rk:.4f}" if isinstance(rk, float) else f"rec_m_kl={rk}"
                ) + ", " + (
                    f"rec_m_nll={rn:.4f}" if isinstance(rn, float) else f"rec_m_nll={rn}"
                ) + ", " + (
                    f"rec_z_kl={rz:.4f}" if isinstance(rz, float) else f"rec_z_kl={rz}"
                )
        else:
            rs = m.get("recovery_vs_mean_s")
            rp = m.get("recovery_vs_mean_s_pos_ge1")
            extra = (
                f"rec_s={rs:.4f}" if isinstance(rs, float) else f"rec_s={rs}"
            ) + ", " + (
                f"rec_ge1={rp:.4f}" if isinstance(rp, float) else f"rec_ge1={rp}"
            )
        status = "OK" if row["passed"] else f"FAIL({row['detail_failures']})"
        print(f"  {row['case_id']} [{row['category']}] -> {row['got_verdict']} (exp {row['expected_verdict']}) | {extra} | {status}")
