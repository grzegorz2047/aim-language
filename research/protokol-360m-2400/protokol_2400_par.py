"""Pre-registered 480 x 5 = 2,400-pair synthetic protocol & sealed-holdout evaluator
for SmolLM2-360M (ROADMAP.pl.md item 8).

Clean-room, pure-NumPy + stdlib implementation with ZERO access to real models or
real held datasets. Safe under Python `-I -B` and `-O` (never uses `assert` for
validation or security invariants).

Key guarantees:
  - 32 layers x 15 heads = 480 heads x 5 rule families = 2,400 candidate pairs.
  - Selects AT MOST 1 pair (max_selected_pairs == 1, strictly enforced).
  - Gate 0 (Prerequisite): cross-process IEEE-754 ULP & replay tolerance check;
    halts BEFORE Stage A and Stage V if failed.
  - Gate 1 (Measurable damage): calib_mean NLL degradation >= tau_damage AND paired
    bootstrap CI lower bound > 0 with FWER multiple-testing protection across 480
    heads / 2,400 pairs via disjoint Stage-A screening -> Stage-V validation.
  - Gate 2 (>= 80% recovery & precision): rec_vs_mean >= 0.80 with bootstrap CI
    lower-bound & CI-width precision check; straddling/imprecise estimates yield
    verdict="nierozstrzygnięte" ("nierozstrzygnięte: brak precyzji pomiaru").
  - Gate 3 (Beats simpler replacements): beats zero, calib_mean, foreign_head_rule,
    and simpler_subrule simultaneously with paired CI lower bound > 0.
  - Gate 4 (Physical SealedHoldoutVault for 432 texts):
      * Physically refuses to open whenever Gate 0 fails, 0 pairs qualify, or
        precision is insufficient (opened_count stays 0, holdout_opened=False).
      * Verifies SHA-256 ProtocolLock against tampering (selected pair, thresholds,
        Stage-V commitment) raising ProtocolLockError BEFORE opening.
      * Opens at most ONCE for 1 SHA-256-locked winning pair, permanently sealing
        against any second open (HoldoutVaultAlreadyOpenedError), and attaches
        generalization_scope="single_pair_only_no_cross_head_generalization".
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Protocol Constants & Mandatory Strings
# ---------------------------------------------------------------------------

PROTOCOL_VERSION = "smol360m-2400-v1"
MODEL_NAME = "SmolLM2-360M"
N_LAYERS = 32
N_HEADS_PER_LAYER = 15
N_HEADS = N_LAYERS * N_HEADS_PER_LAYER  # 480
RULE_FAMILIES: tuple[str, ...] = (
    "R1_BOS_CURR_PREFIX",
    "R2_LOCAL_WINDOW_EXP",
    "R3_PREV_TOKEN_COPY",
    "R4_INDUCTION_MATCH",
    "R5_SPARSE_TOPK_ANCHOR",
)
N_RULE_FAMILIES = len(RULE_FAMILIES)  # 5
N_TOTAL_PAIRS = N_HEADS * N_RULE_FAMILIES  # 2,400
DOMAINS: tuple[str, ...] = ("wiki", "dialog", "python")
STAGE_C_N_DOCS = 96  # 3 x 32
HOLDOUT_N_DOCS = 432  # 3 x 144

VERDICT_INCONCLUSIVE = "nierozstrzygnięte"
VERDICT_PASSED_SINGLE_PAIR = "PASSED_SINGLE_PAIR"
VERDICT_REJECTED_ON_HOLDOUT = "REJECTED_ON_HOLDOUT"

DETAIL_GATE0_FAILED = "nierozstrzygnięte: niezaliczona bramka powtarzalności (Gate 0)"
DETAIL_NO_CANDIDATE = "nierozstrzygnięte: brak kwalifikującego się kandydata (0/2400 par)"
DETAIL_INSUFFICIENT_PRECISION = "nierozstrzygnięte: brak precyzji pomiaru"
DETAIL_HOLDOUT_IMPRECISE = "nierozstrzygnięte: brak precyzji pomiaru na zbiorze końcowym"

GENERALIZATION_SCOPE_SINGLE_PAIR = "single_pair_only_no_cross_head_generalization"
GENERALIZATION_NOTICE_PL = (
    "Jedna potwierdzona para nie wystarcza do uogólnienia wyniku na inne głowice "
    "ani na inne rodziny reguł."
)

_BOOTSTRAP_CHUNK = 512


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------


class ProtocolError(Exception):
    """Base error for the 2,400-pair protocol."""


class ProtocolLockError(ProtocolError):
    """Raised when SHA-256 lock verification or pre-registered integrity fails."""


class HoldoutVaultAlreadyOpenedError(ProtocolError):
    """Raised when attempting to open a permanently sealed 432-doc holdout vault twice."""


class HoldoutRefusedError(ProtocolError):
    """Raised when calling strict open on a vault whose prerequisite gates did not pass."""


# ---------------------------------------------------------------------------
# Validation & Canonical Hashing Utilities (never relies on assert / safe under -O)
# ---------------------------------------------------------------------------


def _require(condition: bool, message: str, exc_type: type[Exception] = ValueError) -> None:
    if not condition:
        raise exc_type(message)


def _is_valid_sha256_hex(val: Any) -> bool:
    return (
        isinstance(val, str)
        and len(val) == 64
        and all(ch in "0123456789abcdef" for ch in val)
    )


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 JSON bytes with strict NaN/Inf rejection."""
    text = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def sha256_canonical(obj: Any) -> str:
    """SHA-256 hex digest of canonical JSON representation."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def sha256_ndarray(arr: np.ndarray) -> str:
    """SHA-256 hex digest of array dtype, shape, and C-contiguous little-endian bytes."""
    contig = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(contig.dtype).encode("ascii"))
    h.update(b"|")
    h.update(",".join(str(d) for d in contig.shape).encode("ascii"))
    h.update(b"|")
    h.update(contig.tobytes())
    return h.hexdigest()


def pair_index_to_triple(head_idx: int, rule_idx: int, rule_families: tuple[str, ...] = RULE_FAMILIES) -> tuple[int, int, str]:
    """Convert flat head_idx (0..479) and rule_idx (0..4) to (layer, head, rule_family)."""
    _require(0 <= head_idx < N_HEADS, f"head_idx out of range: {head_idx}")
    _require(0 <= rule_idx < len(rule_families), f"rule_idx out of range: {rule_idx}")
    layer, head = divmod(head_idx, N_HEADS_PER_LAYER)
    return (int(layer), int(head), str(rule_families[rule_idx]))


def triple_to_indices(
    pair: tuple[int, int, str],
    rule_families: tuple[str, ...] = RULE_FAMILIES,
) -> tuple[int, int]:
    """Convert (layer, head, rule_family) to (head_idx, rule_idx)."""
    _require(
        isinstance(pair, (tuple, list)) and len(pair) == 3,
        f"Invalid pair specification: {pair!r}",
    )
    layer, head, rule_name = pair
    _require(type(layer) is int and 0 <= layer < N_LAYERS, f"Invalid layer: {layer!r}")
    _require(
        type(head) is int and 0 <= head < N_HEADS_PER_LAYER,
        f"Invalid head: {head!r}",
    )
    _require(
        type(rule_name) is str and rule_name in rule_families,
        f"Invalid rule_family: {rule_name!r}",
    )
    return layer * N_HEADS_PER_LAYER + head, rule_families.index(rule_name)


# ---------------------------------------------------------------------------
# Pure-Python Exact Student-t Upper Tail & Critical Value (No SciPy Required)
# ---------------------------------------------------------------------------


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) via modified Lentz continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _reg_inc_beta(b, a, 1.0 - x)

    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)

    fpmin = 1e-300
    eps = 1e-14
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, 500):
        m2 = 2 * m
        # Even step
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        # Odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break

    return max(0.0, min(1.0, bt * h / a))


def student_t_sf(t_val: float, df: int) -> float:
    """Exact one-sided upper tail probability P(T >= t_val) for T ~ Student-t(df)."""
    _require(type(df) is int and df >= 1, f"df must be an int >= 1, got {df!r}")
    if math.isnan(t_val):
        return 1.0
    if math.isinf(t_val):
        return 0.0 if t_val > 0.0 else 1.0
    if t_val == 0.0:
        return 0.5
    x = df / (df + t_val * t_val)
    tail = 0.5 * _reg_inc_beta(0.5 * df, 0.5, x)
    return tail if t_val > 0.0 else 1.0 - tail


def student_t_crit_one_sided(df: int, alpha: float) -> float:
    """Exact one-sided critical value t* such that P(T >= t*) == alpha (0 < alpha < 0.5)."""
    _require(type(df) is int and df >= 1, f"df must be an int >= 1, got {df!r}")
    _require(0.0 < alpha < 0.5, f"alpha must be strictly in (0, 0.5), got {alpha!r}")
    lo = 0.0
    hi = 1.0
    while student_t_sf(hi, df) > alpha:
        hi *= 2.0
        if hi > 1e12:
            break
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if student_t_sf(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Pre-Registered Protocol Configuration (Immutable)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProtocolConfig:
    """Immutable pre-registered parameters for the 480 x 5 = 2,400-pair protocol."""

    protocol_version: str = PROTOCOL_VERSION
    model_name: str = MODEL_NAME
    n_layers: int = N_LAYERS
    n_heads_per_layer: int = N_HEADS_PER_LAYER
    rule_families: tuple[str, ...] = RULE_FAMILIES
    max_selected_pairs: int = 1
    domains: tuple[str, ...] = DOMAINS
    holdout_n_docs: int = HOLDOUT_N_DOCS

    # Gate 0: Cross-process repeatability
    replay_tol: float = 0.0
    max_ulp_tol: int = 0
    min_repeatability_runs: int = 2

    # Gate 1: Measurable calib_mean damage
    tau_damage: float = 0.005
    damage_ci_lower_min: float = 0.0
    max_damage_rel_ci_width: float = 0.80

    # Gate 2: >= 80% recovery & measurement precision
    min_recovery: float = 0.80
    max_recovery_ci_width: float = 0.15

    # Gate 3: Beats simpler replacements
    control_margin_min: float = 0.0

    # Multiple-testing control (Stage A screening -> Stage V validation)
    alpha_stage_a_fwer: float = 0.05
    alpha_stage_v_fwer: float = 0.05
    alpha_holdout: float = 0.05
    stage_a_max_shortlist: int = 10

    # Bootstrap settings (deterministic PCG64)
    bootstrap_draws_stage_a: int = 2000
    bootstrap_draws_stage_v: int = 4000
    bootstrap_draws_holdout: int = 10000
    bootstrap_seed: int = 20270360

    def __post_init__(self) -> None:
        _require(self.n_layers == N_LAYERS, f"n_layers must be {N_LAYERS}")
        _require(
            self.n_heads_per_layer == N_HEADS_PER_LAYER,
            f"n_heads_per_layer must be {N_HEADS_PER_LAYER}",
        )
        _require(
            len(self.rule_families) == N_RULE_FAMILIES
            and len(set(self.rule_families)) == N_RULE_FAMILIES,
            f"Exactly {N_RULE_FAMILIES} unique rule_families required.",
        )
        _require(
            self.max_selected_pairs == 1,
            "Pre-registered invariant violated: max_selected_pairs MUST equal 1 (select <= 1 pair).",
        )
        _require(self.domains == DOMAINS, f"domains must be {DOMAINS}")
        _require(
            self.holdout_n_docs == HOLDOUT_N_DOCS and self.holdout_n_docs % 3 == 0,
            f"holdout_n_docs must be {HOLDOUT_N_DOCS}.",
        )
        _require(self.replay_tol >= 0.0 and math.isfinite(self.replay_tol), "Invalid replay_tol")
        _require(type(self.max_ulp_tol) is int and self.max_ulp_tol >= 0, "Invalid max_ulp_tol")
        _require(
            type(self.min_repeatability_runs) is int and self.min_repeatability_runs >= 2,
            "min_repeatability_runs must be >= 2",
        )
        _require(self.tau_damage > 0.0 and math.isfinite(self.tau_damage), "tau_damage must be > 0")
        _require(0.0 < self.min_recovery < 1.0, "min_recovery must be in (0, 1)")
        _require(
            self.max_recovery_ci_width > 0.0 and math.isfinite(self.max_recovery_ci_width),
            "max_recovery_ci_width must be > 0",
        )
        _require(
            self.max_damage_rel_ci_width > 0.0 and math.isfinite(self.max_damage_rel_ci_width),
            "max_damage_rel_ci_width must be > 0",
        )
        _require(0.0 < self.alpha_stage_a_fwer < 0.5, "alpha_stage_a_fwer must be in (0, 0.5)")
        _require(0.0 < self.alpha_stage_v_fwer < 0.5, "alpha_stage_v_fwer must be in (0, 0.5)")
        _require(0.0 < self.alpha_holdout < 0.5, "alpha_holdout must be in (0, 0.5)")
        _require(
            type(self.stage_a_max_shortlist) is int and self.stage_a_max_shortlist >= 1,
            "stage_a_max_shortlist must be >= 1",
        )
        for fld_name in (
            "bootstrap_draws_stage_a",
            "bootstrap_draws_stage_v",
            "bootstrap_draws_holdout",
        ):
            val = getattr(self, fld_name)
            _require(type(val) is int and val >= 200, f"{fld_name} must be int >= 200")

    @property
    def n_heads(self) -> int:
        return self.n_layers * self.n_heads_per_layer

    @property
    def n_total_pairs(self) -> int:
        return self.n_heads * len(self.rule_families)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["rule_families"] = list(self.rule_families)
        d["domains"] = list(self.domains)
        return d

    def sha256(self) -> str:
        return sha256_canonical(self.to_dict())


# ---------------------------------------------------------------------------
# Gate 0: Cross-Process IEEE-754 Repeatability Check
# ---------------------------------------------------------------------------


def max_ulp_distance(a: np.ndarray, b: np.ndarray) -> int:
    """Exact maximum IEEE-754 ULP distance between two finite float32/float64 arrays.

    Treats +0.0 and -0.0 as 0 ULP apart and handles sign crossings exactly in unsigned
    integer space (zero overflow risk).
    """
    arr_a = np.asarray(a)
    arr_b = np.asarray(b)
    _require(arr_a.shape == arr_b.shape, f"Shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    _require(arr_a.dtype == arr_b.dtype, f"Dtype mismatch: {arr_a.dtype} vs {arr_b.dtype}")
    _require(
        arr_a.dtype in (np.float32, np.float64),
        f"max_ulp_distance supports float32 or float64, got {arr_a.dtype}",
    )
    _require(
        bool(np.all(np.isfinite(arr_a))) and bool(np.all(np.isfinite(arr_b))),
        "Repeatability arrays must contain only finite values (no NaN/Inf).",
    )
    if arr_a.size == 0:
        return 0

    # Normalize -0.0 -> +0.0
    fa = np.where(arr_a == 0.0, np.zeros_like(arr_a), arr_a)
    fb = np.where(arr_b == 0.0, np.zeros_like(arr_b), arr_b)

    if arr_a.dtype == np.float64:
        uint_dt = np.uint64
        sign_bit = np.uint64(1 << 63)
    else:
        uint_dt = np.uint32
        sign_bit = np.uint32(1 << 31)

    ba = np.ascontiguousarray(fa).view(uint_dt)
    bb = np.ascontiguousarray(fb).view(uint_dt)

    # Monotonic unsigned ordering:
    #   non-negative (sign=0): bits + sign_bit      (+0.0 -> sign_bit, +min -> sign_bit+1)
    #   negative     (sign=1): sign_bit - (bits - sign_bit)  (-min -> sign_bit-1)
    oa = np.where(ba < sign_bit, ba + sign_bit, sign_bit - (ba - sign_bit))
    ob = np.where(bb < sign_bit, bb + sign_bit, sign_bit - (bb - sign_bit))
    diff = np.where(oa >= ob, oa - ob, ob - oa)
    return int(diff.max())


def evaluate_gate0_repeatability(
    process_runs: list[np.ndarray],
    config: ProtocolConfig,
) -> dict[str, Any]:
    """Evaluate Gate 0 cross-process repeatability across >= 2 fresh process outputs."""
    _require(
        isinstance(process_runs, (list, tuple))
        and len(process_runs) >= config.min_repeatability_runs,
        f"Gate 0 requires at least {config.min_repeatability_runs} independent process runs.",
    )
    ref = np.asarray(process_runs[0])
    _require(ref.size > 0, "Gate 0 repeatability array must be non-empty.")
    _require(
        ref.dtype in (np.float32, np.float64),
        f"Gate 0 repeatability arrays must be float32/float64, got {ref.dtype}",
    )

    all_finite = bool(np.all(np.isfinite(ref)))
    max_ulp = 0
    max_abs_diff = 0.0
    per_pair_comparisons: list[dict[str, Any]] = []
    run_digests = [sha256_ndarray(ref)]

    for run_idx in range(1, len(process_runs)):
        cur = np.asarray(process_runs[run_idx])
        _require(cur.shape == ref.shape, f"Run {run_idx} shape mismatch: {cur.shape} vs {ref.shape}")
        _require(cur.dtype == ref.dtype, f"Run {run_idx} dtype mismatch: {cur.dtype} vs {ref.dtype}")
        run_digests.append(sha256_ndarray(cur))
        cur_finite = bool(np.all(np.isfinite(cur)))
        if not (all_finite and cur_finite):
            all_finite = False
            per_pair_comparisons.append(
                {"ref_run": 0, "other_run": run_idx, "finite": False, "max_ulp": None, "max_abs_diff": None}
            )
            continue
        ulp = max_ulp_distance(ref, cur)
        adiff = float(np.max(np.abs(cur - ref)))
        max_ulp = max(max_ulp, ulp)
        max_abs_diff = max(max_abs_diff, adiff)
        per_pair_comparisons.append(
            {
                "ref_run": 0,
                "other_run": run_idx,
                "finite": True,
                "max_ulp": ulp,
                "max_abs_diff": adiff,
            }
        )

    passed = (
        all_finite
        and max_ulp <= config.max_ulp_tol
        and max_abs_diff <= config.replay_tol
    )

    record = {
        "gate": "Gate0_Repeatability",
        "passed": passed,
        "n_runs": len(process_runs),
        "dtype": str(ref.dtype),
        "shape": list(ref.shape),
        "all_finite": all_finite,
        "max_ulp": max_ulp if all_finite else None,
        "max_ulp_tol": config.max_ulp_tol,
        "max_abs_diff": max_abs_diff if all_finite else None,
        "replay_tol": config.replay_tol,
        "run_digests": run_digests,
        "comparisons": per_pair_comparisons,
    }
    record["digest_sha256"] = sha256_canonical(record)
    return record


def run_cross_process_repeatability_probe(
    *,
    seed: int = 20270360,
    n_runs: int = 2,
    n_seqs: int = 16,
    n_heads: int = N_HEADS,
    python_exe: str | None = None,
) -> list[np.ndarray]:
    """Spawn `n_runs` genuinely fresh isolated Python subprocesses (-I -B) computing
    a deterministic synthetic probe matrix (n_seqs x n_heads) to verify real OS-level
    cross-process repeatability (0 ULP).
    """
    exe = python_exe or sys.executable
    snippet = (
        "import json, numpy as np; "
        f"rng = np.random.Generator(np.random.PCG64({int(seed)})); "
        f"x = rng.normal(0.0, 1.0, size=({int(n_seqs)}, 32)).astype(np.float64); "
        f"w = rng.normal(0.0, 0.25, size=(32, {int(n_heads)})).astype(np.float64); "
        "y = np.logaddexp(0.0, x @ w) + 1.5; "
        "print(y.tobytes().hex())"
    )
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    outputs: list[np.ndarray] = []
    for _ in range(n_runs):
        proc = subprocess.run(
            [exe, "-I", "-B", "-c", snippet],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        raw = bytes.fromhex(proc.stdout.strip())
        arr = np.frombuffer(raw, dtype=np.float64).reshape((n_seqs, n_heads)).copy()
        outputs.append(arr)
    return outputs


# ---------------------------------------------------------------------------
# Split Data Container (480 heads x 5 rules = 2,400 pairs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitNLLTensor:
    """Paired per-document NLL arrays for all 480 heads x 5 rule families on one split.

    Documents are ordered canonically as 3 equal-sized domain blocks:
      [0 : n_d)          -> wiki
      [n_d : 2 * n_d)    -> dialog
      [2 * n_d : 3 * n_d)-> python
    """

    split_name: str
    n_docs: int
    domains: tuple[str, ...]
    base: np.ndarray              # shape (N,)
    calib_mean: np.ndarray        # shape (N, 480)
    zero: np.ndarray              # shape (N, 480)
    rule: np.ndarray              # shape (N, 480, 5)
    foreign_rule: np.ndarray      # shape (N, 480, 5)
    simpler_subrule: np.ndarray   # shape (N, 480, 5)
    doc_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require(self.domains == DOMAINS, f"domains must be {DOMAINS}")
        _require(
            type(self.n_docs) is int and self.n_docs >= 6 and self.n_docs % 3 == 0,
            f"n_docs must be a multiple of 3 and >= 6, got {self.n_docs}",
        )
        _require(
            self.doc_ids is not None
            and isinstance(self.doc_ids, Sequence)
            and not isinstance(self.doc_ids, (str, bytes, bytearray)),
            (
                "doc_ids must be explicitly provided as a non-str/bytes sequence of "
                f"length {self.n_docs}, got {type(self.doc_ids).__name__}."
            ),
        )
        doc_ids_tuple = tuple(self.doc_ids)
        _require(
            len(doc_ids_tuple) == self.n_docs,
            f"doc_ids must have length {self.n_docs}, got {len(doc_ids_tuple)}.",
        )
        _require(
            all(isinstance(d, str) and len(d.strip()) > 0 for d in doc_ids_tuple),
            "Every doc_id in SplitNLLTensor must be a non-empty str.",
        )
        _require(
            len(set(doc_ids_tuple)) == self.n_docs,
            f"Duplicate doc_ids detected inside split {self.split_name!r}.",
        )
        if type(self.doc_ids) is not tuple:
            object.__setattr__(self, "doc_ids", doc_ids_tuple)
        expected_shapes = {
            "base": (self.n_docs,),
            "calib_mean": (self.n_docs, N_HEADS),
            "zero": (self.n_docs, N_HEADS),
            "rule": (self.n_docs, N_HEADS, N_RULE_FAMILIES),
            "foreign_rule": (self.n_docs, N_HEADS, N_RULE_FAMILIES),
            "simpler_subrule": (self.n_docs, N_HEADS, N_RULE_FAMILIES),
        }
        for name, shape in expected_shapes.items():
            arr = getattr(self, name)
            _require(isinstance(arr, np.ndarray), f"{name} must be an np.ndarray")
            _require(arr.shape == shape, f"{name} shape {arr.shape} != expected {shape}")
            _require(arr.dtype == np.float64, f"{name} dtype must be float64, got {arr.dtype}")
            _require(
                bool(np.all(np.isfinite(arr))) and bool(np.all(arr >= 0.0)),
                f"{name} must contain finite non-negative NLL values.",
            )

    @property
    def per_domain(self) -> int:
        return self.n_docs // 3

    def extract_pair_vectors(self, head_idx: int, rule_idx: int) -> dict[str, np.ndarray]:
        """Extract paired (N,) arrays for a single (head_idx, rule_idx) candidate."""
        return {
            "base": self.base,
            "calib_mean": self.calib_mean[:, head_idx],
            "zero": self.zero[:, head_idx],
            "rule": self.rule[:, head_idx, rule_idx],
            "foreign_rule": self.foreign_rule[:, head_idx, rule_idx],
            "simpler_subrule": self.simpler_subrule[:, head_idx, rule_idx],
        }

    def array_content_sha256(self) -> str:
        """SHA-256 of the raw NLL arrays independent of split_name/doc_ids (catches copied splits)."""
        return sha256_canonical(
            {
                "n_docs": self.n_docs,
                "base": sha256_ndarray(self.base),
                "calib_mean": sha256_ndarray(self.calib_mean),
                "zero": sha256_ndarray(self.zero),
                "rule": sha256_ndarray(self.rule),
                "foreign_rule": sha256_ndarray(self.foreign_rule),
                "simpler_subrule": sha256_ndarray(self.simpler_subrule),
            }
        )

    def content_sha256(self) -> str:
        return sha256_canonical(
            {
                "split_name": self.split_name,
                "n_docs": self.n_docs,
                "doc_ids": list(self.doc_ids),
                "base": sha256_ndarray(self.base),
                "calib_mean": sha256_ndarray(self.calib_mean),
                "zero": sha256_ndarray(self.zero),
                "rule": sha256_ndarray(self.rule),
                "foreign_rule": sha256_ndarray(self.foreign_rule),
                "simpler_subrule": sha256_ndarray(self.simpler_subrule),
            }
        )


# ---------------------------------------------------------------------------
# Single-Pair Stratified Paired Bootstrap & Gate 1/2/3 Evaluator
# ---------------------------------------------------------------------------


def _centered_equal_third(arr_3_by_k: np.ndarray) -> np.ndarray:
    """Exact-preserving equal-1/3 domain combination along axis 0 (shape (3, ...))."""
    a0 = arr_3_by_k[0]
    return a0 + ((arr_3_by_k[1] - a0) + (arr_3_by_k[2] - a0)) / 3.0


def _stratified_bootstrap_means(
    mat: np.ndarray,
    *,
    draws: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified paired bootstrap across 3 equal-sized domains.

    Args:
        mat: shape (N, C) where N = 3 * n_d, ordered [wiki, dialog, python].
        draws: number of bootstrap replicates.
        seed: PCG64 seed.

    Returns:
        (point_means: (C,), boot_means: (draws, C)) with exact 1/3 domain weighting.
    """
    n_docs, n_cols = mat.shape
    _require(n_docs % 3 == 0 and n_docs >= 6, "n_docs must be multiple of 3 and >= 6")
    n_d = n_docs // 3
    by_dom = mat.reshape((3, n_d, n_cols))

    # Point means (exact for constant columns)
    dom_refs = by_dom[:, 0, :]  # (3, C)
    dom_centered = by_dom - dom_refs[:, None, :]
    dom_point = dom_refs + dom_centered.mean(axis=1)  # (3, C)
    point_means = _centered_equal_third(dom_point)

    rng = np.random.Generator(np.random.PCG64(seed))
    dom_samples = np.empty((3, draws, n_cols), dtype=np.float64)
    for d in range(3):
        ref_d = dom_refs[d]
        cent_d = dom_centered[d]
        for offset in range(0, draws, _BOOTSTRAP_CHUNK):
            end = min(offset + _BOOTSTRAP_CHUNK, draws)
            b = end - offset
            idx = rng.integers(n_d, size=(b, n_d))
            dom_samples[d, offset:end] = ref_d + cent_d[idx].mean(axis=1)

    boot_means = _centered_equal_third(dom_samples)
    return point_means, boot_means


def evaluate_single_pair_bootstrap(
    vectors: dict[str, np.ndarray],
    config: ProtocolConfig,
    *,
    draws: int,
    alpha: float,
    seed: int,
    pair_triple: tuple[int, int, str],
    stage_label: str,
) -> dict[str, Any]:
    """Full stratified paired bootstrap evaluation of Gate 1, Gate 2, and Gate 3 for 1 pair."""
    base = vectors["base"]
    calib_mean = vectors["calib_mean"]
    zero = vectors["zero"]
    rule = vectors["rule"]
    foreign_rule = vectors["foreign_rule"]
    simpler_subrule = vectors["simpler_subrule"]

    damage = calib_mean - base
    rule_loss = rule - base
    zero_damage = zero - base
    vs_zero = zero - rule
    vs_calib_mean = calib_mean - rule
    vs_foreign = foreign_rule - rule
    vs_simpler = simpler_subrule - rule

    # Exact division by 5.0 when min_recovery == 0.80 (avoids binary 0.2 rounding drift)
    if config.min_recovery == 0.80:
        recovery_slack = damage / 5.0 - rule_loss
    else:
        recovery_slack = damage * (1.0 - config.min_recovery) - rule_loss

    col_names = (
        "damage",
        "rule_loss",
        "recovery_slack",
        "vs_zero",
        "vs_calib_mean",
        "vs_foreign",
        "vs_simpler",
        "zero_damage",
    )
    mat = np.column_stack(
        [
            damage,
            rule_loss,
            recovery_slack,
            vs_zero,
            vs_calib_mean,
            vs_foreign,
            vs_simpler,
            zero_damage,
        ]
    )

    with np.errstate(over="raise", invalid="raise"):
        point_means, boot_means = _stratified_bootstrap_means(mat, draws=draws, seed=seed)

    lo_pct = 100.0 * (alpha / 2.0)
    hi_pct = 100.0 * (1.0 - alpha / 2.0)
    ci_lo, ci_hi = np.percentile(boot_means, (lo_pct, hi_pct), axis=0, method="linear")

    stats: dict[str, dict[str, Any]] = {}
    for j, name in enumerate(col_names):
        stats[name] = {
            "mean": float(point_means[j]),
            "ci_lo": float(ci_lo[j]),
            "ci_hi": float(ci_hi[j]),
            "ci_width": float(ci_hi[j] - ci_lo[j]),
        }

    # --- Gate 1: Measurable calib_mean damage ---
    dmg_boot = boot_means[:, 0]
    all_boot_damage_pos = bool(np.all(dmg_boot > 0.0))
    dmg_mean = stats["damage"]["mean"]
    dmg_lo = stats["damage"]["ci_lo"]
    dmg_hi = stats["damage"]["ci_hi"]
    dmg_width = stats["damage"]["ci_width"]
    dmg_rel_width: float | None = (dmg_width / dmg_mean) if dmg_mean > 0.0 else None

    if (
        dmg_mean >= config.tau_damage
        and dmg_lo > config.damage_ci_lower_min
        and all_boot_damage_pos
        and dmg_rel_width is not None
        and dmg_rel_width <= config.max_damage_rel_ci_width
    ):
        gate1_status = "pass"
        gate1_reason = "ok"
    elif dmg_hi < config.tau_damage or dmg_hi <= config.damage_ci_lower_min:
        gate1_status = "fail"
        gate1_reason = "damage_below_threshold"
    else:
        gate1_status = "insufficient_precision"
        gate1_reason = "noisy_damage_ci"

    # --- Gate 2: >= 80% recovery of calib_mean damage & precision check ---
    rec_point: float | None = (
        float(stats["vs_calib_mean"]["mean"] / dmg_mean) if dmg_mean > 0.0 else None
    )
    if rec_point is not None and not math.isfinite(rec_point):
        rec_point = None

    # Diagnostic only: rec_vs_zero (NOT a passing gate!)
    zd_mean = stats["zero_damage"]["mean"]
    rec_vs_zero_point: float | None = (
        float(stats["vs_zero"]["mean"] / zd_mean) if zd_mean > 0.0 else None
    )
    if rec_vs_zero_point is not None and not math.isfinite(rec_vs_zero_point):
        rec_vs_zero_point = None

    rec_ci_lo: float | None = None
    rec_ci_hi: float | None = None
    rec_ci_width: float | None = None
    if all_boot_damage_pos:
        rec_boot = boot_means[:, 4] / dmg_boot  # vs_calib_mean / damage
        r_lo, r_hi = np.percentile(rec_boot, (lo_pct, hi_pct), method="linear")
        rec_ci_lo = float(r_lo)
        rec_ci_hi = float(r_hi)
        rec_ci_width = float(r_hi - r_lo)

    slack_lo = stats["recovery_slack"]["ci_lo"]
    slack_hi = stats["recovery_slack"]["ci_hi"]

    if gate1_status == "fail":
        gate2_status = "fail"
        gate2_reason = "gate1_damage_failed"
    elif not all_boot_damage_pos or rec_point is None or rec_ci_lo is None or rec_ci_hi is None:
        gate2_status = "insufficient_precision"
        gate2_reason = "unstable_damage_denominator"
    elif (
        rec_point >= config.min_recovery
        and rec_ci_lo >= config.min_recovery
        and slack_lo >= 0.0
        and rec_ci_width is not None
        and rec_ci_width <= config.max_recovery_ci_width
    ):
        gate2_status = "pass"
        gate2_reason = "ok"
    elif rec_ci_hi < config.min_recovery and slack_hi < 0.0:
        gate2_status = "fail"
        gate2_reason = "recovery_below_80pct"
    else:
        gate2_status = "insufficient_precision"
        if rec_ci_width is not None and rec_ci_width > config.max_recovery_ci_width:
            gate2_reason = "recovery_ci_too_wide"
        else:
            gate2_reason = "recovery_ci_straddles_80pct"

    # --- Gate 3: Beats simpler replacements ---
    control_keys = ("vs_zero", "vs_calib_mean", "vs_foreign", "vs_simpler")
    control_statuses: dict[str, str] = {}
    for ck in control_keys:
        c_lo = stats[ck]["ci_lo"]
        c_hi = stats[ck]["ci_hi"]
        if c_lo > config.control_margin_min:
            control_statuses[ck] = "pass"
        elif c_hi <= config.control_margin_min:
            control_statuses[ck] = "fail"
        else:
            control_statuses[ck] = "insufficient_precision"

    if all(v == "pass" for v in control_statuses.values()):
        gate3_status = "pass"
    elif any(v == "fail" for v in control_statuses.values()):
        gate3_status = "fail"
    else:
        gate3_status = "insufficient_precision"

    # --- Combined Candidate Status ---
    gate_statuses = (gate1_status, gate2_status, gate3_status)
    if all(s == "pass" for s in gate_statuses):
        overall_status = "pass"
    elif any(s == "fail" for s in gate_statuses):
        overall_status = "fail"
    else:
        overall_status = "insufficient_precision"

    return {
        "stage": stage_label,
        "pair": list(pair_triple),
        "n_docs": int(len(base)),
        "ci_level": float(1.0 - alpha),
        "bootstrap_draws": int(draws),
        "bootstrap_seed": int(seed),
        "overall_status": overall_status,
        "gate1_damage": {
            "status": gate1_status,
            "reason": gate1_reason,
            "tau_damage": config.tau_damage,
            "mean": dmg_mean,
            "ci_lo": dmg_lo,
            "ci_hi": dmg_hi,
            "ci_width": dmg_width,
            "rel_ci_width": dmg_rel_width,
            "max_rel_ci_width": config.max_damage_rel_ci_width,
            "all_boot_damage_positive": all_boot_damage_pos,
        },
        "gate2_recovery": {
            "status": gate2_status,
            "reason": gate2_reason,
            "min_recovery": config.min_recovery,
            "rec_vs_mean": rec_point,
            "rec_ci_lo": rec_ci_lo,
            "rec_ci_hi": rec_ci_hi,
            "rec_ci_width": rec_ci_width,
            "max_rec_ci_width": config.max_recovery_ci_width,
            "recovery_slack": stats["recovery_slack"],
            "diagnostic_rec_vs_zero": rec_vs_zero_point,
        },
        "gate3_controls": {
            "status": gate3_status,
            "per_control_status": control_statuses,
            "vs_zero": stats["vs_zero"],
            "vs_calib_mean": stats["vs_calib_mean"],
            "vs_foreign": stats["vs_foreign"],
            "vs_simpler": stats["vs_simpler"],
        },
        "rule_loss": stats["rule_loss"],
    }


# ---------------------------------------------------------------------------
# Stage A: Vectorized 2,400-Pair FWER Screening
# ---------------------------------------------------------------------------


def _stratified_mean_se_t(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact equal-1/3 stratified mean, standard error, and paired t-stat along axis 0.

    arr has shape (N, ...) with N = 3 * n_d.
    """
    n_docs = arr.shape[0]
    n_d = n_docs // 3
    by_dom = arr.reshape((3, n_d, *arr.shape[1:]))
    dom_means = by_dom.mean(axis=1)  # (3, ...)
    mean_all = _centered_equal_third(dom_means)
    dom_vars = by_dom.var(axis=1, ddof=1)  # (3, ...)
    # Var(mean_all) = (1/9) * sum_d (s_d^2 / n_d)
    se = np.sqrt(dom_vars.sum(axis=0) / (9.0 * n_d))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = np.where(
            se > 0.0,
            mean_all / se,
            np.where(mean_all > 0.0, np.inf, np.where(mean_all < 0.0, -np.inf, 0.0)),
        )
    return mean_all, se, t_stat


def _stratified_welch_satterthwaite_df(arr: np.ndarray) -> np.ndarray:
    """Welch-Satterthwaite effective degrees of freedom across the 3 equal-sized domains.

    Always satisfies (n_d - 1) <= df_ws <= 3 * (n_d - 1) = N - 3 when sum(s_d^2) > 0.
    """
    n_docs = arr.shape[0]
    n_d = n_docs // 3
    by_dom = arr.reshape((3, n_d, *arr.shape[1:]))
    dom_vars = by_dom.var(axis=1, ddof=1)  # (3, ...)
    sum_v = dom_vars.sum(axis=0)
    sum_v2 = np.square(dom_vars).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        df_ws = np.where(sum_v2 > 0.0, (n_d - 1.0) * np.square(sum_v) / sum_v2, float(n_d - 1))
    return df_ws


def _safe_t_json(val: float) -> float | str:
    """Serialize finite t-statistic as float, or '+inf'/'-inf' for exact zero-variance contrasts."""
    f = float(val)
    if math.isfinite(f):
        return f
    return "+inf" if f > 0.0 else "-inf"


def run_stage_a_screening(
    split_a: SplitNLLTensor,
    config: ProtocolConfig,
) -> dict[str, Any]:
    """Vectorized Stage-A screening over all 480 x 5 = 2,400 pairs with FWER control.

    Uses conservative Behrens-Fisher supremum degrees of freedom `df = split_a.per_domain - 1`
    (47 for 144 docs / 48 per domain), which bounds the normal H0 tail across all domain
    variance configurations (sigma_0^2, sigma_1^2, sigma_2^2) including single-domain dominance.
    """
    df = split_a.per_domain - 1
    df_equal_var_ref = split_a.n_docs - 3
    alpha_head = config.alpha_stage_a_fwer / config.n_heads
    alpha_pair = config.alpha_stage_a_fwer / config.n_total_pairs
    t_crit_head = student_t_crit_one_sided(df, alpha_head)
    t_crit_pair = student_t_crit_one_sided(df, alpha_pair)
    t_crit_95 = student_t_crit_one_sided(df, 0.025)

    # Head-level damage: shape (N, 480)
    damage_h = split_a.calib_mean - split_a.base[:, None]
    zero_dmg_h = split_a.zero - split_a.base[:, None]
    mu_dmg_h, se_dmg_h, t_dmg_h = _stratified_mean_se_t(damage_h)
    mu_zd_h, _, _ = _stratified_mean_se_t(zero_dmg_h)

    # Pair-level contrasts: shape (N, 480, 5)
    rule_loss = split_a.rule - split_a.base[:, None, None]
    if config.min_recovery == 0.80:
        slack = damage_h[:, :, None] / 5.0 - rule_loss
    else:
        slack = damage_h[:, :, None] * (1.0 - config.min_recovery) - rule_loss

    vs_zero = split_a.zero[:, :, None] - split_a.rule
    vs_mean = split_a.calib_mean[:, :, None] - split_a.rule
    vs_foreign = split_a.foreign_rule - split_a.rule
    vs_simpler = split_a.simpler_subrule - split_a.rule

    mu_slack, _, t_slack = _stratified_mean_se_t(slack)
    mu_vz, _, t_vz = _stratified_mean_se_t(vs_zero)
    mu_vm, _, t_vm = _stratified_mean_se_t(vs_mean)
    mu_vf, _, t_vf = _stratified_mean_se_t(vs_foreign)
    mu_vs, _, t_vs = _stratified_mean_se_t(vs_simpler)

    mu_dmg = mu_dmg_h[:, None]  # (480, 1) broadcasts to (480, 5)
    t_dmg = t_dmg_h[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        rec_vs_mean = np.where(mu_dmg > 0.0, mu_vm / mu_dmg, -np.inf)
        rec_vs_zero = np.where(mu_zd_h[:, None] > 0.0, mu_vz / mu_zd_h[:, None], -np.inf)

    # Gate masks on Stage A
    head_gate1_fwer = (mu_dmg_h >= config.tau_damage) & (t_dmg_h > t_crit_head)
    pair_gate1_fwer = head_gate1_fwer[:, None] & np.ones((1, N_RULE_FAMILIES), dtype=bool)
    pair_gate2_fwer = (rec_vs_mean >= config.min_recovery) & (t_slack > t_crit_pair)
    pair_gate3_fwer = (
        (mu_vz > config.control_margin_min)
        & (mu_vm > config.control_margin_min)
        & (mu_vf > config.control_margin_min)
        & (mu_vs > config.control_margin_min)
        & (t_vz > t_crit_pair)
        & (t_vm > t_crit_pair)
        & (t_vf > t_crit_pair)
        & (t_vs > t_crit_pair)
    )
    fwer_pass_mask = pair_gate1_fwer & pair_gate2_fwer & pair_gate3_fwer

    # Diagnostic masks
    beats_zero_80_only_mask = (rec_vs_zero >= config.min_recovery) & (
        (rec_vs_mean < config.min_recovery) | (mu_vm <= 0.0)
    )
    point_g1_g2_mask = (mu_dmg >= config.tau_damage) & (rec_vs_mean >= config.min_recovery)
    point_g1_g2_fails_g3_mask = point_g1_g2_mask & (
        (mu_vz <= 0.0) | (mu_vm <= 0.0) | (mu_vf <= 0.0) | (mu_vs <= 0.0)
    )

    # Precision-blocked diagnostic candidates:
    # Genuinely beats simpler/foreign/zero controls at FWER-head level (so pure null noise
    # and decoys do not trigger), yet its damage or 80%-recovery 95% CI straddles the
    # threshold or lacks precision even if its noisy point estimate dipped just below 0.80.
    _, se_dmg_h, _ = _stratified_mean_se_t(damage_h)
    _, se_slack, _ = _stratified_mean_se_t(slack)
    dmg_upper_95 = mu_dmg + t_crit_95 * se_dmg_h[:, None]
    slack_upper_95 = mu_slack + t_crit_95 * se_slack
    precision_candidate_mask = (
        (~fwer_pass_mask)
        & (dmg_upper_95 >= config.tau_damage)
        & (slack_upper_95 >= 0.0)
        & (mu_vz > 0.0)
        & (mu_vf > 0.0)
        & (mu_vs > 0.0)
        & (t_vz > t_crit_head)
        & (t_vf > t_crit_head)
        & (t_vs > t_crit_head)
    )

    # Collect & rank FWER survivors deterministically (up to stage_a_max_shortlist)
    fwer_coords = np.argwhere(fwer_pass_mask)
    ranked_fwer: list[tuple[float, float, int, int]] = []
    for h_idx, r_idx in fwer_coords:
        ranked_fwer.append(
            (float(t_slack[h_idx, r_idx]), float(rec_vs_mean[h_idx, r_idx]), int(h_idx), int(r_idx))
        )
    ranked_fwer.sort(key=lambda x: (-x[0], -x[1], x[2], x[3]))

    shortlist_entries: list[dict[str, Any]] = []
    precision_blocked_entries: list[dict[str, Any]] = []

    for rank_i, (_, _, h_idx, r_idx) in enumerate(ranked_fwer[: config.stage_a_max_shortlist]):
        triple = pair_index_to_triple(h_idx, r_idx, config.rule_families)
        boot = evaluate_single_pair_bootstrap(
            split_a.extract_pair_vectors(h_idx, r_idx),
            config,
            draws=config.bootstrap_draws_stage_a,
            alpha=config.alpha_stage_a_fwer,
            seed=config.bootstrap_seed + 10_000 + h_idx * N_RULE_FAMILIES + r_idx,
            pair_triple=triple,
            stage_label="StageA_Bootstrap_Check",
        )
        entry = {
            "stage_a_rank": rank_i + 1,
            "pair": list(triple),
            "head_idx": h_idx,
            "rule_idx": r_idx,
            "t_damage": _safe_t_json(t_dmg_h[h_idx]),
            "t_recovery_slack": _safe_t_json(t_slack[h_idx, r_idx]),
            "t_vs_zero": _safe_t_json(t_vz[h_idx, r_idx]),
            "t_vs_calib_mean": _safe_t_json(t_vm[h_idx, r_idx]),
            "t_vs_foreign": _safe_t_json(t_vf[h_idx, r_idx]),
            "t_vs_simpler": _safe_t_json(t_vs[h_idx, r_idx]),
            "bootstrap": boot,
        }
        # On Stage A, confirm paired bootstrap damage CI lower bound > 0;
        # even if precision is borderline on Stage A, forward to Stage V for
        # independent confirmation OR flag precision_blocked if Stage A damage CI crosses 0.
        if boot["gate1_damage"]["ci_lo"] > config.damage_ci_lower_min:
            shortlist_entries.append(entry)
        else:
            precision_blocked_entries.append(entry)

    # Also inspect up to 5 precision-blocked candidates (if any) via Stage-A bootstrap
    prec_coords = np.argwhere(precision_candidate_mask)
    ranked_prec: list[tuple[float, int, int]] = [
        (float(rec_vs_mean[h_idx, r_idx]), int(h_idx), int(r_idx))
        for h_idx, r_idx in prec_coords
    ]
    ranked_prec.sort(key=lambda x: (-x[0], x[1], x[2]))
    for _, h_idx, r_idx in ranked_prec[:5]:
        triple = pair_index_to_triple(h_idx, r_idx, config.rule_families)
        boot = evaluate_single_pair_bootstrap(
            split_a.extract_pair_vectors(h_idx, r_idx),
            config,
            draws=config.bootstrap_draws_stage_a,
            alpha=config.alpha_stage_a_fwer,
            seed=config.bootstrap_seed + 20_000 + h_idx * N_RULE_FAMILIES + r_idx,
            pair_triple=triple,
            stage_label="StageA_Precision_Diagnostic",
        )
        if boot["overall_status"] == "insufficient_precision":
            precision_blocked_entries.append(
                {
                    "pair": list(triple),
                    "head_idx": h_idx,
                    "rule_idx": r_idx,
                    "t_damage": _safe_t_json(t_dmg_h[h_idx]),
                    "t_recovery_slack": _safe_t_json(t_slack[h_idx, r_idx]),
                    "bootstrap": boot,
                }
            )

    df_ws_slack = _stratified_welch_satterthwaite_df(slack)
    summary = {
        "stage": "StageA_Screening",
        "split_sha256": split_a.content_sha256(),
        "array_sha256": split_a.array_content_sha256(),
        "doc_ids_sha256": sha256_canonical(list(split_a.doc_ids)),
        "n_docs": split_a.n_docs,
        "df": df,
        "df_equal_var_reference": df_equal_var_ref,
        "n_heads_screened": config.n_heads,
        "n_pairs_screened": config.n_total_pairs,
        "fwer_alpha": config.alpha_stage_a_fwer,
        "t_crit_head_bonferroni": t_crit_head,
        "t_crit_pair_bonferroni": t_crit_pair,
        "diagnostics": {
            "n_heads_passing_gate1_fwer": int(head_gate1_fwer.sum()),
            "n_pairs_beating_zero_80pct_only": int(beats_zero_80_only_mask.sum()),
            "n_pairs_point_g1_g2": int(point_g1_g2_mask.sum()),
            "n_pairs_point_g1_g2_failing_g3_controls": int(point_g1_g2_fails_g3_mask.sum()),
            "n_pairs_passing_fwer_raw": int(fwer_pass_mask.sum()),
            "n_pairs_shortlisted": len(shortlist_entries),
            "n_pairs_precision_blocked": len(precision_blocked_entries),
            "max_t_recovery_slack": _safe_t_json(float(np.max(t_slack))),
            "min_df_welch_satterthwaite_slack": float(np.min(df_ws_slack)),
        },
        "shortlist": shortlist_entries,
        "precision_blocked": precision_blocked_entries,
    }
    summary["digest_sha256"] = sha256_canonical(summary)
    return summary


# ---------------------------------------------------------------------------
# Stage V: Disjoint Validation, Precision Check & Strict <= 1 Selection
# ---------------------------------------------------------------------------


def _stage_v_rank_key(cand: dict[str, Any], config: ProtocolConfig) -> tuple[float, float, float, int, int, int]:
    """Pre-registered deterministic top-1 tie-break key on Stage V (lower tuple wins)."""
    slack_lo = cand["gate2_recovery"]["recovery_slack"]["ci_lo"]
    rec_lo = cand["gate2_recovery"]["rec_ci_lo"]
    simpler_lo = cand["gate3_controls"]["vs_simpler"]["ci_lo"]
    layer, head, rule_name = cand["pair"]
    rule_idx = config.rule_families.index(rule_name)
    return (
        -float(slack_lo),
        -float(rec_lo if rec_lo is not None else -math.inf),
        -float(simpler_lo),
        int(layer),
        int(head),
        int(rule_idx),
    )


def run_stage_v_validation(
    split_v: SplitNLLTensor,
    stage_a_report: dict[str, Any],
    config: ProtocolConfig,
) -> dict[str, Any]:
    """Validate Stage-A shortlist on disjoint Stage-V corpus and select at most 1 pair."""
    _require(
        split_v.content_sha256() != stage_a_report.get("split_sha256"),
        "Stage V split must be strictly disjoint from Stage A (identical split_sha256).",
        ProtocolLockError,
    )
    if "array_sha256" in stage_a_report:
        _require(
            split_v.array_content_sha256() != stage_a_report["array_sha256"],
            "Stage V split NLL arrays are identical to Stage A (possible split reuse).",
            ProtocolLockError,
        )
    if "doc_ids_sha256" in stage_a_report:
        _require(
            sha256_canonical(list(split_v.doc_ids)) != stage_a_report["doc_ids_sha256"],
            "Stage V split doc_ids digest is identical to Stage A (disjoint splits required).",
            ProtocolLockError,
        )
    shortlist = stage_a_report["shortlist"]
    k_short = len(shortlist)
    alpha_v = config.alpha_stage_v_fwer / max(1, k_short)

    evaluations: list[dict[str, Any]] = []
    passing: list[dict[str, Any]] = []
    imprecise: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for item in shortlist:
        h_idx = int(item["head_idx"])
        r_idx = int(item["rule_idx"])
        triple = tuple(item["pair"])
        ev = evaluate_single_pair_bootstrap(
            split_v.extract_pair_vectors(h_idx, r_idx),
            config,
            draws=config.bootstrap_draws_stage_v,
            alpha=alpha_v,
            seed=config.bootstrap_seed + 50_000 + h_idx * N_RULE_FAMILIES + r_idx,
            pair_triple=triple,  # type: ignore[arg-type]
            stage_label="StageV_Validation",
        )
        evaluations.append(ev)
        if ev["overall_status"] == "pass":
            passing.append(ev)
        elif ev["overall_status"] == "insufficient_precision":
            imprecise.append(ev)
        else:
            rejected.append(ev)

    # Strict <= 1 selection rule with pre-registered deterministic tie-break
    passing_sorted = sorted(passing, key=lambda c: _stage_v_rank_key(c, config))
    selected_pairs: list[list[Any]] = []
    runner_up_candidates: list[list[Any]] = []
    if passing_sorted:
        selected_pairs = [passing_sorted[0]["pair"]]
        runner_up_candidates = [c["pair"] for c in passing_sorted[1:]]

    _require(
        len(selected_pairs) <= config.max_selected_pairs,
        "Internal invariant violated: more than 1 pair selected.",
        ProtocolError,
    )

    stage_a_prec_blocked = len(stage_a_report["precision_blocked"]) > 0
    if len(selected_pairs) == 1:
        stage_v_status = "selected_single_pair"
        precision_sufficient = True
        detail = "ok_single_pair_selected"
    elif len(imprecise) > 0 or (k_short == 0 and stage_a_prec_blocked):
        stage_v_status = "insufficient_precision"
        precision_sufficient = False
        detail = DETAIL_INSUFFICIENT_PRECISION
    else:
        stage_v_status = "no_qualifying_candidate"
        precision_sufficient = True  # rejected cleanly, not a precision failure
        detail = DETAIL_NO_CANDIDATE

    report = {
        "stage": "StageV_Validation",
        "split_sha256": split_v.content_sha256(),
        "stage_a_digest": stage_a_report["digest_sha256"],
        "n_docs": split_v.n_docs,
        "shortlist_size": k_short,
        "alpha_stage_v_adjusted": alpha_v,
        "ci_level_adjusted": 1.0 - alpha_v,
        "status": stage_v_status,
        "detail": detail,
        "precision_sufficient": precision_sufficient,
        "n_passing_before_top1_cap": len(passing_sorted),
        "n_imprecise": len(imprecise),
        "n_rejected": len(rejected),
        "selected_pairs": selected_pairs,
        "runner_up_candidates": runner_up_candidates,
        "tie_break_rule": "max ci_lo(recovery_slack), then ci_lo(rec_vs_mean), then ci_lo(vs_simpler), then min (layer, head, rule_idx)",
        "evaluations": evaluations,
    }
    report["digest_sha256"] = sha256_canonical(report)
    return report


# ---------------------------------------------------------------------------
# Cryptographic Pre-Holdout Protocol Lock
# ---------------------------------------------------------------------------


@dataclass
class ProtocolLock:
    """SHA-256 tamper-evident lock minted strictly after Stage V for <= 1 winning pair."""

    protocol_version: str
    config_dict: dict[str, Any]
    config_sha256: str
    gate0_passed: bool
    gate0_digest: str
    stage_a_digest: str | None
    stage_v_passed: bool
    precision_sufficient: bool
    stage_v_digest: str | None
    selected_pair: tuple[int, int, str] | None
    rule_params_sha256: str | None
    lock_sha256: str

    def payload_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "config_dict": self.config_dict,
            "config_sha256": self.config_sha256,
            "gate0_passed": self.gate0_passed,
            "gate0_digest": self.gate0_digest,
            "stage_a_digest": self.stage_a_digest,
            "stage_v_passed": self.stage_v_passed,
            "precision_sufficient": self.precision_sufficient,
            "stage_v_digest": self.stage_v_digest,
            "selected_pair": list(self.selected_pair) if self.selected_pair is not None else None,
            "rule_params_sha256": self.rule_params_sha256,
        }

    def verify_integrity(self) -> None:
        """Verify internal SHA-256 self-consistency of config_sha256 and lock_sha256."""
        expected_cfg = sha256_canonical(self.config_dict)
        if self.config_sha256 != expected_cfg:
            raise ProtocolLockError(
                f"Lock config_sha256 mismatch: expected {expected_cfg}, got {self.config_sha256}"
            )
        expected_lock = sha256_canonical(self.payload_dict())
        if self.lock_sha256 != expected_lock:
            raise ProtocolLockError(
                f"Lock SHA-256 tamper detected: expected {expected_lock}, got {self.lock_sha256}"
            )


def mint_protocol_lock(
    *,
    config: ProtocolConfig,
    gate0_report: dict[str, Any],
    stage_a_report: dict[str, Any] | None,
    stage_v_report: dict[str, Any] | None,
    rule_params_sha256: str | None,
) -> ProtocolLock:
    """Mint a SHA-256-locked ProtocolLock from verified Stage 0/A/V reports."""
    cfg_dict = config.to_dict()
    cfg_hash = sha256_canonical(cfg_dict)
    gate0_ok = bool(gate0_report["passed"])
    gate0_digest = str(gate0_report["digest_sha256"])

    if not gate0_ok or stage_a_report is None or stage_v_report is None:
        stage_a_digest = None if stage_a_report is None else str(stage_a_report["digest_sha256"])
        stage_v_digest = None if stage_v_report is None else str(stage_v_report["digest_sha256"])
        selected_pair: tuple[int, int, str] | None = None
        stage_v_ok = False
        prec_ok = False
    else:
        stage_a_digest = str(stage_a_report["digest_sha256"])
        stage_v_digest = str(stage_v_report["digest_sha256"])
        sel = stage_v_report["selected_pairs"]
        _require(len(sel) <= 1, f"Expected <= 1 selected pair, got {len(sel)}", ProtocolLockError)
        selected_pair = (int(sel[0][0]), int(sel[0][1]), str(sel[0][2])) if len(sel) == 1 else None
        stage_v_ok = len(sel) == 1 and stage_v_report["status"] == "selected_single_pair"
        prec_ok = bool(stage_v_report["precision_sufficient"])

    lock = ProtocolLock(
        protocol_version=config.protocol_version,
        config_dict=cfg_dict,
        config_sha256=cfg_hash,
        gate0_passed=gate0_ok,
        gate0_digest=gate0_digest,
        stage_a_digest=stage_a_digest,
        stage_v_passed=stage_v_ok,
        precision_sufficient=prec_ok,
        stage_v_digest=stage_v_digest,
        selected_pair=selected_pair,
        rule_params_sha256=rule_params_sha256 if selected_pair is not None else None,
        lock_sha256="",
    )
    lock.lock_sha256 = sha256_canonical(lock.payload_dict())
    return lock


# ---------------------------------------------------------------------------
# Gate 4: Physical Sealed 432-Text Holdout Vault
# ---------------------------------------------------------------------------


class SealedHoldoutVault:
    """Physical single-open vault guarding the synthetic 432-text holdout split.

    Guarantees:
      1. Bound at creation time to the pre-registered `ProtocolConfig.sha256()`.
         Any threshold modification after Stage V raises `ProtocolLockError` even if
         the attacker recomputes `lock.lock_sha256`.
      2. Verifies `stage_v_report` digest and exact selected-pair commitment before opening;
         changing the selected pair after Stage V raises `ProtocolLockError`.
      3. Physically refuses to open (`opened_count` remains `0`) whenever Gate 0 failed,
         0 pairs qualified, or precision is insufficient.
      4. Once opened for 1 SHA-256-locked winning pair, permanently seals (`opened_count == 1`),
         raising `HoldoutVaultAlreadyOpenedError` on any subsequent open attempt.
      5. Always attaches `generalization_scope = "single_pair_only_no_cross_head_generalization"`.
    """

    def __init__(
        self,
        holdout_split: SplitNLLTensor,
        preregistered_config: ProtocolConfig,
    ) -> None:
        _require(
            isinstance(holdout_split, SplitNLLTensor),
            "holdout_split must be a SplitNLLTensor.",
        )
        _require(
            holdout_split.n_docs == HOLDOUT_N_DOCS,
            f"SealedHoldoutVault requires exactly {HOLDOUT_N_DOCS} docs, got {holdout_split.n_docs}.",
        )
        self._holdout_split = holdout_split
        self._preregistered_config = preregistered_config
        self._preregistered_config_sha256 = preregistered_config.sha256()
        self._holdout_sha256 = holdout_split.content_sha256()
        self._opened_count: int = 0
        self._sealed_permanently: bool = False
        self._opened_for_pair: tuple[int, int, str] | None = None
        self._opened_lock_sha256: str | None = None

    @property
    def opened_count(self) -> int:
        return self._opened_count

    @property
    def is_permanently_sealed(self) -> bool:
        return self._sealed_permanently

    @property
    def preregistered_config_sha256(self) -> str:
        return self._preregistered_config_sha256

    @property
    def holdout_sha256(self) -> str:
        return self._holdout_sha256

    @property
    def doc_ids(self) -> tuple[str, ...]:
        return self._holdout_split.doc_ids

    @property
    def array_content_sha256(self) -> str:
        return self._holdout_split.array_content_sha256()

    def _verify_lock_and_stage_v(
        self,
        lock: ProtocolLock,
        stage_v_report: dict[str, Any] | None,
    ) -> None:
        """Verify cryptographic integrity against all tampering vectors BEFORE opening."""
        if not isinstance(lock, ProtocolLock):
            raise ProtocolLockError("Invalid lock object: expected ProtocolLock.")

        # 1. Internal SHA-256 self-consistency
        lock.verify_integrity()

        # 2. Pre-registered config binding (catches threshold tampering even with recomputed hash!)
        if lock.config_sha256 != self._preregistered_config_sha256:
            raise ProtocolLockError(
                "Pre-registered config tampering detected: lock.config_sha256 "
                f"({lock.config_sha256}) != vault.preregistered_config_sha256 "
                f"({self._preregistered_config_sha256})."
            )
        if lock.config_dict.get("max_selected_pairs") != 1:
            raise ProtocolLockError("Lock violates max_selected_pairs == 1 invariant.")

        # 3. Stage-V commitment verification (catches selected_pair or report tampering!)
        if lock.stage_v_passed or lock.selected_pair is not None:
            if stage_v_report is None or not isinstance(stage_v_report, dict):
                raise ProtocolLockError(
                    "Stage-V report is required to verify selected_pair commitment."
                )
            if "digest_sha256" not in stage_v_report:
                raise ProtocolLockError("Stage-V report is missing digest_sha256.")
            report_body = {k: v for k, v in stage_v_report.items() if k != "digest_sha256"}
            recomputed_stage_v = sha256_canonical(report_body)
            if recomputed_stage_v != stage_v_report["digest_sha256"]:
                raise ProtocolLockError(
                    "Stage-V report tamper detected: digest_sha256 does not match report body."
                )
            if lock.stage_v_digest != recomputed_stage_v:
                raise ProtocolLockError(
                    "Lock stage_v_digest mismatch against verified Stage-V report."
                )
            reported_sel = stage_v_report.get("selected_pairs", [])
            if not isinstance(reported_sel, list) or len(reported_sel) != 1:
                raise ProtocolLockError(
                    f"Stage-V report must contain exactly 1 selected pair, got {reported_sel!r}."
                )
            expected_pair = (int(reported_sel[0][0]), int(reported_sel[0][1]), str(reported_sel[0][2]))
            if lock.selected_pair != expected_pair:
                raise ProtocolLockError(
                    f"Selected-pair tamper detected: lock has {lock.selected_pair!r}, "
                    f"Stage-V committed to {expected_pair!r}."
                )
            if (
                stage_v_report.get("status") != "selected_single_pair"
                or stage_v_report.get("precision_sufficient") is not True
            ):
                raise ProtocolLockError(
                    "Stage-V report status/precision does not authorize vault opening."
                )
            evals = stage_v_report.get("evaluations", [])
            matching_evals = [
                e for e in evals if isinstance(e, dict) and e.get("pair") == list(expected_pair)
            ]
            if (
                len(matching_evals) != 1
                or matching_evals[0].get("overall_status") != "pass"
                or matching_evals[0].get("gate1_damage", {}).get("status") != "pass"
                or matching_evals[0].get("gate2_recovery", {}).get("status") != "pass"
                or matching_evals[0].get("gate3_controls", {}).get("status") != "pass"
            ):
                raise ProtocolLockError(
                    "Stage-V evaluation record does not show all 3 gates passed for selected pair."
                )
            if not _is_valid_sha256_hex(lock.rule_params_sha256):
                raise ProtocolLockError("Missing valid 64-hex rule_params_sha256 on lock.")

    def open_and_evaluate(
        self,
        lock: ProtocolLock,
        stage_v_report: dict[str, Any] | None,
        *,
        strict_refusal: bool = False,
    ) -> dict[str, Any]:
        """Attempt to open the 432-text holdout vault for 1 SHA-256-locked pair.

        Raises:
            HoldoutVaultAlreadyOpenedError: if the vault was already opened once.
            ProtocolLockError: if the lock or Stage-V commitment was tampered with.
            HoldoutRefusedError: if strict_refusal=True and gates refused opening.
        """
        # 1. Permanent single-open enforcement comes FIRST
        if self._opened_count >= 1 or self._sealed_permanently:
            raise HoldoutVaultAlreadyOpenedError(
                "SealedHoldoutVault has already been opened once "
                f"(opened_count={self._opened_count}, pair={self._opened_for_pair}) "
                "and is permanently sealed against any second opening."
            )

        # 2. Cryptographic tamper verification (raises ProtocolLockError BEFORE opening)
        self._verify_lock_and_stage_v(lock, stage_v_report)

        # 3. Physical refusal when Gate 0 failed, 0 pairs qualified, or precision insufficient
        if not lock.gate0_passed:
            if strict_refusal:
                raise HoldoutRefusedError(DETAIL_GATE0_FAILED)
            return {
                "holdout_opened": False,
                "opened_count": self._opened_count,
                "verdict": VERDICT_INCONCLUSIVE,
                "verdict_detail": DETAIL_GATE0_FAILED,
                "selected_pair": None,
                "holdout_evaluation": None,
                "generalization_scope": None,
            }

        if not lock.precision_sufficient:
            if strict_refusal:
                raise HoldoutRefusedError(DETAIL_INSUFFICIENT_PRECISION)
            return {
                "holdout_opened": False,
                "opened_count": self._opened_count,
                "verdict": VERDICT_INCONCLUSIVE,
                "verdict_detail": DETAIL_INSUFFICIENT_PRECISION,
                "selected_pair": None,
                "holdout_evaluation": None,
                "generalization_scope": None,
            }

        if not lock.stage_v_passed or lock.selected_pair is None:
            if strict_refusal:
                raise HoldoutRefusedError(DETAIL_NO_CANDIDATE)
            return {
                "holdout_opened": False,
                "opened_count": self._opened_count,
                "verdict": VERDICT_INCONCLUSIVE,
                "verdict_detail": DETAIL_NO_CANDIDATE,
                "selected_pair": None,
                "holdout_evaluation": None,
                "generalization_scope": None,
            }

        # Validate pair coordinates before permanent seal
        head_idx, rule_idx = triple_to_indices(
            lock.selected_pair, self._preregistered_config.rule_families
        )

        # 4. PERMANENT SEAL: mark opened BEFORE touching holdout slice
        self._opened_count += 1
        self._sealed_permanently = True
        self._opened_for_pair = lock.selected_pair
        self._opened_lock_sha256 = lock.lock_sha256

        # 5. Evaluate ONLY the single locked pair on the 432-doc holdout
        vectors = self._holdout_split.extract_pair_vectors(head_idx, rule_idx)
        cfg = self._preregistered_config
        ev = evaluate_single_pair_bootstrap(
            vectors,
            cfg,
            draws=cfg.bootstrap_draws_holdout,
            alpha=cfg.alpha_holdout,
            seed=cfg.bootstrap_seed + 90_000 + head_idx * N_RULE_FAMILIES + rule_idx,
            pair_triple=lock.selected_pair,
            stage_label="Gate4_SealedHoldout_432",
        )

        if ev["overall_status"] == "pass":
            verdict = VERDICT_PASSED_SINGLE_PAIR
            detail = (
                f"Potwierdzono pojedynczą parę {lock.selected_pair} na zbiorze 432 tekstów. "
                + GENERALIZATION_NOTICE_PL
            )
        elif ev["overall_status"] == "fail":
            verdict = VERDICT_REJECTED_ON_HOLDOUT
            detail = (
                f"Para {lock.selected_pair} odrzucona na zbiorze końcowym 432 tekstów; "
                "sejf trwale zapieczętowany."
            )
        else:
            verdict = VERDICT_INCONCLUSIVE
            detail = DETAIL_HOLDOUT_IMPRECISE

        return {
            "holdout_opened": True,
            "opened_count": self._opened_count,
            "sealed_permanently": self._sealed_permanently,
            "verdict": verdict,
            "verdict_detail": detail,
            "selected_pair": list(lock.selected_pair),
            "lock_sha256": lock.lock_sha256,
            "holdout_data_sha256": self._holdout_sha256,
            "generalization_scope": GENERALIZATION_SCOPE_SINGLE_PAIR,
            "generalization_notice_pl": GENERALIZATION_NOTICE_PL,
            "holdout_evaluation": ev,
        }


# ---------------------------------------------------------------------------
# End-to-End Protocol Runner
# ---------------------------------------------------------------------------


def run_protocol_2400(
    *,
    config: ProtocolConfig,
    repeatability_runs: list[np.ndarray],
    split_a: SplitNLLTensor,
    split_v: SplitNLLTensor,
    holdout_vault: SealedHoldoutVault,
    rule_params_sha256: str | None = None,
    calib_doc_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute the full pre-registered Gate 0 -> Stage A -> Stage V -> Gate 4 pipeline."""
    _require(
        holdout_vault.preregistered_config_sha256 == config.sha256(),
        "Config mismatch against SealedHoldoutVault pre-registered config.",
        ProtocolLockError,
    )
    # Pre-commit Stage-C rule parameters digest BEFORE Gate 0 / Stage A
    _require(
        _is_valid_sha256_hex(rule_params_sha256),
        "Pre-committed 64-hex Stage-C rule_params_sha256 is required before Stage A.",
        ProtocolLockError,
    )
    # Enforce mandatory Stage-C calib_doc_ids (exact STAGE_C_N_DOCS unique non-empty str IDs)
    # and pairwise doc_ids disjointness across (StageC, StageA, StageV, Holdout) BEFORE Gate 0
    _require(
        calib_doc_ids is not None
        and isinstance(calib_doc_ids, Sequence)
        and not isinstance(calib_doc_ids, (str, bytes, bytearray)),
        (
            "Stage-C calib_doc_ids is mandatory before Gate 0 and must be a non-str/bytes "
            f"sequence of {STAGE_C_N_DOCS} unique str IDs, got {type(calib_doc_ids).__name__}."
        ),
        ProtocolLockError,
    )
    calib_tuple = tuple(calib_doc_ids)
    _require(
        len(calib_tuple) == STAGE_C_N_DOCS,
        f"Stage-C calib_doc_ids must contain exactly {STAGE_C_N_DOCS} document IDs, got {len(calib_tuple)}.",
        ProtocolLockError,
    )
    _require(
        all(isinstance(d, str) and len(d.strip()) > 0 for d in calib_tuple),
        "Every entry in Stage-C calib_doc_ids must be a non-empty str.",
        ProtocolLockError,
    )
    calib_set = set(calib_tuple)
    _require(
        len(calib_set) == STAGE_C_N_DOCS,
        "Duplicate IDs found inside Stage-C calib_doc_ids.",
        ProtocolLockError,
    )
    named_id_sets: list[tuple[str, set[str]]] = [
        ("StageC", calib_set),
        ("StageA", set(split_a.doc_ids)),
        ("StageV", set(split_v.doc_ids)),
        ("Holdout", set(holdout_vault.doc_ids)),
    ]
    for i in range(len(named_id_sets)):
        name_i, set_i = named_id_sets[i]
        for j in range(i + 1, len(named_id_sets)):
            name_j, set_j = named_id_sets[j]
            overlap = set_i & set_j
            _require(
                len(overlap) == 0,
                f"Split doc_ids overlap detected between {name_i} and {name_j}: {sorted(overlap)[:5]}",
                ProtocolLockError,
            )
    _require(
        split_a.array_content_sha256() != split_v.array_content_sha256(),
        "Stage A and Stage V have identical NLL arrays (disjoint splits required).",
        ProtocolLockError,
    )
    _require(
        split_a.array_content_sha256() != holdout_vault.array_content_sha256,
        "Stage A and Holdout have identical NLL arrays (disjoint splits required).",
        ProtocolLockError,
    )
    _require(
        split_v.array_content_sha256() != holdout_vault.array_content_sha256,
        "Stage V and Holdout have identical NLL arrays (disjoint splits required).",
        ProtocolLockError,
    )

    # Gate 0: Cross-process repeatability check MUST pass before selection begins
    gate0 = evaluate_gate0_repeatability(repeatability_runs, config)
    if not gate0["passed"]:
        lock = mint_protocol_lock(
            config=config,
            gate0_report=gate0,
            stage_a_report=None,
            stage_v_report=None,
            rule_params_sha256=None,
        )
        gate4 = holdout_vault.open_and_evaluate(lock, None, strict_refusal=False)
        return {
            "protocol_version": config.protocol_version,
            "model_name": config.model_name,
            "config_sha256": config.sha256(),
            "gate0_passed": False,
            "gate0": gate0,
            "stage_a": None,
            "stage_v": None,
            "selected_pairs": [],
            "lock": lock.payload_dict() | {"lock_sha256": lock.lock_sha256},
            "holdout_opened": gate4["holdout_opened"],
            "opened_count": gate4["opened_count"],
            "verdict": gate4["verdict"],
            "verdict_detail": gate4["verdict_detail"],
            "generalization_scope": gate4["generalization_scope"],
            "gate4": gate4,
        }

    # Stage A: Vectorized 2,400-pair FWER screening
    stage_a = run_stage_a_screening(split_a, config)

    # Stage V: Disjoint validation & strict <= 1 selection
    stage_v = run_stage_v_validation(split_v, stage_a, config)

    # Mint SHA-256 lock using strictly pre-committed Stage-C rule_params_sha256
    lock = mint_protocol_lock(
        config=config,
        gate0_report=gate0,
        stage_a_report=stage_a,
        stage_v_report=stage_v,
        rule_params_sha256=rule_params_sha256,
    )

    # Gate 4: Physical SealedHoldoutVault decision
    gate4 = holdout_vault.open_and_evaluate(lock, stage_v, strict_refusal=False)

    return {
        "protocol_version": config.protocol_version,
        "model_name": config.model_name,
        "config_sha256": config.sha256(),
        "gate0_passed": True,
        "gate0": gate0,
        "stage_a": stage_a,
        "stage_v": stage_v,
        "selected_pairs": stage_v["selected_pairs"],
        "lock": lock.payload_dict() | {"lock_sha256": lock.lock_sha256},
        "holdout_opened": gate4["holdout_opened"],
        "opened_count": gate4["opened_count"],
        "verdict": gate4["verdict"],
        "verdict_detail": gate4["verdict_detail"],
        "generalization_scope": gate4["generalization_scope"],
        "gate4": gate4,
    }


# ---------------------------------------------------------------------------
# Full-Scale 480 x 5 = 2,400-Pair Vectorized Synthetic World Simulator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlantedPairSpec:
    """Specification for planting a controlled synthetic (layer, head, rule) signal or decoy."""

    layer: int
    head: int
    rule_family: str
    damage_mean: float
    damage_sd: float
    recovery_target: float  # true E[rec_vs_mean]
    rule_sd: float
    zero_damage_mean: float = 0.30
    zero_sd: float = 0.015
    foreign_loss_mean: float = 0.032
    foreign_sd: float = 0.006
    simpler_loss_mean: float = 0.018
    simpler_sd: float = 0.004
    # Optional per-split overrides (e.g., to test Stage-V precision failure or holdout non-replication)
    stage_v_rule_sd: float | None = None
    stage_v_damage_sd: float | None = None
    holdout_recovery_target: float | None = None


def _generate_split_2400(
    *,
    split_name: str,
    n_docs: int,
    seed: int,
    head_damage_true: np.ndarray,      # (480,)
    head_zero_true: np.ndarray,        # (480,)
    pair_rec_true: np.ndarray,         # (480, 5)
    pair_simpler_rec_true: np.ndarray, # (480, 5)
    pair_foreign_rec_true: np.ndarray, # (480, 5)
    planted: list[PlantedPairSpec],
) -> SplitNLLTensor:
    """Generate one vectorized (N, 480, 5) synthetic split in ~0.05s using PCG64."""
    rng = np.random.Generator(np.random.PCG64(seed))
    n_d = n_docs // 3

    # Domain baseline NLLs (wiki ~ 2.4, dialog ~ 2.7, python ~ 1.9)
    dom_offsets = np.repeat(np.array([2.40, 2.70, 1.90], dtype=np.float64), n_d)
    base = np.clip(dom_offsets + rng.normal(0.0, 0.12, size=n_docs), 0.5, 10.0)

    # Head-level calib_mean and zero NLLs
    dmg_noise = rng.normal(0.0, 0.008, size=(n_docs, N_HEADS))
    zero_noise = rng.normal(0.0, 0.020, size=(n_docs, N_HEADS))
    calib_mean = np.maximum(0.01, base[:, None] + head_damage_true[None, :] + dmg_noise)
    zero = np.maximum(0.01, base[:, None] + head_zero_true[None, :] + zero_noise)

    # Pair-level rule, foreign_rule, simpler_subrule NLLs under realistic null background:
    # rule_loss = (1 - rec) * damage + noise
    eff_dmg = np.maximum(0.0, head_damage_true)[:, None]  # (480, 1)
    true_rule_loss = (1.0 - pair_rec_true) * eff_dmg
    true_simpler_loss = (1.0 - pair_simpler_rec_true) * eff_dmg
    true_foreign_loss = (1.0 - pair_foreign_rec_true) * eff_dmg

    rule = np.maximum(
        0.01,
        base[:, None, None]
        + true_rule_loss[None, :, :]
        + rng.normal(0.0, 0.008, size=(n_docs, N_HEADS, N_RULE_FAMILIES)),
    )
    simpler = np.maximum(
        0.01,
        base[:, None, None]
        + true_simpler_loss[None, :, :]
        + rng.normal(0.0, 0.008, size=(n_docs, N_HEADS, N_RULE_FAMILIES)),
    )
    foreign = np.maximum(
        0.01,
        base[:, None, None]
        + true_foreign_loss[None, :, :]
        + rng.normal(0.0, 0.008, size=(n_docs, N_HEADS, N_RULE_FAMILIES)),
    )

    # Apply any planted signal / decoy overrides
    for spec in planted:
        h_idx, r_idx = triple_to_indices((spec.layer, spec.head, spec.rule_family))
        dmg_sd = (
            spec.stage_v_damage_sd
            if (split_name == "StageV" and spec.stage_v_damage_sd is not None)
            else spec.damage_sd
        )
        r_sd = (
            spec.stage_v_rule_sd
            if (split_name == "StageV" and spec.stage_v_rule_sd is not None)
            else spec.rule_sd
        )
        rec_t = (
            spec.holdout_recovery_target
            if (split_name == "Holdout432" and spec.holdout_recovery_target is not None)
            else spec.recovery_target
        )
        # Keep base safely high enough so noisy controls never hit 0.0 clipping bias
        planted_dmg = spec.damage_mean + rng.normal(0.0, dmg_sd, size=n_docs)
        calib_mean[:, h_idx] = np.maximum(0.01, base + planted_dmg)
        zero[:, h_idx] = np.maximum(
            0.01, base + spec.zero_damage_mean + rng.normal(0.0, spec.zero_sd, size=n_docs)
        )
        planted_rule_loss = (1.0 - rec_t) * spec.damage_mean
        rule[:, h_idx, r_idx] = np.maximum(
            0.01, base + planted_rule_loss + rng.normal(0.0, r_sd, size=n_docs)
        )
        foreign[:, h_idx, r_idx] = np.maximum(
            0.01, base + spec.foreign_loss_mean + rng.normal(0.0, spec.foreign_sd, size=n_docs)
        )
        simpler[:, h_idx, r_idx] = np.maximum(
            0.01, base + spec.simpler_loss_mean + rng.normal(0.0, spec.simpler_sd, size=n_docs)
        )

    return SplitNLLTensor(
        split_name=split_name,
        n_docs=n_docs,
        domains=DOMAINS,
        base=base,
        calib_mean=calib_mean,
        zero=zero,
        rule=rule,
        foreign_rule=foreign,
        simpler_subrule=simpler,
        doc_ids=tuple(f"{split_name}:doc_{i:04d}" for i in range(n_docs)),
    )


def generate_synthetic_world(
    *,
    seed: int,
    planted: list[PlantedPairSpec] | None = None,
    n_stage_a: int = 144,
    n_stage_v: int = 144,
    n_holdout: int = HOLDOUT_N_DOCS,
    inject_repeatability_ulp: int = 0,
    config: ProtocolConfig | None = None,
) -> dict[str, Any]:
    """Generate a full 480 x 5 = 2,400-pair synthetic world (Gate 0, Stage A, Stage V, Holdout 432).

    Background across the 480 heads follows a realistic hard-null mixture:
      - 240 inert heads (true calib_mean damage == 0.0)
      - 160 active heads (true damage in [0.015, 0.050], null rules with true recovery in [0.10, 0.62])
      -  80 boundary-null heads (true damage in [0.020, 0.045], null rules with recovery in [0.65, 0.74]
          and comparable simpler sub-rules)
    """
    cfg = config or ProtocolConfig()
    rng_world = np.random.Generator(np.random.PCG64(seed))

    # Realistic null landscape across 480 heads x 5 rule families
    head_damage_true = np.zeros(N_HEADS, dtype=np.float64)
    head_damage_true[240:400] = rng_world.uniform(0.015, 0.050, size=160)
    head_damage_true[400:480] = rng_world.uniform(0.020, 0.045, size=80)
    head_zero_true = head_damage_true + rng_world.uniform(0.05, 0.35, size=N_HEADS)

    pair_rec_true = np.zeros((N_HEADS, N_RULE_FAMILIES), dtype=np.float64)
    pair_rec_true[240:400, :] = rng_world.uniform(0.10, 0.62, size=(160, N_RULE_FAMILIES))
    pair_rec_true[400:480, :] = rng_world.uniform(0.65, 0.74, size=(80, N_RULE_FAMILIES))

    # Under null, simpler sub-rule matches or slightly beats the candidate rule, and foreign rule is close
    pair_simpler_rec_true = pair_rec_true + rng_world.uniform(0.0, 0.08, size=(N_HEADS, N_RULE_FAMILIES))
    pair_foreign_rec_true = np.maximum(
        0.0, pair_rec_true - rng_world.uniform(-0.04, 0.06, size=(N_HEADS, N_RULE_FAMILIES))
    )

    planted_list = list(planted) if planted else []

    # Gate 0 synthetic repeatability runs
    probe_ref = rng_world.normal(2.2, 0.3, size=(16, N_HEADS)).astype(np.float64)
    probe_run1 = probe_ref.copy()
    if inject_repeatability_ulp > 0:
        # Advance exactly `inject_repeatability_ulp` ULPs on element (0, 0)
        val = probe_run1[0, 0]
        for _ in range(inject_repeatability_ulp):
            val = float(np.nextafter(val, np.inf))
        probe_run1[0, 0] = val

    split_a = _generate_split_2400(
        split_name="StageA",
        n_docs=n_stage_a,
        seed=seed * 10 + 1,
        head_damage_true=head_damage_true,
        head_zero_true=head_zero_true,
        pair_rec_true=pair_rec_true,
        pair_simpler_rec_true=pair_simpler_rec_true,
        pair_foreign_rec_true=pair_foreign_rec_true,
        planted=planted_list,
    )
    split_v = _generate_split_2400(
        split_name="StageV",
        n_docs=n_stage_v,
        seed=seed * 10 + 2,
        head_damage_true=head_damage_true,
        head_zero_true=head_zero_true,
        pair_rec_true=pair_rec_true,
        pair_simpler_rec_true=pair_simpler_rec_true,
        pair_foreign_rec_true=pair_foreign_rec_true,
        planted=planted_list,
    )
    split_h = _generate_split_2400(
        split_name="Holdout432",
        n_docs=n_holdout,
        seed=seed * 10 + 3,
        head_damage_true=head_damage_true,
        head_zero_true=head_zero_true,
        pair_rec_true=pair_rec_true,
        pair_simpler_rec_true=pair_simpler_rec_true,
        pair_foreign_rec_true=pair_foreign_rec_true,
        planted=planted_list,
    )
    vault = SealedHoldoutVault(split_h, cfg)
    params_sha = sha256_canonical(
        {
            "stage_c_seed": seed,
            "planted": [asdict(p) for p in planted_list],
            "n_heads": N_HEADS,
            "n_rules": N_RULE_FAMILIES,
        }
    )

    return {
        "config": cfg,
        "repeatability_runs": [probe_ref, probe_run1],
        "calib_doc_ids": tuple(f"StageC:doc_{i:04d}" for i in range(STAGE_C_N_DOCS)),
        "split_a": split_a,
        "split_v": split_v,
        "vault": vault,
        "rule_params_sha256": params_sha,
    }


# ---------------------------------------------------------------------------
# Full 7-Regime Benchmark Suite & JSON Export
# ---------------------------------------------------------------------------


def run_full_2400_benchmark(output_json: Path | None = None) -> dict[str, Any]:
    """Run full-scale 480 x 5 = 2,400-pair synthetic benchmark across all 7 regimes."""
    t0 = time.perf_counter()
    cfg = ProtocolConfig()
    regimes_out: dict[str, Any] = {}

    # Regime 1: pure_2400_null across 5 independent seeds
    null_seeds = [101, 102, 103, 104, 105]
    null_runs: list[dict[str, Any]] = []
    false_selections = 0
    for s in null_seeds:
        w = generate_synthetic_world(seed=s, planted=[], config=cfg)
        res = run_protocol_2400(
            config=cfg,
            repeatability_runs=w["repeatability_runs"],
            split_a=w["split_a"],
            split_v=w["split_v"],
            holdout_vault=w["vault"],
            rule_params_sha256=w["rule_params_sha256"],
            calib_doc_ids=w["calib_doc_ids"],
        )
        if len(res["selected_pairs"]) > 0 or res["holdout_opened"]:
            false_selections += 1
        null_runs.append(
            {
                "seed": s,
                "n_pairs_screened": res["stage_a"]["n_pairs_screened"],
                "n_heads_gate1_fwer": res["stage_a"]["diagnostics"]["n_heads_passing_gate1_fwer"],
                "n_stage_a_shortlist": res["stage_a"]["diagnostics"]["n_pairs_shortlisted"],
                "n_selected": len(res["selected_pairs"]),
                "holdout_opened": res["holdout_opened"],
                "opened_count": res["opened_count"],
                "verdict": res["verdict"],
                "verdict_detail": res["verdict_detail"],
            }
        )
    regimes_out["regime1_pure_2400_null"] = {
        "seeds": null_seeds,
        "total_pair_evaluations": len(null_seeds) * N_TOTAL_PAIRS,
        "false_selections": false_selections,
        "all_refused_holdout": all(not r["holdout_opened"] for r in null_runs),
        "all_inconclusive": all(r["verdict"] == VERDICT_INCONCLUSIVE for r in null_runs),
        "runs": null_runs,
    }

    # Regime 2a: insufficient_precision (noisy calib_mean damage)
    spec_noisy_dmg = PlantedPairSpec(
        layer=14,
        head=7,
        rule_family="R1_BOS_CURR_PREFIX",
        damage_mean=0.030,
        damage_sd=0.220,  # huge damage variance -> CI straddles 0
        recovery_target=0.88,
        rule_sd=0.004,
        zero_damage_mean=0.35,
        foreign_loss_mean=0.040,
        simpler_loss_mean=0.025,
    )
    w2a = generate_synthetic_world(seed=201, planted=[spec_noisy_dmg], config=cfg)
    r2a = run_protocol_2400(
        config=cfg,
        repeatability_runs=w2a["repeatability_runs"],
        split_a=w2a["split_a"],
        split_v=w2a["split_v"],
        holdout_vault=w2a["vault"],
        rule_params_sha256=w2a["rule_params_sha256"],
        calib_doc_ids=w2a["calib_doc_ids"],
    )

    # Regime 2b: insufficient_precision (wide recovery CI straddling 80% on Stage V)
    spec_wide_rec = PlantedPairSpec(
        layer=19,
        head=3,
        rule_family="R4_INDUCTION_MATCH",
        damage_mean=0.040,
        damage_sd=0.004,
        recovery_target=0.83,
        rule_sd=0.002,          # clean on Stage A so it advances to Stage V
        stage_v_rule_sd=0.038,  # noisy on Stage V -> recovery CI straddles 0.80 & width > 0.15
        zero_damage_mean=0.30,
        foreign_loss_mean=0.040,
        simpler_loss_mean=0.024,
    )
    w2b = generate_synthetic_world(seed=202, planted=[spec_wide_rec], config=cfg)
    r2b = run_protocol_2400(
        config=cfg,
        repeatability_runs=w2b["repeatability_runs"],
        split_a=w2b["split_a"],
        split_v=w2b["split_v"],
        holdout_vault=w2b["vault"],
        rule_params_sha256=w2b["rule_params_sha256"],
        calib_doc_ids=w2b["calib_doc_ids"],
    )
    regimes_out["regime2_insufficient_precision"] = {
        "noisy_damage": {
            "planted_pair": [14, 7, "R1_BOS_CURR_PREFIX"],
            "n_precision_blocked_stage_a": r2a["stage_a"]["diagnostics"]["n_pairs_precision_blocked"],
            "holdout_opened": r2a["holdout_opened"],
            "opened_count": r2a["opened_count"],
            "verdict": r2a["verdict"],
            "verdict_detail": r2a["verdict_detail"],
        },
        "wide_recovery_ci_stage_v": {
            "planted_pair": [19, 3, "R4_INDUCTION_MATCH"],
            "stage_a_shortlist_size": r2b["stage_a"]["diagnostics"]["n_pairs_shortlisted"],
            "stage_v_n_imprecise": r2b["stage_v"]["n_imprecise"],
            "stage_v_rec_ci": (
                [
                    r2b["stage_v"]["evaluations"][0]["gate2_recovery"]["rec_ci_lo"],
                    r2b["stage_v"]["evaluations"][0]["gate2_recovery"]["rec_ci_hi"],
                ]
                if r2b["stage_v"]["evaluations"]
                else None
            ),
            "holdout_opened": r2b["holdout_opened"],
            "opened_count": r2b["opened_count"],
            "verdict": r2b["verdict"],
            "verdict_detail": r2b["verdict_detail"],
        },
    }

    # Regime 3: repeatability_gate_failed (1 ULP divergence halts BEFORE Stage A/V)
    true_spec_r3 = PlantedPairSpec(
        layer=16, head=0, rule_family="R4_INDUCTION_MATCH",
        damage_mean=0.050, damage_sd=0.005, recovery_target=0.92, rule_sd=0.002,
    )
    w3 = generate_synthetic_world(
        seed=301, planted=[true_spec_r3], inject_repeatability_ulp=1, config=cfg
    )
    r3 = run_protocol_2400(
        config=cfg,
        repeatability_runs=w3["repeatability_runs"],
        split_a=w3["split_a"],
        split_v=w3["split_v"],
        holdout_vault=w3["vault"],
        rule_params_sha256=w3["rule_params_sha256"],
        calib_doc_ids=w3["calib_doc_ids"],
    )
    regimes_out["regime3_repeatability_gate_failed"] = {
        "gate0_passed": r3["gate0_passed"],
        "gate0_max_ulp": r3["gate0"]["max_ulp"],
        "halted_before_stage_a": r3["stage_a"] is None,
        "halted_before_stage_v": r3["stage_v"] is None,
        "holdout_opened": r3["holdout_opened"],
        "opened_count": r3["opened_count"],
        "verdict": r3["verdict"],
        "verdict_detail": r3["verdict_detail"],
    }

    # Regime 4: scale_or_simpler_rule_decoy (3 decoys: beats zero 95% / fails simpler / fails foreign)
    decoys = [
        # Decoy A: recovers 95% vs zero (zero=0.50, rule_loss=0.025), yet WORSE than calib_mean (0.020)
        PlantedPairSpec(
            layer=6, head=8, rule_family="R1_BOS_CURR_PREFIX",
            damage_mean=0.020, damage_sd=0.003,
            recovery_target=-0.25,  # rule_loss = 1.25 * 0.020 = 0.025 > 0.020 -> rec_vs_zero = 95%!
            rule_sd=0.002,
            zero_damage_mean=0.500,
            foreign_loss_mean=0.040,
            simpler_loss_mean=0.035,
        ),
        # Decoy B: recovers 91% vs calib_mean, beats zero & foreign, FAILS simpler nested sub-rule
        PlantedPairSpec(
            layer=11, head=4, rule_family="R2_LOCAL_WINDOW_EXP",
            damage_mean=0.045, damage_sd=0.004,
            recovery_target=0.91,  # rule_loss = 0.00405
            rule_sd=0.002,
            zero_damage_mean=0.350,
            foreign_loss_mean=0.035,
            simpler_loss_mean=0.0020,  # simpler sub-rule clearly beats rule!
        ),
        # Decoy C: recovers 90% vs calib_mean, beats zero & simpler, FAILS foreign_head_rule
        PlantedPairSpec(
            layer=22, head=11, rule_family="R5_SPARSE_TOPK_ANCHOR",
            damage_mean=0.040, damage_sd=0.004,
            recovery_target=0.90,  # rule_loss = 0.004
            rule_sd=0.002,
            zero_damage_mean=0.320,
            foreign_loss_mean=0.0020,  # foreign head rule clearly beats rule!
            simpler_loss_mean=0.022,
        ),
    ]
    w4 = generate_synthetic_world(seed=401, planted=decoys, config=cfg)
    r4 = run_protocol_2400(
        config=cfg,
        repeatability_runs=w4["repeatability_runs"],
        split_a=w4["split_a"],
        split_v=w4["split_v"],
        holdout_vault=w4["vault"],
        rule_params_sha256=w4["rule_params_sha256"],
        calib_doc_ids=w4["calib_doc_ids"],
    )
    regimes_out["regime4_scale_or_simpler_rule_decoy"] = {
        "n_decoys_planted": len(decoys),
        "n_pairs_beating_zero_80pct_only": r4["stage_a"]["diagnostics"]["n_pairs_beating_zero_80pct_only"],
        "n_pairs_point_g1_g2_failing_g3": r4["stage_a"]["diagnostics"]["n_pairs_point_g1_g2_failing_g3_controls"],
        "n_selected": len(r4["selected_pairs"]),
        "holdout_opened": r4["holdout_opened"],
        "opened_count": r4["opened_count"],
        "verdict": r4["verdict"],
        "verdict_detail": r4["verdict_detail"],
    }

    # Regime 5: one_true_pair_among_2399_nulls + second-open permanent seal check
    planted_one = PlantedPairSpec(
        layer=16,
        head=0,
        rule_family="R4_INDUCTION_MATCH",
        damage_mean=0.048,
        damage_sd=0.005,
        recovery_target=0.91,
        rule_sd=0.002,
        zero_damage_mean=0.32,
        foreign_loss_mean=0.034,
        simpler_loss_mean=0.020,
    )
    w5 = generate_synthetic_world(seed=501, planted=[planted_one], config=cfg)
    r5 = run_protocol_2400(
        config=cfg,
        repeatability_runs=w5["repeatability_runs"],
        split_a=w5["split_a"],
        split_v=w5["split_v"],
        holdout_vault=w5["vault"],
        rule_params_sha256=w5["rule_params_sha256"],
        calib_doc_ids=w5["calib_doc_ids"],
    )
    second_open_blocked = False
    try:
        dummy_lock = ProtocolLock(
            protocol_version=r5["lock"]["protocol_version"],
            config_dict=r5["lock"]["config_dict"],
            config_sha256=r5["lock"]["config_sha256"],
            gate0_passed=r5["lock"]["gate0_passed"],
            gate0_digest=r5["lock"]["gate0_digest"],
            stage_a_digest=r5["lock"]["stage_a_digest"],
            stage_v_passed=r5["lock"]["stage_v_passed"],
            precision_sufficient=r5["lock"]["precision_sufficient"],
            stage_v_digest=r5["lock"]["stage_v_digest"],
            selected_pair=tuple(r5["lock"]["selected_pair"]),  # type: ignore[arg-type]
            rule_params_sha256=r5["lock"]["rule_params_sha256"],
            lock_sha256=r5["lock"]["lock_sha256"],
        )
        w5["vault"].open_and_evaluate(dummy_lock, r5["stage_v"])
    except HoldoutVaultAlreadyOpenedError:
        second_open_blocked = True

    h5_ev = r5["gate4"]["holdout_evaluation"]
    regimes_out["regime5_one_true_pair_among_2399_nulls"] = {
        "planted_pair": [16, 0, "R4_INDUCTION_MATCH"],
        "selected_pairs": r5["selected_pairs"],
        "exact_match": r5["selected_pairs"] == [[16, 0, "R4_INDUCTION_MATCH"]],
        "lock_sha256": r5["lock"]["lock_sha256"],
        "holdout_opened": r5["holdout_opened"],
        "opened_count": r5["opened_count"],
        "second_open_blocked_error": second_open_blocked,
        "verdict": r5["verdict"],
        "generalization_scope": r5["generalization_scope"],
        "holdout_damage_mean": h5_ev["gate1_damage"]["mean"],
        "holdout_damage_ci95": [h5_ev["gate1_damage"]["ci_lo"], h5_ev["gate1_damage"]["ci_hi"]],
        "holdout_rec_vs_mean": h5_ev["gate2_recovery"]["rec_vs_mean"],
        "holdout_rec_ci95": [
            h5_ev["gate2_recovery"]["rec_ci_lo"],
            h5_ev["gate2_recovery"]["rec_ci_hi"],
        ],
        "holdout_vs_simpler_ci95": [
            h5_ev["gate3_controls"]["vs_simpler"]["ci_lo"],
            h5_ev["gate3_controls"]["vs_simpler"]["ci_hi"],
        ],
    }

    # Regime 6: two_competing_true_pairs -> strictly selects <= 1 (top-1 Stage-V margin)
    competing = [
        PlantedPairSpec(
            layer=6, head=8, rule_family="R1_BOS_CURR_PREFIX",
            damage_mean=0.040, damage_sd=0.004, recovery_target=0.88, rule_sd=0.002,
            zero_damage_mean=0.28, foreign_loss_mean=0.030, simpler_loss_mean=0.018,
        ),
        PlantedPairSpec(
            layer=21, head=12, rule_family="R4_INDUCTION_MATCH",
            damage_mean=0.062, damage_sd=0.004, recovery_target=0.93, rule_sd=0.002,
            zero_damage_mean=0.35, foreign_loss_mean=0.045, simpler_loss_mean=0.028,
        ),
    ]
    w6 = generate_synthetic_world(seed=601, planted=competing, config=cfg)
    r6 = run_protocol_2400(
        config=cfg,
        repeatability_runs=w6["repeatability_runs"],
        split_a=w6["split_a"],
        split_v=w6["split_v"],
        holdout_vault=w6["vault"],
        rule_params_sha256=w6["rule_params_sha256"],
        calib_doc_ids=w6["calib_doc_ids"],
    )
    regimes_out["regime6_two_competing_true_pairs"] = {
        "planted_pairs": [[6, 8, "R1_BOS_CURR_PREFIX"], [21, 12, "R4_INDUCTION_MATCH"]],
        "n_stage_v_passing_before_cap": r6["stage_v"]["n_passing_before_top1_cap"],
        "selected_pairs": r6["selected_pairs"],
        "runner_up_candidates": r6["stage_v"]["runner_up_candidates"],
        "strictly_at_most_one": len(r6["selected_pairs"]) == 1,
        "winner_is_higher_margin": r6["selected_pairs"] == [[21, 12, "R4_INDUCTION_MATCH"]],
        "holdout_opened": r6["holdout_opened"],
        "opened_count": r6["opened_count"],
        "verdict": r6["verdict"],
        "generalization_scope": r6["generalization_scope"],
        "lock_sha256": r6["lock"]["lock_sha256"],
    }

    # Regime 7: lock_tampering (pair mutation + threshold mutation before opening vault)
    w7 = generate_synthetic_world(seed=701, planted=[planted_one], config=cfg)
    g0_7 = evaluate_gate0_repeatability(w7["repeatability_runs"], cfg)
    sa_7 = run_stage_a_screening(w7["split_a"], cfg)
    sv_7 = run_stage_v_validation(w7["split_v"], sa_7, cfg)
    valid_lock_7 = mint_protocol_lock(
        config=cfg,
        gate0_report=g0_7,
        stage_a_report=sa_7,
        stage_v_report=sv_7,
        rule_params_sha256=w7["rule_params_sha256"],
    )
    # Tamper A: change selected pair
    tampered_pair_lock = ProtocolLock(**(valid_lock_7.payload_dict() | {"lock_sha256": valid_lock_7.lock_sha256}))
    tampered_pair_lock.selected_pair = (0, 0, "R1_BOS_CURR_PREFIX")
    pair_tamper_caught = False
    try:
        w7["vault"].open_and_evaluate(tampered_pair_lock, sv_7)
    except ProtocolLockError:
        pair_tamper_caught = True

    # Tamper B: lower min_recovery threshold AND recompute lock_sha256
    tampered_cfg_dict = dict(valid_lock_7.config_dict)
    tampered_cfg_dict["min_recovery"] = 0.50
    tampered_thresh_lock = ProtocolLock(
        protocol_version=valid_lock_7.protocol_version,
        config_dict=tampered_cfg_dict,
        config_sha256=sha256_canonical(tampered_cfg_dict),
        gate0_passed=valid_lock_7.gate0_passed,
        gate0_digest=valid_lock_7.gate0_digest,
        stage_a_digest=valid_lock_7.stage_a_digest,
        stage_v_passed=valid_lock_7.stage_v_passed,
        precision_sufficient=valid_lock_7.precision_sufficient,
        stage_v_digest=valid_lock_7.stage_v_digest,
        selected_pair=valid_lock_7.selected_pair,
        rule_params_sha256=valid_lock_7.rule_params_sha256,
        lock_sha256="",
    )
    tampered_thresh_lock.lock_sha256 = sha256_canonical(tampered_thresh_lock.payload_dict())
    threshold_tamper_caught = False
    try:
        w7["vault"].open_and_evaluate(tampered_thresh_lock, sv_7)
    except ProtocolLockError:
        threshold_tamper_caught = True

    regimes_out["regime7_lock_tampering"] = {
        "pair_tamper_raised_ProtocolLockError": pair_tamper_caught,
        "threshold_tamper_raised_ProtocolLockError": threshold_tamper_caught,
        "vault_opened_count_after_tampering": w7["vault"].opened_count,
    }

    # Real cross-process Gate 0 probe check
    cross_proc_runs = run_cross_process_repeatability_probe(seed=20270360, n_runs=2)
    cross_proc_gate0 = evaluate_gate0_repeatability(cross_proc_runs, cfg)

    elapsed_sec = time.perf_counter() - t0
    summary = {
        "schema": "smol360m-2400-benchmark/1",
        "protocol_version": PROTOCOL_VERSION,
        "model_name": MODEL_NAME,
        "synthetic_only": True,
        "real_model_accessed": False,
        "real_held_432_accessed": False,
        "grid": {
            "n_layers": N_LAYERS,
            "n_heads_per_layer": N_HEADS_PER_LAYER,
            "n_heads": N_HEADS,
            "n_rule_families": N_RULE_FAMILIES,
            "rule_families": list(RULE_FAMILIES),
            "n_total_pairs": N_TOTAL_PAIRS,
            "max_selected_pairs": cfg.max_selected_pairs,
            "holdout_n_docs": HOLDOUT_N_DOCS,
        },
        "config": cfg.to_dict(),
        "config_sha256": cfg.sha256(),
        "cross_process_gate0_real_subprocesses": {
            "passed": cross_proc_gate0["passed"],
            "max_ulp": cross_proc_gate0["max_ulp"],
            "max_abs_diff": cross_proc_gate0["max_abs_diff"],
            "run_digests": cross_proc_gate0["run_digests"],
            "digest_sha256": cross_proc_gate0["digest_sha256"],
        },
        "regimes": regimes_out,
    }
    summary["benchmark_sha256"] = sha256_canonical(summary)
    summary["elapsed_seconds"] = round(elapsed_sec, 3)

    if output_json is not None:
        output_json.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pre-registered 480 x 5 = 2,400-pair synthetic protocol benchmark (SmolLM2-360M)."
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run full 7-regime 2,400-pair synthetic benchmark.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output JSON path for benchmark results.",
    )
    args = parser.parse_args(argv)
    if args.benchmark or args.out:
        out_path = Path(args.out) if args.out else None
        res = run_full_2400_benchmark(output_json=out_path)
        print(
            json.dumps(
                {
                    "status": "OK",
                    "n_total_pairs": res["grid"]["n_total_pairs"],
                    "elapsed_seconds": res["elapsed_seconds"],
                    "benchmark_sha256": res["benchmark_sha256"],
                    "output_json": str(out_path) if out_path else None,
                },
                indent=2,
            )
        )
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
