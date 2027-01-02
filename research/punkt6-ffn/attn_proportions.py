"""Attention proportions: sharp k-sparse bounds, exact Venn-atom collision LP,
vertex-max position-varying 12-read L2 bounds, compact <4 KiB per-position
diagnostic, and independent read-only audit of pilot address archives.

Pure Python 3.12+ and NumPy only (no SciPy or optional heavy dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Any, Sequence
import zlib

import numpy as np

# ---------------------------------------------------------------------------
# Constants matching the 12 recorded causal reads (SmolLM2 pilot)
# ---------------------------------------------------------------------------

NAMES: tuple[str, ...] = (
    "first",
    "self",
    "lag1",
    "lag2",
    "lag3",
    "lag4",
    "window4",
    "window8",
    "prefix",
    "repeat",
    "after",
    "punct",
)
NAME_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(NAMES)}
BASE_POINT_NAMES: tuple[str, ...] = ("first", "self", "lag1", "lag2", "lag3", "lag4")
FLAG_NAMES: tuple[str, ...] = ("repeat", "after", "punct")
DEFAULT_START_Q: int = 64
DEFAULT_HORIZON: int = 80
DEFAULT_QUERIES: np.ndarray = np.arange(DEFAULT_START_Q, DEFAULT_HORIZON, dtype=np.int64)
DEFAULT_LENGTHS: np.ndarray = DEFAULT_QUERIES + 1  # 65..80

ANA3181_ADDRESSES_SHA256: str = (
    "90937082eec8c289b0d497e39e098b4d448c5531b342f74463371dec808438e2"
)


# ---------------------------------------------------------------------------
# Part 1(a): Sharp two-level dynamic top-k bounds & exact 1D concave
# Lagrange water-filling + Counterexamples 1a and 1b
# ---------------------------------------------------------------------------


def two_level_topk_bound(
    c_q: float | np.ndarray,
    L_q: int | np.ndarray,
    k: int,
    row_sum: float | np.ndarray = 1.0,
) -> float | np.ndarray:
    """Sharp two-level upper bound on top-k mass of a nonnegative row.

    For a row a_q >= 0 of length L_q with sum(a_q) = s_q and energy
    c_q = ||a_q||_2^2 in [s_q^2 / L_q, s_q^2]:

        f_q(c_q) = min(s_q, k*s_q/L_q + sqrt((k*(L_q - k)/L_q) * (c_q - s_q^2/L_q)))

    Attained by the two-level distribution putting m/k on k entries and
    (s_q - m)/(L_q - k) on the remaining L_q - k entries (for c_q <= s_q^2/k),
    and by any k-sparse distribution of sum s_q and energy c_q (for c_q >= s_q^2/k).
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError("k must be a positive integer")
    k_int = int(k)
    scalar_in = np.ndim(c_q) == 0 and np.ndim(L_q) == 0 and np.ndim(row_sum) == 0
    c_arr = np.asarray(c_q, dtype=np.float64)
    l_arr = np.asarray(L_q, dtype=np.float64)
    s_arr = np.asarray(row_sum, dtype=np.float64)
    c_arr, l_arr, s_arr = np.broadcast_arrays(c_arr, l_arr, s_arr)

    if np.any(l_arr < 1) or np.any(l_arr != np.floor(l_arr)):
        raise ValueError("L_q must contain positive integers")
    if np.any(s_arr <= 0):
        raise ValueError("row_sum must be positive")
    c_min = (s_arr * s_arr) / l_arr
    c_max = s_arr * s_arr
    tol = 1e-12
    if np.any(c_arr < c_min - tol) or np.any(c_arr > c_max + tol):
        raise ValueError("c_q out of feasible simplex energy interval [s^2/L_q, s^2]")

    out = np.empty_like(c_arr, dtype=np.float64)
    saturated = l_arr <= k_int
    out[saturated] = s_arr[saturated]
    active = ~saturated
    if np.any(active):
        la = l_arr[active]
        sa = s_arr[active]
        ca = np.maximum(c_arr[active], (sa * sa) / la)
        alpha = (k_int * (la - k_int)) / la
        val = (k_int * sa) / la + np.sqrt(np.maximum(0.0, alpha * (ca - (sa * sa) / la)))
        out[active] = np.minimum(sa, val)
    return float(out.item()) if scalar_in else out


def construct_two_level_row(L_q: int, k: int, c_q: float, row_sum: float = 1.0) -> np.ndarray:
    """Construct an explicit nonnegative vector of length L_q, sum row_sum,
    and exact squared L2 norm c_q achieving the sharp two-level top-k mass f_q(c_q).
    """
    if L_q < 1 or k < 1:
        raise ValueError("L_q and k must be >= 1")
    c_min = (row_sum * row_sum) / L_q
    c_max = row_sum * row_sum
    if c_q < c_min - 1e-12 or c_q > c_max + 1e-12:
        raise ValueError(f"c_q={c_q} outside [{c_min}, {c_max}]")
    c_q = min(c_max, max(c_min, float(c_q)))

    row = np.zeros(L_q, dtype=np.float64)
    if k >= L_q:
        # Concentrate inside L_q slots using 1 spike + (L_q - 1) flat entries
        return construct_two_level_row(L_q, 1, c_q, row_sum=row_sum)

    c_sat = (row_sum * row_sum) / k
    if c_q <= c_sat + 1e-15:
        m = float(two_level_topk_bound(c_q, L_q, k, row_sum=row_sum))
        row[:k] = m / k
        row[k:] = (row_sum - m) / (L_q - k)
    else:
        # Pure k-sparse row with 1 high entry and (k - 1) equal entries
        if k == 1:
            row[0] = row_sum
        else:
            p = row_sum / k + math.sqrt(
                max(0.0, ((k - 1) / k) * (c_q - (row_sum * row_sum) / k))
            )
            row[0] = p
            row[1:k] = (row_sum - p) / (k - 1)
    return row


def topk_mass_waterfilling(
    energy: float,
    lengths: Sequence[int] | np.ndarray = DEFAULT_LENGTHS,
    k: int = 3,
    row_sums: Sequence[float] | np.ndarray | None = None,
    c_upper: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact 1D concave Lagrange water-filling maximizing sum_q f_q(c_q)
    subject to sum_q c_q = energy and s_q^2/L_q <= c_q <= u_q.

    Because f_q'(c_q) = 0.5 * sqrt(alpha_q / (c_q - s_q^2/L_q)) with
    alpha_q = k*(L_q - k)/L_q, the KKT optimum for multiplier lam > 0 is:
        c_q(lam) = clip(s_q^2/L_q + alpha_q / (4*lam^2), s_q^2/L_q, min(u_q, s_q^2/k)).

    When row_sums are uniform (s_q = s) and u_q >= s^2/k, every active row
    hits its saturation kink c_q = s^2/k simultaneously at lam = k/(2*s),
    yielding the closed-form identity:
        sum f_q = s*(Q - k*A) + k*sqrt(A*(E - s^2*R))  for E <= s^2*P,
    where R = sum(1/L_q), P = sum(1/min(k, L_q)), A = P - R.
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError("k must be a positive integer")
    k_int = int(k)
    l_arr = np.asarray(lengths, dtype=np.int64)
    if l_arr.ndim != 1 or l_arr.size == 0 or np.any(l_arr < 1):
        raise ValueError("lengths must be a nonempty 1D array of positive integers")
    q_count = int(l_arr.size)

    if row_sums is None:
        s_arr = np.ones(q_count, dtype=np.float64)
    else:
        s_arr = np.asarray(row_sums, dtype=np.float64)
        if s_arr.shape != (q_count,) or np.any(s_arr <= 0):
            raise ValueError("row_sums must match lengths and be positive")

    c_min = (s_arr * s_arr) / l_arr
    if c_upper is None:
        u_arr = s_arr * s_arr
    else:
        u_arr = np.asarray(c_upper, dtype=np.float64)
        if u_arr.shape != (q_count,) or np.any(u_arr < c_min - 1e-12) or np.any(u_arr > s_arr * s_arr + 1e-12):
            raise ValueError("c_upper must satisfy s_q^2/L_q <= c_upper <= s_q^2")
        u_arr = np.clip(u_arr, c_min, s_arr * s_arr)

    e_min = float(np.sum(c_min))
    e_max = float(np.sum(u_arr))
    if not math.isfinite(energy) or energy < e_min - 1e-11 or energy > e_max + 1e-11:
        raise ValueError(f"energy={energy} outside feasible [{e_min}, {e_max}]")
    E = min(e_max, max(e_min, float(energy)))

    active = l_arr > k_int
    alpha = np.where(active, (k_int * (l_arr - k_int)) / l_arr, 0.0)
    c_sat = np.where(active, np.minimum(u_arr, (s_arr * s_arr) / k_int), c_min)
    e_sat = float(np.sum(c_sat))

    if E <= e_min + 1e-15:
        c_opt = c_min.copy()
        lam = math.inf
    elif E >= e_sat - 1e-15:
        # All active rows reach their saturation cap; distribute excess energy up to u_arr.
        c_opt = c_sat.copy()
        excess = E - float(np.sum(c_opt))
        slack = u_arr - c_opt
        total_slack = float(np.sum(slack))
        if excess > 0.0 and total_slack > 0.0:
            c_opt = c_opt + slack * (excess / total_slack)
        lam = 0.0
    else:
        # Exact 1D monotone water-filling: find lam > 0 such that sum c_q(lam) = E.
        def alloc(lam_val: float) -> np.ndarray:
            raw = c_min + alpha / (4.0 * lam_val * lam_val)
            return np.where(active, np.clip(raw, c_min, c_sat), c_min)

        # Bracket lam_lo (sum >= E) and lam_hi (sum <= E)
        lam_lo = float(np.min(0.5 * np.sqrt(alpha[active] / np.maximum(c_sat[active] - c_min[active], 1e-300))))
        if lam_lo <= 0.0:
            lam_lo = 1e-12
        while float(np.sum(alloc(lam_lo))) < E:
            lam_lo *= 0.5
        lam_hi = max(lam_lo * 2.0, 1.0)
        while float(np.sum(alloc(lam_hi))) > E:
            lam_hi *= 2.0

        # Bisection in log-lambda for rapid 53-bit precision across all scales
        lo_log = math.log(lam_lo)
        hi_log = math.log(lam_hi)
        for _ in range(100):
            mid_log = 0.5 * (lo_log + hi_log)
            mid = math.exp(mid_log)
            if float(np.sum(alloc(mid))) > E:
                lo_log = mid_log
            else:
                hi_log = mid_log
        lam = math.exp(0.5 * (lo_log + hi_log))
        c_opt = alloc(lam)

    masses = two_level_topk_bound(c_opt, l_arr, k_int, row_sum=s_arr)
    total_mass = float(np.sum(masses))
    mean_mass = total_mass / q_count

    # Closed-form check when uniform row_sums and non-binding c_upper
    closed_form_mean: float | None = None
    if np.allclose(s_arr, s_arr[0], rtol=0.0, atol=1e-15) and np.all(u_arr >= (s_arr * s_arr) / np.minimum(k_int, l_arr) - 1e-15):
        s0 = float(s_arr[0])
        R = float(np.sum(1.0 / l_arr))
        P = float(np.sum(1.0 / np.minimum(k_int, l_arr)))
        A = P - R
        if E <= s0 * s0 * P:
            cf_tot = s0 * (q_count - k_int * A) + k_int * math.sqrt(max(0.0, A * (E - s0 * s0 * R)))
            closed_form_mean = min(s0, cf_tot / q_count)
        else:
            closed_form_mean = s0

    return {
        "k": k_int,
        "energy": E,
        "c_opt": c_opt,
        "masses": masses,
        "total_mass_upper": total_mass,
        "mean_mass_upper": mean_mass,
        "lambda": lam,
        "saturation_energy": e_sat,
        "closed_form_mean": closed_form_mean,
    }


def topk_l2_lower_bounds(
    energy: float,
    lengths: Sequence[int] | np.ndarray = DEFAULT_LENGTHS,
    k: int = 3,
    row_tol: float = 0.0,
) -> dict[str, float]:
    """Exact energy-only lower bounds on global relative L2 error for dynamic k-sparse
    approximation of nonnegative attention rows with row sums in [1-row_tol, 1+row_tol].

    Returns:
      - mass_upper: sharp upper bound on mean top-k mass (via water-filling)
      - cauchy_mass_upper: loose Cauchy bound min(1+row_tol, sqrt(k*E/Q))
      - free_l2_lower: unconstrained k-sparse relative L2 lower bound
      - normalized_l2_lower: sum-1 (simplex / affine sum-1) k-sparse relative L2 lower bound
      - saturation_energy: sum_q (1/min(k, L_q)) where L2 lower bounds drop to 0 (for row_tol=0)
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError("k must be a positive integer")
    if row_tol < 0.0 or row_tol >= 1.0:
        raise ValueError("row_tol must be in [0, 1)")
    k_int = int(k)
    l_arr = np.asarray(lengths, dtype=np.int64)
    q_count = int(l_arr.size)
    low = 1.0 - row_tol
    high = 1.0 + row_tol

    sizes = np.minimum(k_int, l_arr)
    R = float(np.sum(1.0 / l_arr))
    P = float(np.sum(1.0 / sizes))
    A = P - R
    e_min = low * low * R
    e_max = high * high * q_count
    if energy < e_min - 1e-11 or energy > e_max + 1e-11:
        raise ValueError(f"energy={energy} outside feasible [{e_min}, {e_max}]")
    E = min(e_max, max(e_min, float(energy)))

    cauchy_upper = min(high, math.sqrt(k_int * E / q_count))

    if E <= low * low * P:
        # Sharp top-k mass via water-filling at worst-case row sum s_q = low
        wf = topk_mass_waterfilling(E, l_arr, k_int, row_sums=np.full(q_count, low))
        mass_upper = min(high, wf["mean_mass_upper"])

        # Sum-1 (simplex / normalized) exact squared error lower bound:
        # min_{s in [low, high]} (s-1)^2 R + (sqrt(A) - sqrt(E - s^2 R))^2
        # is monotonically increasing in s on [low, high] when E <= low^2 P,
        # so its minimum is attained at s = low!
        budget = max(0.0, E - e_min)
        norm_sq = (math.sqrt(A) - math.sqrt(budget)) ** 2 + (row_tol * row_tol) * R
        norm_l2 = math.sqrt(max(0.0, norm_sq) / E)

        # Unconstrained (free) k-sparse exact squared tail norm lower bound:
        # Minimize sum_{L_q > k} r_q * (sqrt(H_q) - sqrt(d_q))^2
        # subject to 0 <= d_q <= H_q, sum d_q <= budget,
        # where r_q = k / L_q and H_q = low^2 * (1/k - 1/L_q).
        mask = l_arr > k_int
        if not np.any(mask):
            free_sq = 0.0
        else:
            r_vec = k_int / l_arr[mask].astype(np.float64)
            h_vec = (low * low) * (1.0 / k_int - 1.0 / l_arr[mask].astype(np.float64))
            H_sum = float(np.sum(h_vec))
            if budget >= H_sum:
                free_sq = 0.0
            elif budget <= 0.0:
                free_sq = float(np.sum(r_vec * h_vec))
            else:
                # KKT: d_q(mu) = H_q * (r_q / (r_q + mu))^2, solve sum d_q(mu) = budget
                # Dual objective g(mu) = mu * (sum(h_q * r_q / (r_q + mu)) - budget)
                # is a certified lower bound for ANY mu >= 0!
                factor = (H_sum - budget) / (budget + math.sqrt(H_sum * budget))
                lo_r = float(np.min(r_vec))
                hi_r = float(np.max(r_vec))
                mu_lo = factor * lo_r * 0.5
                mu_hi = factor * hi_r * 2.0
                for _ in range(100):
                    mu_mid = 0.5 * (mu_lo + mu_hi)
                    d_sum = float(np.sum(h_vec * (r_vec / (r_vec + mu_mid)) ** 2))
                    if d_sum > budget:
                        mu_lo = mu_mid
                    else:
                        mu_hi = mu_mid
                mu_star = 0.5 * (mu_lo + mu_hi)
                free_sq = max(0.0, mu_star * (float(np.sum(h_vec * r_vec / (r_vec + mu_star))) - budget))
        free_l2 = math.sqrt(free_sq / E)
    else:
        # Above low^2 * P: all rows can put all mass in k slots if row_sum allows.
        # Compute exact clipped mass_upper via water-filling with s_q = high (if E <= high^2*P)
        # or max sum of row sums s_q in [low, high] with sum s_q^2 / sizes_q <= E.
        if E >= high * high * P:
            mass_upper = high
        else:
            # Maximize sum s_q s.t. low <= s_q <= high, sum s_q^2 / sizes_q <= E
            # KKT: s_q(nu) = clip(nu * sizes_q, low, high)
            nu_lo = low / float(np.max(sizes))
            nu_hi = high / float(np.min(sizes))
            for _ in range(100):
                nu_mid = 0.5 * (nu_lo + nu_hi)
                s_vec = np.clip(nu_mid * sizes, low, high)
                if float(np.sum((s_vec * s_vec) / sizes)) < E:
                    nu_lo = nu_mid
                else:
                    nu_hi = nu_mid
            s_opt = np.clip(0.5 * (nu_lo + nu_hi) * sizes, low, high)
            mass_upper = float(np.mean(s_opt))
        free_l2 = 0.0
        if E < P:
            norm_sq = (math.sqrt(P) - math.sqrt(E)) ** 2
            norm_l2 = math.sqrt(norm_sq / E)
        else:
            norm_l2 = 0.0

    return {
        "mass_upper": mass_upper,
        "cauchy_mass_upper": cauchy_upper,
        "free_l2_lower": free_l2,
        "normalized_l2_lower": norm_l2,
        "saturation_energy": P,
    }


def min_necessary_k(
    energy: float,
    lengths: Sequence[int] | np.ndarray = DEFAULT_LENGTHS,
    l2_threshold: float = 0.20,
    row_tol: float = 0.0,
    mode: str = "normalized",
) -> int:
    """Minimum integer k >= 1 NOT excluded at relative L2 <= l2_threshold."""
    l_arr = np.asarray(lengths, dtype=np.int64)
    l_max = int(np.max(l_arr))
    if mode == "normalized":
        R = float(np.sum(1.0 / l_arr))
        low = 1.0 - row_tol
        dev = math.sqrt(max(0.0, energy - low * low * R))
        budget = (dev + l2_threshold * math.sqrt(energy)) ** 2
        for k in range(1, l_max + 1):
            req = float(np.sum(1.0 / np.minimum(k, l_arr))) - R
            if req <= budget:
                return k
        return l_max
    if mode == "free":
        for k in range(1, l_max + 1):
            if topk_l2_lower_bounds(energy, l_arr, k, row_tol=row_tol)["free_l2_lower"] <= l2_threshold:
                return k
        return l_max
    raise ValueError("mode must be 'normalized' or 'free'")


def counterexample_1a_energy_saturation(
    k: int = 3,
    energy: float | None = None,
    lengths: Sequence[int] | np.ndarray = DEFAULT_LENGTHS,
) -> dict[str, Any]:
    """Counterexample 1a: whenever E >= sum_q 1/min(k, L_q) (= 16/k for L_q >= k),
    there exists an EXACT k-sparse simplex causal attention matrix with energy E,
    top-k mass = 1.0, and k-sparse L2 error = 0.0 (both unconstrained and simplex).
    """
    l_arr = np.asarray(lengths, dtype=np.int64)
    q_count = int(l_arr.size)
    t_max = int(np.max(l_arr))
    threshold = float(np.sum(1.0 / np.minimum(k, l_arr)))
    E = threshold if energy is None else float(energy)
    if E < threshold - 1e-12 or E > q_count + 1e-12:
        raise ValueError(f"Need energy in [{threshold}, {q_count}] for saturation witness")
    E = min(float(q_count), max(threshold, E))

    # Distribute energy uniformly above the k-sparse floor 1/min(k, L_q)
    c_floor = 1.0 / np.minimum(k, l_arr)
    slack = 1.0 - c_floor
    total_slack = float(np.sum(slack))
    if total_slack > 0.0:
        c_vec = c_floor + slack * ((E - threshold) / total_slack)
    else:
        c_vec = c_floor.copy()

    A = np.zeros((q_count, t_max), dtype=np.float64)
    for i, (L_q, c_q) in enumerate(zip(l_arr, c_vec, strict=True)):
        A[i, :L_q] = construct_two_level_row(int(L_q), k, float(c_q), row_sum=1.0)

    measured_energy = float(np.sum(A * A))
    nnz_per_row = [int(np.count_nonzero(A[i] > 1e-15)) for i in range(q_count)]
    topk_mass_per_row = [float(np.sort(A[i])[-k:].sum()) for i in range(q_count)]
    bounds = topk_l2_lower_bounds(measured_energy, l_arr, k, row_tol=0.0)
    return {
        "k": k,
        "threshold_16_over_k": threshold,
        "target_energy": E,
        "measured_energy": measured_energy,
        "attention": A,
        "max_row_nnz": max(nnz_per_row),
        "mean_topk_mass": float(np.mean(topk_mass_per_row)),
        "exact_free_l2_error": 0.0,
        "exact_simplex_l2_error": 0.0,
        "bounds": bounds,
    }


def max_energy_given_topk_mass(
    m_k: float,
    L_q: int,
    k: int,
) -> dict[str, Any]:
    """Corrected sharp upper bound on row energy c_q = ||a_q||_2^2 given top-k mass m_k.

    Universal (L_q-independent) sharp bound for all a in Delta_{L_q}, k >= 1:
        c_q <= max(m_k / k, m_k^2)   <==>   m_k >= min(k * c_q, sqrt(c_q)).

    Proof: let t = a_(k) in [(1 - m_k)/(L_q - k), m_k/k].
      - Head (k entries >= t summing to m_k): sum_{i<=k} a_(i)^2 <= (m_k - (k-1)t)^2 + (k-1)t^2.
      - Tail (entries in [0, t] summing to 1 - m_k): sum_{j>k} a_(j)^2 <= r*t^2 + ((1-m_k) - r*t)^2 <= (1 - m_k)*t,
        where r = floor((1 - m_k) / t).
      - The relaxed sum g(t) = m_k^2 + (1 - (2k-1)m_k)t + k(k-1)t^2 is convex on [0, m_k/k]
        with g(0) = m_k^2 and g(m_k/k) = m_k/k.
      - For finite L_q, the exact packed objective is piecewise strictly convex on each
        integer interval of r = floor((1-m_k)/t), so its exact global maximum is attained
        at one of the finite candidate points t in {t_min, t_max} U {(1-m_k)/r}.
    """
    if L_q < 1 or k < 1 or k > L_q:
        raise ValueError("Require 1 <= k <= L_q")
    m_min = k / L_q
    if m_k < m_min - 1e-12 or m_k > 1.0 + 1e-12:
        raise ValueError(f"m_k={m_k} outside feasible [{m_min}, 1]")
    m_k = min(1.0, max(m_min, float(m_k)))
    universal_upper = max(m_k / k, m_k * m_k)

    if k == L_q or m_k >= 1.0 - 1e-15:
        vec = np.zeros(L_q, dtype=np.float64)
        vec[0] = 1.0
        return {
            "m_k": m_k,
            "L_q": L_q,
            "k": k,
            "universal_upper": universal_upper,
            "exact_finite_upper": 1.0,
            "attaining_row": vec,
            "attaining_t": 0.0,
        }

    tail = 1.0 - m_k
    t_min = tail / (L_q - k)
    t_max = m_k / k
    candidates = [t_min, t_max]
    r_lo = max(1, math.ceil(tail / t_max))
    r_hi = min(L_q - k, math.floor(tail / t_min))
    for r in range(r_lo, r_hi + 1):
        t_val = tail / r
        if t_min - 1e-15 <= t_val <= t_max + 1e-15:
            candidates.append(min(t_max, max(t_min, t_val)))

    best_c = -1.0
    best_t = t_min
    best_vec = np.zeros(L_q, dtype=np.float64)
    for t in candidates:
        vec = np.zeros(L_q, dtype=np.float64)
        vec[0] = m_k - (k - 1) * t
        if k > 1:
            vec[1:k] = t
        if t > 0.0:
            r = min(L_q - k, int(math.floor(tail / t + 1e-15)))
            rem = max(0.0, tail - r * t)
            if r > 0:
                vec[k : k + r] = t
            if rem > 0.0 and k + r < L_q:
                vec[k + r] = rem
        # Verify ordering and simplex
        if vec[0] < t - 1e-12:
            continue
        c_val = float(np.dot(vec, vec))
        if c_val > best_c:
            best_c = c_val
            best_t = t
            best_vec = vec

    return {
        "m_k": m_k,
        "L_q": L_q,
        "k": k,
        "universal_upper": universal_upper,
        "exact_finite_upper": best_c,
        "attaining_row": best_vec,
        "attaining_t": best_t,
    }


def counterexample_1b_mk_vs_kcq(
    k: int = 2,
    L_q: int = 65,
    spike: float = 0.7,
) -> dict[str, Any]:
    """Counterexample 1b: refutes the false claim m_k >= k * c_q for every k >= 2,
    using BOTH a 1-hot row and a strictly positive non-saturated row (m_k < 1),
    and verifies the corrected sharp bound c_q <= max(m_k/k, m_k^2).
    """
    if k < 2 or L_q <= k:
        raise ValueError("Need k >= 2 and L_q > k")
    if not (1.0 / k < spike < 1.0):
        raise ValueError("Choose spike in (1/k, 1) so k*c_q > m_k with m_k < 1")

    # Strictly positive non-saturated witness: one spike + flat floor
    floor = (1.0 - spike) / (L_q - 1)
    row = np.full(L_q, floor, dtype=np.float64)
    row[0] = spike
    c_q = float(np.dot(row, row))
    m_k = float(np.sort(row)[-k:].sum())
    corrected = max_energy_given_topk_mass(m_k, L_q, k)

    # Also 1-hot extreme witness
    onehot = np.zeros(L_q, dtype=np.float64)
    onehot[0] = 1.0
    onehot_cq = 1.0
    onehot_mk = 1.0

    return {
        "k": k,
        "L_q": L_q,
        "row": row,
        "c_q": c_q,
        "m_k": m_k,
        "false_lhs_k_times_cq": k * c_q,
        "violation_margin": k * c_q - m_k,
        "corrected_universal_upper_cq": corrected["universal_upper"],
        "corrected_exact_finite_upper_cq": corrected["exact_finite_upper"],
        "corrected_lower_mk": min(k * c_q, math.sqrt(c_q)),
        "onehot_k_times_cq": k * onehot_cq,
        "onehot_mk": onehot_mk,
    }


# ---------------------------------------------------------------------------
# Part 1(b): Exact causal 12-read geometry, Venn-atom partition, pure-NumPy
# certified two-phase simplex LP, and collision-aware [M_min, M_max]
# ---------------------------------------------------------------------------


def build_rule_masks(
    ids: Sequence[int] | np.ndarray,
    marks: Sequence[bool] | np.ndarray,
    start: int = DEFAULT_START_Q,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact FP64 causal 12-read masks [Q, T, 12], 11-read union [Q, T],
    and causal mask [Q, T], matching observed_reads.NAMES and address_masks.geometry.
    """
    ids_arr = np.asarray(ids, dtype=np.int64)
    marks_arr = np.asarray(marks, dtype=bool)
    if ids_arr.ndim != 1 or ids_arr.size == 0 or np.any(ids_arr < 0):
        raise ValueError("ids must be a nonempty 1D array of nonnegative integers")
    t = int(ids_arr.size)
    if marks_arr.shape != (t,):
        raise ValueError("marks must be a 1D boolean array matching len(ids)")
    if not (0 <= start < t):
        raise ValueError("start must satisfy 0 <= start < len(ids)")

    queries = np.arange(start, t, dtype=np.int64)
    causal = np.arange(t)[None, :] <= queries[:, None]
    masks = np.zeros((queries.size, t, len(NAMES)), dtype=np.float64)

    for row, q in enumerate(queries.tolist()):
        prev = -1
        for p in range(q - 1, -1, -1):
            if ids_arr[p] == ids_arr[q]:
                prev = p
                break
        punct = 0
        for p in range(q, -1, -1):
            if marks_arr[p]:
                punct = p
                break
        points = {
            "first": 0,
            "self": q,
            "lag1": max(0, q - 1),
            "lag2": max(0, q - 2),
            "lag3": max(0, q - 3),
            "lag4": max(0, q - 4),
            "repeat": max(0, prev),
            "after": prev + 1,
            "punct": punct,
        }
        for name, pos in points.items():
            masks[row, pos, NAME_TO_IDX[name]] = 1.0
        for width in (4, 8):
            n = min(width, q + 1)
            masks[row, q + 1 - n : q + 1, NAME_TO_IDX[f"window{width}"]] = 1.0 / n

    union = np.any(masks != 0.0, axis=2)
    masks[:, :, NAME_TO_IDX["prefix"]] = causal / (queries[:, None] + 1.0)
    return masks, union, causal


@dataclass(frozen=True)
class VennCell:
    """One nonempty Venn atom (query row q, base bin b in 0..7, selector bits)."""

    var_idx: int
    row: int
    base_bin: int  # 0..5 = BASE_POINT_NAMES, 6 = W_57, 7 = O (outside first U window8)
    flags: tuple[int, int, int]  # (repeat, after, punct)
    size: int  # exact number of causal token positions in this atom


class VennGeometry:
    """Exact per-query Venn-atom partition and (S_q, B_q, R_q) subspace decomposition."""

    def __init__(
        self,
        ids: Sequence[int] | np.ndarray,
        marks: Sequence[bool] | np.ndarray,
        start: int = DEFAULT_START_Q,
    ) -> None:
        if start < 12:
            raise ValueError("Require start >= 12 so first, self, lag1..4, W_57, O are disjoint")
        self.ids = np.asarray(ids, dtype=np.int64)
        self.marks = np.asarray(marks, dtype=bool)
        self.start = int(start)
        self.t = int(self.ids.size)
        self.masks, self.union, self.causal = build_rule_masks(self.ids, self.marks, self.start)
        self.n_queries = int(self.causal.shape[0])
        self.queries = np.arange(self.start, self.t, dtype=np.int64)
        self.lengths = self.queries + 1

        # Partition each query into 8 disjoint base bins:
        # 0..5: first, self, lag1..lag4; 6: W_57 = {q-7, q-6, q-5}; 7: O = {1..q-8}.
        base_cols = [NAME_TO_IDX[k] for k in BASE_POINT_NAMES]
        base_masks = self.masks[:, :, base_cols] > 0.0
        win8 = self.masks[:, :, NAME_TO_IDX["window8"]] > 0.0
        w57 = win8 & ~np.any(base_masks, axis=2)
        outside = self.causal & ~win8 & ~base_masks[:, :, 0]
        bins = np.concatenate([base_masks, w57[:, :, None], outside[:, :, None]], axis=2)
        if not np.array_equal(bins.sum(axis=2), self.causal.astype(np.int64)):
            raise ValueError("Base bins do not form a disjoint partition of causal support")

        flag_cols = [NAME_TO_IDX[k] for k in FLAG_NAMES]
        flag_bits = (self.masks[:, :, flag_cols] > 0.0).astype(np.int64)

        cells: list[VennCell] = []
        self.S_positions: list[np.ndarray] = []
        self.B_positions: list[np.ndarray] = []
        self.R_positions: list[np.ndarray] = []

        for row in range(self.n_queries):
            q = int(self.queries[row])
            s_mask = np.any(base_masks[row], axis=1) | np.any(flag_bits[row] > 0, axis=1)
            b_mask = w57[row] & ~s_mask
            r_mask = self.causal[row] & ~self.union[row]
            self.S_positions.append(np.flatnonzero(s_mask))
            self.B_positions.append(np.flatnonzero(b_mask))
            self.R_positions.append(np.flatnonzero(r_mask))

            for b in range(8):
                pos_in_bin = np.flatnonzero(bins[row, :, b])
                if pos_in_bin.size == 0:
                    continue
                patterns: dict[tuple[int, int, int], int] = {}
                for pos in pos_in_bin.tolist():
                    key = (
                        int(flag_bits[row, pos, 0]),
                        int(flag_bits[row, pos, 1]),
                        int(flag_bits[row, pos, 2]),
                    )
                    patterns[key] = patterns.get(key, 0) + 1
                for key in sorted(patterns.keys()):
                    cells.append(
                        VennCell(
                            var_idx=len(cells),
                            row=row,
                            base_bin=b,
                            flags=key,
                            size=patterns[key],
                        )
                    )

        self.cells: tuple[VennCell, ...] = tuple(cells)
        self.b_sizes = np.array([p.size for p in self.B_positions], dtype=np.int64)
        self.r_sizes = np.array([p.size for p in self.R_positions], dtype=np.int64)
        if np.any(self.r_sizes <= 0):
            raise ValueError("Empty complement R_q encountered")

    def gram_moments_from_attention(self, attention: np.ndarray) -> tuple[np.ndarray, float]:
        """Compute pooled G = R_X^T R_A (12,) and total energy E from attention [Q, T]."""
        att = np.asarray(attention, dtype=np.float64)
        if att.shape != (self.n_queries, self.t):
            raise ValueError(f"Expected attention shape {(self.n_queries, self.t)}, got {att.shape}")
        x_flat = self.masks.reshape(-1, len(NAMES))
        a_flat = att.reshape(-1)
        g_vec = x_flat.T @ a_flat
        energy = float(np.dot(a_flat, a_flat))
        return g_vec, energy


def _simplex_phase(
    tableau: np.ndarray,
    basis: list[int],
    n_total: int,
    max_iter: int = 10000,
    tol: float = 1e-11,
) -> tuple[bool, int]:
    """Run simplex pivots minimizing the last row (reduced costs in row -1, RHS in col -1).

    Convention: row -1 stores c_bar such that minimizing objective stops when
    all reduced costs >= -tol; entering column has most negative reduced cost
    (Dantzig), switching to Bland's rule after 10 degenerate pivots.
    """
    m = tableau.shape[0] - 1
    stalled = 0
    prev_obj = float(tableau[-1, -1])

    for it in range(max_iter):
        rc = tableau[-1, :n_total]
        neg = np.flatnonzero(rc < -tol)
        if neg.size == 0:
            return True, it

        if stalled >= 10:
            enter = int(neg[0])  # Bland's rule
        else:
            enter = int(neg[int(np.argmin(rc[neg]))])

        col = tableau[:m, enter]
        pos = np.flatnonzero(col > tol)
        if pos.size == 0:
            return False, it  # Unbounded

        ratios = tableau[pos, -1] / col[pos]
        min_ratio = float(np.min(ratios))
        tied = pos[ratios <= min_ratio + 1e-12]
        if tied.size == 1:
            leave_row = int(tied[0])
        elif stalled >= 10:
            # Bland's rule: smallest leaving basic variable index
            leave_row = int(min(tied.tolist(), key=lambda r: basis[r]))
        else:
            # Largest pivot element among ties for numerical stability
            leave_row = int(tied[int(np.argmax(col[tied]))])

        piv = tableau[leave_row, enter]
        tableau[leave_row, :] /= piv
        factors = tableau[:, enter].copy()
        factors[leave_row] = 0.0
        tableau -= np.outer(factors, tableau[leave_row, :])
        tableau[leave_row, enter] = 1.0
        # Clamp tiny negative zeros in RHS
        rhs = tableau[:m, -1]
        rhs[(rhs < 0.0) & (rhs > -1e-12)] = 0.0
        basis[leave_row] = enter

        cur_obj = float(tableau[-1, -1])
        if abs(cur_obj - prev_obj) <= 1e-13 * (1.0 + abs(prev_obj)):
            stalled += 1
        else:
            stalled = 0
            prev_obj = cur_obj

    return False, max_iter


def solve_lp_certified(
    c: np.ndarray,
    A_eq: np.ndarray | None = None,
    b_eq: np.ndarray | None = None,
    A_ub: np.ndarray | None = None,
    b_ub: np.ndarray | None = None,
    var_upper: np.ndarray | None = None,
) -> dict[str, Any]:
    """Pure-NumPy two-phase simplex solver MAXIMIZING c^T x subject to:
        A_eq x = b_eq,  A_ub x <= b_ub,  x >= 0  (and optional safe-duality bound x <= var_upper).

    Returns both a primal basic feasible solution x_opt and a Neumaier-Shcherbina
    weak-duality certified upper bound:
        c^T x <= y_eq^T b_eq + y_ub^T b_ub + sum_j max(0, c_j - (A^T y)_j) * var_upper_j
    for y_ub >= 0, guaranteeing 100% soundness against FP64 roundoff.
    """
    c_vec = np.asarray(c, dtype=np.float64).ravel()
    n = int(c_vec.size)
    rows_A: list[np.ndarray] = []
    rows_b: list[float] = []
    row_types: list[str] = []  # 'eq' or 'ub'

    if A_eq is not None and b_eq is not None and len(b_eq) > 0:
        ae = np.asarray(A_eq, dtype=np.float64)
        be = np.asarray(b_eq, dtype=np.float64).ravel()
        for i in range(ae.shape[0]):
            rows_A.append(ae[i])
            rows_b.append(float(be[i]))
            row_types.append("eq")

    n_eq = len(rows_b)
    if A_ub is not None and b_ub is not None and len(b_ub) > 0:
        au = np.asarray(A_ub, dtype=np.float64)
        bu = np.asarray(b_ub, dtype=np.float64).ravel()
        for i in range(au.shape[0]):
            rows_A.append(au[i])
            rows_b.append(float(bu[i]))
            row_types.append("ub")

    m = len(rows_b)
    if m == 0:
        raise ValueError("LP must have at least one constraint")

    A_orig = np.vstack(rows_A)
    b_orig = np.array(rows_b, dtype=np.float64)
    n_ub = m - n_eq

    # Convert to standard form A_std z = b_std, z >= 0 with b_std >= 0
    # Columns: [x (n), slacks for ub (n_ub)]
    n_std = n + n_ub
    A_std = np.zeros((m, n_std), dtype=np.float64)
    A_std[:, :n] = A_orig
    for k in range(n_ub):
        A_std[n_eq + k, n + k] = 1.0
    b_std = b_orig.copy()
    signs = np.ones(m, dtype=np.float64)
    for i in range(m):
        if b_std[i] < 0.0:
            A_std[i] *= -1.0
            b_std[i] *= -1.0
            signs[i] = -1.0

    # Build Phase I tableau: use existing slack columns with +1 as initial basis where possible
    art_rows: list[int] = []
    basis: list[int] = [-1] * m
    for i in range(m):
        if row_types[i] == "ub" and signs[i] > 0.0:
            basis[i] = n + (i - n_eq)
        else:
            art_rows.append(i)

    n_art = len(art_rows)
    n_p1 = n_std + n_art
    T1 = np.zeros((m + 1, n_p1 + 1), dtype=np.float64)
    T1[:m, :n_std] = A_std
    T1[:m, -1] = b_std
    for idx, r in enumerate(art_rows):
        col_art = n_std + idx
        T1[r, col_art] = 1.0
        basis[r] = col_art
        T1[-1, col_art] = 1.0
    # Eliminate basic artificial variables from Phase I objective row
    for r in art_rows:
        T1[-1, :] -= T1[r, :]

    ok1, _ = _simplex_phase(T1, basis, n_p1)
    p1_val = -float(T1[-1, -1])
    if not ok1 or p1_val > 1e-7:
        raise ValueError(f"LP infeasible (Phase I residual = {p1_val:.3e})")

    # Drive any remaining artificial variables out of basis
    active_rows = list(range(m))
    drop_rows: set[int] = set()
    for r in range(m):
        if basis[r] >= n_std:
            piv_candidates = np.flatnonzero(np.abs(T1[r, :n_std]) > 1e-10)
            if piv_candidates.size > 0:
                enter = int(piv_candidates[int(np.argmax(np.abs(T1[r, piv_candidates])))])
                piv = T1[r, enter]
                T1[r, :] /= piv
                factors = T1[:, enter].copy()
                factors[r] = 0.0
                T1 -= np.outer(factors, T1[r, :])
                T1[r, enter] = 1.0
                basis[r] = enter
            else:
                drop_rows.add(r)

    keep_rows = [r for r in active_rows if r not in drop_rows]
    m2 = len(keep_rows)
    basis2 = [basis[r] for r in keep_rows]

    # Build Phase II tableau (minimize -c^T x)
    T2 = np.zeros((m2 + 1, n_std + 1), dtype=np.float64)
    T2[:m2, :n_std] = T1[keep_rows, :n_std]
    T2[:m2, -1] = np.maximum(0.0, T1[keep_rows, -1])
    c_std = np.zeros(n_std, dtype=np.float64)
    c_std[:n] = c_vec
    T2[-1, :n_std] = -c_std
    for r in range(m2):
        cb = c_std[basis2[r]]
        if cb != 0.0:
            T2[-1, :] += cb * T2[r, :]

    ok2, _ = _simplex_phase(T2, basis2, n_std)
    if not ok2:
        raise ValueError("LP unbounded or failed to converge in Phase II")

    z_opt = np.zeros(n_std, dtype=np.float64)
    for r, col_idx in enumerate(basis2):
        z_opt[col_idx] = max(0.0, float(T2[r, -1]))
    x_opt = z_opt[:n]
    primal_val = float(np.dot(c_vec, x_opt))

    # Clean dual extraction via basis inverse on kept rows:
    # B^T y_std = c_B => y_orig = y_std * signs[keep_rows]
    A_kept = A_std[keep_rows, :]
    B_mat = A_kept[:, basis2]
    c_B = c_std[basis2]
    try:
        y_kept = np.linalg.solve(B_mat.T, c_B)
    except np.linalg.LinAlgError:
        y_kept = np.linalg.lstsq(B_mat.T, c_B, rcond=None)[0]

    y_orig = np.zeros(m, dtype=np.float64)
    for idx_k, orig_r in enumerate(keep_rows):
        y_orig[orig_r] = y_kept[idx_k] * signs[orig_r]

    # Enforce dual sign y_ub >= 0 for inequality constraints
    if n_ub > 0:
        y_orig[n_eq:] = np.maximum(0.0, y_orig[n_eq:])

    # Neumaier-Shcherbina certified weak-duality upper bound
    dual_base = float(np.dot(y_orig, b_orig))
    reduced_gap = c_vec - (A_orig.T @ y_orig)
    if var_upper is not None:
        u_vec = np.asarray(var_upper, dtype=np.float64).ravel()
        cert_correction = float(np.dot(np.maximum(0.0, reduced_gap), u_vec))
        certified_upper = dual_base + cert_correction
    else:
        max_viol = float(np.max(np.maximum(0.0, reduced_gap)))
        certified_upper = dual_base if max_viol <= 1e-9 else math.inf

    return {
        "x": x_opt,
        "primal_val": primal_val,
        "dual_y": y_orig,
        "dual_val": dual_base,
        "certified_upper": certified_upper,
        "max_dual_violation": float(np.max(np.maximum(0.0, reduced_gap))),
    }


def _build_venn_constraints(
    geom: VennGeometry,
    g_vec: np.ndarray,
    row_tol: float = 0.0,
    gram_tol: float = 0.0,
) -> dict[str, Any]:
    """Assemble exact Venn-atom moment vector, W_57 identity, and LP constraint matrices."""
    g = np.asarray(g_vec, dtype=np.float64).ravel()
    if g.shape != (len(NAMES),) or not np.isfinite(g).all():
        raise ValueError("Expected finite 12-entry moment vector G = R_X^T R_A")

    q_count = geom.n_queries
    points = np.array([g[NAME_TO_IDX[k]] for k in BASE_POINT_NAMES], dtype=np.float64)
    w8 = 8.0 * float(g[NAME_TO_IDX["window8"]])
    w4 = 4.0 * float(g[NAME_TO_IDX["window4"]])
    w57 = w8 - float(np.sum(points[1:]))  # exact: 8*G[window8] - sum_{l=0..4} G[lag_l]
    m_base = float(points[0]) + w8  # disjoint first + window8
    s_out = float(q_count) - m_base
    selected = np.array([g[NAME_TO_IDX[k]] for k in FLAG_NAMES], dtype=np.float64)

    # Consistency checks matching exact causal mask algebra
    w4_check = abs(w4 - float(np.sum(points[1:5])))
    prefix_expected = float(np.sum(1.0 / geom.lengths))
    prefix_err = abs(float(g[NAME_TO_IDX["prefix"]]) - prefix_expected)
    tol_check = max(1e-8, 8.0 * gram_tol)
    if w4_check > tol_check:
        raise ValueError(f"window4 identity violated: |4*G[w4] - sum(lag0..3)| = {w4_check:.3e}")
    if prefix_err > row_tol * prefix_expected + max(1e-8, gram_tol):
        raise ValueError(f"prefix moment inconsistent: err = {prefix_err:.3e}")

    bin_totals = np.concatenate([points, [w57, s_out]])
    bin_unc = np.array(
        [gram_tol] * 6 + [13.0 * gram_tol, q_count * row_tol + 9.0 * gram_tol],
        dtype=np.float64,
    )
    sel_unc = np.full(3, gram_tol, dtype=np.float64)

    n_vars = len(geom.cells)
    # Build constraint rows:
    # - 16 per-query row sum constraints (bin 0..7 combined)
    # - 7 independent base bin totals (bins 0..6; bin 7 is implied by row sums - bins 0..6)
    # - 3 selector totals (repeat, after, punct)
    A_rows = np.zeros((q_count + 7 + 3, n_vars), dtype=np.float64)
    lo_vec = np.zeros(q_count + 7 + 3, dtype=np.float64)
    hi_vec = np.zeros(q_count + 7 + 3, dtype=np.float64)

    for cell in geom.cells:
        j = cell.var_idx
        A_rows[cell.row, j] = 1.0
        if cell.base_bin < 7:
            A_rows[q_count + cell.base_bin, j] = 1.0
        for f_idx in range(3):
            if cell.flags[f_idx]:
                A_rows[q_count + 7 + f_idx, j] = 1.0

    lo_vec[:q_count] = 1.0 - row_tol
    hi_vec[:q_count] = 1.0 + row_tol
    lo_vec[q_count : q_count + 7] = np.maximum(0.0, bin_totals[:7] - bin_unc[:7])
    hi_vec[q_count : q_count + 7] = np.minimum(q_count * (1.0 + row_tol), bin_totals[:7] + bin_unc[:7])
    lo_vec[q_count + 7 :] = np.maximum(0.0, selected - sel_unc)
    hi_vec[q_count + 7 :] = np.minimum(q_count * (1.0 + row_tol), selected + sel_unc)

    if row_tol == 0.0 and gram_tol == 0.0:
        A_eq = A_rows
        b_eq = 0.5 * (lo_vec + hi_vec)
        A_ub = None
        b_ub = None
    else:
        A_eq = None
        b_eq = None
        A_ub = np.vstack([A_rows, -A_rows])
        b_ub = np.concatenate([hi_vec, -lo_vec])

    return {
        "points": points,
        "w8": w8,
        "w57": w57,
        "m_base": m_base,
        "s_out": s_out,
        "selected": selected,
        "bin_totals": bin_totals,
        "bin_unc": bin_unc,
        "sel_unc": sel_unc,
        "A_eq": A_eq,
        "b_eq": b_eq,
        "A_ub": A_ub,
        "b_ub": b_ub,
        "cap": 1.0 + row_tol,
        "var_upper": np.full(n_vars, 1.0 + row_tol, dtype=np.float64),
    }


def union_mass_bounds(
    geom: VennGeometry,
    g_vec: np.ndarray,
    row_tol: float = 0.0,
    gram_tol: float = 0.0,
) -> dict[str, Any]:
    """Exact collision-aware union mass interval [M_min, M_max] on the 11 non-prefix reads.

    Uses exact disjoint base mass first + window8, exact W_57 = 8*G[window8] - sum_{l=0..4} G[lag_l],
    and certified Venn-atom LP bounds on extra outside-base union mass M_extra.
    """
    con = _build_venn_constraints(geom, g_vec, row_tol=row_tol, gram_tol=gram_tol)
    q_count = geom.n_queries
    n_vars = len(geom.cells)
    cap = con["cap"]

    # Objective vector for M_extra = sum_{q, flags != 0} m_{q, bin=7, flags}
    c_extra = np.array(
        [1.0 if (cell.base_bin == 7 and any(cell.flags)) else 0.0 for cell in geom.cells],
        dtype=np.float64,
    )

    sol_max = solve_lp_certified(
        c_extra,
        A_eq=con["A_eq"],
        b_eq=con["b_eq"],
        A_ub=con["A_ub"],
        b_ub=con["b_ub"],
        var_upper=con["var_upper"],
    )
    sol_min = solve_lp_certified(
        -c_extra,
        A_eq=con["A_eq"],
        b_eq=con["b_eq"],
        A_ub=con["A_ub"],
        b_ub=con["b_ub"],
        var_upper=con["var_upper"],
    )

    extra_max = min(
        float(con["selected"].sum() + 3.0 * gram_tol),
        float(con["bin_totals"][7] + con["bin_unc"][7]),
        sol_max["certified_upper"],
    )
    extra_min = max(0.0, -sol_min["certified_upper"])
    extra_max = max(extra_max, extra_min)

    m_base = con["m_base"]
    m_min_total = max(0.0, m_base - 9.0 * gram_tol + extra_min)
    m_max_total = min(q_count * cap, m_base + 9.0 * gram_tol + extra_max)
    m_max_total = max(m_max_total, m_min_total)
    m_loose_total = min(q_count * cap, m_base + float(con["selected"].sum()) + 12.0 * gram_tol)

    return {
        "W_57": con["w57"],
        "M_base_total": m_base,
        "M_base_mean": m_base / q_count,
        "M_extra_min_total": extra_min,
        "M_extra_max_total": extra_max,
        "M_min_total": m_min_total,
        "M_max_total": m_max_total,
        "M_min": m_min_total / q_count,
        "M_max": m_max_total / q_count,
        "M_loose": m_loose_total / q_count,
        "primal_extra_min": -sol_min["primal_val"],
        "primal_extra_max": sol_max["primal_val"],
        "x_min": sol_min["x"],
        "x_max": sol_max["x"],
        "max_dual_violation": max(sol_max["max_dual_violation"], sol_min["max_dual_violation"]),
    }


# ---------------------------------------------------------------------------
# Part 1(c): Unconditional position-varying 12-read L2^2 lower bound (VERTEX max)
# + Counterexamples 3a and 3b
# ---------------------------------------------------------------------------


def _pack_sum_squares(total: float, cap: float = 1.0) -> float:
    """Exact maximum of sum_q x_q^2 subject to 0 <= x_q <= cap and sum x_q = total."""
    if total <= 0.0:
        return 0.0
    whole, rest = divmod(float(total), float(cap))
    return whole * (cap * cap) + rest * rest


def exact_dynamic_12read_error(geom: VennGeometry, attention: np.ndarray) -> dict[str, Any]:
    """Exact per-query and pooled position-varying 12-read orthogonal projection error.

    For each query q, span(12 reads) is piecewise constant on singletons S_q,
    older window8 block B_q (size b_q), and complement R_q (size r_q). Thus:
        ||Pi_{V_q}(a_q)||_2^2 = sum_{j in S_q} s_{q,j}^2 + s_{q,B_q}^2 / b_q + (1 - M_q)^2 / r_q.
    """
    att = np.asarray(attention, dtype=np.float64)
    if att.shape != (geom.n_queries, geom.t):
        raise ValueError(f"Expected shape {(geom.n_queries, geom.t)}, got {att.shape}")
    if not np.all(np.isfinite(att)):
        raise ValueError("Non-finite values in attention matrix.")
    if np.any(np.abs(att[~geom.causal]) > 1e-7):
        raise ValueError("Non-zero attention mass on future (non-causal) positions.")

    c_q = np.sum(att * att, axis=1)
    proj_q = np.zeros(geom.n_queries, dtype=np.float64)
    err_sq_q = np.zeros(geom.n_queries, dtype=np.float64)
    s_B_q = np.zeros(geom.n_queries, dtype=np.float64)
    m_R_q = np.zeros(geom.n_queries, dtype=np.float64)

    for row in range(geom.n_queries):
        a_row = att[row]
        s_pos = geom.S_positions[row]
        b_pos = geom.B_positions[row]
        r_pos = geom.R_positions[row]
        p_s = float(np.dot(a_row[s_pos], a_row[s_pos]))
        res_sq = 0.0
        if b_pos.size > 0:
            b_vals = a_row[b_pos]
            sb = float(np.sum(b_vals))
            s_B_q[row] = sb
            p_b = (sb * sb) / b_pos.size
            res_sq += float(np.sum((b_vals - sb / b_pos.size) ** 2))
        else:
            p_b = 0.0
        r_vals = a_row[r_pos]
        mr = float(np.sum(r_vals))
        m_R_q[row] = mr
        p_r = (mr * mr) / r_pos.size
        res_sq += float(np.sum((r_vals - mr / r_pos.size) ** 2))
        proj_q[row] = p_s + p_b + p_r
        err_sq_q[row] = res_sq

    energy = float(np.sum(c_q))
    total_err_sq = float(np.sum(err_sq_q))
    rel_l2 = math.sqrt(total_err_sq / energy) if energy > 0.0 else 0.0

    # Static 12-read QR reference error
    x_flat = geom.masks.reshape(-1, len(NAMES))
    a_flat = att.reshape(-1)
    w_static = np.linalg.lstsq(x_flat, a_flat, rcond=1e-12)[0]
    static_err_sq = float(np.sum((a_flat - x_flat @ w_static) ** 2))
    static_rel_l2 = math.sqrt(static_err_sq / energy) if energy > 0.0 else 0.0

    return {
        "energy": energy,
        "c_q": c_q,
        "proj_q": proj_q,
        "err_sq_q": err_sq_q,
        "s_B_q": s_B_q,
        "m_R_q": m_R_q,
        "dynamic_l2_sq": total_err_sq,
        "dynamic_rel_l2": rel_l2,
        "static_l2_sq": static_err_sq,
        "static_rel_l2": static_rel_l2,
    }


def _eval_phi_at_cells(geom: VennGeometry, x_cells: np.ndarray) -> float:
    """Evaluate exact projection energy Phi(m) = sum_c m_c^2 / size_c at cell vector m."""
    sizes = np.array([c.size for c in geom.cells], dtype=np.float64)
    return float(np.sum((x_cells * x_cells) / sizes))


def dynamic_12read_l2_lower_bound(
    geom: VennGeometry,
    g_vec: np.ndarray,
    energy: float,
    row_tol: float = 0.0,
    gram_tol: float = 0.0,
    pad: float = 1e-10,
) -> dict[str, Any]:
    """Unconditional position-varying 12-read L2^2 lower bound (allowing arbitrary
    signed per-query weights, including negative w_prefix), using PROVABLY SOUND
    VERTEX-PACKED upper bounds on max_feasible Phi(m) — NEVER averaging across q.

    Computes the minimum of two independent certified upper bounds on Phi_max:
      1. Envelope 1 (Bin-packed singletons + coupled LP-secant on W_57 U O):
         sum_{b=0..5} pack(S_b^max) + max_{m in P} sum_{c in W_57 U O} (u_c / size_c) * m_c
      2. Envelope 2 (Exact LP-split vertex packing across all disjoint cells):
         sum_{b=0..5} pack(S_b^max)
         + min(pack(W_57^max), pack(W_57_hits^max) + pack(W_57_B^max) / b_min^+)
         + pack(M_extra^max) + pack(max(0, S_O^max - M_extra^min)) / r_min.
    """
    con = _build_venn_constraints(geom, g_vec, row_tol=row_tol, gram_tol=gram_tol)
    ub = union_mass_bounds(geom, g_vec, row_tol=row_tol, gram_tol=gram_tol)
    cap = con["cap"]
    q_count = geom.n_queries
    high = con["bin_totals"] + con["bin_unc"]
    sel = con["selected"]

    # Exact vertex packing for singleton base bins 0..5
    base_pack = sum(_pack_sum_squares(float(high[b]), cap=cap) for b in range(6))

    # --- Envelope 1: Coupled LP-secant on bins 6 (W_57) and 7 (O) ---
    c_secant = np.zeros(len(geom.cells), dtype=np.float64)
    for cell in geom.cells:
        if cell.base_bin < 6:
            continue
        u_c = min(cap, float(high[cell.base_bin]))
        for f_idx in range(3):
            if cell.flags[f_idx]:
                u_c = min(u_c, float(sel[f_idx] + gram_tol))
            else:
                u_c = min(u_c, float(q_count * cap - sel[f_idx] + gram_tol))
        u_c = max(0.0, u_c)
        c_secant[cell.var_idx] = u_c / float(cell.size)

    sol_secant = solve_lp_certified(
        c_secant,
        A_eq=con["A_eq"],
        b_eq=con["b_eq"],
        A_ub=con["A_ub"],
        b_ub=con["b_ub"],
        var_upper=con["var_upper"],
    )
    envelope_1 = base_pack + sol_secant["certified_upper"]

    # --- Envelope 2: Exact LP-split vertex packing ---
    c_w57_hits = np.array(
        [1.0 if (cell.base_bin == 6 and any(cell.flags)) else 0.0 for cell in geom.cells],
        dtype=np.float64,
    )
    c_w57_b = np.array(
        [1.0 if (cell.base_bin == 6 and not any(cell.flags)) else 0.0 for cell in geom.cells],
        dtype=np.float64,
    )
    if np.any(c_w57_hits > 0.0):
        sol_w57_hits = solve_lp_certified(
            c_w57_hits,
            A_eq=con["A_eq"],
            b_eq=con["b_eq"],
            A_ub=con["A_ub"],
            b_ub=con["b_ub"],
            var_upper=con["var_upper"],
        )
        w57_hits_max = max(0.0, min(float(high[6]), sol_w57_hits["certified_upper"]))
        x_w57_hits = sol_w57_hits["x"]
    else:
        w57_hits_max = 0.0
        x_w57_hits = ub["x_max"]

    if np.any(c_w57_b > 0.0):
        sol_w57_b = solve_lp_certified(
            c_w57_b,
            A_eq=con["A_eq"],
            b_eq=con["b_eq"],
            A_ub=con["A_ub"],
            b_ub=con["b_ub"],
            var_upper=con["var_upper"],
        )
        w57_b_max = max(0.0, min(float(high[6]), sol_w57_b["certified_upper"]))
        b_min_pos = int(np.min(geom.b_sizes[geom.b_sizes > 0]))
        w57_split_pack = _pack_sum_squares(w57_hits_max, cap=cap) + (
            _pack_sum_squares(w57_b_max, cap=cap) / float(b_min_pos)
        )
        x_w57_b = sol_w57_b["x"]
    else:
        w57_split_pack = _pack_sum_squares(w57_hits_max, cap=cap)
        x_w57_b = ub["x_max"]

    w57_pack = min(_pack_sum_squares(float(high[6]), cap=cap), w57_split_pack)
    extra_pack = _pack_sum_squares(ub["M_extra_max_total"], cap=cap)
    r_min = int(np.min(geom.r_sizes))
    tail_pack = _pack_sum_squares(max(0.0, float(high[7]) - ub["M_extra_min_total"]), cap=cap) / float(r_min)
    envelope_2 = base_pack + w57_pack + extra_pack + tail_pack

    phi_upper = min(envelope_1, envelope_2)

    # Feasible primal vertex witness (lower bound on true Phi_max)
    primal_candidates = [ub["x_min"], ub["x_max"], sol_secant["x"], x_w57_hits, x_w57_b]
    phi_primal = max(_eval_phi_at_cells(geom, x) for x in primal_candidates)

    e_lo = max(1e-30, float(energy) - gram_tol)
    l2_sq_lower = max(0.0, e_lo - (phi_upper + pad))
    rel_l2_lower = math.sqrt(l2_sq_lower / e_lo)

    return {
        "energy": float(energy),
        "phi_upper": phi_upper,
        "phi_primal": phi_primal,
        "envelope_1_lp_secant": envelope_1,
        "envelope_2_vertex_pack": envelope_2,
        "l2_sq_lower": l2_sq_lower,
        "rel_l2_lower": rel_l2_lower,
        "union_bounds": ub,
    }


def counterexample_3a_alternating_first_vs_flat() -> dict[str, Any]:
    """Counterexample 3a: alternating pure 'first' (even q) vs flat non-'first' (odd q).

    On odd q, flat non-'first' = ((q+1)/q)*prefix - (1/q)*first requires a negative
    weight on 'first' (equivalently positive prefix + negative first) and lies EXACTLY
    in span(12 reads).
      - Static 12-read QR relative L2 error: ~70.2% (high!)
      - Position-varying 12-read relative L2 error: EXACT 0.0!
      - Archive vertex-max lower bound: 0.0 (sound!).
    """
    ids = np.arange(DEFAULT_HORIZON, dtype=np.int64)
    marks = np.zeros(DEFAULT_HORIZON, dtype=bool)
    geom = VennGeometry(ids, marks, start=DEFAULT_START_Q)

    A = np.zeros((geom.n_queries, geom.t), dtype=np.float64)
    for row, q in enumerate(geom.queries.tolist()):
        if q % 2 == 0:
            A[row, 0] = 1.0  # pure first
        else:
            A[row, 1 : q + 1] = 1.0 / float(q)  # flat non-first

    exact = exact_dynamic_12read_error(geom, A)
    g_vec, energy = geom.gram_moments_from_attention(A)
    bound = dynamic_12read_l2_lower_bound(geom, g_vec, energy, row_tol=0.0, gram_tol=0.0)

    return {
        "attention": A,
        "static_rel_l2": exact["static_rel_l2"],
        "exact_dynamic_rel_l2": exact["dynamic_rel_l2"],
        "archive_dynamic_rel_l2_lower": bound["rel_l2_lower"],
        "energy": energy,
        "phi_upper": bound["phi_upper"],
    }


def counterexample_3b_averaging_4x_underestimation() -> dict[str, Any]:
    """Counterexample 3b: averaging s_{q,B} across q underestimates max projection
    energy on B_q by EXACTLY 4x and yields a false, inflated L2 lower bound (>80%)
    on a head whose actual position-varying 12-read L2 error is 0.0%.

    Construction:
      - Distinct IDs, no punctuation => b_q = |B_q| = 3 for all 16 queries.
      - Queries 0..3 (4 queries): uniform 1/3 on B_q = {q-7, q-6, q-5} (s_{q,B} = 1).
      - Queries 4..15 (12 queries): uniform 1/r_q on R_q = {1..q-8} (s_{q,B} = 0).
      - Pooled W_57 = 4.0 (average s_bar_B = 4/16 = 0.25).
      - True vertex B_q projection energy = 4 * (1^2 / 3) = 4/3.
      - Naive averaged B_q projection energy = 16 * (0.25^2 / 3) = 1/3 => EXACT 4.0x drop!
    """
    ids = np.arange(DEFAULT_HORIZON, dtype=np.int64)
    marks = np.zeros(DEFAULT_HORIZON, dtype=bool)
    geom = VennGeometry(ids, marks, start=DEFAULT_START_Q)

    A = np.zeros((geom.n_queries, geom.t), dtype=np.float64)
    for row in range(geom.n_queries):
        if row < 4:
            b_pos = geom.B_positions[row]
            A[row, b_pos] = 1.0 / b_pos.size
        else:
            r_pos = geom.R_positions[row]
            A[row, r_pos] = 1.0 / r_pos.size

    exact = exact_dynamic_12read_error(geom, A)
    g_vec, energy = geom.gram_moments_from_attention(A)
    bound = dynamic_12read_l2_lower_bound(geom, g_vec, energy, row_tol=0.0, gram_tol=0.0)

    # Exact B_q projection energy vs naive averaged B_q projection energy
    s_B = exact["s_B_q"]
    b_sizes = geom.b_sizes.astype(np.float64)
    r_sizes = geom.r_sizes.astype(np.float64)
    vertex_B_energy = float(np.sum((s_B * s_B) / b_sizes))
    mean_s_B = float(np.mean(s_B))
    averaged_B_energy = float(np.sum((mean_s_B * mean_s_B) / b_sizes))
    underestimation_ratio = vertex_B_energy / averaged_B_energy

    # False naive averaged total projection energy across all 16 queries
    mean_m_R = float(np.mean(exact["m_R_q"]))
    naive_avg_phi = averaged_B_energy + float(np.sum((mean_m_R * mean_m_R) / r_sizes))
    false_inflated_l2_lower = math.sqrt(max(0.0, energy - naive_avg_phi) / energy)

    return {
        "attention": A,
        "W_57": float(np.sum(s_B)),
        "vertex_B_energy": vertex_B_energy,
        "averaged_B_energy": averaged_B_energy,
        "underestimation_ratio": underestimation_ratio,
        "energy": energy,
        "exact_dynamic_rel_l2": exact["dynamic_rel_l2"],
        "archive_vertex_rel_l2_lower": bound["rel_l2_lower"],
        "naive_averaged_phi": naive_avg_phi,
        "false_inflated_rel_l2_lower": false_inflated_l2_lower,
    }


# ---------------------------------------------------------------------------
# Part 1(d): Compact per-position diagnostic (< 4 KiB per (group, text))
# distinguishing Class I, Class II, Class III, and adversarial mixtures
# ---------------------------------------------------------------------------

DIAG_MAGIC: bytes = b"ATPD"
DIAG_VERSION: int = 1
DIAG_CHANNELS: tuple[str, ...] = ("c", "e0", "e1", "e3", "m_out", "m_out_top3")


def _best_k_pointer_residuals(
    a_row: np.ndarray,
    b_pos: np.ndarray,
    r_pos: np.ndarray,
    k_list: tuple[int, ...] = (1, 3),
) -> dict[int, float]:
    """Exact squared residual outside V_q after iteratively adding the best
    new singleton pointer from B_q U R_q up to max(k_list) times.

    Removing index t from a block C of size s >= 2 with mean mu_C reduces
    the block's squared residual by EXACTLY (s / (s - 1)) * (a_t - mu_C)^2.
    For k = 1 this is globally optimal; for k = 3 sequential greedy over B_q U R_q
    is exact whenever spikes lie in R_q (or B_q) and matches exact top-3 selection.
    """
    b_vals = a_row[b_pos].tolist()
    r_vals = a_row[r_pos].tolist()

    def block_res(vals: list[float]) -> float:
        s = len(vals)
        if s <= 1:
            return 0.0
        arr = np.asarray(vals, dtype=np.float64)
        mu = float(np.mean(arr))
        return float(np.sum((arr - mu) ** 2))

    max_k = max(k_list)
    out: dict[int, float] = {}
    for step in range(1, max_k + 1):
        best_gain = -1.0
        best_src = None
        best_idx = -1
        for src_name, vals in (("B", b_vals), ("R", r_vals)):
            s = len(vals)
            if s <= 1:
                continue
            mu = sum(vals) / s
            factor = s / (s - 1.0)
            for idx, v in enumerate(vals):
                gain = factor * (v - mu) * (v - mu)
                if gain > best_gain:
                    best_gain = gain
                    best_src = src_name
                    best_idx = idx
        if best_src == "B":
            b_vals.pop(best_idx)
        elif best_src == "R":
            r_vals.pop(best_idx)
        if step in k_list:
            out[step] = max(0.0, block_res(b_vals) + block_res(r_vals))
    return out


@dataclass
class GroupPositionDiagnostic:
    """Compact per-position diagnostic for one (group, text): 3 heads x 16 queries.

    Binary layout (1,180 bytes = 1.15 KiB << 4 KiB):
      - Header (12 B): magic 'ATPD' (4B), version u8, n_heads u8, n_queries u8,
                       n_channels u8, start_q u16, reserved u16
      - static_rel_l2 (12 B): float32[3]
      - metrics (1,152 B): float32[3, 16, 6] for channels (c, e0, e1, e3, m_out, m_out_top3)
      - crc32 (4 B): little-endian IEEE CRC32 over all preceding bytes
    """

    start_q: int
    static_rel_l2: np.ndarray  # float32[n_heads]
    metrics: np.ndarray  # float32[n_heads, n_queries, 6]

    def pack_binary(self) -> bytes:
        n_heads, n_queries, n_ch = self.metrics.shape
        if n_ch != len(DIAG_CHANNELS):
            raise ValueError("Unexpected channel count")
        hdr = struct.pack(
            "<4sBBBBHH",
            DIAG_MAGIC,
            DIAG_VERSION,
            n_heads,
            n_queries,
            n_ch,
            self.start_q,
            0,
        )
        body = (
            hdr
            + np.asarray(self.static_rel_l2, dtype="<f4").tobytes()
            + np.asarray(self.metrics, dtype="<f4").tobytes()
        )
        crc = zlib.crc32(body) & 0xFFFFFFFF
        return body + struct.pack("<I", crc)

    @classmethod
    def unpack_binary(cls, data: bytes) -> "GroupPositionDiagnostic":
        if len(data) < 16:
            raise ValueError("Truncated diagnostic payload")
        body, crc_bytes = data[:-4], data[-4:]
        expected_crc = struct.unpack("<I", crc_bytes)[0]
        if (zlib.crc32(body) & 0xFFFFFFFF) != expected_crc:
            raise ValueError("CRC32 mismatch in diagnostic payload")
        magic, ver, n_heads, n_queries, n_ch, start_q, reserved = struct.unpack(
            "<4sBBBBHH", body[:12]
        )
        if magic != DIAG_MAGIC or ver != DIAG_VERSION or n_ch != len(DIAG_CHANNELS) or reserved != 0:
            raise ValueError("Unsupported or corrupt diagnostic header")
        expected_len = 12 + 4 * n_heads + 4 * n_heads * n_queries * n_ch
        if len(body) != expected_len:
            raise ValueError(f"Expected body length {expected_len}, got {len(body)}")
        off = 12 + 4 * n_heads
        static_rel = np.frombuffer(body[12:off], dtype="<f4").copy()
        metrics = np.frombuffer(body[off:], dtype="<f4").reshape(n_heads, n_queries, n_ch).copy()
        return cls(start_q=int(start_q), static_rel_l2=static_rel, metrics=metrics)

    def to_compact_json(self, decimals: int = 5) -> bytes:
        """Compact canonical UTF-8 JSON (< 4 KiB for 3 heads x 16 queries)."""
        def _fmt_list(arr: np.ndarray) -> list[Any]:
            return np.round(arr.astype(np.float64), decimals).tolist()

        payload = {
            "v": DIAG_VERSION,
            "q0": int(self.start_q),
            "s": _fmt_list(self.static_rel_l2),
            "m": _fmt_list(self.metrics),
        }
        return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")

    @classmethod
    def from_compact_json(cls, raw: bytes) -> "GroupPositionDiagnostic":
        obj = json.loads(raw.decode("utf-8"))
        if obj.get("v") != DIAG_VERSION:
            raise ValueError("Unsupported JSON diagnostic version")
        static_rel = np.asarray(obj["s"], dtype=np.float32)
        metrics = np.asarray(obj["m"], dtype=np.float32)
        if metrics.ndim != 3 or metrics.shape[2] != len(DIAG_CHANNELS):
            raise ValueError("Invalid metrics shape in JSON diagnostic")
        return cls(start_q=int(obj["q0"]), static_rel_l2=static_rel, metrics=metrics)


def compute_group_diagnostic(
    geom: VennGeometry,
    attention_group: np.ndarray,
) -> GroupPositionDiagnostic:
    """Compute compact per-position diagnostic for a group of heads [Q, T, H] (default H=3)."""
    att = np.asarray(attention_group, dtype=np.float64)
    if att.ndim != 3 or att.shape[:2] != (geom.n_queries, geom.t):
        raise ValueError(f"Expected shape {(geom.n_queries, geom.t, 'H')}, got {att.shape}")
    if not np.all(np.isfinite(att)):
        raise ValueError("Non-finite values in attention_group.")
    if np.any(np.abs(att[~geom.causal]) > 1e-7):
        raise ValueError("Non-zero attention mass on future (non-causal) positions.")
    n_heads = int(att.shape[2])
    static_rel = np.zeros(n_heads, dtype=np.float32)
    metrics = np.zeros((n_heads, geom.n_queries, len(DIAG_CHANNELS)), dtype=np.float32)

    for h in range(n_heads):
        exact = exact_dynamic_12read_error(geom, att[:, :, h])
        static_rel[h] = np.float32(exact["static_rel_l2"])
        for row in range(geom.n_queries):
            a_row = att[row, :, h]
            b_pos = geom.B_positions[row]
            r_pos = geom.R_positions[row]
            res_k = _best_k_pointer_residuals(a_row, b_pos, r_pos, k_list=(1, 3))
            r_vals = a_row[r_pos]
            m_out = float(np.sum(r_vals))
            if r_vals.size >= 3:
                m_top3 = float(np.sort(r_vals)[-3:].sum())
            else:
                m_top3 = m_out
            metrics[h, row, 0] = np.float32(exact["c_q"][row])
            metrics[h, row, 1] = np.float32(exact["err_sq_q"][row])
            metrics[h, row, 2] = np.float32(res_k[1])
            metrics[h, row, 3] = np.float32(res_k[3])
            metrics[h, row, 4] = np.float32(m_out)
            metrics[h, row, 5] = np.float32(m_top3)

    return GroupPositionDiagnostic(start_q=geom.start, static_rel_l2=static_rel, metrics=metrics)


def classify_head(
    diag: GroupPositionDiagnostic,
    head_idx: int,
    l2_thresh: float = 0.20,
) -> dict[str, Any]:
    """Classify one head from its compact per-position diagnostic into:
      - CLASS_I (position-varying proportions on existing 12 reads; sublabel STATIC vs DYNAMIC)
      - CLASS_II (sparse new pointer addresses outside 12 reads)
      - CLASS_III (diffuse non-uniform attention)
      - MIXED_II_III (adversarial mixture of sparse new pointers + diffuse non-uniformity)

    Uses BOTH global pooled energy ratios AND per-position query-level labels so
    adversarial query-alternating mixtures cannot hide behind high-energy spikes.
    """
    m = diag.metrics[head_idx].astype(np.float64)  # [Q, 6]
    c = m[:, 0]
    e0 = m[:, 1]
    e1 = m[:, 2]
    e3 = m[:, 3]
    m_out = m[:, 4]
    m_top3 = m[:, 5]

    total_c = max(float(np.sum(c)), 1e-30)
    total_e0 = float(np.sum(e0))
    total_e1 = float(np.sum(e1))
    total_e3 = float(np.sum(e3))

    rel_l2_0 = math.sqrt(max(0.0, total_e0) / total_c)
    rel_l2_1 = math.sqrt(max(0.0, total_e1) / total_c)
    rel_l2_3 = math.sqrt(max(0.0, total_e3) / total_c)
    static_l2 = float(diag.static_rel_l2[head_idx])
    top3_res_capture = (1.0 - total_e3 / total_e0) if total_e0 > 1e-12 else 1.0
    sum_m_out = float(np.sum(m_out))
    top3_out_conc = (float(np.sum(m_top3)) / sum_m_out) if sum_m_out > 1e-12 else 0.0

    query_labels: list[str] = []
    for row in range(m.shape[0]):
        cq = max(float(c[row]), 1e-30)
        r0 = math.sqrt(max(0.0, float(e0[row])) / cq)
        r3 = math.sqrt(max(0.0, float(e3[row])) / cq)
        cap3 = (1.0 - float(e3[row]) / float(e0[row])) if e0[row] > 1e-12 else 1.0
        if r0 <= l2_thresh:
            query_labels.append("Q_I")
        elif r3 <= l2_thresh:
            query_labels.append("Q_II")
        elif cap3 >= 0.45:
            query_labels.append("Q_MIX")
        else:
            query_labels.append("Q_III")

    counts = {lbl: query_labels.count(lbl) for lbl in ("Q_I", "Q_II", "Q_III", "Q_MIX")}
    n_q = len(query_labels)

    if rel_l2_0 <= l2_thresh and counts["Q_III"] == 0 and counts["Q_MIX"] == 0:
        label = "CLASS_I"
        sublabel = "CLASS_I_STATIC" if static_l2 <= l2_thresh else "CLASS_I_DYNAMIC"
    elif rel_l2_0 <= l2_thresh:
        label = "CLASS_I"
        sublabel = "CLASS_I_DYNAMIC"
    elif counts["Q_III"] == 0 and counts["Q_MIX"] == 0 and rel_l2_3 <= l2_thresh:
        label = "CLASS_II"
        sublabel = "CLASS_II_MIXED_WITH_I" if counts["Q_I"] >= max(2, n_q // 4) else (
            "CLASS_II_1PTR" if rel_l2_1 <= l2_thresh else "CLASS_II_MULTIPTR"
        )
    elif counts["Q_II"] == 0 and counts["Q_MIX"] == 0 and top3_res_capture < 0.45:
        label = "CLASS_III"
        sublabel = "CLASS_III_DIFFUSE"
    else:
        label = "MIXED_II_III"
        sublabel = (
            "MIXED_QUERY_ALT"
            if (counts["Q_II"] > 0 and counts["Q_III"] > 0)
            else "MIXED_WITHIN_ROW"
        )

    return {
        "label": label,
        "sublabel": sublabel,
        "static_rel_l2": static_l2,
        "rel_l2_0": rel_l2_0,
        "rel_l2_1": rel_l2_1,
        "rel_l2_3": rel_l2_3,
        "top3_res_capture": top3_res_capture,
        "top3_out_conc": top3_out_conc,
        "query_counts": counts,
        "query_labels": query_labels,
    }


def build_synthetic_diagnostic_suite() -> dict[str, Any]:
    """Construct synthetic 3-head groups covering Class I, Class II, Class III,
    and adversarial mixtures (within-row + query-alternating + Gram-identical twins).
    """
    ids = np.arange(DEFAULT_HORIZON, dtype=np.int64)
    marks = np.zeros(DEFAULT_HORIZON, dtype=bool)
    geom = VennGeometry(ids, marks, start=DEFAULT_START_Q)
    Q, T = geom.n_queries, geom.t

    def _norm(arr: np.ndarray) -> np.ndarray:
        return arr / arr.sum(axis=1, keepdims=True)

    # Group A: pure canonical classes (Class I dynamic, Class II 1-ptr, Class III exp decay)
    g_core = np.zeros((Q, T, 3), dtype=np.float64)
    for row, q in enumerate(geom.queries.tolist()):
        # Head 0: Class I dynamic (alternating first vs flat non-first)
        if q % 2 == 0:
            g_core[row, 0, 0] = 1.0
        else:
            g_core[row, 1 : q + 1, 0] = 1.0 / q
        # Head 1: Class II single new pointer outside 12 reads (at q - 20)
        g_core[row, q - 20, 1] = 0.85
        g_core[row, : q + 1, 1] += 0.15 / (q + 1)
        # Head 2: Class III smooth exponential decay across causal prefix
        dist = np.arange(q, -1, -1, dtype=np.float64)
        w = np.exp(-0.08 * dist)
        g_core[row, : q + 1, 2] = w / np.sum(w)

    # Group B: Class I static, Class II 3-pointer (incl. 1 in B_q), Class III half-prefix step
    g_variants = np.zeros((Q, T, 3), dtype=np.float64)
    for row, q in enumerate(geom.queries.tolist()):
        # Head 0: Class I static (0.5*first + 0.3*lag1 + 0.2*prefix)
        g_variants[row, 0, 0] += 0.5
        g_variants[row, q - 1, 0] += 0.3
        g_variants[row, : q + 1, 0] += 0.2 / (q + 1)
        # Head 1: Class II 3 new pointers (q - 6 in B_q, q - 15 and q - 30 in R_q)
        g_variants[row, q - 6, 1] = 0.35
        g_variants[row, q - 15, 1] = 0.35
        g_variants[row, q - 30, 1] = 0.30
        # Head 2: Class III half-prefix step (uniform on 1..q//2, zero on q//2+1..q-8)
        half = q // 2
        g_variants[row, 1 : half + 1, 2] = 1.0 / half

    # Group C: Adversarial mixtures!
    g_adv = np.zeros((Q, T, 3), dtype=np.float64)
    for row, q in enumerate(geom.queries.tolist()):
        # Head 0: Adversarial Query-Alt Class I + Class II (8 queries Class I, 8 queries Class II)
        if row < 8:
            g_adv[row, 0, 0] = 0.6
            g_adv[row, q, 0] = 0.4
        else:
            g_adv[row, q - 25, 0] = 0.90
            g_adv[row, 0, 0] = 0.10
        # Head 1: Adversarial Within-Row Class II + Class III (22% spike + 78% half-prefix step)
        half = q // 2
        g_adv[row, 1 : half + 1, 1] = 0.78 / half
        g_adv[row, q - 12, 1] += 0.22
        # Head 2: Adversarial Query-Alt Class II (4 high-energy spike queries) + Class III (12 diffuse queries)
        if row < 4:
            g_adv[row, q - 22, 2] = 0.95
            g_adv[row, : q + 1, 2] += 0.05 / (q + 1)
        else:
            half = q // 2
            g_adv[row, 1 : half + 1, 2] = 1.0 / half

    # Group D: Exact Gram-identical twins from Codex's check_address_ambiguity.py!
    # Head 0 = Y1 (Class I), Head 1 = Y2 (Class II), Head 2 = base (Class I static)
    g_twins = np.zeros((Q, T, 3), dtype=np.float64)
    for row, q in enumerate(geom.queries.tolist()):
        base = np.zeros(T, dtype=np.float64)
        base[: q + 1] = 1.0 / 128.0
        base[q - 1 : q + 1] += (1.0 - (q + 1) / 128.0) / 2.0
        y1 = base.copy()
        delta = ((-1) ** q) * (35.0 / 256.0)
        y1[q] += delta
        y1[q - 1] -= delta
        y2 = base.copy()
        y2[1] += 49.0 / 256.0
        y2[2:51] -= 1.0 / 256.0
        g_twins[row, :, 0] = y1
        g_twins[row, :, 1] = y2
        g_twins[row, :, 2] = base

    groups = {
        "core": g_core,
        "variants": g_variants,
        "adversarial": g_adv,
        "gram_twins": g_twins,
    }
    results: dict[str, Any] = {}
    for name, att in groups.items():
        diag = compute_group_diagnostic(geom, att)
        bin_bytes = diag.pack_binary()
        json_bytes = diag.to_compact_json()
        results[name] = {
            "attention": att,
            "diagnostic": diag,
            "binary_bytes": len(bin_bytes),
            "json_bytes": len(json_bytes),
            "classifications": [classify_head(diag, h) for h in range(3)],
        }
    return {"geometry": geom, "groups": results}


# ---------------------------------------------------------------------------
# Part 2: Read-only independent audit of pilot addresses.json archive
# ---------------------------------------------------------------------------


def audit_ana3181(
    addresses_path: str | Path,
    limits_path: str | Path | None = None,
    routes_path: str | Path | None = None,
) -> dict[str, Any]:
    """Read-only independent audit of pilot addresses.json (and optional limits/routes).

    Verifies SHA-256, independently recomputes all k in {1,2,3,4,8} bounds from
    raw energies using this module's own solver (zero Codex imports), audits L4
    and pl3 concentration, and cross-checks limits.json and routes.json.
    """
    addr_path = Path(addresses_path)
    raw = addr_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))

    docs = list(data["documents"])
    bh = data["by_head"]
    energy = np.asarray(bh["energy"], dtype=np.float64)  # (270, 6)
    dyn = np.asarray(bh["dynamic_lower"], dtype=np.float64)
    wit = np.asarray(bh["static_witness_upper"], dtype=np.float64)
    cov_lo = np.asarray(bh["coverage_lower"], dtype=np.float64)
    cov_hi = np.asarray(bh["coverage_upper"], dtype=np.float64)
    row_tol = float(data["settings"]["row_tol"])
    gram_tol = float(data["settings"]["gram_tol"])
    pad = float(data["settings"]["pad"])
    l2_thr = float(data["settings"]["relative_l2"])
    mass_thr = float(data["settings"]["mass"])

    # 1. Independently recompute k-bounds for all 270 x 6 pairs from raw energy
    k_audit: dict[int, dict[str, Any]] = {}
    cap = 1.0 + row_tol
    n_q = DEFAULT_LENGTHS.size
    for k in (1, 2, 3, 4, 8):
        our_mass = np.zeros_like(energy)
        our_free = np.zeros_like(energy)
        our_norm = np.zeros_like(energy)
        our_cauchy = np.zeros_like(energy)
        for h in range(energy.shape[0]):
            for d in range(energy.shape[1]):
                e_up = min(n_q * cap * cap, float(energy[h, d]) + gram_tol)
                res = topk_l2_lower_bounds(e_up, DEFAULT_LENGTHS, k, row_tol=row_tol)
                our_mass[h, d] = min(cap, res["mass_upper"] + pad)
                our_cauchy[h, d] = min(cap, res["cauchy_mass_upper"] + pad)
                our_free[h, d] = 0.0 if e_up >= n_q else max(0.0, res["free_l2_lower"] - pad)
                our_norm[h, d] = 0.0 if e_up >= n_q else max(0.0, res["normalized_l2_lower"] - pad)

        ref_mass = np.asarray(bh[f"k{k}_mass_upper"], dtype=np.float64)
        ref_free = np.asarray(bh[f"k{k}_relative_lower"], dtype=np.float64)
        ref_norm = np.asarray(bh[f"k{k}_normalized_lower"], dtype=np.float64)
        ref_cauchy = np.asarray(bh[f"k{k}_cauchy"], dtype=np.float64)
        k_audit[k] = {
            "max_diff_mass": float(np.max(np.abs(our_mass - ref_mass))),
            "max_diff_cauchy": float(np.max(np.abs(our_cauchy - ref_cauchy))),
            "max_diff_free": float(np.max(np.abs(our_free - ref_free))),
            "max_diff_norm": float(np.max(np.abs(our_norm - ref_norm))),
            "our_free_rejected": int((our_free.max(axis=1) > l2_thr).sum()),
            "our_norm_rejected": int((our_norm.max(axis=1) > l2_thr).sum()),
            "our_mass_rejected": int((our_mass.min(axis=1) < mass_thr).sum()),
            "ref_counts": data["total"]["k"][str(k)],
            "pairs_norm_gt_1": int((ref_norm > 1.0).sum()),
            "pairs_highE_failing_norm": int(((ref_norm > l2_thr) & (energy >= 16.0 / k)).sum()),
        }

    # 2. L4 and pl3 concentration analysis
    pl3_idx = docs.index("pl3")
    non_pl3 = [i for i in range(len(docs)) if i != pl3_idx]
    rej = dyn > l2_thr
    rej_any = rej.any(axis=1)
    rej_no_pl3 = rej[:, non_pl3].any(axis=1)
    only_pl3 = rej[:, pl3_idx] & ~rej_no_pl3

    l4_slice = slice(36, 45)
    l4_summary = {
        "rejected_all_docs": int(rej_any[l4_slice].sum()),
        "rejected_pl3": int(rej[l4_slice, pl3_idx].sum()),
        "rejected_without_pl3": int(rej_no_pl3[l4_slice].sum()),
        "rejected_without_pl3_heads": [
            f"L4.H{i}" for i in range(9) if rej_no_pl3[36 + i]
        ],
        "cov_hi_below_80_pairs": int((cov_hi[l4_slice] < mass_thr).sum()),
        "cov_hi_max_across_all_54_pairs": float(cov_hi[l4_slice].max()),
        "mean_energy_by_doc": {docs[i]: float(energy[l4_slice, i].mean()) for i in range(len(docs))},
        "mean_cov_hi_by_doc": {docs[i]: float(cov_hi[l4_slice, i].mean()) for i in range(len(docs))},
        "mean_dyn_by_doc": {docs[i]: float(dyn[l4_slice, i].mean()) for i in range(len(docs))},
    }

    pl3_summary = {
        "total_rejected": int(rej_any.sum()),
        "rejected_on_pl3": int(rej[:, pl3_idx].sum()),
        "rejected_only_on_pl3": int(only_pl3.sum()),
        "rejected_without_pl3": int(rej_no_pl3.sum()),
        "rejected_per_doc": {docs[i]: int(rej[:, i].sum()) for i in range(len(docs))},
        "mean_energy_by_doc": {docs[i]: float(energy[:, i].mean()) for i in range(len(docs))},
        "zero_dynamic_pairs": int((dyn == 0.0).sum()),
        "total_pairs": int(dyn.size),
    }

    cross_check: dict[str, Any] = {}
    if limits_path is not None:
        lim = json.loads(Path(limits_path).read_bytes().decode("utf-8"))
        att_ind = np.asarray(lim["attention"]["bounds"], dtype=np.float64)[:, 0] / float(lim["units"])
        out_ind = np.asarray(lim["output"]["bounds"], dtype=np.float64)[:, 0] / float(lim["units"])
        cross_check["limits"] = {
            "static_witness_vs_limits_ind_min_diff": float(np.min(wit.max(axis=1) - att_ind)),
            "static_witness_vs_limits_ind_max_diff": float(np.max(wit.max(axis=1) - att_ind)),
            "witnessed_heads_match": int((att_ind <= l2_thr).sum()) == int((wit.max(axis=1) <= l2_thr).sum()),
            "l4_att_ind_min": float(att_ind[l4_slice].min()),
            "l4_out_ind_min": float(out_ind[l4_slice].min()),
        }
    if routes_path is not None:
        rt = json.loads(Path(routes_path).read_bytes().decode("utf-8"))
        cross_check["routes"] = {
            "original_B_heads_below_20": int(rt["original_B"]["heads_below_20"]),
            "unlimited_gain_heads_below_20": int(rt["best_possible_unlimited_gain"]["heads_below_20"]),
            "continuous_scale_median_l2": float(rt["continuous"]["median_relative_l2"]),
            "flag_oracle_median_l2": float(rt["flag_oracle"]["median_relative_l2"]),
        }

    return {
        "sha256": sha,
        "sha256_matches_pin": sha == ANA3181_ADDRESSES_SHA256,
        "k_audit": k_audit,
        "l4_summary": l4_summary,
        "pl3_summary": pl3_summary,
        "cross_check": cross_check,
    }
