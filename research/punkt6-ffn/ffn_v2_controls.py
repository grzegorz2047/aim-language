"""Wave-2 controls for unique SwiGLU outlier groups without loosening the >= 80% gate.

Implements three complementary Stage-A -> Stage-B local controls:
  1. `iso_energy_controls` (`n_iso_groups=20` disjoint random k-groups):
     Note on scale invariance: for positive-homogeneous local rule families evaluated by
     `1 - MSE / MSE_mean`, uniform scalar target rescaling `alpha = rms_s / rms_r` cancels
     identically (`local_r2_scale_invariant = True`). In local R^2 this control therefore
     tests uniform random k-group structure; scalar energy matching takes effect only in
     downstream live residual substitution (entering downstream RMSNorm and KL).
  2. `profile_matched_controls` (`n_iso_groups=20` disjoint random k-groups weighted per neuron):
     matches S's sorted per-neuron Stage-A RMS spectrum (effective participation ratio N_eff)
     before summing `sum_i w_i * h[:, r_(i)] * W_down[:, r_(i)]^T`. Unlike scalar rescaling,
     per-neuron energy-profile matching DOES NOT cancel in local R^2 and catches single-neuron
     concentration effects.
  3. `random_trigger_controls` (`n_rand_triggers=20` random unit trigger directions on S):
     tests whether the learned trigger direction u carries genuine signal beyond random directions.

Also enforces separate `pos == 0` vs `pos >= 1` baseline means when positions are supplied,
and a sparse-spike variance recovery guard (`>90%` variance in top `<=5%` rows, `n >= 20`)
evaluated on `pos >= 1` when positions are supplied (or on all rows when positions are omitted).
Note on heuristic scope: without `pos_a`/`pos_b`, a recurring single-position spike satisfies
`1/T <= 5%` for sequence length `T >= 20`; for shorter sequences (`T < 20`), supply `pos_a`/`pos_b`
to separate `pos == 0` explicitly.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Callable, Sequence

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import ffn_aim_proto as proto  # noqa: E402


def _centered_rms(y: np.ndarray) -> tuple[np.ndarray, float]:
    mu = np.mean(y, axis=0)
    yc = y - mu[None, :]
    rms = float(np.sqrt(np.mean(yc * yc)))
    return mu, rms


def _mse_recovery(y_true: np.ndarray, y_pred: np.ndarray, y_base: np.ndarray, eps: float = 1e-12) -> float | None:
    base_mse = float(np.mean((y_true - y_base) ** 2))
    if base_mse <= eps:
        return None
    pred_mse = float(np.mean((y_true - y_pred) ** 2))
    return float(1.0 - pred_mse / base_mse)


def _neuron_energy_profile(h_a: np.ndarray, w_down: np.ndarray, idx: Sequence[int]) -> dict[str, Any]:
    """Per-neuron centered write energy, RMS spectrum (descending), and participation ratio N_eff."""
    energies = np.empty(len(idx), dtype=np.float64)
    for m, j in enumerate(idx):
        yj = np.outer(h_a[:, j], w_down[:, j])
        yc = yj - np.mean(yj, axis=0, keepdims=True)
        energies[m] = float(np.mean(yc * yc))
    order = np.argsort(-energies)
    sorted_idx = [int(idx[i]) for i in order]
    sorted_e = np.maximum(energies[order], 0.0)
    sorted_rms = np.sqrt(sorted_e)
    max_e = float(sorted_e[0]) if sorted_e.size > 0 else 0.0
    if max_e > 0.0 and np.isfinite(max_e):
        norm_e = sorted_e / max_e
        sum_ne = float(np.sum(norm_e))
        sum_ne2 = float(np.sum(norm_e * norm_e))
        n_eff = (sum_ne * sum_ne / sum_ne2) if sum_ne2 > 0.0 else 0.0
        top1_share = float(1.0 / sum_ne) if sum_ne > 0.0 else 0.0
    else:
        n_eff = 0.0
        top1_share = 0.0
    return {
        "sorted_indices": sorted_idx,
        "sorted_energies": sorted_e,
        "sorted_rms": sorted_rms,
        "n_eff": float(n_eff),
        "top1_share": top1_share,
    }


def _validate_group_s(group_s: Sequence[int], H: int) -> list[int]:
    if H < 2:
        raise ValueError(f"Hidden width H must be >= 2, got {H}.")
    s_arr, _ = proto._validate_group_indices(group_s, H)
    if s_arr.size == 0 or s_arr.size >= H:
        raise ValueError(f"group_s size k={int(s_arr.size)} must lie in [1, {H - 1}].")
    return [int(i) for i in s_arr]


def sample_iso_energy_groups(
    H: int,
    group_s: Sequence[int],
    *,
    n_iso_groups: int = 20,
    seed: int = 0,
) -> tuple[list[list[int]], bool]:
    """Sample `n_iso_groups` random k-groups disjoint from `group_s`.

    Returns `(groups, pairwise_disjoint_across_controls)`. When `H - k >= n_iso_groups * k`,
    all controls are strictly pairwise disjoint; otherwise each control is still strictly
    disjoint from `group_s` and unique as a k-subset (flagged explicitly).
    """
    if isinstance(n_iso_groups, bool) or not isinstance(n_iso_groups, int) or n_iso_groups < 1:
        raise ValueError("n_iso_groups must be a positive integer.")
    s_idx = _validate_group_s(group_s, H)
    s_set = set(s_idx)
    k = len(s_idx)
    pool = np.array([j for j in range(H) if j not in s_set], dtype=np.int64)
    if pool.size < k:
        raise ValueError(f"Cannot sample random k={k} groups from pool size {pool.size}.")
    rng = np.random.default_rng(seed)

    if pool.size >= n_iso_groups * k:
        perm = rng.permutation(pool)
        groups = [sorted(int(x) for x in perm[m * k : (m + 1) * k]) for m in range(n_iso_groups)]
        return groups, True

    seen: set[tuple[int, ...]] = set()
    groups = []
    max_attempts = n_iso_groups * 50
    for _ in range(max_attempts):
        if len(groups) >= n_iso_groups:
            break
        cand = tuple(sorted(int(x) for x in rng.choice(pool, size=k, replace=False)))
        if cand in seen:
            continue
        seen.add(cand)
        groups.append(list(cand))
    if len(groups) < n_iso_groups:
        raise ValueError(f"Only {len(groups)} unique random groups available (need {n_iso_groups}).")
    return groups, False


def _build_baseline(
    y_a: np.ndarray,
    n_b: int,
    pos_a: np.ndarray | None,
    pos_b: np.ndarray | None,
    separate_pos0: bool,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Compute Stage-A baseline array for Stage B (splitting pos==0 vs pos>=1 when provided).

    When `separate_pos0=True` and positions are provided, class means are estimated
    exclusively from Stage A and applied separately to each class present in Stage B.
    Never falls back to a pooled Stage-A mean; returns `(None, None)` if Stage B contains
    a position class (`pos==0` or `pos>=1`) absent from Stage A.
    """
    if separate_pos0 and pos_a is not None and pos_b is not None:
        a0 = pos_a == 0
        b0 = pos_b == 0
        has_a0 = bool(np.any(a0))
        has_a_rest = bool(np.any(~a0))
        has_b0 = bool(np.any(b0))
        has_b_rest = bool(np.any(~b0))
        if (has_b0 and not has_a0) or (has_b_rest and not has_a_rest):
            return None, None
        mu0 = np.mean(y_a[a0], axis=0) if has_a0 else None
        mu_rest = np.mean(y_a[~a0], axis=0) if has_a_rest else None
        y_base = np.empty((n_b, y_a.shape[1]), dtype=y_a.dtype)
        if has_b0:
            assert mu0 is not None
            y_base[b0] = mu0
        if has_b_rest:
            assert mu_rest is not None
            y_base[~b0] = mu_rest
        return y_base, (mu_rest if has_b_rest else None)
    mu_pool = np.mean(y_a, axis=0)
    return np.broadcast_to(mu_pool, (n_b, y_a.shape[1])).copy(), None


def _spike_dominance_check(
    y_a: np.ndarray,
    y_b: np.ndarray,
    pred_b: np.ndarray,
    *,
    scope: str = "all_rows",
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Detect sparse mega-spike dominance (>90% variance in top <=5% rows, n >= 20).

    When evaluated on `all_rows` (positions omitted), a once-per-sequence spike lies inside
    the top 5% window when sequence length `T >= 20` (`1/T <= 0.05`); for `T < 20` supply
    `pos_a`/`pos_b` so `pos == 0` is separated explicitly. When evaluated on `pos_ge1`
    (positions supplied), catches sparse spikes occurring at `pos >= 1` (e.g. `pos == 1`
    for `T >= 21`). Always reports `scope`, `status`, and `enforced`.
    """
    n_b = y_b.shape[0]
    if n_b < 20 or y_a.shape[0] < 20:
        return {
            "scope": scope,
            "status": "skipped_insufficient_rows",
            "enforced": False,
            "spike_dominated": False,
            "top5_var_share": 0.0,
            "non_spike_recovery": None,
        }
    mu_a = np.mean(y_a, axis=0)
    row_var_b = np.mean((y_b - mu_a[None, :]) ** 2, axis=1)
    total_var_b = float(np.sum(row_var_b))
    if total_var_b <= eps:
        return {
            "scope": scope,
            "status": "skipped_zero_variance",
            "enforced": False,
            "spike_dominated": False,
            "top5_var_share": 0.0,
            "non_spike_recovery": None,
        }

    k_top = max(1, int(0.05 * n_b))
    order_b = np.argsort(-row_var_b)
    top5_share = float(np.sum(row_var_b[order_b[:k_top]]) / total_var_b)
    if top5_share <= 0.90:
        return {
            "scope": scope,
            "status": "enforced_not_spike_dominated",
            "enforced": True,
            "spike_dominated": False,
            "top5_var_share": top5_share,
            "non_spike_recovery": None,
        }

    # Evaluate recovery on the remaining >=95% non-spike rows against Stage-A non-spike mean
    row_var_a = np.mean((y_a - mu_a[None, :]) ** 2, axis=1)
    k_top_a = max(1, int(0.05 * y_a.shape[0]))
    non_spike_a = np.argsort(row_var_a)[: max(1, y_a.shape[0] - k_top_a)]
    non_spike_b = order_b[k_top:]
    mu_ns_a = np.mean(y_a[non_spike_a], axis=0)
    ns_rec = _mse_recovery(
        y_b[non_spike_b],
        pred_b[non_spike_b],
        np.broadcast_to(mu_ns_a, (non_spike_b.size, y_b.shape[1])),
    )
    return {
        "scope": scope,
        "status": "enforced_triggered",
        "enforced": True,
        "spike_dominated": True,
        "top5_var_share": top5_share,
        "non_spike_recovery": ns_rec,
    }


def evaluate_unique_outlier_controls(
    x_a: np.ndarray,
    h_a: np.ndarray,
    x_b: np.ndarray,
    h_b: np.ndarray,
    w_down: np.ndarray,
    group_s: Sequence[int],
    fit_fn: Callable[[np.ndarray, np.ndarray, np.ndarray | None], dict[str, Any]],
    eval_fn: Callable[[dict[str, Any], np.ndarray], np.ndarray],
    *,
    n_iso_groups: int = 20,
    n_rand_triggers: int = 20,
    min_recovery_vs_mean: float = 0.80,
    trigger_margin: float = 0.05,
    iso_margin: float = 0.05,
    pos_a: np.ndarray | None = None,
    pos_b: np.ndarray | None = None,
    separate_pos0: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Run strict >= 80% falsification with 20 uniform/profile-matched random groups + 20 random triggers.

    `fit_fn(X_stage_a, Y_stage_a, u_fixed_or_None) -> rule_dict`
    `eval_fn(rule_dict, X_stage_b) -> Y_pred_stage_b`
    """
    Xa = np.asarray(x_a, dtype=np.float64)
    Xb = np.asarray(x_b, dtype=np.float64)
    Ha = np.asarray(h_a, dtype=np.float64)
    Hb = np.asarray(h_b, dtype=np.float64)
    Wd = np.asarray(w_down, dtype=np.float64)  # (d, H)
    if Wd.ndim != 2 or Xa.ndim != 2 or Xb.ndim != 2 or Ha.ndim != 2 or Hb.ndim != 2:
        raise ValueError("x_a, x_b, h_a, h_b, and w_down must be 2D arrays.")
    d, H = Wd.shape
    if Xa.shape[1] != d or Xb.shape[1] != d or Ha.shape != (Xa.shape[0], H) or Hb.shape != (Xb.shape[0], H):
        raise ValueError("Incompatible shapes among x_a, x_b, h_a, h_b, and w_down.")
    if not (
        np.all(np.isfinite(Xa))
        and np.all(np.isfinite(Xb))
        and np.all(np.isfinite(Ha))
        and np.all(np.isfinite(Hb))
        and np.all(np.isfinite(Wd))
    ):
        raise ValueError("Non-finite inputs passed to evaluate_unique_outlier_controls.")

    if pos_a is not None:
        pos_a_arr: np.ndarray | None = np.asarray(pos_a, dtype=np.int64).reshape(-1)
        if pos_a_arr.shape != (Xa.shape[0],):
            raise ValueError(f"pos_a shape {pos_a_arr.shape} != ({Xa.shape[0]},).")
    else:
        pos_a_arr = None
    if pos_b is not None:
        pos_b_arr: np.ndarray | None = np.asarray(pos_b, dtype=np.int64).reshape(-1)
        if pos_b_arr.shape != (Xb.shape[0],):
            raise ValueError(f"pos_b shape {pos_b_arr.shape} != ({Xb.shape[0]},).")
    else:
        pos_b_arr = None
    if separate_pos0 and (pos_a_arr is None) != (pos_b_arr is None):
        raise ValueError("pos_a and pos_b must both be provided (or both omitted) when separate_pos0=True.")

    s_idx = _validate_group_s(group_s, H)

    y_s_a = Ha[:, s_idx] @ Wd[:, s_idx].T
    y_s_b = Hb[:, s_idx] @ Wd[:, s_idx].T
    _, rms_s = _centered_rms(y_s_a)
    if rms_s <= 1e-12:
        return {"verdict": "INSUFFICIENT_SIGNAL", "reason": "zero_stage_a_variance_in_S"}

    s_prof = _neuron_energy_profile(Ha, Wd, s_idx)
    y_base_s_b, mu_rest_s = _build_baseline(y_s_a, Xb.shape[0], pos_a_arr, pos_b_arr, separate_pos0)
    if y_base_s_b is None:
        return {"verdict": "INSUFFICIENT_SIGNAL", "reason": "missing_stage_a_position_class_baseline"}

    # Fit and evaluate real group S (learned trigger direction)
    rule_s = fit_fn(Xa, y_s_a, None)
    pred_s_b = eval_fn(rule_s, Xb)
    rec_s = _mse_recovery(y_s_b, pred_s_b, y_base_s_b)
    if rec_s is None:
        return {"verdict": "INSUFFICIENT_SIGNAL", "reason": "zero_stage_b_variance_in_S"}

    # Separate pos>=1 recovery when positions supplied, plus sparse-spike guard
    # (evaluated on pos>=1 subset when positions are supplied, or on all_rows otherwise).
    rec_s_pos_ge1: float | None = None
    ok_pos_ge1 = True
    if mu_rest_s is not None and pos_b_arr is not None:
        ge1 = pos_b_arr != 0
        rec_s_pos_ge1 = _mse_recovery(y_s_b[ge1], pred_s_b[ge1], np.broadcast_to(mu_rest_s, (int(np.sum(ge1)), d)))
        ok_pos_ge1 = rec_s_pos_ge1 is not None and rec_s_pos_ge1 >= min_recovery_vs_mean

    if separate_pos0 and pos_a_arr is not None and pos_b_arr is not None:
        ge1_a = pos_a_arr != 0
        ge1_b = pos_b_arr != 0
        if bool(np.any(ge1_a)) and bool(np.any(ge1_b)):
            spike_diag = _spike_dominance_check(y_s_a[ge1_a], y_s_b[ge1_b], pred_s_b[ge1_b], scope="pos_ge1")
        else:
            spike_diag = {
                "scope": "pos_ge1",
                "status": "skipped_no_pos_ge1_rows",
                "enforced": False,
                "spike_dominated": False,
                "top5_var_share": 0.0,
                "non_spike_recovery": None,
            }
    else:
        spike_diag = _spike_dominance_check(y_s_a, y_s_b, pred_s_b, scope="all_rows")

    ok_non_spike = True
    if spike_diag["enforced"] and spike_diag["spike_dominated"]:
        ns_r = spike_diag["non_spike_recovery"]
        ok_non_spike = ns_r is not None and ns_r >= min_recovery_vs_mean

    # Control 1 & 1b: 20 uniform random k-groups AND 20 per-neuron profile-matched k-groups
    iso_groups, pairwise_disjoint = sample_iso_energy_groups(H, s_idx, n_iso_groups=n_iso_groups, seed=seed)
    iso_recs: list[float] = []
    iso_scales: list[float] = []
    prof_recs: list[float] = []
    prof_neffs: list[float] = []
    prof_matched_neffs: list[float] = []

    eps_rms = 1e-12
    s_sorted_rms = s_prof["sorted_rms"]
    s_pos_mask = s_sorted_rms > eps_rms
    for r_idx in iso_groups:
        y_r_a = Ha[:, r_idx] @ Wd[:, r_idx].T
        y_r_b = Hb[:, r_idx] @ Wd[:, r_idx].T
        mu_r, rms_r = _centered_rms(y_r_a)
        if rms_r <= 1e-12:
            continue
        alpha = rms_s / rms_r
        y_r_a_scaled = mu_r[None, :] + alpha * (y_r_a - mu_r[None, :])
        y_r_b_scaled = mu_r[None, :] + alpha * (y_r_b - mu_r[None, :])
        y_base_r_b, _ = _build_baseline(y_r_a_scaled, Xb.shape[0], pos_a_arr, pos_b_arr, separate_pos0)
        if y_base_r_b is None:
            continue
        rule_r = fit_fn(Xa, y_r_a_scaled, None)
        pred_r_b = eval_fn(rule_r, Xb)
        rec_r = _mse_recovery(y_r_b_scaled, pred_r_b, y_base_r_b)
        if rec_r is not None:
            iso_recs.append(rec_r)
            iso_scales.append(float(alpha))

        # Per-neuron energy-profile-matched composite (matches S's sorted per-neuron RMS / N_eff).
        # Require full positive-spectrum coverage and verify the realized post-weight profile.
        r_prof = _neuron_energy_profile(Ha, Wd, r_idx)
        r_ord = r_prof["sorted_indices"]
        r_rms = r_prof["sorted_rms"]
        if bool(np.all(r_rms[s_pos_mask] > eps_rms)):
            weights = np.where(s_pos_mask, s_sorted_rms / np.maximum(r_rms, eps_rms), 0.0)
            wd_r_weighted = Wd[:, r_ord] * weights[None, :]
            if bool(np.all(np.isfinite(wd_r_weighted))):
                p_prof = _neuron_energy_profile(Ha[:, r_ord], wd_r_weighted, list(range(len(r_ord))))
                if (
                    np.allclose(p_prof["sorted_rms"], s_sorted_rms, rtol=1e-6, atol=1e-9)
                    and abs(float(p_prof["n_eff"]) - float(s_prof["n_eff"])) <= 1e-6
                ):
                    y_p_a = Ha[:, r_ord] @ wd_r_weighted.T
                    y_p_b = Hb[:, r_ord] @ wd_r_weighted.T
                    y_base_p_b, _ = _build_baseline(y_p_a, Xb.shape[0], pos_a_arr, pos_b_arr, separate_pos0)
                    if y_base_p_b is not None:
                        rule_p = fit_fn(Xa, y_p_a, None)
                        pred_p_b = eval_fn(rule_p, Xb)
                        rec_p = _mse_recovery(y_p_b, pred_p_b, y_base_p_b)
                        if rec_p is not None:
                            prof_recs.append(rec_p)
                            prof_neffs.append(float(r_prof["n_eff"]))
                            prof_matched_neffs.append(float(p_prof["n_eff"]))

    # Control 2: 20 random unit trigger directions on S itself
    rng = np.random.default_rng(seed + 10_000)
    rand_trig_recs: list[float] = []
    for _ in range(n_rand_triggers):
        u_rand = rng.standard_normal(d)
        u_rand /= np.linalg.norm(u_rand)
        rule_rt = fit_fn(Xa, y_s_a, u_rand)
        pred_rt_b = eval_fn(rule_rt, Xb)
        rec_rt = _mse_recovery(y_s_b, pred_rt_b, y_base_s_b)
        if rec_rt is not None:
            rand_trig_recs.append(rec_rt)

    if len(iso_recs) < n_iso_groups or len(prof_recs) < n_iso_groups or len(rand_trig_recs) < n_rand_triggers:
        return {
            "verdict": "INSUFFICIENT_SIGNAL",
            "reason": "insufficient_valid_controls",
            "n_valid_iso": len(iso_recs),
            "n_valid_profile": len(prof_recs),
            "n_valid_random_triggers": len(rand_trig_recs),
        }

    iso_max = float(np.max(iso_recs))
    iso_mean = float(np.mean(iso_recs))
    prof_max = float(np.max(prof_recs))
    prof_mean = float(np.mean(prof_recs))
    rt_max = float(np.max(rand_trig_recs))
    rt_mean = float(np.mean(rand_trig_recs))

    ok_threshold = (rec_s >= min_recovery_vs_mean) and ok_pos_ge1 and ok_non_spike
    ok_iso = (rec_s > iso_max) and (rec_s > iso_mean + iso_margin)
    ok_profile = (rec_s > prof_max) and (rec_s > prof_mean + iso_margin)
    ok_trigger = (rec_s > rt_max) and (rec_s > rt_mean + trigger_margin)

    reasons: list[str] = []
    if rec_s < min_recovery_vs_mean:
        reasons.append("below_80pct_recovery_threshold")
    if not ok_pos_ge1:
        reasons.append("below_80pct_pos_ge1_recovery_threshold")
    if not ok_non_spike:
        reasons.append("failed_non_spike_recovery_guard")
    if not ok_iso:
        reasons.append("failed_iso_energy_random_groups")
    if not ok_profile:
        reasons.append("failed_profile_matched_random_groups")
    if not ok_trigger:
        reasons.append("failed_random_trigger_directions")

    if ok_threshold and ok_iso and ok_profile and ok_trigger:
        verdict = "PASSED"
    elif ok_threshold and ok_iso and ok_profile and not ok_trigger:
        verdict = "REJECTED_NON_SPECIFIC_TRIGGER"
    else:
        verdict = "REJECTED"

    return {
        "verdict": verdict,
        "failure_reasons": reasons,
        "group_s": s_idx,
        "stage_a_rms_s": rms_s,
        "s_concentration": {
            "n_eff": s_prof["n_eff"],
            "top1_share": s_prof["top1_share"],
            "sorted_rms": [float(x) for x in s_prof["sorted_rms"]],
        },
        "recovery_vs_mean_s": float(rec_s),
        "recovery_vs_mean_s_pos_ge1": rec_s_pos_ge1,
        "spike_guard": spike_diag,
        "threshold": float(min_recovery_vs_mean),
        "iso_energy_controls": {
            "n_requested": int(n_iso_groups),
            "n_valid": len(iso_recs),
            "pairwise_disjoint": pairwise_disjoint,
            "local_r2_scale_invariant": True,
            "mean": iso_mean,
            "max": iso_max,
            "scales_min_max": [float(np.min(iso_scales)), float(np.max(iso_scales))],
            "records": iso_recs,
        },
        "profile_matched_controls": {
            "n_requested": int(n_iso_groups),
            "n_valid": len(prof_recs),
            "mean": prof_mean,
            "max": prof_max,
            "raw_n_eff_mean": float(np.mean(prof_neffs)),
            "matched_n_eff_mean": float(np.mean(prof_matched_neffs)),
            "records": prof_recs,
        },
        "random_trigger_controls": {
            "n_requested": int(n_rand_triggers),
            "n_valid": len(rand_trig_recs),
            "mean": rt_mean,
            "max": rt_max,
            "records": rand_trig_recs,
        },
        "checks": {
            "recovery_ge_threshold": ok_threshold,
            "pos_ge1_recovery_ok": ok_pos_ge1,
            "non_spike_recovery_ok": ok_non_spike,
            "spike_guard_enforced": bool(spike_diag["enforced"]),
            "spike_guard_scope": spike_diag["scope"],
            "spike_guard_status": spike_diag["status"],
            "beats_iso_energy": ok_iso,
            "beats_profile_matched": ok_profile,
            "beats_random_triggers": ok_trigger,
        },
    }
