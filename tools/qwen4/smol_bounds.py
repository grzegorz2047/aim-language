"""One-sided bounds for a fixed sequence of 330 paired log ratios.

The t limits describe three assumed dependence structures, not an independence
test. The binomial limit requires independent Bernoulli units supplied by the
caller. Neither function selects an endpoint, a margin or a release decision.
"""

import math
from numbers import Integral, Real

import numpy as np


# Student quantiles at 1-alpha for 54, 10 and 329 degrees of freedom.
_T = {.025: (2.004879288188057, 2.228138851986275, 1.9672006833568594),
      .05: (1.6735649063521614, 1.8124611228116765, 1.6494982925069908)}


def _alpha(alpha):
    if not isinstance(alpha, Real) or alpha not in _T:
        raise ValueError("Expected a one-sided alpha of .025 or .05")
    return float(alpha)


def _gls(x):
    # Whiten all 330 chronological triplets and the constant regressor under
    # AR(1), retaining the stationary first observation and within-pack noise.
    rho = .5
    h = np.full_like(x, 1 - rho)
    h[0] = math.sqrt(1 - rho*rho)
    y = np.empty_like(x)
    y[0] = h[0] * x[0]
    y[1:] = x[1:] - rho*x[:-1]
    q = float(h @ h)
    estimate = float(h @ y) / q
    residual = y - estimate*h
    return estimate, math.sqrt(float(residual @ residual) / ((len(x)-1) * q))


def mean_bounds(samples, alpha=.025):
    """Keep chronological order. Each consecutive six observations form a pack.

    The envelope takes the most conservative end of the pack t, five-pack
    group t, and triplet-level GLS t limits. The reported mean is unweighted.
    """
    t54, t10, t329 = _T[_alpha(alpha)]
    try:
        values = tuple(samples)
        if (len(values) != 330 or any(isinstance(v, bool) or not isinstance(v, Real)
                                      or not math.isfinite(v) for v in values)):
            raise ValueError("Expected exactly 330 finite real log ratios")
        x = np.asarray(values, dtype="f8")
    except (TypeError, OverflowError) as exc:
        raise ValueError("Expected exactly 330 finite real log ratios") from exc
    # Scale before squaring so both tiny and very large ratios retain variance.
    scale = float(np.max(np.abs(x))) or 1.0
    x /= scale
    mean = math.fsum(x) / 330
    packs = np.array([math.fsum(row) / 6 for row in x.reshape(55, 6)])
    groups = np.array([math.fsum(row) / 5 for row in packs.reshape(11, 5)])
    p = t54 * float(np.std(packs, ddof=1)) / math.sqrt(55)
    g = t10 * float(np.std(groups, ddof=1)) / math.sqrt(11)
    estimate, se = _gls(x)
    s = t329 * se
    limits = dict(mean=mean * scale,
                  pack_lower=(mean-p) * scale, pack_upper=(mean+p) * scale,
                  group_lower=(mean-g) * scale, group_upper=(mean+g) * scale,
                  gls_lower=(estimate-s) * scale, gls_upper=(estimate+s) * scale)
    if not all(map(math.isfinite, limits.values())):
        raise ValueError("Log ratio bound exceeds finite FP64 range")
    limits["lower"] = min(limits[name] for name in ("pack_lower", "group_lower", "gls_lower"))
    limits["upper"] = max(limits[name] for name in ("pack_upper", "group_upper", "gls_upper"))
    return limits


def binomial_upper(k, n, alpha=.025):
    """Clopper-Pearson upper probability for k events in n independent trials."""
    alpha = _alpha(alpha)
    if (any(isinstance(v, bool) or not isinstance(v, Integral) for v in (k, n))
            or not 0 <= k <= n or n < 1):
        raise ValueError("Expected integer counts 0 <= k <= n, n positive")
    k, n = int(k), int(n)
    if k == n:
        return 1.0
    if not k:
        return -math.expm1(math.log(alpha) / n)
    if k == n-1:
        return math.exp(math.log1p(-alpha) / n)

    # Invert P_p(X <= k) = alpha. Normalize both tails by P_p(X = k)
    # instead of forming a huge binomial coefficient. At p >= k/n masses
    # decrease toward zero on the left. Stop the right sum as soon as the
    # required ratio is attained, even if its mode is very far from k.
    ratio = (1-alpha) / alpha
    lo, hi = k / n, 1.0
    while True:
        p = (lo + hi) / 2
        if p == lo or p == hi:
            return hi
        odds = (1-p) / p
        term = left = 1.0
        for i in range(k, 0, -1):
            term *= i / (n-i+1) * odds
            if left + term == left:
                break
            left += term
        target = left * ratio
        term, right = 1.0, 0.0
        for i in range(k, n):
            term *= (n-i) / (i+1) / odds
            if right + term == right:
                break
            right += term
            if right >= target:
                break
        if right < target:
            lo = p
        else:
            hi = p
