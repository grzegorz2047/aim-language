"""Predeclared statistical diagnostics for complete Dev6.6 series.

This module never authorizes switching runtimes. A typical-cost interval and
an assumed bound on rare delays are different from a worst-case guarantee.
In particular, checking for nearby outliers cannot establish independence.
"""

import math
from statistics import geometric_mean, mean

from tools.qwen4.compare_smol_trial import METRICS
from tools.qwen4.smol_bounds import binomial_upper, mean_bounds


ENDPOINTS = (*METRICS, "startup_ns", "startup_elapsed_ns")
GEOMETRIC = ("ttft_ns", "elapsed_ns", "decode_tokens_s")
ARMS = ("A", "A2", "C")
PACKS = 55
SIZE = 6
TOTAL = SIZE * PACKS
CAP = 1.15
MULTIPLIERS = (2, 3, 5, 10)
TAIL_MAX = 3
SPEED = "decode_tokens_s"


def warm_metrics(metrics, runs):
    """Override three pilot medians only after every raw measurement has been checked."""
    if len(runs) != 7:
        raise ValueError("Expected first request, warmup and five measurements")
    result = metrics.copy()
    for key in GEOMETRIC:
        result[key] = geometric_mean(r["metrics"][key] for r in runs[2:])
    return result


def _loss(x, speed):
    return 100 * (-math.expm1(-x) if speed else math.expm1(x))


def _limit(speed):
    # Match the order of operations in the observed reciprocal speed ratio.
    return math.log(100/99) if speed else math.log(1.01)


def _events(ratios):
    positions = [i for i, r in enumerate(ratios) if r > CAP]
    occupied = sorted({i//SIZE for i in positions})
    return dict(k_proc=len(positions), k_batch=len(occupied), positions=positions,
                clustered=(len(positions) > len(occupied)
                           or any(b-a <= 2 for a, b in zip(positions, positions[1:]))),
                at_least_double=sum(r >= 2 for r in ratios),
                above_assumed_max=sum(r > TAIL_MAX for r in ratios),
                worst_cost_ratio=max(ratios))


def _allowance(upper, limit, hits, units, speed):
    # A one-sided 97.5% interval for each of the clipped mean and the
    # tail probability. No independence between the two intervals is needed.
    p = binomial_upper(hits, units, alpha=.025)
    critical_log = math.log(CAP) + (limit-upper)/p
    sensitivity = {}
    for multiplier in MULTIPLIERS:
        cost = upper + p*math.log(multiplier/CAP)
        sensitivity[str(multiplier)] = dict(upper_loss_percent=_loss(cost, speed),
                                            within_limit=cost <= limit)
    return dict(units=units, hits=hits, probability_upper=p,
                critical_multiplier=math.exp(critical_log) if critical_log < 700 else None,
                critical_log_multiplier=critical_log, sensitivity=sensitivity)


def _bounds(logs, alpha, include_gls):
    bounds = mean_bounds(logs, alpha=alpha)
    if not include_gls:
        bounds["upper"] = max(bounds["pack_upper"], bounds["group_upper"])
        bounds["lower"] = min(bounds["pack_lower"], bounds["group_lower"])
    return bounds


def endpoint(ratios, key, *, control=False, include_gls=True):
    """Ratios are costs. For decode speed supply original speed / candidate speed."""
    if (key not in ENDPOINTS or len(ratios) != TOTAL
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in ratios)):
        raise ValueError("Expected one positive cost ratio per planned triplet")
    speed = key == SPEED
    limit = _limit(speed)
    logs = [math.log(r) for r in ratios]
    bounds = _bounds(logs, .05, include_gls)
    state = ("outside" if bounds["lower"] > limit else
             "inside" if bounds["upper"] <= limit else "uncertain")
    result = dict(state=state, mean_loss_percent=_loss(mean(logs), speed),
                  lower_loss_percent=_loss(bounds["lower"], speed),
                  upper_loss_percent=_loss(bounds["upper"], speed), log_bounds=bounds)
    if control:
        return result
    events = result["events"] = _events(ratios)
    if key.endswith("_bytes"):
        return result
    cap = math.log(CAP)
    clipped = [max(-cap, min(cap, v)) for v in logs]
    body = result["clipped_log_bounds"] = _bounds(clipped, .025, include_gls)
    iid = result["independent_processes"] = _allowance(body["upper"], limit, events["k_proc"],
                                                       TOTAL, speed)
    # Any hit in a pack upper-bounds its affected fraction. This scenario
    # still requires independence *between* packs.
    packs = result["independent_packs"] = _allowance(body["upper"], limit, events["k_batch"],
                                                     PACKS, speed)
    result["conditional_iid"] = (state == "inside" and not events["clustered"]
                                 and not events["at_least_double"]
                                 and iid["sensitivity"][str(TAIL_MAX)]["within_limit"])
    result["conditional_packs"] = (state == "inside" and not events["clustered"]
                                   and not events["at_least_double"]
                                   and packs["sensitivity"][str(TAIL_MAX)]["within_limit"])
    return result


def _check_data(blocks):
    if len(blocks) != TOTAL:
        raise ValueError("Need 55 complete packs of 6 triplets")
    for block in blocks:
        if set(block) != set(ARMS):
            raise ValueError("Incomplete triplet")
        for arm in ARMS:
            m = block[arm]
            if (set(m) != set(ENDPOINTS) or any(type(v) not in (int, float) or not math.isfinite(v)
                                              or v <= 0 for v in m.values())):
                raise ValueError("Incomplete or invalid observation")


def _analyse(blocks, include_gls):
    results, drift, uncertain, regressions = {}, [], [], []
    iid, pack = True, True
    worst_timing = [0.]*TOTAL
    for x, y in (("A2", "A"), ("A", "A2"), ("C", "A"), ("C", "A2")):
        name = f"{x}_vs_{y}"
        cells = results[name] = {}
        for key in ENDPOINTS:
            a, b = (y, x) if key == SPEED else (x, y)
            ratios = [r[a][key]/r[b][key] for r in blocks]
            cell = cells[key] = endpoint(ratios, key, control=x != "C", include_gls=include_gls)
            if x != "C":
                if cell["state"] == "outside":
                    drift.append([name, key])
                elif cell["state"] == "uncertain":
                    uncertain.append([name, key])
            else:
                # Count a delayed C process only once even if multiple clocks
                # or both references detect the delay. CP remains per contrast.
                if not key.endswith("_bytes"):
                    worst_timing = list(map(max, worst_timing, ratios))
                if cell["state"] == "outside":
                    regressions.append([name, key])
                iid &= cell.get("conditional_iid", cell["state"] == "inside")
                pack &= cell.get("conditional_packs", cell["state"] == "inside")
    events = _events(worst_timing)
    eligible = not drift and not events["clustered"]
    return dict(optimization_accepted=False, decision="inconclusive" if drift or not regressions else "fail",
                conditional_iid=bool(iid and eligible), conditional_packs=bool(pack and eligible),
                candidate_timing_events=events,
                controls_outside=drift, controls_uncertain=uncertain, candidate_outside=regressions,
                comparisons=results, scope="All endpoints must meet both comparisons. Conditional results "
                "assume a maximum time cost ratio of 3 and independence of the stated units. "
                "Neither assumption is established by these observations.")


def analyse(blocks):
    """Numerical evidence only. A second calculation quantifies the effect of GLS."""
    _check_data(blocks)
    result = _analyse(blocks, True)
    sensitivity = _analyse(blocks, False)
    alternate = sensitivity.pop("comparisons")
    changes = []
    for pair, cells in result["comparisons"].items():
        for key, cell in cells.items():
            other = alternate[pair][key]
            flags = ("state", "conditional_iid", "conditional_packs")
            if any(cell.get(f) != other.get(f) for f in flags):
                changes.append(dict(pair=pair, metric=key,
                                    without_gls={f: other[f] for f in flags if f in other}))
    result["sensitivity_without_gls"] = dict(**sensitivity, changed_cells=changes)
    return result
