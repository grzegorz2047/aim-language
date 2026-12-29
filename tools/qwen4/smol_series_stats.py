"""Statistical diagnostics for two independently scheduled SmolLM2 series.

The caller verifies the plan, six permutations per pack, process receipts,
samples and output bits. Supply validated triples in chronological order.
The two series have different sample sizes and are never paired or pooled.
"""

import math
from statistics import mean, stdev

from tools.qwen4 import smol_statistics as stats


PEAK_ENDPOINTS = ("peak_gpu_shared_bytes",)
TIMING_ENDPOINTS = tuple(k for k in stats.ENDPOINTS if k not in PEAK_ENDPOINTS)
TIMING_TOTAL = stats.TOTAL
PEAK_PACKS = 4
PEAK_TOTAL = PEAK_PACKS * stats.SIZE
_T3 = 2.3533634348018264  # One-sided .95 Student quantile, df = 4 - 1.


def _sensitivity_key(include_gls):
    return "sensitivity_without_gls" if include_gls else "sensitivity_with_gls"


def _label(result, include_gls):
    result.update(include_gls=include_gls,
                  rule="pack_group_gls_envelope" if include_gls else "pack_group_envelope",
                  controls_consistent=not (result["controls_outside"] or result["controls_uncertain"]))


def analyse_timing(blocks, *, include_gls=True):
    """Assess 55 six-triplet packs, including end-of-session memory readings."""
    if type(include_gls) is not bool:
        raise ValueError("Choose the GLS rule before measurement")
    result = stats._with_sensitivity(blocks, TIMING_ENDPOINTS, include_gls)
    _label(result, include_gls)
    _label(result[_sensitivity_key(include_gls)], not include_gls)
    return result


def _peak_interval(ratios):
    logs = [math.log(r) for r in ratios]
    means = [mean(logs[i:i+stats.SIZE]) for i in range(0, PEAK_TOTAL, stats.SIZE)]
    estimate = mean(means)
    radius = _T3 * stdev(means) / math.sqrt(PEAK_PACKS)
    bounds = dict(mean=estimate, lower=estimate-radius, upper=estimate+radius,
                  pack_means=means, degrees_of_freedom=PEAK_PACKS-1)
    return stats._interval(logs, bounds, speed=False)


def analyse_peak(blocks):
    """Estimate the geometric mean ratio of sampled maxima, using four pack means."""
    stats._check_data(blocks, PEAK_ENDPOINTS, PEAK_TOTAL)
    key, = PEAK_ENDPOINTS
    results = {}
    for x, y in stats.PAIRS:
        ratios = [r[x][key]/r[y][key] for r in blocks]
        results[f"{x}_vs_{y}"] = {key: _peak_interval(ratios)}
    result = stats._diagnostics(results)
    result.update(rule="pack_t3", controls_consistent=not (result["controls_outside"]
                                                          or result["controls_uncertain"]),
                  candidate_inside=all(results[f"C_vs_{y}"][key]["state"] == "inside"
                                       for y in ("A", "A2")),
                  scope="Only the largest observed GPU sample per process is assessed. "
                  "One-sided 95% Student limits assume four independent, normally distributed "
                  "pack means of log ratios. Four packs cannot verify these assumptions or bound "
                  "the continuous GPU peak.")
    return result


def _joint(timing, peak):
    # Uncertainty of the A/A2 comparison is shown separately. Confirmed
    # control drift invalidates both a regression call and conditional support.
    drift = timing["controls_outside"] + peak["controls_outside"]
    uncertain = timing["controls_uncertain"] + peak["controls_uncertain"]
    regressions = timing["candidate_outside"] + peak["candidate_outside"]
    eligible = not drift and peak["candidate_inside"]
    return dict(include_gls=timing["include_gls"], rule=timing["rule"],
                controls_consistent=not (drift or uncertain), controls_outside=drift,
                controls_uncertain=uncertain, candidate_outside=regressions,
                conditional_iid=eligible and timing["conditional_iid"],
                conditional_packs=eligible and timing["conditional_packs"],
                decision="fail" if regressions and not drift else "inconclusive",
                optimization_accepted=False)


def analyse(timing, peak, *, include_gls=True):
    """Require both references in both series, keeping the GLS alternative diagnostic."""
    times = analyse_timing(timing, include_gls=include_gls)
    samples = analyse_peak(peak)
    result = _joint(times, samples)
    key = _sensitivity_key(include_gls)
    result[key] = _joint(times[key], samples)
    result.update(timing=times, peak=samples)
    return result
