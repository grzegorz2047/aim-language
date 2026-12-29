"""Schedule and summarize a short paired comparison of three warm GPU sessions.

The caller authenticates each process, its session order and all generations.
Two warmups precede these rounds. The sampling unit for uncertainty is one
process because its twelve rounds share the same sessions.
"""

from itertools import permutations
import math
import random
from statistics import geometric_mean, mean, stdev

from tools.qwen4 import smol_statistics as stats


SEED = 250607
ARMS = stats.ARMS
ENDPOINTS = ("ttft_ns", "elapsed_ns", "decode_tokens_s", "p50_step_ns", "p95_step_ns")
PROCESSES = 6
ROUNDS = 12
_T5 = 2.0150483733330233  # Student 0.95 quantile for five degrees of freedom.


def schedule():
    """Balance creation across processes and execution within each six-round pack."""
    rng = random.Random(SEED)

    def pack():
        orders = [list(order) for order in permutations(ARMS)]
        rng.shuffle(orders)
        return orders

    return [dict(creation=order, rounds=pack()+pack()) for order in pack()]


def _compare(processes, x, y, metric):
    speed = metric == stats.SPEED
    a, b = (y, x) if speed else (x, y)
    ratios = [r[a][metric]/r[b][metric] for process in processes for r in process]
    if not all(math.isfinite(v) and v > 0 for v in ratios):
        raise ValueError("Cost ratio outside the positive finite range")
    logs = list(map(math.log, ratios))
    means = [mean(logs[i:i+ROUNDS]) for i in range(0, len(logs), ROUNDS)]
    estimate = mean(means)
    radius = _T5 * stdev(means) / math.sqrt(PROCESSES)
    bounds = dict(mean=estimate, lower=estimate-radius, upper=estimate+radius,
                  process_means=means, degrees_of_freedom=PROCESSES-1)
    cell = stats._interval(means, bounds, speed)
    limit = stats._limit(speed)
    worst = max(range(len(ratios)), key=ratios.__getitem__)
    process, round_index = divmod(worst, ROUNDS)
    cell.update(rounds_over_limit=sum(v > limit for v in logs),
                processes_over_limit=sum(v > limit for v in means),
                process_loss_percent=[stats._loss(v, speed) for v in means],
                worst_process=process+1, worst_round=round_index+1, worst_cost_ratio=ratios[worst],
                over_115_percent=sum(r > stats.CAP for r in ratios),
                at_least_double=sum(r >= 2 for r in ratios))
    if not all(math.isfinite(v) for v in (cell["mean_loss_percent"], cell["lower_loss_percent"],
                                           cell["upper_loss_percent"], *cell["process_loss_percent"])):
        raise ValueError("Loss estimate outside the finite range")
    return cell


def analyse(processes):
    """Accept only the six complete sets of twelve ordered, paired metric triples."""
    if not isinstance(processes, (list, tuple)) or len(processes) != PROCESSES:
        raise ValueError("Expected six complete processes")
    try:
        for process in processes:
            stats._check_data(process, ENDPOINTS, ROUNDS)
        geomeans = {arm: {k: geometric_mean(r[arm][k] for process in processes for r in process)
                          for k in ENDPOINTS} for arm in ARMS}
        comparisons = {f"{x}_vs_{y}": {key: _compare(processes, x, y, key) for key in ENDPOINTS}
                       for x, y in stats.PAIRS}
    except OverflowError as exc:
        raise ValueError("Measurement or interval outside the finite range") from exc
    # Even a sub-margin systematic control shift confounds the affected
    # comparisons. Preserve the observed limits but withhold their verdicts.
    shifted = []
    for metric, control in comparisons["A2_vs_A"].items():
        bounds = control["log_bounds"]
        if not bounds["lower"] <= 0 <= bounds["upper"]:
            shifted.append(metric)
            for name in ("C_vs_A", "C_vs_A2"):
                comparisons[name][metric]["state"] = "uncertain"
    result = stats._diagnostics(comparisons)
    if shifted:
        result["decision"] = "inconclusive"
    candidate_uncertain = [[name, k] for name in ("C_vs_A", "C_vs_A2")
                           for k, cell in comparisons[name].items() if cell["state"] == "uncertain"]
    result.update(diagnostic_only=True, process_count=PROCESSES, rounds_per_process=ROUNDS,
                  paired_rounds=PROCESSES*ROUNDS, geomeans=geomeans, margin_percent=1,
                  controls_shifted=shifted,
                  controls_consistent=not (shifted or result["controls_outside"] or result["controls_uncertain"]),
                  candidate_uncertain=candidate_uncertain,
                  scope="Warm sessions only. Each lower and upper limit is separately one-sided 95% "
                        "under independent, normally distributed process means of paired log costs. "
                        "Positive loss means more time or less throughput. Worst locations use one-based "
                        "process and measured round indices, with ties resolved by first occurrence. "
                        "An A2/A interval excluding zero makes that metric uncertain for C. The six processes cannot "
                        "establish independence or rule out rare stalls. No deployment approval.")
    return result
