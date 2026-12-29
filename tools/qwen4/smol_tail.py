"""Audit rare-event rules for paired ONNX costs with analytic examples only.

The original controls both cost one. A candidate costs either the ordinary
ratio or the event ratio, including any ordinary slowdown. Each independent
unit draws one Bernoulli event. In the clustered example all six processes
share that draw. Merely grouping consecutive runs cannot establish independence.

A zero-count bound applies only to a prespecified observable event and fixed
sample size. It cannot bound the mean cost of an unbounded or unobserved tail.
Both ordinary costs and rare events contribute to the same 1% margin.
"""

import argparse
import math
from pathlib import Path
from statistics import mean, stdev
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.atomic import write_report


CASES = (
    # Ordinary ratio, absolute event ratio, probability per independent unit.
    (1.0, 1.9, .016),
    (1.009, 2.1, .002),
    (1.0, 3.0, .01),
    (1.0, 3.0, .02),
)


def zero_upper(n, alpha=0.05):
    """Exact one-sided binomial upper probability after zero events in n iid units.

    Invert P(no events) = (1-p)**n = alpha. Confidence is 1-alpha.
    """
    if type(n) is not int or n <= 0:
        raise ValueError("Expected a positive integer number of independent units")
    if type(alpha) not in (int, float) or not 0 < alpha < 1:
        raise ValueError("Expected a probability strictly between zero and one")
    return -math.expm1(math.log(alpha)/n)


def _scenario(ordinary, event, p):
    ratio = math.exp((1-p)*math.log(ordinary) + p*math.log(event))
    samples = []
    for units, size in ((102, 1), (330, 1), (55, 6)):
        miss = math.exp(units*math.log1p(-p))
        samples.append(dict(processes=units*size, independent_units=units, processes_per_unit=size,
                            probability_no_event=miss, probability_no_2x_flag=miss if event >= 2 else 1.0,
                            zero_upper95=zero_upper(units)))
    return dict(ordinary_cost_ratio=ordinary, event_cost_ratio=event, event_probability=p,
                geometric_cost_ratio=ratio, geometric_loss_percent=100*(ratio-1), samples=samples)


def _subthreshold_example():
    """Count disjoint configurations passing the illustrative two-part rule.

    Here the 330 processes are independent, even within each group of six.
    Student's t is the rule being audited, not a coverage assumption.
    """
    _, event, p = CASES[0]
    groups, size = 55, 6
    t95 = 1.67356490635216  # One-sided Student quantile, 54 degrees of freedom.
    rows = []
    for hits in (0, 1, 2):
        # Choose the affected groups, then one affected process in each.
        ways = math.comb(groups, hits)*size**hits
        probability = ways*p**hits*(1-p)**(groups*size-hits)
        logs = [math.log(event)/size]*hits + [0.0]*(groups-hits)
        upper = math.exp(mean(logs) + t95*stdev(logs)/math.sqrt(groups))
        rows.append(dict(events_in_distinct_groups=hits, probability=probability,
                         nominal_upper_ratio=upper, within_margin_and_no_flag=upper <= 1.01 and event < 2))
    return dict(processes=groups*size, independent_units=groups*size, groups=groups,
                processes_per_group=size, event_cost_ratio=event, event_probability=p,
                rule="Nominal upper t bound on group mean log costs <= log(1.01) and no ratio >= 2.",
                scope="Only zero, one or two events in distinct groups are counted. The t bound "
                      "need not have 95% coverage for these skewed costs.",
                examples=rows, false_pass_probability_at_least=sum(
                    r["probability"] for r in rows if r["within_margin_and_no_flag"]))


def audit():
    return dict(schema="smol-tail-v1", optimization_accepted=False, margin_percent=1,
                scope="Analytic counterexamples only. Both original controls cost one.",
                assumptions=[
                    "Each independent unit has one iid event draw. Six-process units share that draw.",
                    "Event cost replaces ordinary cost. Both contribute to the geometric mean.",
                    "A zero-count bound covers only the event counted at a fixed sample size. "
                    "Zero 2x flags cannot bound the frequency of smaller stalls.",
                    "Unknown dependence or unbounded severity prevents a general guarantee on mean cost.",
                ],
                scenarios=[_scenario(*case) for case in CASES],
                subthreshold_example=_subthreshold_example())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        write_report(args.output, audit())
    except OSError as exc:
        print(f"Cannot write audit report: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
