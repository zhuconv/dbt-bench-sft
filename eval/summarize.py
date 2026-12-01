#!/usr/bin/env python3
"""Recompute the headline numbers of eval-test-v1.json: successes per task and arm, totals with
and without the tasks blocked by dbt package installation, and Fisher's exact test (two-sided).
Standard library only.

    python eval/summarize.py [eval/eval-test-v1.json]

Fisher's test treats every run as independent, but runs cluster in tasks (5 or 7 here), so the
p-values overstate the certainty.
"""
import json, math, os, sys


def fisher_two_sided(a, b, c, d):
    """2x2 table [[a, b], [c, d]]: sum of the probabilities of all tables with the same margins
    that are no more likely than the observed one (as scipy.stats.fisher_exact does)."""
    r1, c1, n = a + b, a + c, a + b + c + d
    def p(x):
        return math.comb(c1, x) * math.comb(n - c1, r1 - x) / math.comb(n, r1)
    p_obs = p(a)
    lo, hi = max(0, r1 + c1 - n), min(r1, c1)
    return min(1.0, sum(p(x) for x in range(lo, hi + 1) if p(x) <= p_obs * (1 + 1e-7)))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                              "eval-test-v1.json")
    ev = json.load(open(path))
    print(f"{'task':45} {'base':>6} {'adapter':>8}  blocked")
    tot = {"all": [0, 0, 0], "unblocked": [0, 0, 0]}
    for t in ev["tasks"]:
        s = t["native_successes"]
        blocked = t["blocked_by_dbt_package_install"]
        print(f"{t['task_key']:45} {s['base']:>3}/{s['attempts']:<2} {s['lora']:>5}/{s['attempts']:<2}  "
              f"{'yes' if blocked else ''}")
        for k in ("all",) + (() if blocked else ("unblocked",)):
            tot[k][0] += s["base"]; tot[k][1] += s["lora"]; tot[k][2] += s["attempts"]
    for k, (b, l, n) in tot.items():
        p = fisher_two_sided(l, n - l, b, n - b)
        print(f"{k:10} base {b}/{n} ({b / n:.0%})  adapter {l}/{n} ({l / n:.0%})  "
              f"Fisher two-sided p = {p:.3f}")
    want = ev["totals"]
    assert (tot["all"][0], tot["all"][1]) == (want["all_7_tasks"]["base"], want["all_7_tasks"]["lora"])
    assert (tot["unblocked"][0], tot["unblocked"][1]) == (want["excluding_the_2_blocked_tasks"]["base"],
                                                        want["excluding_the_2_blocked_tasks"]["lora"])
    print("totals agree with the file's own 'totals'")


if __name__ == "__main__":
    main()
