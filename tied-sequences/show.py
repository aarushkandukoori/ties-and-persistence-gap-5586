"""Small command-line view of the results.

    python3 show.py exact 1 1 1 2 2 2     exact weak, strong and gap for one vector (computed now)
    python3 show.py check                 Part 1 summary from results/part1_summary.json
    python3 show.py scaling "1^k 2^k"     sqrt(n) x gap as n grows, from results/part2_families.json
"""

import json
import math
import os
import sys

from persist import bounds, exact_persistence, tie_pairs

HERE = os.path.dirname(os.path.abspath(__file__))


def exact(args):
    mags = tuple(int(x) for x in args)
    weak, strong = exact_persistence(mags)
    lo, mid, hi = bounds(len(mags))
    print(f"steps            {', '.join(map(str, mags))}")
    print(f"tied pairs       {tie_pairs(mags)}")
    print(f"weak             {weak}  ({float(weak):.4f})")
    print(f"strong           {strong}  ({float(strong):.4f})")
    print(f"gap              {weak - strong}  ({float(weak - strong):.4f})")
    print(f"paper's bounds   {lo} <= strong <= {mid} <= weak <= {hi}")


def check():
    with open(os.path.join(HERE, "results", "part1_summary.json")) as f:
        s = json.load(f)
    tot = sum(v["vectors"] for v in s.values())
    sd = sum(v["sum_distinct"] for v in s.values())
    bad_sd = sum(v["sum_distinct_with_nonzero_gap"] for v in s.values())
    tied0 = sum(v["tied_with_zero_gap"] for v in s.values())
    viol = sum(v["bound_violations"] for v in s.values())
    print(f"vectors checked                      {tot}")
    print(f"with distinct subset sums            {sd}")
    print(f"  of those, gap not zero             {bad_sd}")
    print(f"tied vectors with gap zero           {tied0}")
    print(f"vectors outside the paper's bounds   {viol}")


def scaling(name):
    with open(os.path.join(HERE, "results", "part2_families.json")) as f:
        fam = json.load(f)[name]
    print(f"{name}")
    print(f"{'n':>6}  {'gap':>9}  {'sqrt(n) x gap':>13}")
    for p in sorted(fam["points"], key=lambda q: q["n"]):
        if p["n"] in (6, 12, 20, 40, 100, 200, 400, 800, 1600):
            print(f"{p['n']:>6}  {p['gap']:>9.5f}  {p['sqrt_n_gap']:>13.4f}")
    if "iid_limit_sqrt_n_gap" in fam:
        print(f"i.i.d. walk limit       {fam['iid_limit_sqrt_n_gap']:>13.4f}")


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    {"exact": lambda: exact(rest), "check": check, "scaling": lambda: scaling(rest[0])}[cmd]()
