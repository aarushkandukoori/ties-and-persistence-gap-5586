"""Two checks on how ties between subset sums open the weak/strong persistence gap.

Part 1 - every multiset of n step sizes with small entries (n = 6, 7, 8):
    is the gap exactly 0 when all subset sums are distinct, and how does it
    relate to the number of tied subset-sum pairs?
Part 2 - specific tied sequences (1^n, 1^k 2^k, 1^k 3^k, 1^k 2^k 3^k, 1..n):
    exact weak, strong and gap, as n grows.

Run from this folder:  python3 run_all.py
Writes results/part1_summary.json, results/part1_vectors.csv.gz,
results/part2_families.json, results/part2_table.csv and figure.png.
"""

import csv
import gzip
import itertools
import json
import math
import os
import time
from fractions import Fraction

import numpy as np

from persist import (balanced_signings, bounds, brute_force, exact_persistence,
                     float_persistence, iid_gap, iid_limit_constant, tie_pairs)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")

# (n, largest entry K, kind): every multiset (or every set of distinct entries) of n entries from 1..K
PART1_GRID = [(4, 12, "multisets"), (5, 16, "multisets"), (6, 12, "multisets"),
              (6, 26, "sets"), (7, 9, "multisets"), (8, 7, "multisets")]
FIG_N = 5                                     # panel (a) of the figure

FAMILIES = {
    # name: (distinct values, copies of each as a function of k, list of k for exact, list of k for float)
    "1^n":           ([1],       list(range(1, 41)),  [50, 100, 200, 400, 800, 1600]),
    "1^k 2^k":       ([1, 2],    list(range(1, 21)),  [25, 50, 100, 200, 400, 800]),
    "1^k 3^k":       ([1, 3],    list(range(1, 21)),  [25, 50, 100, 200, 400, 800]),
    "1^k 2^k 3^k":   ([1, 2, 3], list(range(1, 11)),  [15, 20, 30, 45, 60, 90]),
}
ONE_TO_N = list(range(2, 13))                 # 1, 2, ..., n with exact counts


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def part1():
    rows, summary = [], {}
    for n, kmax, kind in PART1_GRID:
        strong_low, middle, weak_up = bounds(n)
        n_vec = n_sd = 0
        sd_gap_nonzero = tied_gap_zero = 0
        sd_not_middle = bound_violations = 0
        sub = []
        gen = (itertools.combinations_with_replacement if kind == "multisets"
               else itertools.combinations)
        for mags in gen(range(1, kmax + 1), n):
            weak, strong = exact_persistence(mags)
            gap = weak - strong
            ties = tie_pairs(mags)
            bal = balanced_signings(mags)
            n_vec += 1
            if ties == 0:
                n_sd += 1
                sd_gap_nonzero += gap != 0
                sd_not_middle += not (weak == middle and strong == middle)
            else:
                tied_gap_zero += gap == 0
            bound_violations += not (strong_low <= strong <= middle <= weak <= weak_up)
            row = {"n": n, "kind": kind, "mags": " ".join(map(str, mags)), "weak": str(weak),
                   "strong": str(strong), "gap": float(gap), "tie_pairs": ties,
                   "balanced_pairs": bal}
            rows.append(row)
            sub.append(row)
        g = np.array([r["gap"] for r in sub])
        t = np.array([r["tie_pairs"] for r in sub], dtype=float)
        b = np.array([r["balanced_pairs"] for r in sub], dtype=float)
        summary[f"n={n}, {kind} from 1..{kmax}"] = {
            "n": n, "kind": kind, "largest_entry": kmax, "vectors": n_vec, "sum_distinct": n_sd,
            "sum_distinct_with_nonzero_gap": sd_gap_nonzero,
            "sum_distinct_not_equal_to_middle_value": sd_not_middle,
            "tied_with_zero_gap": tied_gap_zero,
            "bound_violations": bound_violations,
            "middle_value": str(middle), "weak_upper": str(weak_up), "strong_lower": str(strong_low),
            "spearman_gap_vs_tie_pairs": round(spearman(t, g), 4),
            "spearman_gap_vs_balanced_pairs": round(spearman(b, g), 4),
            "smallest_positive_gap": float(g[g > 0].min()) if (g > 0).any() else None,
            "largest_gap": float(g.max()),
        }
    return rows, summary


def part2():
    fams = {}
    for name, (vals, ks_exact, ks_float) in FAMILIES.items():
        m = len(vals)
        a_const, c_lim = iid_limit_constant(vals, [1.0 / m] * m)
        pts = []
        for k in ks_exact:
            mags = tuple(v for v in vals for _ in range(k))
            n = len(mags)
            weak, strong = exact_persistence(mags)
            sl, mid, wu = bounds(n)
            pts.append({"k": k, "n": n, "exact": True, "weak": float(weak), "strong": float(strong),
                        "gap": float(weak - strong), "weak_frac": str(weak), "strong_frac": str(strong),
                        "gap_frac": str(weak - strong),
                        "in_bounds": bool(sl <= strong <= mid <= weak <= wu)})
        for k in ks_float:
            n = k * m
            weak = float_persistence(vals, [k] * m, strict=False)
            strong = float_persistence(vals, [k] * m, strict=True)
            sl, mid, wu = (float(x) for x in bounds(n)) if n <= 1000 else (None, None, None)
            pts.append({"k": k, "n": n, "exact": False, "weak": weak, "strong": strong,
                        "gap": weak - strong,
                        "in_bounds": (bool(sl - 1e-12 <= strong <= mid + 1e-12 and mid - 1e-12 <= weak <= wu + 1e-12)
                                      if sl is not None else None)})
        for p in pts:
            p["sqrt_n_gap"] = p["gap"] * math.sqrt(p["n"])
        # float recursion against exact values on the overlap
        k0 = ks_exact[-1]
        fw = float_persistence(vals, [k0] * m, strict=False)
        fs = float_persistence(vals, [k0] * m, strict=True)
        ex = [p for p in pts if p["exact"] and p["k"] == k0][0]
        fams[name] = {"values": vals, "iid_A": a_const, "iid_limit_sqrt_n_gap": c_lim,
                      "float_vs_exact_max_abs_diff": max(abs(fw - ex["weak"]), abs(fs - ex["strong"])),
                      "points": pts}
    # i.i.d. walk check of the limit constant, steps uniform on {+-1, +-2}
    fams["1^k 2^k"]["iid_walk_sqrt_n_gap"] = {
        str(n): iid_gap([1, 2], [0.5, 0.5], n) * math.sqrt(n) for n in (100, 400, 1600)}
    # For steps uniform on {+-1, +-2}: 1 - phi(t) = (1 - cos t)(3/2 + cos t), and
    # (1/2pi) int log(3/2 + cos t) dt = log((3 + sqrt 5)/4), so A = log(6 - 2 sqrt 5),
    # e^{A/2} = sqrt 5 - 1 and the limit is (3 sqrt 5 - 5) / (4 sqrt pi).
    r5 = math.sqrt(5)
    fams["1^k 2^k"]["closed_form_limit"] = {
        "A": math.log(6 - 2 * r5),
        "weak_sqrt_n_limit": (r5 - 1) / math.sqrt(math.pi),
        "strong_sqrt_n_limit": (r5 + 1) / (4 * math.sqrt(math.pi)),
        "gap_sqrt_n_limit": (3 * r5 - 5) / (4 * math.sqrt(math.pi)),
    }
    # 1, 2, ..., n
    pts = []
    for n in ONE_TO_N:
        weak, strong = exact_persistence(tuple(range(1, n + 1)))
        sl, mid, wu = bounds(n)
        pts.append({"n": n, "exact": True, "weak": float(weak), "strong": float(strong),
                    "gap": float(weak - strong), "weak_frac": str(weak), "strong_frac": str(strong),
                    "gap_frac": str(weak - strong), "sqrt_n_gap": float(weak - strong) * math.sqrt(n),
                    "in_bounds": bool(sl <= strong <= mid <= weak <= wu)})
    fams["1, 2, ..., n"] = {"values": "1..n", "points": pts}
    return fams


def self_check():
    for mags in [(1, 1, 1, 2, 2, 2), (1, 2, 3, 4, 5, 6), (3, 1, 4, 1, 5, 9), (2, 2, 3, 5, 7)]:
        if exact_persistence(mags) != brute_force(mags):
            raise RuntimeError(f"exact counter disagrees with listing every walk for {mags}")
    # all steps equal is the simple random walk: weak = C(n, n//2)/2^n, strong = C(n-1, (n-1)//2)/2^n
    for n in range(1, 15):
        w, s = exact_persistence((1,) * n)
        sl, _, wu = bounds(n)
        if (w, s) != (wu, sl):
            raise RuntimeError("simple random walk check failed")


def make_figure(rows, fams, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#555555"]   # Okabe-Ito
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)

    sub = [r for r in rows if r["n"] == FIG_N and r["kind"] == "multisets"]
    t = np.array([r["tie_pairs"] for r in sub], dtype=float)
    g = np.array([r["gap"] for r in sub])
    ax1.scatter(np.log10(t + 1), g, s=8, alpha=0.3, color=colors[0], lw=0,
                label=f"tied vectors ({int((t > 0).sum())}), every gap > 0")
    sd = t == 0
    ax1.scatter(np.zeros(sd.sum()), g[sd], s=30, marker="D", color=colors[1],
                label=f"distinct subset sums ({sd.sum()} vectors), gap = 0")
    ax1.set_xlabel("log10(1 + number of tied subset-sum pairs)")
    ax1.set_ylabel("gap = weak - strong")
    kmax = [k for n, k, kind in PART1_GRID if n == FIG_N and kind == "multisets"][0]
    ax1.set_title(f"(a) Every multiset of {FIG_N} step sizes from 1..{kmax}", fontsize=10)
    ax1.legend(fontsize=8, loc="upper left")

    order = ["1^n", "1^k 2^k", "1^k 3^k", "1^k 2^k 3^k"]
    labels = {"1^n": "1^n (all ones)", "1^k 2^k": "1^k 2^k", "1^k 3^k": "1^k 3^k",
              "1^k 2^k 3^k": "1^k 2^k 3^k"}
    for i, name in enumerate(order):
        pts = sorted(fams[name]["points"], key=lambda p: p["n"])
        ns = [p["n"] for p in pts]
        ys = [p["sqrt_n_gap"] for p in pts]
        ax2.plot(ns, ys, "o-", ms=3, lw=1.2, color=colors[i], label=labels[name])
        ax2.axhline(fams[name]["iid_limit_sqrt_n_gap"], color=colors[i], ls=":", lw=1)
    pts = fams["1, 2, ..., n"]["points"]
    ax2.plot([p["n"] for p in pts], [p["sqrt_n_gap"] for p in pts], "s--", ms=3, lw=1,
             color=colors[4], label="1, 2, ..., n")
    ax2.set_xscale("log")
    ax2.set_xlabel("number of steps n (log scale)")
    ax2.set_ylabel("sqrt(n) x gap")
    ax2.set_title("(b) Tied sequences (dotted = i.i.d. walk limit)", fontsize=10)
    ax2.legend(fontsize=8, loc="lower right")
    ax2.set_ylim(bottom=0)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_from_saved():
    """Redraw figure.png from the saved results only."""
    with gzip.open(os.path.join(OUT, "part1_vectors.csv.gz"), "rt") as f:
        rows = [dict(r, n=int(r["n"]), gap=float(r["gap"]), tie_pairs=int(r["tie_pairs"]))
                for r in csv.DictReader(f)]
    with open(os.path.join(OUT, "part2_families.json")) as f:
        fams = json.load(f)
    make_figure(rows, fams, os.path.join(HERE, "figure.png"))


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    self_check()
    print("Self-check passed: exact counter matches listing every walk; all-ones matches the simple random walk.")

    rows, summary = part1()
    with open(os.path.join(OUT, "part1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with gzip.open(os.path.join(OUT, "part1_vectors.csv.gz"), "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for n, s in summary.items():
        print(f"Part 1, {n}: {s['vectors']} vectors, "
              f"{s['sum_distinct']} sum-distinct, sum-distinct with gap != 0: {s['sum_distinct_with_nonzero_gap']}, "
              f"tied with gap 0: {s['tied_with_zero_gap']}, bound violations: {s['bound_violations']}, "
              f"Spearman(gap, tie pairs) {s['spearman_gap_vs_tie_pairs']}, "
              f"Spearman(gap, balanced pairs) {s['spearman_gap_vs_balanced_pairs']}")

    fams = part2()
    with open(os.path.join(OUT, "part2_families.json"), "w") as f:
        json.dump(fams, f, indent=2)
    with open(os.path.join(OUT, "part2_table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "n", "exact", "weak", "strong", "gap", "sqrt_n_gap", "gap_exact"])
        for name, fam in fams.items():
            for p in sorted(fam["points"], key=lambda q: q["n"]):
                w.writerow([name, p["n"], p["exact"], f"{p['weak']:.10f}", f"{p['strong']:.10f}",
                            f"{p['gap']:.10f}", f"{p['sqrt_n_gap']:.6f}", p.get("gap_frac", "")])
    for name, fam in fams.items():
        pts = sorted(fam["points"], key=lambda q: q["n"])
        last = pts[-1]
        lim = fam.get("iid_limit_sqrt_n_gap")
        print(f"Part 2, {name}: largest n {last['n']}, sqrt(n) x weak = {last['weak'] * math.sqrt(last['n']):.4f}, "
              f"sqrt(n) x strong = {last['strong'] * math.sqrt(last['n']):.4f}, sqrt(n) x gap = {last['sqrt_n_gap']:.4f}"
              + (f", i.i.d. limit {lim:.4f}" if lim else ""))
    cf = fams["1^k 2^k"]["closed_form_limit"]
    print(f"1^k 2^k, i.i.d. limits in closed form: sqrt(n) x weak -> {cf['weak_sqrt_n_limit']:.4f}, "
          f"sqrt(n) x strong -> {cf['strong_sqrt_n_limit']:.4f}, sqrt(n) x gap -> {cf['gap_sqrt_n_limit']:.4f}")
    make_figure(rows, fams, os.path.join(HERE, "figure.png"))
    print(f"Done in {time.time() - t0:.0f} s.")


if __name__ == "__main__":
    import sys
    if "--figure-only" in sys.argv:
        figure_from_saved()
    else:
        main()
