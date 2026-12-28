"""Exact weak and strong persistence for a fixed multiset of step sizes.

Model (same as the toy in src/run_demo.py): take positive step sizes a_1, ..., a_n,
put equal weight on every ordering and every sign pattern, and let S_k be the
partial sums. This law is exchangeable and sign-invariant with no zero steps.

    weak   = P(S_1, ..., S_n >= 0)
    strong = P(S_1, ..., S_n > 0)
    gap    = weak - strong

Two counters:
  * exact_counts: Python integers, returns exact rationals (fractions.Fraction).
  * float_persistence: the same recursion in float64 with numpy, for large n.
Both walk over states (how many of each distinct value were used, current sum).
A uniform random ordering of labelled steps picks the next step's value with
probability (copies left of that value) / (steps left), so only counts matter.
"""

import itertools
import math
from fractions import Fraction

import numpy as np


def _distinct(mags):
    vals = sorted(set(mags))
    mult = [list(mags).count(v) for v in vals]
    return vals, mult


def exact_counts(mags, strict):
    """Number of (value sequence, sign pattern) pairs whose partial sums stay >= 0 (> 0 if strict).

    Value sequences are arrangements of the multiset, so the total is
    multinomial(n; multiplicities) * 2^n. All integer arithmetic.
    """
    vals, mult = _distinct(mags)
    n = sum(mult)
    layer = {(tuple([0] * len(vals)), 0): 1}
    for _ in range(n):
        nxt = {}
        for (used, s), c in layer.items():
            for i, v in enumerate(vals):
                if used[i] == mult[i]:
                    continue
                u2 = used[:i] + (used[i] + 1,) + used[i + 1:]
                for t in (s + v, s - v):
                    if t > 0 or (t == 0 and not strict):
                        key = (u2, t)
                        nxt[key] = nxt.get(key, 0) + c
        layer = nxt
    return sum(layer.values())


def total_count(mags):
    vals, mult = _distinct(mags)
    n = sum(mult)
    m = math.factorial(n)
    for k in mult:
        m //= math.factorial(k)
    return m * 2 ** n


def exact_persistence(mags):
    """(weak, strong) as exact Fractions."""
    tot = total_count(mags)
    return (Fraction(exact_counts(mags, False), tot),
            Fraction(exact_counts(mags, True), tot))


def brute_force(mags):
    """List all n! * 2^n labelled signed orderings (only for tiny n, used as a check)."""
    n = len(mags)
    w = s = 0
    for perm in itertools.permutations(mags):
        for signs in itertools.product((-1, 1), repeat=n):
            tot, ok_w, ok_s = 0, True, True
            for a, e in zip(perm, signs):
                tot += a * e
                if tot < 0:
                    ok_w = False
                if tot <= 0:
                    ok_s = False
            w += ok_w
            s += ok_s
    den = math.factorial(n) * 2 ** n
    return Fraction(w, den), Fraction(s, den)


def float_persistence(vals, mult, strict):
    """Same recursion with probabilities in float64. vals: distinct sizes, mult: copies of each."""
    n = sum(mult)
    smax = sum(v * k for v, k in zip(vals, mult))
    lo = 1 if strict else 0
    m = len(vals)
    start = np.zeros(smax + 1)
    start[0] = 1.0
    layer = {tuple([0] * m): start}
    for step in range(n):
        left = n - step
        nxt = {}
        for used, arr in layer.items():
            for i, v in enumerate(vals):
                r = mult[i] - used[i]
                if r == 0:
                    continue
                p = 0.5 * r / left
                u2 = used[:i] + (used[i] + 1,) + used[i + 1:]
                out = nxt.get(u2)
                if out is None:
                    out = np.zeros(smax + 1)
                    nxt[u2] = out
                out[v:] += p * arr[:smax + 1 - v]          # step +v
                out[:smax + 1 - v] += p * arr[v:]           # step -v
        for out in nxt.values():
            out[:lo] = 0.0                                  # kill paths that went below (or touched) zero
        layer = nxt
    return float(sum(a.sum() for a in layer.values()))


def iid_limit_constant(vals, weights, grid=1 << 16):
    """Limit of sqrt(n) * gap for an i.i.d. walk whose step is +-v with probability weights[v]/2.

    For i.i.d. symmetric steps the generating-function identities
        sum_n s^n P(S_1..S_n > 0)  = exp(sum_k s^k/k P(S_k > 0))
        sum_n s^n P(S_1..S_n >= 0) = exp(sum_k s^k/k P(S_k >= 0))
    give weak ~ e^{A/2}/sqrt(pi n) and strong ~ e^{-A/2}/sqrt(pi n), with
    A = sum_k P(S_k = 0)/k = -(1/2pi) int_{-pi}^{pi} log(1 - phi(t)) dt and phi the
    characteristic function of one step. So sqrt(n) * gap -> 2 sinh(A/2) / sqrt(pi).
    The log singularity at t = 0 is removed by splitting off log(1 - cos t),
    whose integral is -2 pi log 2.
    Returns (A, constant).
    """
    t = (np.arange(grid) + 0.5) * (2 * np.pi / grid) - np.pi    # midpoints, never exactly 0
    phi = sum(w * np.cos(v * t) for v, w in zip(vals, weights))
    smooth = np.log((1 - phi) / (1 - np.cos(t)))
    integral = smooth.mean() * 2 * np.pi - 2 * np.pi * np.log(2)
    a = -integral / (2 * np.pi)
    return float(a), float(2 * np.sinh(a / 2) / np.sqrt(np.pi))


def iid_gap(vals, weights, n):
    """Exact-in-float gap for the i.i.d. walk with n steps (used to check the limit constant)."""
    smax = max(vals) * n
    res = []
    for strict in (False, True):
        arr = np.zeros(smax + 1)
        arr[0] = 1.0
        lo = 1 if strict else 0
        for _ in range(n):
            out = np.zeros(smax + 1)
            for v, w in zip(vals, weights):
                out[v:] += 0.5 * w * arr[:smax + 1 - v]
                out[:smax + 1 - v] += 0.5 * w * arr[v:]
            out[:lo] = 0.0
            arr = out
        res.append(arr.sum())
    return res[0] - res[1]


def tie_pairs(mags):
    """Unordered pairs of distinct (labelled) subsets with equal sums. 0 means sum-distinct."""
    n = len(mags)
    sums = {}
    for bits in itertools.product((0, 1), repeat=n):
        s = sum(a for a, b in zip(mags, bits) if b)
        sums[s] = sums.get(s, 0) + 1
    return sum(c * (c - 1) // 2 for c in sums.values())


def balanced_signings(mags):
    """Unordered pairs (A, B) of disjoint nonempty sets of steps with equal sums.
    These are exactly the ways a partial sum can come back to 0 (A signed +, B signed -).
    Counted by a recursion over (sum of A) - (sum of B)."""
    dp = {0: 1}
    for a in mags:
        nxt = {}
        for d, c in dp.items():
            for t in (d, d + a, d - a):
                nxt[t] = nxt.get(t, 0) + c
        dp = nxt
    return (dp.get(0, 0) - 1) // 2


def bounds(n):
    """The paper's bounds (arXiv:2609.05586, abstract), as exact Fractions:
    strong_low <= strong <= middle <= weak <= weak_up."""
    weak_up = Fraction(math.comb(n, n // 2), 2 ** n)
    middle = Fraction(math.comb(2 * n, n), 4 ** n)
    strong_low = Fraction(math.comb(n - 1, (n - 1) // 2), 2 ** n)
    return strong_low, middle, weak_up
