"""Toy illustration on synthetic data: how ties in step sizes split weak and strong persistence.

Inspired by Ilkovic et al., Extremal persistence probabilities of exchangeable
sign-invariant random variables (arXiv:2609.05586).

Setup (the toy's own choices, not taken from the paper):
  * Fix n = 6 and a vector of positive integer step sizes a = (a_1, ..., a_n).
  * Put the uniform law on all n! * 2^n signed orderings of a. This law is
    exchangeable and sign-invariant with no zero steps. Any such law is a mixture
    of these uniform laws (average a law over the signed permutation group), so
    each vector a gives one exact data point.
  * For each a we count, exactly, the signed orderings with
        weak(a)   = share of walks with S_1, ..., S_n >= 0
        strong(a) = share of walks with S_1, ..., S_n > 0.
    The count runs over (set of steps used so far, current sum). That gives the
    same integers as listing all 720 * 64 walks, but much faster. A built-in
    check compares it against listing every walk on a few vectors.
  * Entries of a are drawn uniformly from {1, ..., K}. Small K gives many equal
    subset sums (ties). Large K makes ties rare.

The difference weak(a) - strong(a) is the share of walks that stay non-negative
but touch zero at some time. That can only happen when two disjoint groups of
steps have equal total size, so the gap is driven by ties.

Dependencies: Python 3 standard library only for all numbers. matplotlib is used
for the figure if it is installed. Otherwise a small built-in PNG writer draws
it. results.json does not depend on which one is used.

Run from the repo root:  python3 src/run_demo.py
Outputs: results/results.json and results/figure.png
"""

import itertools
import json
import math
import os
import random
import struct
import time
import zlib
from collections import Counter
from functools import lru_cache

N = 6
K_VALUES = [1, 2, 3, 5, 10, 40]
VECTORS_PER_K = 200
SEED = 20261226
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "results")
TOTAL_WALKS = math.factorial(N) * 2 ** N
# All 0/1 subset indicators (2^n rows), used for the tie diagnostics.
SUBSETS = list(itertools.product((0, 1), repeat=N))

MARKERS = ["o", "s", "^", "D", "v", "x"]
GRAYS = ["0.0", "0.25", "0.45", "0.6", "0.75", "0.0"]


# ---------------------------------------------------------------------------
# Exact persistence counts
# ---------------------------------------------------------------------------

def count_persistent(mags, strict):
    """Number of signed orderings of mags whose partial sums stay >= 0 (or > 0 if strict).

    Steps are treated as labelled by position, so equal values still give n!
    orderings, the same as permuting indices. All arithmetic is exact integers.
    """
    n = len(mags)
    layer = {(0, 0): 1}  # (mask of used steps, current sum) -> number of paths
    for _ in range(n):
        nxt = {}
        for (mask, s), c in layer.items():
            for i in range(n):
                if (mask >> i) & 1:
                    continue
                m2 = mask | (1 << i)
                for t in (s + mags[i], s - mags[i]):
                    if t > 0 or (t == 0 and not strict):
                        key = (m2, t)
                        nxt[key] = nxt.get(key, 0) + c
        layer = nxt
    return sum(layer.values())


def count_brute_force(mags, strict):
    """Same count by listing every one of the n! * 2^n signed orderings (used as a check)."""
    total = 0
    for perm in itertools.permutations(mags):
        for signs in itertools.product((-1, 1), repeat=len(mags)):
            s = 0
            ok = True
            for a, e in zip(perm, signs):
                s += a * e
                if s < 0 or (strict and s == 0):
                    ok = False
                    break
            total += ok
    return total


@lru_cache(maxsize=None)
def _persistence_sorted(mags_sorted):
    weak = count_persistent(mags_sorted, strict=False) / TOTAL_WALKS
    strong = count_persistent(mags_sorted, strict=True) / TOTAL_WALKS
    return weak, strong


def persistence(mags):
    """Exact weak and strong persistence for the uniform law on signed orderings of mags.

    Toy illustration on synthetic data. Depends only on the multiset of mags.
    """
    return _persistence_sorted(tuple(sorted(mags)))


def self_check():
    """Compare the fast count with listing every walk on a few fixed vectors."""
    for mags in [(1, 1, 1, 1, 1, 1), (1, 2, 3, 4, 5, 6), (3, 1, 4, 1, 5, 9)]:
        for strict in (False, True):
            fast = count_persistent(mags, strict)
            slow = count_brute_force(mags, strict)
            if fast != slow:
                raise RuntimeError(f"count mismatch for {mags}, strict={strict}: {fast} vs {slow}")
    # All-equal steps give a simple random walk: strong = C(5,2)/2^6 = 10/64.
    if count_persistent((1,) * N, strict=True) * 64 != 10 * TOTAL_WALKS:
        raise RuntimeError("simple random walk check failed")


def tie_count(mags):
    """Number of unordered pairs of distinct subsets with equal sums (0 means sum-distinct)."""
    sums = [sum(a for a, b in zip(mags, bits) if b) for bits in SUBSETS]
    return sum(c * (c - 1) // 2 for c in Counter(sums).values())


def reference_values(n):
    """The three reference values from the formulas stated in the abstract, computed for n."""
    weak_upper = math.comb(n, n // 2) / 2 ** n
    middle = math.comb(2 * n, n) / 4 ** n
    strong_lower = math.comb(n - 1, (n - 1) // 2) / 2 ** n
    return weak_upper, middle, strong_lower


def run_sweep():
    """Sample synthetic step-size vectors for each K and score them exactly."""
    rng = random.Random(SEED)
    rows = []
    for k in K_VALUES:
        for _ in range(VECTORS_PER_K):
            mags = tuple(rng.randint(1, k) for _ in range(N))
            weak, strong = persistence(mags)
            rows.append({"k": k, "weak": weak, "strong": strong,
                         "ties": tie_count(mags)})
    return rows


def mean(xs):
    return sum(xs) / len(xs)


def pearson(x, y):
    """Pearson correlation, or None if either input has zero variance."""
    mx, my = mean(x), mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return None
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / math.sqrt(sxx * syy)


def summarize(rows):
    """Per-K means plus a few overall diagnostics."""
    per_k = {}
    for k in K_VALUES:
        sel = [r for r in rows if r["k"] == k]
        per_k[k] = {
            "weak": mean([r["weak"] for r in sel]),
            "strong": mean([r["strong"] for r in sel]),
            "gap": mean([r["weak"] - r["strong"] for r in sel]),
            "sumdist": mean([1.0 if r["ties"] == 0 else 0.0 for r in sel]),
        }
    gaps = [r["weak"] - r["strong"] for r in rows]
    log_ties = [math.log1p(r["ties"]) for r in rows]
    corr = pearson(log_ties, gaps)
    sd_gaps = [r["weak"] - r["strong"] for r in rows if r["ties"] == 0]
    sd_max_gap = max(sd_gaps) if sd_gaps else None
    return per_k, corr, sd_max_gap


def rnd(v, d):
    return None if v is None else round(v, d)


def fmt(v, spec):
    return "n/a" if v is None else format(v, spec)


# ---------------------------------------------------------------------------
# Figure: matplotlib if available, otherwise a built-in PNG writer
# ---------------------------------------------------------------------------

def make_figure(rows, per_k, refs, path):
    """Two panels, grayscale friendly, 900x600 px. Returns the backend used."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        draw_figure_builtin(rows, per_k, refs, path)
        return "built-in PNG writer (matplotlib not installed)"

    weak_upper, middle, strong_lower = refs
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 5.0), dpi=120)

    for i, k in enumerate(K_VALUES):
        sel = [r for r in rows if r["k"] == k]
        xs = [r["weak"] for r in sel]
        ys = [r["strong"] for r in sel]
        if MARKERS[i] == "x":
            ax1.scatter(xs, ys, marker="x", s=22, color=GRAYS[i],
                        linewidths=0.8, alpha=0.7, label=f"K={k}")
        else:
            ax1.scatter(xs, ys, marker=MARKERS[i], s=22, facecolors="none",
                        edgecolors=GRAYS[i], linewidths=0.8, alpha=0.7,
                        label=f"K={k}")
    ax1.axvline(weak_upper, color="0.3", ls=":", lw=1)
    ax1.axhline(strong_lower, color="0.3", ls=":", lw=1)
    ax1.plot([middle], [middle], marker="*", ms=12, color="0.0", ls="none",
             label="middle value")
    ax1.set_xlabel("weak persistence  P(all S_k >= 0)")
    ax1.set_ylabel("strong persistence  P(all S_k > 0)")
    ax1.set_title("Each point is one step-size vector", fontsize=9)
    ax1.legend(fontsize=7, loc="upper left")

    x = list(range(len(K_VALUES)))
    ax2.plot(x, [per_k[k]["weak"] for k in K_VALUES], "o-", color="0.0",
             label="mean weak")
    ax2.plot(x, [per_k[k]["strong"] for k in K_VALUES], "s--", color="0.4",
             mfc="white", label="mean strong")
    for val, name in [(weak_upper, "weak upper"), (middle, "middle"),
                      (strong_lower, "strong lower")]:
        ax2.axhline(val, color="0.6", ls=":", lw=1)
        ax2.text(len(K_VALUES) - 0.95, val, name, fontsize=7, va="bottom")
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(k) for k in K_VALUES])
    ax2.set_xlabel("K (step sizes drawn from 1..K, larger K means fewer ties)")
    ax2.set_ylabel("mean persistence over vectors")
    ax2.set_title("Gap closes as ties become rare", fontsize=9)
    ax2.legend(fontsize=7, loc="center right")

    fig.suptitle(f"Weak vs strong persistence, n={N} (toy, synthetic data)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return "matplotlib"


# 5x7 bitmap font: each glyph is 7 rows, 5 bits per row (bit 4 = leftmost pixel).
FONT = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    ".": (0, 0, 0, 0, 0, 0x0C, 0x0C),
    ",": (0, 0, 0, 0, 0x0C, 0x04, 0x08),
    "-": (0, 0, 0, 0x1F, 0, 0, 0),
    "=": (0, 0, 0x1F, 0, 0x1F, 0, 0),
    ">": (0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08),
    "<": (0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    ":": (0, 0x0C, 0x0C, 0, 0x0C, 0x0C, 0),
    "_": (0, 0, 0, 0, 0, 0, 0x1F),
    "/": (0, 0x01, 0x02, 0x04, 0x08, 0x10, 0),
    "+": (0, 0x04, 0x04, 0x1F, 0x04, 0x04, 0),
}


class Canvas:
    """Minimal 8-bit grayscale raster with lines, markers, text and PNG output."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray(b"\xff" * (w * h))

    def dot(self, x, y, g):
        x, y = int(round(x)), int(round(y))
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = g

    def line(self, x0, y0, x1, y1, g=0, dash=0, width=1):
        x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        step = 0
        while True:
            if not dash or (step // dash) % 2 == 0:
                for ox in range(width):
                    for oy in range(width):
                        self.dot(x0 + ox, y0 + oy, g)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
            step += 1

    def poly(self, pts, g, width=1):
        for (a, b), (c, d) in zip(pts, pts[1:] + pts[:1]):
            self.line(a, b, c, d, g, width=width)

    def marker(self, cx, cy, kind, g, r=3):
        if kind == "o":
            self.poly([(cx + r * math.cos(2 * math.pi * j / 16),
                        cy + r * math.sin(2 * math.pi * j / 16)) for j in range(16)], g)
        elif kind == "s":
            self.poly([(cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r)], g)
        elif kind == "^":
            self.poly([(cx, cy - r), (cx + r, cy + r), (cx - r, cy + r)], g)
        elif kind == "v":
            self.poly([(cx, cy + r), (cx + r, cy - r), (cx - r, cy - r)], g)
        elif kind == "D":
            self.poly([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], g)
        elif kind == "x":
            self.line(cx - r, cy - r, cx + r, cy + r, g)
            self.line(cx - r, cy + r, cx + r, cy - r, g)
        elif kind == "*":
            for j in range(8):
                ang = 2 * math.pi * j / 8
                self.line(cx, cy, cx + r * math.cos(ang), cy + r * math.sin(ang), g, width=2)

    def text(self, x, y, s, g=0, scale=1, align="left", vertical=False):
        """Draw text with its top-left at (x, y); vertical text reads bottom to top."""
        s = s.upper()
        length = len(s) * 6 * scale
        offset = {"left": 0, "center": length / 2, "right": length}[align]
        for ci, ch in enumerate(s):
            rows = FONT.get(ch, FONT[" "])
            for ry, bits in enumerate(rows):
                for rx in range(5):
                    if not (bits >> (4 - rx)) & 1:
                        continue
                    for a in range(scale):
                        for b in range(scale):
                            u = ci * 6 * scale + rx * scale + a - offset
                            v = ry * scale + b
                            if vertical:
                                self.dot(x + v, y - u, g)
                            else:
                                self.dot(x + u, y + v, g)

    def save_png(self, path):
        w, h = self.w, self.h
        raw = b"".join(b"\x00" + bytes(self.px[y * w:(y + 1) * w]) for y in range(h))

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw, 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


class Panel:
    """Axes box on a Canvas with a linear data-to-pixel map."""

    def __init__(self, canvas, left, top, width, height, xlim, ylim):
        self.c = canvas
        self.left, self.top, self.width, self.height = left, top, width, height
        self.x0, self.x1 = xlim
        self.y0, self.y1 = ylim

    @property
    def bottom(self):
        return self.top + self.height

    @property
    def right(self):
        return self.left + self.width

    def fx(self, v):
        return self.left + (v - self.x0) / (self.x1 - self.x0) * self.width

    def fy(self, v):
        return self.bottom - (v - self.y0) / (self.y1 - self.y0) * self.height

    def frame(self):
        self.c.poly([(self.left, self.top), (self.right, self.top),
                     (self.right, self.bottom), (self.left, self.bottom)], 0)

    def hline(self, v, g, dash=3):
        y = self.fy(v)
        self.c.line(self.left, y, self.right, y, g, dash=dash)

    def vline(self, v, g, dash=3):
        x = self.fx(v)
        self.c.line(x, self.top, x, self.bottom, g, dash=dash)

    def yticks(self, ticks):
        for t in ticks:
            y = self.fy(t)
            self.c.line(self.left - 4, y, self.left, y, 0)
            self.c.text(self.left - 7, y - 3, f"{t:.2f}", align="right")

    def xticks(self, positions, labels):
        for p, lab in zip(positions, labels):
            x = self.fx(p)
            self.c.line(x, self.bottom, x, self.bottom + 4, 0)
            self.c.text(x, self.bottom + 8, lab, align="center")

    def labels(self, title, xlabel, ylabel):
        cx = self.left + self.width / 2
        self.c.text(cx, self.top - 14, title, align="center")
        self.c.text(cx, self.bottom + 26, xlabel, align="center")
        self.c.text(self.left - 52, self.top + self.height / 2, ylabel,
                    align="center", vertical=True)


def draw_figure_builtin(rows, per_k, refs, path):
    """Same two panels as the matplotlib version, drawn with the standard library only."""
    weak_upper, middle, strong_lower = refs
    grays = [int(round(float(g) * 255)) for g in GRAYS]
    vals = [r["weak"] for r in rows] + [r["strong"] for r in rows] + list(refs)
    lo = math.floor((min(vals) - 0.01) / 0.05) * 0.05
    hi = math.ceil((max(vals) + 0.01) / 0.05) * 0.05
    ticks = [round(lo + 0.05 * i, 2) for i in range(int(round((hi - lo) / 0.05)) + 1)]

    c = Canvas(900, 600)
    c.text(450, 14, f"Weak vs strong persistence, n={N} (toy, synthetic data)",
           scale=2, align="center")

    # Left panel: one point per step-size vector.
    p1 = Panel(c, 90, 70, 330, 430, (lo, hi), (lo, hi))
    p1.vline(weak_upper, 80)
    p1.hline(strong_lower, 80)
    for i, k in enumerate(K_VALUES):
        for r in rows:
            if r["k"] == k:
                c.marker(p1.fx(r["weak"]), p1.fy(r["strong"]), MARKERS[i], grays[i])
    c.marker(p1.fx(middle), p1.fy(middle), "*", 0, r=7)
    p1.frame()
    p1.yticks(ticks)
    p1.xticks(ticks, [f"{t:.2f}" for t in ticks])
    p1.labels("Each point is one step-size vector",
              "weak persistence P(all S_k >= 0)",
              "strong persistence P(all S_k > 0)")
    for i, k in enumerate(K_VALUES):
        y = p1.top + 14 + 14 * i
        c.marker(p1.left + 14, y, MARKERS[i], grays[i])
        c.text(p1.left + 24, y - 3, f"K={k}")
    y = p1.top + 14 + 14 * len(K_VALUES)
    c.marker(p1.left + 14, y, "*", 0, r=5)
    c.text(p1.left + 24, y - 3, "middle value")

    # Right panel: mean weak and strong per K.
    nk = len(K_VALUES)
    p2 = Panel(c, 540, 70, 330, 430, (-0.5, nk - 0.5), (lo, hi))
    for val, name in [(weak_upper, "weak upper"), (middle, "middle"),
                      (strong_lower, "strong lower")]:
        p2.hline(val, 150)
        c.text(p2.right - 4, p2.fy(val) - 10, name, g=90, align="right")
    for key, g, dash, mk in [("weak", 0, 0, "o"), ("strong", 100, 6, "s")]:
        pts = [(p2.fx(i), p2.fy(per_k[k][key])) for i, k in enumerate(K_VALUES)]
        for (a, b), (cc, d) in zip(pts, pts[1:]):
            c.line(a, b, cc, d, g, dash=dash, width=2)
        for a, b in pts:
            c.marker(a, b, mk, g, r=4)
    p2.frame()
    p2.yticks(ticks)
    p2.xticks(list(range(nk)), [str(k) for k in K_VALUES])
    p2.labels("Gap closes as ties become rare",
              "K (step sizes from 1..K, larger K = fewer ties)",
              "mean persistence over vectors")
    lx = p2.right - 110
    for j, (name, g, dash, mk) in enumerate([("mean weak", 0, 0, "o"),
                                             ("mean strong", 100, 6, "s")]):
        y = p2.top + 14 + 14 * j
        c.line(lx, y, lx + 20, y, g, dash=dash, width=2)
        c.marker(lx + 10, y, mk, g, r=4)
        c.text(lx + 26, y - 3, name)

    c.save_png(path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Run the toy sweep, print a summary, and write results."""
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    self_check()
    refs = reference_values(N)
    rows = run_sweep()
    per_k, corr, sd_max_gap = summarize(rows)

    results = {
        "n": N,
        "vectors": len(rows),
        "ref_weak_upper": round(refs[0], 6),
        "ref_middle": round(refs[1], 6),
        "ref_strong_lower": round(refs[2], 6),
        "max_weak": round(max(r["weak"] for r in rows), 6),
        "min_strong": round(min(r["strong"] for r in rows), 6),
        "gap_k1": round(per_k[K_VALUES[0]]["gap"], 6),
        "gap_k40": round(per_k[K_VALUES[-1]]["gap"], 6),
        "sumdist_k40": round(per_k[K_VALUES[-1]]["sumdist"], 4),
        "sumdist_max_gap": rnd(sd_max_gap, 6),
        "tie_gap_corr": rnd(corr, 4),
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    backend = make_figure(rows, per_k, refs, os.path.join(OUT_DIR, "figure.png"))

    print(f"Toy illustration on synthetic data. n={N}, {len(rows)} step-size vectors.")
    print("Self-check passed: fast exact count matches full enumeration of all walks.")
    print("Reference values from the abstract formulas: "
          f"weak upper {refs[0]:.4f}, middle {refs[1]:.4f}, strong lower {refs[2]:.4f}")
    print("  K   mean weak  mean strong  mean gap  share sum-distinct")
    for k in K_VALUES:
        p = per_k[k]
        print(f"{k:3d}   {p['weak']:.4f}     {p['strong']:.4f}      {p['gap']:.4f}    {p['sumdist']:.2f}")
    print(f"Largest weak value seen: {results['max_weak']:.4f}. "
          f"Smallest strong value seen: {results['min_strong']:.4f}.")
    print(f"Sanity check, largest gap among sum-distinct vectors: {fmt(sd_max_gap, '.6f')}")
    print(f"Correlation of log(1 + tie count) with the gap: {fmt(corr, '.3f')}")
    print(f"Figure drawn with: {backend}")
    print(f"Done in {time.time() - t0:.1f} s. Wrote results/results.json and results/figure.png")


if __name__ == "__main__":
    main()
