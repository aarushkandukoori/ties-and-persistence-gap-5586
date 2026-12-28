# Tied step sizes and the weak/strong persistence gap

A follow-up to the toy in `src/`. Same model: fix positive step sizes, put equal weight on every ordering and
every sign pattern, and compare

* weak persistence, P(S_1, ..., S_n >= 0)
* strong persistence, P(S_1, ..., S_n > 0)
* the gap, weak minus strong

against the bounds in Iľkovič and Yan, Extremal persistence probabilities of exchangeable sign-invariant random
variables (arXiv:2609.05586). All values are exact counts, not samples (exact fractions for small n,
the same recursion in float64 for large n).

Two-page note with the full write-up: [note/tied-sequences-note.pdf](note/tied-sequences-note.pdf)

![figure](figure.png)

Short narrated demo: [![demo](demo-preview.gif)](https://aarushkandukoori.github.io/ties-and-persistence-gap-5586/tied-sequences-demo.html)

## What it found

- Distinct subset sums give a gap of exactly 0, and any tie gives a gap above 0. This has a two-line proof
  (in the note), and it held in every one of 268913 vectors checked (every multiset or set of 4 to 8 small
  step sizes). Every sum-distinct vector had weak = strong = C(2n, n) / 4^n exactly.
- When ties exist, the gap rises with the number of tied subset-sum pairs (rank correlation 0.50 to 0.83
  across the grids), but the count does not fix it.
- For 1, 1, 1, 2, 2, 2: weak 33/128, strong 25/128, gap 1/16. For six equal steps the gap is 5/32.
- For these repeated sequences the gap shrinks like n^(-1/2). sqrt(n) times the gap settles at 0.3989 for all ones, 0.2409 for
  1^k 2^k, 0.1841 for 1^k 3^k (n = 1600) and 0.1728 for 1^k 2^k 3^k (n = 270). These match the limits for an
  i.i.d. walk with the same mix of step sizes; for 1^k 2^k that limit is (3 sqrt 5 - 5) / (4 sqrt pi).
  That match is numerical only.
- No value broke the paper's bounds.

## Run

    pip install numpy matplotlib
    python3 tied-sequences/run_all.py

About three minutes on a laptop. Writes `results/part1_summary.json`, `results/part1_vectors.csv.gz`
(every vector checked), `results/part2_families.json`, `results/part2_table.csv` and `figure.png`.
`results/run_log.txt` is the printed output of the saved run. `python3 tied-sequences/run_all.py --figure-only`
redraws the figure from the saved results.

`persist.py` holds the counters: an exact one in Python integers (checked against listing every walk for
small n) and the same recursion in float64 for large n (agrees with the exact one to about 1e-16 at n = 30 to 40).

Made by Aarush Kandukoori
