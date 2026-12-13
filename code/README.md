# Programs

Every program is run from the repository root with Python 3.11:

    python3 -I -B code/<folder>/<name>.py

and prints its results; the saved output of `code/<folder>/<name>.py` is `code/outputs/<name>.txt` (LF line
endings; on Windows compare with `diff --strip-trailing-cr`). Programs marked *exact* use rational arithmetic
(`fractions`) or computer algebra (`sympy`) and certify the statements that the text calls computer-assisted;
programs marked *numerical* are floating point or high-precision numerics and give evidence only. Run times were
measured on a desktop PC (Windows 11, 16 logical cores) while other programs were running, so they are upper
estimates. Requirements: `numpy`, `scipy`, `sympy`, `mpmath` (which program needs which is said below). The
exact checks read only the JSON files in `code/data/` and import no optimization solver. No program writes files.
Programs that use several processes (`multiprocessing`, 4 or 8 workers) say so.

The searches by which the examples and certificates were found (linear and semidefinite programs) are not
included; no statement of the text rests on them. `outputs/lp_threshold_logs.txt` holds the saved logs of the
floating-point linear-programming searches whose values Section 5 quotes; it is not produced by a published
program.

## Data (`code/data/`)

Rationals are written as strings `"num/den"`. The certificate files are gzip-compressed JSON (read with Python's
`gzip` and `json` modules).

- `example_19goods_p6_q1156.json`: the configuration of Proposition 6 (19 goods, bounds (6, 1.156, ...)), one
  entry per agent: home good, mass A (total curvature-weighted spending), shares w, RRA values r. The masses are
  those of the search (printed to seven digits), corrected by an exact least-norm correction so that markets clear
  exactly; realization eps = 10^-10 (see Section 5).
- `example_23goods_p3_q1475.json`, `example_17goods_p4_q13.json`, `example_20goods_p10_q1085.json`: the other
  configurations of Section 5 (realization eps = 10^-7; the stored exact masses clear markets).
- `fourth_good_examples.json`: the three configurations of Appendix A (masses of the search output, printed to six
  digits, corrected by an exact least-norm correction).
- `four_goods_near/staircase.json.gz` (60 bound vectors, 2,687 cells), `box_p6_q1191.json.gz` (176 cells),
  `box_p6_q1188.json.gz` (62 cells): the cell certificates of Appendix B. Per cell: the rays Y and the numerical
  solution x (floats, exact round-trip), eps (rational), and for each of the 32 forms the Gram matrix P as
  integers over 2^36 (upper triangle) and the cross matrices as the integer numerators over 2^40 of their rounded
  LDL' factors.
- `four_goods_bounds/cover_p3.json.gz`, `chart_p3_C1.json.gz` to `chart_p3_C4.json.gz` (p = 3, q = 7479/5000) and
  `cover_p6.json.gz`, `chart_p6_C2.json.gz` to `chart_p6_C4.json.gz` (p = 6, q = 29787/25000): the cell certificates
  of Appendix C (dyadic rationals). Proposition 23 rests on exactly these files.

## bregman_bound (Sections 2 to 4)

- `bregman_identities.py` (exact; sympy; about 35 s). Formula (F) from the flow form and the
  equality of the flow form with the Jacobian formula of the companion paper (n = 4, every home good); the identity
  D(a,b) + D(b,a) = (a - b)(phi(a) - phi(b)); Lemma 2 (special good); the expressions N, M and the identities in
  the proof of Lemma 3 for p = 5/2, 3, 4, 6, 10; the reduction of the inequality of the abstract to h(q - 1) and
  the derivatives of h used in Lemma 3 and Remark 3.
- `kappa_values.py` (numerical, 50-digit mpmath; exact values with sympy; about 2 minutes). kappa(p) and
  q_inf(p) from the cosh equation, compared with a direct minimization of N/M and a brute-force minimum of
  D(a,1)/D(1,a); Table 1; the exact values at p = 4, 6; t* and (t*)^P; the radical value at p = 3 recorded from
  Nilsson and Giselsson (2025); (p - 1) kappa at large p; monotonicity on a grid; the two roots of h and the
  equivalence of the inequality of the abstract with q <= q_inf on a grid; the numbers of Section 7 and
  Appendices B and C derived from q_inf and the certified bounds.

## finitely_many_goods (Section 5)

- `check_many_good_examples.py` (exact; standard library; about 7 minutes). The four
  configurations of Section 5: positivity, bounds, ownership, exact market clearing, K from the Jacobian formula
  of the companion paper (not the flow form), zero row and column sums, det K-hat < 0 for three numeraires
  (fraction-free elimination); for the 19-good example also the configuration with every RRA on goods other than
  the special good multiplied by 1 - 10^-6 at fixed expenditures.

## many_goods_limit (Section 6)

- `network_thresholds.py` (numerical; numpy, scipy; about 2 minutes). The network linear program of
  Section 6 at p = 6: thresholds on geometric grids (ratios 1/2, 0.7, 0.8; 17 to 127 goods) and the shares of the
  flow by kind of edge in an optimal network on 127 goods.

## fourth_good (Appendix A)

- `check_fourth_good_examples.py` (exact; standard library; under a second). Proposition 18: the three
  configurations, with the same checks as above and det K-hat for all four numeraires.
- `margin_scan.py` (numerical; numpy, scipy; 8 processes; about 8 minutes), with the module `margin_lp.py`
  (the cutting-plane certificate linear program for one direction). Table 2: minimum margin over grids of
  directions for each (p, r).

## four_goods_near (Appendix B)

- `check_staircase.py` (exact; numpy for the rays; 4 processes; about 100 minutes). Proposition 19(a):
  staircase conditions, cell covering of the two direction cones for every point, and the exact check of all
  2,687 cell certificates. Option `--sample K` checks K random cells per point.
- `check_box.py` (exact; 4 processes; about 8 minutes). Proposition 19(b) (176 cells) and the 62-cell box at
  q = 1.188 quoted in the remark on cost.
- `perturbation_test.py` (exact; about 35 s). The check rejects an altered certificate, a larger p
  or q and an inflated eps.
- `coefficient_test.py` (floating point; about 10 s). The exact coefficient formulas against the
  Jacobian formula on 300 random agents.
- Modules: `cell_check.py` (the exact check of one cell and the covering test), `exact_forms.py` (exact coefficients
  of the forms G_{k,S} and V).

## four_goods_bounds (Appendix C)

- `check_cover.py` (exact; standard library; 4 processes, option `--procs N`). Proposition 23: partition of the
  normal-form triangles and of every chart, the exact Bernstein and copositivity check of the cells, coverage of the
  uncertified leaves by the charts; prints the cells with the smallest margins. `check_cover.py p6` checks all 1,118
  cells at p = 6 (about 60 minutes; saved output `outputs/check_cover_p6.txt`). `check_cover.py p3` checks all
  5,394 cells at p = 3 (saved output `outputs/check_cover_p3.txt`, run with `--procs 8`, about 90 minutes).
  `--sample K` checks all chart cells and K random triangle cells only.
- `form_identities.py` (exact; sympy; about 1 minute). Formula (F) and the multi-affine interpolation
  identity for the 32 vertex forms, symbolically.
- `rejection_test.py` (exact; 4 processes; about 65 minutes). Controls: sampled certificates fail at the
  pairwise bound q = 3/2 (p = 3) and q = 6/5 (p = 6) and pass at the certified q; at p = 6 and q = 1.1914903
  some cells fail.
- Modules: `vertex_forms.py` (the 32 forms), `bernstein.py` (exact Bernstein polynomials), `cell_certificate.py`
  (exact Bernstein coefficient matrices of a cell certificate), `bernstein_check.py` (the exact check of one cell),
  `charts.py` (the blow-up charts), `cells.py` (normal-form cells and the 2x2 copositivity test).

## Scope

The proofs in the text establish the results; these programs check the computed statements.
