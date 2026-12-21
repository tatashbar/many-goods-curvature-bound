# Uniqueness of Equilibrium with Many Goods and One Highly Curved Good: An Explicit Curvature Bound from Bregman Divergences

Tohid Atashbar. Version v1.0, 13 December 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.25167256 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.25167257 .

## What this is

A text in general equilibrium theory (`paper/many_goods_uniqueness.pdf`, with its LaTeX source
`paper/many_goods_uniqueness.tex`) and the programs that check its computed statements, with their data and saved
outputs.

- `paper/`: the text and its source.
- `code/`: Python programs, the exact data of the examples and the certificate files (`code/data/`, JSON) and
  `code/README.md`, which describes every program.
- `code/outputs/`: the saved output of each program.

It continues Atashbar (2026), "Curvature bounds for unique equilibrium with separable utilities: a uniform bound
of two and sharp frontiers for two and three goods", doi:10.5281/zenodo.25142996 (the companion paper).

## The question

In a pure-exchange economy every consumer has an additively separable utility whose components satisfy the Inada
condition. One good has components with relative risk aversion (RRA) at most p > 2, every other good components
with RRA at most q. With two or three goods the equilibrium is unique for all such economies exactly when
1/p + 1/q >= 1 (the companion paper), but with four goods this pairwise condition is no longer sufficient. Which
bound q works for every number of goods, and is it the best one?

## Results and their status

1. Bregman certificate (Theorem 1). A direction-dependent certificate for the Jacobian built from a convex potential
   Phi: every equilibrium configuration is nonsingular if each good passes one inequality between the two Bregman
   divergences of Phi. Proved.
2. Many goods (Theorem 4, Corollary 5, Lemma 3). If the RRA on one good is at most p and on every other good at most
   q_inf(p) = 1 + kappa(p), every equilibrium is regular with index +1 and unique, for every number of goods and
   agents. kappa(p) is the symmetry coefficient of Phi = |x|^p'/p', p' = p/(p - 1): kappa = exp(-(p - 2)v) with
   cosh((p - 1)v) = (p - 1) cosh v; equivalently 1/p + 1/q - 1 >= (1/q - 1/p)(q - 1)^(p/(p-2)) for q in
   [1, p/(p - 1)]. Examples: q_inf(4) = 3 - sqrt 3, q_inf(6) = (9 - 3 sqrt 5)/2. With s as numeraire the reduced
   Jacobian is a P-matrix. Proved.
3. Sharpness in the limit (Theorem 16, Proposition 17). For every q > q_inf(p) some economy with finitely many goods
   and these bounds has at least three equilibria; the frontier defined by index +1 and the frontier defined by
   uniqueness are nonincreasing in the number of goods and converge to q_inf(p). Proved (duality, compactness and a
   scaling fixed point).
4. Examples (Proposition 6 and Section 5). Equilibrium configurations of index -1 with 19 goods and bounds
   (6, 1.156, ...), 23 goods (3, 1.475, ...), 17 goods (4, 1.3, ...) and 20 goods (10, 1.085, ...).
   Computer-assisted (exact rational arithmetic). Linear-programming thresholds quoted in Section 5 and the
   network thresholds of Section 6 are floating-point values only.
5. A fourth good (Appendix A, Proposition 18). Exact examples at p = 9 and p = 10 in which a fourth good with RRA
   bound 0.01 or 0.001 creates an equilibrium of index -1 next to three goods near the three-good frontier.
   Computer-assisted (exact). The estimates for p = 3 to 8 are numerical only.
6. Four goods near the pairwise frontier (Appendix B, Proposition 19). Uniqueness for 2 < R_s <= 3.7564 with
   R_h <= 0.99 R_s/(R_s - 1), and for bounds (6, 1.191, 1.191, 1.191). Computer-assisted (exact rational check of
   2,687 + 176 cell certificates).
7. The four-good frontier at p = 3 and p = 6 (Appendix C, Propositions 21 and 23). Uniqueness for bounds
   (3, 1.4958, ...) and (6, 1.19148, ...): computer-assisted (exact rational check of 5,394 and 1,118 cells).
   With the companion paper's certified upper bounds, 1.4958 <= q_4(3) < 1.4959073158 and
   1.19148 <= q_4(6) < 1.1914902009.

## What is known and is used as such

The companion paper (Atashbar, 2026) proves the flow form of the Jacobian, the uniform bound 2, the one-unrestricted-
good theorem, the pairwise frontier for two and three goods, its failure with four goods and the certified
four-good upper bounds used here; they are quoted, not reproved. The constant kappa(p) is the symmetry coefficient
of a Bregman divergence (Bauschke, Bolte and Teboulle, 2017); for power functions its values at p = 3, 4, 6, 8, 10,
the bound kappa(p) > 1/(2p) and the asymptotics kappa(p) ~ 1/(2p) are due to Nilsson and Giselsson (2025,
arXiv:2504.18296). The certificate is a bound on a logarithmic norm of the reduced Jacobian. For CES utilities with
RRA in (1, 2], Codenotti, McCune, Penumatcha and Varadarajan (2005) showed that the set of equilibria is connected.
This text adds the agent-by-agent Bregman certificate for the index of every equilibrium, the cosh form of the
equation for kappa, the many-goods bound with its sharpness in the limit, and the four-good results.

## Limits

- Utilities are additively separable and satisfy the Inada condition; the bounds are common to all agents, and only
  one good may exceed the many-goods bound.
- The frontier for a fixed number n >= 4 of goods is open, except the brackets at p = 3 and p = 6 for n = 4; the
  number of goods needed in the limit theorem is only shown to exist.
- The four-good condition of Appendix B is open for 3.7564 < R_s < 5.926 and 6 < R_s < 44.9; the curvature a
  fourth good can carry (Appendix A) is estimated numerically only.
- The programs check the computed statements; the proofs establish the results. The checks share the limits of
  AI-assisted checking. The results have not yet been peer reviewed.

## How to check

Run every command from the repository root on Python 3.11; `code/README.md` gives the command, run time and
requirements of each program (numpy, scipy, sympy, mpmath). The saved outputs are in `code/outputs/`, with LF line
endings; on Windows compare with `diff --strip-trailing-cr`.

- Sections 2 to 4: `python3 -I -B code/bregman_bound/bregman_identities.py` and
  `python3 -I -B code/bregman_bound/kappa_values.py`.
- Section 5: `python3 -I -B code/finitely_many_goods/check_many_good_examples.py`.
- Section 6: `python3 -I -B code/many_goods_limit/network_thresholds.py`.
- Appendix A: `python3 -I -B code/fourth_good/check_fourth_good_examples.py` and
  `python3 -I -B code/fourth_good/margin_scan.py`.
- Appendix B: `python3 -I -B code/four_goods_near/check_staircase.py`, `python3 -I -B code/four_goods_near/check_box.py`,
  `python3 -I -B code/four_goods_near/perturbation_test.py` and `python3 -I -B code/four_goods_near/coefficient_test.py`.
- Appendix C: `python3 -I -B code/four_goods_bounds/check_cover.py p6` and `... check_cover.py p3` (all cells; on the machine used, about one hour at p = 6
  with four processes and one and a half hours at p = 3 with eight), `python3 -I -B code/four_goods_bounds/form_identities.py` and
  `python3 -I -B code/four_goods_bounds/rejection_test.py`.

The repository is about 16 MB, almost all of it the compressed certificate files of Appendices B and C.

To build the text, run `pdflatex many_goods_uniqueness.tex` three times in `paper/`. The reference list is written
out in the source, so no bibliography program is needed.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of Claude Fable 5.2 (Anthropic) inside
his own AI modeling tool, Economic Modeling Studio ("The Studio"),
https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance. The
author chose the problem, directed the work at each stage, decided which results to pursue and set the standards of
verification. Under that direction the theorems, the certificates, the examples and the first version of the text
and programs were obtained with Claude Fable 5.2; separate checks, also made with Claude Fable 5.2, covered the
proofs, the programs, the exact data and the credits to earlier work, and led to corrections (corrected
credits to earlier work, including the identification of the constant kappa(p) as a known symmetry coefficient and
the logarithmic-norm reading of the certificate; corrected cross-references to the companion paper; proofs that the
frontier equation has a single relevant root, of the shape of the bound and of the convergence of the uniqueness
frontier; claims and numbers in the appendices cut back to what the exact examples and saved outputs show, with the
companion paper's upper bounds credited to it; and the exact data of the examples as JSON files with programs that
check them). The author has read the statements of the results and followed the overall structure of the proofs, but
has not checked every argument line by line. The line-by-line verification was delegated to separate AI-assisted
checks of the arguments, with corrections where needed. The author is responsible for the content and for any
errors. The results have not yet been peer reviewed. See the section of that name in the paper.

## Licence

Text, saved outputs, data and documentation: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *Uniqueness of Equilibrium with Many Goods and One Highly Curved Good: An Explicit Curvature Bound from Bregman Divergences.* Version 1.0, 13 December 2026. https://doi.org/10.5281/zenodo.25167256 (all versions); https://github.com/tatashbar/many-goods-curvature-bound.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
