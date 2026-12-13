"""Appendix B: the exact coefficient formulas against the Jacobian lemma.

On 300 random agents (random home good k, bounds R, rational rays Y, certificate Z, C, and positive W, d), the
quadratic forms built from exact_forms.G_coeffs and V_coeffs are compared with sigma^2 F/A and sigma^2 Var_w(y),
where F = z'K_i y + c.T_i with K_i = diag(a) - a a'/A + a T'/A (the Jacobian lemma of the companion paper),
evaluated in floating point.
Run from the repository root: python3 -I -B code/four_goods_near/coefficient_test.py"""
import os
import sys
from fractions import Fraction as Fr

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exact_forms import G_coeffs, V_coeffs  # noqa: E402

rng = np.random.default_rng(7)
n, m = 4, 3
worst = 0.0


def ev(D, W, d):
    return sum(float(v) * W[g] * W[h] * d[j] * d[l] for (g, h, j, l), v in D.items())


for t in range(300):
    k = int(rng.integers(n))
    oth = [x for x in range(n) if x != k]
    R = [Fr(int(rng.integers(1, 700)), 100) for _ in range(n)]
    S = tuple(oth)
    Y = [[Fr(int(rng.integers(-50, 50)), 16) for j in range(m)] for g in range(n)]
    Z = [[Fr(int(rng.integers(-50, 50)), 16) for j in range(m)] for g in range(n)]
    C = [[[Fr(0)] * m for _ in range(m)] for g in range(n)]
    for g in range(n):
        for j in range(m):
            for l in range(j, m):
                C[g][j][l] = C[g][l][j] = Fr(int(rng.integers(-50, 50)), 16)
    D = G_coeffs(Y, Z, C, R, k, S)
    Vd = V_coeffs(Y)
    W = rng.exponential(size=n)
    d = rng.exponential(size=m)
    y = np.array([[float(v) for v in row] for row in Y]) @ d
    z = np.array([[float(v) for v in row] for row in Z]) @ d
    c = np.array([d @ np.array([[float(v) for v in row] for row in C[g]]) @ d for g in range(n)])
    r = np.array([float(v) for v in R])
    r[k] = rng.uniform(0.1, 5)
    e = W * r
    a = e / r
    A = a.sum()
    E = e.sum()
    T = e.copy()
    T[k] -= E
    K = np.diag(a) - np.outer(a, a) / A + np.outer(a, T) / A
    F = z @ K @ y + c @ T
    sig = W.sum()
    lhs, rhs = ev(D, W, d), sig ** 2 * F / A
    worst = max(worst, abs(lhs - rhs) / max(1, abs(lhs)))
    w = W / sig
    var = np.sum(w * y * y) - (w @ y) ** 2
    worst = max(worst, abs(ev(Vd, W, d) - sig ** 2 * var) / max(1, abs(sig ** 2 * var)))
print("largest relative difference over 300 random agents: %.2e" % worst)
print("ALL CHECKS PASSED" if worst < 1e-7 else "SOME CHECK FAILED")
