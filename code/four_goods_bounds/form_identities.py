"""Appendix C: symbolic check (sympy) of the two identities used in the reduction to vertex forms.

1. vertex_forms.gform encodes formula (F): for an agent endowed with good k only, with symbolic positive
   expenditures e_g and RRA values r_g and symbolic y, z, c,
      (z'K_i y + c.T_i)/A_i  ==  w' G(r; S = all goods but k) w,   w = a/A,  a_g = e_g/r_g,
   where K_i = diag(a) - a a'/A + a T'/A (the Jacobian lemma of the companion paper) and T = e - E delta_k.
2. Multi-affine interpolation: gform(r, all) = sum_S lambda_S(r) gform(R, S),
   lambda_S(r) = prod_{m in S} r_m/R_m prod_{m not in S, m != k} (1 - r_m/R_m).
Run from the repository root: python3 -I -B code/four_goods_bounds/form_identities.py"""
import itertools
import os
import sys

import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vertex_forms import gform, N  # noqa: E402

ok = True
for k in range(N):
    e = sp.symbols('e0:4', positive=True)
    r = sp.symbols('r0:4', positive=True)
    y = sp.symbols('y0:4')
    z = sp.symbols('z0:4')
    c = sp.symbols('c0:4')
    a = [e[g] / r[g] for g in range(N)]
    A = sum(a)
    E = sum(e)
    T = [e[g] - (E if g == k else 0) for g in range(N)]
    K = sp.Matrix(N, N, lambda i, j: (a[i] if i == j else 0) - a[i] * a[j] / A + a[i] * T[j] / A)
    F = (sp.Matrix([z]) * K * sp.Matrix(y))[0] + sum(c[g] * T[g] for g in range(N))
    S = tuple(m for m in range(N) if m != k)
    M = sp.Matrix(gform(list(r), list(y), list(z), list(c), k, S))
    w = sp.Matrix([ai / A for ai in a])
    G = (w.T * M * w)[0]
    d = sp.simplify(sp.together(F / A - G))
    print("formula (F), home good", k, ": difference", d)
    ok &= (d == 0)
R = sp.symbols('R0:4', positive=True)
r = sp.symbols('r0:4', positive=True)
y = sp.symbols('y0:4')
z = sp.symbols('z0:4')
c = sp.symbols('c0:4')
for k in range(N):
    others = [m for m in range(N) if m != k]
    lhs = sp.Matrix(gform(list(r), list(y), list(z), list(c), k, tuple(others)))
    rhs = sp.zeros(N, N)
    for bits in itertools.product([0, 1], repeat=N - 1):
        Sset = tuple(m for m, b in zip(others, bits) if b)
        lam = sp.Integer(1)
        for m, b in zip(others, bits):
            lam *= (r[m] / R[m]) if b else (1 - r[m] / R[m])
        rhs += lam * sp.Matrix(gform(list(R), list(y), list(z), list(c), k, Sset))
    dd = sp.simplify(lhs - rhs)
    print("interpolation identity, home good", k, ":", dd == sp.zeros(N, N))
    ok &= dd == sp.zeros(N, N)
print("ALL SYMBOLIC IDENTITIES HOLD" if ok else "SYMBOLIC CHECK FAILED")
