"""Bernstein polynomials on a triangle in exact arithmetic (Fractions): a polynomial of degree d is a pair
(d, {alpha: coefficient}) over the multi-indices alpha with |alpha| = d.  multi lists the multi-indices, mc is
the multinomial coefficient, bmul multiplies, belev raises the degree, badd adds, bscal scales, unit is a basis
polynomial; ladd and lmulp act on polynomials that are linear in the certificate variables
(dicts variable -> polynomial)."""
import itertools
from fractions import Fraction as Fr
from math import factorial


def multi(d, m=3):
    return [a for a in itertools.product(range(d + 1), repeat=m) if sum(a) == d]


def mc(d, a):  # multinomial d!/a!
    r = factorial(d)
    for x in a:
        r //= factorial(x)
    return r


def bmul(p, q):
    dp, P = p; dq, Q = q; d = dp + dq; out = {}
    for a, x in P.items():
        if x == 0: continue
        for b, y in Q.items():
            if y == 0: continue
            g = tuple(i + j for i, j in zip(a, b))
            out[g] = out.get(g, 0) + x * y * Fr(mc(dp, a) * mc(dq, b), mc(d, g))
    for g in multi(d):
        out.setdefault(g, 0)
    return (d, out)


def belev(p, d):
    dp, P = p
    while dp < d:
        out = {}
        for a in multi(dp + 1):
            s = 0
            for j in range(3):
                if a[j] > 0:
                    b = tuple(a[i] - (i == j) for i in range(3))
                    s += Fr(a[j], dp + 1) * P[b]
            out[a] = s
        P, dp = out, dp + 1
    return (dp, P)


def badd(p, q, sq=1):
    d = max(p[0], q[0]); p = belev(p, d); q = belev(q, d)
    return (d, {a: p[1][a] + sq * q[1][a] for a in p[1]})


def bscal(s, p):
    return (p[0], {a: s * x for a, x in p[1].items()})


def unit(d, a):
    return (d, {b: (1 if b == a else 0) for b in multi(d)})


def ladd(A, B, sb=1):
    out = dict(A)
    for k, p in B.items():
        out[k] = badd(out[k], p, sb) if k in out else bscal(sb, p)
    return out


def lmulp(A, p):
    return {k: bmul(q, p) for k, q in A.items()}
