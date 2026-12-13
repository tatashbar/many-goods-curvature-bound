"""The 32 vertex forms of the certificate of Appendix C (four goods; goods ordered s, 1, 2, 3).

For a direction y, a certificate (z, c), a home good k and the set S of goods bought at the RRA bound
(r_m = R_m for m in S, r_m = 0 for m outside S and m != k), the per-agent form of the flow form of the
Jacobian, homogenised on the simplex, is
   G_{k,S}(w) = sum_g w_g z_g y_g (sum w) - (z.w)(y.w)
                - sum_{m in S} R_m w_m [ (z.w)(y_k - y_m) + (c_k - c_m)(sum w) ],
returned by gform as a symmetric 4x4 matrix M with w'Mw = G_{k,S}(w).  PAIRS lists the 32 pairs (k, S).
gform works with Fractions; with Fraction inputs every entry is a Fraction."""
import itertools
from fractions import Fraction as Fr

N = 4
PAIRS = []
for k in range(N):
    others = [m for m in range(N) if m != k]
    for bits in itertools.product([0, 1], repeat=N - 1):
        PAIRS.append((k, tuple(m for m, b in zip(others, bits) if b)))

HALF = Fr(1, 2)


def _sym(a, b):
    # symmetrised outer product; multiplying by Fraction(1, 2) keeps integer inputs exact
    n = len(a)
    return [[(a[i] * b[j] + a[j] * b[i]) * HALF for j in range(n)] for i in range(n)]


def gform(R, y, z, c, k, S, one=1):
    """The matrix of G_{k,S} (list of lists).  'one' multiplies the c-terms (1 in every use here)."""
    n = N
    ones = [1] * n
    zy = [z[g] * y[g] for g in range(n)]
    A = _sym(ones, zy)
    B = _sym(z, y)
    M = [[A[i][j] - B[i][j] for j in range(n)] for i in range(n)]
    for m in S:
        em = [1 if g == m else 0 for g in range(n)]
        Cz = _sym(em, z)
        C1 = _sym(em, ones)
        f1 = R[m] * (y[k] - y[m])
        f2 = R[m] * (c[k] - c[m]) * one
        for i in range(n):
            for j in range(n):
                M[i][j] -= f1 * Cz[i][j] + f2 * C1[i][j]
    return M
