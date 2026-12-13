"""Normal-form cells of Appendix C and the 2x2 copositivity test.

Domains (goods ordered s, 1, 2, 3):
  D1: y = (1, a, b, 0), 1 >= a >= b >= 0, root triangle (a, b) in {(0,0), (1,0), (1,1)};
  D2: y = (t, 1, u, 0), 0 <= u <= t <= 1, root triangle (t, u) in {(0,0), (1,0), (1,1)}.
A cell is reached from the root triangle by a path of midpoint subdivisions (children 0..3).
cop2(a, b, d) is copositivity of the 2x2 matrix [[a, b], [b, d]]: a, d >= 0 and (b >= 0 or b^2 <= a d).
EDGES lists the six pairs of goods (the six 2x2 principal submatrices of a 4x4 matrix)."""
import itertools
from fractions import Fraction as Fr

N = 4
EDGES = list(itertools.combinations(range(N), 2))
ROOT = [(Fr(0), Fr(0)), (Fr(1), Fr(0)), (Fr(1), Fr(1))]


def cop2(a, b, d):
    if a < 0 or d < 0:
        return False
    return b >= 0 or b * b <= a * d


def emb(dom, pt):
    a, b = pt
    return [Fr(1), a, b, Fr(0)] if dom == 'D1' else [a, Fr(1), b, Fr(0)]


def mid(P, Q):
    return ((P[0] + Q[0]) / 2, (P[1] + Q[1]) / 2)


def children(T):
    v0, v1, v2 = T
    m01, m02, m12 = mid(v0, v1), mid(v0, v2), mid(v1, v2)
    return [(v0, m01, m02), (m01, v1, m12), (m02, m12, v2), (m01, m12, m02)]


def tri(path):
    T = tuple(ROOT)
    for i in path:
        T = children(T)[i]
    return T
