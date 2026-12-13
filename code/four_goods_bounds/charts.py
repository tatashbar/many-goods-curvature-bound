"""Blow-up charts at the singular corner directions (Appendix C).
Each chart maps (rho, sigma) in [0, rho_max] x [0, 1] to a direction y (goods ordered s,1,2,3), with y
quadratic (bilinear) in (rho, sigma), and to the normal-form coordinates (domain D1 or D2):
  C1 (D1, near delta_s = (1,0,0,0)):   (a,b) = (rho, rho*sigma),        y = (1, a, b, 0)
  C2 (D1, near (1,1,1,0)):             (a,b) = (1-rho*sigma, 1-rho),     y = (1, a, b, 0)
  C3 (D2, near (0,1,0,0)):             (t,u) = (rho, rho*sigma),        y = (t, 1, u, 0)
  C4 (D2, near (1,1,1,0)):             (t,u) = (1-rho*sigma, 1-rho),     y = (t, 1, u, 0)
Image of the chart rectangle: C1 {0<=b<=a<=rho_max}, C2 {1-rho_max<=b<=a<=1},
C3 {0<=u<=t<=rho_max}, C4 {1-rho_max<=u<=t<=1}  (surjective; rho = 0 is the corner itself)."""
from fractions import Fraction as Fr

ONE, ZERO = Fr(1), Fr(0)


def ab(chart, P):
    rho, sig = P
    if chart in ('C1', 'C3'):
        return (rho, rho * sig)
    return (1 - rho * sig, 1 - rho)


def ydir(chart, P):
    a, b = ab(chart, P)
    if chart in ('C1', 'C2'):
        return [ONE, a, b, ZERO]
    return [a, ONE, b, ZERO]


def dom(chart):
    return 'D1' if chart in ('C1', 'C2') else 'D2'


def in_image(chart, rho_max, pt):
    """exact test that a normal-form point (x,y) of dom(chart) lies in the chart image"""
    x, y = pt
    if chart in ('C1', 'C3'):
        return 0 <= y <= x <= rho_max
    return 1 - rho_max <= y <= x <= 1


def mid(P, Q):
    return ((P[0] + Q[0]) / 2, (P[1] + Q[1]) / 2)


def children(T):
    v0, v1, v2 = T
    m01, m02, m12 = mid(v0, v1), mid(v0, v2), mid(v1, v2)
    return [(v0, m01, m02), (m01, v1, m12), (m02, m12, v2), (m01, m12, m02)]


def roots(rho_max):
    r = Fr(rho_max)
    return [((ZERO, ZERO), (r, ZERO), (ZERO, ONE)), ((r, ZERO), (r, ONE), (ZERO, ONE))]


def tri(rho_max, root, path):
    T = roots(rho_max)[root]
    for i in path:
        T = children(T)[i]
    return T
