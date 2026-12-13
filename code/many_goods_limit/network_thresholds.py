"""Section 6 (numerical, floating point): thresholds of the network linear program at p = 6.

A network on a finite set F of positions (0 = the special good) is a nonnegative combination of unit edges
(k, h, b), b in {1/R(h), 1}, with sum f d_kh = 0 (Section 6).  A unit edge contributes (x_h - x_k) u_kh(b) to Kx.
The linear program maximises t subject to sum f = 1, the circulation and (Kx)_g / x_g <= -t for every g != 0;
t > 0 means that a sign-reversing network exists (Lemma 'A sign-reversing direction gives a negative minor').
The threshold in q is found by bisection on [1.12, 1.2] to within 2e-5.  The program prints the thresholds on
geometric grids 0, +-rho^j (j = 0, ..., m-1) and the shares of the flow carried by each kind of edge in one
optimal network.  Floating point (scipy HiGHS): numerical evidence only; no statement rests on it.
Run from the repository root: python3 -I -B code/many_goods_limit/network_thresholds.py"""
import collections
import math

import numpy as np
from scipy.optimize import linprog


def unit_edges(F, p, q):
    E = []
    n = len(F)
    for k in range(n):
        for h in range(n):
            if k == h:
                continue
            R = p if F[h] == 0 else q
            E.append((k, h, 1.0 / R))
            E.append((k, h, 1.0))
    return E


def build(F, p, q):
    n = len(F)
    i0 = F.index(0.0)
    E = unit_edges(F, p, q)
    m = len(E)
    gidx = [g for g in range(n) if g != i0]
    rowof = {g: r for r, g in enumerate(gidx)}
    ur, uc, uv = [], [], []
    er, ec, ev = [], [], []
    for j, (k, h, b) in enumerate(E):
        dx = F[h] - F[k]
        for g, c in ((k, dx * (1 - b)), (h, dx * b)):
            if g != i0 and c != 0.0:
                ur.append(rowof[g])
                uc.append(j)
                uv.append(c / F[g])
        er += [k, h]
        ec += [j, j]
        ev += [-1.0, 1.0]
    Aub = np.zeros((n - 1, m))
    np.add.at(Aub, (ur, uc), uv)
    Aeq = np.zeros((n, m))
    np.add.at(Aeq, (er, ec), ev)
    return E, Aub, Aeq


def solve(F, p, q, return_f=False):
    E, Aub, Aeq = build(F, p, q)
    n = len(F)
    m = len(E)
    c = np.zeros(m + 1)
    c[-1] = -1.0
    A_ub = np.hstack([Aub, np.ones((n - 1, 1))])
    A_eq = np.vstack([np.hstack([Aeq, np.zeros((n, 1))]), np.r_[np.ones(m), 0.0].reshape(1, -1)])
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(n - 1), A_eq=A_eq, b_eq=np.r_[np.zeros(n), 1.0],
                  bounds=[(0, None)] * m + [(None, 1.0)], method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    if return_f:
        return -res.fun, res.x[:m], E
    return -res.fun


def threshold(F, p, lo, hi, tol=2e-5):
    if solve(F, p, hi) <= 1e-10:
        return float("inf")
    if solve(F, p, lo) > 1e-12:
        return None
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if solve(F, p, mid) > 1e-10:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def geo_grid(rho, m):
    pts = [0.0]
    for j in range(m):
        pts += [rho ** j, -rho ** j]
    return sorted(pts)


if __name__ == "__main__":
    p = 6.0
    print("p = 6, q_inf = %.6f, pairwise bound = 1.2" % ((9 - 3 * math.sqrt(5)) / 2))
    for rho, m in [(0.5, 8), (0.5, 11), (0.5, 15), (0.5, 19), (0.7, 19), (0.8, 63)]:
        F = geo_grid(rho, m)
        thr = threshold(F, p, 1.12, 1.2)
        print("goods at 0, +-%.2f^j (j < %d), %3d goods: network threshold %s" %
              (rho, m, len(F), "none below 1.12" if thr is None else "%.5f" % thr), flush=True)
    rho, m, q = 0.8, 63, 1.151
    F = geo_grid(rho, m)
    t, f, E = solve(F, p, q, return_f=True)
    print("optimal network on %d goods (ratio %.2f) at q = %.3f, margin t = %.3e; shares of the flow:" % (len(F), rho, q, t))
    tot = f.sum()
    cls = collections.Counter()
    ratios = collections.Counter()
    for (k, h, b), fv in zip(E, f):
        if fv < 1e-9 * tot:
            continue
        xk, xh = F[k], F[h]
        if xh == 0:
            c = "into good s"
        elif xk == 0:
            c = "out of good s"
        elif xk * xh > 0:
            c = "same side of s, %s" % ("outward" if abs(xh) > abs(xk) else "inward")
        else:
            c = "across s"
            ratios[round(abs(xk) / abs(xh), 4)] += fv
        cls[c] += fv
    for c, v in cls.most_common():
        print("  %-28s %.4f" % (c, v / tot))
    print("  flow across s by ratio |sender|/|receiver| (largest three):",
          [(r, float(round(v / tot, 4))) for r, v in ratios.most_common(3)])
    print("  (t*)^P at p = 6: %.5f" % ((((5 ** 0.5 - 1) / 2) ** 2) ** 5))
