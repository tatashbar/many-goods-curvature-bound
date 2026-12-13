"""Appendix A (numerical, floating point): the certificate linear program for one direction y.

t*(y) = max t subject to G_{k,r}(w; z, c) >= t N_{k,r}(w) for every home good k, every RRA vector r with r_m in
{0, R_m} (r_k irrelevant) and every w in the simplex, with |z_g| <= 5, |c_g| <= 20, c_0 = 0 and
z_argmax(y) - z_argmin(y) = 1.  Here G is formula (F) of Section 2 (the per-agent value z'K_i y + c.T_i divided
by A_i) and N_{k,r}(w) = (1.w)(w.y^2) - (w.y)^2 + (1.w) sum_m r_m w_m (y_k - y_m)^2 is a margin form.
The semi-infinite program is solved by cutting planes: a linear program (scipy HiGHS) on finitely many w, and
an oracle that minimises each quadratic form over the simplex by enumerating supports (KKT systems).
t* < 0 means that no certificate of this form exists in direction y; with the cutting planes this indicates a
singular equilibrium configuration with these bounds.  Floating point: numerical evidence only."""
import itertools

import numpy as np
from scipy.optimize import linprog


def all_types(R):
    n = len(R); out = []
    for k in range(n):
        others = [m for m in range(n) if m != k]
        for S in itertools.product([0, 1], repeat=n - 1):
            r = np.zeros(n)
            for m, s in zip(others, S): r[m] = R[m] * s
            out.append((k, r))
    return out


def row(w, y, r, k):
    """coefficients of F(w) in (z, c): F = a.z + b.c"""
    n = len(y)
    zw = w  # dz of (z.w)
    # F = sum w_g z_g y_g - (z.w)(y.w) - (z.w) * sum_m r_m w_m (y_k - y_m) - sum_m r_m w_m (c_k - c_m)
    s1 = np.sum(r * w * (y[k] - y))
    az = w * y - w * (y @ w) - w * s1
    bc = r * w
    bc[k] -= np.sum(r * w)
    return az, bc


def build_supports(n):
    out = {}
    for m in range(1, n + 1):
        out[m] = np.array(list(itertools.combinations(range(n), m)))
    return out


def mats(z, c, t, y, types):
    n = len(y); one = np.ones(n); Ms = []
    for k, r in types:
        d = r * (y[k] - y)
        B = np.outer(z * y, one) - np.outer(z, y) - np.outer(d, z) - np.outer(r * (c[k] - c), one)
        d2 = r * (y[k] - y) ** 2
        N = np.outer(y * y, one) - np.outer(y, y) + np.outer(d2, one)
        B = B - t * N
        Ms.append((B + B.T) / 2)
    return np.array(Ms)


def batch_min(Ms, SUP):
    """Ms: (P,n,n). returns vals (P,), ws (P,n)"""
    P, n, _ = Ms.shape
    best = np.full(P, np.inf); bw = np.zeros((P, n))
    for m, Js in SUP.items():
        # Ms[:, J][:, :, J] for each J
        for J in Js:
            MJ = Ms[:, J][:, :, J]
            Aug = np.zeros((P, m + 1, m + 1)); Aug[:, :m, :m] = MJ; Aug[:, :m, m] = -1; Aug[:, m, :m] = 1
            rhs = np.zeros((P, m + 1)); rhs[:, m] = 1
            det = np.linalg.det(Aug)
            ok = np.abs(det) > 1e-14
            sol = np.zeros((P, m + 1))
            if ok.any(): sol[ok] = np.linalg.solve(Aug[ok], rhs[ok][..., None])[..., 0]
            wJ = sol[:, :m]
            feas = ok & np.all(wJ >= -1e-12, axis=1)
            w = np.zeros((P, n)); w[:, J] = np.maximum(wJ, 0)
            s = w.sum(1); s[s == 0] = 1; w = w / s[:, None]
            v = np.einsum('pi,pij,pj->p', w, Ms, w)
            upd = feas & (v < best)
            best[upd] = v[upd]; bw[upd] = w[upd]
    return best, bw


def tstar(y, R, C=20.0, ZB=5.0, maxit=300, tol=1e-11, extra=(), norm=True, retmeta=False):
    y = np.asarray(y, float); R = np.asarray(R, float); n = len(y)
    types = all_types(R); SUP = build_supports(n)
    base = []
    for g in range(n):
        e = np.zeros(n); e[g] = 1; base.append(e)
    for g, h in itertools.combinations(range(n), 2):
        for s in (0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98):
            e = np.zeros(n); e[g] = s; e[h] = 1 - s; base.append(e)
    rows = []; meta = []
    def addrow(ti, w):
        k, r = types[ti]; meta.append((k, r.copy(), w.copy()))
        az, bc = row(w, y, r, k)
        N = w.sum() * (w @ (y * y)) - (w @ y) ** 2 + w.sum() * np.sum(r * w * (y[k] - y) ** 2)
        rows.append(np.concatenate([-az, -bc, [N]]))
    for ti in range(len(types)):
        for w in base: addrow(ti, w)
    obj = np.zeros(2 * n + 1); obj[-1] = -1
    if norm:
        bounds = [(-ZB, ZB)] * n + [(0, 0)] + [(-C, C)] * (n - 1) + [(None, 10)]
        Aeq = np.zeros((1, 2 * n + 1)); Aeq[0, np.argmax(y)] = 1; Aeq[0, np.argmin(y)] = -1; beq = [1.0]
    else:
        bounds = [(-1, 1)] * n + [(0, 0)] + [(-C, C)] * (n - 1) + [(None, 10)]; Aeq = None; beq = None
    for it in range(maxit):
        A = np.array(rows)
        res = linprog(obj, A_ub=A, b_ub=np.zeros(len(A)), A_eq=Aeq, b_eq=beq, bounds=bounds, method='highs')
        x = res.x; z, c, t = x[:n], x[n:2 * n], x[-1]
        vals, ws = batch_min(mats(z, c, t, y, types), SUP)
        bad = np.where(vals < -tol)[0]
        if len(bad) == 0: return (t, z, c, meta) if retmeta else (t, z, c)
        for ti in bad: addrow(ti, ws[ti])
    return (t, z, c, meta) if retmeta else (t, z, c)
