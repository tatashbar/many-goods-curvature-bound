"""Exact check of one cell certificate of Appendix B, and the cell covering of the two direction cones.

A cell is a simplicial cone y = Y d, d >= 0, with dyadic rays Y (4 x 3).  The certificate gives the numerical
solution x of the semidefinite search (z = Z d, c_g = d'C_g d, c_c = 0), eps_exact, and per pair (k, S) the
Gram matrix P (rounded to multiples of 2^-36) on the pairs idx = (ray, good) and the cross matrices W'Pc W
(stored as their exact rounded LDL' factors, entries multiples of 2^-40).  The check, in exact rational
arithmetic:
  1. rounds x to multiples of 2^-36 and projects it exactly (least-norm correction) onto the constraints that
     the search met with equality (|residual| < 1e-8 in floating point) and onto the tie equalities;
  2. for each of the 32 pairs (k, S): forms G_{k,S} - eps V exactly (exact_forms.G_coeffs, V_coeffs),
     subtracts the cross terms, absorbs exactly into P the small residuals of the monomials that P covers,
     checks that P is positive definite (exact pivots) and that every remaining coefficient N is >= 0.
Then G_{k,S} - eps V = (d o W)'P(d o W) + sum_{j<l} d_j d_l W'Pc W + N >= 0 for d >= 0, W >= 0.
Floating point is used only to decide which constraints are treated as tight; every conclusion is exact."""
from fractions import Fraction as Fr

import numpy as np

from exact_forms import fr, types, keys, addmono, G_coeffs, V_coeffs, is_pd, cross_coef

TOL = 1e-8
D36 = 2 ** 36
D40 = 2 ** 40


def nvars(n, m):
    return n * m + (n - 1) * m * (m + 1) // 2


def unpack(xq, n, m):
    Z = [[xq[g * m + j] for j in range(m)] for g in range(n)]
    pos = n * m
    C = []
    tri = [(j, l) for j in range(m) for l in range(j, m)]
    for g in range(n - 1):
        M = [[Fr(0)] * m for _ in range(m)]
        for (j, l) in tri:
            M[j][l] = M[l][j] = xq[pos]
            pos += 1
        C.append(M)
    C.append([[Fr(0)] * m for _ in range(m)])
    return Z, C


def lin_G(Y, R, k, S, n, m, K):
    """exact linear map x -> coefficient vector of G_{k,S}"""
    nv = nvars(n, m)
    cols = []
    for i in range(nv):
        e = [Fr(0)] * nv
        e[i] = Fr(1)
        Z, C = unpack(e, n, m)
        cols.append(G_coeffs(Y, Z, C, R, k, S))
    return {kk: [cols[i].get(kk, Fr(0)) for i in range(nv)] for kk in K}


def solve_least_norm(rows, rhs, nv):
    """exact least-norm solution of rows @ delta = rhs (rows may be dependent); None if inconsistent"""
    A = [r[:] + [b] for r, b in zip(rows, rhs)]
    piv = []
    Rw = []
    for row in A:
        row = row[:]
        for (pc, prow) in zip(piv, Rw):
            if row[pc] != 0:
                f = row[pc] / prow[pc]
                row = [a - f * b for a, b in zip(row, prow)]
        nz = [i for i in range(nv) if row[i] != 0]
        if not nz:
            if row[nv] != 0:
                return None
            continue
        piv.append(nz[0])
        Rw.append(row)
    if not Rw:
        return [Fr(0)] * nv
    M = [r[:nv] for r in Rw]
    b = [r[nv] for r in Rw]
    q = len(M)
    G = [[sum(M[a][i] * M[c][i] for i in range(nv)) for c in range(q)] for a in range(q)]
    Aug = [G[a][:] + [b[a]] for a in range(q)]
    for i in range(q):
        p = next(r for r in range(i, q) if Aug[r][i] != 0)
        Aug[i], Aug[p] = Aug[p], Aug[i]
        for r in range(q):
            if r != i and Aug[r][i] != 0:
                f = Aug[r][i] / Aug[i][i]
                Aug[r] = [a - f * c for a, c in zip(Aug[r], Aug[i])]
    lam = [Aug[i][q] / Aug[i][i] for i in range(q)]
    return [sum(M[a][i] * lam[a] for a in range(q)) for i in range(nv)]


def cross_matrix(lower, Dn):
    """exact P = L diag(D) L' from the stored numerators (unit lower triangular L)"""
    s = len(Dn)
    L = [[Fr(1) if a == b else Fr(0) for b in range(s)] for a in range(s)]
    it = iter(lower)
    for a in range(s):
        for b in range(a):
            L[a][b] = Fr(next(it), D40)
    Dr = [Fr(v, D40) for v in Dn]
    assert all(v >= 0 for v in Dr)
    return [[sum(L[a][t] * Dr[t] * L[b][t] for t in range(s)) for b in range(s)] for a in range(s)]


def gram_matrix(upper, d):
    P = [[Fr(0)] * d for _ in range(d)]
    it = iter(upper)
    for a in range(d):
        for b in range(a, d):
            P[a][b] = P[b][a] = Fr(next(it), D36)
    return P


def check_cell(cell, R, eps_exact=None):
    """exact check of one stored cell for bounds R (list of 4 Fractions); returns (ok, message)"""
    Yf = np.array(cell["Y"], float)
    x = cell["x"]
    sol = cell["sol"]
    if eps_exact is None:
        eps_exact = Fr(cell["eps_exact"])
    if not eps_exact > 0:
        return False, "eps not positive"
    n, m = Yf.shape
    nv = nvars(n, m)
    ty = types(n)
    if not (len(sol) == len(ty) == 32 and all((c["k"], tuple(sorted(c["S"]))) == (k, tuple(sorted(S)))
                                                for c, (k, S) in zip(sol, ty))):
        return False, "certificate list"
    Y = [[Fr(float(Yf[g, j])) for j in range(m)] for g in range(n)]
    V = V_coeffs(Y)
    K = keys(n, m)
    xr = [fr(v) for v in x]
    xf = np.array(x, float)
    rows, rhs = [], []
    tri = [(j, l) for j in range(m) for l in range(j, m)]

    def cidx(g, j):
        return None if g == n - 1 else n * m + g * len(tri) + tri.index((j, j))
    for j in range(m):
        for g in range(n):
            for h in range(g + 1, n):
                if Y[g][j] == Y[h][j]:
                    row = [Fr(0)] * nv
                    if cidx(g, j) is not None:
                        row[cidx(g, j)] += 1
                    if cidx(h, j) is not None:
                        row[cidx(h, j)] -= 1
                    rows.append(row)
                    rhs.append(Fr(0))
    pre = []
    for (k, S), cert in zip(ty, sol):
        L = lin_G(Y, R, k, S, n, m, K)
        crossR = {(j0, l0): (tuple(Sg), cross_matrix(lower, Dn)) for (j0, l0), Sg, lower, Dn in cert["cross"]}
        cc = {}
        for (j0, l0), (Sg, Pr) in crossR.items():
            for kk, val in cross_coef(Pr, Sg, j0, l0).items():
                cc[kk] = cc.get(kk, Fr(0)) + val
        idx = [tuple(u) for u in cert["idx"]]
        pos = {u: i for i, u in enumerate(idx)}

        def covered(kk, pos=pos):
            g, h, j, l = kk
            for (a1, b1) in {(g, h), (h, g)}:
                for (u, v) in {(j, l), (l, j)}:
                    if (u, a1) in pos and (v, b1) in pos:
                        return True
            return False
        for kk in K:
            if covered(kk):
                continue
            const = -eps_exact * V.get(kk, Fr(0)) - cc.get(kk, Fr(0))
            numv = float(np.dot([float(c) for c in L[kk]], xf)) + float(const)
            if abs(numv) < TOL:
                rows.append(L[kk])
                rhs.append(-const)
        pre.append((k, S, L, cc, idx, pos, cert))
    cur = [sum(a * b for a, b in zip(r, xr)) for r in rows]
    delta = solve_least_norm(rows, [b - c for b, c in zip(rhs, cur)], nv)
    if delta is None:
        return False, ("inconsistent tight system", len(rows))
    xq = [a + b for a, b in zip(xr, delta)]
    maxd = max((abs(float(v)) for v in delta), default=0)
    for (k, S, L, cc, idx, pos, cert) in pre:
        tgt = {kk: sum(a * b for a, b in zip(L[kk], xq)) - eps_exact * V.get(kk, Fr(0)) for kk in K}
        rem = {kk: tgt[kk] - cc.get(kk, Fr(0)) for kk in K}
        dim = len(idx)
        if dim:
            Pr = gram_matrix(cert["P"], dim)

            def bcoef(P):
                D = {}
                for a in range(dim):
                    for b in range(dim):
                        (j, g), (l, h) = idx[a], idx[b]
                        addmono(D, g, h, j, l, P[a][b])
                return D
            bc = bcoef(Pr)
            for kk in K:
                g, h, j, l = kk
                ents = set()
                for (a1, b1) in {(g, h), (h, g)}:
                    for (u, v) in {(j, l), (l, j)}:
                        if (u, a1) in pos and (v, b1) in pos:
                            ents.add((pos[(u, a1)], pos[(v, b1)]))
                if not ents:
                    continue
                resid = rem[kk] - bc.get(kk, Fr(0))
                if float(resid) > 1e-9:
                    continue
                for (a, b) in ents:
                    Pr[a][b] += resid / len(ents)
            if not is_pd(Pr):
                return False, ("Gram matrix not positive definite", k, S)
            for kk, val in bcoef(Pr).items():
                rem[kk] -= val
        bad = [kk for kk in K if rem[kk] < 0]
        if bad:
            return False, ("negative remainder", k, S, bad[:3], [float(rem[b]) for b in bad[:3]])
    return True, ("ok", maxd)


# ---- the two direction cones and their bisection (pure numpy; the rays are dyadic)
CONES = [np.array([[1, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0]], float),
         np.array([[0, 1, 1], [1, 1, 1], [0, 0, 1], [0, 0, 0]], float)]


def split(Y):
    rays = [Y[:, i] for i in range(3)]
    best = None
    for a in range(3):
        for b in range(a + 1, 3):
            L = np.abs(rays[a] - rays[b]).max()
            if best is None or L > best[0]:
                best = (L, a, b)
    _, a, b = best
    mid = (rays[a] + rays[b]) / 2
    assert mid.max() == 1.0
    c = [i for i in range(3) if i not in (a, b)][0]
    return np.column_stack([rays[a], mid, rays[c]]), np.column_stack([mid, rays[b], rays[c]])


def key(Y):
    return tuple(np.asarray(Y, float).T.flatten())


def covers(cells):
    """the cells are exactly the leaves of a bisection tree of the two cones"""
    leaves = {key(c["Y"]) for c in cells}
    used = set()

    def rec(Y, d):
        k = key(Y)
        if k in leaves:
            used.add(k)
            return True
        if d > 40:
            return False
        a, b = split(Y)
        return rec(a, d + 1) and rec(b, d + 1)
    ok = all(rec(Y, 0) for Y in CONES)
    return ok and used == leaves and len(leaves) == len(cells)
