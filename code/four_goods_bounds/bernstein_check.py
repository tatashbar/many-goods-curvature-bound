"""Exact check of one cell certificate of Appendix C (used by check_cover.py and rejection_test.py).
A cell is a triangle T (rational vertices) in a parameter plane with an exact map P -> y(P) that is a
polynomial of degree <= 2 (affine for normal-form cells, bilinear for blow-up charts).
Certificate: (dz, smode, extra, vals, t).  Steps (all in exact Fractions; a float anywhere aborts):
 1. Y = Bernstein form of y on T (degree 1 or 2); B_alpha = sum_v vals_v Mc[v][alpha] - t V_alpha from
    cell_certificate.build2;  z(lam), c(lam) the certificate polynomials.
 2. Identity at all lattice points lam = alpha/D:  y(lam) equals the map, and
    sum_alpha b_alpha(lam) B_alpha == gform(R, y, z, c, k, S) - t m_{k,S}(y)  for all 32 (k, S)
    (both sides are polynomials of degree <= D: equality on the unisolvent lattice is an identity).
 3. Every 2x2 principal submatrix of every B_alpha is copositive, and t > 0.
Then for every lam in T and all (k, S): G_{k,S} - t m_{k,S} >= 0 on the simplex (edge reduction and
nonnegativity of the Bernstein basis), hence z'Ky > 0 at the direction y(lam)."""
from fractions import Fraction as Fr
from vertex_forms import gform, N, PAIRS
from bernstein import multi, mc
from cell_certificate import build2, quad_Y, affine_Y
from cells import cop2, EDGES


def beval(p, lam):
    d, P = p
    s = Fr(0)
    for a, x in P.items():
        if x:
            s += x * mc(d, a) * lam[0] ** a[0] * lam[1] ** a[1] * lam[2] ** a[2]
    return s


def check(R, ymap, T, cert, degree):
    dz, smode, extra, vals, t = cert
    if not (type(t) is Fr and t > 0):
        return False, 't'
    if not all(type(v) is Fr for v in vals):
        return False, 'vals'
    Y = affine_Y([ymap(P) for P in T]) if degree == 1 else quad_Y(ymap, T)
    variables, alphas, Mc, Vk, (zP, cP) = build2(R, Y, dz, smode, 'free', extra)
    if len(variables) != len(vals):
        return False, 'nvars'
    D = sum(alphas[0])
    vb = [(v, x) for v, x in zip(variables, vals) if x != 0]
    # B_alpha
    B = {}
    for kS in PAIRS:
        acc = Mc[kS]
        for a in alphas:
            M = [[-t * Vk[kS][a][i][j] for j in range(N)] for i in range(N)]
            for v, x in vb:
                m = acc[v][a]
                for i in range(N):
                    for j in range(N):
                        if m[i][j]:
                            M[i][j] += x * m[i][j]
            if not all(type(M[i][j]) is Fr for i in range(N) for j in range(N)):
                return False, 'float'
            B[(kS, a)] = M
    # identity
    for al in multi(D):
        lam = [Fr(x, D) for x in al]
        pt = (sum(lam[i] * T[i][0] for i in range(3)), sum(lam[i] * T[i][1] for i in range(3)))
        y = ymap(pt)
        if [beval(Y[g], lam) for g in range(N)] != y:
            return False, 'y'
        z = [sum((x * beval(zP[g][v], lam) for v, x in vb if v in zP[g]), Fr(0)) for g in range(N)]
        c = [sum((x * beval(cP[g][v], lam) for v, x in vb if v in cP[g]), Fr(0)) for g in range(N)]
        bw = [(a, Fr(mc(D, a)) * lam[0] ** a[0] * lam[1] ** a[1] * lam[2] ** a[2]) for a in alphas]
        bw = [(a, w) for a, w in bw if w]
        for (k, S) in PAIRS:
            G = gform(R, y, z, c, k, S)
            for i in range(N):
                for j in range(i, N):
                    mij = Fr(0)
                    if i in S:
                        mij += (y[i] - y[k]) ** 2 / 2
                    if j in S:
                        mij += (y[j] - y[k]) ** 2 / 2
                    direct = G[i][j] - t * mij
                    bern = sum((w * B[((k, S), a)][i][j] for a, w in bw), Fr(0))
                    if type(direct) is not Fr or bern != direct:
                        return False, ('identity', al, (k, S), i, j)
    # copositivity
    for (kS, a), M in B.items():
        for (g, h) in EDGES:
            if not cop2(M[g][g], M[g][h], M[h][h]):
                return False, ('copos', kS, a, (g, h))
    return True, None
