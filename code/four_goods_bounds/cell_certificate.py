"""Exact Bernstein coefficient matrices of a cell certificate of Appendix C.

On a cell (a triangle with barycentric coordinates lam), y(lam) is a Bernstein polynomial of degree dy (dy = 1
for the normal-form triangles, dy = 2 for the blow-up charts).  The certificate variables enter linearly:
z_g(lam) is a free Bernstein polynomial of degree dz; c_3 = 0, and going up the common order
h_0 >= h_1 >= h_2 >= h_3 of the coordinates of y on the cell, for a consecutive pair of non-special goods
c_h - c_h' = -1/2 (z_h + z_h') d + eta d^2 with d = y_h - y_h', and for a pair containing s the difference is a
free polynomial ('free') or d times a free polynomial ('d').  build2 returns the variables, the multi-indices of
degree D = max(dz + dy, 2 dy) + extra, the exact Bernstein coefficient matrices of every G_{k,S} per variable,
those of the margin form m_{k,S}(w) = (sum w) sum_{g in S} w_g (y_g - y_k)^2, and the polynomials z, c.
Everything is exact (Fractions)."""
from fractions import Fraction as Fr
from bernstein import multi, bmul, belev, badd, bscal, unit, ladd, lmulp
from vertex_forms import gform, N, PAIRS

S_GOOD = 0


def _exact(p):
    """refuse floats; turn Python ints (default zeros of bernstein.bmul) into Fractions"""
    d, P = p
    assert all(type(x) in (int, Fr) for x in P.values()), "float in polynomial"
    return (d, {a: Fr(x) for a, x in P.items()})


def bconst(d, x):
    return (d, {a: x for a in multi(d)})


def order_of_poly(Y):
    """common weak order of the coordinates over the cell, from the Bernstein control points
    (sufficient: if all control points of y_h - y_h' are >= 0 then y_h >= y_h' on the cell)."""
    dy = Y[0][0]
    o = sorted(range(N), key=lambda g: (-sum(Y[g][1].values()), g))
    for i in range(N - 1):
        dpoly = badd(Y[o[i]], Y[o[i + 1]], -1)
        assert all(v >= 0 for v in dpoly[1].values()), "no common order"
    assert o[-1] == 3
    return o


def build2(R, Y, dz, smode='free', zmode='free', extra=0):
    """Y: list of N Bernstein polynomials (same degree dy) for y_g(lam); extra = additional degree elevation
    of the Bernstein coefficients."""
    dy = Y[0][0]
    o = order_of_poly(Y)
    variables = []

    def freepoly(tag, d):
        P = {}
        if d < 0:
            return P
        for a in multi(d):
            v = (tag,) + (a,); variables.append(v); P[v] = unit(d, a)
        return P
    # z
    z = [None] * N
    if zmode == 'free':
        for g in range(N):
            z[g] = {}
            for a in multi(dz):
                v = ('z', g, a); variables.append(v); z[g][v] = unit(dz, a)
    else:
        # z_3 free; going up: non-special pair -> z_h = z_h1 + d*zeta; s-pair -> z_h free
        z[o[3]] = {}
        for a in multi(dz):
            v = ('z', o[3], a); variables.append(v); z[o[3]][v] = unit(dz, a)
        for i in range(N - 2, -1, -1):
            h, h1 = o[i], o[i + 1]
            if S_GOOD in (h, h1) and zmode != 'tieall':
                z[h] = {}
                for a in multi(dz):
                    v = ('z', h, a); variables.append(v); z[h][v] = unit(dz, a)
            else:
                d = badd(Y[h], Y[h1], -1)
                zeta = {}
                for a in multi(dz - dy):
                    v = ('zeta', i, a); variables.append(v); zeta[v] = unit(dz - dy, a)
                z[h] = ladd(z[h1], lmulp(zeta, d))
    # c
    c = [None] * N
    c[3] = {}
    for i in range(N - 2, -1, -1):
        h, h1 = o[i], o[i + 1]
        d = badd(Y[h], Y[h1], -1)
        if S_GOOD in (h, h1) and smode == 'ns':
            # s-pair treated like a non-special pair: -1/2 (z_h + z_h') d + eta d^2 (+ d^2-free part)
            diff = lmulp(ladd(z[h], z[h1]), bscal(Fr(-1, 2), d))
            eta = {}
            for a in multi(dz + dy - 2 * dy if dz - dy >= 0 else 0):
                v = ('etas', i, a); variables.append(v); eta[v] = unit(dz - dy if dz - dy >= 0 else 0, a)
            diff = ladd(diff, lmulp(eta, bmul(d, d)))
        elif S_GOOD in (h, h1) and smode == 'free':
            xi = {}
            for a in multi(dz + dy):
                v = ('xi', i, a); variables.append(v); xi[v] = unit(dz + dy, a)
            diff = xi
        elif S_GOOD in (h, h1):
            xi = {}
            for a in multi(dz):
                v = ('xi', i, a); variables.append(v); xi[v] = unit(dz, a)
            diff = lmulp(xi, d)
        else:
            diff = lmulp(ladd(z[h], z[h1]), bscal(Fr(-1, 2), d))
            de = dz + dy - 2 * dy  # eta degree so that eta*d^2 has degree dz+dy
            if de >= 0:
                eta = {}
                for a in multi(de):
                    v = ('eta', i, a); variables.append(v); eta[v] = unit(de, a)
                diff = ladd(diff, lmulp(eta, bmul(d, d)))
        c[h] = ladd(c[h1], diff)
    D = max(dz + dy, 2 * dy) + extra
    zero = [Fr(0)] * N
    Mc = {}
    for k, S in PAIRS:
        acc = {}
        for g in range(N):
            e = [Fr(int(i == g)) for i in range(N)]
            Lzg = [gform(R, [Fr(int(x == h)) for x in range(N)], e, zero, k, S) for h in range(N)]
            Bc = gform(R, zero, zero, e, k, S)   # c-part independent of y
            # entry polys of Bz_g(y(lam))
            ent = {}
            for i in range(N):
                for j in range(i, N):
                    P = None
                    for h in range(N):
                        if Lzg[h][i][j] != 0:
                            term = bscal(Lzg[h][i][j], Y[h])
                            P = term if P is None else badd(P, term)
                    ent[(i, j)] = P
            for v, pz in z[g].items():
                for (i, j), P in ent.items():
                    if P is None:
                        continue
                    prod = belev(bmul(pz, P), D)
                    _acc_add(acc, v, prod, i, j, D)
            for v, pc in c[g].items():
                for i in range(N):
                    for j in range(i, N):
                        if Bc[i][j] != 0:
                            prod = belev(bscal(Bc[i][j], pc), D)
                            _acc_add(acc, v, prod, i, j, D)
        for v in variables:
            if v not in acc:
                acc[v] = {a: [[Fr(0)] * N for _ in range(N)] for a in multi(D)}
        Mc[(k, S)] = acc
    # margin m_{k,S}(w) = (sum w) * sum_{g in S} w_g (y_g - y_k)^2
    Vk = {}
    for k, S in PAIRS:
        gam = []
        for g in range(N):
            if g in S:
                d = badd(Y[g], Y[k], -1)
                gam.append(_exact(belev(bmul(d, d), D)))
            else:
                gam.append(bconst(D, Fr(0)))
        Vk[(k, S)] = {a: [[(gam[i][1][a] + gam[j][1][a]) / 2 for j in range(N)] for i in range(N)]
                      for a in multi(D)}
    return variables, multi(D), Mc, Vk, (z, c)


def _acc_add(acc, v, prod, i, j, D):
    if v not in acc:
        acc[v] = {a: [[Fr(0)] * N for _ in range(N)] for a in multi(D)}
    m = acc[v]
    for a, x in prod[1].items():
        if x:
            m[a][i][j] += x
            if i != j:
                m[a][j][i] += x


def affine_Y(Ys):
    """vertex directions -> degree-1 Bernstein polys per good"""
    return [(1, {(1, 0, 0): Ys[0][g], (0, 1, 0): Ys[1][g], (0, 0, 1): Ys[2][g]}) for g in range(N)]


def quad_Y(f, P):
    """y = f(u,v) with f returning N-vectors that are polynomials of total degree <= 2 in (u,v);
    P = triangle vertices in the (u,v) plane. Returns degree-2 Bernstein polys by interpolation at the
    6 points lam in {2,0,0},{1,1,0},... (exact): Bernstein coefficients b solve the 6x6 system; we use the
    closed form: b_{2e_i} = f(P_i), b_{e_i+e_j} = 2 f(mid_ij) - (f(P_i)+f(P_j))/2."""
    vals = {}
    for i in range(3):
        vals[i] = f(P[i])
    out = []
    for g in range(N):
        B = {}
        for i in range(3):
            a = [0, 0, 0]; a[i] = 2; B[tuple(a)] = vals[i][g]
        for i in range(3):
            for j in range(i + 1, 3):
                m = ((P[i][0] + P[j][0]) / 2, (P[i][1] + P[j][1]) / 2)
                a = [0, 0, 0]; a[i] = 1; a[j] = 1
                B[tuple(a)] = 2 * f(m)[g] - (vals[i][g] + vals[j][g]) / 2
        out.append((2, B))
    return out
