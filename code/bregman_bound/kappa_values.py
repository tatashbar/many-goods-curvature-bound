"""Sections 1, 4 and 7 and Appendices B and C: the numbers kappa(p), q_inf(p) = 1 + kappa(p) and the numbers
derived from them (high-precision arithmetic, mpmath with 50 digits; sympy for the exact values).

* kappa(p) from cosh(Pv) = P cosh v, kappa = exp(-(P-1)v), P = p - 1, compared with a direct minimisation of
  N(t)/M(t) and with a brute-force minimum of D(a,1)/D(1,a) over 4000 positions a on both sides of 0;
* Table 1: p/(p-1), q_inf(p) and the gap 1 - q_inf (p-1)/p in percent;
* exact values at p = 4 and p = 6 (sympy), the golden ratio, t* and (t*)^P at p = 6;
* the radical value of kappa(3) as recorded from Nilsson and Giselsson (2025), and kappa(p) > 1/(2p);
* P kappa(p) at p = 10^3, 10^5; the two positive roots kappa and 1/kappa of h at p = 6; the equivalence of the
  inequality of the abstract with q <= q_inf(p) on a grid of q in [1, p/(p-1)]; monotonicity on a grid;
* the numbers of the Discussion and Appendices B and C that are arithmetic on q_inf, p/(p-1) and the
  certified bounds.
Run from the repository root: python3 -I -B code/bregman_bound/kappa_values.py"""
import mpmath as mp
import sympy as sp

mp.mp.dps = 50
ok = True


def kappa(p):
    P = mp.mpf(p) - 1
    g = lambda v: mp.cosh(P * v) - P * mp.cosh(v)  # noqa: E731
    lo, hi = mp.mpf(0), mp.log(2 * P) / (P - 1) + 1
    assert g(hi) > 0
    for _ in range(240):   # bisection: g < 0 on (0, v), g > 0 beyond
        mid = (lo + hi) / 2
        if g(mid) > 0:
            hi = mid
        else:
            lo = mid
    v = mp.findroot(g, (lo + hi) / 2)
    assert v > 0 and abs(v - lo) < mp.mpf(10) ** -40
    return mp.e ** (-(P - 1) * v), v


def q_inf(p):
    return 1 + kappa(p)[0]


def NM_min(p):
    P = mp.mpf(p) - 1
    p = mp.mpf(p)
    f = lambda t: (1 + p * t ** P + P * t ** p) / (P + p * t + t ** p)  # noqa: E731
    tk = mp.e ** (-2 * kappa(p)[1])
    t = mp.findroot(lambda t: mp.diff(f, t), tk)
    return f(t), t


def brute(p):
    pp = mp.mpf(p) / (p - 1)
    Phi = lambda x: abs(x) ** pp / pp  # noqa: E731
    phi = lambda x: mp.sign(x) * abs(x) ** (pp - 1)  # noqa: E731
    D = lambda a, b: Phi(a) - Phi(b) - phi(b) * (a - b)  # noqa: E731
    best_neg, best_pos = mp.inf, mp.inf
    for i in range(2000):
        a = mp.e ** (mp.mpf(-20) + 28 * mp.mpf(i) / 1999)
        best_neg = min(best_neg, D(-a, 1) / D(1, -a))
        if abs(a - 1) > mp.mpf(10) ** -6:
            best_pos = min(best_pos, D(a, 1) / D(1, a))
    return best_neg, best_pos


print("Table 1 and Lemma (the other goods)")
table = {}
for p in (2.5, 3, 4, 5, 6, 8, 10, 20):
    k, v = kappa(p)
    m, t = NM_min(p)
    bn, bp = brute(p)
    P = mp.mpf(p) - 1
    pw = mp.mpf(p) / (p - 1)
    table[p] = 1 + k
    good = abs(m - k) < mp.mpf(10) ** -40 and bn >= k - mp.mpf(10) ** -30 and bp >= 1 / P - mp.mpf(10) ** -30 and k < 1 / P
    ok &= good
    print("p=%-4s kappa=%s  q_inf=%s  p/(p-1)=%s  gap(q_inf vs pairwise)=%s percent  min N/M - kappa=%s  "
          "brute-force min: negative side %s, positive side %s >= 1/P: %s" %
          (p, mp.nstr(k, 12), mp.nstr(1 + k, 8), mp.nstr(pw, 6), mp.nstr((1 - (1 + k) / pw) * 100, 4),
           mp.nstr(m - k, 3), mp.nstr(bn, 10), mp.nstr(bp, 6), bp >= 1 / P - mp.mpf(10) ** -30))

print("\nExact values")
s3 = sp.sqrt(3)
s5 = sp.sqrt(5)
k4 = 2 - s3
print("p=4: kappa = 2 - sqrt3 satisfies 1 - 3k = k^2 (3 - k):", sp.simplify(1 - 3 * k4 - k4 ** 2 * (3 - k4)) == 0,
      "; q_inf(4) - (3 - sqrt3) =", mp.nstr(table[4] - (3 - mp.sqrt(3)), 3))
r6 = (3 - s5) / 2   # kappa(6) = r6^2, so kappa^(3/2) = r6^3
k6 = r6 ** 2
print("p=6: kappa = (7 - 3 sqrt5)/2 = ((3 - sqrt5)/2)^2:", sp.simplify(k6 - (7 - 3 * s5) / 2) == 0,
      "; satisfies 1 - 5k = k^(3/2) (5 - k):", sp.simplify(sp.expand(1 - 5 * k6 - r6 ** 3 * (5 - k6))) == 0,
      "; q_inf(6) - (9 - 3 sqrt5)/2 =", mp.nstr(table[6] - (9 - 3 * mp.sqrt(5)) / 2, 3))
phi_g = (1 + s5) / 2
print("p=6: v = log(golden ratio) solves cosh(5v) = 5 cosh v:",
      sp.simplify(sp.expand((phi_g ** 5 + phi_g ** -5) - 5 * (phi_g + phi_g ** -1))) == 0)
k6n, v6 = kappa(6)
print("p=6: e^v = %s (golden ratio %s); t* = e^(-2v) = %s; (t*)^P = %s" %
      (mp.nstr(mp.e ** v6, 12), mp.nstr((1 + mp.sqrt(5)) / 2, 12), mp.nstr(mp.e ** (-2 * v6), 8),
       mp.nstr(mp.e ** (-2 * v6 * 5), 6)))
ng3 = (1 - mp.sqrt(2) * mp.mpf(3) ** mp.mpf(0.25) + mp.sqrt(3)) / 2
print("p=3: kappa(3) = %s ; (1 - sqrt2 3^(1/4) + sqrt3)/2 = %s ; difference %s" %
      (mp.nstr(kappa(3)[0], 20), mp.nstr(ng3, 20), mp.nstr(kappa(3)[0] - ng3, 3)))
print("kappa(p) > 1/(2p) on the table:", all(table[p] - 1 > mp.mpf(1) / (2 * p) for p in table))

print("\nShape of the bound")
for p in (100, 1000, 10 ** 5):
    k, v = kappa(p)
    print("p=%-6s (p-1) kappa = %s ; v = %s <= log(2P)/(P-1) = %s" %
          (p, mp.nstr((p - 1) * k, 6), mp.nstr(v, 6), mp.nstr(mp.log(2 * (p - 1)) / (p - 2), 6)))
prev = mp.inf
mono = True
for i in range(2001):
    p = 2 + mp.mpf(1) / 100 + i * mp.mpf(1) / 100
    k = kappa(p)[0]
    mono &= k < prev
    prev = k
print("kappa strictly decreasing on p = 2.01, 2.02, ..., 22.01:", mono)
ok &= mono
print("q_inf(2.0001) =", mp.nstr(q_inf(mp.mpf('2.0001')), 6))

print("\nThe two positive roots of h(k) = 1 - Pk - k^(p/(p-2)) (P - k)")
for p in (3, 4, 6, 10):
    P = mp.mpf(p) - 1
    e = mp.mpf(p) / (p - 2)
    h = lambda k: 1 - P * k - k ** e * (P - k)  # noqa: E731
    k = kappa(p)[0]
    print("p=%-3s h(kappa) = %s ; h(1/kappa) = %s ; 1/kappa = %s > P = %s" %
          (p, mp.nstr(h(k), 3), mp.nstr(h(1 / k), 3), mp.nstr(1 / k, 6), P))
    eq = True
    for j in range(4001):
        q = 1 + (mp.mpf(p) / (p - 1) - 1) * j / 4000
        lhs = 1 / mp.mpf(p) + 1 / q - 1 >= (1 / q - 1 / mp.mpf(p)) * (q - 1) ** e
        eq &= lhs == (q <= 1 + k)
    print("      on 4001 grid points q in [1, p/(p-1)]: inequality of the abstract <=> q <= q_inf(p):", eq)
    ok &= eq

print("\nNumbers derived from q_inf and the certified bounds")
for p in (3, 4, 5, 6, 8):
    pw = mp.mpf(p) / (p - 1)
    print("p=%s: q_inf = %s, gap to the pairwise curve = %s percent" % (p, mp.nstr(q_inf(p), 8), mp.nstr((1 - q_inf(p) / pw) * 100, 4)))
print("q_inf(4) = %s (rounded down 1.2679) ; q_inf(6) = %s (rounded down 1.1458)" % (mp.nstr(q_inf(4), 10), mp.nstr(q_inf(6), 10)))
pt = mp.findroot(lambda p: q_inf(p) - mp.mpf('0.99') * p / (p - 1), 45)
print("q_inf(p) = 0.99 p/(p-1) at p = %s" % mp.nstr(pt, 6))
for p in ('3.7564', '5.926', '100'):
    pm = mp.mpf(p)
    print("p=%s: p/(p-1) = %s ; 0.99 p/(p-1) = %s ; q_inf = %s" % (p, mp.nstr(pm / (pm - 1), 8), mp.nstr(mp.mpf('0.99') * pm / (pm - 1), 8),
                                                                    mp.nstr(q_inf(pm), 8)))
for p, lo, up in ((3, '1.4958', '1.4959073158'), (6, '1.19148', '1.1914902009')):
    pw = mp.mpf(p) / (p - 1)
    lo, up = mp.mpf(lo), mp.mpf(up)
    print("four goods, p=%s: bracket width %s ; gap to pairwise at the lower bound %s percent, at the upper bound %s "
          "percent ; q_inf gap %s percent" % (p, mp.nstr(up - lo, 4), mp.nstr((1 - lo / pw) * 100, 5),
                                               mp.nstr((1 - up / pw) * 100, 5), mp.nstr((1 - q_inf(p) / pw) * 100, 4)))
print("1.1914903/1.2 = %s ; 1 - 1.191/1.1914903 = %s percent" % (mp.nstr(mp.mpf('1.1914903') / mp.mpf('1.2'), 8),
                                                                 mp.nstr((1 - mp.mpf('1.191') / mp.mpf('1.1914903')) * 100, 4)))
for p, qf in ((9, '1.1162853591349669743'), (10, '1.1025143922436379263')):
    print("q_fam(%s)/(p/(p-1)) = %s (q_fam from the companion paper's computation)" %
          (p, mp.nstr(mp.mpf(qf) / (mp.mpf(p) / (p - 1)), 8)))
print("ALL CHECKS PASSED" if ok else "SOME CHECK FAILED")
