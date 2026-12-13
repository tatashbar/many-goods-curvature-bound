"""Sections 2 to 4: symbolic checks (sympy) of the identities used in the proofs.

1. Formula (F): for an agent endowed with good k only (n = 4, symbolic w, r, y, z, c), the flow form
   K_i = A[diag(w) - w u'], T_i = A(w - u), u = w o (1 - r) + (sum_m r_m w_m) e_k gives
   F_i/A = Cov_w(z, y) - sum_{m != k} r_m w_m [zbar (y_k - y_m) + c_k - c_m]; and the flow form equals the
   Jacobian lemma of the companion paper, K_i = diag(a) - a a'/A + a T'/A with a = A w, T = e - E e_k, e = r o a.
2. The symmetry identity D(a,b) + D(b,a) = (a - b)(phi(a) - phi(b)) for Phi = |x|^{p'}/p'.
3. Lemma (the special good): D(a,0) = P D(0,a).
4. Lemma (the other goods), for p = 5/2, 3, 4, 6, 10 and symbolic t, s > 0:
   p D(-t^P, 1) = N(t), p D(1, -t^P) = M(t); N(t) = t^p M(1/t);
   N'M - NM' = p [P^2 t^{P-1} (1 + t)^2 - (1 + t^P)^2];
   p D(s^P, 1) = P s^p - p s^P + 1, p D(1, s^P) = P - p s + s^p, and
   P p D(s^P,1) - p D(1,s^P) = p s [1 - P s^{P-1} + (P - 1) s^P].
5. The equation of Lemma (the other goods) in the variable k = q - 1 and the inequality of the abstract:
   pq [1/p + 1/q - 1 - (1/q - 1/p)(q - 1)^{p/(p-2)}] = 1 - P k - k^{p/(p-2)} (P - k), and the derivatives
   used in the proofs that this function h has a single root in [0, P] and decreases in P:
   h_k = -P - k^{e-1}[e (P - k) - k], h_P = -k - k^e [1 + 2 (P - k)(-log k)/(P - 1)^2], e = (P + 1)/(P - 1).
Run from the repository root: python3 -I -B code/bregman_bound/bregman_identities.py"""
import sympy as sp

ok = True


def report(name, expr):
    global ok
    d = sp.simplify(expr)
    if d != 0:
        d = sp.simplify(sp.powsimp(sp.expand(d), force=True))
    good = d == 0
    ok &= bool(good)
    print("%-72s %s" % (name, "holds" if good else "FAILS: %s" % d))


# 1. formula (F) and flow form = Jacobian lemma
n = 4
for k in range(n):
    w = sp.symbols('w0:%d' % n, positive=True)
    r = sp.symbols('r0:%d' % n, positive=True)
    z = sp.symbols('z0:%d' % n)
    y = sp.symbols('y0:%d' % n)
    c = sp.symbols('c0:%d' % n)
    A = sp.Symbol('A', positive=True)
    th = [1 if g == k else 0 for g in range(n)]
    rho = sum(r[m] * w[m] for m in range(n))
    u = [w[g] * (1 - r[g]) + rho * th[g] for g in range(n)]
    W, U, Z, Yv, C = (sp.Matrix(v) for v in (w, u, z, y, c))
    K = A * (sp.diag(*w) - W * U.T)
    T = A * (W - U)
    F = (Z.T * K * Yv)[0] + (C.T * T)[0]
    zb = sum(z[g] * w[g] for g in range(n))
    yb = sum(y[g] * w[g] for g in range(n))
    cov = sum(w[g] * z[g] * y[g] for g in range(n)) - zb * yb
    rhs = cov - sum(r[m] * w[m] * (zb * (y[k] - y[m]) + c[k] - c[m]) for m in range(n) if m != k)
    report("formula (F), home good %d (sum_g w_g = 1 imposed)" % k,
           (F / A - rhs).subs(w[n - 1], 1 - sum(w[:n - 1])))
    a = [A * w[g] for g in range(n)]
    e = [r[g] * a[g] for g in range(n)]
    E = sum(e)
    Tl = sp.Matrix([e[g] - (E if g == k else 0) for g in range(n)])
    Kl = sp.Matrix(n, n, lambda i, j: (a[i] if i == j else 0) - a[i] * a[j] / A + a[i] * Tl[j] / A)
    report("flow form = Jacobian lemma, home good %d" % k,
           sp.Matrix(K - Kl).subs(w[n - 1], 1 - sum(w[:n - 1])).norm() ** 2 + (T - Tl).subs(w[n - 1], 1 - sum(w[:n - 1])).norm() ** 2)

# 2.-4. Bregman divergences of Phi = |x|^{p'}/p'
t, s = sp.symbols('t s', positive=True)
for p in (sp.Rational(5, 2), sp.Integer(3), sp.Integer(4), sp.Integer(6), sp.Integer(10)):
    P = p - 1
    pp = p / P
    a, b = sp.symbols('a b', positive=True)
    Phi = lambda x: sp.Abs(x) ** pp / pp  # noqa: E731
    phi = lambda x: sp.sign(x) * sp.Abs(x) ** (1 / P)  # noqa: E731
    D = lambda x, y_: Phi(x) - Phi(y_) - phi(y_) * (x - y_)  # noqa: E731
    report("p=%s: D(a,b) + D(b,a) = (a-b)(phi(a)-phi(b)), a, b > 0" % p, D(a, b) + D(b, a) - (a - b) * (phi(a) - phi(b)))
    report("p=%s: D(a,b) + D(b,a) = (a-b)(phi(a)-phi(b)), a > 0 > -b" % p,
           D(a, -b) + D(-b, a) - (a + b) * (phi(a) - phi(-b)))
    report("p=%s: D(a,0) = P D(0,a)" % p, D(a, 0) - P * D(0, a))
    N = 1 + p * t ** P + P * t ** p
    M = P + p * t + t ** p
    report("p=%s: p D(-t^P, 1) = N(t)" % p, p * D(-t ** P, 1) - N)
    report("p=%s: p D(1, -t^P) = M(t)" % p, p * D(1, -t ** P) - M)
    report("p=%s: N(t) = t^p M(1/t)" % p, N - t ** p * M.subs(t, 1 / t))
    report("p=%s: N'M - NM' = p[P^2 t^(P-1) (1+t)^2 - (1+t^P)^2]" % p,
           sp.diff(N, t) * M - N * sp.diff(M, t) - p * (P ** 2 * t ** (P - 1) * (1 + t) ** 2 - (1 + t ** P) ** 2))
    report("p=%s: p D(s^P,1) = P s^p - p s^P + 1" % p, p * D(s ** P, 1) - (P * s ** p - p * s ** P + 1))
    report("p=%s: p D(1,s^P) = P - p s + s^p" % p, p * D(1, s ** P) - (P - p * s + s ** p))
    report("p=%s: P p D(s^P,1) - p D(1,s^P) = p s [1 - P s^(P-1) + (P-1) s^P]" % p,
           P * p * D(s ** P, 1) - p * D(1, s ** P) - p * s * (1 - P * s ** (P - 1) + (P - 1) * s ** P))

# 5. the frontier equation and the function h
pS, qS = sp.symbols('p q', positive=True)
k_, P_ = sp.symbols('k P', positive=True)
e_ = (P_ + 1) / (P_ - 1)
h = 1 - P_ * k_ - k_ ** e_ * (P_ - k_)
lhs = pS * qS * (1 / pS + 1 / qS - 1 - (1 / qS - 1 / pS) * (qS - 1) ** (pS / (pS - 2)))
report("pq[1/p + 1/q - 1 - (1/q - 1/p)(q-1)^(p/(p-2))] = h(q-1) with P = p-1",
       lhs - h.subs({P_: pS - 1}).subs({k_: qS - 1}))
report("h_k = -P - k^(e-1)[e(P-k) - k]", sp.diff(h, k_) - (-P_ - k_ ** (e_ - 1) * (e_ * (P_ - k_) - k_)))
report("h_P = -k - k^e[1 + 2(P-k)(-log k)/(P-1)^2]",
       sp.diff(h, P_) - (-k_ - k_ ** e_ * (1 + 2 * (P_ - k_) * (-sp.log(k_)) / (P_ - 1) ** 2)))
report("e(P - 1/P) = (P+1)^2/P", e_ * (P_ - 1 / P_) - (P_ + 1) ** 2 / P_)
print("ALL IDENTITIES HOLD" if ok else "SOME IDENTITY FAILS")
