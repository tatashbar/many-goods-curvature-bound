"""Exact check of the four examples of Section 5 (19 goods at p = 6; 23 goods at p = 3; 17 goods at p = 4;
20 goods at p = 10), read from the JSON files in code/data.

For every agent the file gives the home good k, the mass A (total curvature-weighted spending), the shares w
(a point of the open simplex) and the RRA vector r.  With a = A w, e = r o a and T = e - (sum e) delta_k, the
program checks in exact rational arithmetic (fractions, integer Bareiss elimination for determinants):
  * every mass, share and RRA is positive, the shares sum to 1, and every RRA is within its bound
    (bound p on the special good 0, q on the others; the RRA of the home good does not enter and is set to 1);
  * every good is the home good of some agent, and sum_i T_i = 0 (markets clear);
  * K = sum_i [diag(a_i) - a_i a_i'/A_i + a_i T_i'/A_i] (the Jacobian lemma of the companion paper, not the flow
    form) has zero row and column sums;
  * det K-hat < 0 for three choices of numeraire;
  * for the 19-good example, det K-hat < 0 also after the RRAs on goods g != 0 are multiplied by 1 - 10^-6 at
    fixed expenditures (so that the bound on those goods is below 1.156).
Run from the repository root: python3 -I -B code/finitely_many_goods/check_many_good_examples.py"""
import json
import os
import sys
import time
from fractions import Fraction as Fr
from math import lcm

sys.set_int_max_str_digits(0)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def det_exact(M):
    """determinant of a square matrix of Fractions: clear denominators row by row, then Bareiss."""
    n = len(M)
    scale = Fr(1)
    rows = []
    for row in M:
        L = 1
        for v in row:
            L = lcm(L, v.denominator)
        rows.append([int(v * L) for v in row])
        scale /= L
    A = rows
    sign = 1
    prev = 1
    for k in range(n - 1):
        if A[k][k] == 0:
            piv = next((i for i in range(k + 1, n) if A[i][k] != 0), None)
            if piv is None:
                return Fr(0)
            A[k], A[piv] = A[piv], A[k]
            sign = -sign
        akk = A[k][k]
        for i in range(k + 1, n):
            aik = A[i][k]
            Ai, Ak = A[i], A[k]
            for j in range(k + 1, n):
                Ai[j] = (Ai[j] * akk - aik * Ak[j]) // prev
            Ai[k] = 0
        prev = akk
    return sign * A[n - 1][n - 1] * scale


def build_K(agents, n):
    K = [[Fr(0)] * n for _ in range(n)]
    Tsum = [Fr(0)] * n
    for A, k, w, r in agents:
        a = [A * v for v in w]
        e = [r[g] * a[g] for g in range(n)]
        E = sum(e)
        T = [e[g] - (E if g == k else 0) for g in range(n)]
        Atot = sum(a)
        for g in range(n):
            Tsum[g] += T[g]
            ag = a[g] / Atot
            if ag == 0:
                continue
            Kg = K[g]
            for h in range(n):
                Kg[h] += ag * (T[h] - a[h])
            Kg[g] += a[g]
    return K, Tsum


def check(path, extra=False):
    t0 = time.time()
    d = json.load(open(path))
    n = d["goods"]
    R = [Fr(v) for v in d["bounds"]]
    agents = [(Fr(x["mass"]), x["home"], [Fr(v) for v in x["shares"]], [Fr(v) for v in x["rra"]])
              for x in d["agents"]]
    print("=== %s: %d goods, %d agents, bounds p = %s on good 0, q = %s = %s on the others, eps = %s"
          % (os.path.basename(path), n, len(agents), R[0], R[1], float(R[1]), d["eps"]))
    ok = True
    pos = all(A > 0 and all(v > 0 for v in w) and all(v > 0 for v in r) for A, _, w, r in agents)
    sums = all(sum(w) == 1 for _, _, w, _ in agents)
    within = all(r[g] <= R[g] for _, k, w, r in agents for g in range(n))
    homes = sorted(set(k for _, k, _, _ in agents))
    owned = homes == list(range(n))
    print("  masses, shares and RRAs positive:", pos, "; shares sum to 1:", sums,
          "; every RRA within its bound:", within, "; every good owned:", owned)
    print("  smallest share: %.3e ; smallest RRA: %.3e" % (min(float(min(w)) for _, _, w, _ in agents),
                                                          min(float(min(r)) for _, _, _, r in agents)))
    K, Tsum = build_K(agents, n)
    clear = all(t == 0 for t in Tsum)
    zr = all(sum(row) == 0 for row in K)
    zc = all(sum(K[g][h] for g in range(n)) == 0 for h in range(n))
    print("  sum_i T_i = 0 exactly:", clear, "; row sums of K zero:", zr, "; column sums zero:", zc)
    ok &= pos and sums and within and owned and clear and zr and zc
    for num in (0, 1, n - 1):
        D = det_exact([[K[g][h] for h in range(n) if h != num] for g in range(n) if g != num])
        print("  det K-hat, numeraire %2d: %.6e (negative: %s)" % (num, float(D), D < 0))
        ok &= D < 0
    if extra:
        delta = Fr(1, 10 ** 6)
        scaled = []
        for A, k, w, r in agents:
            a = [A * v for v in w]
            e = [r[g] * a[g] for g in range(n)]
            r2 = [r[g] if g == 0 else r[g] * (1 - delta) for g in range(n)]
            a2 = [e[g] / r2[g] for g in range(n)]
            A2 = sum(a2)
            scaled.append((A2, k, [v / A2 for v in a2], r2))
        K2, T2 = build_K(scaled, n)
        D2 = det_exact([row[1:] for row in K2[1:]])
        mx = max(r[g] for _, _, _, r in scaled for g in range(1, n))
        print("  RRAs on goods != 0 times (1 - 10^-6), expenditures fixed: markets clear:", all(t == 0 for t in T2),
              "; largest RRA on goods != 0: %s (below %s: %s)" % (float(mx), R[1], mx < R[1]),
              "; det K-hat = %.6e (negative: %s)" % (float(D2), D2 < 0))
        ok &= all(t == 0 for t in T2) and mx < R[1] and D2 < 0
    print("  all checks passed:", ok, " [%.0f s]" % (time.time() - t0), flush=True)
    return ok


if __name__ == "__main__":
    allok = True
    allok &= check(os.path.join(DATA, "example_19goods_p6_q1156.json"), extra=True)
    for f in ("example_23goods_p3_q1475.json", "example_17goods_p4_q13.json", "example_20goods_p10_q1085.json"):
        allok &= check(os.path.join(DATA, f))
    print("ALL CHECKS PASSED" if allok else "SOME CHECK FAILED")
