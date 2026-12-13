"""Exact check of the three four-good configurations of Appendix A (a fourth good on the three-good frontier),
read from code/data/fourth_good_examples.json.  Goods are ordered (s, a, b, c).

For every agent the file gives the home good k, the mass A, the shares w and the RRA vector r.  With a = A w,
e = r o a and T = e - (sum e) delta_k, the program checks in exact rational arithmetic: positivity; every RRA
within its bound (the RRA of the home good does not enter; it is set to a value within its bound); every good
owned; sum_i T_i = 0; zero row and column sums of K = sum_i [diag(a_i) - a_i a_i'/A_i + a_i T_i'/A_i] (the
Jacobian lemma of the companion paper); det K-hat < 0, equal for all four numeraires.
Run from the repository root: python3 -I -B code/fourth_good/check_fourth_good_examples.py"""
import json
import os
from fractions import Fraction as Fr

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "fourth_good_examples.json")


def det(M):
    M = [row[:] for row in M]
    n = len(M)
    D = Fr(1)
    for i in range(n):
        piv = next((j for j in range(i, n) if M[j][i] != 0), None)
        if piv is None:
            return Fr(0)
        if piv != i:
            M[i], M[piv] = M[piv], M[i]
            D = -D
        D *= M[i][i]
        for j in range(i + 1, n):
            f = M[j][i] / M[i][i]
            if f:
                M[j] = [x - f * y for x, y in zip(M[j], M[i])]
    return D


allok = True
d = json.load(open(DATA))
for ex in d["examples"]:
    R = [Fr(v) for v in ex["bounds"]]
    n = 4
    agents = [(Fr(x["mass"]), x["home"], [Fr(v) for v in x["shares"]], [Fr(v) for v in x["rra"]])
              for x in ex["agents"]]
    pos = all(A > 0 and all(v > 0 for v in w) and all(v > 0 for v in r) for A, _, w, r in agents)
    sums = all(sum(w) == 1 for _, _, w, _ in agents)
    within = all(r[g] <= R[g] for _, _, _, r in agents for g in range(n))
    owned = sorted(set(k for _, k, _, _ in agents)) == list(range(n))
    K = [[Fr(0)] * n for _ in range(n)]
    Tsum = [Fr(0)] * n
    for A, k, w, r in agents:
        a = [A * v for v in w]
        e = [r[g] * a[g] for g in range(n)]
        E = sum(e)
        T = [e[g] - (E if g == k else 0) for g in range(n)]
        At = sum(a)
        for g in range(n):
            Tsum[g] += T[g]
            for h in range(n):
                K[g][h] += (a[g] if g == h else 0) - a[g] * a[h] / At + a[g] * T[h] / At
    clear = all(t == 0 for t in Tsum)
    zr = all(sum(row) == 0 for row in K) and all(sum(K[g][h] for g in range(n)) == 0 for h in range(n))
    dets = [det([[K[g][h] for h in range(n) if h != num] for g in range(n) if g != num]) for num in range(n)]
    same = len(set(dets)) == 1
    ok = pos and sums and within and owned and clear and zr and same and dets[0] < 0
    allok &= ok
    print("bounds (R_s, R_a, R_b, R_c) = (%s): %d agents" % (", ".join(str(float(v)) for v in R), len(agents)))
    print("  positive: %s ; shares sum to 1: %s ; RRAs within bounds: %s ; every good owned: %s" % (pos, sums, within, owned))
    print("  smallest share %.3e ; sum_i T_i = 0 exactly: %s ; zero row and column sums: %s" %
          (min(float(min(w)) for _, _, w, _ in agents), clear, zr))
    print("  det K-hat (equal for all numeraires: %s) = %.6e ; negative: %s" % (same, float(dets[0]), dets[0] < 0))
    print("  largest RRA per good:", [float(max(r[g] for _, _, _, r in agents)) for g in range(n)])
print("ALL CHECKS PASSED" if allok else "SOME CHECK FAILED")
