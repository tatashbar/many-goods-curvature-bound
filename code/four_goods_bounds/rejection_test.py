"""Appendix C: controls showing that the exact check is not vacuous.

The stored certificates are re-checked (exact arithmetic, bernstein_check.check) with larger bounds:
  (1) p = 3: 16 randomly chosen cells of chart C4 at q = 7479/5000 (must pass) and at q = 3/2 (pairwise bound);
  (2) p = 6: 40 randomly chosen cells at q = 29787/25000 (must pass) and at q = 6/5 (pairwise bound);
  (3) p = 6: all 1118 cells at q = 1.1914903, the companion paper's certified upper bound, where an economy with
      an equilibrium of index -1 exists, so that some cell must fail.
Run from the repository root: python3 -I -B code/four_goods_bounds/rejection_test.py"""
import os
import random
import sys
import time
from fractions import Fraction as Fr
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from check_cover import jobs_for, job  # noqa: E402


def with_R(jobs, R):
    return [(kind, R, key, T, cert) for kind, _, key, T, cert in jobs]


def count(pool, jobs):
    res = pool.map(job, jobs, chunksize=2)
    return sum(1 for ok, _ in res if not ok), len(res)


if __name__ == "__main__":
    t0 = time.time()
    quiet = lambda s: None  # noqa: E731
    random.seed(7)
    good = True
    with Pool(4) as pool:
        R3, jobs3, _ = jobs_for("p3", out=quiet)
        c4 = [j for j in jobs3 if j[0] == 'ch' and j[2] == 'C4']
        sample = random.sample(c4, 16)
        f0, n0 = count(pool, sample)
        f1, n1 = count(pool, with_R(sample, [Fr(3), Fr(3, 2), Fr(3, 2), Fr(3, 2)]))
        print("p = 3, chart C4, %d sampled cells: failures at q = 7479/5000: %d ; at q = 3/2: %d" % (n0, f0, f1), flush=True)
        good &= f0 == 0 and f1 > 0
        R6, jobs6, _ = jobs_for("p6", out=quiet)
        sample = random.sample(jobs6, 40)
        f0, n0 = count(pool, sample)
        f1, n1 = count(pool, with_R(sample, [Fr(6), Fr(6, 5), Fr(6, 5), Fr(6, 5)]))
        print("p = 6, %d sampled cells: failures at q = 29787/25000: %d ; at q = 6/5: %d" % (n0, f0, f1), flush=True)
        good &= f0 == 0 and f1 > 0
        qc = Fr(11914903, 10000000)
        f2, n2 = count(pool, with_R(jobs6, [Fr(6), qc, qc, qc]))
        print("p = 6, all %d cells at q = %s: failures %d (some must fail)" % (n2, float(qc), f2), flush=True)
        good &= f2 > 0
    print("CONTROLS BEHAVE AS EXPECTED" if good else "UNEXPECTED CONTROL RESULT", "[%.0f s]" % (time.time() - t0))
