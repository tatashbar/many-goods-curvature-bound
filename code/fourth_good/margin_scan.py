"""Appendix A, Table of numerical estimates (floating point): minimum certificate margin over a grid of directions.

Bounds (p, q', q', r) on the goods (s, a, b, c) with q' = (1 - 10^-3) p/(p - 1).  Directions
y = (0, -(1 - tau), tau, eps).  For each (p, r) the program computes t*(y) (margin_lp.tstar, 60 cutting-plane
rounds) on one of two grids and prints the minimum and where it is attained:
  grid A: tau in {0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7}, eps in {+-0.001, +-0.002, +-0.004, +-0.006};
  grid B: tau in {0.1, 0.2, 0.3, 0.4}, eps in {-0.03, -0.02, -0.012, -0.008, -0.006, -0.004}.
A negative minimum indicates a singular equilibrium configuration with these bounds; a positive minimum on the
grid is not a proof of uniqueness.  Floating point (scipy HiGHS); 8 worker processes.
Run from the repository root: python3 -I -B code/fourth_good/margin_scan.py"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from margin_lp import tstar  # noqa: E402

GRIDS = {
    "A": [(tau, eps) for tau in (0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7)
          for eps in (-0.006, -0.004, -0.002, -0.001, 0.001, 0.002, 0.004, 0.006)],
    "B": [(tau, eps) for tau in (0.1, 0.2, 0.3, 0.4) for eps in (-0.03, -0.02, -0.012, -0.008, -0.006, -0.004)],
}
JOBS = [(3.0, 1.4, "B"), (4.0, 1.1, "B"), (4.0, 1.3, "A"), (5.0, 0.8, "B"), (5.0, 1.0, "A"),
        (6.0, 0.5, "B"), (6.0, 0.6, "A"), (6.0, 0.6, "B"), (6.0, 0.7, "A"),
        (7.0, 0.2, "A"), (7.0, 0.3, "A"), (8.0, 0.001, "A"), (8.0, 0.01, "A"), (8.0, 0.2, "A")]


def one(args):
    p, r, tau, eps = args
    q = p / (p - 1) * (1 - 1e-3)
    R = np.array([p, q, q, r])
    return tstar(np.array([0, -(1 - tau), tau, eps]), R, maxit=60)[0]


if __name__ == "__main__":
    t0 = time.time()
    tasks = [(p, r, tau, eps) for p, r, g in JOBS for tau, eps in GRIDS[g]]
    with Pool(8) as pool:
        res = pool.map(one, tasks, chunksize=1)
    pos = 0
    for p, r, g in JOBS:
        m = len(GRIDS[g])
        vals = [(v, (tau, eps)) for (_, _, tau, eps), v in zip(tasks[pos:pos + m], res[pos:pos + m])]
        pos += m
        v, arg = min(vals)
        print("p=%-4s r=%-6s grid %s (%2d directions): minimum margin %+.3e at (tau, eps) = %s  -> %s"
              % (p, r, g, len(vals), v, arg, "negative" if v < 0 else "positive"), flush=True)
    print("done [%.0f s]" % (time.time() - t0))
