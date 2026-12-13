"""Appendix B, part (a): exact check of the staircase of 60 bound vectors (p_j, q_j, q_j, q_j).

Reads code/data/four_goods_near/staircase.json.gz and checks, in exact rational arithmetic:
  * the staircase conditions p_{-1} = 2 < p_0 < ... < p_59 = 9391/2500 and q_j >= (99/100) p_{j-1}/(p_{j-1} - 1);
  * for every point, that its cells are exactly the leaves of a bisection tree of the two direction cones;
  * every cell certificate (cell_check.check_cell), with 4 worker processes.
Usage (from the repository root): python3 -I -B code/four_goods_near/check_staircase.py [--sample K]
(--sample K checks K random cells per point instead of all; the saved output is the full run)."""
import gzip
import json
import os
import random
import sys
import time
from fractions import Fraction as Fr
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cell_check import check_cell, covers  # noqa: E402

DATA = os.path.join(HERE, "..", "data", "four_goods_near", "staircase.json.gz")


def job(args):
    cell, R = args
    ok, msg = check_cell(cell, R)
    return ok, msg


if __name__ == "__main__":
    k = int(sys.argv[sys.argv.index("--sample") + 1]) if "--sample" in sys.argv else None
    t0 = time.time()
    pts = json.load(gzip.open(DATA))["points"]
    T = Fr(99, 100)
    pw = lambda p: p / (p - 1)  # noqa: E731
    prev = Fr(2)
    bad = 0
    ncell = 0
    allok = True
    random.seed(1)
    with Pool(4) as pool:
        for j, P in enumerate(pts):
            p, q = Fr(P["p"]), Fr(P["q"])
            R = [Fr(v) for v in P["R"]]
            stair = R == [p, q, q, q] and p > prev and q >= T * pw(prev)
            cov = P["failed"] == 0 and covers(P["cells"])
            cells = P["cells"] if k is None else random.sample(P["cells"], min(k, len(P["cells"])))
            res = pool.map(job, [(c, R) for c in cells])
            nb = sum(1 for ok, _ in res if not ok)
            for (ok, msg) in res:
                if not ok:
                    print("   CELL FAILED", msg)
            bad += nb
            ncell += len(cells)
            allok &= stair and cov and nb == 0
            print("%2d p = %-11s (%.4f) q = %-13s (%.6f)  staircase %s  cover %s  cells %3d  checked %3d  failed %d"
                  % (j, p, float(p), q, float(q), stair, cov, len(P["cells"]), len(cells), nb), flush=True)
            prev = p
    print("points:", len(pts), "; last p =", prev, "=", float(prev), "; total cells:",
          sum(len(P["cells"]) for P in pts), "; cells checked:", ncell, "; failures:", bad)
    print("covers 2 < R_s <= %s with R_h <= 0.99 R_s/(R_s - 1)" % prev)
    print("ALL CHECKS PASSED" if allok and prev == Fr(9391, 2500) and len(pts) == 60 else "SOME CHECK FAILED",
          "[%.0f s]" % (time.time() - t0))
