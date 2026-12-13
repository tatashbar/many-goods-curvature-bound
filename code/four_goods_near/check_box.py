"""Appendix B, part (b) and the cell counts of the remark on cost: exact check of the boxes
(6, 1.191, 1.191, 1.191) (176 cells) and (6, 1.188, 1.188, 1.188) (62 cells).

Reads code/data/four_goods_near/box_p6_q1191.json.gz and box_p6_q1188.json.gz; checks that the cells are
exactly the leaves of a bisection tree of the two direction cones and checks every cell certificate in exact
rational arithmetic (cell_check.check_cell), with 4 worker processes.
Usage (from the repository root): python3 -I -B code/four_goods_near/check_box.py"""
import gzip
import json
import os
import sys
import time
from fractions import Fraction as Fr
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cell_check import check_cell, covers  # noqa: E402

DATA = os.path.join(HERE, "..", "data", "four_goods_near")


def job(args):
    cell, R = args
    return check_cell(cell, R)


if __name__ == "__main__":
    t0 = time.time()
    allok = True
    with Pool(4) as pool:
        for f in ("box_p6_q1191.json.gz", "box_p6_q1188.json.gz"):
            B = json.load(gzip.open(os.path.join(DATA, f)))
            R = [Fr(v) for v in B["R"]]
            cov = B["failed"] == 0 and covers(B["cells"])
            res = pool.map(job, [(c, R) for c in B["cells"]])
            nb = sum(1 for ok, _ in res if not ok)
            print("box R = (%s): cells %d, cover %s, failed %d" % (", ".join(str(v) for v in R), len(B["cells"]),
                                                                   cov, nb), flush=True)
            allok &= cov and nb == 0
    print("ALL CHECKS PASSED" if allok else "SOME CHECK FAILED", "[%.0f s]" % (time.time() - t0))
