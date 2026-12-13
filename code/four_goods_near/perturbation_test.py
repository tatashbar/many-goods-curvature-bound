"""Appendix B: the exact check rejects altered certificates.

Takes the middle cell of the box (6, 1.188, 1.188, 1.188) and checks it (cell_check.check_cell) as stored, with
one coordinate of the numerical solution x moved by 0.05, with p raised to 7, with q raised to 1.25 and with the
margin eps set to 10.  Only the first must pass.
Run from the repository root: python3 -I -B code/four_goods_near/perturbation_test.py"""
import copy
import gzip
import json
import os
import sys
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cell_check import check_cell  # noqa: E402

B = json.load(gzip.open(os.path.join(HERE, "..", "data", "four_goods_near", "box_p6_q1188.json.gz")))
R = [Fr(v) for v in B["R"]]
c = B["cells"][len(B["cells"]) // 2]
res = []
r0 = check_cell(c, R)[0]
print("stored certificate:", r0)
c2 = copy.deepcopy(c)
c2["x"][3] += 0.05
r1 = check_cell(c2, R)[0]
print("one coordinate of x moved by 0.05:", r1)
r2 = check_cell(c, [Fr(7)] + R[1:])[0]
print("p raised to 7:", r2)
r3 = check_cell(c, [R[0]] + [Fr(125, 100)] * 3)[0]
print("q raised to 1.25:", r3)
r4 = check_cell(c, R, eps_exact=Fr(10))[0]
print("eps set to 10:", r4)
print("CONTROLS BEHAVE AS EXPECTED" if (r0 and not (r1 or r2 or r3 or r4)) else "UNEXPECTED CONTROL RESULT")
