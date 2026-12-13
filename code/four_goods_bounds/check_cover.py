"""Appendix C, lower bounds on the four-good frontier: exact check of the certificate cover.

Usage (from the repository root):
  python3 -I -B code/four_goods_bounds/check_cover.py p6     (p = 6, q = 29787/25000 = 1.19148; all 1118 cells)
  python3 -I -B code/four_goods_bounds/check_cover.py p3     (p = 3, q = 7479/5000 = 1.4958; all 5394 cells)
  python3 -I -B code/four_goods_bounds/check_cover.py p3 --sample K
      (p = 3: all structural checks, all chart cells and K normal-form cells chosen at random with seed 1)
  Option --procs N sets the number of worker processes (default 4).
Reads only the JSON files code/data/four_goods_bounds/cover_<tag>.json.gz and chart_<tag>_C*.json.gz and checks,
in exact rational arithmetic (bernstein_check.check for every cell, 4 worker processes):
 (1) normal-form cover: certified leaves, excluded leaves and failed leaves partition both root triangles D1, D2
     (complete 4-ary midpoint-subdivision tree); every certified leaf passes the exact check (affine map
     y = (1,a,b,0) on D1, (t,1,u,0) on D2);
 (2) every chart: its certified (rho, sigma)-cells partition both root triangles of [0, rho_max] x [0, 1], no
     failures, every cell passes the exact check (chart map, degree 2);
 (3) every uncertified leaf of (1) lies inside the image of a chart of the same domain.
If all pass: for every nonconstant direction y there is a rational (z, c) with G_{k,S} - t m_{k,S} >= 0 (t > 0)
for all 32 pairs (k, S), hence z'Ky > 0 for every four-good equilibrium configuration with bounds (p, q, q, q).
The program also prints the cells with the smallest margins t."""
import gzip
import json
import os
import sys
import time
from fractions import Fraction as Fr
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bernstein_check import check  # noqa: E402
from charts import ydir, tri as ctri, in_image, dom as cdom  # noqa: E402
from cells import emb, tri as ntri  # noqa: E402

DATA = os.path.join(HERE, "..", "data", "four_goods_bounds")
FILES = {"p3": ["chart_p3_C1", "chart_p3_C2", "chart_p3_C3", "chart_p3_C4"],
         "p6": ["chart_p6_C2", "chart_p6_C3", "chart_p6_C4"]}


def load(name):
    return json.load(gzip.open(os.path.join(DATA, name + ".json.gz")))


def frac(x):
    return Fr(x)


def nf_leaf(L):
    d, path, cert = L
    dz, smode, extra, vals, t = cert
    return d, tuple(path), (dz, smode, extra, [frac(v) for v in vals], frac(t))


def complete_tree(keys, roots):
    pref = set((r, p[:i]) for r, p in keys for i in range(len(p) + 1))
    for (r, p) in keys:
        for i in range(len(p)):
            if (r, p[:i]) in keys:
                return False

    def rec(r, p):
        if (r, p) in keys:
            return True
        if (r, p) not in pref:
            return False
        return all(rec(r, p + (i,)) for i in range(4))
    return all(rec(r, ()) for r in roots)


def job(a):
    kind, R, key, T, cert = a
    if kind == 'nf':
        return check(R, lambda P: emb(key, P), T, cert, 1)
    return check(R, lambda P: ydir(key, P), T, cert, 2)


def jobs_for(tag, R=None, out=print):
    """read the files of one run; return (R, jobs, structural_ok, uncovered list, charts)"""
    F = load("cover_" + tag)
    charts = [load(f) for f in FILES[tag]]
    p, q = Fr(F["p"]), Fr(F["q"])
    if R is None:
        R = [p, q, q, q]
    leaves = [nf_leaf(L) for L in F["leaves"]]
    excluded = [(d, tuple(path)) for d, path in F["excluded"]]
    fails = [(d, tuple(path)) for d, path, *_ in F["fails"]]
    keys = set((d, p_) for d, p_, _ in leaves) | set(excluded) | set(fails)
    n_all = len(leaves) + len(excluded) + len(fails)
    comp = complete_tree(keys, ('D1', 'D2')) and len(keys) == n_all
    out("p = %s, q = %s = %s" % (p, q, float(q)))
    out("normal-form tree: %d certified, %d excluded, %d failed; partition %s"
        % (len(leaves), len(excluded), len(fails), "OK" if comp else "FAIL"))
    ok = comp
    jobs = [('nf', R, d, ntri(path), cert) for d, path, cert in leaves]
    for C in charts:
        assert Fr(C["p"]) == p and Fr(C["q"]) == q
        rho_max = Fr(C["rho_max"])
        cl = [(r, tuple(path), cert) for r, path, cert in C["leaves"]]
        ck = set((r, path) for r, path, _ in cl)
        cc = complete_tree(ck, (0, 1)) and len(C["fails"]) == 0 and len(ck) == len(cl)
        out("chart %s rho_max = %s: %d cells, %d failed; partition %s"
            % (C["chart"], rho_max, len(cl), len(C["fails"]), "OK" if cc else "FAIL"))
        ok &= cc
        for r, path, cert in cl:
            dz, smode, vals, t = cert
            jobs.append(('ch', R, C["chart"], ctri(rho_max, r, path),
                         (dz, smode, 0, [frac(v) for v in vals], frac(t))))
        C["rho_max_fr"] = rho_max
    unc = excluded + fails
    miss = 0
    for d, path in unc:
        T = ntri(path)
        if not any(cdom(C["chart"]) == d and all(in_image(C["chart"], C["rho_max_fr"], v) for v in T)
                   for C in charts):
            miss += 1
            out("  NOT COVERED %s %s" % (d, [tuple(map(str, v)) for v in T]))
    out("uncertified normal-form leaves: %d, inside a chart image: %d, missing %d" % (len(unc), len(unc) - miss, miss))
    ok &= miss == 0
    return R, jobs, ok


def run(tag, pool, sample=None):
    t0 = time.time()
    R, jobs, ok = jobs_for(tag, out=lambda s: print(s, flush=True))
    if sample is not None:
        import random
        random.seed(1)
        nf = [j for j in jobs if j[0] == 'nf']
        ch = [j for j in jobs if j[0] == 'ch']
        jobs = ch + random.sample(nf, min(sample, len(nf)))
        print("checking all %d chart cells and %d of the %d normal-form cells (random sample, seed 1)"
              % (len(ch), min(sample, len(nf)), len(nf)), flush=True)
    res = []
    for i, r in enumerate(pool.imap(job, jobs, chunksize=4), 1):
        res.append(r)
        if sample is not None and i % 500 == 0:
            print("  %d cells checked, failures so far %d  [%.0f s]" % (i, sum(1 for g, _ in res if not g),
                                                                    time.time() - t0), flush=True)
    nbad = 0
    for (kind, _, key, T, _), (good, why) in zip(jobs, res):
        if not good:
            nbad += 1
            print("  CELL FAILED", kind, key, [tuple(map(str, v)) for v in T], why)
    print("exact cell checks: %d cells, failures %d  [%.0f s]" % (len(jobs), nbad, time.time() - t0), flush=True)
    margins = sorted(((cert[4], kind, key, T) for kind, _, key, T, cert in jobs), key=lambda x: x[0])[:5]
    for t, kind, key, T in margins:
        cen = tuple(float(sum(v[i] for v in T) / 3) for i in range(2))
        print("  small margin t = %.3e  %s %s  cell centroid %s" % (float(t), kind, key, tuple(round(c, 4) for c in cen)))
    ok &= nbad == 0
    what = "ALL CHECKS PASSED" if ok else "SOME CHECK FAILED"
    if sample is not None:
        what += " (sampled run)"
    print(what + " for %s [%.0f s]" % (tag, time.time() - t0), flush=True)
    return ok


if __name__ == "__main__":
    tags = [a for a in sys.argv[1:] if a in FILES] or ["p6", "p3"]
    sample = int(sys.argv[sys.argv.index("--sample") + 1]) if "--sample" in sys.argv else None
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 4
    with Pool(procs) as pool:
        allok = all([run(t, pool, sample) for t in tags])
    if len(tags) > 1:
        print("ALL CHECKS PASSED" if allok else "SOME CHECK FAILED")
