"""Parity check: Python dMAVE (models/dmave.py) vs CRAN MAVE csMAVE (R).

Usage:
    .venv/bin/python scripts/checks/check_dmave_r.py [--big] [--method csmave]

Cases (seeded numpy draws, written as CSV and fed to both implementations):
  doc     the package's documented example: n=400, p=5, x ~ N(0, I),
          y = x b1 + (x b2) eps, b1 = (1,1,0,0,0), b2 = (0,0,1,1,0); truth d=2.
  quad10  quadratic single index: n=500, p=10, x ~ N(0, I),
          y = (a'x)^2 + 0.5 eps, a = (1,1,0,...)/sqrt 2; truth d=1.
  mix20   non-Gaussian covariates, p=20, n=600 (DGP of ams_mixture_v1 at
          smaller p): Z iid .5N(-.8,.36)+.5N(.8,.36), x = Q Z, y=(a'x)^2+eps.
  screen  p=60, n=300: p > ceil(n/log n) = 53, so the dCor screening path runs.
  big     (--big) the same at p=100, n=700 (AMS control-sample size), runtime.

Reported per case and d: ||P_py - P_R||_F (projection distance), cos2 of each
estimate to the truth (``utils.metrics.subspace_cos2``), runtimes. Case files go
to a temporary directory; nothing is written to the repository.

Requires the private R library refs/author_code/Rlib with MAVE installed:
    R CMD INSTALL -l refs/author_code/Rlib refs/author_code/MAVE_cran/MAVE.tar.gz
"""

import argparse
import os
import subprocess
import tempfile
import time

import numpy as np

from causal_embedding.models.dmave import dmave_path
from causal_embedding.utils.metrics import subspace_cos2

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R_SCRIPT = os.path.join(ROOT, "scripts", "checks", "check_dmave_r.R")


def proj(B):
    Q = np.linalg.qr(B)[0]
    return Q @ Q.T


def case_doc(rng):
    n, p = 400, 5
    x = rng.standard_normal((n, p))
    b1 = np.array([1, 1, 0, 0, 0.0])
    b2 = np.array([0, 0, 1, 1, 0.0])
    y = x @ b1 + (x @ b2) * rng.standard_normal(n)
    return x, y, np.c_[b1, b2], 3


def case_quad(rng, n=500, p=10):
    x = rng.standard_normal((n, p))
    a = np.zeros(p)
    a[:2] = 1 / np.sqrt(2)
    y = (x @ a) ** 2 + 0.5 * rng.standard_normal(n)
    return x, y, a[:, None], 2


def case_mix(rng, n, p):
    Z = np.where(rng.random((n, p)) < 0.5, -0.8, 0.8) + 0.6 * rng.standard_normal((n, p))
    Q = np.linalg.qr(rng.standard_normal((p, p)))[0]
    x = Z @ Q.T
    a = rng.standard_normal(p)
    a /= np.linalg.norm(a)
    y = (x @ a) ** 2 + rng.standard_normal(n)
    return x, y, a[:, None], 2


def run_r(case_dir, method, max_dim, screen):
    t0 = time.time()
    subprocess.run(["Rscript", R_SCRIPT, case_dir, method, str(max_dim),
                    "NA" if screen is None else str(screen)], check=True)
    wall = time.time() - t0
    rt = float(open(os.path.join(case_dir, "r_time.txt")).read())
    dirs = [np.loadtxt(os.path.join(case_dir, f"r_dir_{d}.csv"), delimiter=",",
                       ndmin=2) for d in range(1, max_dim + 1)]
    return dirs, rt, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", action="store_true")
    ap.add_argument("--method", default="csmave")
    ap.add_argument("--max-dim", type=int, default=None,
                    help="max.dim passed to both (default: per-case)")
    args = ap.parse_args()
    cases = [("doc", case_doc(np.random.default_rng(1))),
             ("quad10", case_quad(np.random.default_rng(2))),
             ("mix20", case_mix(np.random.default_rng(3), 600, 20)),
             ("screen", case_mix(np.random.default_rng(5), 300, 60))]
    if args.big:
        cases.append(("big100", case_mix(np.random.default_rng(4), 700, 100)))
    tmp = tempfile.mkdtemp(prefix="dmave_parity_")
    print(f"case files: {tmp}")
    print(f"{'case':8s} {'d':>2s} {'||P_py-P_R||_F':>15s} {'cos2_py':>8s} "
          f"{'cos2_R':>8s} {'t_py':>7s} {'t_R':>7s}")
    for name, (x, y, truth, max_dim) in cases:
        if args.max_dim is not None:
            max_dim = args.max_dim
        cd = os.path.join(tmp, name)
        os.makedirs(cd)
        np.savetxt(os.path.join(cd, "x.csv"), x, delimiter=",", fmt="%.17g")
        np.savetxt(os.path.join(cd, "y.csv"), y[:, None], delimiter=",", fmt="%.17g")
        # re-read so both sides see identical (rounded) numbers
        x = np.loadtxt(os.path.join(cd, "x.csv"), delimiter=",")
        y = np.loadtxt(os.path.join(cd, "y.csv"), delimiter=",")
        t0 = time.time()
        res = dmave_path(x, y, max_dim=max_dim, method=args.method)
        t_py = time.time() - t0
        r_dirs, t_r, _ = run_r(cd, args.method, max_dim, None)
        k = truth.shape[1]
        for d in range(1, max_dim + 1):
            Bp, Br = res["dirs"][d - 1], r_dirs[d - 1]
            dist = np.linalg.norm(proj(Bp) - proj(Br))
            tag = "*" if d == k else " "
            c_py = subspace_cos2(Bp, truth) if d >= k else subspace_cos2(truth, Bp)
            c_r = subspace_cos2(Br, truth) if d >= k else subspace_cos2(truth, Br)
            print(f"{name:8s} {d:2d}{tag} {dist:15.3e} {c_py:8.4f} {c_r:8.4f} "
                  f"{t_py:7.2f} {t_r:7.2f}")
        print(f"{'':8s} seq={res['info']['seq']} n_pc={res['info']['n_pc']} "
              f"sweeps={res['info']['n_sweeps']}")


if __name__ == "__main__":
    main()
