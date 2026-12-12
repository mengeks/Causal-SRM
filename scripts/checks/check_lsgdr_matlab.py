"""Parity check: Python LSGDR translation vs the authors' original MATLAB code.

Generates the ``demo.m`` setting (n=300, dx=10, dz=2, Y = x1^2 + x2^2 + 0.3 eps),
draws the five ``randperm`` outputs once, and runs
  * the Python translation (``causal_embedding.models.lsgdr``) with those indices;
  * the UNMODIFIED author files (``refs/author_code/LSGDR/LSGDR``) through
    ``scripts/checks/lsgdr_matlab/run_lsgdr_fixed.m``, whose shim ``randperm.m``
    returns the same indices.
Compares MedianDiff/MedianDiffDim, LSLDG gL / sigma / lambda, LSLCG g / sigma /
lambda and B (projection distance ||BB' - B_m B_m'||_F), and reports the
demo ``Err`` of both. Optionally (``--demo-seeds``) runs demo.m's body with
MATLAB's own randperm over several rng seeds for the reference Err level.

Usage:
  .venv/bin/python scripts/checks/check_lsgdr_matlab.py [--seed 0] [--demo-seeds 5]
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import scipy.io as sio

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from causal_embedding.models import lsgdr as L  # noqa: E402

AUTHOR_DIR = os.path.join(ROOT, 'refs', 'author_code', 'LSGDR', 'LSGDR')
MATLAB_DIR = os.path.join(ROOT, 'scripts', 'checks', 'lsgdr_matlab')


def demo_data(seed, n=300, dx=10, dz=2):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((dx, n))
    Y = (X[0]**2 + X[1]**2 + 0.3 * rng.standard_normal(n))[None, :]
    B_true = np.zeros((dx, dz))
    B_true[0, 0] = B_true[1, 1] = 1
    return X, Y, B_true


def proj_err(B, B_true):
    return float(np.linalg.norm(B @ B.T - B_true @ B_true.T, 'fro'))


def run_matlab(cmd, cwd):
    exe = shutil.which('matlab')
    if exe is None:
        return None, 'matlab not found on PATH'
    t0 = time.time()
    r = subprocess.run([exe, '-singleCompThread', '-batch', cmd], cwd=cwd, capture_output=True, text=True,
                       timeout=900)
    if r.returncode != 0:
        return None, (r.stdout + r.stderr)[-2000:]
    return time.time() - t0, r.stdout


def rel(a, b):
    return float(np.max(np.abs(a - b)) / (np.max(np.abs(b)) + 1e-300))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--demo-seeds', type=int, default=5)
    args = ap.parse_args()

    X, Y, B_true = demo_data(args.seed)
    dx, n = X.shape
    dz = B_true.shape[1]
    bnum = min(n, 100)
    rng = np.random.default_rng(args.seed + 1000)
    idx = dict(ldg_cind=rng.permutation(n)[:bnum], ldg_cv_perm=rng.permutation(n),
               lcg_cind_x=rng.permutation(n)[:bnum], lcg_cind_y=rng.permutation(n)[:bnum],
               lcg_cv_perm=rng.permutation(n))

    t0 = time.time()
    B_py, fit = L.lsgdr(Y, X, dz, idx=idx, return_fit=True)
    t_py = time.time() - t0
    print(f'Python LSGDR: {t_py:.2f}s, Err = {proj_err(B_py, B_true):.6f}')

    tmp = tempfile.mkdtemp(prefix='lsgdr_parity_')
    infile, outfile = os.path.join(tmp, 'in.mat'), os.path.join(tmp, 'out.mat')
    sio.savemat(infile, dict(X=X, Y=Y, dz=float(dz),
                             **{k: (v + 1).astype(np.float64) for k, v in idx.items()}))
    cmd = (f"addpath('{MATLAB_DIR}'); "
           f"run_lsgdr_fixed('{infile}', '{outfile}', '{AUTHOR_DIR}')")
    t_m, log = run_matlab(cmd, cwd=tmp)
    if t_m is None:
        print('MATLAB could not run; falling back to invariants only.\n', log)
        g = fit['g']
        H = g @ g.T / n
        print('invariants: H symmetric PSD:', np.allclose(H, H.T),
              np.linalg.eigvalsh(H).min() > -1e-10,
              '| B orthonormal:', np.allclose(B_py.T @ B_py, np.eye(dz)),
              '| sigma in grid:', bool(np.all(np.min(np.abs(
                  (fit['sigma'] / L.median_diff_dim(X))[:, None]
                  - fit['op']['sigma_list'][None, :]), axis=1) < 1e-10)))
        return 1
    M = sio.loadmat(outfile)
    print(f'MATLAB (3 runs: LSGDR, LSLCG, LSLDG): {t_m:.1f}s wall incl. startup; '
          f'randperm shim calls = {int(M["calls_lsgdr"])}, {int(M["calls_lslcg"])}, '
          f'{int(M["calls_lsldg"])} (expect 5, 5, 2)')

    B_m = M['B']
    rows = [
        ('MedianDiff(Y)', abs(L.median_diff(Y) - float(M['MedY'])), None),
        ('MedianDiffDim(X)', np.max(np.abs(L.median_diff_dim(X) - M['MedX'].ravel())), None),
        ('LSLDG sigma', np.max(np.abs(fit['ldg']['sigma'] - M['sigmaL'].ravel())), None),
        ('LSLDG lambda', np.max(np.abs(fit['ldg']['lam'] - M['lambdaL'].ravel())), None),
        ('LSLDG gL', np.max(np.abs(fit['ldg']['g'] - M['gL'])), rel(fit['ldg']['g'], M['gL'])),
        ('LSLDG theta', np.max(np.abs(fit['ldg']['theta'] - M['theta'])),
         rel(fit['ldg']['theta'], M['theta'])),
        ('LSLCG sigma', np.max(np.abs(fit['sigma'] - M['sigma'].ravel())), None),
        ('LSLCG lambda', np.max(np.abs(fit['lam'] - M['lambda'].ravel())), None),
        ('LSLCG g', np.max(np.abs(fit['g'] - M['g'])), rel(fit['g'], M['g'])),
        ('LSLCG alpha', np.max(np.abs(fit['alpha'] - M['alpha'])), rel(fit['alpha'], M['alpha'])),
        ('B: ||BB\'-BmBm\'||_F', proj_err(B_py, B_m), None),
    ]
    print(f'\n{"quantity":<24}{"max abs diff":>14}{"rel (max)":>12}')
    for name, a, r in rows:
        print(f'{name:<24}{a:>14.3e}{"" if r is None else f"{r:>12.3e}"}')
    print(f'\nErr (demo metric): Python {proj_err(B_py, B_true):.6f}  '
          f'MATLAB {proj_err(B_m, B_true):.6f}')
    print('sigma choices LSLCG (in units of MedX):',
          np.round(M['sigma'].ravel() / M['MedX'].ravel(), 4).tolist())
    print('lambda choices LSLCG:', M['lambda'].ravel().tolist())

    if args.demo_seeds > 0:
        seeds = ' '.join(str(s) for s in range(1, args.demo_seeds + 1))
        dfile = os.path.join(tmp, 'demo.mat')
        t_d, log = run_matlab(f"addpath('{MATLAB_DIR}'); demo_err('{AUTHOR_DIR}', [{seeds}], "
                              f"'{dfile}')", cwd=tmp)
        if t_d is not None:
            errs = sio.loadmat(dfile)['errs'].ravel()
            print(f'\nMATLAB demo.m Err over rng seeds 1..{args.demo_seeds} (own randperm):',
                  np.round(errs, 4).tolist(), f'mean {errs.mean():.4f}')
        else:
            print('demo run failed:', log)
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
