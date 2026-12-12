"""LSGDR (Sasaki, Tangkaratt & Sugiyama, 2015), translated from the authors' MATLAB code.

Source (git-ignored, ``refs/author_code/LSGDR/LSGDR/``): ``MedianDiff.m``,
``MedianDiffDim.m``, ``LSLDG.m``, ``LSLCG.m``, ``LSGDR.m``, ``demo.m``; paper
``refs/papers/2015-Sasaki-etal.txt`` (Sec. 3.1 LSLCG, 3.2 CV, 3.3 LSGDR).

The translation is line by line and keeps the MATLAB conventions internally:
data matrices are ``dim x samples`` (X is (dx, n), Y is (dy, n)), the
difference tensor is centre-minus-sample, CV fold labels are 1..cvfold, and
ties in ``min`` go to the first index. Two deliberate points of fidelity:

* ``LSLCG.m`` fills ``op`` (bnum, sigma_list = linspace(3,10,10),
  lambda_list = logspace(-6,1,10), cvfold) *before* calling ``LSLDG(X, op)``,
  so inside LSGDR the log-density-gradient stage uses LSLCG's grids, not
  LSLDG's own defaults (logspace(-0.3,1,10), logspace(-1,1,10)). ``lslcg``
  reproduces this.
* ``randperm`` is the only randomness. The MATLAB call order inside
  ``LSLCG`` is: LSLDG centres, LSLDG CV permutation, LSLCG x-centres, LSLCG
  y-centres, LSLCG CV permutation. Those five permutations can be passed
  explicitly (0-based) through ``idx`` for exact parity with MATLAB; missing
  ones are drawn from ``numpy.random.default_rng(seed)`` in that order.

``linsolve`` (square: LU with partial pivoting) is ``numpy.linalg.solve``
(LAPACK gesv), batched over the lambda grid; results agree with MATLAB up to
rounding amplified by the conditioning of K + lambda I.

Not translated: the ``X_test``/``Y_test`` arguments of ``LSLCG.m`` (unused by
``LSGDR.m``; with their defaults the ``nargin<3`` branch recomputes identical
quantities).
"""

import time

import numpy as np

from ..utils.metrics import second_moment, top_eigvecs

VERSION = 'lsgdr-matlab-translation-v1'


# --------------------------------------------------------------------- helpers
def _as_dim_samples(A):
    A = np.asarray(A, dtype=np.float64)
    return A[None, :] if A.ndim == 1 else A


def _matlab_argmin(a, axis):
    """Index of the minimum as MATLAB ``min`` returns it (NaNs ignored, first tie)."""
    a = np.where(np.isnan(a), np.inf, a)
    return np.argmin(a, axis=axis)


def _cv_index(n, cvfold, perm):
    """``cv_split(randperm(n))`` with cv_split = floor((0:n-1)*cvfold/n)+1 (labels 1..cvfold)."""
    cv_split = np.floor(np.arange(n) * cvfold / n).astype(int) + 1
    return cv_split[np.asarray(perm, dtype=int)]


def _center_diff(C, X):
    """XC_diff with MATLAB's (bnum, samples, dim) stored as (dim, bnum, samples): C(d,b) - X(d,i)."""
    return C[:, :, None] - X[:, None, :]


def _solve_lambdas(K, h, lambdas):
    """``linsolve(K + lambda*eye, h)`` for every lambda in the grid -> (L, b)."""
    b = K.shape[0]
    A = K[None] + np.asarray(lambdas)[:, None, None] * np.eye(b)[None]
    return np.linalg.solve(A, np.broadcast_to(h[:, None], (len(lambdas), b, 1)))[..., 0]


def _cv_select(score_cv, sigma_list, lambda_list, med):
    """``[tmp, li] = min(mean(score_cv,3),[],2); [~, si] = min(tmp)`` -> (sigma, lambda, si, li)."""
    mean_cv = score_cv.mean(axis=2)
    li = _matlab_argmin(mean_cv, axis=1)
    tmp = mean_cv[np.arange(len(sigma_list)), li]
    si = int(_matlab_argmin(tmp, axis=0))
    return med * sigma_list[si], lambda_list[li[si]], si, int(li[si])


# ------------------------------------------------------------ MedianDiff(.m)
def median_diff(X):
    """``MedianDiff.m``: median of |x_i - x_j| over all n^2 pairs and all rows of X (dim, n)."""
    X = _as_dim_samples(X)
    diff = X.T[:, None, :] - X.T[None, :, :]          # (n, n, dim)
    return float(np.median(np.abs(diff)))


def median_diff_dim(X):
    """``MedianDiffDim.m``: per-row median of |x_di - x_dj| over all n^2 pairs -> (dim,)."""
    X = _as_dim_samples(X)
    return np.array([np.median(np.abs(x[:, None] - x[None, :])) for x in X])


# ------------------------------------------------------------------ LSLDG.m
def _fill_op(op, n, sigma_list, lambda_list):
    op = dict(op or {})
    op.setdefault('bnum', min(n, 100))
    op.setdefault('sigma_list', sigma_list)
    op.setdefault('lambda_list', lambda_list)
    op.setdefault('cvfold', 5)
    op['sigma_list'] = np.asarray(op['sigma_list'], dtype=np.float64).ravel()
    op['lambda_list'] = np.asarray(op['lambda_list'], dtype=np.float64).ravel()
    op['bnum'], op['cvfold'] = int(op['bnum']), int(op['cvfold'])
    return op


def lsldg(X, op=None, cind=None, cv_perm=None, cv_index=None, rng=None):
    """``LSLDG.m``: least-squares log-density gradient, g(d, i) ~ d/dx_d log p(x_i).

    X: (dim, n). ``cind`` (bnum,) 0-based centre indices = randperm(n, bnum)-1;
    ``cv_perm`` (n,) 0-based permutation = randperm(n)-1, or ``cv_index`` (n,)
    fold labels 1..cvfold directly. Missing ones are drawn from ``rng``.
    Returns dict(g=(dim, n), theta=(dim, bnum), C, sigma, lambda, cind,
    cv_index, op).
    """
    X = _as_dim_samples(X)
    dim, n = X.shape
    op = _fill_op(op, n, np.logspace(-0.3, 1, 10), np.logspace(-1, 1, 10))
    rng = np.random.default_rng() if rng is None else rng
    bnum, sigma_list, lambda_list, cvfold = (op['bnum'], op['sigma_list'],
                                             op['lambda_list'], op['cvfold'])

    cind = rng.permutation(n)[:bnum] if cind is None else np.asarray(cind, dtype=int)
    C = X[:, cind]
    XC_diff = _center_diff(C, X)                       # (dim, bnum, n)
    XC_dist = np.sum(XC_diff**2, axis=0)               # (bnum, n)

    if cv_index is None:
        cv_perm = rng.permutation(n) if cv_perm is None else cv_perm
        cv_index = _cv_index(n, cvfold, cv_perm)
    cv_index = np.asarray(cv_index, dtype=int)
    folds = [(cv_index != kk, cv_index == kk) for kk in range(1, cvfold + 1)]

    MedX = median_diff_dim(X)
    sigma, lam = np.zeros(dim), np.zeros(dim)
    for dd in range(dim):
        score_cv = np.zeros((len(sigma_list), len(lambda_list), cvfold))
        D = XC_diff[dd]
        for si, s in enumerate(sigma_list):
            sigma_tmp = MedX[dd] * s
            GauKer = np.exp(-XC_dist / (2 * sigma_tmp**2))
            psi_all = D * GauKer
            phi_all = (1 - D**2 / sigma_tmp**2) * GauKer
            for kk, (tr, te) in enumerate(folds):
                psi_train, phi_train = psi_all[:, tr], phi_all[:, tr]
                K_train = psi_train @ psi_train.T / psi_train.shape[1]
                h_train = phi_train.mean(axis=1)
                psi_test, phi_test = psi_all[:, te], phi_all[:, te]
                K_test = psi_test @ psi_test.T / psi_test.shape[1]
                h_test = phi_test.mean(axis=1)
                thetah = _solve_lambdas(K_train, h_train, lambda_list)      # (L, b)
                term1 = np.einsum('lb,bc,lc->l', thetah, K_test, thetah)
                term2 = thetah @ h_test
                score_cv[si, :, kk] = term1 - 2 * term2
        sigma[dd], lam[dd], _, _ = _cv_select(score_cv, sigma_list, lambda_list, MedX[dd])

    theta = np.zeros((bnum, dim))
    g = np.zeros((dim, n))
    for dd in range(dim):
        GauKer = np.exp(-XC_dist / (2 * sigma[dd]**2))
        psi = XC_diff[dd] * GauKer
        phi = (1 - XC_diff[dd]**2 / sigma[dd]**2) * GauKer
        K = psi @ psi.T / psi.shape[1]
        h = phi.mean(axis=1)
        theta[:, dd] = np.linalg.solve(K + lam[dd] * np.eye(bnum), h)
        g[dd, :] = theta[:, dd] @ psi
    return dict(g=g, theta=theta.T, C=C, sigma=sigma, lam=lam, cind=cind,
                cv_index=cv_index, op=op)


lslgd = lsldg   # name used in the task spec


# ------------------------------------------------------------------ LSLCG.m
def lslcg(Y, X, op=None, idx=None, rng=None):
    """``LSLCG.m``: least-squares log conditional-density gradient.

    g(d, i) ~ d/dx_d log p(y_i | x_i), the d-score of the AMS notation.
    Y: (dy, n) or (n,); X: (dim, n). ``idx`` may hold the five MATLAB
    ``randperm`` outputs, 0-based: 'ldg_cind', 'ldg_cv_perm', 'lcg_cind_x',
    'lcg_cind_y', 'lcg_cv_perm' (or fold labels 1..cvfold as 'ldg_cv_index' /
    'lcg_cv_index'); missing ones are drawn from ``rng`` in MATLAB call order.
    Returns dict(g=(dim, n), alpha=(bnum, dim), Cx, Cy, sigma, lam, MedY, op,
    ldg=lsldg output, idx=all indices used).
    """
    X, Y = _as_dim_samples(X), _as_dim_samples(Y)
    dim, n = X.shape
    op = _fill_op(op, n, np.linspace(3, 10, 10), np.logspace(-6, 1, 10))
    rng = np.random.default_rng() if rng is None else rng
    idx = dict(idx or {})
    bnum, sigma_list, lambda_list, cvfold = (op['bnum'], op['sigma_list'],
                                             op['lambda_list'], op['cvfold'])

    # log-density gradient estimation (receives LSLCG's filled op, as in MATLAB)
    ldg = lsldg(X, op, cind=idx.get('ldg_cind'), cv_perm=idx.get('ldg_cv_perm'),
                cv_index=idx.get('ldg_cv_index'), rng=rng)
    gL = ldg['g']

    # centers
    cind = idx.get('lcg_cind_x')
    cind = rng.permutation(n)[:bnum] if cind is None else np.asarray(cind, dtype=int)
    cind2 = idx.get('lcg_cind_y')
    cind2 = rng.permutation(n)[:bnum] if cind2 is None else np.asarray(cind2, dtype=int)
    Cx, Cy = X[:, cind], Y[:, cind2]

    XC_diff = _center_diff(Cx, X)                      # (dim, bnum, n)
    XC_dist = np.sum(XC_diff**2, axis=0)
    YC_dist = np.sum(Cy**2, axis=0)[:, None] + np.sum(Y**2, axis=0)[None, :] - 2 * Cy.T @ Y

    cv_index = idx.get('lcg_cv_index')
    if cv_index is None:
        cv_perm = idx.get('lcg_cv_perm')
        cv_perm = rng.permutation(n) if cv_perm is None else cv_perm
        cv_index = _cv_index(n, cvfold, cv_perm)
    cv_index = np.asarray(cv_index, dtype=int)
    folds = [(cv_index != kk, cv_index == kk) for kk in range(1, cvfold + 1)]

    MedY, MedX = median_diff(Y), median_diff_dim(X)
    sigma, lam = np.zeros(dim), np.zeros(dim)
    GauKerY = np.exp(-YC_dist / (2 * MedY**2))
    for dd in range(dim):
        score_cv = np.zeros((len(sigma_list), len(lambda_list), cvfold))
        D = XC_diff[dd]
        for si, s in enumerate(sigma_list):
            sigma_tmp = MedX[dd] * s
            GauKer = GauKerY * np.exp(-XC_dist / (2 * sigma_tmp**2))
            phi_all = D * GauKer / sigma_tmp**2
            for kk, (tr, te) in enumerate(folds):
                psi_train = GauKer[:, tr]
                phi_train = phi_all[:, tr]
                K_train = psi_train @ psi_train.T / psi_train.shape[1]
                h_train = np.mean(phi_train + psi_train * gL[dd, tr][None, :], axis=1)
                psi_test = GauKer[:, te]
                phi_test = phi_all[:, te]
                K_test = psi_test @ psi_test.T / psi_test.shape[1]
                h_test = np.mean(phi_test + psi_test * gL[dd, te][None, :], axis=1)
                alphah = -_solve_lambdas(K_train, h_train, lambda_list)    # (L, b)
                term1 = np.einsum('lb,bc,lc->l', alphah, K_test, alphah)
                term2 = alphah @ h_test
                score_cv[si, :, kk] = term1 + 2 * term2
        sigma[dd], lam[dd], _, _ = _cv_select(score_cv, sigma_list, lambda_list, MedX[dd])

    alpha = np.zeros((bnum, dim))
    g = np.zeros((dim, n))
    for dd in range(dim):
        GauKer = GauKerY * np.exp(-XC_dist / (2 * sigma[dd]**2))
        psi = GauKer
        phi = XC_diff[dd] * GauKer / sigma[dd]**2
        K = psi @ psi.T / psi.shape[1]
        h = np.mean(phi + psi * gL[dd][None, :], axis=1)
        alpha[:, dd] = -np.linalg.solve(K + lam[dd] * np.eye(bnum), h)
        g[dd, :] = alpha[:, dd] @ psi
    used = dict(ldg_cind=ldg['cind'], ldg_cv_index=ldg['cv_index'], lcg_cind_x=cind,
                lcg_cind_y=cind2, lcg_cv_index=cv_index)
    return dict(g=g, alpha=alpha, Cx=Cx, Cy=Cy, sigma=sigma, lam=lam, MedY=MedY,
                op=op, ldg=ldg, idx=used)


# ------------------------------------------------------------------ LSGDR.m
def lsgdr(Y, X, dz, op=None, idx=None, rng=None, return_fit=False):
    """``LSGDR.m``: B = top-dz eigenvectors of g g'/n, g from LSLCG. -> (dim, dz)."""
    fit = lslcg(Y, X, op, idx=idx, rng=rng)
    g = fit['g']
    B = top_eigvecs(g @ g.T / g.shape[1], dz)[0]
    return (B, fit) if return_fit else B


# ------------------------------------------------------------- AMS interface
def fit_sasaki_rbf(V0, Y0, ctx=None, cfg=None, seed=0):
    """AMS estimator ``sasaki_rbf``: LSGDR on the control sample.

    V0: (n0, p), Y0: (n0,) or (n0, dy). ``cfg`` keys (all optional, MATLAB
    defaults): bnum, sigma_list, lambda_list, cvfold, and ``idx`` (explicit
    0-based randperm outputs, see ``lslcg``). Randomness: default_rng(seed).
    Returns dict(H=(p, p) = (1/n0) sum_i d_i d_i' (= g g'/n in LSGDR.m),
    d=(n0, p) LSLCG estimate of grad_v log q(y|v), info).
    """
    cfg = dict(cfg or {})
    t0 = time.time()
    X = np.asarray(V0, dtype=np.float64).T
    Y = np.asarray(Y0, dtype=np.float64)
    Y = Y[None, :] if Y.ndim == 1 else Y.T
    op = {key: cfg[key] for key in ('bnum', 'sigma_list', 'lambda_list', 'cvfold')
          if cfg.get(key) is not None}
    fit = lslcg(Y, X, op, idx=cfg.get('idx'), rng=np.random.default_rng(seed))
    d = fit['g'].T
    H = second_moment(d)
    info = dict(method='sasaki_rbf', version=VERSION, seed=int(seed),
                runtime_sec=time.time() - t0, bnum=fit['op']['bnum'],
                cvfold=fit['op']['cvfold'],
                sigma_list=fit['op']['sigma_list'].tolist(),
                lambda_list=fit['op']['lambda_list'].tolist(),
                lcg_sigma=fit['sigma'].tolist(), lcg_lambda=fit['lam'].tolist(),
                ldg_sigma=fit['ldg']['sigma'].tolist(), ldg_lambda=fit['ldg']['lam'].tolist(),
                median_y=fit['MedY'])
    return dict(H=H, d=d, info=info)
