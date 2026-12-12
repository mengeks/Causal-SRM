"""Fast checks of the LSGDR translation (causal_embedding.models.lsgdr) on the demo.m setting.

Reference level: the authors' demo.m (MATLAB, own randperm, rng seeds 1..10) gave
Err = ||BB' - B0B0'||_F in [0.0013, 0.0298], mean 0.0168
(scripts/checks/check_lsgdr_matlab.py, 2026-12-10). Exact parity with MATLAB under
identical randperm draws is checked by that script, not here.
Run: .venv/bin/python -m pytest tests/test_lsgdr.py  or  .venv/bin/python tests/test_lsgdr.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from causal_embedding.models import lsgdr as L  # noqa: E402
from causal_embedding.utils.metrics import subspace_cos2  # noqa: E402


def _demo(seed, n=300, dx=10):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((dx, n))
    Y = X[0]**2 + X[1]**2 + 0.3 * rng.standard_normal(n)
    B_true = np.zeros((dx, 2))
    B_true[0, 0] = B_true[1, 1] = 1
    return X, Y, B_true


def test_median_helpers():
    X = np.array([[0., 1., 3.], [2., 2., 2.]])
    # |differences| over all 9 pairs incl. diagonal: row 0 -> 0,0,0,1,1,2,2,3,3
    assert np.allclose(L.median_diff_dim(X), [1., 0.])
    assert L.median_diff(X[:1]) == 1.0


def test_demo_subspace_error_small():
    errs = []
    for seed in (1, 2):
        X, Y, B_true = _demo(seed)
        B = L.lsgdr(Y, X, 2, rng=np.random.default_rng(seed))
        assert np.allclose(B.T @ B, np.eye(2), atol=1e-10)
        errs.append(np.linalg.norm(B @ B.T - B_true @ B_true.T, 'fro'))
    # same order as the MATLAB demo (max 0.03 over 10 seeds)
    assert max(errs) < 0.1, errs


def test_fit_interface_and_determinism():
    X, Y, B_true = _demo(3, n=200, dx=6)
    cfg = dict(sigma_list=[3., 6., 10.], lambda_list=[1e-3, 1e-1, 10.])
    out = L.fit_sasaki_rbf(X.T, Y, dict(k=2), cfg, seed=7)
    H, d = out['H'], out['d']
    assert H.shape == (6, 6) and d.shape == (200, 6)
    assert np.allclose(H, d.T @ d / 200) and np.allclose(H, H.T)
    assert np.linalg.eigvalsh(H).min() > -1e-10
    eigvec = np.linalg.eigh(H)[1][:, -2:]
    assert subspace_cos2(eigvec, B_true) > 0.9
    out2 = L.fit_sasaki_rbf(X.T, Y, dict(k=2), cfg, seed=7)
    assert np.array_equal(out2['d'], d)
    assert out['info']['lcg_sigma'] and out['info']['runtime_sec'] > 0


def test_explicit_indices_match_rng_draws():
    X, Y, _ = _demo(4, n=120, dx=4)
    n, b = 120, 100
    rng = np.random.default_rng(11)
    idx = dict(ldg_cind=rng.permutation(n)[:b], ldg_cv_perm=rng.permutation(n),
               lcg_cind_x=rng.permutation(n)[:b], lcg_cind_y=rng.permutation(n)[:b],
               lcg_cv_perm=rng.permutation(n))
    op = dict(sigma_list=[3., 10.], lambda_list=[1e-2, 1.])
    a = L.lslcg(Y, X, op, idx=idx)
    c = L.lslcg(Y, X, op, rng=np.random.default_rng(11))
    assert np.array_equal(a['g'], c['g'])
    # fold labels given directly are equivalent to the permutation
    cv = np.floor(np.arange(n) * 5 / n).astype(int) + 1
    idx2 = dict(idx, lcg_cv_index=cv[idx['lcg_cv_perm']])
    del idx2['lcg_cv_perm']
    assert np.array_equal(L.lslcg(Y, X, op, idx=idx2)['g'], a['g'])


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok', name)
