"""Tests for the Yao et al. (2019) CIM translation (models/cim.py)."""

import numpy as np
import pytest
from scipy import integrate

from causal_embedding.models.cim import (
    bowman_foster_bandwidth, cim_directions, fit_yao_cim, j2_gaussian_kde,
    nested_direction_matrix, slice_labels)
from causal_embedding.utils.metrics import subspace_cos2, top_eigvecs


def _kde_and_grad(G, X, S):
    """Gaussian KDE f and grad f with kernel N(0, S) on grid points G."""
    Si = np.linalg.inv(S)
    D = G[:, None, :] - X[None]
    q = np.einsum('npi,ij,npj->np', D, Si, D)
    phi = np.exp(-q / 2) / ((2 * np.pi) ** (X.shape[1] / 2) * np.sqrt(np.linalg.det(S)))
    grad = -(np.einsum('ij,npj->npi', Si, D) * phi[..., None]).mean(1)
    return phi.mean(1), grad


def test_j2_closed_form_1d_quadrature():
    rng = np.random.default_rng(0)
    x = 1.3 * rng.normal(size=25)
    h = 0.4
    f = lambda t: _kde_and_grad(np.array([[t]]), x[:, None], np.array([[h * h]]))
    num = integrate.quad(lambda t: f(t)[1][0, 0] ** 2, -15, 15, limit=500)[0]
    den = integrate.quad(lambda t: f(t)[0][0] ** 2, -15, 15, limit=500)[0]
    assert j2_gaussian_kde(x, h)[0, 0] == pytest.approx(4 * num / den, rel=1e-8)


def test_j2_closed_form_2d_grid_general_bandwidth():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(12, 2)) @ np.array([[1.0, 0.5], [0.0, 0.7]])
    S = np.array([[0.3, 0.1], [0.1, 0.2]])
    g = np.linspace(-7, 7, 501)
    dx = g[1] - g[0]
    G = np.stack(np.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2)
    fv, grad = _kde_and_grad(G, X, S)
    J_num = 4 * (grad.T @ grad) / (fv ** 2).sum()      # dx^2 cancels
    np.testing.assert_allclose(j2_gaussian_kde(X, S), J_num, rtol=1e-6)


def test_j2_single_point_and_monte_carlo():
    # n = 1: f^2 / int f^2 = N(x1, S/2), whose information is 2 S^-1.
    S = np.array([[0.5, 0.2], [0.2, 0.4]])
    np.testing.assert_allclose(j2_gaussian_kde(np.zeros((1, 2)), S),
                               2 * np.linalg.inv(S), rtol=1e-12)
    # Monte Carlo: int f^2 = E_{x~f} f(x), int grad f grad f' = E_{x~f}[grad f grad f' / f].
    rng = np.random.default_rng(2)
    X = rng.normal(size=(8, 2))
    h = 0.6
    idx = rng.integers(0, 8, size=200000)
    xs = X[idx] + h * rng.normal(size=(len(idx), 2))
    fv, grad = _kde_and_grad(xs, X, h * h * np.eye(2))
    J_mc = 4 * (grad.T @ (grad / fv[:, None])) / len(xs) / fv.mean()
    np.testing.assert_allclose(j2_gaussian_kde(X, h), J_mc, rtol=0.03, atol=0.03)


def test_bandwidth_and_slices():
    assert bowman_foster_bandwidth(100, 1) == pytest.approx((4 / 3) ** 0.2 * 100 ** -0.2)
    lab = slice_labels(np.arange(103.0)[::-1], 5)
    assert sorted(np.bincount(lab)) == [20, 20, 21, 21, 21]
    assert np.all(np.diff(lab[::-1]) >= 0)              # slices follow the order of y
    lab = slice_labels(np.array([2, 0, 1, 1, 2, 0]), 5)  # discrete: one slice per level
    np.testing.assert_array_equal(lab, [2, 0, 1, 1, 2, 0])


def test_affine_equivariance_prop_3_2():
    # KDE kernels h^2 Sigma are affine equivariant, so C_X computed in X coordinates
    # equals Sigma^-1/2 C_Z Sigma^-1/2 (paper Prop. 3.2).
    rng = np.random.default_rng(3)
    A = rng.normal(size=(4, 4)) + 2 * np.eye(4)
    X = rng.normal(size=(150, 4)) @ A.T + 3.0
    y = X[:, 0] + 0.3 * rng.normal(size=150)
    for sb in ('slice_cov', 'pooled'):
        kw = dict(n_slices=3, slice_bandwidth=sb, drop_isotropic=False)
        a = cim_directions(X, y, standardize=True, **kw)
        b = cim_directions(X, y, standardize=False, **kw)
        np.testing.assert_allclose(a['C_X'], b['C_Z'], rtol=1e-7, atol=1e-9)


def test_recovers_e1_p5():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(300, 5))
    y = X[:, 0] + 0.5 * rng.normal(size=300)
    for sb in ('slice_cov', 'pooled'):
        G = cim_directions(X, y, slice_bandwidth=sb)['G']
        assert G[0, 0] ** 2 > 0.9


def test_paper_model_2_small_scale():
    # Paper Table 1, model (2), Independent X, p = 10, sigma = 0.55, L = 5, n = 400:
    # CIM mean trace correlation 0.984 (0.006) over 200 reps. 20 reps here.
    rng = np.random.default_rng(12345)
    p, n = 10, 400
    B = np.eye(p)[:, :2]
    R = []
    for _ in range(20):
        X = rng.normal(size=(n, p))
        y = X[:, 0] ** 2 + X[:, 1] + 0.55 * rng.normal(size=n)
        G = cim_directions(X, y, n_slices=5)['G']
        R.append(np.sqrt(subspace_cos2(G[:, :2], B)))
    assert np.mean(R) > 0.97


def test_nested_direction_matrix():
    rng = np.random.default_rng(5)
    G = rng.normal(size=(6, 6))
    ev = np.array([3.0, 2.0, 1.0, 0.5, -0.1, -0.2])
    H = nested_direction_matrix(G, ev)
    for k in (1, 2, 3):
        assert subspace_cos2(top_eigvecs(H, k)[0], G[:, :k]) == pytest.approx(1.0)


def test_fit_interface_and_determinism():
    rng = np.random.default_rng(6)
    V = rng.normal(size=(200, 8))
    Y = (V[:, 2] + V[:, 3]) ** 2 + rng.normal(size=200)
    r1 = fit_yao_cim(V, Y, ctx={'k': 1}, cfg={'n_slices': 4}, seed=1)
    r2 = fit_yao_cim(V, Y, ctx={'k': 1}, cfg={'n_slices': 4}, seed=2)
    assert r1['H'].shape == (8, 8) and r1['d'] is None
    np.testing.assert_allclose(r1['H'], r1['H'].T)
    np.testing.assert_array_equal(r1['H'], r2['H'])
    assert r1['info']['method'] == 'yao_cim' and r1['info']['n_slices_used'] == 4
    u = top_eigvecs(r1['H'], 1)[0]
    assert subspace_cos2(u, np.r_[0, 0, 1, 1, 0, 0, 0, 0]) > 0.8
    H_x = fit_yao_cim(V, Y, cfg={'n_slices': 4, 'h_output': 'cim_x'})['H']
    assert H_x.shape == (8, 8)
