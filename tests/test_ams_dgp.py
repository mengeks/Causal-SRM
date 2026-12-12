"""Tests for the ``ams_mixture_v1`` DGP and the AMS reference densities."""

import numpy as np
import pytest

from causal_embedding.models.reference import build_reference
from causal_embedding.simulations.ams_dgp import (
    make_ams_directions, make_oracle, sample_pV, simulate_ams)

SMALL = dict(p=10, n=3000, n_ext=4000, gamma=1.0, treat_share=0.3, direction_seed=3)
FULL = dict(p=100, n=2000, n_ext=20000)


def _fd_grad(f, V, h=1e-5):
    """Central finite-difference gradient of a row-wise scalar function f(V) -> (n,)."""
    G = np.zeros_like(V)
    for j in range(V.shape[1]):
        E = np.zeros_like(V); E[:, j] = h
        G[:, j] = (f(V + E) - f(V - E)) / (2 * h)
    return G


@pytest.fixture(scope='module')
def small():
    return simulate_ams(SMALL, 1)


@pytest.fixture(scope='module')
def full():
    return simulate_ams(FULL, 1)


def test_directions(full):
    Q, alpha, beta = make_ams_directions(FULL)
    assert np.allclose(Q.T @ Q, np.eye(100), atol=1e-10)
    assert np.isclose(np.linalg.norm(alpha), 1) and np.isclose(np.linalg.norm(beta), 1)
    assert np.isclose(alpha @ beta, 0.75)
    assert np.mean(np.abs(alpha) > 1e-3) > 0.9          # dense
    assert np.mean(np.abs(Q) > 1e-4) > 0.99


@pytest.mark.parametrize('cfg', [SMALL, FULL], ids=['p10', 'p100'])
def test_finite_differences(cfg):
    o = make_oracle(cfg)
    rng = np.random.default_rng(7)
    V = sample_pV(cfg, 6, rng)
    Y = o['m'](V) + rng.standard_normal(6)
    for name, f, g in [('r_pV', o['log_pV'], o['r_pV']),
                       ('s', o['log_p_control'], o['s']),
                       ('b_marginal', o['log1m_e'], o['b_marginal']),
                       ('d', lambda V_: o['log_q'](V_, Y), lambda V_: o['d'](V_, Y))]:
        err = np.max(np.abs(_fd_grad(f, V) - g(V)))
        assert err < 1e-5 * (1 + np.max(np.abs(g(V)))), (name, err)


@pytest.mark.parametrize('kind', ['oracle_marginal', 'oracle_control', 'gaussian',
                                  'external_ica_mixture', 'external_gmm'])
def test_W_minus_b_equals_d(small, kind):
    if kind.startswith('external_'):
        cfg = dict(kind='external', fit=kind[len('external_'):],
                   gmm=dict(max_components=2, n_init=1))
    else:
        cfg = dict(kind=kind)
    ref = build_reference(cfg, small, seed=1)
    o = small['oracle']
    idx = small['A'] == 0
    V, Y = small['X'][idx], small['Y'][idx]
    r = ref.score(V)
    assert r.shape == V.shape and r.dtype == np.float64 and np.all(np.isfinite(r))
    W = o['t'](V, Y) - r
    b = o['s'](V) - r
    assert np.allclose(W - b, o['d'](V, Y), atol=1e-10)
    if kind == 'oracle_control':
        assert np.allclose(b, 0.0) and np.allclose(W, o['d'](V, Y))
    if kind == 'oracle_marginal':
        assert np.allclose(b, o['b_marginal'](V))
    if kind == 'gaussian':
        assert np.allclose(r, -V)


def test_conditional_mean_of_d_is_zero():
    o = make_oracle(FULL)
    rng = np.random.default_rng(11)
    V = sample_pV(FULL, 5, rng)
    n_mc = 200_000
    for i in range(len(V)):
        Vi = np.repeat(V[i:i + 1], n_mc, axis=0)
        Y = o['m'](Vi) + rng.standard_normal(n_mc)       # Y | V ~ q(y | v), noise = 1
        D = o['d'](Vi, Y)
        se = D.std(axis=0) / np.sqrt(n_mc) + 1e-12
        assert np.max(np.abs(D.mean(axis=0)) / se) < 5.0


def test_treated_share():
    cfg = dict(FULL, n=40_000, n_ext=10)
    data = simulate_ams(cfg, 5)
    sd = np.sqrt(0.3 * 0.7 / cfg['n'])
    assert abs(data['A'].mean() - 0.3) < 4 * sd
    assert abs(data['e'].mean() - 0.3) < 0.01
    assert np.isclose(data['att'], 0.5)
    assert np.allclose(data['Y'], data['Y0'] + 0.5 * data['A'])


def test_determinism(small):
    again = simulate_ams(SMALL, 1)
    for key in ['X', 'A', 'Y', 'Y0', 'Y1', 'e', 'V_ext', 'alpha', 'beta']:
        assert np.array_equal(small[key], again[key]), key
    other = simulate_ams(SMALL, 2)
    assert not np.allclose(small['X'], other['X'])
    assert not np.allclose(small['V_ext'][:SMALL['n']], small['X'])
    r1 = build_reference(dict(kind='external', fit='ica_mixture'), small, 1).score(small['X'])
    r2 = build_reference(dict(kind='external', fit='ica_mixture'), small, 1).score(small['X'])
    assert np.array_equal(r1, r2)


def test_external_ica_reference_matches_oracle(full):
    ref = build_reference(dict(kind='external', fit='ica_mixture'), full, seed=1)
    V_hold = sample_pV(FULL, 2000, np.random.default_rng(99))
    r_hat, r_true = ref.score(V_hold), full['oracle']['r_pV'](V_hold)
    corr = np.corrcoef(r_hat.ravel(), r_true.ravel())[0, 1]
    rel_mse = np.mean((r_hat - r_true)**2) / np.mean(r_true**2)
    corr_gauss = np.corrcoef(-V_hold.ravel(), r_true.ravel())[0, 1]
    print(f"\n[ica_mixture, n_ext={FULL['n_ext']}, p=100] held-out corr={corr:.4f} "
          f"rel_mse={rel_mse:.4f} (gaussian ref corr={corr_gauss:.4f}) info={ref.info}")
    assert ref.info['converged']
    assert corr > 0.95 and rel_mse < 0.1
