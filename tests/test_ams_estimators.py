"""Sanity tests for causal_embedding.models.ams_estimators (small n, few epochs).

Uses a local synthetic generator (not the AMS DGP module) where every score is analytic:
V ~ N(0, Sigma), Y = alpha'V + sigma eps among controls, so d(v, y) = (y - alpha'v)/sigma^2 alpha.

Run:  OMP_NUM_THREADS=4 .venv/bin/python -m pytest -q tests/test_ams_estimators.py
"""

import numpy as np
import pytest

from causal_embedding.models import ams_estimators as E
from causal_embedding.utils.metrics import score_mse, subspace_cos2, top_eigvecs

P, SIGMA = 5, 0.5


def _dirs():
    rng = np.random.default_rng(123)
    alpha = rng.standard_normal(P); alpha /= np.linalg.norm(alpha)
    u = rng.standard_normal(P); u -= (u @ alpha) * alpha; u /= np.linalg.norm(u)
    beta = 0.6 * alpha + 0.8 * u                       # alpha'beta = 0.6
    return alpha, beta


class Ref:
    def __init__(self, name, fn):
        self.name, self._fn = name, fn

    def score(self, V):
        return self._fn(np.asarray(V, dtype=np.float64))


def d_true(alpha):
    return lambda V, Y: ((np.ravel(Y) - V @ alpha) / SIGMA**2)[:, None] * alpha[None, :]


def linear_gaussian(n=1000, c=3.0, seed=0):
    """Controls only: V ~ N(0, I + c beta beta'), Y = alpha'V + SIGMA eps (all analytic)."""
    alpha, beta = _dirs()
    Sigma = np.eye(P) + c * np.outer(beta, beta)
    Sinv = np.linalg.inv(Sigma)
    rng = np.random.default_rng(seed)
    V = rng.multivariate_normal(np.zeros(P), Sigma, size=n)
    Y = V @ alpha + SIGMA * rng.standard_normal(n)
    s = lambda V_: -V_ @ Sinv                          # grad log N(0, Sigma)
    return dict(V0=V.astype(np.float32), Y0=Y.astype(np.float32), alpha=alpha, beta=beta,
                s=s, Sinv=Sinv, oracle=dict(d=d_true(alpha), s=s))


def with_treatment(n=600, seed=0):
    """V ~ N(0, I) (so p_V's score is -v), A ~ Bern(e), logit e = -0.5 + 1.5 beta'V."""
    alpha, beta = _dirs()
    rng = np.random.default_rng(seed)
    V = rng.standard_normal((n, P))
    e = 1 / (1 + np.exp(-(-0.5 + 1.5 * V @ beta)))
    A = (rng.uniform(size=n) < e).astype(float)
    Y = V @ alpha + SIGMA * rng.standard_normal(n)
    c = A == 0
    e_fn = lambda V_: 1 / (1 + np.exp(-(-0.5 + 1.5 * V_ @ beta)))
    b_m = lambda V_: -(e_fn(V_) * 1.5)[:, None] * beta[None, :]   # grad log(1 - e)
    oracle = dict(d=d_true(alpha), s=lambda V_: -V_ + b_m(V_), b_marginal=b_m,
                  m=lambda V_: np.asarray(V_, np.float64) @ alpha, noise_sd=SIGMA)
    ctx = dict(ref=Ref('oracle_marginal', lambda V_: -V_), V_all=V.astype(np.float32),
               A_all=A, Y_all=Y, k=1, oracle=oracle)
    return V[c].astype(np.float32), Y[c].astype(np.float32), ctx, alpha


NET_FAST = dict(max_epochs=15, patience=5)
FAST = {
    'oracle': {},
    'baptista': {'w_net': NET_FAST},
    'original_ism': {'w_net': NET_FAST, 'b_net': NET_FAST},
    'original_bce': {'w_net': NET_FAST, 'propensity': dict(max_epochs=5, patience=3)},
    'residualized': {'w_net': NET_FAST,
                     'regression': {'n_folds': 3, 'mlp': dict(max_iter=50, hidden=[8])}},
    'residualized_projected': {'w_net': NET_FAST,
                               'regression': {'n_folds': 3, 'mlp': dict(max_iter=50, hidden=[8])}},
    'residualized_oracle': {'w_net': NET_FAST, 'n_nodes': 8},
    'sasaki_nn': {'s_net': dict(NET_FAST, hidden=[16]), 'w_net': NET_FAST},
    'ref_sasaki_nn': {'b_net': NET_FAST, 'w_net': NET_FAST},
    'opg_nn': {'regression': dict(max_epochs=10, patience=5, hidden=[16])},
    'direct_gaussian': {'regression': dict(max_epochs=10, patience=5, hidden=[16])},
}


def _top1(H):
    return top_eigvecs(H, 1)[0]


# ---------------------------------------------------------------------------

def test_defaults_cover_all_methods():
    assert set(E.DEFAULTS) == set(E.ESTIMATORS) == set(FAST)
    for name in E.DEFAULTS:
        assert E.resolve(name, {}) == E.DEFAULTS[name]
    assert E.DEFAULTS['sasaki_nn']['w_net'] == E.DEFAULTS['original_ism']['w_net']


def test_oracle_recovers_alpha():
    V0, Y0, ctx, alpha = with_treatment(n=2000)
    out = E.fit_oracle(V0, Y0, ctx, {}, seed=1)
    assert out['H'].shape == (P, P) and out['d'].shape == (len(V0), P)
    assert subspace_cos2(_top1(out['H']), alpha) > 0.999


@pytest.mark.parametrize('name', sorted(FAST))
def test_shapes_psd_determinism(name):
    V0, Y0, ctx, _ = with_treatment()
    fit = E.ESTIMATORS[name]
    a = fit(V0, Y0, ctx, FAST[name], seed=3)
    b = fit(V0, Y0, ctx, FAST[name], seed=3)
    H = a['H']
    assert H.shape == (P, P) and np.allclose(H, H.T)
    assert np.linalg.eigvalsh(H).min() > -1e-8 * max(1.0, np.abs(H).max())
    if a['d'] is not None:
        assert a['d'].shape == (len(V0), P)
        assert np.allclose(H, a['d'].T.astype(np.float64) @ a['d'] / len(V0), atol=1e-6)
    np.testing.assert_allclose(a['H'], b['H'], rtol=1e-5, atol=1e-7)
    if name != 'oracle':
        c = fit(V0, Y0, ctx, FAST[name], seed=4)
        assert not np.allclose(a['H'], c['H'])
    if name in ('original_ism', 'original_bce'):
        assert a['info']['H_matrix'].shape == (P, P)


def test_reference_required_and_bce_validity():
    V0, Y0, ctx, _ = with_treatment()
    with pytest.raises(ValueError):
        E.fit_baptista(V0, Y0, dict(ctx, ref=None), FAST['baptista'], seed=0)
    bad = dict(ctx, ref=Ref('gaussian', lambda V_: -V_))
    with pytest.raises(ValueError, match='p_V reference'):
        E.fit_original_bce(V0, Y0, bad, FAST['original_bce'], seed=0)


def test_shared_networks_coincide():
    """Same seed + settings: baptista's W_hat is original_ism's W_hat; original_ism and
    ref_sasaki_nn share b_hat."""
    V0, Y0, ctx, _ = with_treatment()
    bap = E.fit_baptista(V0, Y0, ctx, FAST['baptista'], seed=5)
    ori = E.fit_original_ism(V0, Y0, ctx, FAST['original_ism'], seed=5)
    res = E.fit_residualized(V0, Y0, ctx, FAST['residualized'], seed=5)
    rp = E.fit_residualized_projected(V0, Y0, ctx, FAST['residualized_projected'], seed=5)
    ro = E.fit_residualized_oracle(V0, Y0, ctx, FAST['residualized_oracle'], seed=5)
    rs = E.fit_ref_sasaki_nn(V0, Y0, ctx, FAST['ref_sasaki_nn'], seed=5)
    assert bap['info']['w_val_ism'] == ori['info']['w_val_ism'] == res['info']['w_val_ism']
    assert bap['info']['w_val_ism'] == rp['info']['w_val_ism'] == ro['info']['w_val_ism']
    assert bap['info']['w_history_val'] == ori['info']['w_history_val']
    W = bap['d']
    b_hat = W - ori['d']
    np.testing.assert_allclose(ori['info']['H_matrix'],
                               W.T.astype(np.float64) @ W / len(W)
                               - b_hat.T.astype(np.float64) @ b_hat / len(W), atol=1e-4)
    assert ori['info']['s_score_mse'] == pytest.approx(rs['info']['s_score_mse'], rel=1e-6)


LONG = dict(max_epochs=400, patience=60, lr=1.0e-2)


def test_baptista_oracle_control_equals_original_target():
    """Linear-Gaussian example: rho = p(v | A=0) for Baptista (r = s, W = d) and N(0, I)
    for the original method (b = (I - Sigma^-1) v, W = b + d). Both target d."""
    g = linear_gaussian()
    V0, Y0, alpha = g['V0'], g['Y0'], g['alpha']
    V64 = V0.astype(np.float64)
    d = g['oracle']['d'](V64, Y0)
    # analytic population targets coincide: W_gauss - b_gauss = d = W_control
    b_gauss = g['s'](V64) + V64
    W_gauss = b_gauss + d
    np.testing.assert_allclose(W_gauss - b_gauss, d, atol=1e-10)

    ctx_c = dict(ref=Ref('oracle_control', g['s']), V_all=V0, A_all=np.zeros(len(V0)),
                 Y_all=Y0, k=1, oracle=g['oracle'])
    ctx_g = dict(ctx_c, ref=Ref('gaussian', lambda V_: -V_))
    bap = E.fit_baptista(V0, Y0, ctx_c, {'w_net': LONG}, seed=1)
    ori = E.fit_original_ism(V0, Y0, ctx_g, {'w_net': LONG, 'b_net': LONG}, seed=1)
    for out in (bap, ori):
        assert subspace_cos2(_top1(out['H']), alpha) > 0.95
        assert score_mse(out["d"], d) < 0.3
    assert subspace_cos2(_top1(bap['H']), _top1(ori['H'])) > 0.95
    assert ori['info']['s_score_mse'] < 0.25          # r + b_hat estimates s


def test_sasaki_stage2_with_oracle_s_recovers_d():
    """Stage 2 with s_hat = s is Baptista with rho = p(v | A=0): identical fits, d recovered."""
    g = linear_gaussian(seed=2)
    V0, Y0, alpha = g['V0'], g['Y0'], g['alpha']
    d = g['oracle']['d'](V0.astype(np.float64), Y0)
    s0 = g['s'](V0.astype(np.float64)).astype(np.float32)
    cfg_w = E.resolve('sasaki_nn', {'w_net': LONG})['w_net']
    ctx = dict(ref=Ref('oracle_control', g['s']), V_all=V0, A_all=np.zeros(len(V0)),
               Y_all=Y0, k=1, oracle=g['oracle'])
    st2 = E._stage2(V0, Y0, s0, ctx, cfg_w, seed=7)
    assert subspace_cos2(_top1(E._H(st2.scores)), alpha) > 0.95
    assert score_mse(st2.scores, d) < 0.25
    bap = E.fit_baptista(V0, Y0, ctx, {'w_net': LONG}, seed=7)
    np.testing.assert_allclose(bap['d'], st2.scores, rtol=1e-4, atol=1e-5)


def test_oracle_diagnostics_and_sasaki_baseline():
    """Oracle score-MSE diagnostics are recorded; Sasaki stage 1 uses the LW baseline."""
    V0, Y0, ctx, _ = with_treatment()
    ori = E.fit_original_ism(V0, Y0, ctx, FAST['original_ism'], seed=2)
    for key in ('b_score_mse', 'w_score_mse', 's_score_mse'):
        assert np.isfinite(ori['info'][key]), key
    bap = E.fit_baptista(V0, Y0, ctx, FAST['baptista'], seed=2)
    assert bap['info']['w_score_mse'] == pytest.approx(ori['info']['w_score_mse'])
    sn = E.fit_sasaki_nn(V0, Y0, ctx, FAST['sasaki_nn'], seed=2)
    assert 0.0 <= sn['info']['s_lw_shrinkage'] <= 1.0
    assert np.isfinite(sn['info']['s_baseline_only_s_score_mse'])
    # baseline 'none' is the pure-net stage 1 (ref = 0)
    none = E.fit_sasaki_nn(V0, Y0, ctx, {**FAST['sasaki_nn'],
                                         's_net': dict(FAST['sasaki_nn']['s_net'],
                                                       baseline='none')}, seed=2)
    assert 's_lw_shrinkage' not in none['info']
    with pytest.raises(ValueError, match='baseline'):
        E.fit_sasaki_nn(V0, Y0, ctx, {'s_net': dict(baseline='bad')}, seed=2)


def test_fixed_validation_probes_are_deterministic():
    """train_ism_fixed_val: identical runs give identical selections; the recorded best
    validation loss is reproduced by the same fixed probes at the restored weights."""
    V0, Y0, ctx, _ = with_treatment()
    cfg = E.resolve('sasaki_nn', {'s_net': dict(max_epochs=12, patience=4, hidden=[8])})['s_net']
    zeros = np.zeros((len(V0), 1))
    a = E.fit_score_field(V0, zeros, -V0, cfg, seed=3)
    b = E.fit_score_field(V0, zeros, -V0, cfg, seed=3)
    assert a.info == b.info
    np.testing.assert_allclose(a.scores, b.scores, rtol=1e-6)
    r = E.fit_score_field(V0, zeros, -V0, dict(cfg, val_probes='resample'), seed=3)
    assert r.info['val_ism'] != a.info['val_ism']
    with pytest.raises(ValueError, match='val_probes'):
        E.fit_score_field(V0, zeros, -V0, dict(cfg, val_probes='nope'), seed=3)
