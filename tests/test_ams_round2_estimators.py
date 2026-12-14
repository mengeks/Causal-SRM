"""Round-2 estimator features (refs/notes/ams_round2_brief.md section 1).

- ``ism.train_ism`` / ``train_ism_fixed_val`` history kwarg leaves results unchanged;
- W-net settings epoch_scale, init dmave / oracle, projection fixed_oracle (W_v frozen),
  and the fixed_oracle -> init oracle normalisation in both resolve functions;
- truth diagnostics (init / final alpha, beta cos2) and histories in info;
- residualized_projected and residualized_oracle (Gauss-Hermite quadrature);
- registry entries and versions; ams_dgp oracle 'noise_sd'.

Run:  OMP_NUM_THREADS=4 .venv/bin/python -m pytest -q tests/test_ams_round2_estimators.py
"""

import numpy as np
import pytest
import tensorflow as tf

from causal_embedding.models import ams_estimators as E
from causal_embedding.models import ams_registry as reg
from causal_embedding.models.ism import train_ism
from causal_embedding.models.score_ratio_reduction import ScoreRatioNet
from causal_embedding.simulations.ams_dgp import make_oracle, sample_pV, simulate_ams
from causal_embedding.utils.config import config_hash
from causal_embedding.utils.metrics import score_mse, subspace_cos2, top_eigvecs
from causal_embedding.utils.provenance import set_seed

FAST_NET = dict(max_epochs=4, patience=2)


class Ref:
    def __init__(self, name, fn):
        self.name, self._fn = name, fn

    def score(self, V):
        return self._fn(np.asarray(V, dtype=np.float64))


def ams_controls(p=5, n=1000, seed=0, ref='oracle_marginal', truth=True, **dgp):
    """Control sample of ams_mixture_v1 with a ctx as run_ams builds it."""
    cfg = dict(p=p, n=n, n_ext=10, **dgp)
    data = simulate_ams(cfg, seed)
    o = data['oracle']
    c = data['A'] == 0
    fn = {'oracle_marginal': o['r_pV'], 'oracle_control': o['s']}[ref]
    ctx = dict(ref=Ref(ref, fn), V_all=data['X'].astype(np.float32), A_all=data['A'],
               Y_all=data['Y'], k=1, oracle=o)
    if truth:
        ctx['truth'] = {'alpha': data['alpha'], 'beta': data['beta']}
    return (data['X'][c].astype(np.float32), data['Y'][c].astype(np.float32), ctx,
            data['alpha'], data['beta'])


# ── ism.train_ism history kwarg ─────────────────────────────────────────────

def _train_once(history, fn='train_ism', trace='exact_qr'):
    rng = np.random.default_rng(0)
    V = rng.standard_normal((300, 6)).astype(np.float32)
    obs = (V[:, :1] + 0.3 * rng.standard_normal((300, 1))).astype(np.float32)
    set_seed(11)
    net = ScoreRatioNet(6, 1, r_prime=2, s_prime=1, hidden_units=(8,))
    kw = dict(val_frac=0.2, max_epochs=25, lr=1e-2, lam1=0.0, lam2=1e-2, lam_l2=1e-3,
              patience=5, clip_norm=1.0, trace=trace, n_hutch=2, seed=3, ref_np=-V)
    if fn == 'train_ism':
        out = train_ism(net, V, obs, **kw) if history is None else \
            train_ism(net, V, obs, history=history, **kw)
    else:
        out = E.train_ism_fixed_val(net, V, obs, n_val_probes=4, history=history, **kw)
    return out, [v.numpy().copy() for v in net.variables]


@pytest.mark.parametrize('fn,trace', [('train_ism', 'exact_qr'), ('train_ism', 'hutchinson'),
                                      ('fixed_val', 'hutchinson')])
def test_history_kwarg_leaves_training_unchanged(fn, trace):
    """Same seed: identical (selected epoch, val, epochs run) and bit-identical weights with
    history=None and history=[]; the history has one (train, val) pair per epoch run and
    its val entry at the selected epoch is the returned best validation ISM."""
    (ep0, val0, ran0), w0 = _train_once(None, fn, trace)
    hist = []
    (ep1, val1, ran1), w1 = _train_once(hist, fn, trace)
    assert (ep0, val0, ran0) == (ep1, val1, ran1)
    assert len(w0) == len(w1)
    for a, b in zip(w0, w1):
        assert a.tobytes() == b.tobytes()
    assert len(hist) == ran1
    assert all(np.isfinite(t) and np.isfinite(v) for t, v in hist)
    assert hist[ep1 - 1][1] == val1


# ── epoch_scale ─────────────────────────────────────────────────────────────

def test_epoch_scale_scales_max_epochs_and_patience():
    V0, Y0, ctx, _, _ = ams_controls()
    r0 = ctx['ref'].score(V0)
    obs = Y0.reshape(-1, 1)
    base = E.resolve('baptista', {'w_net': dict(max_epochs=6, patience=100)})['w_net']
    for scale, want in ((1, 6), (2, 12), (0.5, 3)):
        F = E.fit_score_field(V0, obs, r0, dict(base, epoch_scale=scale), seed=1)
        assert F.info['epochs_run'] == want
        assert len(F.info['history_train']) == len(F.info['history_val']) == want
    # patience: lr = 0 and no Stiefel step keep the weights fixed, so the validation ISM
    # never improves after epoch 1 and training stops at epoch 1 + patience
    flat = dict(base, max_epochs=100, patience=2, lr=0.0, stiefel=False)
    assert E.fit_score_field(V0, obs, r0, flat, seed=1).info['epochs_run'] == 3
    assert E.fit_score_field(V0, obs, r0, dict(flat, epoch_scale=2),
                             seed=1).info['epochs_run'] == 5
    # epoch_scale = 1 is the round-1 behaviour (same fit as a dict without the key)
    old = {k: v for k, v in base.items() if k not in ('epoch_scale', 'projection')}
    a = E.fit_score_field(V0, obs, r0, old, seed=1)
    b = E.fit_score_field(V0, obs, r0, base, seed=1)
    np.testing.assert_array_equal(a.scores, b.scores)


# ── normalisation ───────────────────────────────────────────────────────────

@pytest.mark.parametrize('resolve', [E.resolve, reg.resolve], ids=['module', 'registry'])
def test_fixed_oracle_normalises_init(resolve):
    outs = [resolve('original_ism', {'w_net': dict(init=i, projection='fixed_oracle')})
            for i in ('random', 'save', 'dmave', 'oracle', 'sir')]
    assert all(o['w_net']['init'] == 'oracle' for o in outs)
    assert all(o == outs[0] for o in outs)
    assert len({config_hash(o) for o in outs}) == 1
    # with projection 'trainable' the init stays and changes the hash
    tr = [resolve('original_ism', {'w_net': dict(init=i)}) for i in ('random', 'save')]
    assert tr[0]['w_net']['init'] == 'random' and config_hash(tr[0]) != config_hash(tr[1])
    # the default resolves to itself (b net untouched)
    assert resolve('original_ism', {}) == E.DEFAULTS['original_ism']
    assert outs[0]['b_net'] == E.DEFAULTS['original_ism']['b_net']
    for bad in (dict(projection='frozen'), dict(init='pca'), dict(epoch_scale=0),
                dict(epoch_scale='2')):
        with pytest.raises(ValueError):
            resolve('baptista', {'w_net': bad})


@pytest.mark.parametrize('resolve', [E.resolve, reg.resolve], ids=['module', 'registry'])
def test_equivalent_spellings_share_hash(resolve):
    # epoch_scale 1.0 trains exactly like 1 and init None exactly like 'random'
    # (initial_W_v), so they must resolve to identical settings and fit hashes
    h = lambda cfg: config_hash(resolve('original_ism', cfg))
    assert h({'w_net': dict(epoch_scale=1.0)}) == h({'w_net': dict(epoch_scale=1)}) \
        == h({}) == config_hash(E.DEFAULTS['original_ism'])
    assert h({'w_net': dict(epoch_scale=2.0)}) == h({'w_net': dict(epoch_scale=2)})
    assert h({'w_net': dict(epoch_scale=np.float64(4.0))}) == h({'w_net': dict(epoch_scale=4)})
    assert resolve('original_ism', {'w_net': dict(epoch_scale=2.0)})['w_net']['epoch_scale'] == 2
    assert isinstance(resolve('original_ism', {'w_net': dict(epoch_scale=2.0)})['w_net']
                      ['epoch_scale'], int)
    # non-integer scales stay distinct
    assert h({'w_net': dict(epoch_scale=0.5)}) != h({'w_net': dict(epoch_scale=1)})
    assert h({'w_net': dict(init=None)}) == h({'w_net': dict(init='random')}) \
        != h({'w_net': dict(init='save')})
    assert resolve('original_ism', {'w_net': dict(init=None)})['w_net']['init'] == 'random'


# ── projection fixed_oracle / init oracle / init dmave ─────────────────────

def test_fixed_oracle_freezes_W_v():
    V0, Y0, ctx, alpha, beta = ams_controls()
    cfg = E.resolve('baptista', {'w_net': dict(projection='fixed_oracle', max_epochs=8,
                                               patience=8)})
    r0 = ctx['ref'].score(V0)
    F = E._fit_W(V0, Y0, ctx, cfg['w_net'], seed=2, r0=r0)
    names = [v.name for v in F.net.trainable_variables]
    assert not any(n.startswith('W_v') for n in names), names
    assert any(n.startswith('W_obs') for n in names)
    expected = E._orth_init([alpha, beta], 2, len(alpha), 2 + E.SEED_OFFSET['w'])
    assert F.net.W_v.numpy().tobytes() == expected.tobytes() == F.W_init.tobytes()
    assert F.info['epochs_run'] == 8
    # psi was trained: same oracle init but trainable W_v gives a different W_v after training
    T = E._fit_W(V0, Y0, ctx, dict(cfg['w_net'], projection='trainable'), seed=2, r0=r0)
    assert T.W_init.tobytes() == expected.tobytes()
    assert not np.allclose(T.net.W_v.numpy(), expected)
    assert F.info['init_alpha_cos2'] == pytest.approx(1.0)
    assert F.info['final_alpha_cos2'] == pytest.approx(1.0)
    assert F.info['final_beta_cos2'] == pytest.approx(1.0)
    # end to end through an estimator; unnormalised settings are rejected
    out = E.fit_baptista(V0, Y0, ctx, {'w_net': dict(projection='fixed_oracle',
                                                     **FAST_NET)}, seed=2)
    assert out['info']['w_final_alpha_cos2'] == pytest.approx(1.0)
    with pytest.raises(ValueError, match='fixed_oracle'):
        E._fit_W(V0, Y0, ctx, dict(cfg['w_net'], init='save'), seed=2, r0=r0)
    with pytest.raises(ValueError, match='truth'):
        E.fit_baptista(V0, Y0, {k: v for k, v in ctx.items() if k != 'truth'},
                       {'w_net': dict(projection='fixed_oracle', **FAST_NET)}, seed=2)


def test_oracle_and_dmave_init_alignment(monkeypatch):
    V0, Y0, ctx, alpha, beta = ams_controls(p=10, n=1500)
    ori = E.fit_original_ism(V0, Y0, ctx, {'w_net': dict(init='oracle', **FAST_NET),
                                           'b_net': dict(init='oracle', **FAST_NET)}, seed=1)
    i = ori['info']
    assert i['w_init_alpha_cos2'] == pytest.approx(1.0)
    assert i['w_init_alpha_cos2_col1'] == pytest.approx(1.0)
    assert i['w_init_beta_cos2'] == pytest.approx(1.0)
    assert i['b_init_beta_cos2'] == pytest.approx(1.0)          # b net (rank 1): beta
    one = E.fit_baptista(V0, Y0, ctx, {'w_net': dict(init='oracle', rank=1, **FAST_NET)},
                         seed=1)['info']
    assert one['w_init_alpha_cos2'] == pytest.approx(1.0)        # rank 1: alpha
    rnd = E.fit_baptista(V0, Y0, ctx, {'w_net': dict(init='random', **FAST_NET)},
                         seed=1)['info']
    assert rnd['w_init_alpha_cos2'] < 0.6
    dm = E.fit_baptista(V0, Y0, ctx, {'w_net': dict(init='dmave', **FAST_NET)},
                        seed=1)['info']
    assert dm['w_init_alpha_cos2'] > 0.8
    # the dMAVE warm start is the top-rank dMAVE subspace of (V0, Y0)
    from causal_embedding.models.dmave import dmave
    B = dmave(V0.astype(np.float64), Y0.astype(np.float64), 2)
    W0 = E.initial_W_v('dmave', 2, V0, Y0, 3, 1, 7)
    assert subspace_cos2(W0, B) == pytest.approx(1.0, abs=1e-5)
    # fewer dMAVE directions than rank: padded with seeded random columns (_orth_init)
    import causal_embedding.models.dmave as dm
    monkeypatch.setattr(dm, 'dmave', lambda X, y, dim, cfg=None, seed=0: B[:, :1])
    W3 = E.initial_W_v('dmave', 3, V0, Y0, 3, 1, 7)
    assert W3.shape == (10, 3)
    np.testing.assert_allclose(W3.T @ W3, np.eye(3), atol=1e-5)
    assert subspace_cos2(W3[:, :1], B[:, :1]) == pytest.approx(1.0, abs=1e-5)
    np.testing.assert_array_equal(W3, E._orth_init([B[:, 0]], 3, 10, 7))


# ── diagnostics ─────────────────────────────────────────────────────────────

DIAG = ('init_alpha_cos2', 'init_alpha_cos2_col1', 'init_beta_cos2', 'final_alpha_cos2',
        'final_beta_cos2')
FAST = {
    'baptista': {'w_net': FAST_NET},
    'original_ism': {'w_net': FAST_NET, 'b_net': FAST_NET},
    'residualized': {'w_net': FAST_NET, 'regression': {'n_folds': 2,
                                                       'mlp': dict(max_iter=30)}},
    'residualized_projected': {'w_net': FAST_NET, 'regression': {'n_folds': 2,
                                                                 'mlp': dict(max_iter=30)}},
    'residualized_oracle': {'w_net': FAST_NET, 'n_nodes': 4},
    'sasaki_nn': {'s_net': dict(FAST_NET, hidden=[8]), 'w_net': FAST_NET},
    'ref_sasaki_nn': {'b_net': FAST_NET, 'w_net': FAST_NET},
}
PREFIXES = {'baptista': 'w', 'original_ism': 'wb', 'residualized': 'w',
            'residualized_projected': 'w', 'residualized_oracle': 'w', 'sasaki_nn': 'w',
            'ref_sasaki_nn': 'wb'}


@pytest.mark.parametrize('name', sorted(FAST))
def test_truth_diagnostics_and_histories(name):
    V0, Y0, ctx, _, _ = ams_controls()
    fit = E.ESTIMATORS[name]
    info = fit(V0, Y0, ctx, FAST[name], seed=0)['info']
    for p in PREFIXES[name]:
        for k in DIAG:
            v = info[f'{p}_{k}']
            assert isinstance(v, float) and 0.0 <= v <= 1.0 + 1e-9, (p, k, v)
        ht, hv = info[f'{p}_history_train'], info[f'{p}_history_val']
        assert len(ht) == len(hv) == info[f'{p}_epochs_run']
        assert all(isinstance(x, float) for x in ht + hv)
        assert all(x == float(f'{x:.6g}') for x in ht + hv)       # 6 significant digits
        for k in ('selected_epoch', 'val_ism', 'epochs_run'):
            assert f'{p}_{k}' in info
    if name == 'sasaki_nn':
        assert len(info['s_history_val']) == info['s_epochs_run']
    # no truth: diagnostics skipped silently, histories kept, fit unchanged
    ctx0 = {k: v for k, v in ctx.items() if k != 'truth'}
    out0 = fit(V0, Y0, ctx0, FAST[name], seed=0)
    assert not any(k.endswith(DIAG) for k in out0['info'])
    assert 'w_history_val' in out0['info']
    assert out0['info']['w_val_ism'] == info['w_val_ism']


# ── residualized_oracle / residualized_projected ───────────────────────────

def test_oracle_conditional_mean_with_true_W_returns_d():
    """W = t - r_pV (true field): E[W(v, Y) | v] = b = s - r_pV, so the oracle residual is d
    (exact: W is linear in y). A quadratic integrand checks the noise_sd scaling."""
    cfg = dict(p=5, noise=0.7)
    o = make_oracle(cfg)
    assert o['noise_sd'] == 0.7
    rng = np.random.default_rng(3)
    V = sample_pV(cfg, 400, rng)
    Y = o['m'](V) + o['noise_sd'] * rng.standard_normal(len(V))
    W_true = lambda V_, y: o['t'](V_, y) - o['r_pV'](V_)
    m_W = E.oracle_conditional_mean(W_true, V, o['m'](V), o['noise_sd'], 32)
    np.testing.assert_allclose(m_W, o['s'](V) - o['r_pV'](V), atol=1e-9)
    np.testing.assert_allclose(W_true(V, Y) - m_W, o['d'](V, Y), atol=1e-9)
    for n_nodes in (2, 32):
        sq = E.oracle_conditional_mean(lambda V_, y: np.repeat(y[:, None]**2, 2, axis=1),
                                       V, o['m'](V), o['noise_sd'], n_nodes)
        np.testing.assert_allclose(sq[:, 0], o['m'](V)**2 + 0.49, rtol=1e-10)


def test_residualized_oracle_and_projected_toy():
    """Easy case (p = 5, n = 2000, rho = p_V): the shared W net learns, the oracle
    residualization recovers alpha; both new methods give (n0, p) d and PSD H."""
    V0, Y0, ctx, alpha, _ = ams_controls(p=5, n=2000, seed=1)
    cfg_w = dict(max_epochs=300, patience=40)
    ro = E.fit_residualized_oracle(V0, Y0, ctx, {'w_net': cfg_w}, seed=0)
    rp = E.fit_residualized_projected(V0, Y0, ctx, {'w_net': cfg_w}, seed=0)
    for out in (ro, rp):
        assert out['d'].shape == V0.shape and out['H'].shape == (5, 5)
        assert np.linalg.eigvalsh(out['H']).min() > -1e-10
        assert np.isfinite(out['info']['resid_r2'])
        assert out['info']['w_score_mse'] < 1.0               # the W net learned
    assert ro['info']['w_val_ism'] == rp['info']['w_val_ism']  # shared W net
    assert subspace_cos2(top_eigvecs(ro['H'], 1)[0], alpha) > 0.9
    d_true = ctx['oracle']['d'](V0, Y0)
    assert score_mse(ro['d'], d_true) < 1.0                  # better than d_hat = 0
    with pytest.raises(ValueError, match='noise_sd'):
        E.fit_residualized_oracle(V0, Y0, dict(ctx, oracle={'m': ctx['oracle']['m']}),
                                  FAST['residualized_oracle'], seed=0)
    with pytest.raises(ValueError, match='project'):
        E.fit_residualized_projected(V0, Y0, ctx, {'regression': {'project': False}}, seed=0)


# ── registry / versions ─────────────────────────────────────────────────────

def test_registry_entries_and_versions():
    for name in ('residualized_projected', 'residualized_oracle'):
        assert reg.uses_reference(name) and name in E.NEEDS_REFERENCE
        assert callable(reg.get_fit(name))
        assert reg.method_version(name) == f'ams_estimators:{name}-v1'
        assert reg.resolve(name, {}) == E.DEFAULTS[name]
    for name in ('baptista', 'original_ism', 'residualized', 'sasaki_nn', 'ref_sasaki_nn'):
        assert E.METHOD_VERSIONS[name] == 3
    assert E.METHOD_VERSIONS['oracle'] == 1
    assert reg.method_version('dmave') == 'dmave-1'
    assert E.DEFAULTS['residualized_projected']['regression']['mlp']['hidden'] == [32, 32]
    assert set(E.DEFAULTS['residualized_projected']['regression']) == set(E.RESIDUAL)
    assert E.DEFAULTS['residualized_oracle'] == {'w_net': E.W_NET, 'n_nodes': 32}
    assert E.W_NET['epoch_scale'] == 1 and E.W_NET['projection'] == 'trainable'
    assert {m for m in reg.METHODS if reg.uses_reference(m)} == E.NEEDS_REFERENCE
