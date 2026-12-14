"""Reporting layer of the AMS experiments (scripts/summarize/summarize_ams.py and
build_master.py): Monte Carlo SEs, grouping by sweep point and label, paired
comparisons, the derived original_ism:matrix rows, the master table and the
training-ablation summary. Pure functions on synthetic records / DataFrames (no
TensorFlow, no fits); the last test runs both scripts' main() on fake fit files laid out
by utils/ams_config.py.

    OMP_NUM_THREADS=4 .venv/bin/python -m pytest -q tests/test_ams_reporting.py
"""

import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))


def _load(name):
    sys.path.insert(0, str(REPO / 'scripts' / 'summarize'))
    spec = importlib.util.spec_from_file_location(
        name, REPO / 'scripts' / 'summarize' / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sa = _load('summarize_ams')
bm = _load('build_master')


# ── MCSE formulas ───────────────────────────────────────────────────────────

def test_mean_mcse_direct():
    x = np.array([0.1, 0.4, 0.35, 0.9, 0.2])
    m, se = sa.mean_mcse(x)
    assert m == pytest.approx(x.mean())
    sd = math.sqrt(((x - x.mean())**2).sum() / (len(x) - 1))
    assert se == pytest.approx(sd / math.sqrt(len(x)))
    # missing values are dropped, R counts the non-missing values only
    m2, se2 = sa.mean_mcse(pd.Series([0.1, None, 0.4, 0.35, np.nan, 0.9, 0.2]))
    assert (m2, se2) == pytest.approx((m, se))
    assert math.isnan(sa.mean_mcse([1.0])[1]) and sa.mean_mcse([1.0])[0] == 1.0
    assert all(math.isnan(v) for v in sa.mean_mcse([]))


def test_mean_mcse_matches_simulation():
    """sd/sqrt(R) estimates the sd of the mean over Monte Carlo repetitions."""
    rng = np.random.default_rng(0)
    R, B = 20, 20000
    X = rng.gamma(2.0, 1.5, size=(B, R))            # skewed, like a metric
    sd_of_mean = X.mean(axis=1).std()
    mcse = np.array([sa.mean_mcse(x)[1] for x in X[:2000]])
    assert np.sqrt(np.mean(mcse**2)) == pytest.approx(sd_of_mean, rel=0.03)


def test_rmse_mcse_delta_method():
    e = np.array([0.3, -0.1, 0.25, -0.4, 0.05, 0.2])
    rmse, se = sa.rmse_mcse(e)
    assert rmse == pytest.approx(np.sqrt(np.mean(e**2)))
    e2 = e**2
    assert se == pytest.approx(e2.std(ddof=1) / (2 * rmse * math.sqrt(len(e))))
    assert math.isnan(sa.rmse_mcse([0.0, 0.0])[1])       # RMSE = 0: delta method undefined
    assert math.isnan(sa.rmse_mcse([0.5])[1])


def test_rmse_mcse_matches_simulation():
    """The delta-method MCSE approximates the sd of RMSE over repetitions (errors with
    bias and noise, as an ATT estimator's). For e ~ N(mu, s^2) the population value is
    sqrt(Var e^2) / (2 sqrt(E e^2) sqrt(R)) with Var e^2 = 2 s^4 + 4 mu^2 s^2."""
    rng = np.random.default_rng(1)
    mu, s, B = 0.1, 0.3, 20000
    for R, tol in ((20, 0.07), (200, 0.02)):
        E = mu + s * rng.standard_normal((B, R))
        sd_rmse = np.sqrt((E**2).mean(axis=1)).std()
        pop = math.sqrt(2 * s**4 + 4 * mu**2 * s**2) / (2 * math.sqrt(mu**2 + s**2)
                                                         * math.sqrt(R))
        assert pop == pytest.approx(sd_rmse, rel=0.02)       # the delta method itself
        se = np.array([sa.rmse_mcse(e)[1] for e in E[:4000]])
        assert np.sqrt(np.mean(se**2)) == pytest.approx(sd_rmse, rel=tol)   # its estimate


# ── synthetic records ───────────────────────────────────────────────────────

def _rec(method, seed, p, label=None, ref=None, fh=None, alpha=0.9, h=0.3, att=0.1,
         w=0.5, matrix=None, settings=None, hist=False, n=1000, experiment='e1'):
    fh = fh or f"{method}-{p}-{ref}-{json.dumps(settings, sort_keys=True)}"
    metrics = dict(alpha_cos2=alpha, beta_cos2=0.5, beta_cos2_top2=0.6, eigengap=0.4,
                   h_norm_err=h, score_mse=0.2, eigvals_top=[1.0, 0.1],
                   att_learned_OR_err=att, att_learned_IPW_err=att, att_learned_AIPW_err=att,
                   att_learned_AIPW=0.5 + att, ess_learned=0.8, att_true=0.5)
    if matrix is not None:
        metrics.update({f'matrix_{k}': v for k, v in matrix.items()})
        metrics['h_matrix_alpha_cos2'] = matrix['alpha_cos2']
    info = dict(w_score_mse=w, w_selected_epoch=10, w_epochs_run=40,
                w_init_alpha_cos2=0.3, w_final_alpha_cos2=alpha)
    if hist:
        info.update(w_history_train=[1.0, 0.5], w_history_val=[1.1, 0.6])
    return dict(fit_hash=fh, data_hash=f'd{p}', method=method, n=n, seed=seed,
                metrics=metrics, info=info, runtime_sec=1.0,
                reference_info={'r_mse_vs_r_pV': 0.01} if ref else None,
                git={'commit': 'abc', 'dirty': False},
                _label=label or method, _reference_label=ref, _point={'p': p},
                _dgp={'p': p, 'gamma': 1.0, 'n': n},
                _meta={'settings': settings or {}}, _experiment=experiment)


def _bench(seed, p, n=1000):
    m = {'att_unadj_err': 0.3}
    for name in ('oracle_index', 'balancing_index', 'full_linear', 'full_gbm'):
        for e in sa.ATT_ESTS:
            m[f'att_{name}_{e}_err'] = 0.01 * seed
        m[f'ess_{name}'] = 0.9
    return dict(fit_hash=f'bench-{p}', data_hash=f'd{p}', method='_att_benchmarks', n=n,
                seed=seed, metrics=m, info={}, runtime_sec=0.5, reference_info=None,
                git={'commit': 'abc', 'dirty': False}, _label='_att_benchmarks',
                _reference_label=None, _point={'p': p}, _dgp={'p': p, 'gamma': 1.0, 'n': n},
                _meta={}, _experiment='e1')


def _cfg(methods, refs=('oracle_marginal',), comps=(), name='e1', sweep=True):
    return {'experiment': name,
            'grid': {'methods': list(methods), 'references': list(refs),
                     **({'dgp': {'p': [5, 10]}} if sweep else {})},
            'summary': {'comparisons': [dict(a=a, b=b) for a, b in comps]}}


def _records():
    """oracle (ref-free), original_ism with matrix readout, a variant label sharing the
    original_ism fit, baptista, over p in {5, 10} x seeds 1..4, plus ATT benchmarks."""
    rng = np.random.default_rng(3)
    recs = []
    for p in (5, 10):
        for s in range(1, 5):
            recs.append(_rec('oracle', s, p, alpha=1.0, h=0.0, att=0.01 * s, w=None))
            a = float(rng.uniform(0.5, 1))
            mat = dict(alpha_cos2=a - 0.1, beta_cos2=0.4, h_norm_err=0.5,
                       att_learned_AIPW_err=0.2 * s, att_learned_OR_err=0.2,
                       att_learned_IPW_err=0.2, ess_learned=0.7)
            st = {'w_net': {'init': 'save', 'epoch_scale': 1, 'projection': 'trainable'}}
            r = _rec('original_ism', s, p, ref='oracle_marginal', alpha=a,
                     att=0.1 * s, w=0.4 + 0.3 * s, matrix=mat, settings=st, hist=True)
            recs.append(r)
            recs.append(dict(copy.deepcopy(r),
                             _label='original_ism[init=save,epoch_scale=1,projection=trainable]'))
            recs.append(_rec('baptista', s, p, ref='oracle_marginal',
                             alpha=float(rng.uniform(0.3, 0.9)), att=-0.05 * s,
                             settings={'w_net': {'init': 'dmave', 'epoch_scale': 2,
                                                 'projection': 'trainable'}}))
            recs.append(_bench(s, p))
    return recs


# ── replicate rows, summary ─────────────────────────────────────────────────

def test_matrix_record_renames_metrics():
    r = _records()[1]
    m = sa.matrix_record(r)
    assert m['method'] == 'original_ism:matrix' and m['_label'] == 'original_ism:matrix'
    assert m['metrics']['alpha_cos2'] == r['metrics']['matrix_alpha_cos2']
    assert m['metrics']['att_learned_AIPW_err'] == r['metrics']['matrix_att_learned_AIPW_err']
    assert 'score_mse' not in m['metrics'] and 'h_matrix_alpha_cos2' not in m['metrics']
    assert m['metrics']['att_true'] == 0.5 and m['info'] == r['info']
    assert sa.matrix_record(_records()[0]) is None
    assert r['method'] == 'original_ism'          # source untouched


def test_rep_rows_and_summary_group_by_point_and_label():
    recs = _records()
    cfg = _cfg(['oracle', 'baptista', 'original_ism',
                'original_ism[init=save,epoch_scale=1,projection=trainable]'])
    reps = sa.rep_rows(cfg, recs)
    fits = reps[~reps['method'].str.startswith('att_')]
    # 6 labels (each original_ism label has its :matrix row) x 2 p x 4 seeds;
    # benchmarks 5 rows per cohort
    assert len(fits) == 6 * 2 * 4 and len(reps) == len(fits) + 5 * 2 * 4
    assert set(fits['base_method']) == {'oracle', 'original_ism', 'original_ism:matrix',
                                        'baptista'}
    summ = sa.summarize(reps, 'e1', ['oracle_marginal'], cfg['grid']['methods'], ['p'])
    assert len(summ) == 2 * (6 + 5)
    assert list(summ['p'].iloc[:11]) == [5] * 11
    # order: reference (config order, then 'none'), then config labels with each :matrix
    # row right after its label; benchmarks last
    order = list(summ[summ['p'] == 5]['method'])
    assert order[:6] == ['baptista', 'original_ism', 'original_ism:matrix',
                         'original_ism[init=save,epoch_scale=1,projection=trainable]',
                         'original_ism[init=save,epoch_scale=1,projection=trainable]:matrix',
                         'oracle']
    assert order[6:] == list(sa.BENCH) + ['att_unadjusted']
    oi = summ[(summ['p'] == 10) & (summ['method'] == 'original_ism')].iloc[0]
    src = [r for r in recs if r['method'] == 'original_ism' and r['_point']['p'] == 10
           and r['_label'] == 'original_ism']
    a = np.array([r['metrics']['alpha_cos2'] for r in src])
    assert oi['n_reps'] == 4
    assert oi['alpha_cos2_mean'] == pytest.approx(a.mean())
    assert oi['alpha_cos2_mcse'] == pytest.approx(a.std(ddof=1) / 2)
    assert oi['alpha_cos2_median'] == pytest.approx(np.median(a))
    e = np.array([r['metrics']['att_learned_AIPW_err'] for r in src])
    rmse = np.sqrt(np.mean(e**2))
    assert oi['att_rmse_AIPW'] == pytest.approx(rmse)
    assert oi['att_rmse_AIPW_mcse'] == pytest.approx((e**2).std(ddof=1) / (2 * rmse * 2))
    w = np.array([r['info']['w_score_mse'] for r in src])
    assert oi['w_score_mse_mcse'] == pytest.approx(w.std(ddof=1) / 2)
    assert oi['frac_w_learned'] == pytest.approx((w < 1).mean())
    mx = summ[(summ['p'] == 10) & (summ['method'] == 'original_ism:matrix')].iloc[0]
    assert mx['alpha_cos2_mean'] == pytest.approx(a.mean() - 0.1)
    assert pd.isna(mx.get('score_mse_median'))
    # the variant label sharing the fit summarizes identically
    var = summ[(summ['p'] == 10) & (summ['method'] == 'original_ism[init=save,epoch_scale=1,'
                                                      'projection=trainable]')].iloc[0]
    stat = [c for c in summ if c.endswith(('_mean', '_mcse', '_median'))]
    assert np.allclose(var[stat].astype(float), oi[stat].astype(float), equal_nan=True)
    # no sweep axis: p still a column, one group per (n, reference, label)
    reps1 = sa.rep_rows(_cfg(['oracle'], sweep=False), [r for r in recs if r['_point']['p'] == 5])
    assert len(sa.summarize(reps1, 'e1', ['oracle_marginal'], ['oracle'])) == 6 + 5


# ── paired comparisons ──────────────────────────────────────────────────────

def test_paired_pairs_on_point_seed_reference():
    recs = _records()
    # drop one seed of baptista at p = 10: pairs use the common seeds only
    recs = [r for r in recs if not (r['method'] == 'baptista' and r['seed'] == 4
                                    and r['_point']['p'] == 10)]
    cfg = _cfg(['oracle', 'baptista', 'original_ism'], refs=['oracle_marginal', 'gaussian'])
    reps = sa.rep_rows(cfg, recs)
    comps = [{'a': 'original_ism', 'b': 'baptista'}, {'a': 'original_ism', 'b': 'oracle'},
             {'a': 'oracle', 'b': 'oracle'}, {'a': 'original_ism', 'b': 'original_ism:matrix'},
             {'a': 'original_ism', 'b': 'not_there'}]
    pr = sa.paired(reps, comps, 'e1', ['oracle_marginal', 'gaussian'], ['p'])
    ob = pr[(pr['a'] == 'original_ism') & (pr['b'] == 'baptista')]
    assert sorted(ob['p']) == [5, 10] and set(ob['reference']) == {'oracle_marginal'}
    r10 = ob[ob['p'] == 10].iloc[0]
    assert r10['n_pairs'] == 3

    def get(m, p):
        return {r['seed']: r for r in recs if r['_label'] == m and r['_point']['p'] == p}
    A, B = get('original_ism', 10), get('baptista', 10)
    d = np.array([A[s]['metrics']['alpha_cos2'] - B[s]['metrics']['alpha_cos2']
                  for s in (1, 2, 3)])
    assert r10['alpha_cos2_diff_mean'] == pytest.approx(d.mean())
    assert r10['alpha_cos2_diff_mcse'] == pytest.approx(d.std(ddof=1) / math.sqrt(3))
    assert r10['alpha_cos2_diff_median'] == pytest.approx(np.median(d))
    assert r10['frac_a_better'] == pytest.approx((d > 0).mean())
    de = np.array([abs(A[s]['metrics']['att_learned_AIPW_err'])
                   - abs(B[s]['metrics']['att_learned_AIPW_err']) for s in (1, 2, 3)])
    assert r10['abs_att_err_AIPW_diff_mean'] == pytest.approx(de.mean())
    assert r10['abs_att_err_AIPW_diff_mcse'] == pytest.approx(de.std(ddof=1) / math.sqrt(3))
    assert r10['h_norm_err_diff_mean'] == pytest.approx(0.0)
    assert r10['w_score_mse_a_median'] == pytest.approx(
        np.median([A[s]['info']['w_score_mse'] for s in (1, 2, 3)]))
    # reference-free side pairs on (point, n, seed); two reference-free methods: once
    oo = pr[(pr['a'] == 'original_ism') & (pr['b'] == 'oracle')]
    assert len(oo) == 2 and set(oo['b_reference']) == {'none'}
    assert len(pr[(pr['a'] == 'oracle') & (pr['b'] == 'oracle')]) == 2
    assert set(pr[(pr['a'] == 'oracle')]['reference']) == {'none'}
    mx = pr[pr['b'] == 'original_ism:matrix']
    assert len(mx) == 2 and np.allclose(mx['alpha_cos2_diff_mean'], 0.1)
    assert not len(pr[pr['b'] == 'not_there'])
    assert sa.missing_comparisons(reps, comps) == [comps[-1]]


# ── master ──────────────────────────────────────────────────────────────────

def _suite_records():
    recs = _records()
    # experiment e2 shares the original_ism fits (under another label) for seeds 1..2
    e2 = []
    for r in recs:
        if r['method'] == 'original_ism' and r['_label'] == 'original_ism' and r['seed'] <= 2:
            e2.append(dict(copy.deepcopy(r), _experiment='e2', _label='oi_alias'))
    return recs, e2


def test_build_master_rows_labels_matrix_histories():
    recs, e2 = _suite_records()
    master, mem, settings, hist = bm.build_master(recs + e2, ['p'])
    base = master[~master['method'].str.endswith(':matrix')]
    assert not base.duplicated(['fit_hash', 'seed']).any()
    assert not master.duplicated(['fit_hash', 'seed', 'method']).any()
    n_fits = len({(r['fit_hash'], r['seed']) for r in recs})
    assert len(base) == n_fits
    mx = master[master['method'] == 'original_ism:matrix']
    assert len(mx) == 2 * 4
    oi = master[(master['method'] == 'original_ism') & (master['seed'] == 1)
                & (master['p'] == 5)].iloc[0]
    assert oi['labels'] == ('original_ism;original_ism[init=save,epoch_scale=1,'
                            'projection=trainable];oi_alias')
    assert oi['experiments'] == 'e1;e2' and oi['reference'] == 'oracle_marginal'
    assert (oi['w_init'], oi['w_epoch_scale'], oi['w_projection']) == ('save', 1, 'trainable')
    assert oi['gamma'] == 1.0 and oi['n'] == 1000
    assert 'w_history_train' not in master and 'eigvals_top' not in master
    m1 = mx[(mx['seed'] == 1) & (mx['p'] == 5)].iloc[0]
    assert m1['alpha_cos2'] == pytest.approx(oi['matrix_alpha_cos2'])
    assert pd.isna(m1['score_mse']) and pd.isna(m1['matrix_alpha_cos2'])
    assert m1['w_score_mse'] == oi['w_score_mse'] and m1['labels'].endswith('oi_alias:matrix')
    orc = master[master['method'] == 'oracle'].iloc[0]
    assert orc['reference'] == 'none' and pd.isna(orc['w_init'])
    assert len(master[master['method'] == '_att_benchmarks']) == 8
    assert len(hist) == 8 and hist[0]['w_history_val'] == [1.1, 0.6]
    assert set(settings) == set(master['fit_hash'])
    # membership: one row per (experiment, label, fit, seed) + the :matrix rows
    assert len(mem[mem['experiment'] == 'e2']) == 2 * 2 * 2
    assert set(mem[mem['experiment'] == 'e2']['label']) == {'oi_alias', 'oi_alias:matrix'}
    # conflicting content for the same (fit_hash, seed) is an error
    bad = copy.deepcopy(e2[0])
    bad['metrics']['alpha_cos2'] = 0.0
    with pytest.raises(ValueError, match='different contents'):
        bm.build_master(recs + [bad], ['p'])


def test_info_keys_clashing_with_columns_are_prefixed():
    """Info keys equal to an identifier / DGP / metric column (yao_cim and sasaki_rbf
    record 'seed' and 'runtime_sec', dmave 'n', 'p', 'method') are kept as 'info_<key>':
    they never overwrite the identifiers and never duplicate a master column (the
    round-2 fast path failed on a duplicated 'seed' column before this)."""
    r = _rec('yao_cim', 1, 5)
    r['info'] = dict(r['info'], seed=99, n=700, p=5, method='cim', runtime_sec=7.0,
                     alpha_cos2=0.1, reference='x', label='y')
    f = sa.flat_record(r, ['p'])
    assert (f['seed'], f['n'], f['p'], f['method']) == (1, 1000, 5, 'yao_cim')
    assert f['runtime_sec'] == 1.0 and f['alpha_cos2'] == 0.9
    assert (f['info_seed'], f['info_n'], f['info_p'], f['info_method']) == (99, 700, 5, 'cim')
    assert (f['info_runtime_sec'], f['info_alpha_cos2']) == (7.0, 0.1)
    assert (f['info_reference'], f['info_label']) == ('x', 'y')
    master = bm.build_master([r, _bench(1, 5)], ['p'])[0]
    assert master.columns.is_unique
    row = master[master['method'] == 'yao_cim'].iloc[0]
    assert row['seed'] == 1 and row['info_seed'] == 99 and row['reference'] == 'none'


def test_experiment_tables_from_master_equal_summarize_ams():
    recs, e2 = _suite_records()
    master, mem, _, _ = bm.build_master(recs + e2, ['p'])
    comps = [('original_ism', 'baptista'), ('original_ism', 'original_ism:matrix'),
             ('original_ism', 'oracle')]
    cfg1 = _cfg(['oracle', 'baptista', 'original_ism',
                 'original_ism[init=save,epoch_scale=1,projection=trainable]'], comps=comps)
    for cfg, rs in ((cfg1, recs), (_cfg(['oi_alias'], name='e2'), e2)):
        reps_m, summ_m, pair_m = bm.experiment_tables(master, mem, cfg)
        reps_d = sa.rep_rows(cfg, rs)
        g = cfg['grid']
        summ_d = sa.summarize(reps_d, cfg['experiment'], g['references'], g['methods'], ['p'])
        pair_d = sa.paired(reps_d, cfg['summary']['comparisons'], cfg['experiment'],
                           g['references'], ['p'])
        pd.testing.assert_frame_equal(summ_m, summ_d, check_dtype=False)
        if len(pair_d):
            pd.testing.assert_frame_equal(pair_m, pair_d, check_dtype=False)
        else:
            assert not len(pair_m)
    assert len(summ_m) == 2 * 2 and set(summ_m['n_reps']) == {2}


def test_ablation_summary_counts_shared_fits_once():
    recs = []
    for p in (30, 50):
        for s in range(1, 5):
            for init, w in (('save', 0.5 if s < 3 else 1.2), ('dmave', 0.3)):
                st = {'w_net': {'init': init, 'epoch_scale': 1, 'projection': 'trainable'}}
                r = _rec('baptista', s, p, ref='oracle_control', settings=st, w=w,
                         experiment='training_ablation',
                         label=f'baptista[init={init},epoch_scale=1,projection=trainable]')
                recs.append(r)
                if init == 'save':       # the default variant is also the plain label
                    recs.append(dict(copy.deepcopy(r), _label='baptista'))
            recs.append(_rec('oracle', s, p, w=None, experiment='training_ablation'))
    master, mem, _, _ = bm.build_master(recs, ['p'])
    ab = bm.ablation_summary(master, mem, 'training_ablation', ['p'])
    assert len(ab) == 2 * 3
    sv = ab[(ab['p'] == 30) & (ab['w_init'] == 'save')].iloc[0]
    assert sv['n_reps'] == 4 and sv['frac_w_learned'] == pytest.approx(0.5)
    assert sv['labels'] == 'baptista[init=save,epoch_scale=1,projection=trainable];baptista'
    assert sv['w_score_mse_mean'] == pytest.approx(np.mean([0.5, 0.5, 1.2, 1.2]))
    assert sv['w_score_mse_mcse'] == pytest.approx(
        np.std([0.5, 0.5, 1.2, 1.2], ddof=1) / 2)
    assert sv['w_init_alpha_cos2_median'] == pytest.approx(0.3)
    dm = ab[(ab['p'] == 50) & (ab['w_init'] == 'dmave')].iloc[0]
    assert dm['frac_w_learned'] == 1.0
    orc = ab[ab['method'] == 'oracle']
    assert len(orc) == 2 and orc['w_init'].isna().all() and orc['frac_w_learned'].isna().all()


def test_undefined_metrics_are_counted_not_hidden():
    """h_norm_err is undefined (None) when tr(H) <= 0, common for the :matrix readout:
    the statistics use the defined replicates and say how many (<m>_n, <m>_n_pairs)."""
    recs = _records()
    hm = {1: None, 2: 0.7, 3: None, 4: 0.9}          # matrix h_norm_err per seed
    for r in recs:
        if r['method'] == 'original_ism':
            r['metrics']['matrix_h_norm_err'] = hm[r['seed']]
    cfg = _cfg(['oracle', 'original_ism'])
    reps = sa.rep_rows(cfg, recs)
    summ = sa.summarize(reps, 'e1', ['oracle_marginal'], cfg['grid']['methods'], ['p'])
    mx = summ[(summ['p'] == 10) & (summ['method'] == 'original_ism:matrix')].iloc[0]
    assert mx['n_reps'] == 4 and mx['h_norm_err_n'] == 2
    assert mx['h_norm_err_mean'] == pytest.approx(0.8)
    assert mx['h_norm_err_mcse'] == pytest.approx(np.std([0.7, 0.9], ddof=1) / math.sqrt(2))
    assert mx['alpha_cos2_n'] == 4 and mx['att_AIPW_n'] == 4
    assert mx['score_mse_n'] == 0 and pd.isna(mx.get('score_mse_median'))
    oi = summ[(summ['p'] == 10) & (summ['method'] == 'original_ism')].iloc[0]
    assert oi['h_norm_err_n'] == 4
    # columns sit next to their statistics
    cols = list(summ.columns)
    assert cols.index('h_norm_err_n') == cols.index('h_norm_err_mcse') + 1
    # paired: the h_norm_err block uses the 2 seeds where both sides are defined
    pr = sa.paired(reps, [{'a': 'original_ism', 'b': 'original_ism:matrix'}], 'e1',
                   ['oracle_marginal'], ['p'])
    r10 = pr[pr['p'] == 10].iloc[0]
    assert r10['n_pairs'] == 4 and r10['h_norm_err_n_pairs'] == 2
    assert r10['alpha_cos2_n_pairs'] == 4 and r10['abs_att_err_AIPW_n_pairs'] == 4
    want = [0.3 - 0.7, 0.3 - 0.9]
    assert r10['h_norm_err_diff_mean'] == pytest.approx(np.mean(want))
    assert r10['h_norm_err_diff_mcse'] == pytest.approx(np.std(want, ddof=1) / math.sqrt(2))
    assert r10['frac_a_lower_h_norm_err'] == 1.0
    # all undefined on one side: count 0, no statistics
    for r in recs:
        if r['method'] == 'original_ism':
            r['metrics']['matrix_h_norm_err'] = None
    pr0 = sa.paired(sa.rep_rows(cfg, recs), [{'a': 'original_ism', 'b': 'original_ism:matrix'}],
                    'e1', ['oracle_marginal'], ['p'])
    assert (pr0['h_norm_err_n_pairs'] == 0).all()
    assert 'h_norm_err_diff_mean' not in pr0 or pr0['h_norm_err_diff_mean'].isna().all()


def test_ablation_summary_counts_undefined():
    recs = []
    for s in range(1, 5):
        st = {'w_net': {'init': 'save', 'epoch_scale': 1, 'projection': 'trainable'}}
        r = _rec('baptista', s, 30, ref='oracle_control', settings=st,
                 experiment='training_ablation',
                 label='baptista[init=save,epoch_scale=1,projection=trainable]')
        if s > 1:
            r['info']['w_init_alpha_cos2'] = None
        recs.append(r)
    master, mem, _, _ = bm.build_master(recs, ['p'])
    ab = bm.ablation_summary(master, mem, 'training_ablation', ['p']).iloc[0]
    assert ab['n_reps'] == 4 and ab['w_init_alpha_cos2_n'] == 1
    assert ab['w_score_mse_n'] == 4 and ab['alpha_cos2_n'] == 4


# ── glue: both scripts on fake fit files laid out by ams_config ────────────

def _fake_fits(cfg, root):
    """Write metadata.json and a synthetic rep JSON (valid hashes, agreeing cohort
    checksums) for every key x seed of a config's grid."""
    from causal_embedding.utils import ams_config as ac
    keys, _ = ac.expand_grid(cfg)
    for key in keys:
        fdir = ac.fit_dir(root, cfg, key)
        ac.ensure_metadata(fdir, key.meta)
        for seed in ac.seeds(cfg):
            if (fdir / f'rep_{seed}.json').exists():
                continue
            label = sa.key_label(key)
            if key.method == sa.ATT_BENCH:
                rec = _bench(seed, key.meta['dgp']['p'], key.n)
            else:
                rng = np.random.default_rng(abs(hash((key.fit_hash, seed))) % 2**32)
                mat = (dict(alpha_cos2=0.5, h_norm_err=0.4, att_learned_AIPW_err=0.2)
                       if key.method == 'original_ism' else None)
                rec = _rec(key.method, seed, key.meta['dgp']['p'], label=label,
                           alpha=float(rng.uniform()), att=float(rng.normal(0, 0.2)),
                           matrix=mat, hist=True, n=key.n)
            rec = {k: v for k, v in rec.items() if not k.startswith('_')}
            rec.update(fit_hash=key.fit_hash, data_hash=key.data_hash, n=key.n, seed=seed,
                       method=key.method, cohort_checksum=f'c-{key.data_hash}-{seed}',
                       reference=key.reference)
            if key.meta.get('ext_hash'):
                rec.update(ext_hash=key.meta['ext_hash'], ext_checksum=f'x{seed}')
            ac.write_json_atomic(fdir / f'rep_{seed}.json', rec)
    return keys


def test_scripts_on_fake_fits(tmp_path, capsys):
    import yaml
    from causal_embedding.utils import ams_config as ac
    out, tables = tmp_path / 'out', tmp_path / 'tables'
    common = {'base': str(REPO / 'configs' / 'ams' / 'fast.yaml'),
              'output_root': str(out), 'tables_root': str(tables),
              'dgp': {'p': 10, 'n_ext': 500}}
    c1 = dict(common, experiment='alpha',
              grid={'sample_sizes': [200], 'seeds': [1, 2, 3], 'dgp': {'p': [10]},
                    'methods': ['oracle', 'baptista', 'original_ism'],
                    'references': ['oracle_marginal', 'gaussian']},
              summary={'comparisons': [{'a': 'original_ism', 'b': 'baptista'},
                                       {'a': 'original_ism', 'b': 'original_ism:matrix'}]})
    c2 = dict(common, experiment='beta',
              grid={'sample_sizes': [200], 'seeds': [1, 2], 'dgp': {'p': [10]},
                    'methods': ['oracle', 'original_ism'], 'references': ['gaussian']},
              summary={'comparisons': [{'a': 'original_ism', 'b': 'oracle'}]})
    paths = []
    for c in (c1, c2):
        p = tmp_path / f"{c['experiment']}.yaml"
        p.write_text(yaml.safe_dump(c))
        paths.append(p)
        _fake_fits(ac.load_experiment(p), out)
    suite = tmp_path / 'suite.yaml'
    suite.write_text(yaml.safe_dump({'configs': [p.name for p in paths]}))

    assert sa.main(['--config', str(paths[0])]) == 0
    summ = pd.read_csv(tables / 'alpha.csv')
    assert 'alpha_cos2_mcse' in summ and 'att_rmse_AIPW_mcse' in summ
    assert 'original_ism:matrix' in set(summ['method'])
    pr = pd.read_csv(tables / 'alpha_paired.csv')
    assert len(pr) == 2 * 2 and 'alpha_cos2_diff_mcse' in pr

    assert bm.main(['--suite', str(suite)]) == 0
    r2 = tables / 'round2'
    master = pd.read_csv(r2 / 'master_results.csv')
    base = master[~master['method'].str.endswith(':matrix')]
    assert not base.duplicated(['fit_hash', 'seed']).any()
    # alpha: bench + oracle + 2 refs x (baptista, original_ism) = 6 settings x 3 seeds;
    # beta adds nothing new (its fits are alpha's)
    assert len(base) == 6 * 3
    oi = base[(base['method'] == 'original_ism') & (base['reference'] == 'gaussian')]
    assert set(oi[oi['seed'] <= 2]['experiments']) == {'alpha;beta'}
    assert set(oi[oi['seed'] == 3]['experiments']) == {'alpha'}
    assert len(master) - len(base) == 2 * 3
    a_d = pd.read_csv(tables / 'alpha.csv')
    a_m = pd.read_csv(r2 / 'alpha_summary.csv')
    pd.testing.assert_frame_equal(a_m, a_d, check_dtype=False)
    pd.testing.assert_frame_equal(pd.read_csv(r2 / 'alpha_paired.csv'), pr, check_dtype=False)
    assert (r2 / 'beta_summary.csv').exists() and (r2 / 'beta_paired.csv').exists()
    hist = [json.loads(line) for line in (r2 / 'master_histories.jsonl').read_text().splitlines()]
    assert len(hist) == 5 * 3      # every fake fit but the benchmarks has histories
    prov = json.loads((r2 / 'master.json').read_text())
    assert prov['n_unique_fits'] == 18 and [c['experiment'] for c in prov['configs']] == \
        ['alpha', 'beta']
    assert json.loads((r2 / 'master_settings.json').read_text()).keys() == \
        set(master['fit_hash'])

    # strict: a missing replicate in any config stops the build; --allow-partial labels it
    k = [k for k in ac.expand_grid(ac.load_experiment(paths[1]))[0]
         if k.method == 'original_ism'][0]
    ac.fit_path(out, ac.load_experiment(paths[1]), k, 2).unlink()
    capsys.readouterr()
    assert bm.main(['--suite', str(suite)]) == 2
    err = capsys.readouterr().err
    assert 'missing' in err and '--method original_ism --reference gaussian --seeds 2' in err
    assert bm.main(['--suite', str(suite), '--allow-partial']) == 0
    part = pd.read_csv(r2 / 'partial' / 'master_results.csv')
    assert part['partial'].all()


def test_scripts_sweep_axis_and_variants(tmp_path):
    """grid.dgp.p sweep + variant_grid labels: per-config tables group by (p, n,
    reference, label); the master dedupes labels that share a fit; the training-ablation
    table counts each fit once."""
    import yaml
    from causal_embedding.utils import ams_config as ac
    out, tables = tmp_path / 'out', tmp_path / 'tables'
    common = {'base': str(REPO / 'configs' / 'ams' / 'fast.yaml'),
              'output_root': str(out), 'tables_root': str(tables), 'dgp': {'n_ext': 500}}
    vlab = 'baptista[init=random,projection=trainable]'
    abl = dict(common, experiment='training_ablation',
               grid={'sample_sizes': [200], 'seeds': [1, 2], 'dgp': {'p': [5, 10]},
                     'methods': ['oracle', 'baptista'], 'references': ['oracle_control']},
               variant_grid={'baptista': {'w_net.init': ['save', 'random'],
                                          'w_net.projection': ['trainable', 'fixed_oracle']}},
               summary={'comparisons': [{'a': vlab, 'b': 'baptista'}]})
    main = dict(common, experiment='mainlike',
                grid={'sample_sizes': [200], 'seeds': [1, 2, 3], 'dgp': {'p': [5, 10]},
                      'methods': ['oracle', 'baptista'], 'references': ['oracle_control']},
                summary={'comparisons': [{'a': 'baptista', 'b': 'oracle'}]})
    paths, keys = [], []
    for c in (main, abl):
        p = tmp_path / f"{c['experiment']}.yaml"
        p.write_text(yaml.safe_dump(c))
        paths.append(p)
        keys.append(_fake_fits(ac.load_experiment(p), out))
    (tmp_path / 'suite.yaml').write_text(yaml.safe_dump({'configs': [p.name for p in paths]}))

    assert sa.main(['--config', str(paths[1])]) == 0
    summ = pd.read_csv(tables / 'training_ablation.csv')
    labels = ac.method_labels(ac.load_experiment(paths[1]))
    assert len(labels) == 2 + 4
    fit_rows = summ[~summ['method'].str.startswith('att_')]
    assert sorted(fit_rows['p'].unique()) == [5, 10]
    assert len(fit_rows) == 2 * len(labels) and set(fit_rows['method']) == set(labels)
    assert (fit_rows['n_reps'] == 2).all()
    pr = pd.read_csv(tables / 'training_ablation_paired.csv')
    assert len(pr) == 2 and set(pr['p']) == {5, 10}

    assert bm.main(['--suite', str(tmp_path / 'suite.yaml')]) == 0
    r2 = tables / 'round2'
    master = pd.read_csv(r2 / 'master_results.csv')
    seeds = {'mainlike': 3, 'training_ablation': 2}
    expect = {(k.fit_hash, s) for ks, c in zip(keys, (main, abl)) for k in ks
              for s in range(1, seeds[c['experiment']] + 1)}
    assert len(master) == len(expect)            # no original_ism: no matrix rows
    assert {(h, s) for h, s in zip(master['fit_hash'], master['seed'])} == expect
    default = master[(master['method'] == 'baptista') & (master['seed'] == 1)
                     & (master['p'] == 5) & (master['w_init'] == 'save')
                     & (master['w_projection'] == 'trainable')].iloc[0]
    assert set(default['labels'].split(';')) >= {'baptista',
                                                 'baptista[init=save,projection=trainable]'}
    assert default['experiments'] == 'mainlike;training_ablation'
    ab = pd.read_csv(r2 / 'training_ablation_summary.csv')
    k_abl = [k for k in keys[1] if k.method != sa.ATT_BENCH]
    groups = {(k.meta['dgp']['p'], k.method, k.meta['settings'].get('w_net', {}).get('init'),
               k.meta['settings'].get('w_net', {}).get('projection')) for k in k_abl}
    assert len(ab) == len(groups) and (ab['n_reps'] == 2).all()
    assert {'frac_w_learned', 'w_init_alpha_cos2_median', 'w_final_alpha_cos2_mcse',
            'w_epochs_run_mean'} <= set(ab.columns)
    s_main = pd.read_csv(r2 / 'mainlike_summary.csv')
    assert (s_main['n_reps'] == 3).all()           # seeds of mainlike, not of the ablation
    assert sa.main(['--config', str(paths[0])]) == 0
    pd.testing.assert_frame_equal(s_main, pd.read_csv(tables / 'mainlike.csv'),
                                  check_dtype=False)
    pd.testing.assert_frame_equal(pd.read_csv(r2 / 'training_ablation_labels_summary.csv'), summ,
                                  check_dtype=False)
