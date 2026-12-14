"""AMS round-2 pipeline: DGP sweep axis, method variants, suites, multi-config runner,
matrix_* evaluation (refs/notes/ams_round2_brief.md sections 2.1-2.5).

    OMP_NUM_THREADS=4 .venv/bin/python -m pytest -q tests/test_ams_round2_pipeline.py

Configs are built as dicts or written to temporary folders (independent of configs/ams/).
"""

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))

from causal_embedding.models import ams_registry as reg            # noqa: E402
from causal_embedding.utils import ams_config as ac                  # noqa: E402


# Round-1 main.yaml (p = 30, n in {1000, 2000}) written out explicitly, so the test does
# not depend on the current configs/ams files.
ROUND1_CFG = {
    'experiment': 'round1_main',
    'dgp': {'name': 'ams_mixture_v1', 'p': 30, 'k': 1, 'n_ext': 20000, 'mix_mean': 0.8,
            'mix_var': 0.36, 'gamma': 1.0, 'treat_share': 0.3, 'tau': 0.5, 'noise': 1.0,
            'ab_dp': 0.75, 'direction_seed': 0},
    'grid': {'sample_sizes': [1000, 2000], 'seed_start': 1, 'n_reps': 20,
             'references': ['oracle_marginal', 'external', 'gaussian'],
             'methods': ['oracle', 'sasaki_rbf', 'yao_cim', 'dmave']},
    'references': {'oracle_marginal': {'kind': 'oracle_marginal'},
                   'oracle_control': {'kind': 'oracle_control'},
                   'gaussian': {'kind': 'gaussian'},
                   'external': {'kind': 'external', 'fit': 'ica_mixture'}},
    'methods': {},
    'evaluation': {'n_store_eigvecs': 2, 'att_benchmarks': True,
                   'att': {'folds': 5, 'spline_knots': 6, 'spline_logit_C': 1.0,
                           'clip': 1.0e-3, 'full_learners': ['linear', 'gbm']}},
}
# Hashes computed with the round-1 code (commit d62432c) before the round-2 changes; the
# fit folders exist under outputs/ams/ams_mixture_v1/n_1000/fit/.
ROUND1_HASHES = {   # (n, p, method): (fit_hash, data_hash)
    (1000, 30, '_att_benchmarks'): ('bd7e533e3be5', '03621d60203e'),
    (1000, 30, 'oracle'): ('7e4082058c08', '03621d60203e'),
    (1000, 30, 'sasaki_rbf'): ('981a6b0bf741', '03621d60203e'),
    (1000, 30, 'yao_cim'): ('9e919899d8a4', '03621d60203e'),
    (1000, 30, 'dmave'): ('6656af133c7e', '03621d60203e'),
    (2000, 30, 'dmave'): ('d9e35b9fc256', '78193fac8e1c'),
    (1000, 50, '_att_benchmarks'): ('42a911c849e2', 'dd7a02faac6d'),
    (1000, 50, 'yao_cim'): ('84eb5d01a311', 'dd7a02faac6d'),
    (1000, 50, 'dmave'): ('928b276d4e29', 'dd7a02faac6d'),
}


def _cfg(**over):
    cfg = copy.deepcopy(ROUND1_CFG)
    for k, v in over.items():
        cfg[k] = v
    return cfg


def _has_w_setting(key):
    return key in reg.resolve('baptista', {})['w_net']


# ── unchanged round-1 identities ────────────────────────────────────────────

def test_round1_hashes_and_paths_unchanged():
    cfg = _cfg()
    keys, skipped = ac.expand_grid(cfg)
    assert skipped == []
    got = {(k.n, k.meta['dgp']['p'], k.method): (k.fit_hash, k.data_hash) for k in keys}
    for key, val in ROUND1_HASHES.items():
        if key[1] == 30:
            assert got[key] == val, key
    dm = [k for k in keys if k.method == 'dmave' and k.n == 1000][0]
    assert dm.label == 'dmave' and dm.point == {} and dm.reference is None
    assert ac.fit_dir('/R', cfg, dm) == Path('/R/ams_mixture_v1/n_1000/fit/dmave/6656af133c7e')
    assert ac.fit_dir('/R', None, dm) == ac.fit_dir('/R', cfg, dm)
    assert 'label' not in dm.meta and 'point' not in dm.meta
    assert ac.fit_key(cfg, 1000, 'dmave', None).fit_hash == '6656af133c7e'
    # the same cohorts reached through the sweep axis have the same identities
    sw = _cfg()
    sw['dgp'] = {k: v for k, v in sw['dgp'].items() if k != 'p'}
    sw['grid'] = dict(sw['grid'], dgp={'p': [30, 50]}, sample_sizes=[1000])
    keys2, _ = ac.expand_grid(sw)
    got2 = {(k.n, k.meta['dgp']['p'], k.method): (k.fit_hash, k.data_hash) for k in keys2}
    for key, val in ROUND1_HASHES.items():
        if key[0] == 1000:
            assert got2[key] == val, key
    k50 = [k for k in keys2 if k.method == 'dmave' and k.point == {'p': 50}][0]
    assert ac.fit_dir('/R', sw, k50) == Path('/R/ams_mixture_v1/n_1000/fit/dmave/928b276d4e29')


# ── DGP sweep axis ──────────────────────────────────────────────────────────

def test_dgp_sweep_expansion_and_filters():
    cfg = _cfg()
    cfg['grid'] = dict(cfg['grid'], sample_sizes=[200, 300], references=['gaussian'],
                       methods=['oracle', 'dmave'],
                       dgp={'p': [5, 10], 'gamma': [1.0, 3.0]})
    pts = ac.dgp_points(cfg)
    assert pts == [{'gamma': 1.0, 'p': 5}, {'gamma': 3.0, 'p': 5},
                   {'gamma': 1.0, 'p': 10}, {'gamma': 3.0, 'p': 10}]
    assert ac.dgp_points(_cfg()) == [{}]
    d = ac.resolved_dgp(cfg, 300, {'p': 10, 'gamma': 3.0})
    assert (d['p'], d['gamma'], d['n'], d['tau']) == (10, 3.0, 300, 0.5)
    assert ac.resolved_dgp(cfg, 300)['p'] == 30          # cfg['dgp'] without a point
    keys, _ = ac.expand_grid(cfg)
    # n outermost, then the point; per (n, point): ATT benchmark, oracle, dmave
    assert len(keys) == 2 * 4 * 3
    assert [(k.n, k.point, k.method) for k in keys[:3]] == [
        (200, {'gamma': 1.0, 'p': 5}, '_att_benchmarks'), (200, {'gamma': 1.0, 'p': 5}, 'oracle'),
        (200, {'gamma': 1.0, 'p': 5}, 'dmave')]
    assert keys[-1].n == 300 and keys[-1].point == {'gamma': 3.0, 'p': 10}
    assert len({k.data_hash for k in keys}) == 8
    for k in keys:
        assert k.meta['dgp'] == ac.resolved_dgp(cfg, k.n, k.point)
        assert list(k.point) == sorted(k.point)
    # filters
    k10, _ = ac.expand_grid(cfg, p=[10])
    assert len(k10) == 2 * 2 * 3 and all(k.meta['dgp']['p'] == 10 for k in k10)
    kg, _ = ac.expand_grid(cfg, dgp_filter={'gamma': [3.0]}, sample_sizes=[300],
                           methods=['dmave'])
    assert [(k.n, k.point) for k in kg] == [(300, {'gamma': 3.0, 'p': 5}),
                                            (300, {'gamma': 3.0, 'p': 10})]
    with pytest.raises(ValueError, match='not in the config grid'):
        ac.expand_grid(cfg, p=[7])
    # p filter without a sweep uses cfg['dgp']['p']
    assert len(ac.expand_grid(_cfg(), p=[30])[0]) == len(ac.expand_grid(_cfg())[0])
    with pytest.raises(ValueError, match='not in the config grid'):
        ac.expand_grid(_cfg(), p=[50])
    for bad, msg in (({'n': [100]}, 'cannot sweep n'), ({'q': [1]}, 'unknown parameter'),
                     ({'p': []}, 'non-empty list'), ({'p': [5, 5]}, 'duplicate')):
        c = _cfg()
        c['grid'] = dict(c['grid'], dgp=bad)
        with pytest.raises(ValueError, match=msg):
            ac.expand_grid(c)


# ── method variants ─────────────────────────────────────────────────────────

def test_variant_grid_labels_and_hash_sharing():
    cfg = _cfg()
    cfg['grid'] = dict(cfg['grid'], sample_sizes=[1000], references=['gaussian'],
                       methods=['oracle', 'baptista', 'dmave', 'bap_fast'])
    cfg['variant_grid'] = {'baptista': {'w_net.init': ['random', 'save'],
                                        'w_net.lr': [0.003, 0.01]}}
    cfg['method_variants'] = {'bap_fast': {'method': 'baptista',
                                           'settings': {'w_net': {'lr': 0.01,
                                                                  'init': 'random'}}}}
    labels = ac.method_labels(cfg)
    assert labels == ['oracle', 'baptista', 'dmave', 'bap_fast',
                      'baptista[init=random,lr=0.003]', 'baptista[init=random,lr=0.01]',
                      'baptista[init=save,lr=0.003]', 'baptista[init=save,lr=0.01]']
    assert ac.label_spec(cfg, 'baptista[init=save,lr=0.01]') == \
        ('baptista', {'w_net': {'init': 'save', 'lr': 0.01}})
    assert ac.label_spec(cfg, 'dmave') == ('dmave', {})
    keys, _ = ac.expand_grid(cfg)
    by = {k.label: k for k in keys}
    assert set(by) == set(labels) | {'_att_benchmarks'}
    # fit identity from the base method and resolved settings, never the label
    assert by['baptista[init=save,lr=0.003]'].fit_hash == by['baptista'].fit_hash
    assert by['baptista[init=save,lr=0.003]'].meta == by['baptista'].meta
    assert by['bap_fast'].fit_hash == by['baptista[init=random,lr=0.01]'].fit_hash
    assert len({by[lab].fit_hash for lab in labels if lab.startswith('ba')}) == 4
    for lab in labels:
        k = by[lab]
        assert k.method in ('oracle', 'baptista', 'dmave')
        assert lab not in ac.dumps(k.meta) or lab in ('oracle', 'baptista', 'dmave')
        assert f'/fit/{k.method}/{k.fit_hash}' in str(ac.fit_dir('/R', cfg, k))
    assert by['baptista[init=random,lr=0.01]'].meta['settings']['w_net']['lr'] == 0.01
    # settings in cfg['methods'][base] are the base of the variant overrides
    c2 = copy.deepcopy(cfg)
    c2['methods'] = {'baptista': {'w_net': {'max_epochs': 7}}}
    k2 = ac.fit_key(c2, 1000, 'baptista[init=random,lr=0.01]', 'gaussian')
    assert k2.meta['settings']['w_net']['max_epochs'] == 7
    assert k2.meta['settings']['w_net']['init'] == 'random'
    # label filter
    sel, _ = ac.expand_grid(cfg, methods=['baptista[init=save,lr=0.01]'])
    assert [k.label for k in sel] == ['baptista[init=save,lr=0.01]']
    # errors: unknown labels / bases / settings
    bad = copy.deepcopy(cfg)
    bad['grid']['methods'] = ['baptista[init=sir]']
    with pytest.raises(ValueError, match='neither a registered method'):
        ac.expand_grid(bad)
    for vg, msg in (({'baptista': {'w_net.initt': ['save']}}, "unknown setting 'initt'"),
                    ({'not_a_method': {'x': [1]}}, 'unknown AMS method'),
                    ({'baptista': {'w_net.init': []}}, 'non-empty list')):
        c = copy.deepcopy(cfg)
        c['variant_grid'] = vg
        with pytest.raises(ValueError, match=msg):
            ac.method_labels(c)
    c = copy.deepcopy(cfg)
    c['method_variants'] = {'dmave': {'method': 'dmave', 'settings': {}}}
    with pytest.raises(ValueError, match='registered method name'):
        ac.method_labels(c)
    c['method_variants'] = {'v': {'method': 'dmave', 'settings': {'max_dimm': 3}}}
    with pytest.raises(ValueError, match="unknown setting 'max_dimm'"):
        ac.method_labels(c)
    assert ac.variant_label('x', [('a.b', True), ('c', None), ('d', 2)]) == \
        'x[b=true,c=null,d=2]'


@pytest.mark.skipif(not _has_w_setting('projection') or not _has_w_setting('epoch_scale'),
                    reason='W_NET projection / epoch_scale not registered yet')
def test_training_ablation_variants_dedupe():
    """Brief 4: the ablation grid; fixed_oracle variants dedupe across init by the
    registry's normalisation, and the default variant shares the plain fit."""
    cfg = _cfg()
    cfg['grid'] = dict(cfg['grid'], sample_sizes=[1000],
                       references=['oracle_control', 'oracle_marginal'],
                       methods=['oracle', 'baptista', 'original_ism'],
                       dgp={'p': [30, 50, 100]})
    axes = {'w_net.init': ['random', 'save', 'dmave', 'oracle'],
            'w_net.epoch_scale': [1, 2, 4],
            'w_net.projection': ['trainable', 'fixed_oracle']}
    cfg['variant_grid'] = {'baptista': axes, 'original_ism': axes}
    labels = ac.method_labels(cfg)
    assert len(labels) == 3 + 2 * 24
    assert 'original_ism[init=dmave,epoch_scale=2,projection=trainable]' in labels
    keys, _ = ac.expand_grid(cfg, references=['oracle_marginal'], p=[30])
    by = {k.label: k for k in keys}
    for base in ('baptista', 'original_ism'):
        assert by[f'{base}[init=save,epoch_scale=1,projection=trainable]'].fit_hash == \
            by[base].fit_hash
        for sc in (1, 2, 4):
            fixed = {by[f'{base}[init={i},epoch_scale={sc},projection=fixed_oracle]'].fit_hash
                     for i in axes['w_net.init']}
            assert len(fixed) == 1
            # init=oracle alone keeps W_v trainable: a different fit
            assert fixed.isdisjoint({by[f'{base}[init=oracle,epoch_scale={sc},'
                                       f'projection=trainable]'].fit_hash})
        n_unique = len({by[lab].fit_hash for lab in labels if lab.startswith(base)})
        assert n_unique == 4 * 3 + 3       # trainable: 4 inits x 3 scales; fixed: 3 scales
    k = by['baptista[init=random,epoch_scale=2,projection=fixed_oracle]']
    assert k.meta['settings']['w_net']['init'] == 'oracle'


# ── suites and several configs ──────────────────────────────────────────────

def _tiny(name, methods, refs=('gaussian',), p=(5,), seeds=(1, 2), **extra):
    cfg = _cfg()
    cfg['experiment'] = name
    cfg['dgp'] = dict(cfg['dgp'], n_ext=500)
    cfg['grid'] = {'sample_sizes': [200], 'seeds': list(seeds), 'methods': list(methods),
                   'references': list(refs), 'dgp': {'p': list(p)}}
    cfg.update(extra)
    return cfg


def test_expand_suite_dedupes_and_maps_labels():
    a = _tiny('a', ['oracle', 'dmave', 'baptista'], p=(5, 10))
    b = _tiny('b', ['dmave', 'baptista', 'bap2'], p=(10,), refs=('gaussian', 'oracle_marginal'),
              method_variants={'bap2': {'method': 'baptista', 'settings': {'w_net': {}}}})
    keys, labels = ac.expand_suite([a, b])
    assert len({k.fit_hash for k in keys}) == len(keys)
    ka, _ = ac.expand_grid(a)
    kb, _ = ac.expand_grid(b)
    assert {k.fit_hash for k in keys} == {k.fit_hash for k in ka + kb}
    assert len(keys) < len(ka) + len(kb)
    hb = ac.fit_key(b, 200, 'bap2', 'gaussian', {'p': 10}).fit_hash
    assert labels[hb] == {('a', 'baptista'), ('b', 'baptista'), ('b', 'bap2')}
    hd = ac.fit_key(a, 200, 'dmave', None, {'p': 5}).fit_hash
    assert labels[hd] == {('a', 'dmave')}
    att = ac.att_bench_key(a, 200, {'p': 10}).fit_hash
    assert labels[att] == {('a', '_att_benchmarks'), ('b', '_att_benchmarks')}
    # (path, cfg) pairs and a union-level filter: valid in one config is enough
    k2, l2 = ac.expand_suite([('x.yaml', a), ('y.yaml', b)], methods=['bap2'])
    assert [k.label for k in k2] == ['bap2', 'bap2'] and len(l2) == 2
    with pytest.raises(ValueError, match='not in the config grid'):
        ac.expand_suite([a, b], methods=['yao_cim'])
    per = ac.expand_configs([a, b], p=[5])
    assert [len(ks) for _, ks, _ in per] == [4, 0]
    # a fit hash with different metadata (n_ext is not in a dmave hash) is an error
    c = copy.deepcopy(a)
    c['experiment'] = 'c'
    c['dgp']['n_ext'] = 600
    with pytest.raises(ValueError, match='different metadata'):
        ac.expand_suite([a, c])
    sk = []
    o = _tiny('o', ['original_bce'], refs=('gaussian',))
    ac.expand_suite([o], skipped=sk)
    assert len(sk) == 1 and sk[0][0] == 'o'
    n, lab, ref, why = sk[0][1]
    assert (n, lab, ref, sk[0][1].point) == (200, 'original_bce', 'gaussian', {'p': 5})


def test_load_suite(tmp_path):
    (tmp_path / 'sub').mkdir()
    for name in ('one', 'two'):
        (tmp_path / 'sub' / f'{name}.yaml').write_text(yaml.safe_dump(
            {'base': str(REPO / 'configs' / 'ams' / 'default.yaml'), 'experiment': name,
             'grid': {'sample_sizes': [200], 'methods': ['dmave']}}))
    suite = tmp_path / 'suite.yaml'
    suite.write_text(yaml.safe_dump({'configs': ['sub/one.yaml', 'sub/two.yaml']}))
    got = ac.load_suite(suite)
    assert [c['experiment'] for _, c in got] == ['one', 'two']
    assert got[0][0] == (tmp_path / 'sub' / 'one.yaml').resolve()
    fast = ac.load_suite(suite, fast=True)
    assert [c['experiment'] for _, c in fast] == ['one_fast', 'two_fast']
    keys, labels = ac.expand_suite(got)
    assert all(labs == {('one', k.label), ('two', k.label)}
               for k in keys for labs in [labels[k.fit_hash]])
    suite.write_text(yaml.safe_dump({'configs': ['sub/one.yaml', 'sub/one.yaml']}))
    with pytest.raises(ValueError, match='unique'):
        ac.load_suite(suite)
    suite.write_text(yaml.safe_dump({'configs': ['sub/missing.yaml']}))
    with pytest.raises(ValueError, match='not found'):
        ac.load_suite(suite)
    suite.write_text(yaml.safe_dump({'configs': []}))
    with pytest.raises(ValueError, match='non-empty'):
        ac.load_suite(suite)


# ── evaluation: matrix_* metrics ────────────────────────────────────────────

def _run_ams_module():
    spec = importlib.util.spec_from_file_location('run_ams', REPO / 'scripts' / 'run' /
                                                  'run_ams.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_evaluate_fit_matrix_metrics():
    from causal_embedding.simulations.ams_dgp import simulate_ams
    ra = _run_ams_module()
    data = simulate_ams({'p': 5, 'n': 400, 'n_ext': 10}, 1)
    ctrl = data['A'] == 0
    a, b = data['alpha'].ravel(), data['beta'].ravel()
    H = np.outer(a, a) + 0.1 * np.eye(5)
    Hm = np.outer(b, b) + 0.05 * np.eye(5)
    cfg = {'evaluation': ROUND1_CFG['evaluation']}
    m, info, B = ra.evaluate_fit({'H': H, 'd': None, 'info': {'H_matrix': Hm, 'x': 1}},
                                 data, ctrl, cfg, 1, 'original_ism', {}, k=1)
    assert 'H_matrix' not in info and info['x'] == 1
    assert m['alpha_cos2'] > 0.999 and m['matrix_beta_cos2'] > 0.999
    assert m['h_matrix_alpha_cos2'] == m['matrix_alpha_cos2']
    for key in ('alpha_cos2', 'beta_cos2', 'beta_cos2_top2', 'h_norm_err', 'eigengap',
                'eigvals_top'):
        assert f'matrix_{key}' in m and m[f'matrix_{key}'] is not None
    learned = sorted(k for k in m if k.startswith('att_learned'))
    assert learned and sorted(k[len('matrix_'):] for k in m
                              if k.startswith('matrix_att_')) == learned
    # the plain metrics are unchanged by the matrix readout
    m0, _, _ = ra.evaluate_fit({'H': H, 'd': None, 'info': {}}, data, ctrl, cfg, 1,
                               'original_ism', {}, k=1)
    assert m0['h_matrix_alpha_cos2'] is None and not any(k.startswith('matrix_') for k in m0)
    assert {k: v for k, v in m.items() if not k.startswith(('matrix_', 'h_matrix'))} == \
        {k: v for k, v in m0.items() if k != 'h_matrix_alpha_cos2'}
    # H_matrix equal to H gives identical metrics
    m1, _, _ = ra.evaluate_fit({'H': H, 'd': None, 'info': {'H_matrix': H}}, data, ctrl,
                               cfg, 1, 'baptista', {}, k=1)
    for key in ('alpha_cos2', 'beta_cos2', 'h_norm_err', 'eigengap', 'att_learned_AIPW_err'):
        assert m1[f'matrix_{key}'] == m1[key], key


# ── runner: several configs, suite, dedup, manifest ─────────────────────────

def _env():
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
               TF_NUM_INTRAOP_THREADS='2', TF_NUM_INTEROP_THREADS='1',
               TF_CPP_MIN_LOG_LEVEL='3', PYTHONHASHSEED='0')
    return env


def _run(*args, check=True):
    p = subprocess.run([sys.executable, str(REPO / 'scripts' / 'run' / 'run_ams.py'),
                        *map(str, args)], capture_output=True, text=True, env=_env(),
                       cwd=str(REPO))
    if check and p.returncode != 0:
        raise AssertionError(f"run_ams {args} failed ({p.returncode}):\n{p.stdout}\n{p.stderr}")
    return p


def _write(path, spec):
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    return path


def test_runner_multi_config_suite(tmp_path):
    out = tmp_path / 'out'
    base = str(REPO / 'configs' / 'ams' / 'default.yaml')
    fast_net = {'max_epochs': 3, 'patience': 2}
    common = {'base': base, 'output_root': str(out), 'tables_root': str(tmp_path / 't'),
              'dgp': {'n_ext': 500}, 'runtime': {'jobs': 1, 'threads': 2},
              'methods': {'original_ism': {'w_net': fast_net, 'b_net': fast_net}}}
    a = _write(tmp_path / 'a.yaml', {**common, 'experiment': 'exp_a',
                                     'grid': {'sample_sizes': [200], 'seeds': [1, 2],
                                              'dgp': {'p': [4, 5]},
                                              'references': ['oracle_control'],
                                              'methods': ['oracle', 'dmave', 'original_ism']}})
    b = _write(tmp_path / 'b.yaml', {**common, 'experiment': 'exp_b',
                                     'grid': {'sample_sizes': [200], 'seeds': [1],
                                              'dgp': {'p': [5]},
                                              'references': ['oracle_control'],
                                              'methods': ['dmave']},
                                     'variant_grid': {'dmave': {'max_dim': [10, 3]}}})
    suite = _write(tmp_path / 'suite.yaml', {'configs': ['a.yaml', 'b.yaml']})
    cfga, cfgb = ac.load_experiment(a), ac.load_experiment(b)
    # exp_a: 2 points x (ATT, oracle, dmave, original_ism) x 2 seeds = 16 fits; exp_b adds
    # only dmave[max_dim=3] at p = 5, seed 1 (dmave[max_dim=10] = dmave, ATT shared)
    p = _run('--suite', suite, '--list')
    assert '17 fits selected, 0 cached, 17 to run' in p.stdout, p.stdout
    assert 'dmave[max_dim=3]' in p.stdout and 'exp_b:dmave[max_dim=10]' in p.stdout
    p = _run('--config', a, b, '--list', '--p', '5', '--method', 'dmave[max_dim=3]')
    assert '1 fits selected' in p.stdout, p.stdout
    p = _run('--config', a, '--config', b, '--list', '--method', 'nope', check=False)
    assert p.returncode != 0 and 'not in the config grid' in p.stderr
    p = _run('--suite', suite, '--seeds', '3', '--list', check=False)
    assert p.returncode != 0 and 'not in the configs' in p.stderr

    p = _run('--suite', suite)
    assert '17 to run' in p.stdout and 'ERR' not in p.stdout, p.stdout
    manifests = list(out.rglob('runs/*.json'))
    assert len(manifests) == 1 and manifests[0].name.split('_', 1)[1].startswith('suite_')
    man = json.loads(manifests[0].read_text())
    assert man['experiments'] == ['exp_a', 'exp_b']
    assert man['config_files'] == [str(a.resolve()), str(b.resolve())]
    assert sorted(man['resolved_configs']) == ['exp_a', 'exp_b']
    assert len(man['selected']) == 17 and all(s['status'] == 'done' for s in man['selected'])
    keys, labels = ac.expand_suite([cfga, cfgb])
    n_files = 0
    for k in keys:
        fdir = ac.fit_dir(out, None, k)
        assert (fdir / 'metadata.json').read_text() == ac.dumps(k.meta)
        assert fdir.parent.name == k.method
        for f in fdir.glob('rep_*.json'):
            n_files += 1
            text = f.read_text()
            rec = json.loads(text)
            assert rec['fit_hash'] == k.fit_hash and rec['method'] == k.method
            assert rec['n'] == 200 and rec['data_hash'] == k.data_hash
            assert 'label' not in rec and '[max_dim' not in text
            if k.method == 'original_ism':
                for key in ('matrix_alpha_cos2', 'matrix_h_norm_err',
                            'matrix_att_learned_AIPW_err'):
                    assert rec['metrics'][key] is not None, key
                assert rec['metrics']['h_matrix_alpha_cos2'] == \
                    rec['metrics']['matrix_alpha_cos2']
    assert n_files == 17
    # cohorts: (p = 4, 5) x seeds (1, 2)
    assert len(list(out.rglob('n_200/data/*/rep_*.npz'))) == 4
    # resume: nothing to run, no second manifest; a single config sees its own fits cached
    p = _run('--suite', suite)
    assert '17 fits selected, 17 cached, 0 to run' in p.stdout, p.stdout
    p = _run('--config', b)
    assert '3 fits selected, 3 cached, 0 to run' in p.stdout, p.stdout
    assert len(list(out.rglob('runs/*.json'))) == 1
    # different output roots cannot be pooled
    c = _write(tmp_path / 'c.yaml', {**common, 'experiment': 'exp_c',
                                     'output_root': str(tmp_path / 'other'),
                                     'grid': {'sample_sizes': [200], 'seeds': [1],
                                              'methods': ['dmave'],
                                              'references': ['gaussian']}})
    p = _run('--config', a, c, '--list', check=False)
    assert p.returncode != 0 and 'different output roots' in p.stderr
