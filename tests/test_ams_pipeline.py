"""Fast integration test of the AMS pipeline (runner -> summarizer) plus config/registry checks.

    OMP_NUM_THREADS=4 .venv/bin/python -m pytest -q tests/test_ams_pipeline.py

The integration test writes a tiny config (base: configs/ams/fast.yaml; p = 10, n = 200,
2 replicates, 5 epochs) into a temporary folder, runs scripts/run/run_ams.py and
scripts/summarize/summarize_ams.py there, and checks the exact grid, that adding a method
reuses every existing fit byte-identically, and that a missing replicate makes the
summarizer fail (and --allow-partial writes a labelled partial table).
"""

import copy
import csv
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))

from causal_embedding.models import ams_registry as reg            # noqa: E402
from causal_embedding.utils import ams_config as ac                  # noqa: E402

BRIEF_METHODS = ['oracle', 'baptista', 'original_ism', 'original_bce', 'residualized',
                 'sasaki_nn', 'ref_sasaki_nn', 'sasaki_rbf', 'yao_cim', 'dmave', 'opg_nn',
                 'direct_gaussian']
BRIEF_NEEDS_REF = {'baptista', 'original_ism', 'original_bce', 'residualized',
                   'ref_sasaki_nn'}
PAPER = REPO / 'configs' / 'ams' / 'paper'


# ── registry and config ─────────────────────────────────────────────────────

def test_registry_covers_brief():
    assert sorted(reg.METHODS) == sorted(BRIEF_METHODS)
    assert {m for m in reg.METHODS if reg.uses_reference(m)} == BRIEF_NEEDS_REF
    from causal_embedding.models import ams_estimators
    assert BRIEF_NEEDS_REF == ams_estimators.NEEDS_REFERENCE
    for m in BRIEF_METHODS:
        assert callable(reg.get_fit(m))
        assert isinstance(reg.method_version(m), str) and reg.method_version(m)
    with pytest.raises(ValueError, match='unknown AMS method'):
        reg.get_fit('not_a_method')
    with pytest.raises(ValueError, match='unknown settings'):
        reg.resolve('baptista', {'w_nett': {}})
    with pytest.raises(ValueError, match='unknown reference kind'):
        reg.resolve_reference({'kind': 'nope'})
    assert reg.reference_name({'kind': 'external'}) == 'external_ica_mixture'
    assert reg.reference_name({'kind': 'external', 'fit': 'gmm'}) == 'external_gmm_full'


def test_default_yaml_matches_module_defaults():
    """configs/ams/default.yaml documents exactly the module defaults."""
    cfg = ac.load_experiment(ac.DEFAULT_CONFIG)
    assert sorted(cfg['methods']) == sorted(BRIEF_METHODS)
    for m, settings in cfg['methods'].items():
        assert reg.resolve(m, settings) == reg.resolve(m, {}), m
    from causal_embedding.simulations import ams_dgp
    dgp = ac.resolved_dgp(cfg, ams_dgp.DEFAULTS['n'])
    assert {k: v for k, v in dgp.items() if k != 'name'} == ams_dgp.DEFAULTS
    for label, r in cfg['references'].items():
        assert reg.resolve_reference(r) == reg.resolve_reference({k: v for k, v in r.items()
                                                                  if k in ('kind', 'fit')})


def test_main_grid_and_hash_reuse():
    main = ac.load_experiment(PAPER / 'main.yaml')
    keys, skipped = ac.expand_grid(main)
    n_ref = len(BRIEF_NEEDS_REF) * 3 - 1           # original_bce x gaussian is skipped
    n_free = len(BRIEF_METHODS) - len(BRIEF_NEEDS_REF)
    assert len(keys) == 2 * (1 + n_ref + n_free)   # + ATT benchmarks per sample size
    assert [(n, m, r) for n, m, r, _ in skipped] == [(1000, 'original_bce', 'gaussian'),
                                                     (2000, 'original_bce', 'gaussian')]
    assert ac.seeds(main) == list(range(1, 21))
    assert main['dgp']['p'] == 30
    # dimension sweep: same grid and settings as main, only p differs (own cohorts)
    for P in (50, 100):
        dim = ac.load_experiment(PAPER / f'dimension_p{P}.yaml')
        assert dim['dgp'] == {**main['dgp'], 'p': P}
        assert dim['grid'] == main['grid'] and dim['methods'] == main['methods']
        assert {k.data_hash for k in ac.expand_grid(dim)[0]}.isdisjoint(
            {k.data_hash for k in keys})
    # reference-free methods are fitted once per cohort, not per reference
    free = [k for k in keys if k.method == 'sasaki_rbf']
    assert len(free) == 2 and all(k.reference is None for k in free)
    assert 'reference' in free[0].meta and free[0].meta['reference'] is None
    # sub-experiments with main's DGP reuse main's fits (identical hashes)
    main_hashes = {(k.n, k.method, k.reference): k.fit_hash for k in keys}
    for sub in ('sasaki_vs_original', 'residualization'):
        cfg = ac.load_experiment(PAPER / f'{sub}.yaml')
        assert cfg['experiment'] == sub
        for k in ac.expand_grid(cfg)[0]:
            if (k.n, k.method, k.reference) in main_hashes:
                assert main_hashes[(k.n, k.method, k.reference)] == k.fit_hash, (sub, k)
    bvo = ac.load_experiment(PAPER / 'baptista_vs_original.yaml')
    assert 'oracle_control' in bvo['grid']['references']
    assert {'baptista', 'original_ism'} <= set(bvo['grid']['methods'])
    # its own DGP (b competes with d): own cohorts, no shared fits with main
    assert bvo['dgp']['gamma'] == 3.0 and bvo['dgp']['p'] == 20
    assert {k.data_hash for k in ac.expand_grid(bvo)[0]}.isdisjoint(
        {k.data_hash for k in keys})
    assert bvo['methods'] == main['methods'] and bvo['evaluation'] == main['evaluation']
    # grid changes never change hashes; setting changes do
    more = copy.deepcopy(main)
    more['grid']['sample_sizes'] = [500, 1000, 2000]
    more['grid']['methods'] = ['baptista']
    k1 = ac.fit_key(main, 1000, 'baptista', 'external')
    assert ac.fit_key(more, 1000, 'baptista', 'external').fit_hash == k1.fit_hash
    assert ac.fit_key(main, 1000, 'baptista', 'gaussian').fit_hash != k1.fit_hash
    assert ac.fit_key(main, 1000, 'yao_cim', None).fit_hash == \
        ac.fit_key(main, 1000, 'yao_cim', 'gaussian').fit_hash
    changed = copy.deepcopy(main)
    changed['methods']['baptista']['w_net']['lr'] = 1e-2
    assert ac.fit_key(changed, 1000, 'baptista', 'external').fit_hash != k1.fit_hash
    assert ac.fit_key(changed, 1000, 'original_ism', 'external').fit_hash == \
        ac.fit_key(main, 1000, 'original_ism', 'external').fit_hash
    with pytest.raises(ValueError, match='not in the config grid'):
        ac.expand_grid(main, methods=['not_a_method'])


def test_hashes_cover_actual_dependencies():
    """n_ext only affects V_ext; V_ext only depends on EXT_DGP_KEYS; ext_hash enters a fit
    hash only for references fitted on V_ext."""
    main = ac.load_experiment(PAPER / 'main.yaml')
    more = copy.deepcopy(main)
    more['dgp']['n_ext'] = 30000
    d1, d2 = ac.resolved_dgp(main, 1000), ac.resolved_dgp(more, 1000)
    assert ac.data_hash(d1) == ac.data_hash(d2) and ac.ext_hash(d1) != ac.ext_hash(d2)
    for m, r in (('yao_cim', None), ('oracle', None), ('baptista', 'gaussian'),
                 ('baptista', 'oracle_marginal')):
        assert ac.fit_key(main, 1000, m, r).fit_hash == ac.fit_key(more, 1000, m, r).fit_hash
        assert 'ext_hash' not in ac.fit_key(main, 1000, m, r).meta
    k = ac.fit_key(main, 1000, 'baptista', 'external')
    assert k.meta['ext_hash'] == ac.ext_hash(d1)
    assert ac.fit_key(more, 1000, 'baptista', 'external').fit_hash != k.fit_hash
    tau = copy.deepcopy(main)
    tau['dgp']['tau'] = 1.0
    dt = ac.resolved_dgp(tau, 1000)
    assert ac.ext_hash(dt) == ac.ext_hash(d1) and ac.data_hash(dt) != ac.data_hash(d1)
    # the labelled cohort really does not depend on n_ext
    from causal_embedding.simulations.ams_dgp import simulate_ams
    a = simulate_ams({'p': 6, 'n': 120, 'n_ext': 50}, 3)
    b = simulate_ams({'p': 6, 'n': 120, 'n_ext': 90}, 3)
    for key in ('X', 'A', 'Y'):
        assert (a[key] == b[key]).all()


def test_registry_is_generic(monkeypatch):
    """A method registered as INSTALL.md describes gets its version and defaults from its
    module; ams_estimators methods have per-method versions."""
    import types
    mod = types.ModuleType('fake_ams_method')
    mod.DEFAULTS = {'alpha': 1.0}
    mod.METHOD_VERSION = 'fake-v3'
    mod.fit_fake = lambda V0, Y0, ctx, cfg, seed: None
    monkeypatch.setitem(sys.modules, 'fake_ams_method', mod)
    monkeypatch.setitem(reg.METHODS, 'fake', reg.MethodSpec('fake_ams_method', 'fit_fake',
                                                            False))
    assert reg.method_version('fake') == 'fake-v3'
    assert reg.resolve('fake', {'alpha': 2.0}) == {'alpha': 2.0}
    assert reg.get_fit('fake') is mod.fit_fake
    assert reg.method_version('baptista') != reg.method_version('direct_gaussian')
    assert reg.method_version('baptista').endswith('baptista-v2')


def test_fast_overrides_keep_lists():
    cfg = ac.load_experiment(PAPER / 'baptista_vs_original.yaml', fast=True)
    plain = ac.load_experiment(PAPER / 'baptista_vs_original.yaml')
    assert cfg['experiment'] == 'baptista_vs_original_fast'
    assert cfg['grid']['methods'] == plain['grid']['methods']
    assert cfg['grid']['references'] == plain['grid']['references']
    assert cfg['dgp']['p'] == 10 and cfg['output_root'] == 'outputs/ams_fast'


# ── integration: runner -> summarizer ───────────────────────────────────────

def _env():
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
               TF_NUM_INTRAOP_THREADS='2', TF_NUM_INTEROP_THREADS='1',
               TF_CPP_MIN_LOG_LEVEL='3', PYTHONHASHSEED='0')
    return env


def _run(script, *args, check=True):
    p = subprocess.run([sys.executable, str(REPO / script), *map(str, args)],
                       capture_output=True, text=True, env=_env(), cwd=str(REPO))
    if check and p.returncode != 0:
        raise AssertionError(f"{script} {args} failed ({p.returncode}):\n{p.stdout}\n{p.stderr}")
    return p


def _summarize(*args):
    """summarize_ams.main in this process (it runs no TensorFlow ops; saves a TF start-up)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'summarize_ams', REPO / 'scripts' / 'summarize' / 'summarize_ams.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main([str(a) for a in args])


def _write_cfg(path, methods, out, tables):
    cfg = {'base': str(REPO / 'configs' / 'ams' / 'fast.yaml'), 'experiment': 'tiny',
           'output_root': str(out), 'tables_root': str(tables),
           'dgp': {'p': 10, 'n_ext': 500},
           'grid': {'sample_sizes': [200], 'seeds': [1, 2], 'methods': methods,
                    'references': ['oracle_marginal', 'gaussian']},
           'methods': {'baptista': {'w_net': {'max_epochs': 5, 'patience': 2}}},
           'summary': {'comparisons': [{'a': 'oracle', 'b': 'baptista'}]},
           'runtime': {'jobs': 1, 'threads': 2}}
    path.write_text(yaml.safe_dump(cfg))
    return path


def _digests(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(root).rglob('*') if p.is_file() and '/runs/' not in str(p)}


def _read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_runner_summarizer_integration(tmp_path, capsys):
    out, tables = tmp_path / 'out', tmp_path / 'tables'
    cfg_path = _write_cfg(tmp_path / 'tiny.yaml', ['oracle', 'baptista', 'yao_cim'], out, tables)
    _run('scripts/run/run_ams.py', '--config', cfg_path)

    # exact grid: oracle and yao_cim once per cohort, baptista per reference, ATT benchmarks
    cfg = ac.load_experiment(cfg_path)
    keys, _ = ac.expand_grid(cfg)
    expected = sorted((k.method, k.reference) for k in keys)
    assert expected == sorted([('_att_benchmarks', None), ('oracle', None), ('yao_cim', None),
                               ('baptista', 'oracle_marginal'), ('baptista', 'gaussian')])
    fit_files = sorted(p.relative_to(out) for p in out.rglob('rep_*.json') if '/fit/' in str(p))
    assert len(fit_files) == len(keys) * 2
    for k in keys:
        for s in (1, 2):
            assert ac.fit_path(out, cfg, k, s).exists()
    assert len(list(out.rglob('n_200/data/*/rep_*.npz'))) == 2
    manifests = list(out.rglob('runs/*.json'))
    assert len(manifests) == 1

    assert _summarize('--config', cfg_path) == 0
    rows = _read_csv(tables / 'tiny.csv')
    got = sorted((r['method'], r['reference']) for r in rows)
    assert ('baptista', 'gaussian') in got and ('oracle', 'none') in got
    assert ('att_oracle_index', 'none') in got and ('att_unadjusted', 'none') in got
    assert all(r['n_reps'] == '2' for r in rows)
    oracle = [r for r in rows if r['method'] == 'oracle'][0]
    assert float(oracle['alpha_cos2_median']) > 0.999 and float(oracle['score_mse_median']) == 0
    assert len(_read_csv(tables / 'tiny_reps.csv')) == 2 * (4 + 5)   # 4 fits + 5 ATT rows
    assert len(_read_csv(tables / 'tiny_paired.csv')) == 2           # 2 references
    assert 'h_norm_err_median' in rows[0] and float(oracle['h_norm_err_median']) < 1e-9
    first = tables.joinpath('tiny.csv').read_text()

    # add a method: only its fits run, existing files stay byte-identical
    before = _digests(out)
    cfg_path2 = _write_cfg(tmp_path / 'tiny.yaml', ['oracle', 'baptista', 'yao_cim', 'dmave'],
                           out, tables)
    p = _run('scripts/run/run_ams.py', '--config', cfg_path2)
    assert '2 to run' in p.stdout, p.stdout
    after = _digests(out)
    assert all(after[f] == d for f, d in before.items()), 'an existing file was rewritten'
    new = sorted(set(after) - set(before))
    assert new and all('/fit/dmave/' in f for f in new), new
    assert _summarize('--config', cfg_path2) == 0
    rows2 = _read_csv(tables / 'tiny.csv')
    assert ('dmave', 'none') in {(r['method'], r['reference']) for r in rows2}
    dm = [r for r in rows2 if r['method'] == 'dmave'][0]
    assert dm['eigengap_median'] == ''          # H = B B': gap not comparable
    old = {(r['method'], r['reference']): r for r in _read_csv_text(first)}
    for r in rows2:      # retained settings summarize identically
        if (r['method'], r['reference']) in old:
            assert r == old[(r['method'], r['reference'])]

    # a missing replicate makes the summarizer fail with an actionable message
    k = [k for k in ac.expand_grid(ac.load_experiment(cfg_path2))[0]
         if k.method == 'baptista' and k.reference == 'gaussian'][0]
    ac.fit_path(out, ac.load_experiment(cfg_path2), k, 2).unlink()
    (tables / 'tiny.csv').unlink()
    capsys.readouterr()
    assert _summarize('--config', cfg_path2) == 2
    err = capsys.readouterr().err
    assert 'missing' in err and 'baptista x gaussian' in err
    assert '--method baptista --reference gaussian --seeds 2' in err
    assert not (tables / 'tiny.csv').exists()
    assert _summarize('--config', cfg_path2, '--allow-partial') == 0
    part = _read_csv(tables / 'partial' / 'tiny.csv')
    assert all(r['partial'] == 'True' for r in part)
    bg = [r for r in part if r['method'] == 'baptista' and r['reference'] == 'gaussian'][0]
    assert bg['n_reps'] == '1'
    # the runner fills exactly the hole
    p = _run('scripts/run/run_ams.py', '--config', cfg_path2)
    assert '1 to run' in p.stdout
    assert _summarize('--config', cfg_path2) == 0

    # validation without the (git-ignored) cohort cache: checksums must agree across fits
    import json
    import shutil
    cfg2 = ac.load_experiment(cfg_path2)
    keys2 = ac.expand_grid(cfg2)[0]
    kd = [k for k in keys2 if k.method == 'dmave'][0]
    for d in list(out.rglob('data')):
        shutil.rmtree(d)
    assert _summarize('--config', cfg_path2) == 0
    meta = json.loads((tables / 'tiny.json').read_text())
    assert meta['validation_checks']['cohort_vs_cache'] == 0
    assert meta['validation_checks']['cohort_by_agreement'] > 0
    fp = ac.fit_path(out, cfg2, kd, 1)
    rec = json.loads(fp.read_text())
    good = fp.read_text()
    rec['cohort_checksum'] = '0' * 64
    fp.write_text(json.dumps(rec))
    capsys.readouterr()
    assert _summarize('--config', cfg_path2) == 2
    assert 'disagree on the cohort checksum' in capsys.readouterr().err
    fp.write_text(good)
    # a missing setting metadata.json is a problem
    mp = ac.fit_dir(out, cfg2, kd) / 'metadata.json'
    mtext = mp.read_text()
    mp.unlink()
    capsys.readouterr()
    assert _summarize('--config', cfg_path2) == 2
    assert 'metadata.json is missing' in capsys.readouterr().err
    mp.write_text(mtext)
    # no comparisons -> a stale paired table from an earlier run is removed
    nocomp = yaml.safe_load(cfg_path2.read_text())
    nocomp['summary'] = {'comparisons': []}
    cfg_path2.write_text(yaml.safe_dump(nocomp))
    assert (tables / 'tiny_paired.csv').exists()
    assert _summarize('--config', cfg_path2) == 0
    assert not (tables / 'tiny_paired.csv').exists()
    assert 'tiny_paired.csv' not in json.loads((tables / 'tiny.json').read_text())['files_written']


def _read_csv_text(text):
    import io
    return list(csv.DictReader(io.StringIO(text)))
