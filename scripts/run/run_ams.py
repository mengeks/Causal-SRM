"""Run the AMS journal experiments (cohort cache + per-fit cache).

    python scripts/run/run_ams.py --config configs/ams/paper/main.yaml --jobs 8
    python scripts/run/run_ams.py --config configs/ams/paper/main.yaml --method dmave
    python scripts/run/run_ams.py --config configs/ams/paper/main.yaml --sample-size 2000 \
        --reference external --seeds 1-5 --p 30 50
    python scripts/run/run_ams.py --suite configs/ams/paper/suite.yaml --jobs 8
    python scripts/run/run_ams.py --config a.yaml b.yaml --config c.yaml --fast

Several configs (--config, repeatable, and/or --suite <yaml> with 'configs: [paths]') are
expanded separately (utils/ams_config.expand_configs) and their fits are pooled: each
(fit_hash, seed) runs once, whatever the number of configs and labels mapping to it.
All configs must share one output root. --fast applies configs/ams/fast.yaml to each.

Filters (--sample-size, --method (labels, incl. variants), --reference, --p, --seeds)
select jobs *within* the configs; a filter value must occur in at least one config.
'--reference none' selects the reference-free methods (included by default). Without
filters the whole grid is run, skipping every fit whose file already exists with the
same fit hash and cohort checksum (resume).

Flow: the parent process resolves the configs, enumerates the fits, generates every
missing cohort once (ams_dgp.simulate_ams, written atomically with a content checksum)
and writes each setting's metadata.json. Jobs are grouped by (data_hash, seed, resolved
reference content) (+ ext_hash for references fitted on V_ext): one worker loads the
cohort (DGP from the key's metadata, so sweep points and mixed configs work), builds the
reference once and runs every pending method of the group, writing one JSON per fit
atomically (resolved settings, hashes, cohort checksum, metrics, git revision,
environment, runtime; never the label). Each execution writes one run manifest (configs,
resolved configs, selected jobs with their labels, status) to <output_root>/<dgp>/runs/.
"""

import argparse
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))       # run from a checkout without installing


# ---------------------------------------------------------------------------
# Cohorts
# ---------------------------------------------------------------------------

LABELLED = ('X', 'A', 'Y', 'Y0', 'Y1', 'e', 'att')


def prepare_cohort(root, dgp, seed):
    """Generate the cohort and V_ext of one replicate unless valid caches exist.

    The labelled cohort is keyed by data_hash (no n_ext) and V_ext by ext_hash (only the
    parameters it depends on), so either may already exist without the other; a missing
    piece is simulated and an existing one is checked against the same simulation.
    Returns (cohort record, V_ext record).
    """
    import json
    import numpy as np
    from causal_embedding.simulations.ams_dgp import simulate_ams
    from causal_embedding.utils import ams_config as ac
    npz, js = ac.cohort_paths(root, dgp, seed)
    enpz, ejs = ac.ext_paths(root, dgp, seed)
    have_c = npz.exists() and js.exists()
    have_e = enpz.exists() and ejs.exists()
    if have_c and have_e:
        return json.loads(js.read_text()), json.loads(ejs.read_text())
    data = simulate_ams(dgp, seed)
    arrays = {k: np.asarray(data[k], dtype=np.float64) for k in LABELLED}
    ext = {'V_ext': np.asarray(data['V_ext'], dtype=np.float64)}
    ext_rec = {'ext_hash': ac.ext_hash(dgp), 'seed': seed, 'checksum': ac.array_checksum(ext),
               'shape': list(ext['V_ext'].shape)}
    if have_e:
        old = json.loads(ejs.read_text())
        if old['checksum'] != ext_rec['checksum']:
            raise RuntimeError(f"{ejs}: cached V_ext differs from a fresh simulation "
                               f"(DGP code changed without a version bump?)")
    else:
        ac.ensure_metadata(enpz.parent, {'ext_hash': ext_rec['ext_hash'], 'rng': ac.RNG_COHORT,
                                         'dgp': ac.ext_dgp(dgp)})
        ac.save_npz_atomic(enpz, ext)
        ac.write_json_atomic(ejs, ext_rec)
    rec = {'data_hash': ac.data_hash(dgp), 'seed': seed, 'checksum': ac.array_checksum(arrays),
           'n_treated': int(arrays['A'].sum()), 'n_control': int((arrays['A'] == 0).sum()),
           'intercept': float(data['intercept'])}
    if have_c:
        old = json.loads(js.read_text())
        if old['checksum'] != rec['checksum']:
            raise RuntimeError(f"{js}: cached cohort differs from a fresh simulation "
                               f"(DGP code changed without a version bump?)")
        return old, ext_rec
    ac.ensure_metadata(npz.parent, {'data_hash': rec['data_hash'],
                                    'dgp': {k: v for k, v in dgp.items() if k != 'n_ext'},
                                    'cohort_version': ac.COHORT_VERSION,
                                    'rng': ac.RNG_COHORT, 'arrays': list(LABELLED)})
    ac.save_npz_atomic(npz, arrays)
    ac.write_json_atomic(js, rec)
    return rec, ext_rec


def load_cohort(root, dgp, seed, with_ext):
    """(data, cohort record, V_ext record or None): checksum-verified cohort in
    simulate_ams format (V_ext only if requested)."""
    import json
    import numpy as np
    from causal_embedding.simulations.ams_dgp import make_ams_directions, make_oracle
    from causal_embedding.utils import ams_config as ac
    npz, js = ac.cohort_paths(root, dgp, seed)
    rec = json.loads(js.read_text())
    with np.load(npz) as f:
        arrays = {k: f[k] for k in LABELLED}
    if ac.array_checksum(arrays) != rec['checksum']:
        raise RuntimeError(f"{npz}: checksum mismatch; delete the file to regenerate it")
    data = dict(arrays)
    data['att'] = float(arrays['att'])
    Q, alpha, beta = make_ams_directions(dgp)
    data.update(Q=Q, alpha=alpha, beta=beta, oracle=make_oracle(dgp))
    erec = None
    if with_ext:
        enpz, ejs = ac.ext_paths(root, dgp, seed)
        erec = json.loads(ejs.read_text())
        with np.load(enpz) as f:
            ext = {'V_ext': f['V_ext']}
        if ac.array_checksum(ext) != erec['checksum']:
            raise RuntimeError(f"{enpz}: checksum mismatch; delete it to regenerate it")
        data['V_ext'] = ext['V_ext']
    return data, rec, erec


# ---------------------------------------------------------------------------
# Evaluation of one fit
# ---------------------------------------------------------------------------

def _att_cfg(cfg, full=False):
    a = dict(cfg['evaluation']['att'])
    if not full:
        a['full_learners'] = []
    return a


def _eigengap(method, settings, info, eigs, k):
    """(lambda_k - lambda_{k+1}) / |lambda_1|, or None where it is not comparable.

    dmave returns H = B B' (eigenvalues 1, .., 1, 0, ..): its gap is 1 by construction.
    yao_cim with drop_isotropic has eigenvalues shifted by -isotropic_offset (an arbitrary
    constant for the normalisation): the offset is added back for h_output='directions'
    (H = Q diag(lambda) Q', eigenvectors unchanged); for 'cim_x' the gap is None.
    """
    lam1 = float(eigs[0])
    if method == 'dmave':
        return None
    if method == 'yao_cim' and info.get('isotropic_dropped'):
        if (settings or {}).get('h_output', 'directions') != 'directions':
            return None
        lam1 += float(info['isotropic_offset'])
    return float((eigs[k - 1] - eigs[k]) / (abs(lam1) + 1e-300))


def _h_metrics(H, data, H0, k, n_store, eigengap):
    """alpha/beta cos2, top eigenvalues, eigen-gap and normalised error of a matrix H."""
    import numpy as np
    from causal_embedding.utils.metrics import subspace_cos2, top_eigvecs
    H = np.asarray(H, dtype=np.float64)
    if not np.all(np.isfinite(H)):
        raise FloatingPointError("H has non-finite entries")
    H = 0.5 * (H + H.T)
    B, eigs = top_eigvecs(H, n_store)
    trH = float(np.trace(H))
    m = dict(alpha_cos2=subspace_cos2(B[:, :k], data['alpha']),
             beta_cos2=subspace_cos2(B[:, :1], data['beta']),
             beta_cos2_top2=subspace_cos2(B[:, :2], data['beta']) if B.shape[1] >= 2 else None,
             eigvals_top=[float(v) for v in eigs[:10]],
             eigengap=eigengap(eigs),
             h_norm_err=(float(np.linalg.norm(H / trH - H0 / np.trace(H0)))
                         if trH > 0 else None))
    return m, B


def _att_learned(data, B, cfg, seed):
    from causal_embedding.models.att import att_metrics
    row = att_metrics(data['X'], data['A'], data['Y'], data['att'], data['e'],
                      {'learned': B[:, 0]}, _att_cfg(cfg), seed)
    return {key: v for key, v in row.items() if 'learned' in key}, row['att_true']


def evaluate_fit(out, data, ctrl, cfg, seed, method=None, settings=None, k=None):
    """Metrics of one fit: alpha/beta cos2, eigen-gap, score MSE, normalised matrix error,
    H_matrix readout, ATT.

    h_norm_err = ||H/tr(H) - H0/tr(H0)||_F with H0 = Pn[d d'] from the true d on the same
    control sample (responds to a contamination of H by b = s - r even when the top
    eigenvector does not); beta_cos2_top2 = cos2 between beta and the top-2 eigenvectors.
    If info holds 'H_matrix' (original_ism: Pn[W W'] - Pn[b b']) the same metric set,
    with the ATT metrics on its top eigenvector, is reported under 'matrix_' keys
    (matrix_alpha_cos2, matrix_beta_cos2, matrix_beta_cos2_top2, matrix_h_norm_err,
    matrix_eigengap, matrix_eigvals_top, matrix_att_learned_*); h_matrix_alpha_cos2 is
    kept as an alias of matrix_alpha_cos2 (None without H_matrix). ``cfg`` needs the
    'evaluation' section; ``k`` (target dim) defaults to ams_config.target_k(cfg).
    """
    import numpy as np
    from causal_embedding.utils.metrics import score_mse
    from causal_embedding.utils.ams_config import target_k
    k = int(target_k(cfg) if k is None else k)
    n_store = max(k, int(cfg['evaluation'].get('n_store_eigvecs', 2)))
    info = dict(out.get('info') or {})
    V0, Y0 = data['X'][ctrl], data['Y'][ctrl]
    d_true = np.asarray(data['oracle']['d'](V0, Y0), dtype=np.float64)
    H0 = d_true.T @ d_true / len(d_true)
    m, B = _h_metrics(out['H'], data, H0, k, n_store,
                      lambda eigs: _eigengap(method, settings, info, eigs, k))
    m.update(score_mse=None, h_matrix_alpha_cos2=None)
    if out.get('d') is not None:
        m['score_mse'] = score_mse(np.asarray(out['d'], dtype=np.float64), d_true)
    Hm = info.pop('H_matrix', None)
    Bm = None
    if Hm is not None:
        mm, Bm = _h_metrics(Hm, data, H0, k, n_store,
                            lambda eigs: _eigengap(None, None, {}, eigs, k))
        m.update({f'matrix_{key}': v for key, v in mm.items()})
        m['h_matrix_alpha_cos2'] = m['matrix_alpha_cos2']
    if k == 1:   # att_metrics adjusts for a one-dimensional index alpha_hat'V
        learned, m['att_true'] = _att_learned(data, B, cfg, seed)
        m.update(learned)
        if Bm is not None:
            m.update({f'matrix_{key}': v for key, v in _att_learned(data, Bm, cfg, seed)[0]
                      .items()})
    return m, info, B


def _clean_info(info):
    """JSON-safe info: numpy scalars to Python, small arrays to lists, large arrays dropped."""
    import numpy as np
    out = {}
    for key, v in info.items():
        if isinstance(v, np.ndarray):
            if v.size > 1000:
                continue
            v = v.tolist()
        elif isinstance(v, np.generic):
            v = v.item()
        out[key] = v
    return out


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _worker_init(n_threads):
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    import warnings
    warnings.filterwarnings('ignore')
    from causal_embedding.utils.provenance import configure_tensorflow, limit_threads
    limit_threads(n_threads)
    os.environ['TF_NUM_INTRAOP_THREADS'] = str(n_threads)
    os.environ['TF_NUM_INTEROP_THREADS'] = '1'
    configure_tensorflow(n_threads, deterministic=True)


def run_group(job):
    """One (cohort, seed, reference) group: load cohort, build reference once, run methods.

    job: dict(root, dgp, seed, ref (resolved reference settings or None), items, threads);
    each item: dict(id, label, method, meta, path, reference (label), evaluation).
    Returns a list of (id, ok, message, runtime_sec).
    """
    root, dgp, seed, ref_cfg, items, threads = (
        Path(job['root']), job['dgp'], job['seed'], job['ref'], job['items'], job['threads'])
    from causal_embedding.models import ams_registry as reg
    from causal_embedding.utils import ams_config as ac
    from causal_embedding.utils.provenance import environment, git_revision, set_seed, utc_now
    results = []
    try:
        need_ext = ref_cfg is not None and reg.needs_external_sample(ref_cfg)
        data, crec, erec = load_cohort(root, dgp, seed, need_ext)
        ctrl = data['A'] == 0
        V0, Y0 = data['X'][ctrl], data['Y'][ctrl]
        ref, ref_info, ref_sec = None, None, 0.0
        if ref_cfg is not None:
            from causal_embedding.models.reference import build_reference
            t0 = time.time()
            ref = build_reference(reg.resolve_reference(ref_cfg), data, seed)
            ref_sec = time.time() - t0
            r0 = ref.score(V0)
            ref_info = dict(_clean_info(ref.info), name=ref.name, build_sec=round(ref_sec, 2),
                            r_mse_vs_r_pV=float(
                                ((r0 - data['oracle']['r_pV'](V0))**2).sum()
                                / ((data['oracle']['r_pV'](V0))**2).sum()))
        ctx = dict(ref=ref, V_all=data['X'], A_all=data['A'], Y_all=data['Y'],
                   k=int(dgp['k']), oracle=data['oracle'],
                   truth={'alpha': data['alpha'], 'beta': data['beta']})
        git, env = git_revision(REPO), environment()
    except Exception:
        msg = traceback.format_exc()
        return [(it['id'], False, msg, 0.0) for it in items]

    for it in items:
        key_meta, path, method = it['meta'], Path(it['path']), it['method']
        ecfg = {'evaluation': it['evaluation']}
        try:
            started, t0 = utc_now(), time.time()
            set_seed(seed)
            if method == ac.ATT_BENCH_DIR:
                from causal_embedding.models.att import att_metrics
                metrics = att_metrics(data['X'], data['A'], data['Y'], data['att'], data['e'],
                                      {'oracle_index': data['alpha'],
                                       'balancing_index': data['beta']},
                                      _att_cfg(ecfg, full=True), seed)
                fit_sec = time.time() - t0
                info, dirs = {}, None
            else:
                out = reg.get_fit(method)(V0, Y0, ctx, key_meta['settings'], seed)
                fit_sec = time.time() - t0
                metrics, info, B = evaluate_fit(out, data, ctrl, ecfg, seed, method,
                                                key_meta['settings'], k=key_meta['k'])
                info = _clean_info(info)
                dirs = B.T.tolist()
            has_ref = bool(key_meta.get('reference'))
            rec = dict(fit_hash=key_meta['fit_hash'], method=method, n=int(dgp['n']),
                       seed=seed,
                       reference=it['reference'] if has_ref else None,
                       reference_name=key_meta.get('reference_name'),
                       reference_info=ref_info if has_ref else None,
                       version=key_meta.get('version'), data_hash=crec['data_hash'],
                       cohort_checksum=crec['checksum'],
                       ext_hash=erec['ext_hash'] if erec else None,
                       ext_checksum=erec['checksum'] if erec else None,
                       n_control=int(ctrl.sum()), n_treated=int((~ctrl).sum()),
                       metrics=metrics, info=info, eigvecs_top=dirs,
                       runtime_sec=round(fit_sec, 3),
                       total_sec=round(time.time() - t0, 3),
                       started=started, finished=utc_now(), threads=threads,
                       git=git, environment=env)
            ac.write_json_atomic(path, rec)
            a = metrics.get('alpha_cos2')
            msg = f"alpha_cos2={a:.3f}" if a is not None else (
                f"att_oracle_AIPW_err={metrics['att_oracle_index_AIPW_err']:+.3f}")
            results.append((it['id'], True, msg, fit_sec))
        except Exception:
            results.append((it['id'], False, traceback.format_exc(), time.time() - t0))
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_seeds(tokens):
    out = []
    for t in tokens or []:
        for part in str(t).split(','):
            if '-' in part:
                a, b = part.split('-')
                out.extend(range(int(a), int(b) + 1))
            elif part:
                out.append(int(part))
    return out or None


def _job_label(key, seed):
    pt = ''.join(f" {k}={v}" for k, v in key.point.items())
    ref = f" x {key.reference}" if key.reference else ''
    return f"n={key.n}{pt} {key.label}{ref} seed={seed}"


def load_configs(config_paths, suite_paths, fast=False):
    """[(path, cfg), ...] of the --config files and suites (a path listed twice is loaded
    once); defaults to configs/ams/default.yaml."""
    from causal_embedding.utils import ams_config as ac
    out, seen = [], set()
    if not config_paths and not suite_paths:
        config_paths = ['configs/ams/default.yaml']
    for path in config_paths or []:
        rp = ac._resolve_path(path).resolve()
        if rp not in seen:
            seen.add(rp)
            out.append((rp, ac.load_experiment(path, fast=fast)))
    for suite in suite_paths or []:
        for rp, cfg in ac.load_suite(suite, fast=fast):
            if rp not in seen:
                seen.add(rp)
                out.append((rp, cfg))
    names = [c['experiment'] for _, c in out]
    dup = sorted({x for x in names if names.count(x) > 1})
    if dup:
        raise ValueError(f"experiment names must be unique across configs: {dup}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--config', nargs='+', action='extend',
                    help='experiment config(s); repeatable (default configs/ams/default.yaml)')
    ap.add_argument('--suite', nargs='+', action='extend',
                    help="suite YAML(s) listing configs ('configs: [paths]')")
    ap.add_argument('--sample-size', type=int, nargs='+', help='subset of grid.sample_sizes')
    ap.add_argument('--method', nargs='+',
                    help='subset of the method labels (grid.methods + variant labels)')
    ap.add_argument('--reference', nargs='+',
                    help="subset of grid.references; 'none' = reference-free methods")
    ap.add_argument('--p', type=int, nargs='+', help='subset of the covariate dimensions')
    ap.add_argument('--seeds', nargs='+', help='replicate ids, e.g. 1 2 3 or 1-20')
    ap.add_argument('--jobs', type=int,
                    help='parallel worker processes (default runtime.jobs of the first config)')
    ap.add_argument('--threads', type=int,
                    help='threads per worker (default runtime.threads of the first config)')
    ap.add_argument('--fast', action='store_true',
                    help='merge configs/ams/fast.yaml overrides into every config')
    ap.add_argument('--output-root', help='override output_root (e.g. a temporary folder)')
    ap.add_argument('--force', action='store_true', help='recompute selected fits')
    ap.add_argument('--list', action='store_true', help='list the selected jobs and exit')
    args = ap.parse_args(argv)

    from causal_embedding.utils import ams_config as ac
    try:
        loaded = load_configs(args.config, args.suite, fast=args.fast)
    except ValueError as e:
        sys.exit(str(e))
    cfgs = [c for _, c in loaded]
    rt = cfgs[0].get('runtime', {})
    threads = int(args.threads or rt.get('threads', 4))
    n_jobs = int(args.jobs or rt.get('jobs', 1))
    from causal_embedding.utils.provenance import limit_threads
    limit_threads(threads)          # before numpy; inherited by spawned workers
    os.environ['TF_NUM_INTRAOP_THREADS'] = str(threads)
    os.environ['TF_NUM_INTEROP_THREADS'] = '1'
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

    import json
    from causal_embedding.models import ams_registry as reg
    from causal_embedding.utils.config import config_hash
    roots = {str(ac.output_root(c, args.output_root)) for c in cfgs}
    if len(roots) != 1:
        sys.exit(f"the configs have different output roots {sorted(roots)}; run them "
                 f"separately or pass --output-root")
    root = Path(roots.pop())
    all_seeds = sorted({s for c in cfgs for s in ac.seeds(c)})
    sel_seeds = parse_seeds(args.seeds)
    bad = sorted(set(sel_seeds or []) - set(all_seeds))
    if bad:
        sys.exit(f"--seeds {bad} not in the configs' replicate ids {all_seeds}")
    try:
        expanded = ac.expand_configs(cfgs, args.sample_size, args.method, args.reference,
                                     p=args.p)
    except ValueError as e:
        sys.exit(str(e))
    skipped = []
    for cfg, _keys, sk in expanded:
        for s in sk:
            n, m, r, why = s
            pt = ''.join(f" {k}={v}" for k, v in s.point.items())
            print(f"skip {cfg['experiment']}: n={n}{pt} {m} x {r}: {why}")
            skipped.append([cfg['experiment'], n, s.point, m, r, why])

    # union of (fit_hash, seed) over the configs, each with its own seeds
    by_id, selected, keys_by_hash, eval_by_hash = {}, [], {}, {}
    for cfg, keys, _ in expanded:
        cseeds = [s for s in ac.seeds(cfg) if sel_seeds is None or s in sel_seeds]
        for key in keys:
            prev = keys_by_hash.get(key.fit_hash)
            if prev is None:
                keys_by_hash[key.fit_hash] = key
                eval_by_hash[key.fit_hash] = cfg['evaluation']
            elif ac.dumps(prev.meta) != ac.dumps(key.meta):
                sys.exit(f"fit_hash {key.fit_hash} ({key.method}) has different metadata in "
                         f"experiment {cfg['experiment']!r} than in an earlier config")
            for seed in cseeds:
                jid = f"{key.fit_hash}/{seed}"
                if jid in by_id:
                    s = by_id[jid]
                    if [cfg['experiment'], key.label] not in s['labels']:
                        s['labels'].append([cfg['experiment'], key.label])
                    continue
                path = ac.fit_dir(root, None, key) / f'rep_{seed}.json'
                status = 'pending'
                if path.exists() and not args.force:
                    rec = json.loads(path.read_text())
                    if rec.get('fit_hash') != key.fit_hash or rec.get('seed') != seed:
                        sys.exit(f"{path} has fit_hash/seed {rec.get('fit_hash')}/"
                                 f"{rec.get('seed')}, expected {key.fit_hash}/{seed}; move "
                                 f"it away or use --force")
                    status = 'cached'
                s = dict(id=jid, label=_job_label(key, seed), n=key.n, point=key.point,
                         method=key.method, reference=key.reference, seed=seed,
                         fit_hash=key.fit_hash, data_hash=key.data_hash, path=str(path),
                         status=status, labels=[[cfg['experiment'], key.label]])
                by_id[jid] = s
                selected.append(s)

    groups = {}
    for s in selected:
        if s['status'] != 'pending':
            continue
        key = keys_by_hash[s['fit_hash']]
        ref = key.meta.get('reference')
        need_ext = ref is not None and reg.needs_external_sample(ref)
        gk = (key.data_hash, ac.ext_hash(key.meta['dgp']) if need_ext else '', s['seed'],
              config_hash(ref) if ref is not None else '')
        g = groups.setdefault(gk, dict(dgp=key.meta['dgp'], ref=ref, items=[]))
        g['items'].append(dict(id=s['id'], label=s['label'], method=key.method,
                               meta=key.meta, path=s['path'], reference=key.reference,
                               evaluation=eval_by_hash[key.fit_hash]))

    n_cached = sum(s['status'] == 'cached' for s in selected)
    pending = sum(len(g['items']) for g in groups.values())
    names = [c['experiment'] for c in cfgs]
    if len(names) == 1:
        run_name = names[0]
    elif args.suite and not args.config and len(args.suite) == 1:
        run_name = Path(args.suite[0]).stem + ('_fast' if args.fast else '')
    else:
        run_name = f"multi{len(names)}" + ('_fast' if args.fast else '')
    print(f"experiment{'s' if len(names) > 1 else ''} {', '.join(names)}: "
          f"{len(selected)} fits selected, {n_cached} cached, "
          f"{pending} to run in {len(groups)} groups ({n_jobs} workers x {threads} threads)",
          flush=True)
    if args.list:
        for s in selected:
            extra = '' if len(s['labels']) == 1 else \
                '  (also ' + '; '.join(f"{e}:{lab}" for e, lab in s['labels'][1:]) + ')'
            print(f"  [{s['status']}] {s['label']}  {s['fit_hash']}{extra}")
        return 0

    from causal_embedding.utils.provenance import environment, git_revision, utc_now
    t_start, started = time.time(), utc_now()
    # Parent: cohorts and metadata first (no races between workers).
    cohort_checks = {}
    for (dh, _, seed, _), g in groups.items():
        ck = (dh, ac.ext_hash(g['dgp']), seed)
        if ck not in cohort_checks:
            cohort_checks[ck] = prepare_cohort(root, g['dgp'], seed)[0]
    pending_hashes = {s['fit_hash'] for s in selected if s['status'] == 'pending'}
    for h in pending_hashes:
        key = keys_by_hash[h]
        ac.ensure_metadata(ac.fit_dir(root, None, key), key.meta)
    for s in selected:      # cached fits must point to the current cohort
        if s['status'] != 'cached':
            continue
        _, js = ac.cohort_paths(root, keys_by_hash[s['fit_hash']].meta['dgp'], s['seed'])
        if js.exists():
            crec = json.loads(js.read_text())
            frec = json.loads(Path(s['path']).read_text())
            if frec['cohort_checksum'] != crec['checksum']:
                sys.exit(f"{s['path']} was fitted on a cohort with checksum "
                         f"{frec['cohort_checksum'][:12]}, cache has {crec['checksum'][:12]}")
    if groups:
        print(f"cohorts ready ({len(cohort_checks)})  t={time.time() - t_start:.0f}s", flush=True)

    jobs = [dict(root=str(root), dgp=g['dgp'], seed=gk[2], ref=g['ref'], items=g['items'],
                 threads=threads)
            for gk, g in sorted(groups.items(),
                                key=lambda kv: (kv[1]['dgp']['n'], kv[1]['dgp']['p'],
                                                kv[0][2], kv[0][0], kv[0][3]))]
    failures, done = [], 0
    if jobs:
        if n_jobs <= 1:
            _worker_init(threads)
            it = map(run_group, jobs)
            pool = None
        else:
            pool = mp.get_context('spawn').Pool(n_jobs, initializer=_worker_init,
                                                initargs=(threads,))
            it = pool.imap_unordered(run_group, jobs)
        try:
            for res in it:
                for jid, ok, msg, sec in res:
                    done += 1
                    s = by_id[jid]
                    s['status'] = 'done' if ok else 'failed'
                    s['runtime_sec'] = round(sec, 2)
                    print(f"[{done}/{pending}] {'ok ' if ok else 'ERR'} {s['label']}  "
                          f"{msg if ok else msg.strip().splitlines()[-1]}  ({sec:.1f}s)  "
                          f"t={time.time() - t_start:.0f}s", flush=True)
                    if not ok:
                        failures.append((s['label'], msg))
        finally:
            if pool is not None:
                pool.close()
                pool.join()

    if groups:
        dgp_name = next(iter(groups.values()))['dgp']['name']
        stamp = started.replace(':', '').replace('-', '').replace('+0000', 'Z')
        manifest = dict(experiment=run_name, experiments=names,
                        config_files=[str(p) for p, _ in loaded],
                        suites=[str(x) for x in (args.suite or [])],
                        argv=sys.argv[1:] if argv is None else list(argv),
                        resolved_configs={c['experiment']: c for c in cfgs},
                        started=started, finished=utc_now(),
                        wall_sec=round(time.time() - t_start, 1), jobs=n_jobs, threads=threads,
                        git=git_revision(REPO), environment=environment(),
                        skipped_incompatible=skipped, selected=selected)
        mpath = root / dgp_name / 'runs' / f"{stamp}_{run_name}_{os.getpid()}.json"
        ac.write_json_atomic(mpath, manifest)
        print(f"manifest {mpath}")
    for label, msg in failures:
        print(f"\nFAILED {label}\n{msg}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
