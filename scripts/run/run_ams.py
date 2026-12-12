"""Run the AMS journal experiments (cohort cache + per-fit cache).

    python scripts/run/run_ams.py --config configs/ams/paper/main.yaml --jobs 8
    python scripts/run/run_ams.py --config configs/ams/paper/main.yaml --method dmave
    python scripts/run/run_ams.py --config configs/ams/paper/main.yaml --sample-size 2000 \
        --reference external --seeds 1-5
    python scripts/run/run_ams.py --config configs/ams/fast.yaml          # fast path
    python scripts/run/run_ams.py --config configs/ams/paper/main.yaml --fast

Filters (--sample-size, --method, --reference, --seeds) select jobs *within* the config;
'--reference none' selects the reference-free methods (included by default). Without
filters the whole grid is run, skipping every fit whose file already exists with the
same fit hash and cohort checksum (resume).

Flow: the parent process resolves the config (utils/ams_config.py), enumerates the fits,
generates every missing cohort once (ams_dgp.simulate_ams, written atomically with a
content checksum) and writes each setting's metadata.json. Jobs are grouped by
(n, replicate, reference): one worker loads the cohort, builds the reference once and runs
every pending method of the group, writing one JSON per fit atomically (resolved
settings, hashes, cohort checksum, metrics, git revision, environment, runtime). Each
execution also writes a run manifest (resolved config + selected jobs + status) to
<output_root>/<dgp>/runs/.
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


def evaluate_fit(out, data, ctrl, cfg, seed, method=None, settings=None):
    """Metrics of one fit: alpha/beta cos2, eigen-gap, score MSE, normalised matrix error,
    H_matrix readout, ATT.

    h_norm_err = ||H/tr(H) - H0/tr(H0)||_F with H0 = Pn[d d'] from the true d on the same
    control sample (responds to a contamination of H by b = s - r even when the top
    eigenvector does not); beta_cos2_top2 = cos2 between beta and the top-2 eigenvectors.
    """
    import numpy as np
    from causal_embedding.models.att import att_metrics
    from causal_embedding.utils.metrics import score_mse, subspace_cos2, top_eigvecs
    from causal_embedding.utils.ams_config import target_k
    k = target_k(cfg)
    n_store = max(k, int(cfg['evaluation'].get('n_store_eigvecs', 2)))
    H = np.asarray(out['H'], dtype=np.float64)
    if not np.all(np.isfinite(H)):
        raise FloatingPointError("H has non-finite entries")
    H = 0.5 * (H + H.T)
    B, eigs = top_eigvecs(H, n_store)
    alpha = data['alpha']
    info = dict(out.get('info') or {})
    V0, Y0 = data['X'][ctrl], data['Y'][ctrl]
    d_true = np.asarray(data['oracle']['d'](V0, Y0), dtype=np.float64)
    H0 = d_true.T @ d_true / len(d_true)
    trH = float(np.trace(H))
    m = dict(alpha_cos2=subspace_cos2(B[:, :k], alpha),
             beta_cos2=subspace_cos2(B[:, :1], data['beta']),
             beta_cos2_top2=subspace_cos2(B[:, :2], data['beta']) if B.shape[1] >= 2 else None,
             eigvals_top=[float(v) for v in eigs[:10]],
             eigengap=_eigengap(method, settings, info, eigs, k),
             h_norm_err=(float(np.linalg.norm(H / trH - H0 / np.trace(H0)))
                         if trH > 0 else None),
             score_mse=None, h_matrix_alpha_cos2=None)
    if out.get('d') is not None:
        m['score_mse'] = score_mse(np.asarray(out['d'], dtype=np.float64), d_true)
    Hm = info.pop('H_matrix', None)
    if Hm is not None:
        m['h_matrix_alpha_cos2'] = subspace_cos2(top_eigvecs(np.asarray(Hm), k)[0], alpha)
    if k == 1:   # att_metrics adjusts for a one-dimensional index alpha_hat'V
        row = att_metrics(data['X'], data['A'], data['Y'], data['att'], data['e'],
                          {'learned': B[:, 0]}, _att_cfg(cfg), seed)
        m.update({key: v for key, v in row.items() if 'learned' in key})
        m['att_true'] = row['att_true']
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
    """One (n, seed, reference) group: load cohort, build reference once, run methods.

    Returns a list of (label, ok, message, runtime_sec).
    """
    cfg, root, n, seed, ref_label, items, threads = (
        job['cfg'], Path(job['root']), job['n'], job['seed'], job['reference'],
        job['items'], job['threads'])
    from causal_embedding.models import ams_registry as reg
    from causal_embedding.utils import ams_config as ac
    from causal_embedding.utils.provenance import environment, git_revision, set_seed, utc_now
    results = []
    try:
        dgp = ac.resolved_dgp(cfg, n)
        ref_cfg = cfg['references'][ref_label] if ref_label else None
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
                   k=ac.target_k(cfg), oracle=data['oracle'])
        git, env = git_revision(REPO), environment()
    except Exception:
        msg = traceback.format_exc()
        return [(it['label'], False, msg, 0.0) for it in items]

    for it in items:
        key_meta, path, method = it['meta'], Path(it['path']), it['method']
        try:
            started, t0 = utc_now(), time.time()
            set_seed(seed)
            if method == ac.ATT_BENCH_DIR:
                from causal_embedding.models.att import att_metrics
                metrics = att_metrics(data['X'], data['A'], data['Y'], data['att'], data['e'],
                                      {'oracle_index': data['alpha'],
                                       'balancing_index': data['beta']},
                                      _att_cfg(cfg, full=True), seed)
                fit_sec = time.time() - t0
                info, dirs = {}, None
            else:
                out = reg.get_fit(method)(V0, Y0, ctx, key_meta['settings'], seed)
                fit_sec = time.time() - t0
                metrics, info, B = evaluate_fit(out, data, ctrl, cfg, seed, method,
                                                key_meta['settings'])
                info = _clean_info(info)
                dirs = B.T.tolist()
            rec = dict(fit_hash=key_meta['fit_hash'], method=method, n=n, seed=seed,
                       reference=ref_label if key_meta.get('reference') else None,
                       reference_name=key_meta.get('reference_name'),
                       reference_info=ref_info if key_meta.get('reference') else None,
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
            results.append((it['label'], True, msg, fit_sec))
        except Exception:
            results.append((it['label'], False, traceback.format_exc(), time.time() - t0))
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--config', default='configs/ams/default.yaml')
    ap.add_argument('--sample-size', type=int, nargs='+', help='subset of grid.sample_sizes')
    ap.add_argument('--method', nargs='+', help='subset of grid.methods')
    ap.add_argument('--reference', nargs='+',
                    help="subset of grid.references; 'none' = reference-free methods")
    ap.add_argument('--seeds', nargs='+', help='replicate ids, e.g. 1 2 3 or 1-20')
    ap.add_argument('--jobs', type=int, help='parallel worker processes (default runtime.jobs)')
    ap.add_argument('--threads', type=int, help='threads per worker (default runtime.threads)')
    ap.add_argument('--fast', action='store_true', help='merge configs/ams/fast.yaml overrides')
    ap.add_argument('--output-root', help='override output_root (e.g. a temporary folder)')
    ap.add_argument('--force', action='store_true', help='recompute selected fits')
    ap.add_argument('--list', action='store_true', help='list the selected jobs and exit')
    args = ap.parse_args(argv)

    from causal_embedding.utils import ams_config as ac
    cfg = ac.load_experiment(args.config, fast=args.fast)
    threads = int(args.threads or cfg.get('runtime', {}).get('threads', 4))
    n_jobs = int(args.jobs or cfg.get('runtime', {}).get('jobs', 1))
    from causal_embedding.utils.provenance import limit_threads
    limit_threads(threads)          # before numpy; inherited by spawned workers
    os.environ['TF_NUM_INTRAOP_THREADS'] = str(threads)
    os.environ['TF_NUM_INTEROP_THREADS'] = '1'
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

    import json
    root = ac.output_root(cfg, args.output_root)
    all_seeds = ac.seeds(cfg)
    sel_seeds = parse_seeds(args.seeds) or all_seeds
    bad = sorted(set(sel_seeds) - set(all_seeds))
    if bad:
        sys.exit(f"--seeds {bad} not in the config's replicate ids {all_seeds}")
    keys, skipped = ac.expand_grid(cfg, args.sample_size, args.method, args.reference)
    for n, m, r, why in skipped:
        print(f"skip n={n} {m} x {r}: {why}")

    groups, selected, n_cached = {}, [], 0
    for key in keys:
        fdir = ac.fit_dir(root, cfg, key)
        for seed in sel_seeds:
            path = fdir / f'rep_{seed}.json'
            label = f"n={key.n} {key.method}" + (f" x {key.reference}" if key.reference else '') \
                + f" seed={seed}"
            status = 'pending'
            if path.exists() and not args.force:
                rec = json.loads(path.read_text())
                if rec.get('fit_hash') != key.fit_hash or rec.get('seed') != seed:
                    sys.exit(f"{path} has fit_hash/seed {rec.get('fit_hash')}/{rec.get('seed')}, "
                             f"expected {key.fit_hash}/{seed}; move it away or use --force")
                status = 'cached'
                n_cached += 1
            selected.append(dict(label=label, n=key.n, method=key.method,
                                 reference=key.reference, seed=seed, fit_hash=key.fit_hash,
                                 path=str(path), status=status))
            if status == 'pending':
                g = groups.setdefault((key.n, seed, key.reference), [])
                g.append(dict(label=label, method=key.method, meta=key.meta, path=str(path)))

    pending = sum(len(v) for v in groups.values())
    print(f"experiment {cfg['experiment']}: {len(selected)} fits selected, {n_cached} cached, "
          f"{pending} to run in {len(groups)} groups ({n_jobs} workers x {threads} threads)",
          flush=True)
    if args.list:
        for s in selected:
            print(f"  [{s['status']}] {s['label']}  {s['fit_hash']}")
        return 0

    from causal_embedding.utils.provenance import environment, git_revision, utc_now
    t_start, started = time.time(), utc_now()
    # Parent: cohorts and metadata first (no races between workers).
    cohort_checks = {}
    for (n, seed, _), _items in groups.items():
        dgp = ac.resolved_dgp(cfg, n)
        if (n, seed) not in cohort_checks:
            cohort_checks[(n, seed)] = prepare_cohort(root, dgp, seed)[0]
    for key in keys:
        if any(s['fit_hash'] == key.fit_hash and s['status'] == 'pending' for s in selected):
            ac.ensure_metadata(ac.fit_dir(root, cfg, key), key.meta)
    for s in selected:      # cached fits must point to the current cohort
        if s['status'] != 'cached':
            continue
        dgp = ac.resolved_dgp(cfg, s['n'])
        _, js = ac.cohort_paths(root, dgp, s['seed'])
        if js.exists():
            crec = json.loads(js.read_text())
            frec = json.loads(Path(s['path']).read_text())
            if frec['cohort_checksum'] != crec['checksum']:
                sys.exit(f"{s['path']} was fitted on a cohort with checksum "
                         f"{frec['cohort_checksum'][:12]}, cache has {crec['checksum'][:12]}")
    if groups:
        print(f"cohorts ready ({len(cohort_checks)})  t={time.time() - t_start:.0f}s", flush=True)

    jobs = [dict(cfg=cfg, root=str(root), n=n, seed=seed, reference=ref, items=items,
                 threads=threads)
            for (n, seed, ref), items in sorted(groups.items(),
                                                key=lambda kv: (kv[0][0], kv[0][1],
                                                                kv[0][2] or ''))]
    status = {s['label']: s for s in selected}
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
                for label, ok, msg, sec in res:
                    done += 1
                    status[label]['status'] = 'done' if ok else 'failed'
                    status[label]['runtime_sec'] = round(sec, 2)
                    print(f"[{done}/{pending}] {'ok ' if ok else 'ERR'} {label}  "
                          f"{msg if ok else msg.strip().splitlines()[-1]}  ({sec:.1f}s)  "
                          f"t={time.time() - t_start:.0f}s", flush=True)
                    if not ok:
                        failures.append((label, msg))
        finally:
            if pool is not None:
                pool.close()
                pool.join()

    if groups:
        dgp_name = ac.resolved_dgp(cfg, cfg['grid']['sample_sizes'][0])['name']
        stamp = started.replace(':', '').replace('-', '').replace('+0000', 'Z')
        manifest = dict(experiment=cfg['experiment'], config_file=str(args.config),
                        argv=sys.argv[1:] if argv is None else list(argv),
                        resolved_config=cfg, started=started, finished=utc_now(),
                        wall_sec=round(time.time() - t_start, 1), jobs=n_jobs, threads=threads,
                        git=git_revision(REPO), environment=environment(),
                        skipped_incompatible=[list(s) for s in skipped], selected=selected)
        mpath = root / dgp_name / 'runs' / f"{stamp}_{cfg['experiment']}_{os.getpid()}.json"
        ac.write_json_atomic(mpath, manifest)
        print(f"manifest {mpath}")
    for label, msg in failures:
        print(f"\nFAILED {label}\n{msg}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
