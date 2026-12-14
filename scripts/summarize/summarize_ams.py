"""Validate and summarize the fits of one AMS experiment.

    python scripts/summarize/summarize_ams.py --config configs/ams/paper/main.yaml
    python scripts/summarize/summarize_ams.py --config configs/ams/fast.yaml
    python scripts/summarize/summarize_ams.py --config configs/ams/paper/main.yaml \
        --allow-partial                      # exploratory, clearly labelled partial table

The config's grid (sample size x DGP sweep point x reference x method label x replicate,
plus the per-cohort ATT benchmarks) is enumerated and every fit is located by
recomputing its fit hash (utils/ams_config.py), never by globbing. Before anything is
merged, each expected file must exist and agree with the expected fit hash, base method,
n, seed and data hash; its setting folder's metadata.json must exist and equal the
resolved settings; the cohort checksum must match the cohort cache where it is present,
and otherwise (fresh clone: cohorts are git-ignored) every fit of the same (cohort
data_hash, replicate) must carry the same cohort checksum; likewise for the V_ext
checksum of fits with an external reference. Checks that could only be done by
agreement (cache absent) are counted in the .json. Missing or incompatible fits stop the
script (exit 2) with the command that produces them; other hash folders of the same
method are unrelated settings and only counted.

Rows are grouped by (p and any other swept DGP parameter, n, reference, label). The
'method' column of these tables is the grid label (a base method name or a variant
label such as 'original_ism[init=dmave,epoch_scale=2,projection=trainable]'); the
registry method is 'base_method'. Several labels may share one fit (identical resolved
settings): each label gets its own rows. original_ism fits that carry the matrix
readout metrics (matrix_*) also give a derived row 'original_ism:matrix' whose metrics
are the matrix_* metrics under the plain names.

Outputs (<tables_root> = outputs/tables/ams by default):
  <experiment>.csv         one row per (sweep point, n, reference, label): median and IQR
                           of alpha cos2, score MSE and h_norm_err; median beta cos2 /
                           eigen-gap / H_matrix readout cos2 / network diagnostics; mean
                           and Monte Carlo SE (sd/sqrt(R)) of every summarized metric; ATT
                           RMSE (with delta-method MCSE sd(err^2)/(2 RMSE sqrt(R))) and bias
                           (OR, IPW, AIPW on the learned index); median runtime; ATT
                           benchmark rows (method att_*) at the end. Statistics are over
                           the non-missing replicates; <metric>_n (att_<e>_n for ATT) is
                           their number, which can be < n_reps (e.g. h_norm_err is
                           undefined when tr(H) <= 0, common for original_ism:matrix)
  <experiment>_reps.csv    one row per (fit, label) (replicate-level statistics)
  <experiment>_paired.csv  paired per-replicate comparisons from summary.comparisons,
                           paired on (point, n, seed, reference) (reference-free methods on
                           (point, n, seed)): medians, IQR, mean difference with MCSE, win
                           fractions, each over the pairs where both sides are defined
                           (<metric>_n_pairs <= n_pairs) (removed if a run has no
                           comparisons, so it is never stale)
  <experiment>.json        resolved config, fit hashes, git revisions of the fits, the
                           files written and the validation checks performed
With --allow-partial the same files go to <tables_root>/partial/ with a 'partial' column.

The statistics are pure functions of a replicate DataFrame (``flat_record`` ->
``rep_frame`` -> ``summarize`` / ``paired``), shared with build_master.py.
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))

ATT_ESTS = ('OR', 'IPW', 'AIPW')
#: summarized by median, IQR, mean and MCSE
IQR_COLS = ('alpha_cos2', 'score_mse', 'h_norm_err')
#: summarized by median, mean and MCSE (eigengap is None for dmave and for yao_cim where
#: it is not comparable; w/b/s_score_mse and the w_* rows are oracle diagnostics of the
#: nets, kept in every table so that training failures are never hidden)
MEDIAN_COLS = ('beta_cos2', 'beta_cos2_top2', 'eigengap', 'h_matrix_alpha_cos2',
               's_score_mse', 'w_score_mse', 'b_score_mse', 'ref_r_mse',
               'w_init_alpha_cos2', 'w_final_alpha_cos2', 'w_selected_epoch',
               'w_epochs_run', 'resid_r2')
BENCH = {'att_oracle_index': 'oracle_index', 'att_balancing_index': 'balancing_index',
         'att_full_linear': 'full_linear', 'att_full_gbm': 'full_gbm'}
ATT_BENCH = '_att_benchmarks'
#: suffix of the derived matrix-subtraction readout rows of original_ism
MATRIX_SUFFIX = ':matrix'
MATRIX_PREFIX = 'matrix_'
#: metrics of a fit that the matrix readout row keeps (they do not depend on H)
MATRIX_KEEP = ('att_true',)
#: replicate-level columns (besides the identifiers) of the fit rows of _reps.csv
REP_COLS = (('alpha_cos2', 'beta_cos2', 'beta_cos2_top2', 'eigengap', 'h_norm_err',
             'score_mse', 'h_matrix_alpha_cos2', 's_score_mse', 'w_score_mse',
             'b_score_mse', 'ref_r_mse', 'w_init_alpha_cos2', 'w_final_alpha_cos2',
             'w_selected_epoch', 'w_epochs_run', 'resid_r2')
            + tuple(f'att_{e}_err' for e in ATT_ESTS) + ('ess',))


def _rel(p):
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return str(p)


# ---------------------------------------------------------------------------
# Grid keys (works with FitKeys with or without the round-2 label / point fields)
# ---------------------------------------------------------------------------

def key_label(key):
    """Display label of a FitKey (the base method name when the key has no label)."""
    return getattr(key, 'label', None) or key.method


def key_point(key):
    """DGP sweep point of a FitKey as a dict ({} without a sweep)."""
    return dict(getattr(key, 'point', None) or {})


def sweep_keys(cfg):
    """Swept DGP parameters of a config (grid.dgp), in config order."""
    return [k for k in ((cfg.get('grid') or {}).get('dgp') or {}) if k != 'n']


def labels_of(cfg):
    """Method labels of a config in display order (grid.methods, then the generated
    variant labels)."""
    from causal_embedding.utils import ams_config as ac
    if hasattr(ac, 'method_labels'):
        return ac.method_labels(cfg)
    return list(cfg['grid']['methods'])


def point_cols(sweep):
    """Columns identifying a sweep point in the tables: p first, then the other swept
    parameters."""
    return ['p'] + [k for k in sweep if k != 'p']


def _point_str(point):
    return ' '.join(f"{k}={point[k]}" for k in sorted(point))


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def collect(cfg, root):
    """(records, problems, ignored, skipped, checks): validated fit records, problems by
    setting, counts of unrelated setting folders, incompatible grid pairs, and counts of
    the cohort / V_ext checks done against the cache or by agreement between fits.

    Each record is the fit JSON plus private fields: _label, _reference_label, _point
    (sweep point), _dgp (resolved DGP of the key) and _meta (the key's resolved
    settings). A fit shared by several labels yields one record per label."""
    from causal_embedding.utils import ams_config as ac
    keys, skipped = ac.expand_grid(cfg)
    seeds = ac.seeds(cfg)
    problems = defaultdict(list)
    checks = dict(cohort_vs_cache=0, cohort_by_agreement=0, ext_vs_cache=0,
                  ext_by_agreement=0)
    pending = []        # (kid, seed, path, rec) awaiting the agreement checks
    for key in keys:
        point = key_point(key)
        kid = (key.n, key_label(key), key.reference, key.fit_hash,
               tuple(sorted(point.items())))
        fdir = ac.fit_dir(root, cfg, key)
        meta_path = fdir / 'metadata.json'
        if not meta_path.exists():
            if any((fdir / f'rep_{s_}.json').exists() for s_ in seeds):
                problems[kid].append(('metadata', None, f"{_rel(meta_path)} is missing"))
                continue
        elif meta_path.read_text() != ac.dumps(key.meta):
            problems[kid].append(('metadata', None,
                                  f"{_rel(meta_path)} differs from the resolved settings"))
            continue
        dgp = key.meta['dgp']
        expect_ext = key.meta.get('ext_hash')
        for seed in seeds:
            path = fdir / f'rep_{seed}.json'
            if not path.exists():
                problems[kid].append(('missing', seed, _rel(path)))
                continue
            try:
                rec = json.loads(path.read_text())
            except json.JSONDecodeError as e:
                problems[kid].append(('corrupt', seed, f"{_rel(path)}: {e}"))
                continue
            expect = dict(fit_hash=key.fit_hash, method=key.method, n=key.n, seed=seed,
                          data_hash=key.data_hash)
            if expect_ext is not None:
                expect['ext_hash'] = expect_ext
            bad = {k: (rec.get(k), v) for k, v in expect.items() if rec.get(k) != v}
            if bad:
                problems[kid].append(('conflict', seed, f"{_rel(path)}: {bad}"))
                continue
            _, cjs = ac.cohort_paths(root, dgp, seed)
            if cjs.exists():
                crec = json.loads(cjs.read_text())
                checks['cohort_vs_cache'] += 1
                if crec['checksum'] != rec['cohort_checksum']:
                    problems[kid].append(('conflict', seed,
                                          f"{_rel(path)}: cohort checksum differs from "
                                          f"{_rel(cjs)}"))
                    continue
            if expect_ext is not None:
                _, ejs = ac.ext_paths(root, dgp, seed)
                if ejs.exists():
                    checks['ext_vs_cache'] += 1
                    if json.loads(ejs.read_text())['checksum'] != rec.get('ext_checksum'):
                        problems[kid].append(('conflict', seed,
                                              f"{_rel(path)}: V_ext checksum differs from "
                                              f"{_rel(ejs)}"))
                        continue
            rec.update(_label=key_label(key), _reference_label=key.reference,
                       _point=point, _dgp=dgp, _meta=key.meta)
            pending.append((kid, seed, path, rec))
    # agreement checks (also when the caches are absent): one cohort per (data_hash,
    # seed) (data_hash identifies n and the sweep point), one V_ext per (ext_hash, seed)
    groups = defaultdict(lambda: defaultdict(list))
    for i, item in enumerate(pending):
        rec = item[3]
        groups[('cohort', rec['data_hash'], rec['seed'])][rec['cohort_checksum']].append(i)
        if rec.get('ext_hash') is not None:
            groups[('ext', rec['ext_hash'], rec['seed'])][rec.get('ext_checksum')].append(i)
    bad_ids = set()
    for gk, by_sum in groups.items():
        checks[f"{gk[0]}_by_agreement"] += sum(len(v) for v in by_sum.values())
        if len(by_sum) > 1:
            what = 'cohort' if gk[0] == 'cohort' else 'V_ext'
            for lst in by_sum.values():
                for i in lst:
                    if i in bad_ids:
                        continue
                    bad_ids.add(i)
                    kid, seed, path, _ = pending[i]
                    problems[kid].append(('conflict', seed,
                                          f"{_rel(path)}: fits of replicate {seed} disagree "
                                          f"on the {what} checksum ({len(by_sum)} values)"))
    records = [item[3] for i, item in enumerate(pending) if i not in bad_ids]
    ignored = {}
    for key in keys:
        mdir = ac.fit_dir(root, cfg, key).parent
        if mdir.exists():
            wanted = {k.fit_hash for k in keys if k.method == key.method and k.n == key.n}
            ignored[(key.n, key.method)] = sum(1 for d in mdir.iterdir()
                                               if d.is_dir() and d.name not in wanted)
    return records, problems, ignored, skipped, checks


def report_problems(cfg, problems, config_arg, fast):
    lines = []
    for (n, label, reference, _, point), items in problems.items():
        point = dict(point)
        kinds = defaultdict(list)
        for kind, seed, where in items:
            kinds[kind].append((seed, where))
        ref = f" x {reference}" if reference else ''
        pt = f" {_point_str(point)}" if point else ''
        for kind, lst in kinds.items():
            seeds_ = sorted(s for s, _ in lst if s is not None)
            lines.append(f"  {kind:8s} n={n}{pt} {label}{ref}: "
                         f"{len(lst)} replicate(s) {seeds_ if seeds_ else ''}")
            for _, where in lst[:3]:
                lines.append(f"           {where}")
            if kind == 'missing':
                cmd = (f"python scripts/run/run_ams.py --config {config_arg}"
                       f"{' --fast' if fast else ''} --sample-size {n}")
                if 'p' in point:
                    cmd += f" --p {point['p']}"
                if label != ATT_BENCH:
                    cmd += f" --method '{label}'" if '[' in label else f" --method {label}"
                    cmd += f" --reference {reference or 'none'}"
                cmd += f" --seeds {' '.join(map(str, seeds_))}"
                others = {k: v for k, v in point.items() if k != 'p'}
                if others:
                    cmd += f"   (sweep point {_point_str(others)})"
                lines.append(f"           run: {cmd}")
            elif kind in ('conflict', 'metadata', 'corrupt'):
                lines.append("           the file does not belong to this setting: check "
                             "for an unversioned code change; rerun with --force after "
                             "moving the old file away")
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# Records -> flat rows -> replicate rows (pure)
# ---------------------------------------------------------------------------

def _is_scalar(v):
    return v is None or isinstance(v, (bool, int, float, str))


def matrix_record(rec):
    """Derived record of the matrix-subtraction readout of an original_ism fit, or None.

    Metrics are the matrix_* metrics renamed to the plain names, plus MATRIX_KEEP
    (metrics that do not depend on H); every other metric (score_mse: there is no d_hat;
    h_matrix_alpha_cos2) is absent. Info diagnostics (the same nets) are kept."""
    m = rec.get('metrics') or {}
    mm = {k[len(MATRIX_PREFIX):]: v for k, v in m.items() if k.startswith(MATRIX_PREFIX)}
    if not mm:
        return None
    out = dict(rec)
    out['method'] = rec['method'] + MATRIX_SUFFIX
    out['metrics'] = {**{k: m[k] for k in MATRIX_KEEP if k in m}, **mm}
    if out.get('_label') is not None:
        out['_label'] = out['_label'] + MATRIX_SUFFIX
    return out


def expand_records(records):
    """Records plus the derived matrix readout records (right after their source)."""
    out = []
    for rec in records:
        out.append(rec)
        mrec = matrix_record(rec)
        if mrec is not None:
            out.append(mrec)
    return out


#: column names of the flat / master rows that an info diagnostic must not take (an info
#: key equal to one of them, or to a metric or DGP column, is stored as 'info_<key>')
RESERVED_COLS = frozenset((
    'fit_hash', 'data_hash', 'method', 'base_method', 'label', 'labels', 'experiment',
    'experiments', 'reference', 'n', 'seed', 'p', 'gamma', 'w_init', 'w_epoch_scale',
    'w_projection', 'ref_r_mse', 'runtime_sec', 'partial'))


def flat_record(rec, sweep=()):
    """One flat dict per fit record: identifiers, DGP parameters (p, gamma and the swept
    ones), every scalar metric and every scalar info diagnostic (lists such as the
    training histories are left out), ref_r_mse, runtime_sec. An info key that clashes
    with a metric name, a DGP column or an identifier (RESERVED_COLS) is prefixed
    'info_' (e.g. the 'seed', 'n', 'p', 'runtime_sec' that some methods record in info)."""
    dgp = rec.get('_dgp') or {}
    row = dict(fit_hash=rec['fit_hash'], data_hash=rec['data_hash'], method=rec['method'],
               n=rec['n'], seed=rec['seed'])
    for k in ['p', 'gamma'] + [k for k in sweep if k not in ('p', 'gamma')]:
        row[k] = dgp.get(k)
    metrics = {k: v for k, v in (rec.get('metrics') or {}).items() if _is_scalar(v)}
    row.update(metrics)
    for k, v in (rec.get('info') or {}).items():
        if _is_scalar(v):
            row[k if k not in row and k not in RESERVED_COLS else f'info_{k}'] = v
    row['ref_r_mse'] = (rec.get('reference_info') or {}).get('r_mse_vs_r_pV')
    row['runtime_sec'] = rec.get('runtime_sec')
    return row


def _nan_to_none(v):
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def rep_frame(flat, experiment, sweep=()):
    """Replicate rows (the _reps.csv schema) from flat rows.

    ``flat``: DataFrame (or list of dicts) of flat_record rows plus the columns 'label'
    and 'reference' (reference label, 'none' if reference-free). The ATT benchmark rows
    expand to one row per benchmark index plus att_unadjusted."""
    import pandas as pd
    flat = pd.DataFrame(flat)
    pcols = point_cols(sweep)
    rows = []
    for f in flat.to_dict('records'):
        f = {k: _nan_to_none(v) for k, v in f.items()}
        base = dict(experiment=experiment, **{c: f.get(c) for c in pcols}, n=f['n'],
                    reference=f.get('reference') or 'none', seed=f['seed'],
                    fit_hash=f['fit_hash'], runtime_sec=f.get('runtime_sec'))
        if f['method'] == ATT_BENCH:
            for method, name in BENCH.items():
                row = dict(base, method=method, base_method=ATT_BENCH)
                for e in ATT_ESTS:
                    row[f'att_{e}_err'] = f.get(f'att_{name}_{e}_err')
                row['ess'] = f.get(f'ess_{name}')
                rows.append(row)
            u = f.get('att_unadj_err')
            rows.append(dict(base, method='att_unadjusted', base_method=ATT_BENCH,
                             att_OR_err=u, att_IPW_err=u, att_AIPW_err=u))
            continue
        row = dict(base, method=f['label'], base_method=f['method'])
        for c in REP_COLS:
            if c.startswith('att_') and c.endswith('_err'):
                row[c] = f.get(f"att_learned_{c[4:]}")
            elif c == 'ess':
                row[c] = f.get('ess_learned')
            else:
                row[c] = f.get(c)
        rows.append(row)
    cols = ['experiment'] + pcols + ['n', 'reference', 'method', 'base_method', 'seed',
                                     'fit_hash', 'runtime_sec'] + list(REP_COLS)
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df:
            df[c] = None
    return df[cols + [c for c in df if c not in cols]]


def rep_rows(cfg, records):
    """Replicate rows of validated records (collect) of one config, including the derived
    original_ism:matrix rows."""
    sweep = sweep_keys(cfg)
    flat = []
    for rec in expand_records(records):
        f = flat_record(rec, sweep)
        f['label'] = rec.get('_label') or rec['method']
        f['reference'] = rec.get('_reference_label') or 'none'
        flat.append(f)
    return rep_frame(flat, cfg['experiment'], sweep)


# ---------------------------------------------------------------------------
# Statistics (pure)
# ---------------------------------------------------------------------------

def _clean(x):
    """Non-missing values of x as a float array."""
    import numpy as np
    import pandas as pd
    a = pd.to_numeric(pd.Series(np.asarray(x, dtype=object).ravel()), errors='coerce')
    return a.dropna().to_numpy(dtype=float)


def mean_mcse(x):
    """(mean, MCSE = sd/sqrt(R)) over the non-missing values (sd with ddof=1; MCSE NaN
    for R < 2, both NaN for R = 0)."""
    import numpy as np
    x = _clean(x)
    R = len(x)
    if R == 0:
        return float('nan'), float('nan')
    sd = float(np.std(x, ddof=1)) if R > 1 else float('nan')
    return float(np.mean(x)), sd / math.sqrt(R)


def rmse_mcse(err):
    """(RMSE, MCSE) of RMSE = sqrt(mean(err^2)) by the delta method:
    MCSE = sd(err^2) / (2 RMSE sqrt(R)) (NaN for R < 2 or RMSE = 0)."""
    import numpy as np
    e = _clean(err)
    R = len(e)
    if R == 0:
        return float('nan'), float('nan')
    rmse = float(np.sqrt(np.mean(e**2)))
    if R < 2 or rmse == 0:
        return rmse, float('nan')
    return rmse, float(np.std(e**2, ddof=1)) / (2 * rmse * math.sqrt(R))


def _q(s, q):
    s = s.dropna()
    return float(s.quantile(q)) if len(s) else float('nan')


def label_order(methods, present):
    """Display order: config labels, each followed by its ':matrix' row, then any other
    label present (in order of appearance)."""
    order = []
    for m in list(methods) + list(present):
        for x in (m, m + MATRIX_SUFFIX):
            if x in present and x not in order:
                order.append(x)
    return {m: i for i, m in enumerate(order)}


def summarize(reps, experiment, references=(), methods=(), sweep=()):
    """One row per (sweep point, n, reference, label) of a replicate DataFrame
    (rep_frame schema)."""
    import pandas as pd
    by = point_cols(sweep) + ['n', 'reference', 'method']
    reps = reps.copy()
    for c in point_cols(sweep):
        if reps[c].isna().all():
            reps[c] = 'NA'          # keep the group key (groupby drops NaN keys)
    out = []
    for keys_, g in reps.groupby(by, sort=False):
        row = dict(experiment=experiment, **dict(zip(by, keys_)), n_reps=len(g))
        if 'base_method' in g:
            row['base_method'] = g['base_method'].iloc[0]
        # every statistic is over the non-missing values; <col>_n is that count (it can
        # be < n_reps: e.g. h_norm_err is undefined when tr(H) <= 0, common for the
        # :matrix readout), so a selected subset is never passed off as all replicates
        for col in IQR_COLS:
            if col in g:
                x = pd.to_numeric(g[col], errors='coerce')
                row[f'{col}_n'] = int(x.notna().sum())
            if col in g and g[col].notna().any():
                row[f'{col}_median'] = _q(x, 0.5)
                row[f'{col}_q25'] = _q(x, 0.25)
                row[f'{col}_q75'] = _q(x, 0.75)
                row[f'{col}_mean'], row[f'{col}_mcse'] = mean_mcse(x)
        for col in MEDIAN_COLS:
            if col in g:
                x = pd.to_numeric(g[col], errors='coerce')
                row[f'{col}_n'] = int(x.notna().sum())
            if col in g and g[col].notna().any():
                row[f'{col}_median'] = _q(x, 0.5)
                row[f'{col}_mean'], row[f'{col}_mcse'] = mean_mcse(x)
        if 'alpha_cos2' in g and g['alpha_cos2'].notna().any():
            x = pd.to_numeric(g['alpha_cos2'], errors='coerce').dropna()
            row['alpha_cos2_frac_above_0.8'] = float((x > 0.8).mean())
        if 'w_score_mse' in g and g['w_score_mse'].notna().any():
            x = pd.to_numeric(g['w_score_mse'], errors='coerce').dropna()
            row['frac_w_learned'] = float((x < 1.0).mean())
        for e in ATT_ESTS:
            err = pd.to_numeric(g[f'att_{e}_err'], errors='coerce').dropna()
            row[f'att_{e}_n'] = len(err)
            if len(err):
                row[f'att_rmse_{e}'], row[f'att_rmse_{e}_mcse'] = rmse_mcse(err)
                row[f'att_bias_{e}'], row[f'att_bias_{e}_mcse'] = mean_mcse(err)
        row['runtime_median_sec'] = _q(pd.to_numeric(g['runtime_sec'], errors='coerce'), 0.5)
        out.append(row)
    df = pd.DataFrame(out)
    if not len(df):
        return df
    first = ['experiment'] + by[:-1] + ['method', 'base_method', 'n_reps']
    stats = [f'{c}_{s}' for c in IQR_COLS
             for s in ('median', 'q25', 'q75', 'mean', 'mcse', 'n')]
    stats += ['alpha_cos2_frac_above_0.8', 'frac_w_learned']
    stats += [f'{c}_{s}' for c in MEDIAN_COLS for s in ('median', 'mean', 'mcse', 'n')]
    stats += [f'att_{w}_{e}{s}' for e in ATT_ESTS for w in ('rmse', 'bias')
              for s in ('', '_mcse')] + [f'att_{e}_n' for e in ATT_ESTS]
    stats += ['runtime_median_sec']
    first = [c for c in first if c in df]
    df = df[first + [c for c in stats if c in df] + [c for c in df if c not in first + stats]]
    ref_order = {r: i for i, r in enumerate(list(references) + ['none'])}
    present = list(dict.fromkeys(df['method']))
    meth_order = label_order(list(methods) + list(BENCH) + ['att_unadjusted'], present)
    df['_r'] = df['reference'].map(ref_order).fillna(len(ref_order))
    df['_m'] = df['method'].map(meth_order)
    df['_b'] = df['method'].isin(list(BENCH) + ['att_unadjusted'])
    df = df.sort_values(point_cols(sweep) + ['n', '_b', '_r', '_m'], kind='mergesort') \
        .drop(columns=['_r', '_m', '_b'])
    return df.reset_index(drop=True)


def _num(s):
    import pandas as pd
    return pd.to_numeric(s, errors='coerce').astype(float)


def paired(reps, comparisons, experiment, references=(), sweep=()):
    """Paired differences a - b over common replicates.

    For every comparison {a, b} (labels), sweep point, n and reference in
    ``references``: each side takes its rows with that reference, or its
    reference-free rows ('none'); the sides are paired on seed (so on (point, n, seed,
    reference)). A pair of two reference-free methods is reported once, with reference
    'none'. Labels absent from ``reps`` give no rows."""
    import pandas as pd
    fits = reps[~reps['method'].isin(list(BENCH) + ['att_unadjusted'])].copy()
    pcols = point_cols(sweep)
    for c in pcols:
        if fits[c].isna().all():
            fits[c] = 'NA'
    out = []
    for comp in comparisons or []:
        a, b = comp['a'], comp['b']
        sub_ab = fits[fits['method'].isin([a, b])]
        for keys_, sub in sub_ab.groupby(pcols + ['n'], sort=True):
            done_none = False

            def side(m, ref):
                s = sub[sub['method'] == m]
                s_ref = s[s['reference'] == ref]
                return (s_ref if len(s_ref) else s[s['reference'] == 'none']).set_index('seed')
            for ref in references:
                A, B = side(a, ref), side(b, ref)
                common = A.index.intersection(B.index)
                if not len(common):
                    continue
                A, B = A.loc[common], B.loc[common]
                both_none = (A['reference'] == 'none').all() and (B['reference'] == 'none').all()
                if both_none:
                    if done_none:
                        continue
                    done_none = True
                row = dict(experiment=experiment, **dict(zip(pcols + ['n'], keys_)),
                           reference='none' if both_none else ref, a=a, b=b,
                           a_reference=A['reference'].iloc[0],
                           b_reference=B['reference'].iloc[0], n_pairs=len(common))
                row.update(paired_stats(A, B))
                out.append(row)
    return pd.DataFrame(out)


def _valid_pairs(a, b):
    """(a, b) restricted to the pairs where both are non-missing."""
    ok = a.notna() & b.notna()
    return a[ok], b[ok]


def paired_stats(A, B):
    """Statistics of one paired comparison (A, B: rows of the two sides aligned on seed).

    Each metric block is computed over the pairs where both sides are defined, and
    ``<metric>_n_pairs`` gives their number (<= n_pairs; e.g. h_norm_err is undefined
    when tr(H) <= 0, common for the :matrix readout)."""
    import numpy as np
    row = {}
    aa, ab = _valid_pairs(_num(A['alpha_cos2']), _num(B['alpha_cos2']))
    row['alpha_cos2_n_pairs'] = len(aa)
    if len(aa):
        da = aa - ab
        row.update(alpha_cos2_a_median=float(aa.median()),
                   alpha_cos2_b_median=float(ab.median()),
                   alpha_cos2_diff_median=float(da.median()),
                   alpha_cos2_diff_q25=float(da.quantile(0.25)),
                   alpha_cos2_diff_q75=float(da.quantile(0.75)))
        row['alpha_cos2_diff_mean'], row['alpha_cos2_diff_mcse'] = mean_mcse(da)
        row['frac_a_better'] = float((da > 0).mean())
    ha, hb = _valid_pairs(_num(A['h_norm_err']), _num(B['h_norm_err']))
    row['h_norm_err_n_pairs'] = len(ha)
    if len(ha):
        dh = ha - hb
        row['h_norm_err_a_median'] = float(ha.median())
        row['h_norm_err_b_median'] = float(hb.median())
        row['h_norm_err_diff_median'] = float(dh.median())
        row['h_norm_err_diff_mean'], row['h_norm_err_diff_mcse'] = mean_mcse(dh)
        row['frac_a_lower_h_norm_err'] = float((dh < 0).mean())
    sa, sb = _num(A['score_mse']), _num(B['score_mse'])
    if sa.notna().all() and sb.notna().all() and (sa > 0).all() and (sb > 0).all():
        row['score_mse_log_ratio_median'] = float(np.median(np.log(sa / sb)))
    ea, eb = _num(A['att_AIPW_err']), _num(B['att_AIPW_err'])
    if ea.notna().any() and eb.notna().any():
        row['att_rmse_AIPW_a'], row['att_rmse_AIPW_a_mcse'] = rmse_mcse(ea)
        row['att_rmse_AIPW_b'], row['att_rmse_AIPW_b_mcse'] = rmse_mcse(eb)
    ea2, eb2 = _valid_pairs(ea, eb)
    row['abs_att_err_AIPW_n_pairs'] = len(ea2)
    if len(ea2):
        de = ea2.abs() - eb2.abs()
        row['abs_att_err_AIPW_a_median'] = float(ea2.abs().median())
        row['abs_att_err_AIPW_b_median'] = float(eb2.abs().median())
        row['abs_att_err_AIPW_diff_median'] = float(de.median())
        row['abs_att_err_AIPW_diff_mean'], row['abs_att_err_AIPW_diff_mcse'] = mean_mcse(de)
        row['frac_a_lower_abs_att_err_AIPW'] = float((de < 0).mean())
    for col in ('w_score_mse', 'b_score_mse'):       # never hide a training failure
        for s, X in (('a', A), ('b', B)):
            if col in X:
                x = _num(X[col])
                if x.notna().any():
                    row[f'{col}_{s}_median'] = float(x.median())
    return row


def missing_comparisons(reps, comparisons):
    """Comparisons whose labels have no rows in ``reps`` (reported, not an error)."""
    present = set(reps['method'])
    return [c for c in comparisons or [] if c['a'] not in present or c['b'] not in present]


def gate_warnings(summary, sweep=()):
    """A b net no better than the zero field makes original_ism ~ baptista and
    ref_sasaki_nn ~ its stage 2 with the bare reference."""
    if 'b_score_mse_median' not in summary:
        return []
    bad = summary[summary['b_score_mse_median'] >= 1.0]
    out = []
    for r in bad.to_dict('records'):
        pt = ' '.join(f"{c}={r[c]}" for c in point_cols(sweep))
        out.append(f"{pt} n={r['n']} {r['method']} x {r['reference']}: median "
                   f"b_score_mse {r['b_score_mse_median']:.3f} >= 1")
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--config', required=True)
    ap.add_argument('--fast', action='store_true', help='merge configs/ams/fast.yaml overrides')
    ap.add_argument('--allow-partial', action='store_true',
                    help='summarize the valid fits only, into <tables_root>/partial/')
    ap.add_argument('--output-root', help='override output_root (where the fits are)')
    ap.add_argument('--tables-root', help='override tables_root')
    args = ap.parse_args(argv)

    from causal_embedding.utils import ams_config as ac
    from causal_embedding.utils.config import config_hash
    from causal_embedding.utils.provenance import utc_now
    cfg = ac.load_experiment(args.config, fast=args.fast)
    root = ac.output_root(cfg, args.output_root)
    records, problems, ignored, skipped, checks = collect(cfg, root)
    n_expected = len(records) + sum(len(v) for v in problems.values())
    for item in skipped:              # (n, label, reference, why) [+ .point]
        pt = _point_str(getattr(item, 'point', None) or {})
        print(f"not in grid: n={item[0]}{' ' + pt if pt else ''} {item[1]} x {item[2]} "
              f"({item[-1]})")
    n_ign = sum(ignored.values())
    if n_ign:
        print(f"note: {n_ign} other setting folder(s) of the same methods are unrelated to "
              f"this config and were ignored")
    partial = False
    if problems:
        msg = report_problems(cfg, problems, args.config, args.fast)
        n_bad = sum(len(v) for v in problems.values())
        if not args.allow_partial:
            print(f"ERROR: experiment {cfg['experiment']}: {n_bad} of {n_expected} expected "
                  f"fits are missing or incompatible (fits in {_rel(root)}):\n{msg}\n"
                  f"Nothing was written. Run the commands above, or pass --allow-partial "
                  f"for a labelled exploratory table.", file=sys.stderr)
            return 2
        print(f"WARNING: partial summary, {n_bad} of {n_expected} fits missing or "
              f"incompatible:\n{msg}", file=sys.stderr)
        partial = True
    if not records:
        print("ERROR: no valid fits", file=sys.stderr)
        return 2

    import pandas as pd
    sweep = sweep_keys(cfg)
    reps = rep_rows(cfg, records)
    g = cfg['grid']
    summary = summarize(reps, cfg['experiment'], g['references'], labels_of(cfg), sweep)
    gate = gate_warnings(summary, sweep)
    for line in gate:
        print(f"WARNING (b_hat gate): {line} (b_hat, from the b net / propensity / "
              f"regression, is no better than 0: comparisons that rely on it measure "
              f"its training failure, not the method)", file=sys.stderr)
    comps = (cfg.get('summary') or {}).get('comparisons') or []
    for c in missing_comparisons(reps, comps):
        miss = [x for x in (c['a'], c['b']) if x not in set(reps['method'])]
        hint = (" (':matrix' rows need original_ism fits with matrix_* metrics)"
                if any(x.endswith(MATRIX_SUFFIX) for x in miss) else '')
        print(f"note: comparison {c['a']} - {c['b']} skipped: no rows for {miss} in this "
              f"table{hint}")
    pairs = paired(reps, comps, cfg['experiment'], g['references'], sweep)
    out_dir = ac.tables_root(cfg, args.tables_root)
    if partial:
        out_dir = out_dir / 'partial'
        for df in (reps, summary, pairs):
            if len(df):
                df.insert(0, 'partial', True)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = cfg['experiment']
    reps = reps.sort_values(point_cols(sweep) + ['n', 'method', 'reference', 'seed'],
                            kind='mergesort').reset_index(drop=True)
    ac.write_atomic(out_dir / f'{name}.csv', summary.to_csv(index=False))
    ac.write_atomic(out_dir / f'{name}_reps.csv', reps.to_csv(index=False))
    written = [f'{name}.csv', f'{name}_reps.csv']
    paired_path = out_dir / f'{name}_paired.csv'
    if len(pairs):
        ac.write_atomic(paired_path, pairs.to_csv(index=False))
        written.append(paired_path.name)
    elif paired_path.exists():          # never leave a stale table from an earlier run
        paired_path.unlink()
        print(f"removed stale {_rel(paired_path)} (no paired comparisons in this run)")
    written.append(f'{name}.json')
    unique = {(r['fit_hash'], r['seed']): r for r in records}
    gits = sorted({f"{r['git']['commit']}{'+dirty' if r['git']['dirty'] else ''}"
                   for r in unique.values()})
    meta = dict(experiment=name, config_file=args.config, fast=args.fast, partial=partial,
                written=utc_now(), config_hash=config_hash(cfg), resolved_config=cfg,
                output_root=_rel(root), n_fits=len(unique), n_label_fits=len(records),
                n_expected=n_expected,
                fit_hashes=sorted({(r['method'], r['n'], r['fit_hash']) for r in records}),
                labels={lab: sorted({r['fit_hash'] for r in records if r['_label'] == lab})
                        for lab in sorted({r['_label'] for r in records})},
                git_revisions=gits, files_written=written, validation_checks=checks,
                b_hat_gate_warnings=gate,
                total_fit_runtime_sec=round(sum(r['runtime_sec'] for r in unique.values()), 1))
    ac.write_json_atomic(out_dir / f'{name}.json', meta)
    with pd.option_context('display.width', 200, 'display.max_columns', 12):
        cols = [c for c in point_cols(sweep) if sweep] + [
            c for c in ('n', 'reference', 'method', 'n_reps', 'alpha_cos2_median',
                        'alpha_cos2_mcse', 'score_mse_median', 'att_rmse_AIPW',
                        'runtime_median_sec') if c in summary]
        print(summary[cols].to_string(index=False))
    print(f"wrote {_rel(out_dir / name)}.csv ({len(summary)} rows), _reps.csv ({len(reps)} rows)"
          + (f", _paired.csv ({len(pairs)} rows)" if len(pairs) else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
