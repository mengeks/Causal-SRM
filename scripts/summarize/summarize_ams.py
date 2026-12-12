"""Validate and summarize the fits of one AMS experiment.

    python scripts/summarize/summarize_ams.py --config configs/ams/paper/main.yaml
    python scripts/summarize/summarize_ams.py --config configs/ams/fast.yaml
    python scripts/summarize/summarize_ams.py --config configs/ams/paper/main.yaml \
        --allow-partial                      # exploratory, clearly labelled partial table

The config's grid (sample size x reference x method x replicate, plus the per-cohort ATT
benchmarks) is enumerated and every fit is located by recomputing its fit hash
(utils/ams_config.py), never by globbing. Before anything is merged, each expected file
must exist and agree with the expected fit hash, method, n, seed and data hash; its
setting folder's metadata.json must exist and equal the resolved settings; the cohort
checksum must match the cohort cache where it is present, and otherwise (fresh clone:
cohorts are git-ignored) every fit of the same (n, replicate) must carry the same cohort
checksum; likewise for the V_ext checksum of fits with an external reference. Checks
that could only be done by agreement (cache absent) are counted in the .json. Missing or
incompatible fits stop the script (exit 2) with the command that produces them; other
hash folders of the same method are unrelated settings and only counted.

Outputs (<tables_root> = outputs/tables/ams by default):
  <experiment>.csv         one row per (n, reference, method): median and IQR of alpha cos2
                           and score MSE, median beta cos2 / eigen-gap / H_matrix readout
                           cos2, ATT RMSE and bias (OR, IPW, AIPW on the learned index),
                           median runtime; ATT benchmark rows (method att_*) at the end
  <experiment>_reps.csv    one row per fit (replicate-level statistics)
  <experiment>_paired.csv  paired per-replicate comparisons from summary.comparisons
                           (removed if a run has no comparisons, so it is never stale)
  <experiment>.json        resolved config, fit hashes, git revisions of the fits, the
                           files written and the validation checks performed
With --allow-partial the same files go to <tables_root>/partial/ with a 'partial' column.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))

ATT_ESTS = ('OR', 'IPW', 'AIPW')
#: columns summarized by their median only (eigengap is None for dmave and for yao_cim
#: where it is not comparable; w/b/s_score_mse are oracle diagnostics of the nets)
MEDIAN_COLS = ('beta_cos2', 'beta_cos2_top2', 'eigengap', 'h_matrix_alpha_cos2',
               's_score_mse', 'w_score_mse', 'b_score_mse', 'ref_r_mse')
BENCH = {'att_oracle_index': 'oracle_index', 'att_balancing_index': 'balancing_index',
         'att_full_linear': 'full_linear', 'att_full_gbm': 'full_gbm'}


def _rel(p):
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def collect(cfg, root):
    """(records, problems, ignored, skipped, checks): validated fit records, problems by
    setting, counts of unrelated setting folders, incompatible grid pairs, and counts of
    the cohort / V_ext checks done against the cache or by agreement between fits."""
    from causal_embedding.utils import ams_config as ac
    keys, skipped = ac.expand_grid(cfg)
    seeds = ac.seeds(cfg)
    records, problems = [], defaultdict(list)
    checks = dict(cohort_vs_cache=0, cohort_by_agreement=0, ext_vs_cache=0,
                  ext_by_agreement=0)
    pending = []        # (kid, seed, path, rec) awaiting the agreement checks
    for key in keys:
        kid = (key.n, key.method, key.reference, key.fit_hash)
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
        dgp = ac.resolved_dgp(cfg, key.n)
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
            rec['_reference_label'] = key.reference
            pending.append((kid, seed, path, rec))
    # agreement checks (also when the caches are absent): one cohort per (n, seed), one
    # V_ext per (ext_hash, seed)
    groups = defaultdict(lambda: defaultdict(list))
    for item in pending:
        rec = item[3]
        groups[('cohort', rec['n'], rec['seed'])][rec['cohort_checksum']].append(item)
        if rec.get('ext_hash') is not None:
            groups[('ext', rec['ext_hash'], rec['seed'])][rec.get('ext_checksum')].append(item)
    bad_ids = set()
    for gk, by_sum in groups.items():
        n_items = sum(len(v) for v in by_sum.values())
        checks[f"{gk[0]}_by_agreement"] += n_items
        if len(by_sum) > 1:
            what = 'cohort' if gk[0] == 'cohort' else 'V_ext'
            for lst in by_sum.values():
                for kid, seed, path, _ in lst:
                    if id(path) in bad_ids:
                        continue
                    bad_ids.add(id(path))
                    problems[kid].append(('conflict', seed,
                                          f"{_rel(path)}: fits of replicate {seed} disagree "
                                          f"on the {what} checksum ({len(by_sum)} values)"))
    records = [item[3] for item in pending if id(item[2]) not in bad_ids]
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
    for (n, method, reference, _), items in problems.items():
        kinds = defaultdict(list)
        for kind, seed, where in items:
            kinds[kind].append((seed, where))
        ref = f" x {reference}" if reference else ''
        for kind, lst in kinds.items():
            seeds_ = sorted(s for s, _ in lst if s is not None)
            lines.append(f"  {kind:8s} n={n} {method}{ref}: "
                         f"{len(lst)} replicate(s) {seeds_ if seeds_ else ''}")
            for _, where in lst[:3]:
                lines.append(f"           {where}")
            if kind == 'missing':
                cmd = (f"python scripts/run/run_ams.py --config {config_arg}"
                       f"{' --fast' if fast else ''} --sample-size {n}")
                if method != '_att_benchmarks':
                    cmd += f" --method {method} --reference {reference or 'none'}"
                cmd += f" --seeds {' '.join(map(str, seeds_))}"
                lines.append(f"           run: {cmd}")
            elif kind in ('conflict', 'metadata', 'corrupt'):
                lines.append("           the file does not belong to this setting: check "
                             "for an unversioned code change; rerun with --force after "
                             "moving the old file away")
    return '\n'.join(lines)


def rep_rows(cfg, records):
    from causal_embedding.utils import ams_config as ac
    rows = []
    for rec in records:
        m = rec['metrics']
        base = dict(experiment=cfg['experiment'], p=ac.resolved_dgp(cfg, rec['n'])['p'], n=rec['n'],
                    reference=rec['_reference_label'] or 'none', seed=rec['seed'],
                    fit_hash=rec['fit_hash'], runtime_sec=rec['runtime_sec'])
        if rec['method'] == '_att_benchmarks':
            for method, name in BENCH.items():
                row = dict(base, method=method)
                for e in ATT_ESTS:
                    row[f'att_{e}_err'] = m[f'att_{name}_{e}_err']
                row['ess'] = m[f'ess_{name}']
                rows.append(row)
            rows.append(dict(base, method='att_unadjusted', att_OR_err=m['att_unadj_err'],
                             att_IPW_err=m['att_unadj_err'], att_AIPW_err=m['att_unadj_err']))
            continue
        row = dict(base, method=rec['method'], alpha_cos2=m['alpha_cos2'],
                   beta_cos2=m['beta_cos2'], beta_cos2_top2=m.get('beta_cos2_top2'),
                   eigengap=m['eigengap'], h_norm_err=m.get('h_norm_err'),
                   score_mse=m.get('score_mse'),
                   h_matrix_alpha_cos2=m.get('h_matrix_alpha_cos2'),
                   s_score_mse=rec['info'].get('s_score_mse'),
                   w_score_mse=rec['info'].get('w_score_mse'),
                   b_score_mse=rec['info'].get('b_score_mse'),
                   ref_r_mse=(rec.get('reference_info') or {}).get('r_mse_vs_r_pV'))
        for e in ATT_ESTS:
            row[f'att_{e}_err'] = m.get(f'att_learned_{e}_err')
        row['ess'] = m.get('ess_learned')
        rows.append(row)
    return rows


def _q(s, q):
    s = s.dropna()
    return float(s.quantile(q)) if len(s) else float('nan')


def summarize(cfg, reps):
    import numpy as np
    import pandas as pd
    ref_order = {r: i for i, r in enumerate(list(cfg['grid']['references']) + ['none'])}
    meth_order = {m: i for i, m in enumerate(list(cfg['grid']['methods']) + list(BENCH)
                                             + ['att_unadjusted'])}
    out = []
    for (n, ref, method), g in reps.groupby(['n', 'reference', 'method']):
        row = dict(experiment=cfg['experiment'], p=int(g['p'].iloc[0]), n=n,
                   reference=ref, method=method, n_reps=len(g))
        for col in ('alpha_cos2', 'score_mse', 'h_norm_err'):
            if col in g and g[col].notna().any():
                row[f'{col}_median'] = _q(g[col], 0.5)
                row[f'{col}_q25'] = _q(g[col], 0.25)
                row[f'{col}_q75'] = _q(g[col], 0.75)
        for col in MEDIAN_COLS:
            if col in g and g[col].notna().any():
                row[f'{col}_median'] = _q(g[col], 0.5)
        if 'alpha_cos2' in g and g['alpha_cos2'].notna().any():
            row['alpha_cos2_frac_above_0.8'] = float((g['alpha_cos2'] > 0.8).mean())
        for e in ATT_ESTS:
            err = g[f'att_{e}_err'].dropna()
            if len(err):
                row[f'att_rmse_{e}'] = float(np.sqrt(np.mean(err**2)))
                row[f'att_bias_{e}'] = float(err.mean())
        row['runtime_median_sec'] = _q(g['runtime_sec'], 0.5)
        out.append(row)
    df = pd.DataFrame(out)
    first = ['experiment', 'p', 'n', 'reference', 'method', 'n_reps']
    stats = [f'{c}_{s}' for c in ('alpha_cos2', 'score_mse', 'h_norm_err')
             for s in ('median', 'q25', 'q75')]
    stats += ['alpha_cos2_frac_above_0.8'] + [f'{c}_median' for c in MEDIAN_COLS]
    stats += [f'att_{w}_{e}' for e in ATT_ESTS for w in ('rmse', 'bias')]
    stats += ['runtime_median_sec']
    df = df[first + [c for c in stats if c in df] + [c for c in df if c not in first + stats]]
    df['_r'] = df['reference'].map(ref_order)
    df['_m'] = df['method'].map(meth_order)
    df['_b'] = df['method'].str.startswith('att_')
    df = df.sort_values(['n', '_b', '_r', '_m']).drop(columns=['_r', '_m', '_b'])
    return df.reset_index(drop=True)


def paired(cfg, reps):
    """Per (n, reference) paired differences a - b over common replicates."""
    import numpy as np
    import pandas as pd
    fits = reps[~reps['method'].str.startswith('att_')]
    out = []
    for comp in (cfg.get('summary') or {}).get('comparisons') or []:
        a, b = comp['a'], comp['b']
        for n in sorted(fits['n'].unique()):
            for ref in cfg['grid']['references']:
                def side(m):
                    s = fits[(fits['n'] == n) & (fits['method'] == m)]
                    s_ref = s[s['reference'] == ref]
                    return (s_ref if len(s_ref) else s[s['reference'] == 'none']).set_index('seed')
                A, B = side(a), side(b)
                common = A.index.intersection(B.index)
                if not len(common):
                    continue
                A, B = A.loc[common], B.loc[common]
                da = A['alpha_cos2'] - B['alpha_cos2']
                row = dict(experiment=cfg['experiment'], n=n, reference=ref, a=a, b=b,
                           a_reference=A['reference'].iloc[0], b_reference=B['reference'].iloc[0],
                           n_pairs=len(common),
                           alpha_cos2_a_median=float(A['alpha_cos2'].median()),
                           alpha_cos2_b_median=float(B['alpha_cos2'].median()),
                           alpha_cos2_diff_median=float(da.median()),
                           alpha_cos2_diff_q25=float(da.quantile(0.25)),
                           alpha_cos2_diff_q75=float(da.quantile(0.75)),
                           frac_a_better=float((da > 0).mean()))
                ha, hb = A['h_norm_err'].astype(float), B['h_norm_err'].astype(float)
                if ha.notna().all() and hb.notna().all():
                    dh = ha - hb
                    row['h_norm_err_a_median'] = float(ha.median())
                    row['h_norm_err_b_median'] = float(hb.median())
                    row['h_norm_err_diff_median'] = float(dh.median())
                    row['frac_a_lower_h_norm_err'] = float((dh < 0).mean())
                sa, sb = A['score_mse'].astype(float), B['score_mse'].astype(float)
                if sa.notna().all() and sb.notna().all() and (sa > 0).all() and (sb > 0).all():
                    row['score_mse_log_ratio_median'] = float(np.median(np.log(sa / sb)))
                ea, eb = A['att_AIPW_err'].dropna(), B['att_AIPW_err'].dropna()
                if len(ea) and len(eb):
                    row['att_rmse_AIPW_a'] = float(np.sqrt(np.mean(ea**2)))
                    row['att_rmse_AIPW_b'] = float(np.sqrt(np.mean(eb**2)))
                out.append(row)
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--config', required=True)
    ap.add_argument('--fast', action='store_true', help='merge configs/ams/fast.yaml overrides')
    ap.add_argument('--allow-partial', action='store_true',
                    help='summarize the valid fits only, into <tables_root>/partial/')
    ap.add_argument('--output-root', help='override output_root (where the fits are)')
    ap.add_argument('--tables-root', help='override tables_root')
    args = ap.parse_args(argv)

    import pandas as pd
    from causal_embedding.utils import ams_config as ac
    from causal_embedding.utils.config import config_hash
    from causal_embedding.utils.provenance import utc_now
    cfg = ac.load_experiment(args.config, fast=args.fast)
    root = ac.output_root(cfg, args.output_root)
    records, problems, ignored, skipped, checks = collect(cfg, root)
    n_expected = len(records) + sum(len(v) for v in problems.values())
    for n, m, r, why in skipped:
        print(f"not in grid: n={n} {m} x {r} ({why})")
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

    reps = pd.DataFrame(rep_rows(cfg, records))
    summary = summarize(cfg, reps)
    # gate: a b net no better than the zero field makes original_ism ~ baptista and
    # ref_sasaki_nn ~ its stage 2 with the bare reference; flag it next to the tables
    gate = []
    if 'b_score_mse_median' in summary:
        bad = summary[summary['b_score_mse_median'] >= 1.0]
        gate = [f"n={r.n} {r.method} x {r.reference}: median b_score_mse "
                f"{r.b_score_mse_median:.3f} >= 1" for r in bad.itertuples()]
        for line in gate:
            print(f"WARNING (b_hat gate): {line} (b_hat, from the b net / propensity / "
                  f"regression, is no better than 0: comparisons that rely on it measure "
                  f"its training failure, not the method)", file=sys.stderr)
    pairs = paired(cfg, reps)
    out_dir = ac.tables_root(cfg, args.tables_root)
    if partial:
        out_dir = out_dir / 'partial'
        for df in (reps, summary, pairs):
            if len(df):
                df.insert(0, 'partial', True)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = cfg['experiment']
    reps = reps.sort_values(['n', 'method', 'reference', 'seed']).reset_index(drop=True)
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
    gits = sorted({f"{r['git']['commit']}{'+dirty' if r['git']['dirty'] else ''}"
                   for r in records})
    meta = dict(experiment=name, config_file=args.config, fast=args.fast, partial=partial,
                written=utc_now(), config_hash=config_hash(cfg), resolved_config=cfg,
                output_root=_rel(root), n_fits=len(records), n_expected=n_expected,
                fit_hashes=sorted({(r['method'], r['n'], r['fit_hash']) for r in records}),
                git_revisions=gits, files_written=written, validation_checks=checks,
                b_hat_gate_warnings=gate,
                total_fit_runtime_sec=round(sum(r['runtime_sec'] for r in records), 1))
    ac.write_json_atomic(out_dir / f'{name}.json', meta)
    with pd.option_context('display.width', 200, 'display.max_columns', 12):
        cols = [c for c in ('n', 'reference', 'method', 'n_reps', 'alpha_cos2_median',
                            'score_mse_median', 'att_rmse_AIPW', 'runtime_median_sec')
                if c in summary]
        print(summary[cols].to_string(index=False))
    print(f"wrote {_rel(out_dir / name)}.csv ({len(summary)} rows), _reps.csv ({len(reps)} rows)"
          + (f", _paired.csv ({len(pairs)} rows)" if len(pairs) else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
