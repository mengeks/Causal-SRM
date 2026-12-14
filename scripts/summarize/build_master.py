"""Validate every experiment of a suite and build the round-2 master results.

    python scripts/summarize/build_master.py --suite configs/ams/paper/suite.yaml
    python scripts/summarize/build_master.py --suite configs/ams/paper/suite.yaml --fast
    python scripts/summarize/build_master.py --suite configs/ams/paper/suite.yaml \
        --allow-partial                      # exploratory, clearly labelled partial tables

The suite YAML lists the experiment configs (``configs: [<path>, ...]``, paths relative
to the suite file's folder or to the repository; ``ams_config.load_suite``). Each config is
validated exactly as by summarize_ams.py (``summarize_ams.collect``: fit hashes
recomputed, metadata.json, cohort / V_ext checksums); a (fit_hash, seed) reached from
several configs must have identical content. Missing or incompatible fits stop the
script (exit 2) with the commands that produce them, unless --allow-partial.

Outputs in <tables_root>/round2/ (tables_root of the configs, which must agree; with
--fast the fast tables_root; with --allow-partial in round2/partial/ with a 'partial'
column):
  master_results.csv      one row per unique (fit_hash, seed): fit_hash, data_hash,
                          method (base), labels (every label of the suite that maps to the
                          fit), experiments, p, gamma (and any other swept DGP parameter),
                          n, reference (label, 'none' if reference-free), seed, w_init,
                          w_epoch_scale, w_projection (from the resolved settings), every
                          scalar metric and scalar info diagnostic, ref_r_mse, runtime_sec.
                          original_ism fits with matrix_* metrics add a derived row with
                          method 'original_ism:matrix' (labels suffixed ':matrix') whose
                          metrics are the matrix_* metrics under the plain names. ATT
                          benchmark fits are rows with method '_att_benchmarks'.
  master_membership.csv   (experiment, label, method, fit_hash, seed, reference): which
                          master rows each experiment's tables use, under which label
  master_settings.json    fit_hash -> resolved metadata (the setting's metadata.json)
  master_histories.jsonl  one line per (fit_hash, seed): the w/b/s training histories
  master.json             provenance: configs, git revisions, counts, validation checks
  <experiment>_summary.csv, <experiment>_paired.csv
                          per config, computed from the master rows with the statistics
                          of summarize_ams.py (summarize / paired)
  training_ablation_summary.csv
                          for the training ablation (experiment training_ablation, also
                          with --fast: training_ablation_fast_summary.csv; its per-label
                          table is <experiment>_labels_summary.csv instead): one
                          row per (p, n, reference, method, w_init, w_epoch_scale,
                          w_projection) with n_reps, frac_w_learned (w_score_mse < 1) and
                          median / mean / MCSE / non-missing count (<m>_n) of
                          w_init_alpha_cos2, w_final_alpha_cos2, alpha_cos2, beta_cos2,
                          w_score_mse, w_selected_epoch, w_epochs_run (fits shared by
                          several labels count once)
"""

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(HERE))

import summarize_ams as sa      # noqa: E402

#: identifier columns of master_results.csv (DGP point columns are inserted after
#: 'experiments')
ID_COLS = ['fit_hash', 'data_hash', 'method', 'labels', 'experiments']
VARIANT_COLS = ('w_init', 'w_epoch_scale', 'w_projection')
#: first metric columns of the master (the rest follow sorted)
FIRST_METRICS = ('alpha_cos2', 'beta_cos2', 'beta_cos2_top2', 'h_norm_err', 'score_mse',
                 'eigengap', 'h_matrix_alpha_cos2', 'att_learned_OR_err',
                 'att_learned_IPW_err', 'att_learned_AIPW_err')
ABLATION_EXPERIMENT = 'training_ablation'
ABLATION_METRICS = ('w_init_alpha_cos2', 'w_final_alpha_cos2', 'alpha_cos2', 'beta_cos2',
                    'w_score_mse', 'w_selected_epoch', 'w_epochs_run')


# ---------------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------------

def ablation_experiment(name):
    return name[:-5] if name.endswith('_fast') else name


# ---------------------------------------------------------------------------
# Master construction (pure: validated records in, DataFrames out)
# ---------------------------------------------------------------------------

def variant_columns(meta):
    """w_init, w_epoch_scale, w_projection from a fit's resolved settings (None for a
    method without a W net)."""
    w = ((meta or {}).get('settings') or {}).get('w_net')
    if not isinstance(w, dict):
        return dict.fromkeys(VARIANT_COLS)
    return dict(w_init=w.get('init'), w_epoch_scale=w.get('epoch_scale'),
                w_projection=w.get('projection'))


def _content(rec):
    return {k: v for k, v in rec.items() if not k.startswith('_')}


def build_master(records, sweep=()):
    """(master, membership, settings, histories) from validated records of every
    experiment (records carry _experiment, _label, _reference_label, _meta, _dgp).

    master: one row per (fit_hash, seed, method) (method = base, or
    'original_ism:matrix' for the derived rows); membership: one row per (experiment,
    label, fit) with method the master row's method; settings: fit_hash -> metadata;
    histories: list of dicts (fit_hash, seed, method, <p>_history_<x>: list)."""
    import pandas as pd
    sweep = [k for k in sweep if k not in ('p', 'gamma', 'n')]
    fits = OrderedDict()          # (fit_hash, seed) -> dict(rec, labels, experiments, refs)
    member = []
    for rec in records:
        fk = (rec['fit_hash'], rec['seed'])
        ref = rec.get('_reference_label') or 'none'
        if fk not in fits:
            fits[fk] = dict(rec=rec, labels=[], experiments=[], refs=[])
        else:
            old = fits[fk]['rec']
            if _content(old) != _content(rec):
                raise ValueError(f"fit {fk[0]} replicate {fk[1]}: two configs reached "
                                 f"different contents for the same (fit_hash, seed)")
        f = fits[fk]
        for lst, v in ((f['labels'], rec['_label']), (f['experiments'], rec['_experiment']),
                       (f['refs'], ref)):
            if v not in lst:
                lst.append(v)
        member.append(dict(experiment=rec['_experiment'], label=rec['_label'],
                           method=rec['method'], fit_hash=rec['fit_hash'], seed=rec['seed'],
                           reference=ref))
    by_fit = OrderedDict()
    for m in member:
        by_fit.setdefault((m['fit_hash'], m['seed']), []).append(m)
    rows, settings, histories, extra_member = [], {}, [], []
    metric_keys = OrderedDict()
    for (fh, seed), f in fits.items():
        rec = f['rec']
        settings[fh] = rec.get('_meta')
        hist = {k: v for k, v in (rec.get('info') or {}).items()
                if '_history_' in k and isinstance(v, list)}
        if hist:
            histories.append(dict(fit_hash=fh, seed=seed, method=rec['method'], **hist))
        mrec = sa.matrix_record(rec)
        for r in [rec] + ([mrec] if mrec is not None else []):
            for k, v in (r.get('metrics') or {}).items():
                if sa._is_scalar(v):
                    metric_keys[k] = None
            flat = sa.flat_record(r, sweep)
            matrix = r is not rec
            sfx = sa.MATRIX_SUFFIX if matrix else ''
            row = dict(fit_hash=fh, data_hash=rec['data_hash'], method=r['method'],
                       labels=';'.join(lab + sfx for lab in f['labels']),
                       experiments=';'.join(f['experiments']),
                       reference=';'.join(f['refs']), seed=seed,
                       **variant_columns(rec.get('_meta')))
            row.update({k: v for k, v in flat.items() if k not in row})
            rows.append(row)
            if matrix:
                extra_member += [dict(m, label=m['label'] + sfx, method=r['method'])
                                 for m in by_fit[(fh, seed)]]
    master = pd.DataFrame(rows)
    membership = pd.DataFrame(member + extra_member,
                              columns=['experiment', 'label', 'method', 'fit_hash', 'seed',
                                       'reference'])
    if len(master):
        dcols = ['p', 'gamma'] + list(sweep) + ['n', 'reference', 'seed']
        mets = [c for c in FIRST_METRICS if c in metric_keys]
        mets += sorted(c for c in metric_keys if c not in mets)
        tail = ['ref_r_mse', 'runtime_sec']
        head = ID_COLS + dcols + list(VARIANT_COLS) + mets
        infos = sorted(c for c in master if c not in head and c not in tail)
        cols = list(dict.fromkeys(c for c in head + infos + tail if c in master))
        master = master[cols]
    return master, membership, settings, histories


def experiment_flat(master, membership, experiment):
    """Flat rows of one experiment (master rows joined with its membership: one row per
    (label, fit, seed), with columns 'label' and 'reference')."""
    mem = membership[membership['experiment'] == experiment]
    m = master.drop(columns=['reference', 'labels', 'experiments'])
    return mem[['label', 'method', 'fit_hash', 'seed', 'reference']].merge(
        m, on=['fit_hash', 'seed', 'method'], how='left', validate='many_to_one')


def experiment_tables(master, membership, cfg):
    """(reps, summary, paired) of one experiment computed from the master rows."""
    sweep = sa.sweep_keys(cfg)
    flat = experiment_flat(master, membership, cfg['experiment'])
    reps = sa.rep_frame(flat, cfg['experiment'], sweep)
    g = cfg['grid']
    summary = sa.summarize(reps, cfg['experiment'], g['references'], sa.labels_of(cfg),
                           sweep)
    comps = (cfg.get('summary') or {}).get('comparisons') or []
    pairs = sa.paired(reps, comps, cfg['experiment'], g['references'], sweep)
    return reps, summary, pairs


def ablation_summary(master, membership, experiment, sweep=('p',)):
    """Training-ablation table: one row per (sweep point, n, reference, method,
    w_init, w_epoch_scale, w_projection) over the experiment's unique fits."""
    import pandas as pd
    mem = membership[membership['experiment'] == experiment]
    labels = mem.groupby(['fit_hash', 'method'])['label'].agg(
        lambda s: ';'.join(dict.fromkeys(s))).reset_index()
    fits = mem.drop_duplicates(['fit_hash', 'seed', 'method'])[
        ['fit_hash', 'seed', 'method', 'reference']]
    m = master.drop(columns=['reference', 'labels', 'experiments'])
    df = fits.merge(m, on=['fit_hash', 'seed', 'method'], how='left', validate='one_to_one')
    df = df[df['method'] != sa.ATT_BENCH]
    df = df.merge(labels, on=['fit_hash', 'method'], how='left')
    by = sa.point_cols(sweep) + ['n', 'reference', 'method'] + list(VARIANT_COLS)
    for c in by:
        if c not in df:
            df[c] = None
    out = []
    for keys_, g in df.groupby(by, dropna=False, sort=False):
        row = dict(zip(by, keys_), n_reps=len(g),
                   labels=';'.join(dict.fromkeys(';'.join(g['label']).split(';'))))
        w = pd.to_numeric(g.get('w_score_mse'), errors='coerce').dropna() \
            if 'w_score_mse' in g else pd.Series(dtype=float)
        row['frac_w_learned'] = float((w < 1.0).mean()) if len(w) else float('nan')
        for c in ABLATION_METRICS:
            x = pd.to_numeric(g[c], errors='coerce') if c in g else pd.Series(dtype=float)
            row[f'{c}_median'] = sa._q(x, 0.5) if len(x) else float('nan')
            row[f'{c}_mean'], row[f'{c}_mcse'] = sa.mean_mcse(x)
            row[f'{c}_n'] = int(x.notna().sum())     # non-missing count behind the stats
        out.append(row)
    res = pd.DataFrame(out)
    if len(res):
        res = res.sort_values(by, kind='mergesort', na_position='first').reset_index(drop=True)
    return res


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--suite', required=True)
    ap.add_argument('--fast', action='store_true', help='merge configs/ams/fast.yaml overrides')
    ap.add_argument('--allow-partial', action='store_true',
                    help='build from the valid fits only, into <tables_root>/round2/partial/')
    ap.add_argument('--output-root', help='override output_root (where the fits are)')
    ap.add_argument('--tables-root', help='override tables_root')
    args = ap.parse_args(argv)

    import pandas as pd
    from causal_embedding.utils import ams_config as ac
    from causal_embedding.utils.config import config_hash
    from causal_embedding.utils.provenance import git_revision, utc_now
    try:
        suite = ac.load_suite(args.suite, fast=args.fast)   # unique experiment names
    except (ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    paths = [str(p) for p, _ in suite]
    cfgs = [c for _, c in suite]
    troots = {str(ac.tables_root(c, args.tables_root)) for c in cfgs}
    if len(troots) != 1:
        print(f"ERROR: the suite's configs write to different tables_root: {sorted(troots)}",
              file=sys.stderr)
        return 2
    records, failed, cfg_info = [], [], []
    for path, cfg in zip(paths, cfgs):
        root = ac.output_root(cfg, args.output_root)
        recs, problems, ignored, skipped, checks = sa.collect(cfg, root)
        n_bad = sum(len(v) for v in problems.values())
        if problems:
            failed.append((cfg['experiment'], n_bad, len(recs) + n_bad,
                           sa.report_problems(cfg, problems, sa._rel(path), args.fast)))
        for r in recs:
            r['_experiment'] = cfg['experiment']
        records += recs
        cfg_info.append(dict(config=sa._rel(path), experiment=cfg['experiment'],
                             config_hash=config_hash(cfg), output_root=sa._rel(root),
                             n_label_fits=len(recs), n_problems=n_bad,
                             n_skipped_pairs=len(skipped), validation_checks=checks,
                             ignored_setting_folders=sum(ignored.values())))
    partial = False
    if failed:
        msg = '\n'.join(f"experiment {e}: {b} of {t} expected fits missing or "
                        f"incompatible:\n{m}" for e, b, t, m in failed)
        if not args.allow_partial:
            print(f"ERROR: {msg}\nNothing was written. Run the commands above, or pass "
                  f"--allow-partial for labelled exploratory tables.", file=sys.stderr)
            return 2
        print(f"WARNING: partial master:\n{msg}", file=sys.stderr)
        partial = True
    if not records:
        print("ERROR: no valid fits", file=sys.stderr)
        return 2

    sweep = list(dict.fromkeys(k for c in cfgs for k in sa.sweep_keys(c)))
    try:
        master, membership, settings, histories = build_master(records, sweep)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    out_dir = Path(troots.pop()) / 'round2'
    if partial:
        out_dir = out_dir / 'partial'
    out_dir.mkdir(parents=True, exist_ok=True)

    def write_csv(name, df):
        if partial and len(df):
            df = df.copy()
            df.insert(0, 'partial', True)
        ac.write_atomic(out_dir / name, df.to_csv(index=False))
        written.append(name)

    written = []
    write_csv('master_results.csv', master)
    write_csv('master_membership.csv', membership)
    ac.write_json_atomic(out_dir / 'master_settings.json', settings)
    written.append('master_settings.json')
    ac.write_atomic(out_dir / 'master_histories.jsonl',
                    ''.join(json.dumps(h, sort_keys=True) + '\n' for h in histories))
    written.append('master_histories.jsonl')
    per_exp = {}
    for cfg in cfgs:
        name = cfg['experiment']
        reps, summary, pairs = experiment_tables(master, membership, cfg)
        ablation = ablation_experiment(name) == ABLATION_EXPERIMENT
        # the training ablation's <name>_summary.csv is the W-net table (brief 3.2); its
        # per-label table (the same statistics as every other experiment) is renamed
        write_csv(f"{name}_{'labels_' if ablation else ''}summary.csv", summary)
        ppath = out_dir / f'{name}_paired.csv'
        if len(pairs):
            write_csv(ppath.name, pairs)
        elif ppath.exists():
            ppath.unlink()
        miss = sa.missing_comparisons(reps, (cfg.get('summary') or {}).get('comparisons'))
        for c in miss:
            print(f"note: {name}: comparison {c['a']} - {c['b']} has no rows")
        per_exp[name] = dict(n_summary_rows=len(summary), n_paired_rows=len(pairs),
                             n_rep_rows=len(reps), comparisons_without_rows=miss,
                             b_hat_gate_warnings=sa.gate_warnings(summary,
                                                                  sa.sweep_keys(cfg)))
        if ablation:
            ab = ablation_summary(master, membership, name, sa.sweep_keys(cfg))
            write_csv(f'{name}_summary.csv', ab)
            per_exp[name]['n_ablation_summary_rows'] = len(ab)
    fits = master[~master['method'].str.endswith(sa.MATRIX_SUFFIX)]
    gits = sorted({f"{r['git']['commit']}{'+dirty' if r['git']['dirty'] else ''}"
                   for r in records})
    written.append('master.json')
    prov = dict(suite=sa._rel(args.suite), fast=args.fast, partial=partial,
                written=utc_now(), summarizer_git=git_revision(REPO), configs=cfg_info,
                n_master_rows=len(master), n_unique_fits=len(fits),
                n_unique_settings=int(fits['fit_hash'].nunique()),
                n_derived_matrix_rows=int(len(master) - len(fits)),
                n_label_fits=len(records), fit_git_revisions=gits,
                total_fit_runtime_sec=round(float(
                    pd.to_numeric(fits['runtime_sec'], errors='coerce').sum()), 1),
                experiments=per_exp, files_written=written)
    ac.write_json_atomic(out_dir / 'master.json', prov)
    print(f"wrote {sa._rel(out_dir)}/master_results.csv ({len(master)} rows: "
          f"{len(fits)} fits + {len(master) - len(fits)} matrix readouts) and "
          f"{len(cfgs)} experiment table(s)")
    return 0


if __name__ == '__main__':
    sys.exit(main())
