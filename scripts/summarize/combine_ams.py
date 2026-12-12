"""Stack validated AMS summaries of several experiments into one table (dimension sweep).

    python scripts/summarize/combine_ams.py --name dimension \
        --config configs/ams/paper/main.yaml configs/ams/paper/dimension_p50.yaml \
                 configs/ams/paper/dimension_p100.yaml

Reads <tables_root>/<experiment>.csv and _reps.csv written by summarize_ams.py for each
config (never partial tables), checks that the configs differ only in dgp.p and the
experiment name, and writes <tables_root>/<name>.csv and <name>_reps.csv sorted by
(p, n, reference, method) plus <name>.json listing the sources.
"""

import argparse
import copy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))


def _strip(cfg):
    c = copy.deepcopy(cfg)
    for k in ('experiment', 'output_root', 'tables_root', 'summary', 'runtime'):
        c.pop(k, None)
    c['dgp'].pop('p', None)
    return c


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--config', nargs='+', required=True)
    ap.add_argument('--name', default='dimension')
    ap.add_argument('--fast', action='store_true', help='combine the --fast tables')
    args = ap.parse_args(argv)

    import pandas as pd
    from causal_embedding.utils import ams_config as ac
    from causal_embedding.utils.provenance import utc_now
    cfgs = [ac.load_experiment(c, fast=args.fast) for c in args.config]
    ref = _strip(cfgs[0])
    for path, cfg in zip(args.config[1:], cfgs[1:]):
        if _strip(cfg) != ref:
            sys.exit(f"{path} differs from {args.config[0]} in more than dgp.p")
    roots = {str(ac.tables_root(c)) for c in cfgs}
    if len(roots) != 1:
        sys.exit(f"configs write to different tables_root: {sorted(roots)}")
    out_dir = Path(roots.pop())
    summ, reps, sources = [], [], []
    for path, cfg in zip(args.config, cfgs):
        name = cfg['experiment']
        f = out_dir / f'{name}.csv'
        if not f.exists():
            sys.exit(f"{f} missing: run python scripts/summarize/summarize_ams.py "
                     f"--config {path}" + (' --fast' if args.fast else ''))
        summ.append(pd.read_csv(f))
        reps.append(pd.read_csv(out_dir / f'{name}_reps.csv'))
        sources.append(dict(config=path, experiment=name, p=int(summ[-1]['p'].iloc[0]),
                            table=str(f)))
    ps = [s['p'] for s in sources]
    if len(set(ps)) != len(ps):
        sys.exit(f"duplicate p across configs: {ps}")
    key = ['p', 'n', 'reference', 'method']
    S = pd.concat(summ, ignore_index=True)
    order = {m: i for i, m in enumerate(dict.fromkeys(S['method']))}
    rorder = {r: i for i, r in enumerate(dict.fromkeys(S['reference']))}
    S = S.assign(_m=S['method'].map(order), _r=S['reference'].map(rorder)) \
        .sort_values(['p', 'n', '_r', '_m']).drop(columns=['_m', '_r'])
    R = pd.concat(reps, ignore_index=True).sort_values(key + ['seed'])
    ac.write_atomic(out_dir / f'{args.name}.csv', S.to_csv(index=False))
    ac.write_atomic(out_dir / f'{args.name}_reps.csv', R.to_csv(index=False))
    ac.write_json_atomic(out_dir / f'{args.name}.json',
                         dict(name=args.name, written=utc_now(), sources=sources,
                              n_rows=len(S), n_rep_rows=len(R)))
    print(f"wrote {out_dir / args.name}.csv ({len(S)} rows, p = {sorted(ps)})")
    return 0


if __name__ == '__main__':
    sys.exit(main())
