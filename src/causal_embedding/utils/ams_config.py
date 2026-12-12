"""AMS experiment configuration, job grid, hashes and storage layout.

``utils/config.py`` (``load_yaml``, ``deep_merge``, ``config_hash``) is reused as is; this
module adds what the AMS experiments need on top of it and is shared by
``scripts/run/run_ams.py``, ``scripts/summarize/summarize_ams.py`` and the tests:

Resolution  ``load_experiment(path)``: a YAML file may name a ``base`` file (relative to
            its own folder); the chain is resolved with ``deep_merge`` (later wins, lists
            are replaced). ``fast=True`` merges the overrides of ``configs/ams/fast.yaml``
            on top and appends ``_fast`` to the experiment name. Top-level keys starting
            with ``_`` are YAML anchors only and are dropped.

Grid        ``expand_grid(cfg)``: sample size (outermost) x reference x method x seed, in
            config order. Reference-free methods (``ams_registry.uses_reference``) appear
            once per cohort with reference None; incompatible (method, reference) pairs
            (``ams_registry.compatible``) are dropped and reported.

Hashes      data_hash  resolved DGP (incl. n, without n_ext: the labelled cohort does not
                       depend on n_ext) + cohort version + RNG scheme
            ext_hash   only the DGP parameters V_ext depends on (EXT_DGP_KEYS: p,
                       mix_mean, mix_var, direction_seed, n_ext) + cohort version + RNG
            fit_hash   method + version + resolved settings + data_hash + target dim k
                       + evaluation settings/version + resolved reference (only if the
                       method uses one) + ext_hash (only if that reference is fitted on
                       V_ext) + fit RNG scheme
            None of them contains the sweep grid, seeds, n_reps or output paths.

Layout      <root>/<dgp>/n_<n>/data/<data_hash>/rep_<seed>.{npz,json}     cohorts (git-ignored)
            <root>/<dgp>/external/data/<ext_hash>/rep_<seed>.{npz,json}   V_ext   (git-ignored)
            <root>/<dgp>/n_<n>/fit/<method>/<fit_hash>/rep_<seed>.json    fits
            <root>/<dgp>/n_<n>/fit/_att_benchmarks/<hash>/rep_<seed>.json ATT benchmarks
            <root>/<dgp>/runs/<utc>_<experiment>.json                     run manifests
            each <hash>/ folder also holds metadata.json (resolved settings).
"""

import hashlib
import json
import os
from pathlib import Path
from typing import NamedTuple, Optional

from causal_embedding.utils.config import config_hash, deep_merge, load_yaml

REPO = Path(__file__).resolve().parents[3]
AMS_CONFIG_DIR = REPO / 'configs' / 'ams'
DEFAULT_CONFIG = AMS_CONFIG_DIR / 'default.yaml'
FAST_CONFIG = AMS_CONFIG_DIR / 'fast.yaml'

COHORT_VERSION = 1
ATT_BENCH_VERSION = 1
#: version of run_ams.evaluate_fit's metric set (part of every fit hash, so fit files
#: written by an older evaluation are never mixed with new ones).
#: v2: h_norm_err, beta_cos2_top2, eigengap NaN where not comparable.
EVAL_VERSION = 2
#: DGP parameters the external sample V_ext = Q Z_ext depends on (ams_dgp.simulate_ams:
#: Q from (p, direction_seed), Z_ext from (n_ext, p, mix_mean, mix_var), seed stream
#: rep + 424242). Treatment, outcome and n parameters do not enter.
EXT_DGP_KEYS = ('name', 'p', 'mix_mean', 'mix_var', 'direction_seed', 'n_ext')
ATT_BENCH_DIR = '_att_benchmarks'

RNG_COHORT = ('ams_dgp.simulate_ams(dgp, seed=rep): labelled data numpy default_rng(rep); '
              'V_ext default_rng(rep + 424242); directions default_rng(direction_seed)')
RNG_FIT = ('reference fit seed = rep; method fit seed = rep (networks add '
           'ams_estimators.SEED_OFFSET[role]); global seeds set_seed(rep) before every fit; '
           'ATT cross-fitting folds seed = rep')

#: keys of the fast overrides that would change which settings exist (not allowed in fast.yaml)
_FAST_FORBIDDEN = ('base', 'experiment')


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

def _resolve_path(path, rel_to=None):
    path = Path(path)
    if path.is_absolute():
        return path
    if rel_to is not None and (Path(rel_to) / path).exists():
        return Path(rel_to) / path
    if path.exists():
        return path.resolve()
    return REPO / path


def _load_chain(path, seen=()):
    path = _resolve_path(path).resolve()
    if path in seen:
        raise ValueError(f"circular 'base' chain: {[str(p) for p in seen + (path,)]}")
    spec = load_yaml(path)
    base = spec.pop('base', None)
    if base is None:
        out = spec
    else:
        out = deep_merge(_load_chain(_resolve_path(base, path.parent), seen + (path,)), spec)
    out.setdefault('experiment', path.stem)
    return out


def _strip_private(cfg):
    return {k: v for k, v in cfg.items() if not str(k).startswith('_')}


def fast_overrides():
    """Overrides of configs/ams/fast.yaml (without its base chain)."""
    spec = load_yaml(FAST_CONFIG)
    return {k: v for k, v in _strip_private(spec).items() if k not in _FAST_FORBIDDEN}


def load_experiment(path, fast=False):
    """Resolved experiment config (dict). See the module docstring."""
    explicit = load_yaml(_resolve_path(path)).get('experiment')
    cfg = _load_chain(path)
    if explicit is None:            # the experiment name is the file's own, not the base's
        cfg['experiment'] = Path(path).stem
    if fast:
        cfg = deep_merge(cfg, fast_overrides())
        if not cfg['experiment'].endswith('_fast'):
            cfg['experiment'] += '_fast'
    # JSON round trip: plain dicts/lists without the aliasing that YAML anchors create
    # (two methods sharing one '*w_net' object must not change together).
    cfg = json.loads(json.dumps(_strip_private(cfg)))
    for key in ('dgp', 'grid', 'methods', 'references', 'evaluation'):
        if key not in cfg:
            raise ValueError(f"{path}: resolved config has no {key!r} section "
                             f"(does it have 'base: ../default.yaml'?)")
    return cfg


def seeds(cfg):
    """Replicate ids of the grid: ``grid.seeds`` (list) or ``seed_start`` + ``n_reps``."""
    g = cfg['grid']
    if g.get('seeds') is not None:
        return [int(s) for s in g['seeds']]
    start = int(g.get('seed_start', 1))
    return list(range(start, start + int(g['n_reps'])))


def output_root(cfg, override=None):
    return _resolve_path(override or cfg.get('output_root', 'outputs/ams'))


def tables_root(cfg, override=None):
    return _resolve_path(override or cfg.get('tables_root', 'outputs/tables/ams'))


# ---------------------------------------------------------------------------
# DGP and hashes
# ---------------------------------------------------------------------------

def resolved_dgp(cfg, n):
    """Full DGP parameters (ams_dgp.DEFAULTS merged with cfg['dgp'], n from the grid)."""
    from causal_embedding.simulations import ams_dgp
    d = dict(cfg['dgp'])
    name = d.pop('name', ams_dgp.DGP_NAME)
    if name != ams_dgp.DGP_NAME:
        raise ValueError(f"unknown AMS DGP {name!r}; implemented: {ams_dgp.DGP_NAME!r}")
    unknown = set(d) - set(ams_dgp.DEFAULTS)
    if unknown:
        raise ValueError(f"dgp: unknown parameters {sorted(unknown)}; "
                         f"allowed: {sorted(ams_dgp.DEFAULTS)}")
    out = {**ams_dgp.DEFAULTS, **d, 'n': int(n)}
    return {'name': name, **out}


def data_hash(dgp):
    """Identity of the labelled cohort (X, A, Y, ...): the resolved DGP without n_ext."""
    return config_hash({'dgp': {k: v for k, v in dgp.items() if k != 'n_ext'},
                        'cohort_version': COHORT_VERSION, 'rng': RNG_COHORT})


def ext_dgp(dgp):
    """The DGP parameters V_ext depends on (EXT_DGP_KEYS)."""
    return {k: dgp[k] for k in EXT_DGP_KEYS if k in dgp}


def ext_hash(dgp):
    """Identity of the external sample V_ext (depends on EXT_DGP_KEYS only)."""
    return config_hash({'dgp': ext_dgp(dgp), 'cohort_version': COHORT_VERSION,
                        'rng': RNG_COHORT, 'part': 'V_ext'})


def target_k(cfg):
    return int(resolved_dgp(cfg, 1)['k'])


def evaluation_settings(cfg):
    """Evaluation settings that enter the fit hash (ATT learners, stored eigenvectors)."""
    ev = cfg['evaluation']
    return {'att': {k: v for k, v in ev['att'].items() if k != 'full_learners'},
            'n_store_eigvecs': int(ev.get('n_store_eigvecs', 2)),
            'version': EVAL_VERSION}


def att_bench_settings(cfg):
    ev = cfg['evaluation']
    return {'att': ev['att'], 'version': ATT_BENCH_VERSION}


class FitKey(NamedTuple):
    n: int
    method: str
    reference: Optional[str]        # reference label (None for reference-free methods)
    fit_hash: str
    data_hash: str
    meta: dict                      # resolved settings (content of metadata.json)


def fit_key(cfg, n, method, ref_label):
    """Identity of one (n, method, reference) setting."""
    from causal_embedding.models import ams_registry as reg
    dgp = resolved_dgp(cfg, n)
    dh = data_hash(dgp)
    settings = reg.resolve(method, (cfg['methods'] or {}).get(method) or {})
    ref, eh = None, None
    if reg.uses_reference(method):
        if ref_label is None:
            raise ValueError(f"method {method!r} needs a reference")
        if ref_label not in cfg['references']:
            raise ValueError(f"reference {ref_label!r} is not defined in 'references' "
                             f"(defined: {sorted(cfg['references'])})")
        ref = reg.resolve_reference(cfg['references'][ref_label])
        if reg.needs_external_sample(ref):
            eh = ext_hash(dgp)
    else:
        ref_label = None
    ident = {'method': method, 'version': reg.method_version(method), 'settings': settings,
             'data_hash': dh, 'k': int(dgp['k']), 'evaluation': evaluation_settings(cfg),
             'reference': ref, 'rng': RNG_FIT}
    if eh is not None:              # only fits whose reference is estimated from V_ext
        ident['ext_hash'] = eh
    h = config_hash(ident)
    meta = {'fit_hash': h, **ident,
            'reference_name': None if ref is None else reg.reference_name(ref),
            'dgp': dgp}
    return FitKey(int(n), method, ref_label, h, dh, meta)


def att_bench_key(cfg, n):
    dgp = resolved_dgp(cfg, n)
    dh = data_hash(dgp)
    ident = {'att_benchmarks': att_bench_settings(cfg), 'data_hash': dh, 'rng': RNG_FIT}
    h = config_hash(ident)
    return FitKey(int(n), ATT_BENCH_DIR, None, h, dh, {'fit_hash': h, **ident, 'dgp': dgp})


def expand_grid(cfg, sample_sizes=None, methods=None, references=None):
    """(keys, skipped): FitKeys of the grid (optionally filtered) and dropped pairs.

    ``references`` filter: labels; 'none' selects the reference-free methods. Without a
    reference filter every reference-free method is included once per sample size.
    ATT benchmark keys (``evaluation.att_benchmarks``) are included unless a method or
    reference filter is given.
    """
    from causal_embedding.models import ams_registry as reg
    g = cfg['grid']
    ns = [int(n) for n in g['sample_sizes']]
    for flt, allowed, what in ((sample_sizes, ns, 'sample size'), (methods, g['methods'], 'method'),
                               (references, list(g['references']) + ['none'], 'reference')):
        bad = [x for x in (flt or []) if x not in allowed]
        if bad:
            raise ValueError(f"{what} filter {bad} is not in the config grid {allowed}")
    keys, skipped = [], []
    for n in ns:
        if sample_sizes and n not in sample_sizes:
            continue
        if cfg['evaluation'].get('att_benchmarks', True) and not methods and not references:
            keys.append(att_bench_key(cfg, n))
        for ref_label in g['references']:
            if references and ref_label not in references:
                continue
            for m in g['methods']:
                if methods and m not in methods:
                    continue
                if not reg.uses_reference(m):
                    continue
                k = fit_key(cfg, n, m, ref_label)
                ok, why = reg.compatible(m, k.meta['settings'], k.meta['reference'])
                if ok:
                    keys.append(k)
                else:
                    skipped.append((n, m, ref_label, why))
        if references and 'none' not in references:
            continue
        for m in g['methods']:
            if (methods and m not in methods) or reg.uses_reference(m):
                continue
            keys.append(fit_key(cfg, n, m, None))
    return keys, skipped


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def dgp_dir(root, dgp):
    return Path(root) / dgp['name']


def cohort_paths(root, dgp, seed):
    d = dgp_dir(root, dgp) / f"n_{dgp['n']}" / 'data' / data_hash(dgp)
    return d / f'rep_{seed}.npz', d / f'rep_{seed}.json'


def ext_paths(root, dgp, seed):
    d = dgp_dir(root, dgp) / 'external' / 'data' / ext_hash(dgp)
    return d / f'rep_{seed}.npz', d / f'rep_{seed}.json'


def fit_dir(root, cfg, key):
    dgp = resolved_dgp(cfg, key.n)
    return dgp_dir(root, dgp) / f'n_{key.n}' / 'fit' / key.method / key.fit_hash


def fit_path(root, cfg, key, seed):
    return fit_dir(root, cfg, key) / f'rep_{seed}.json'


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _json_default(o):
    import numpy as np
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def dumps(obj):
    """Canonical JSON (sorted keys) so rewritten identical content is byte-identical."""
    return json.dumps(obj, sort_keys=True, indent=1, default=_json_default)


def write_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def write_json_atomic(path, obj):
    write_atomic(path, dumps(obj))


def save_npz_atomic(path, arrays):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def array_checksum(arrays):
    """sha256 over (name, dtype, shape, bytes) of each array, in sorted name order."""
    import numpy as np
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode())
        h.update(a.dtype.str.encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def ensure_metadata(directory, meta):
    """Write <directory>/metadata.json, or check that the existing one is identical."""
    path = Path(directory) / 'metadata.json'
    text = dumps(meta)
    if path.exists():
        if path.read_text() != text:
            raise RuntimeError(
                f"{path} exists with different settings for the same hash: the code or the "
                f"hashing changed without a version bump. Inspect it, bump the method "
                f"version, or move the folder away.")
        return
    write_atomic(path, text)
