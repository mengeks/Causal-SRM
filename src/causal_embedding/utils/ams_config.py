"""AMS experiment configuration, job grid, hashes and storage layout.

``utils/config.py`` (``load_yaml``, ``deep_merge``, ``config_hash``) is reused as is; this
module adds what the AMS experiments need on top of it and is shared by
``scripts/run/run_ams.py``, ``scripts/summarize/summarize_ams.py`` and the tests:

Resolution  ``load_experiment(path)``: a YAML file may name a ``base`` file (relative to
            its own folder); the chain is resolved with ``deep_merge`` (later wins, lists
            are replaced). ``fast=True`` merges the overrides of ``configs/ams/fast.yaml``
            on top and appends ``_fast`` to the experiment name. Top-level keys starting
            with ``_`` are YAML anchors only and are dropped.

DGP sweep   ``grid.dgp: {param: [values], ...}`` sweeps any ams_dgp.DEFAULTS parameter
            except n (Cartesian product, keys in the given order, nested inside sample
            size). ``dgp_points(cfg)`` lists the sweep points (sorted dicts; ``[{}]``
            without a sweep); ``resolved_dgp(cfg, n, point=None)`` is cfg['dgp'] with the
            point merged over it. Hash definitions are unchanged, so a cohort with the
            same parameters has the same data_hash and path with or without a sweep.

Labels      ``grid.methods`` entries are labels: a registered method name or a variant.
            ``method_variants: {label: {method: <base>, settings: {...}}}`` defines
            variants explicitly; ``variant_grid: {<base>: {<dotted.key>: [values]}}``
            generates the Cartesian product with labels ``<base>[<k1>=<v1>,<k2>=<v2>]``
            (``<k>`` = last component of the dotted key, in the given order), appended to
            grid.methods (``method_labels(cfg)``). ``label_spec(cfg, label)`` gives
            (base, overrides); the settings are ``ams_registry.resolve(base,
            deep_merge(cfg['methods'][base], overrides))``. The fit hash, fit_dir,
            metadata.json and rep JSONs use the base method only (never the label), so a
            variant whose resolved settings equal the default shares the plain fit.
            Every override key must exist in the base's resolved settings (typos fail).

Grid        ``expand_grid(cfg, sample_sizes=None, methods=None, references=None, p=None,
            dgp_filter=None, strict=True) -> (keys, skipped)``: sample size (outermost) x
            sweep point x [ATT benchmark key] x reference x label, in config order.
            Reference-free labels (``ams_registry.uses_reference``) appear once per
            (n, point) with reference None; incompatible (method, reference) pairs
            (``ams_registry.compatible``) are dropped and reported as ``Skipped``
            (unpacks as (n, label, reference, why); ``.point`` holds the sweep point).
            ``methods`` filters labels, ``references`` labels ('none' = reference-free),
            ``p`` the covariate dimension, ``dgp_filter`` any {param: [values]}.
            Different labels may map to the same fit_hash (deduplicate by fit_hash).

            ``FitKey(n, point, label, method, reference, fit_hash, data_hash, meta)``:
            method is the base method, meta the content of metadata.json (no label, no
            point: the resolved DGP is meta['dgp']).

Suites      ``load_suite(path, fast=False) -> [(config_path, cfg), ...]``: a suite YAML
            has ``configs: [paths]`` (relative to the suite file, else to the repo);
            experiment names must be unique.
            ``expand_configs(cfgs, **filters) -> [(cfg, keys, skipped), ...]``: per
            config expansion; a filter value must occur in at least one config's grid.
            ``expand_suite(cfgs, skipped=None, **filters) -> (keys, labels)``: keys
            deduplicated by fit_hash (first occurrence kept; identical metadata is
            required) and ``labels = {fit_hash: {(experiment, label), ...}}``. ``cfgs``
            may be cfg dicts or the (config_path, cfg) pairs of load_suite; if
            ``skipped`` is a list, (experiment, Skipped) pairs are appended to it.

Hashes      data_hash  resolved DGP (incl. n, without n_ext: the labelled cohort does not
                       depend on n_ext) + cohort version + RNG scheme
            ext_hash   only the DGP parameters V_ext depends on (EXT_DGP_KEYS: p,
                       mix_mean, mix_var, direction_seed, n_ext) + cohort version + RNG
            fit_hash   base method + version + resolved settings + data_hash + target dim k
                       + evaluation settings/version + resolved reference (only if the
                       method uses one) + ext_hash (only if that reference is fitted on
                       V_ext) + fit RNG scheme
            None of them contains the sweep grid, labels, seeds, n_reps or output paths
            (a sweep point enters only through the resolved DGP).

Layout      <root>/<dgp>/n_<n>/data/<data_hash>/rep_<seed>.{npz,json}     cohorts (git-ignored)
            <root>/<dgp>/external/data/<ext_hash>/rep_<seed>.{npz,json}   V_ext   (git-ignored)
            <root>/<dgp>/n_<n>/fit/<method>/<fit_hash>/rep_<seed>.json    fits
            <root>/<dgp>/n_<n>/fit/_att_benchmarks/<hash>/rep_<seed>.json ATT benchmarks
            <root>/<dgp>/runs/<utc>_<name>_<pid>.json                     run manifests
            (<method> is always the base method; one manifest per run lists its configs)
            each <hash>/ folder also holds metadata.json (resolved settings).
"""

import hashlib
import itertools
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

def dgp_sweep(cfg):
    """``grid.dgp`` as an ordered list of (param, [values]) (empty without a sweep)."""
    from causal_embedding.simulations import ams_dgp
    sweep = (cfg.get('grid') or {}).get('dgp') or {}
    if not isinstance(sweep, dict):
        raise ValueError(f"grid.dgp must be a mapping {{param: [values]}}, got {sweep!r}")
    out = []
    for param, values in sweep.items():
        if param == 'n':
            raise ValueError("grid.dgp cannot sweep n (use grid.sample_sizes)")
        if param not in ams_dgp.DEFAULTS:
            raise ValueError(f"grid.dgp: unknown parameter {param!r}; allowed: "
                             f"{sorted(k for k in ams_dgp.DEFAULTS if k != 'n')}")
        if not isinstance(values, list) or not values:
            raise ValueError(f"grid.dgp.{param} must be a non-empty list, got {values!r}")
        if len(set(map(json.dumps, values))) != len(values):
            raise ValueError(f"grid.dgp.{param} has duplicate values {values}")
        out.append((param, list(values)))
    return out


def dgp_points(cfg):
    """Sweep points of grid.dgp (Cartesian product, given key order) as sorted dicts."""
    sweep = dgp_sweep(cfg)
    if not sweep:
        return [{}]
    names = [k for k, _ in sweep]
    return [dict(sorted(zip(names, combo)))
            for combo in itertools.product(*[v for _, v in sweep])]


def resolved_dgp(cfg, n, point=None):
    """Full DGP parameters: ams_dgp.DEFAULTS, then cfg['dgp'], then the sweep ``point``,
    with n from the grid."""
    from causal_embedding.simulations import ams_dgp
    d = dict(cfg['dgp'])
    name = d.pop('name', ams_dgp.DGP_NAME)
    if name != ams_dgp.DGP_NAME:
        raise ValueError(f"unknown AMS DGP {name!r}; implemented: {ams_dgp.DGP_NAME!r}")
    unknown = set(d) - set(ams_dgp.DEFAULTS)
    if unknown:
        raise ValueError(f"dgp: unknown parameters {sorted(unknown)}; "
                         f"allowed: {sorted(ams_dgp.DEFAULTS)}")
    point = dict(point or {})
    bad = set(point) - (set(ams_dgp.DEFAULTS) - {'n'})
    if bad:
        raise ValueError(f"DGP sweep point has invalid parameters {sorted(bad)}")
    out = {**ams_dgp.DEFAULTS, **d, **point, 'n': int(n)}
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
    point: dict                     # DGP sweep point (sorted dict; {} without a sweep)
    label: str                      # display label (grid.methods entry / variant label)
    method: str                     # base method (registry name, or ATT_BENCH_DIR)
    reference: Optional[str]        # reference label (None for reference-free methods)
    fit_hash: str
    data_hash: str
    meta: dict                      # resolved settings (content of metadata.json)


class Skipped(tuple):
    """An incompatible (n, label, reference) of the grid. Unpacks as the 4-tuple
    (n, label, reference, why); ``.point`` is the DGP sweep point."""

    def __new__(cls, n, label, reference, why, point=None):
        obj = super().__new__(cls, (n, label, reference, why))
        obj.point = dict(point or {})
        return obj

    n = property(lambda self: self[0])
    label = property(lambda self: self[1])
    reference = property(lambda self: self[2])
    why = property(lambda self: self[3])


# ---------------------------------------------------------------------------
# Method labels and variants
# ---------------------------------------------------------------------------

def _fmt_value(v):
    if isinstance(v, bool):
        return 'true' if v else 'false'
    if v is None:
        return 'null'
    if isinstance(v, (int, float, str)):
        return str(v)
    return json.dumps(v, sort_keys=True, separators=(',', ':'))


def variant_label(base, items):
    """``base[k1=v1,k2=v2]`` for items [(dotted_key, value), ...] (k = last component)."""
    return f"{base}[" + ','.join(f"{k.rsplit('.', 1)[-1]}={_fmt_value(v)}"
                                 for k, v in items) + ']'


def _dotted(items):
    """{dotted.key: value} -> nested override dict."""
    out = {}
    for key, v in items:
        parts = key.split('.')
        d = out
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = v
    return out


def _base_settings(cfg, base):
    from causal_embedding.models import ams_registry as reg
    return reg.resolve(base, (cfg.get('methods') or {}).get(base) or {})


def _check_paths(settings, overrides, where):
    """Every key of ``overrides`` must exist in ``settings`` (recursively, while the
    resolved value is a dict), so a typo in a variant fails instead of being hashed."""
    for k, v in overrides.items():
        if not isinstance(settings, dict) or k not in settings:
            allowed = sorted(settings) if isinstance(settings, dict) else []
            raise ValueError(f"{where}: unknown setting {k!r}; allowed here: {allowed}")
        if isinstance(v, dict) and isinstance(settings[k], dict):
            _check_paths(settings[k], v, f"{where}.{k}")


def variant_specs(cfg):
    """{label: (base, overrides)} of the explicit and generated variants (config order)."""
    from causal_embedding.models import ams_registry as reg
    out = {}
    for label, spec in (cfg.get('method_variants') or {}).items():
        if label in reg.METHODS:
            raise ValueError(f"method_variants: label {label!r} is a registered method name")
        if not isinstance(spec, dict) or set(spec) - {'method', 'settings'} \
                or 'method' not in spec:
            raise ValueError(f"method_variants.{label}: expected {{method: <base>, "
                             f"settings: {{...}}}}, got {spec!r}")
        base = spec['method']
        reg.uses_reference(base)            # unknown base -> ValueError
        ov = spec.get('settings') or {}
        _check_paths(_base_settings(cfg, base), ov, f"method_variants.{label}.settings")
        out[label] = (base, json.loads(json.dumps(ov)))
    for base, axes in (cfg.get('variant_grid') or {}).items():
        reg.uses_reference(base)
        if not isinstance(axes, dict) or not axes:
            raise ValueError(f"variant_grid.{base} must be a non-empty mapping "
                             f"{{dotted.key: [values]}}")
        settings = _base_settings(cfg, base)
        for key, values in axes.items():
            if not isinstance(values, list) or not values:
                raise ValueError(f"variant_grid.{base}.{key} must be a non-empty list")
            _check_paths(settings, _dotted([(key, None)]), f"variant_grid.{base}")
        keys = list(axes)
        for combo in itertools.product(*[axes[k] for k in keys]):
            items = list(zip(keys, combo))
            label = variant_label(base, items)
            if label in out:
                raise ValueError(f"variant label {label!r} is defined twice")
            out[label] = (base, _dotted(items))
    return out


def method_labels(cfg):
    """grid.methods followed by the variant_grid labels (order kept, duplicates dropped)."""
    labels = list(cfg['grid']['methods'])
    gen = [lab for lab in variant_specs(cfg)
           if lab not in (cfg.get('method_variants') or {})]
    return list(dict.fromkeys(labels + gen))


def label_spec(cfg, label, _specs=None):
    """(base method, settings overrides) of a label."""
    from causal_embedding.models import ams_registry as reg
    specs = variant_specs(cfg) if _specs is None else _specs
    if label in specs:
        return specs[label]
    if label in reg.METHODS:
        return label, {}
    raise ValueError(f"method label {label!r} is neither a registered method nor defined "
                     f"in method_variants / variant_grid")


def label_settings(cfg, label, _specs=None):
    """(base, resolved settings) of a label."""
    from causal_embedding.models import ams_registry as reg
    base, ov = label_spec(cfg, label, _specs)
    return base, reg.resolve(base, deep_merge((cfg.get('methods') or {}).get(base) or {}, ov))


# ---------------------------------------------------------------------------
# Keys and grid expansion
# ---------------------------------------------------------------------------

def fit_key(cfg, n, label, ref_label, point=None, _specs=None):
    """Identity of one (n, point, label, reference) setting (hash from the base method)."""
    from causal_embedding.models import ams_registry as reg
    dgp = resolved_dgp(cfg, n, point)
    dh = data_hash(dgp)
    method, settings = label_settings(cfg, label, _specs)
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
    return FitKey(int(n), dict(sorted((point or {}).items())), label, method, ref_label,
                  h, dh, meta)


def att_bench_key(cfg, n, point=None):
    dgp = resolved_dgp(cfg, n, point)
    dh = data_hash(dgp)
    ident = {'att_benchmarks': att_bench_settings(cfg), 'data_hash': dh, 'rng': RNG_FIT}
    h = config_hash(ident)
    return FitKey(int(n), dict(sorted((point or {}).items())), ATT_BENCH_DIR, ATT_BENCH_DIR,
                  None, h, dh, {'fit_hash': h, **ident, 'dgp': dgp})


def _dgp_filter(p, dgp_filter):
    flt = {k: list(v) for k, v in (dgp_filter or {}).items()}
    if p:
        flt['p'] = list(p)
    return flt


def _grid_values(cfg):
    """Allowed filter values of one config: sample sizes, labels, references, dgp params."""
    pts = [resolved_dgp(cfg, 1, pt) for pt in dgp_points(cfg)]
    return dict(sample_size=[int(n) for n in cfg['grid']['sample_sizes']],
                method=method_labels(cfg),
                reference=list(cfg['grid']['references']) + ['none'],
                dgp=lambda k: [d.get(k) for d in pts])


def _check_filters(cfgs, sample_sizes, methods, references, flt):
    vals = [_grid_values(c) for c in cfgs]
    for f, what in ((sample_sizes, 'sample_size'), (methods, 'method'),
                    (references, 'reference')):
        allowed = list(dict.fromkeys(x for v in vals for x in v[what]))
        bad = [x for x in (f or []) if x not in allowed]
        if bad:
            raise ValueError(f"{what.replace('_', ' ')} filter {bad} is not in the config "
                             f"grid {allowed}")
    for k, wanted in flt.items():
        allowed = list(dict.fromkeys(x for v in vals for x in v['dgp'](k)))
        bad = [x for x in wanted if x not in allowed]
        if bad:
            raise ValueError(f"dgp filter {k}={bad} is not in the config grid {allowed}")


def expand_grid(cfg, sample_sizes=None, methods=None, references=None, p=None,
                dgp_filter=None, strict=True):
    """(keys, skipped): FitKeys of the grid (optionally filtered) and dropped pairs.

    ``methods`` filter: labels. ``references`` filter: labels; 'none' selects the
    reference-free methods. Without a reference filter every reference-free label is
    included once per (n, point). ``p`` / ``dgp_filter`` ({param: [values]}) select
    sweep points by their resolved DGP. ATT benchmark keys (``evaluation.att_benchmarks``)
    are included per (n, point) unless a method or reference filter is given.
    ``strict``: a filter value outside this config's grid is an error (expand_configs
    validates against the union of several configs instead).
    """
    from causal_embedding.models import ams_registry as reg
    g = cfg['grid']
    flt = _dgp_filter(p, dgp_filter)
    if strict:
        _check_filters([cfg], sample_sizes, methods, references, flt)
    specs = variant_specs(cfg)
    labels = method_labels(cfg)
    for lab in labels:
        label_spec(cfg, lab, specs)         # unknown labels fail early
    keys, skipped = [], []
    for n in [int(n) for n in g['sample_sizes']]:
        if sample_sizes and n not in sample_sizes:
            continue
        for point in dgp_points(cfg):
            if flt:
                dgp = resolved_dgp(cfg, n, point)
                if any(dgp.get(k) not in v for k, v in flt.items()):
                    continue
            if cfg['evaluation'].get('att_benchmarks', True) and not methods \
                    and not references:
                keys.append(att_bench_key(cfg, n, point))
            for ref_label in g['references']:
                if references and ref_label not in references:
                    continue
                for lab in labels:
                    if methods and lab not in methods:
                        continue
                    if not reg.uses_reference(specs.get(lab, (lab,))[0]):
                        continue
                    k = fit_key(cfg, n, lab, ref_label, point, specs)
                    ok, why = reg.compatible(k.method, k.meta['settings'],
                                             k.meta['reference'])
                    if ok:
                        keys.append(k)
                    else:
                        skipped.append(Skipped(n, lab, ref_label, why, k.point))
            if references and 'none' not in references:
                continue
            for lab in labels:
                if (methods and lab not in methods) or \
                        reg.uses_reference(specs.get(lab, (lab,))[0]):
                    continue
                keys.append(fit_key(cfg, n, lab, None, point, specs))
    return keys, skipped


# ---------------------------------------------------------------------------
# Several configs (suites)
# ---------------------------------------------------------------------------

def load_suite(path, fast=False):
    """[(config_path, cfg), ...] of a suite YAML (key ``configs``: paths relative to the
    suite file, else to the repo). ``fast`` is applied to every config."""
    path = _resolve_path(path)
    spec = load_yaml(path)
    paths = spec.get('configs')
    if not isinstance(paths, list) or not paths:
        raise ValueError(f"{path}: a suite needs a non-empty list 'configs'")
    out = []
    for p in paths:
        cand = [Path(p)] if Path(p).is_absolute() else [path.parent / p, REPO / p]
        found = next((c for c in cand if c.exists()), None)
        if found is None:
            raise ValueError(f"{path}: config {p!r} not found (tried {[str(c) for c in cand]})")
        out.append((found.resolve(), load_experiment(found, fast=fast)))
    names = [c['experiment'] for _, c in out]
    dup = sorted({x for x in names if names.count(x) > 1})
    if dup:
        raise ValueError(f"{path}: experiment names must be unique, duplicated: {dup}")
    return out


def _as_cfgs(cfgs):
    return [c[1] if isinstance(c, (tuple, list)) else c for c in cfgs]


def expand_configs(cfgs, sample_sizes=None, methods=None, references=None, p=None,
                   dgp_filter=None):
    """[(cfg, keys, skipped), ...]: expand_grid of each config; a filter value must occur
    in at least one config's grid (configs without it contribute nothing for it)."""
    cfgs = _as_cfgs(cfgs)
    flt = _dgp_filter(p, dgp_filter)
    _check_filters(cfgs, sample_sizes, methods, references, flt)
    out = []
    for cfg in cfgs:
        keys, skipped = expand_grid(cfg, sample_sizes, methods, references,
                                    dgp_filter=flt, strict=False)
        out.append((cfg, keys, skipped))
    return out


def expand_suite(cfgs, skipped=None, **filters):
    """(keys, labels): keys of several configs deduplicated by fit_hash (first occurrence
    kept) and ``labels = {fit_hash: {(experiment, label), ...}}``.

    Keys with the same fit_hash must have identical metadata (else the configs disagree
    on a setting the hash does not cover, e.g. n_ext of a cohort: an error). If
    ``skipped`` is a list, (experiment, Skipped) pairs are appended to it.
    """
    keys, labels = {}, {}
    for cfg, ks, sk in expand_configs(cfgs, **filters):
        if skipped is not None:
            skipped.extend((cfg['experiment'], s) for s in sk)
        for k in ks:
            if k.fit_hash in keys:
                if dumps(keys[k.fit_hash].meta) != dumps(k.meta):
                    raise ValueError(
                        f"fit_hash {k.fit_hash} ({k.method}) has different metadata in "
                        f"experiment {cfg['experiment']!r} than in an earlier config")
            else:
                keys[k.fit_hash] = k
            labels.setdefault(k.fit_hash, set()).add((cfg['experiment'], k.label))
    return list(keys.values()), labels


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
    """<root>/<dgp>/n_<n>/fit/<base method>/<fit_hash> (the DGP is key.meta['dgp']; cfg
    is not used and may be None)."""
    dgp = key.meta['dgp']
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
