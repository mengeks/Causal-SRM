"""Registry of the AMS journal-experiment estimators and references.

Maps a config method name (``refs/notes/ams_design_brief.md``, method table) to

- its fit callable ``fit(V0, Y0, ctx, cfg, seed) -> dict(H, d, info)``,
- a method version string (part of every fit hash; bump it in the source module when an
  estimator's behaviour changes; ``METHOD_VERSIONS[name]`` gives per-method versions),
- whether it uses the reference rho (``uses_reference``). Reference-free methods are
  fitted once per cohort; their fit hash never contains reference settings, so they are
  not refit per reference.

and resolves method / reference settings over the modules' own defaults, so the YAML
files may be partial and the hash always covers the complete resolved settings.

Fit callables are imported lazily (the score-ratio estimators import TensorFlow), but
``resolve`` / ``method_version`` read the module's ``DEFAULTS`` / version and therefore
import it.

Adding a method: put ``fit_<name>(V0, Y0, ctx, cfg, seed)`` in a module that defines
``DEFAULTS`` (the method's settings, or a dict keyed by method name) and ``METHOD_VERSION``
(or ``METHOD_VERSIONS = {name: int}``), then add ``METHODS[name] = MethodSpec(module,
function, uses_reference)`` here; nothing else in this file needs to change.
"""

from importlib import import_module
from typing import NamedTuple

from causal_embedding.utils.config import deep_merge


class MethodSpec(NamedTuple):
    module: str          # module of the fit callable
    function: str        # name of the fit callable
    uses_reference: bool


_AMS = 'causal_embedding.models.ams_estimators'

METHODS = {
    'oracle': MethodSpec(_AMS, 'fit_oracle', False),
    'baptista': MethodSpec(_AMS, 'fit_baptista', True),
    'original_ism': MethodSpec(_AMS, 'fit_original_ism', True),
    'original_bce': MethodSpec(_AMS, 'fit_original_bce', True),
    'residualized': MethodSpec(_AMS, 'fit_residualized', True),
    'residualized_projected': MethodSpec(_AMS, 'fit_residualized_projected', True),
    'residualized_oracle': MethodSpec(_AMS, 'fit_residualized_oracle', True),
    'sasaki_nn': MethodSpec(_AMS, 'fit_sasaki_nn', False),
    'ref_sasaki_nn': MethodSpec(_AMS, 'fit_ref_sasaki_nn', True),
    'sasaki_rbf': MethodSpec('causal_embedding.models.lsgdr', 'fit_sasaki_rbf', False),
    'yao_cim': MethodSpec('causal_embedding.models.cim', 'fit_yao_cim', False),
    'dmave': MethodSpec('causal_embedding.models.dmave', 'fit_dmave', False),
    'opg_nn': MethodSpec(_AMS, 'fit_opg_nn', False),
    'direct_gaussian': MethodSpec(_AMS, 'fit_direct_gaussian', False),
}

#: ``lsgdr.fit_sasaki_rbf`` has no DEFAULTS dict; None means the MATLAB default
#: (bnum = min(n, 100), sigma_list = linspace(3, 10, 10), lambda_list = logspace(-6, 1, 10),
#: cvfold = 5; LSLCG.m), so the resolved settings are explicit about it.
SASAKI_RBF_DEFAULTS = dict(bnum=None, sigma_list=None, lambda_list=None, cvfold=None)

#: Reference kinds (models/reference.py) and their ``Reference.name``.
REFERENCE_KINDS = ('oracle_marginal', 'oracle_control', 'gaussian', 'external')


def _check(name):
    if name not in METHODS:
        raise ValueError(f"unknown AMS method {name!r}; registered: {sorted(METHODS)}")
    return METHODS[name]


def get_fit(name):
    """The fit callable of method ``name``."""
    spec = _check(name)
    return getattr(import_module(spec.module), spec.function)


def uses_reference(name):
    return _check(name).uses_reference


def _module(spec):
    return import_module(spec.module)


def method_version(name):
    """Implementation version string of method ``name`` (part of the fit hash).

    Looked up in the method's module, first match wins:
    ``METHOD_VERSIONS[name]`` (per-method versions, e.g. ``ams_estimators``),
    ``METHOD_VERSION`` / ``VERSION`` / ``_VERSION`` (one version per module).
    The string is ``<module short name>:<name>-v<version>``.
    """
    spec = _check(name)
    mod = _module(spec)
    short = spec.module.rsplit('.', 1)[-1]
    per_method = getattr(mod, 'METHOD_VERSIONS', None)
    if isinstance(per_method, dict):
        if name not in per_method:
            raise ValueError(f"{spec.module}.METHOD_VERSIONS has no entry for {name!r}")
        return f"{short}:{name}-v{per_method[name]}"
    for attr in ('METHOD_VERSION', 'VERSION', '_VERSION'):
        if hasattr(mod, attr):
            return str(getattr(mod, attr))
    raise ValueError(f"method {name!r}: {spec.module} defines no METHOD_VERSIONS / "
                     f"METHOD_VERSION / VERSION")


def method_defaults(name):
    """Default settings of method ``name``.

    ``sasaki_rbf`` uses ``SASAKI_RBF_DEFAULTS`` (lsgdr has no DEFAULTS dict). Otherwise
    the module's ``DEFAULTS[name]`` if ``DEFAULTS`` is keyed by method name (e.g.
    ``ams_estimators``), else the module's ``DEFAULTS`` itself (one method per module),
    else ``{}``.
    """
    spec = _check(name)
    if name == 'sasaki_rbf':
        return SASAKI_RBF_DEFAULTS
    d = getattr(_module(spec), 'DEFAULTS', None)
    if d is None:
        return {}
    if name in d and isinstance(d[name], dict):
        return d[name]
    return d


def resolve(name, cfg=None):
    """Complete settings of method ``name``: its module defaults with ``cfg`` merged over.

    Unknown top-level keys are rejected, so a typo in a YAML file fails instead of being
    silently ignored by the estimator. If the method's module defines
    ``normalize_settings(name, settings)`` (``ams_estimators``: validation of the net
    blocks and projection 'fixed_oracle' -> init 'oracle'), it is applied, so settings
    that only differ in an irrelevant key resolve (and hash) identically.
    """
    defaults = method_defaults(name)
    unknown = set(cfg or {}) - set(defaults)
    if unknown:
        raise ValueError(f"method {name!r}: unknown settings {sorted(unknown)}; "
                         f"allowed: {sorted(defaults)}")
    out = deep_merge(defaults, cfg or {})
    norm = getattr(_module(_check(name)), 'normalize_settings', None)
    return norm(name, out) if callable(norm) else out


# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------

def resolve_reference(cfg_ref):
    """Complete reference settings (only the sub-block of the selected external fit)."""
    from causal_embedding.models.reference import GMM_DEFAULTS, ICA_DEFAULTS
    cfg_ref = dict(cfg_ref or {})
    kind = cfg_ref.get('kind')
    if kind not in REFERENCE_KINDS:
        raise ValueError(f"unknown reference kind {kind!r}; allowed: {REFERENCE_KINDS}")
    if kind != 'external':
        extra = set(cfg_ref) - {'kind'}
        if extra:
            raise ValueError(f"reference kind {kind!r} takes no settings, got {sorted(extra)}")
        return {'kind': kind}
    fit = cfg_ref.get('fit', 'ica_mixture')
    if fit == 'ica_mixture':
        return {'kind': kind, 'fit': fit,
                'ica_mixture': {**ICA_DEFAULTS, **(cfg_ref.get('ica_mixture') or {})}}
    if fit == 'gmm':
        return {'kind': kind, 'fit': fit, 'gmm': {**GMM_DEFAULTS, **(cfg_ref.get('gmm') or {})}}
    raise ValueError(f"unknown external reference fit {fit!r} (ica_mixture | gmm)")


def reference_name(cfg_ref):
    """``Reference.name`` that ``reference.build_reference`` gives for these settings."""
    r = resolve_reference(cfg_ref)
    if r['kind'] != 'external':
        return r['kind']
    if r['fit'] == 'ica_mixture':
        return 'external_ica_mixture'
    return f"external_gmm_{r['gmm']['covariance_type']}"


def needs_external_sample(cfg_ref):
    return resolve_reference(cfg_ref)['kind'] == 'external'


def compatible(name, settings, cfg_ref):
    """(ok, reason): whether method ``name`` with resolved ``settings`` can use ``cfg_ref``.

    Only ``original_bce`` restricts its reference (b_hat = grad log(1 - e_hat) equals
    s - r only for rho = p_V); the rule mirrors ``ams_estimators.fit_original_bce``.
    """
    if not uses_reference(name) or cfg_ref is None:
        return True, ''
    if name == 'original_bce':
        ref = reference_name(cfg_ref)
        valid = settings.get('valid_references', [])
        if not any(ref == v or ref.startswith(v) for v in valid):
            return False, (f"original_bce needs a p_V reference; {ref!r} is not in "
                           f"valid_references {valid}")
    return True, ''
