"""Reference densities rho for the AMS experiments (score r = grad log rho).

Interface (``refs/notes/ams_design_brief.md``):
    build_reference(cfg_ref, data, seed) -> Reference   (alias ``build``)
    Reference.name, Reference.score(V) -> (n, p) float64, Reference.info (dict)

``cfg_ref['kind']``:
  oracle_marginal  rho = p_V             r = data['oracle']['r_pV']
  oracle_control   rho = p(v | A = 0)    r = data['oracle']['s']   (b = 0, W = d)
  gaussian         rho = N(0, I)         r = -v   (same as ism ``ref_np=None``)
  external         rho fitted on data['V_ext'] only; ``cfg_ref['fit']``:
    ica_mixture    FastICA (whiten='unit-variance') u = W (v - mean); per source a
                   1-D Gaussian mixture f_j; rho(v) = |det W| prod_j f_j(u_j), so
                   r(v) = W' [f_j'(u_j)]_j  (chain rule through the unmixing matrix).
                   Well specified for ``ams_mixture_v1``. At p = 100 FastICA needs a
                   large external sample: n_ext = 20000 gives held-out corr(r_hat, r_pV)
                   ~0.99, while n_ext in {5000, 10000} does not converge and is no
                   better than N(0, I) (corr ~0.81 vs 0.83); ``info['converged']``.
    gmm            sklearn GaussianMixture on V_ext, n_components by BIC in
                   1..max_components; r(v) = sum_k pi_k(v) P_k (mu_k - v), the math of
                   ``ism.gmm_reference_score`` but evaluated at arbitrary new points.

Optional settings (defaults shown):
  cfg_ref['ica_mixture'] = {max_iter: 1000, tol: 1e-4, fun: 'logcosh',
                            n_mix: 2, n_init: 3, reg_covar: 1e-6}
  cfg_ref['gmm']         = {max_components: 4, covariance_type: 'full',
                            reg_covar: 1e-3, n_init: 3}
Randomness: every sklearn ``random_state`` is ``seed`` (mod 2**32).
"""

import numpy as np
from scipy.special import logsumexp

ICA_DEFAULTS = dict(max_iter=1000, tol=1e-4, fun='logcosh', n_mix=2, n_init=3,
                    reg_covar=1e-6)
GMM_DEFAULTS = dict(max_components=4, covariance_type='full', reg_covar=1e-3, n_init=3)


class Reference:
    """A reference density given by its score function."""

    def __init__(self, name, score_fn, info=None):
        self.name = name
        self._score_fn = score_fn
        self.info = dict(info or {})

    def score(self, V):
        V = np.atleast_2d(np.asarray(V, dtype=np.float64))
        return np.asarray(self._score_fn(V), dtype=np.float64)

    def __repr__(self):
        return f"Reference({self.name!r})"


def _rs(seed):
    return int(seed) % (2**32)


def _mixture_dlog_1d(u, means, variances, log_weights):
    """d/du log sum_k w_k N(u; mu_k, var_k), stable via log-sum-exp responsibilities."""
    u = u[:, None]
    logc = (log_weights[None, :] - 0.5 * np.log(2 * np.pi * variances)[None, :]
            - (u - means[None, :])**2 / (2 * variances[None, :]))
    resp = np.exp(logc - logsumexp(logc, axis=1, keepdims=True))
    return np.sum(resp * (means[None, :] - u) / variances[None, :], axis=1)


def fit_ica_mixture(V_ext, seed, **kw):
    """FastICA + per-source 1-D GMM reference fitted on V_ext. Returns a Reference."""
    from sklearn.decomposition import FastICA
    from sklearn.mixture import GaussianMixture
    o = {**ICA_DEFAULTS, **kw}
    V_ext = np.asarray(V_ext, dtype=np.float64)
    ica = FastICA(n_components=V_ext.shape[1], whiten='unit-variance', fun=o['fun'],
                  max_iter=int(o['max_iter']), tol=float(o['tol']),
                  random_state=_rs(seed))
    S = ica.fit_transform(V_ext)                         # (n_ext, p) = (V - mean) W'
    W, mean = ica.components_.copy(), ica.mean_.copy()   # unmixing (incl. whitening)
    params = []
    for j in range(S.shape[1]):
        gm = GaussianMixture(int(o['n_mix']), covariance_type='full',
                             reg_covar=float(o['reg_covar']), n_init=int(o['n_init']),
                             random_state=_rs(seed)).fit(S[:, j:j + 1])
        params.append((gm.means_[:, 0].copy(), gm.covariances_[:, 0, 0].copy(),
                       np.log(gm.weights_)))

    def score(V):
        U = (V - mean[None, :]) @ W.T
        dphi = np.column_stack([_mixture_dlog_1d(U[:, j], *params[j])
                                for j in range(U.shape[1])])
        return dphi @ W

    info = dict(fit='ica_mixture', n_iter=int(ica.n_iter_), n_ext=len(V_ext),
                n_mix=int(o['n_mix']), converged=bool(ica.n_iter_ < int(o['max_iter'])))
    return Reference('external_ica_mixture', score, info)


def fit_gmm(V_ext, seed, **kw):
    """Full-dimensional GaussianMixture reference fitted on V_ext (BIC over K)."""
    from sklearn.mixture import GaussianMixture
    o = {**GMM_DEFAULTS, **kw}
    V_ext = np.asarray(V_ext, dtype=np.float64)
    cov = o['covariance_type']
    fits = [GaussianMixture(K, covariance_type=cov, reg_covar=float(o['reg_covar']),
                            n_init=int(o['n_init']), random_state=_rs(seed)).fit(V_ext)
            for K in range(1, int(o['max_components']) + 1)]
    gm = min(fits, key=lambda g: g.bic(V_ext))
    K, p = gm.n_components, V_ext.shape[1]
    prec = {'full': lambda: gm.precisions_,
            'tied': lambda: np.repeat(gm.precisions_[None], K, axis=0),
            'diag': lambda: np.stack([np.diag(d) for d in gm.precisions_]),
            'spherical': lambda: np.stack([np.eye(p) * d for d in gm.precisions_])}[cov]()
    means = gm.means_.copy()

    def score(V):
        resp = gm.predict_proba(V)                               # (n, K)
        diff = means[None, :, :] - V[:, None, :]                 # (n, K, p)
        comp = np.einsum('kpq,nkq->nkp', prec, diff)             # P_k (mu_k - v)
        return np.einsum('nk,nkp->np', resp, comp)

    info = dict(fit='gmm', n_components=int(K), covariance_type=cov, n_ext=len(V_ext))
    return Reference(f'external_gmm_{cov}', score, info)


def build_reference(cfg_ref, data, seed):
    """Reference for config ``cfg_ref`` and a dataset from ``simulate_ams``."""
    cfg_ref = dict(cfg_ref or {})
    kind = cfg_ref.get('kind', 'oracle_marginal')
    if kind == 'oracle_marginal':
        return Reference('oracle_marginal', data['oracle']['r_pV'], dict(kind=kind))
    if kind == 'oracle_control':
        return Reference('oracle_control', data['oracle']['s'], dict(kind=kind))
    if kind == 'gaussian':
        return Reference('gaussian', lambda V: -V, dict(kind=kind))
    if kind == 'external':
        fit = cfg_ref.get('fit', 'ica_mixture')
        V_ext = data['V_ext']                     # only the external sample is used
        if fit == 'ica_mixture':
            ref = fit_ica_mixture(V_ext, seed, **(cfg_ref.get('ica_mixture') or {}))
        elif fit == 'gmm':
            ref = fit_gmm(V_ext, seed, **(cfg_ref.get('gmm') or {}))
        else:
            raise ValueError(f"unknown external reference fit {fit!r}")
        ref.info['kind'] = kind
        return ref
    raise ValueError(f"unknown reference kind {kind!r}")


build = build_reference
