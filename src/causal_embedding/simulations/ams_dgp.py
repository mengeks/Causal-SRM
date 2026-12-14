"""DGP ``ams_mixture_v1`` for the AMS journal experiments.

Spec: ``refs/notes/ams_design_brief.md`` and the AMS conversation (section 3).

  Z_j iid  1/2 N(-m, v) + 1/2 N(m, v)       (m = mix_mean = 0.8, v = mix_var = 0.36)
  V = Q Z,  Q dense Haar orthogonal          (Var Z_j = m^2 + v = 1)
  A | V ~ Bern(e(V)),  logit e(V) = c + gamma (beta'V)^2
  Y(0) = ||alpha'V||^2 + eps,  eps ~ N(0, noise^2),   Y(1) = Y(0) + tau
  Y = Y(0) + tau A

||alpha|| = ||beta|| = 1, alpha'beta = ab_dp (k = 1); for k > 1 alpha is p x k with
orthonormal columns and beta is built against alpha[:, 0]. The intercept c makes
E[e(V)] = treat_share.

RNG scheme (all numpy ``default_rng``):
  directions  default_rng(direction_seed): Q (Haar, QR of a Gaussian matrix with
              sign correction), then alpha, then beta (``construct_beta_dense``).
  intercept   default_rng(direction_seed + 777_777): N_MC = 1_000_000 draws of Z,
              u = Z (Q'beta) = beta'V; c solves mean(expit(c + gamma u^2)) = treat_share
              (brentq). Deterministic and cached per parameter set.
  data seed   default_rng(seed): Z (component signs, then Gaussian noise), A, eps.
  external    default_rng(seed + 424242): n_ext unlabeled draws V_ext ~ p_V
              (default n_ext = 20000: FastICA at p = 100 needs it, see models/reference.py).

Oracle callables (analytic; evaluation and oracle references only), rows of V:
  log_pV, r_pV(V)      = grad log p_V(v) = Q phi'(Q'v)
  e(V), b_marginal(V)  = grad log(1 - e(v)) = -e(v) 2 gamma (beta'v) beta
  log_p_control, s(V)  = grad log p(v | A=0) = r_pV + b_marginal
  m(V)                 = E[Y(0) | V] = ||alpha'v||^2
  log_q(V, Y), d(V, Y) = grad_v log q(y | v) = (y - m(v)) / noise^2 * 2 alpha alpha'v
  t(V, Y)              = s + d
Non-callable entries: intercept (c) and noise_sd (sd of eps, so Y | V, A=0 ~
N(m(V), noise_sd^2); used by the residualized_oracle diagnostic method).
"""

from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, log_expit

from causal_embedding.simulations.dgp import construct_beta_dense

DGP_NAME = 'ams_mixture_v1'
DEFAULTS = dict(p=100, n=2000, n_ext=20000, mix_mean=0.8, mix_var=0.36, gamma=1.0,
                treat_share=0.3, tau=0.5, noise=1.0, ab_dp=0.75, direction_seed=0, k=1)
EXT_SEED_OFFSET = 424242
INTERCEPT_SEED_OFFSET = 777_777
N_MC_INTERCEPT = 1_000_000


def _cfg(dgp):
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in (dgp or {}).items() if k in DEFAULTS})
    return cfg


# ── 1-D mixture log density and its derivative ───────────────────────────────

def mix_logpdf(z, m, v):
    """log(1/2 N(z; -m, v) + 1/2 N(z; m, v)), via log-sum-exp."""
    z = np.asarray(z, dtype=np.float64)
    a = -(z + m)**2 / (2 * v)
    b = -(z - m)**2 / (2 * v)
    return np.logaddexp(a, b) - np.log(2.0) - 0.5 * np.log(2 * np.pi * v)


def mix_dlogpdf(z, m, v):
    """phi'(z) = sum_k w_k(z) (mu_k - z)/v with softmax weights; for the symmetric
    mixture this is (m tanh(m z / v) - z)/v, which is the stable closed form."""
    z = np.asarray(z, dtype=np.float64)
    return (m * np.tanh(m * z / v) - z) / v


# ── Directions and intercept ─────────────────────────────────────────────────

def _haar(p, rng):
    G = rng.standard_normal((p, p))
    Q, R = np.linalg.qr(G)
    return Q * np.sign(np.diag(R))[None, :]


def make_ams_directions(dgp):
    """(Q (p x p), alpha ((p,) if k == 1 else (p, k)), beta (p,)) from direction_seed."""
    c = _cfg(dgp)
    p, k = int(c['p']), int(c['k'])
    rng = np.random.default_rng(c['direction_seed'])
    Q = _haar(p, rng)
    if k == 1:
        alpha = rng.standard_normal(p)
        alpha /= np.linalg.norm(alpha)
        beta = construct_beta_dense(alpha, c['ab_dp'], rng)
    else:
        alpha = np.linalg.qr(rng.standard_normal((p, k)))[0]
        beta = construct_beta_dense(alpha[:, 0].copy(), c['ab_dp'], rng)
    return Q, alpha, beta


def _draw_Z(rng, n, p, m, v):
    signs = 2.0 * rng.integers(0, 2, size=(n, p)) - 1.0
    return signs * m + np.sqrt(v) * rng.standard_normal((n, p))


@lru_cache(maxsize=64)
def _intercept_cached(p, k, mix_mean, mix_var, gamma, treat_share, ab_dp, direction_seed):
    cfg = dict(p=p, k=k, mix_mean=mix_mean, mix_var=mix_var, ab_dp=ab_dp,
               direction_seed=direction_seed)
    Q, _, beta = make_ams_directions(cfg)
    w = Q.T @ beta                                # beta'V = (Q'beta)'Z
    rng = np.random.default_rng(direction_seed + INTERCEPT_SEED_OFFSET)
    chunk, u = 100_000, []
    for _ in range(N_MC_INTERCEPT // chunk):
        u.append(_draw_Z(rng, chunk, p, mix_mean, mix_var) @ w)
    u2 = np.concatenate(u)**2
    f = lambda c0: float(np.mean(expit(c0 + gamma * u2))) - treat_share
    return float(brentq(f, -60.0, 60.0, xtol=1e-12))


def ams_intercept(dgp):
    """Intercept c with E[e(V)] = treat_share (fixed large MC, deterministic)."""
    c = _cfg(dgp)
    return _intercept_cached(int(c['p']), int(c['k']), float(c['mix_mean']),
                             float(c['mix_var']), float(c['gamma']),
                             float(c['treat_share']), float(c['ab_dp']),
                             int(c['direction_seed']))


# ── Oracle functions ─────────────────────────────────────────────────────────

def make_oracle(dgp):
    """Dict of analytic callables (V: (n, p); Y: (n,)) plus the scalars 'intercept' and
    'noise_sd'; see module docstring."""
    c = _cfg(dgp)
    Q, alpha, beta = make_ams_directions(c)
    A_mat = alpha[:, None] if alpha.ndim == 1 else alpha
    c0, gamma = ams_intercept(c), float(c['gamma'])
    m_, v_, sig2 = float(c['mix_mean']), float(c['mix_var']), float(c['noise'])**2
    log_p0 = np.log1p(-float(c['treat_share']))   # P(A = 0) = 1 - E[e(V)]

    def _V(V):
        return np.atleast_2d(np.asarray(V, dtype=np.float64))

    def log_pV(V):
        return mix_logpdf(_V(V) @ Q, m_, v_).sum(axis=1)      # |det Q| = 1

    def r_pV(V):
        return mix_dlogpdf(_V(V) @ Q, m_, v_) @ Q.T

    def lin(V):
        return c0 + gamma * (_V(V) @ beta)**2

    def e(V):
        return expit(lin(V))

    def log1m_e(V):
        return log_expit(-lin(V))

    def b_marginal(V):
        V = _V(V)
        z = V @ beta
        return (-e(V) * 2.0 * gamma * z)[:, None] * beta[None, :]

    def log_p_control(V):
        return log_pV(V) + log1m_e(V) - log_p0

    def s(V):
        return r_pV(V) + b_marginal(V)

    def m(V):
        return ((_V(V) @ A_mat)**2).sum(axis=1)

    def log_q(V, Y):
        Y = np.asarray(Y, dtype=np.float64).reshape(-1)
        return -(Y - m(V))**2 / (2 * sig2) - 0.5 * np.log(2 * np.pi * sig2)

    def d(V, Y):
        V = _V(V)
        Y = np.asarray(Y, dtype=np.float64).reshape(-1)
        grad_m = 2.0 * (V @ A_mat) @ A_mat.T
        return ((Y - m(V)) / sig2)[:, None] * grad_m

    def t(V, Y):
        return s(V) + d(V, Y)

    return dict(r_pV=r_pV, b_marginal=b_marginal, s=s, d=d, t=t, e=e, m=m,
                log_pV=log_pV, log_p_control=log_p_control, log_q=log_q,
                log1m_e=log1m_e, intercept=c0, noise_sd=float(c['noise']))


# ── Simulation ───────────────────────────────────────────────────────────────

def sample_pV(dgp, n, rng):
    """n draws from p_V (float64)."""
    c = _cfg(dgp)
    Q, _, _ = make_ams_directions(c)
    return _draw_Z(rng, int(n), int(c['p']), c['mix_mean'], c['mix_var']) @ Q.T


def simulate_ams(dgp, seed):
    """One dataset of ``ams_mixture_v1`` (float64 arrays).

    Returns dict(X=V (n,p), A (n,), Y, Y0, Y1, e, att (sample ATT on the treated),
    alpha, beta, Q, intercept, V_ext (n_ext, p), oracle=dict of callables).
    """
    c = _cfg(dgp)
    Q, alpha, beta = make_ams_directions(c)
    oracle = make_oracle(c)
    n, p = int(c['n']), int(c['p'])
    rng = np.random.default_rng(seed)
    V = _draw_Z(rng, n, p, c['mix_mean'], c['mix_var']) @ Q.T
    e = oracle['e'](V)
    A = rng.binomial(1, e).astype(np.float64)
    Y0 = oracle['m'](V) + float(c['noise']) * rng.standard_normal(n)
    Y1 = Y0 + float(c['tau'])
    Y = Y0 + float(c['tau']) * A
    att = float(np.mean((Y1 - Y0)[A == 1])) if A.sum() > 0 else float('nan')
    rng_ext = np.random.default_rng(seed + EXT_SEED_OFFSET)
    V_ext = _draw_Z(rng_ext, int(c['n_ext']), p, c['mix_mean'], c['mix_var']) @ Q.T
    return dict(X=V, A=A, Y=Y, Y0=Y0, Y1=Y1, e=e, att=att, alpha=alpha, beta=beta,
                Q=Q, intercept=oracle['intercept'], V_ext=V_ext, oracle=oracle)
