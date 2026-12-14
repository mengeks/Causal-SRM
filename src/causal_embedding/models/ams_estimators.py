"""Score-ratio and neural estimators of the AMS journal experiment.

Spec: ``refs/notes/ams_design_brief.md`` (method table) and the algorithms of
``refs/notes/2026-12-10-2104-AMS-conversation.md``. Notation (control sample
{(V_i, Y_i): A_i = 0} only): s = grad log p(v | A=0), t = grad log p(v | A=0, y),
d = t - s = grad_v log q(y | v); a reference rho with score r gives b = s - r and
W = t - r = b + d. Every method returns an estimate of H = E0[d d'].

Interface (all methods)::

    fit_<name>(V0, Y0, ctx, cfg, seed) -> dict(H=(p, p) ndarray,
                                               d=(n0, p) ndarray or None,
                                               info=dict)

``ctx`` = dict(ref=<object with .score(V) -> (n, p) and .name> or None, V_all, A_all,
Y_all, k, oracle=dict or None); oracle callables 'd'(V, Y), 's'(V), 'b_marginal'(V)
are used by the 'oracle' method and for optional diagnostics only (never for fitting
any other method). ``cfg`` is the method's settings; it is merged over
``DEFAULTS[<name>]``, so a partial dict is accepted.

Every network is a ``ScoreRatioNet`` trained with ``ism.train_ism`` through ONE helper,
``fit_score_field``; there is no new loss code. The ISM loss with per-sample reference
score ``ref_np`` is P_n[1/2 ||f||^2 + div_v f + ref' f], minimised by
f = grad log(p / rho_ref), so

- W net:      obs = Y,     ref = r       ->  W = t - r
- b net:      obs = zeros, ref = r       ->  b = s - r
- Sasaki s:   obs = zeros, ref = 0       ->  s          (Sasaki 2015 stage 1)
- stage 2:    obs = Y,     ref = s_hat   ->  d = t - s  (Sasaki 2015 stage 2)

Seeding: each network role uses ``seed + SEED_OFFSET[role]`` (passed to
``provenance.set_seed`` right before the network is built, and to ``train_ism`` for the
validation split). The W net of baptista / original_ism / original_bce / residualized
and the stage-2 net of sasaki_nn / ref_sasaki_nn share the offset and the 'w_net'
settings, so with the same seed they start from identical weights and the same
validation split: baptista's W_hat is original_ism's W_hat, and original_ism and
ref_sasaki_nn share b_hat (learner isolation by construction).

Network ranks: the W net has r' = 2 and the b net r' = 1. These equal the true structural
dimensions under rho = p_V (W = b + d spans (alpha, beta), b spans beta); under the
gaussian / external references b = s - r is (nearly) full rank, so a rank-1 b net can
remove only one direction of it. The ranks are a fixed capacity choice taken from the
oracle_marginal structure and are common to every method that uses the same net (disclose
this, or add a rank-sensitivity arm, when reporting the non-p_V references).

Tuning (2026-12-10, against oracle score MSE / fresh-sample ISM, not the validation ISM):
the W and b nets start from a SAVE warm start (W: SAVE of V0 on Y0; b: SAVE of V_all on
A_all, both data-driven) and the Sasaki stage-1 net is a Ledoit-Wolf Gaussian score plus
an ISM-trained correction with a deterministic (fixed-probe) validation criterion. With
random initialisation the b net stayed at b_hat ~ 0 (selected epoch 1-36, relative MSE
~1.0 at p = 10) and the W net learned no direction for p >= 20; with SAVE starts the b net
reaches relative MSE 0.35-0.39 at p = 10 and the W net alpha cos2 0.92-0.98 for p <= 30
(n = 1000). At p = 100, n in {1000, 2000} no setting tried made the W net beat the zero
field on fresh data (see info['w_score_mse'], recorded for every fit as an audit gate).

Round 2 (``refs/notes/ams_round2_brief.md`` section 1):

- W_NET gains ``epoch_scale`` (max_epochs and patience both scaled), ``init`` 'dmave'
  (warm start from ``models.dmave.dmave`` on (V0, Y0)) and 'oracle' (orth[alpha, beta]
  from ``ctx['truth']``), and ``projection`` 'trainable' | 'fixed_oracle' (W_v set to the
  oracle init and excluded from ``net.trainable_variables``). ``resolve`` normalises
  projection 'fixed_oracle' to init 'oracle', so variants that differ only in a
  (then irrelevant) init resolve to identical settings and fit hashes. These keys apply
  to every net built from W_NET (W, b, Sasaki stage-1 nets); for the b net the oracle
  columns are [beta, alpha] (b spans beta under rho = p_V).
- Diagnostics for every net trained by ``_fit_W`` / ``_fit_b`` (prefix w_ / b_):
  init / final alpha and beta cos2 of span(W_v) (only when ``ctx['truth']`` is given)
  and per-epoch ``history_train`` / ``history_val`` lists (every ISM net, including the
  Sasaki stage-1 net, prefix s_).
- New methods ``residualized_projected`` (low-dimensional cross-fitted regression of
  C = W_hat Q on Z = V Q) and ``residualized_oracle`` (E[W_hat(v, Y) | V = v] by
  Gauss-Hermite quadrature under the true Y | V, A=0; diagnostic only).

``ctx['truth']`` = dict(alpha, beta) (true directions) is used only by init 'oracle',
projection 'fixed_oracle' and the cos2 diagnostics, never by a default method.
"""

import numbers
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')

from typing import Any, Callable, NamedTuple

import numpy as np
import tensorflow as tf

from causal_embedding.models.baselines import save_directions, sir_directions
from causal_embedding.models.ism import score_vectors, train_ism
from causal_embedding.models.pipeline import _orth_init
from causal_embedding.models.propensity import (PropensityNet, train_propensity,
                                                treatment_scores)
from causal_embedding.models.score_ratio_reduction import ScoreRatioNet
from causal_embedding.utils.config import deep_merge
from causal_embedding.utils.metrics import score_mse, second_moment, subspace_cos2
from causal_embedding.utils.provenance import set_seed

#: Per-method implementation versions (part of each fit hash). Bump the entry of every
#: method whose behaviour changes, including through a shared helper or default it uses
#: (fit_score_field / W_NET: all ISM methods; B_NET: original_ism, ref_sasaki_nn;
#: S_NET: sasaki_nn; REGRESSION: opg_nn, direct_gaussian; PROPENSITY: original_bce).
#: v2: SAVE warm starts (W, b), Gaussian-baseline + fixed-probe-validation Sasaki stage 1,
#: oracle score-MSE diagnostics in info.
#: v3 (round 2): W_NET keys epoch_scale / projection, init dmave / oracle, init / final
#: cos2 diagnostics and per-epoch histories in info.
METHOD_VERSIONS = {
    'oracle': 1,
    'baptista': 3,
    'original_ism': 3,
    'original_bce': 3,
    'residualized': 3,
    'residualized_projected': 1,
    'residualized_oracle': 1,
    'sasaki_nn': 3,
    'ref_sasaki_nn': 3,
    'opg_nn': 1,
    'direct_gaussian': 1,
}

# ---------------------------------------------------------------------------
# Defaults (copied into configs/ams/default.yaml by the integration agent)
# ---------------------------------------------------------------------------

#: ScoreRatioNet + train_ism settings. The W-net values are the workshop pipeline's
#: 'joint' block (configs/default.yaml), with obs = Y (s_prime 1) instead of (A, Y).
W_NET = dict(
    rank=2,              # r' columns of W_v (W = b + d spans (alpha, beta) for rho = p_V)
    s_prime=1,           # columns of W_obs (obs = Y)
    hidden=[16, 16],     # tanh MLP psi
    lam1=0.0, lam2=1.0e-2, lam_l2=1.0e-3,
    lr=3.0e-3, max_epochs=600, patience=40, val_frac=0.2, clip_norm=1.0,
    stiefel=True, trace='exact_qr', n_hutch=4, split_offset=888,
    init='save',         # random | sir | save | dmave | oracle (warm start of W_v; default
                         #   SAVE of V0 on Y0: 'random' left the W net direction-less for
                         #   p >= 20; 'dmave': top-rank dMAVE directions of (V0, Y0);
                         #   'oracle': orth[alpha, beta] from ctx['truth'], diagnostic only)
    n_slices=3,          # SIR/SAVE slices of Y for init
    val_probes='resample',   # validation trace probes for trace='hutchinson': 'resample'
                             #   (ism.train_ism: fresh probes every epoch) | 'fixed' (drawn
                             #   once: a deterministic early-stopping criterion)
    n_val_probes=16,         # number of fixed validation probes
    epoch_scale=1,       # max_epochs and patience are both multiplied by this (rounded)
    projection='trainable',  # trainable | fixed_oracle (W_v = oracle init, not trained;
                             #   resolve() then sets init = 'oracle'; diagnostic only)
)
#: b net (obs = zeros column): b = s - r spans beta for rho = p_V. lam2 = 0 since
#: W_obs multiplies a zero observation. SIR/SAVE init uses (V_all, A_all); 'save' is the
#: default because from a random start validation ISM rises after the first epochs and
#: early stopping froze b_hat at ~0.
B_NET = deep_merge(W_NET, dict(rank=1, lam2=0.0, n_slices=2))
#: Sasaki stage-1 net for the full control score s (rank None = p, i.e. r' = p).
#: Hutchinson trace: the exact trace needs p probes (~2.6 s/epoch at p = 100, n0 = 700
#: on 4 CPU threads, vs ~0.13 s/epoch with 4 Hutchinson probes). Validation uses fixed
#: probes (deterministic criterion; resampled probes made the selected minimum a
#: winner's curse, ~0.66 below the exact loss of the same weights at p = 100).
#: baseline 'gaussian_lw': s = r_G + f with r_G the score of a Ledoit-Wolf Gaussian fitted
#: on V0 and f trained by ISM with reference r_G (still score matching of p(v | A=0));
#: 'none' = pure net (ref = 0). With 'none' the net was worse than the trivial -v
#: (relative MSE 0.73-0.76 vs 0.32 at p = 100, n = 1000).
S_NET = deep_merge(W_NET, dict(rank=None, hidden=[64, 64], lam2=0.0, trace='hutchinson',
                               n_hutch=4, init='random', val_probes='fixed',
                               baseline='gaussian_lw'))
#: BCE propensity net of the workshop paper (configs/default.yaml 'treatment' block).
PROPENSITY = dict(rank=1, hidden=[8], normalize=True, init='random', n_slices=2,
                  lr=1.0e-3, l2=1.0e-3, max_epochs=600, patience=40, val_frac=0.2,
                  batch_size=64, clip_norm=1.0)
#: Cross-fitted regression of W_hat(V, Y) on V (residualized).
RESIDUAL = dict(
    n_folds=5,
    learner='mlp',       # mlp (sklearn MLPRegressor) | kernel_ridge (sklearn KernelRidge)
    project=True,        # regress the r' coordinates W_hat Q (Q = orth(W_v)); exact, since
                         # W_hat = W_v psi lies in span(W_v)
    mlp=dict(hidden=[64], activation='tanh', alpha=1.0e-2, learning_rate_init=1.0e-3,
             max_iter=1000, early_stopping=True, validation_fraction=0.2,
             n_iter_no_change=20),
    kernel_ridge=dict(kernel='rbf', alpha=1.0, gamma=None),   # gamma None -> 1 / p
)
#: residualized_projected: same keys as RESIDUAL, smaller MLP (input V Q has r' columns).
#: 'project' must stay True (the method always regresses the r' coordinates).
RESIDUAL_PROJECTED = deep_merge(RESIDUAL, dict(mlp=dict(hidden=[32, 32])))
#: TF MLP for m(v) = E[Y | V = v] among controls (opg_nn, direct_gaussian).
REGRESSION = dict(hidden=[64, 64], activation='tanh', l2=1.0e-4, lr=1.0e-3,
                  max_epochs=500, patience=30, val_frac=0.2, batch_size=64,
                  split_offset=777)

DEFAULTS = {
    'oracle': {},
    'baptista': {'w_net': W_NET},
    'original_ism': {'w_net': W_NET, 'b_net': B_NET},
    'original_bce': {'w_net': W_NET, 'propensity': PROPENSITY,
                     # reference names for which rho = p_V (b = grad log P(A=0 | v));
                     # a name matches if it equals or starts with an entry
                     'valid_references': ['oracle_marginal', 'external']},
    'residualized': {'w_net': W_NET, 'regression': RESIDUAL},
    'residualized_projected': {'w_net': W_NET, 'regression': RESIDUAL_PROJECTED},
    'residualized_oracle': {'w_net': W_NET,
                            'n_nodes': 32},   # Gauss-Hermite nodes for E[W_hat | V]
    'sasaki_nn': {'s_net': S_NET, 'w_net': W_NET},
    'ref_sasaki_nn': {'b_net': B_NET, 'w_net': W_NET},
    'opg_nn': {'regression': REGRESSION},
    'direct_gaussian': {'regression': REGRESSION},
}

#: Methods whose fit depends on ctx['ref'] (fit_hash covers the reference only for these).
NEEDS_REFERENCE = {'baptista', 'original_ism', 'original_bce', 'residualized',
                   'residualized_projected', 'residualized_oracle', 'ref_sasaki_nn'}

SEED_OFFSET = dict(w=0, b=101, s=202, prop=303, reg=404, resid=505)


#: ScoreRatioNet settings blocks that W_NET-style keys (init, projection, epoch_scale) apply to.
NET_BLOCKS = ('w_net', 'b_net', 's_net')
INIT_KINDS = ('random', 'sir', 'save', 'dmave', 'oracle')
PROJECTIONS = ('trainable', 'fixed_oracle')


def normalize_settings(name, settings):
    """Validate and normalise resolved settings (called by ``resolve`` and
    ``ams_registry.resolve``, so the fit hash covers the normalised settings).

    For every net block (``NET_BLOCKS``): ``projection`` must be in ``PROJECTIONS``,
    ``init`` in ``INIT_KINDS`` (None is rewritten to 'random'), ``epoch_scale`` a positive
    number (whole numbers stored as int, so 1.0 and 1 hash alike);
    ``projection == 'fixed_oracle'`` sets ``init = 'oracle'`` (W_v is the oracle init and
    never trained, so any other init is irrelevant). Returns a new dict.
    """
    out = deep_merge(settings, {})
    for key in NET_BLOCKS:
        net = out.get(key)
        if not isinstance(net, dict):
            continue
        proj = net.get('projection', 'trainable')
        if proj not in PROJECTIONS:
            raise ValueError(f"method {name!r}: {key}.projection {proj!r} not in {PROJECTIONS}")
        if proj == 'fixed_oracle':
            net['init'] = 'oracle'
        if 'init' in net and net['init'] is None:
            net['init'] = 'random'       # same computation (initial_W_v), one spelling
        if net.get('init') is not None and net.get('init') not in INIT_KINDS:
            raise ValueError(f"method {name!r}: {key}.init {net.get('init')!r} not in "
                             f"{INIT_KINDS}")
        sc = net.get('epoch_scale', 1)
        if isinstance(sc, bool) or not isinstance(sc, numbers.Real) or not sc > 0:
            raise ValueError(f"method {name!r}: {key}.epoch_scale must be a positive "
                             f"number, got {sc!r}")
        if 'epoch_scale' in net:
            # canonical spelling: whole numbers as int (1.0 -> 1), other reals as float, so
            # equal training budgets give equal settings and fit hashes
            net['epoch_scale'] = int(sc) if float(sc).is_integer() else float(sc)
    return out


def resolve(name, cfg=None):
    """DEFAULTS[name] with ``cfg`` merged over it, then ``normalize_settings``."""
    return normalize_settings(name, deep_merge(DEFAULTS[name], cfg or {}))


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

class ScoreField(NamedTuple):
    scores: np.ndarray                   # (n, p) field at the training points
    predict: Callable[..., np.ndarray]   # predict(V, obs) -> (n, p)
    net: Any                             # trained ScoreRatioNet
    info: dict                           # selected_epoch, val_ism, epochs_run, histories
    W_init: Any = None                   # (p, r') W_v used at epoch 0 (random init included)


def _sig6(x):
    """Round to 6 significant digits (history lists)."""
    return float(f'{float(x):.6g}')


def fit_score_field(V, obs, ref_np, net_cfg, seed, init=None):
    """Train one ScoreRatioNet w(v, obs) by ISM (``ism.train_ism``) and return its scores.

    V: (n, p); obs: (n, m) (zeros((n, 1)) for a covariate-only field); ref_np: (n, p)
    per-sample reference score (zeros for 'ref = 0'; None is train_ism's N(0, I));
    net_cfg: a W_NET-style dict; init: optional (p, r') initial W_v (None keeps the
    constructor's orthogonal init, seeded). The minimiser is grad log(p(v | obs) / rho).

    ``net_cfg['epoch_scale']`` multiplies max_epochs and patience (rounded).
    ``net_cfg['projection'] == 'fixed_oracle'`` replaces W_v by a NON-trainable variable
    holding ``init`` (required, orthonormal) before the first call, so it is not in
    ``net.trainable_variables``: Adam never updates it, and the Stiefel projection is
    switched off (it would only flip column signs of an orthonormal W_v).
    ``ScoreRatioNet`` itself is unchanged. The returned info has per-epoch
    ``history_train`` (training objective) and ``history_val`` (validation ISM) lists.
    """
    set_seed(seed)
    V = np.asarray(V, dtype=np.float32)
    obs = np.asarray(obs, dtype=np.float32).reshape(len(V), -1)
    if ref_np is not None:
        ref_np = np.asarray(ref_np, dtype=np.float32)
        if ref_np.shape != V.shape:
            raise ValueError(f"ref_np has shape {ref_np.shape}, expected {V.shape}")
    p = V.shape[1]
    rank = net_cfg['rank'] or p
    projection = net_cfg.get('projection', 'trainable')
    if projection not in PROJECTIONS:
        raise ValueError(f"unknown projection {projection!r} {PROJECTIONS}")
    frozen = projection == 'fixed_oracle'
    net = ScoreRatioNet(p, obs.shape[1], r_prime=rank, s_prime=net_cfg['s_prime'],
                        hidden_units=tuple(net_cfg['hidden']))
    if frozen:
        if init is None:
            raise ValueError("projection 'fixed_oracle' needs an initial W_v (init 'oracle')")
        init = np.asarray(init, dtype=np.float32)
        if init.shape != (p, rank):
            raise ValueError(f"fixed W_v has shape {init.shape}, expected {(p, rank)}")
        net.W_v = tf.Variable(init, trainable=False, name='W_v')
    elif init is not None:
        net.W_v.assign(np.asarray(init, dtype=np.float32), read_value=False)
    W_init = net.W_v.numpy().copy()
    scale = net_cfg.get('epoch_scale', 1)
    max_epochs = int(round(net_cfg['max_epochs'] * scale))
    patience = max(1, int(round(net_cfg['patience'] * scale)))
    history = []
    kw = dict(val_frac=net_cfg['val_frac'], max_epochs=max_epochs,
              lr=net_cfg['lr'], lam1=net_cfg['lam1'], lam2=net_cfg['lam2'],
              lam_l2=net_cfg['lam_l2'], patience=patience,
              clip_norm=net_cfg['clip_norm'], stiefel=net_cfg['stiefel'] and not frozen,
              trace=net_cfg['trace'], n_hutch=net_cfg['n_hutch'], seed=seed,
              split_offset=net_cfg['split_offset'], ref_np=ref_np, history=history)
    val_probes = net_cfg.get('val_probes', 'resample')
    if val_probes == 'fixed' and net_cfg['trace'] == 'hutchinson':
        ep, val, ran = train_ism_fixed_val(net, V, obs, n_val_probes=net_cfg['n_val_probes'],
                                           **kw)
    elif val_probes in ('fixed', 'resample'):     # exact_qr: deterministic either way
        ep, val, ran = train_ism(net, V, obs, **kw)
    else:
        raise ValueError(f"unknown val_probes {val_probes!r} (resample | fixed)")
    predict = lambda V_, O_: score_vectors(net, np.asarray(V_, dtype=np.float32),
                                           np.asarray(O_, dtype=np.float32).reshape(len(V_), -1))
    info = dict(selected_epoch=int(ep), val_ism=float(val), epochs_run=int(ran),
                history_train=[_sig6(h[0]) for h in history],
                history_val=[_sig6(h[1]) for h in history])
    return ScoreField(predict(V, obs), predict, net, info, W_init)


def train_ism_fixed_val(net, V_np, obs_np, *, val_frac, max_epochs, lr, lam1, lam2, lam_l2,
                        patience, clip_norm, stiefel=True, trace='hutchinson', n_hutch=4,
                        seed=0, split_offset=888, min_delta=1e-5, ref_np=None,
                        n_val_probes=16, history=None):
    """``ism.train_ism`` with a deterministic validation criterion for trace='hutchinson'.

    Identical to ``ism.train_ism`` (same split, ``ism.ism_step`` updates, Stiefel
    projection, early stopping and best-weight restore) except that the validation ISM
    uses ``n_val_probes`` Gaussian probes drawn ONCE (numpy default_rng(seed +
    split_offset + 1)) instead of fresh probes every epoch, so epochs are compared on the
    same criterion. ``ism.py`` is not modified (workshop reproducibility).
    ``history``: optional list, ``(train_loss, val_loss)`` appended every epoch (as in
    ``ism.train_ism``; recording does not change the result).
    Returns (selected_epoch, best_val_ism, epochs_run).
    """
    from causal_embedding.models.ism import _probe_trace, ism_step, stiefel_project
    n = len(V_np)
    perm = np.random.default_rng(seed + split_offset).permutation(n)
    n_val = max(10, int(n * val_frac))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    V_tr = tf.constant(V_np[tr_idx], dtype=tf.float32)
    O_tr = tf.constant(obs_np[tr_idx], dtype=tf.float32)
    V_val = tf.constant(V_np[val_idx], dtype=tf.float32)
    O_val = tf.constant(obs_np[val_idx], dtype=tf.float32)
    R_tr = R_val = None
    if ref_np is not None:
        R_tr = tf.constant(ref_np[tr_idx], dtype=tf.float32)
        R_val = ref_np[val_idx].astype(np.float64)
    prng = np.random.default_rng(seed + split_offset + 1)
    probes = [tf.constant(prng.standard_normal((n_val, V_np.shape[1])), dtype=tf.float32)
              for _ in range(int(n_val_probes))]

    def val_loss():
        tr_ = float(_probe_trace(net, V_val, O_val, probes)) / len(probes)
        w = net(V_val, O_val).numpy().astype(np.float64)
        half = float(np.mean(0.5 * np.sum(w * w, axis=1)))
        ref = (float(np.mean(-np.sum(V_val.numpy() * w, axis=1))) if R_val is None
               else float(np.mean(np.sum(R_val * w, axis=1))))
        return half + tr_ + ref

    _ = net(V_tr[:1], O_tr[:1])
    opt = tf.keras.optimizers.Adam(lr)
    best_val = float('inf')
    best_weights = [v.numpy().copy() for v in net.trainable_variables]
    patience_count, selected_epoch, epoch = 0, 0, 0
    for epoch in range(1, max_epochs + 1):
        tr_loss = ism_step(net, opt, V_tr, O_tr, trace=trace, n_hutch=n_hutch, lam1=lam1,
                           lam2=lam2, lam_l2=lam_l2, clip_norm=clip_norm, ref_tf=R_tr)
        if stiefel:
            stiefel_project(net)
        val = val_loss()
        if history is not None:
            history.append((tr_loss, val))
        if val < best_val - min_delta:
            best_val, selected_epoch, patience_count = val, epoch, 0
            best_weights = [v.numpy().copy() for v in net.trainable_variables]
        else:
            patience_count += 1
            if patience_count >= patience:
                break
    for v, w in zip(net.trainable_variables, best_weights):
        v.assign(w, read_value=False)
    if stiefel:
        stiefel_project(net)
    return selected_epoch, best_val, epoch


def gaussian_baseline_score(V):
    """Score of a Ledoit-Wolf Gaussian fitted to V: v -> -P (v - mu); returns (fn, info)."""
    from sklearn.covariance import LedoitWolf
    V = np.asarray(V, dtype=np.float64)
    lw = LedoitWolf().fit(V)
    mu, P = lw.location_, np.asarray(lw.precision_)
    fn = lambda V_: -(np.asarray(V_, dtype=np.float64) - mu) @ P
    return fn, {'lw_shrinkage': float(lw.shrinkage_)}


def initial_W_v(kind, rank, X, response, n_slices, n_dirs, seed, oracle_cols=None):
    """Warm start of W_v: None for 'random', else orth[directions, random].

    'sir' / 'save': ``baselines.sir_directions`` / ``save_directions`` work on
    standardised X; their directions are mapped back to X's coordinates (a / sd) before
    orthonormalising. 'dmave': the top-``rank`` directions of ``models.dmave.dmave`` on
    (X, response) (default dmave settings; already in X's coordinates); if it returns
    fewer, the rest are random. 'oracle': ``oracle_cols`` (list of (p,) true directions,
    in order; truncated to ``rank``). Extra columns are Gaussian (``pipeline._orth_init``,
    rng seed + 5555).
    """
    if kind in (None, 'random'):
        return None
    X = np.asarray(X, dtype=np.float64)
    p = X.shape[1]
    rank = rank or p
    if kind == 'oracle':
        if not oracle_cols:
            raise ValueError("init 'oracle' needs the true directions (ctx['truth'])")
        return _orth_init(list(oracle_cols), rank, p, seed)
    if kind == 'dmave':
        from causal_embedding.models.dmave import dmave
        B = dmave(X, np.asarray(response, dtype=np.float64).ravel(), rank)
        return _orth_init([B[:, j] for j in range(min(B.shape[1], rank))], rank, p, seed)
    fns = {'sir': sir_directions, 'save': save_directions}
    if kind not in fns:
        raise ValueError(f"unknown init {kind!r} {INIT_KINDS}")
    D = fns[kind](X, np.asarray(response), n_slices=n_slices, n_dirs=max(1, min(n_dirs, rank)))
    D = D / (X.std(0) + 1e-8)[:, None]
    return _orth_init([D[:, j] for j in range(D.shape[1])], rank, p, seed)


def _require_ref(ctx, method):
    ref = ctx.get('ref')
    if ref is None:
        raise ValueError(f"method {method!r} needs a reference (ctx['ref'] is None)")
    return ref


def _ref_scores(ref, V):
    return np.asarray(ref.score(V), dtype=np.float32)


def _H(D):
    return second_moment(np.asarray(D, dtype=np.float64))


def _prefixed(prefix, info):
    return {f'{prefix}_{k}': v for k, v in info.items()}


def _oracle_s_mse(ctx, V0, s_hat):
    """Diagnostic: relative error of an estimated control score (oracle 's' only)."""
    orc = ctx.get('oracle') or {}
    if 's' not in orc:
        return {}
    return {'s_score_mse': score_mse(np.asarray(s_hat, np.float64),
                                     np.asarray(orc['s'](V0), np.float64))}


def _oracle_field_mse(ctx, V0, Y0, r0, W_hat=None, b_hat=None):
    """Diagnostics (oracle callables only, never used for fitting): relative MSE of
    W_hat vs W = s - r + d and of b_hat vs b = s - r on the training points. A value
    >= 1 means the net is no better than the zero field (audit gate for b_hat / W_hat)."""
    orc = ctx.get('oracle') or {}
    if 's' not in orc:
        return {}
    b = np.asarray(orc['s'](V0), np.float64) - np.asarray(r0, np.float64)
    out = {}
    if b_hat is not None:
        b_hat = np.asarray(b_hat, np.float64)
        if np.mean(np.sum(b**2, axis=1)) > 1e-10:
            out['b_score_mse'] = score_mse(b_hat, b)
        else:       # b = 0 (rho = p(v | A=0)): relative error undefined, report E||b_hat||^2
            out['b_score_mse'] = None
            out['b_hat_sq_norm'] = float(np.mean(np.sum(b_hat**2, axis=1)))
    if W_hat is not None and 'd' in orc:
        out['w_score_mse'] = score_mse(np.asarray(W_hat, np.float64),
                                       b + np.asarray(orc['d'](V0, Y0), np.float64))
    return out


def _truth_dirs(ctx):
    """(alpha (p, k), beta (p, 1)) from ctx['truth'], or None (unit tests, real data)."""
    truth = ctx.get('truth')
    if not truth or truth.get('alpha') is None or truth.get('beta') is None:
        return None
    alpha = np.asarray(truth['alpha'], dtype=np.float64)
    alpha = alpha.reshape(len(alpha), -1)
    beta = np.asarray(truth['beta'], dtype=np.float64).reshape(-1, 1)
    return alpha, beta


def _oracle_cols(ctx, role):
    """Oracle W_v columns: [alpha, beta] for the W net, [beta, alpha] for the b net."""
    td = _truth_dirs(ctx)
    if td is None:
        return None
    a_cols = [td[0][:, j] for j in range(td[0].shape[1])]
    return a_cols + [td[1][:, 0]] if role == 'w' else [td[1][:, 0]] + a_cols


def _check_projection(cfg_net, role):
    if cfg_net.get('projection', 'trainable') == 'fixed_oracle' and cfg_net['init'] != 'oracle':
        raise ValueError(f"{role}_net: projection 'fixed_oracle' needs init 'oracle' "
                         f"(use resolve(), which normalises it), got {cfg_net['init']!r}")


def _truth_diagnostics(ctx, F):
    """Subspace cos2 of alpha / beta onto span(W_v) at epoch 0 and after training
    (``ctx['truth']`` only; {} without it)."""
    td = _truth_dirs(ctx)
    if td is None or F.W_init is None:
        return {}
    alpha, beta = td
    W0 = np.asarray(F.W_init, dtype=np.float64)
    W1 = F.net.W_v.numpy().astype(np.float64)
    return dict(init_alpha_cos2=subspace_cos2(W0, alpha),
                init_alpha_cos2_col1=subspace_cos2(W0[:, :1], alpha),
                init_beta_cos2=subspace_cos2(W0, beta),
                final_alpha_cos2=subspace_cos2(W1, alpha),
                final_beta_cos2=subspace_cos2(W1, beta))


def _fit_W(V0, Y0, ctx, cfg_w, seed, r0):
    """W = t - r: ISM net on (V0, Y0) with reference score r0 = r(V0).

    init 'sir' / 'save' / 'dmave' use (V0, Y0); 'oracle' uses orth[alpha, beta]
    (ctx['truth']). info gains the truth diagnostics when ctx['truth'] is given.
    """
    s = seed + SEED_OFFSET['w']
    _check_projection(cfg_w, 'w')
    init = initial_W_v(cfg_w['init'], cfg_w['rank'], V0, Y0, cfg_w['n_slices'],
                       ctx.get('k', 1), s, oracle_cols=_oracle_cols(ctx, 'w'))
    F = fit_score_field(V0, np.reshape(Y0, (-1, 1)), r0, cfg_w, s, init)
    F.info.update(_truth_diagnostics(ctx, F))
    return F


def _fit_b(V0, ctx, cfg_b, seed, r0):
    """b = s - r: ISM net on V0 with a zeros observation column.

    init 'sir' / 'save' / 'dmave' use (V_all, A_all) and need both treatment arms (falls
    back to the seeded random init otherwise, e.g. a control-only sample); 'oracle' uses
    orth[beta, alpha] (ctx['truth']). info gains the truth diagnostics when given.
    """
    s = seed + SEED_OFFSET['b']
    _check_projection(cfg_b, 'b')
    init = None
    if cfg_b['init'] == 'oracle':
        init = initial_W_v('oracle', cfg_b['rank'], V0, None, cfg_b['n_slices'],
                           ctx.get('k', 1), s, oracle_cols=_oracle_cols(ctx, 'b'))
    elif cfg_b['init'] not in (None, 'random') and np.unique(ctx['A_all']).size > 1:
        init = initial_W_v(cfg_b['init'], cfg_b['rank'], ctx['V_all'], ctx['A_all'],
                           cfg_b['n_slices'], ctx.get('k', 1), s)
    F = fit_score_field(V0, np.zeros((len(V0), 1)), r0, cfg_b, s, init)
    F.info.update(_truth_diagnostics(ctx, F))
    return F


def _stage2(V0, Y0, s_hat, ctx, cfg_w, seed):
    """Sasaki stage 2: ISM on (V0, Y0) with reference score s_hat(V0) -> d = t - s.

    Same settings, seed offset and init as the W net of original_ism.
    """
    return _fit_W(V0, Y0, ctx, cfg_w, seed, s_hat)


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------

def fit_oracle(V0, Y0, ctx, cfg=None, seed=0):
    """Ceiling: H = P_n[d d'] from the true d(V0, Y0)."""
    orc = ctx.get('oracle') or {}
    if 'd' not in orc:
        raise ValueError("method 'oracle' needs ctx['oracle']['d']")
    d = np.asarray(orc['d'](V0, Y0), dtype=np.float64)
    return dict(H=_H(d), d=d, info={})


def fit_baptista(V0, Y0, ctx, cfg=None, seed=0):
    """Baptista et al. (2024) Algorithm 1: one ISM net W_hat(v, y), H = P_n[W W'].

    The population target E0[W W'] equals H only when rho = p(v | A=0) (b = 0); d is
    reported as W_hat.
    """
    cfg = resolve('baptista', cfg)
    r0 = _ref_scores(_require_ref(ctx, 'baptista'), V0)
    W = _fit_W(V0, Y0, ctx, cfg['w_net'], seed, r0)
    info = {**_prefixed('w', W.info), **_oracle_field_mse(ctx, V0, Y0, r0, W_hat=W.scores)}
    return dict(H=_H(W.scores), d=W.scores, info=info)


def fit_original_ism(V0, Y0, ctx, cfg=None, seed=0):
    """Original method: b_hat (ISM on V0) and W_hat (ISM on (V0, Y0)), d_hat = W_hat - b_hat.

    info['H_matrix'] = P_n[W W'] - P_n[b b'] (matrix-subtraction readout).
    """
    cfg = resolve('original_ism', cfg)
    r0 = _ref_scores(_require_ref(ctx, 'original_ism'), V0)
    W = _fit_W(V0, Y0, ctx, cfg['w_net'], seed, r0)
    b = _fit_b(V0, ctx, cfg['b_net'], seed, r0)
    d = W.scores - b.scores
    info = {**_prefixed('w', W.info), **_prefixed('b', b.info),
            **_oracle_s_mse(ctx, V0, r0 + b.scores),
            **_oracle_field_mse(ctx, V0, Y0, r0, W_hat=W.scores, b_hat=b.scores),
            'H_matrix': _H(W.scores) - _H(b.scores)}
    return dict(H=_H(d), d=d, info=info)


def fit_original_bce(V0, Y0, ctx, cfg=None, seed=0):
    """Workshop variant: b_hat = grad log(1 - e_hat(v)) from the BCE propensity net.

    The propensity net (``models.propensity``) is fitted on (V_all, A_all); b_hat at V0 is
    ``treatment_scores(net, V0, 0)`` = -e grad eta. Valid only for rho = p_V, where
    b = s - r = grad log P(A=0 | v); other references raise ValueError.
    """
    cfg = resolve('original_bce', cfg)
    ref = _require_ref(ctx, 'original_bce')
    name = str(getattr(ref, 'name', ''))
    if not any(name == v or name.startswith(v) for v in cfg['valid_references']):
        raise ValueError(
            f"original_bce needs a p_V reference (b = grad log P(A=0|v)); got reference "
            f"{name!r}, valid: {cfg['valid_references']}")
    r0 = _ref_scores(ref, V0)
    W = _fit_W(V0, Y0, ctx, cfg['w_net'], seed, r0)

    pc = cfg['propensity']
    s = seed + SEED_OFFSET['prop']
    V_all = np.asarray(ctx['V_all'], dtype=np.float32)
    A_all = np.asarray(ctx['A_all'], dtype=np.float32)
    set_seed(s)
    net = PropensityNet(V_all.shape[1], rank=pc['rank'], hidden=tuple(pc['hidden']))
    init = initial_W_v(pc['init'], pc['rank'], V_all, A_all, pc['n_slices'], pc['rank'], s)
    if init is not None:
        net.W_A.assign(init, read_value=False)
    if pc['normalize']:
        net.normalize()
    ep, val, ran = train_propensity(
        net, V_all, A_all, val_frac=pc['val_frac'], max_epochs=pc['max_epochs'],
        lr=pc['lr'], l2=pc['l2'], patience=pc['patience'], batch_size=pc['batch_size'],
        clip_norm=pc['clip_norm'], normalize=pc['normalize'], seed=s)
    b = treatment_scores(net, np.asarray(V0, np.float32), np.zeros(len(V0), np.float32))
    d = W.scores - b
    info = {**_prefixed('w', W.info), 'prop_selected_epoch': int(ep),
            'prop_val_bce': float(val), 'prop_epochs_run': int(ran),
            **_oracle_s_mse(ctx, V0, r0 + b),
            **_oracle_field_mse(ctx, V0, Y0, r0, W_hat=W.scores, b_hat=b),
            'H_matrix': _H(W.scores) - _H(b)}
    return dict(H=_H(d), d=d, info=info)


def _regressor(rc, seed):
    if rc['learner'] == 'mlp':
        from sklearn.neural_network import MLPRegressor
        m = rc['mlp']
        return MLPRegressor(hidden_layer_sizes=tuple(m['hidden']), activation=m['activation'],
                            alpha=m['alpha'], learning_rate_init=m['learning_rate_init'],
                            max_iter=m['max_iter'], early_stopping=m['early_stopping'],
                            validation_fraction=m['validation_fraction'],
                            n_iter_no_change=m['n_iter_no_change'], random_state=seed)
    if rc['learner'] == 'kernel_ridge':
        from sklearn.kernel_ridge import KernelRidge
        k = rc['kernel_ridge']
        return KernelRidge(kernel=k['kernel'], alpha=k['alpha'], gamma=k['gamma'])
    raise ValueError(f"unknown residualization learner {rc['learner']!r}")


def cross_fit_regression(X, T, rc, seed):
    """K-fold cross-fitted predictions of E[T | X] (T: (n, m)); targets standardised per fold."""
    X = np.asarray(X, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    n = len(X)
    folds = np.array_split(np.random.default_rng(seed).permutation(n), rc['n_folds'])
    pred = np.zeros_like(T)
    for j, te in enumerate(folds):
        tr = np.setdiff1d(np.arange(n), te)
        mu, sd = T[tr].mean(0), T[tr].std(0) + 1e-8
        reg = _regressor(rc, seed + j).fit(X[tr], (T[tr] - mu) / sd)
        pred[te] = reg.predict(X[te]).reshape(len(te), -1) * sd + mu
    return pred


def fit_residualized(V0, Y0, ctx, cfg=None, seed=0):
    """Residualized: W_hat, then cross-fitted m_W(V) ~ E[W_hat | V], d_hat = W_hat - m_W.

    With regression.project the r' coordinates C = W_hat Q (Q = orth(W_v)) are
    regressed and m_W = m_C Q' (W_hat = C Q' exactly).
    """
    cfg = resolve('residualized', cfg)
    rc = cfg['regression']
    r0 = _ref_scores(_require_ref(ctx, 'residualized'), V0)
    W = _fit_W(V0, Y0, ctx, cfg['w_net'], seed, r0)
    Wh = W.scores.astype(np.float64)
    s = seed + SEED_OFFSET['resid']
    if rc['project']:
        Q = np.linalg.qr(W.net.W_v.numpy().astype(np.float64))[0]
        m = cross_fit_regression(V0, Wh @ Q, rc, s) @ Q.T
    else:
        m = cross_fit_regression(V0, Wh, rc, s)
    d = Wh - m
    ss_tot = np.sum((Wh - Wh.mean(0))**2)
    info = {**_prefixed('w', W.info),
            **_oracle_field_mse(ctx, V0, Y0, r0, W_hat=Wh, b_hat=m),
            'resid_r2': float(1.0 - np.sum(d**2) / (ss_tot + 1e-30))}
    return dict(H=_H(d), d=d, info=info)


def fit_residualized_projected(V0, Y0, ctx, cfg=None, seed=0):
    """Residualized with a LOW-DIMENSIONAL regression: W_hat (shared W net), Q = orth(W_v),
    C = W_hat Q (= psi(Q'V, Y) up to the Q / W_v rotation; r' columns) regressed on
    Z = V Q (r' columns, not p) with K-fold cross-fitting, m_W = m_C(V Q) Q',
    d_hat = W_hat - m_W.

    This is a new low-dimensional approximation, not an equivalence with
    ``residualized``: it assumes span(W_v) carries the information needed for
    E[W_hat | V] (true when E[W | V] = b depends on V only through W_v'V, e.g. b spans
    beta and beta is in span(W_v)). Settings: 'w_net' (= W_NET) and 'regression' (keys
    of RESIDUAL, default MLP hidden [32, 32]; 'project' must be True).
    """
    cfg = resolve('residualized_projected', cfg)
    rc = cfg['regression']
    if not rc['project']:
        raise ValueError("residualized_projected always regresses the projected "
                         "coordinates; regression.project must be True")
    r0 = _ref_scores(_require_ref(ctx, 'residualized_projected'), V0)
    W = _fit_W(V0, Y0, ctx, cfg['w_net'], seed, r0)
    Wh = W.scores.astype(np.float64)
    Q = np.linalg.qr(W.net.W_v.numpy().astype(np.float64))[0]
    Z = np.asarray(V0, dtype=np.float64) @ Q
    m = cross_fit_regression(Z, Wh @ Q, rc, seed + SEED_OFFSET['resid']) @ Q.T
    d = Wh - m
    ss_tot = np.sum((Wh - Wh.mean(0))**2)
    info = {**_prefixed('w', W.info),
            **_oracle_field_mse(ctx, V0, Y0, r0, W_hat=Wh, b_hat=m),
            'resid_r2': float(1.0 - np.sum(d**2) / (ss_tot + 1e-30))}
    return dict(H=_H(d), d=d, info=info)


def oracle_conditional_mean(predict, V, m_v, noise_sd, n_nodes):
    """E[f(v, Y) | V = v] for Y | V = v ~ N(m(v), noise_sd^2) by Gauss-Hermite quadrature:
    (1/sqrt(pi)) sum_j w_j f(v, m(v) + sqrt(2) noise_sd x_j) with (x_j, w_j) =
    ``numpy.polynomial.hermite.hermgauss(n_nodes)`` (exact for f polynomial in y of
    degree <= 2 n_nodes - 1). predict(V, y) -> (n, p); m_v: (n,). Returns (n, p) float64.
    """
    x, w = np.polynomial.hermite.hermgauss(int(n_nodes))
    m_v = np.asarray(m_v, dtype=np.float64).ravel()
    out = 0.0
    for xj, wj in zip(x, w):
        y = m_v + np.sqrt(2.0) * float(noise_sd) * xj
        out = out + wj * np.asarray(predict(V, y), dtype=np.float64)
    return out / np.sqrt(np.pi)


def fit_residualized_oracle(V0, Y0, ctx, cfg=None, seed=0):
    """Diagnostic residualization with the TRUE outcome model: m_W(v) = E[W_hat(v, Y) |
    V = v, A = 0] with Y | V, A=0 ~ N(m(v), noise_sd^2) (``ctx['oracle']['m']``,
    ``ctx['oracle']['noise_sd']``; DGP truth), by Gauss-Hermite quadrature with
    ``n_nodes`` evaluations of the shared W net (``oracle_conditional_mean``);
    d_hat = W_hat - m_W. Isolates the regression error of ``residualized``: with
    W_hat = W this returns d exactly (E[d | V] = 0). Not a feasible estimator.
    """
    cfg = resolve('residualized_oracle', cfg)
    orc = ctx.get('oracle') or {}
    if 'm' not in orc or orc.get('noise_sd') is None:
        raise ValueError("method 'residualized_oracle' needs ctx['oracle']['m'] and "
                         "ctx['oracle']['noise_sd']")
    r0 = _ref_scores(_require_ref(ctx, 'residualized_oracle'), V0)
    W = _fit_W(V0, Y0, ctx, cfg['w_net'], seed, r0)
    Wh = W.scores.astype(np.float64)
    m = oracle_conditional_mean(W.predict, V0, orc['m'](V0), orc['noise_sd'], cfg['n_nodes'])
    d = Wh - m
    ss_tot = np.sum((Wh - Wh.mean(0))**2)
    info = {**_prefixed('w', W.info),
            **_oracle_field_mse(ctx, V0, Y0, r0, W_hat=Wh, b_hat=m),
            'resid_r2': float(1.0 - np.sum(d**2) / (ss_tot + 1e-30))}
    return dict(H=_H(d), d=d, info=info)


def fit_sasaki_nn(V0, Y0, ctx, cfg=None, seed=0):
    """Neural LSGDR (Sasaki et al. 2015): s_hat by ISM with ref = 0 (score matching of
    p(v | A=0), full-rank s_net), then d_hat by ISM with ref_np = s_hat(V0).

    Stage 2 uses the W-net settings of original_ism ('w_net').
    """
    cfg = resolve('sasaki_nn', cfg)
    sc = cfg['s_net']
    base = sc.get('baseline', 'none')
    if base == 'gaussian_lw':
        g_fn, g_info = gaussian_baseline_score(V0)
        r_base = g_fn(V0)
    elif base == 'none':
        r_base, g_info = np.zeros(np.shape(V0)), {}
    else:
        raise ValueError(f"unknown s_net baseline {base!r} (gaussian_lw | none)")
    sn = fit_score_field(V0, np.zeros((len(V0), 1)), r_base, sc, seed + SEED_OFFSET['s'],
                         initial_W_v(sc['init'], sc['rank'], V0, Y0, sc['n_slices'],
                                     ctx.get('k', 1), seed + SEED_OFFSET['s']))
    s_hat = r_base + sn.scores
    D = _stage2(V0, Y0, s_hat, ctx, cfg['w_net'], seed)
    info = {**_prefixed('s', sn.info), **_prefixed('s', g_info), **_prefixed('w', D.info),
            **_oracle_s_mse(ctx, V0, s_hat)}
    if base == 'gaussian_lw':
        info.update(_prefixed('s_baseline_only', _oracle_s_mse(ctx, V0, r_base)))
    return dict(H=_H(D.scores), d=D.scores, info=info)


def fit_ref_sasaki_nn(V0, Y0, ctx, cfg=None, seed=0):
    """Reference-aware Sasaki: s_hat = r + b_hat (b_hat as in original_ism), then d_hat by
    ISM with ref_np = s_hat(V0) (stage 2 = W-net settings of original_ism)."""
    cfg = resolve('ref_sasaki_nn', cfg)
    r0 = _ref_scores(_require_ref(ctx, 'ref_sasaki_nn'), V0)
    b = _fit_b(V0, ctx, cfg['b_net'], seed, r0)
    s_hat = r0 + b.scores
    D = _stage2(V0, Y0, s_hat, ctx, cfg['w_net'], seed)
    info = {**_prefixed('b', b.info), **_prefixed('w', D.info),
            **_oracle_s_mse(ctx, V0, s_hat),
            **_oracle_field_mse(ctx, V0, Y0, r0, b_hat=b.scores)}
    return dict(H=_H(D.scores), d=D.scores, info=info)


class _BestWeights(tf.keras.callbacks.Callback):
    """Keep the weights of the epoch with the lowest val_loss; restore them at the end."""

    def __init__(self, patience):
        super().__init__()
        self.patience = patience

    def on_train_begin(self, logs=None):
        self.best, self.best_epoch, self.wait = np.inf, 0, 0
        self.weights = self.model.get_weights()

    def on_epoch_end(self, epoch, logs=None):
        val = logs['val_loss']
        if val < self.best:
            self.best, self.best_epoch, self.wait = val, epoch + 1, 0
            self.weights = self.model.get_weights()
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True

    def on_train_end(self, logs=None):
        self.model.set_weights(self.weights)


def fit_mean_regression(V, y, rc, seed):
    """TF MLP m(v) ~ E[y | V = v] (MSE + L2, Adam, validation early stopping).

    Returns (m(V) -> (n,), grad(V) -> (n, p) input gradient via GradientTape, info).
    y is standardised for training and mapped back.
    """
    set_seed(seed)
    V = np.asarray(V, dtype=np.float32)
    y = np.asarray(y, dtype=np.float64).ravel()
    ym, ys = float(y.mean()), float(y.std() + 1e-8)
    z = ((y - ym) / ys).astype(np.float32)[:, None]
    n = len(V)
    perm = np.random.default_rng(seed + rc['split_offset']).permutation(n)
    n_val = max(10, int(n * rc['val_frac']))
    va, tr = perm[:n_val], perm[n_val:]
    reg = tf.keras.regularizers.l2(rc['l2'])
    model = tf.keras.Sequential(
        [tf.keras.layers.Dense(h, activation=rc['activation'], kernel_regularizer=reg)
         for h in rc['hidden']] + [tf.keras.layers.Dense(1)])
    model.build((None, V.shape[1]))
    model.compile(optimizer=tf.keras.optimizers.Adam(rc['lr']), loss='mse')
    cb = _BestWeights(rc['patience'])
    hist = model.fit(V[tr], z[tr], validation_data=(V[va], z[va]), epochs=rc['max_epochs'],
                     batch_size=rc['batch_size'], shuffle=True, verbose=0, callbacks=[cb])

    def m_fn(V_):
        return ym + ys * model(tf.constant(V_, tf.float32)).numpy().ravel().astype(np.float64)

    def grad_fn(V_):
        V_tf = tf.constant(V_, tf.float32)
        with tf.GradientTape() as t:
            t.watch(V_tf)
            out = tf.reduce_sum(model(V_tf))
        return ys * t.gradient(out, V_tf).numpy().astype(np.float64)

    info = dict(reg_selected_epoch=int(cb.best_epoch), reg_val_mse=float(cb.best) * ys**2,
                reg_epochs_run=len(hist.history['loss']))
    return m_fn, grad_fn, info


def fit_opg_nn(V0, Y0, ctx, cfg=None, seed=0):
    """Regression OPG: H = P_n[grad m grad m'] with m the MLP fit of E[Y | V] (central
    mean subspace, not the central subspace). d is None."""
    cfg = resolve('opg_nn', cfg)
    _, grad_fn, info = fit_mean_regression(V0, Y0, cfg['regression'], seed + SEED_OFFSET['reg'])
    return dict(H=_H(grad_fn(V0)), d=None, info=info)


def fit_direct_gaussian(V0, Y0, ctx, cfg=None, seed=0):
    """Gaussian MLE q(y | v) = N(m(v), sigma2): d_hat = (y - m)/sigma2 grad m.

    m is the same MLP as opg_nn (same seed -> same fit); sigma2 = in-sample mean squared
    residual on the control sample (MLE given m).
    """
    cfg = resolve('direct_gaussian', cfg)
    m_fn, grad_fn, info = fit_mean_regression(V0, Y0, cfg['regression'],
                                              seed + SEED_OFFSET['reg'])
    res = np.asarray(Y0, dtype=np.float64).ravel() - m_fn(V0)
    sigma2 = float(np.mean(res**2))
    d = (res / sigma2)[:, None] * grad_fn(V0)
    return dict(H=_H(d), d=d, info={**info, 'sigma2': sigma2})


ESTIMATORS = {
    'oracle': fit_oracle,
    'baptista': fit_baptista,
    'original_ism': fit_original_ism,
    'original_bce': fit_original_bce,
    'residualized': fit_residualized,
    'residualized_projected': fit_residualized_projected,
    'residualized_oracle': fit_residualized_oracle,
    'sasaki_nn': fit_sasaki_nn,
    'ref_sasaki_nn': fit_ref_sasaki_nn,
    'opg_nn': fit_opg_nn,
    'direct_gaussian': fit_direct_gaussian,
}
