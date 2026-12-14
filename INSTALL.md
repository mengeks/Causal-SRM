# causal-embedding: installation and usage

`causal_embedding` estimates low-dimensional **prognostic** and **treatment**
directions in covariate space with score-ratio dimension reduction. Score
networks are trained by binary cross-entropy (treatment) and implicit score
matching (treatment and outcome jointly). Subtracting the treatment score from
the joint score, sample by sample, isolates the directions that drive the
control outcome.

To reproduce the paper, see [README.md](README.md). This file covers using
the package on your own data.

## Installation

Python 3.9 or 3.10, TensorFlow 2.10–2.15 (Keras 2 API).

```bash
pip install git+https://github.com/mengeks/causal-embedding.git
```

For development, or to run the paper scripts, install from a clone.

```bash
git clone https://github.com/mengeks/causal-embedding.git
cd causal-embedding
uv sync                      # exact versions from uv.lock (TensorFlow 2.10.0, CPU)
# or: python -m venv .venv && .venv/bin/pip install -e .
```

`pyproject.toml` lists the supported version ranges. `uv.lock` pins the
versions that produced `outputs/`: Python 3.9, TensorFlow 2.10.0, NumPy 1.24.2,
SciPy 1.11.3, scikit-learn 1.6.1, pandas 2.0.1 and PyYAML 6.0. TensorFlow uses
a CUDA GPU automatically when it has a compatible build and driver. The lockfile
does not install CUDA. Set `CUDA_VISIBLE_DEVICES=""` to force CPU.

## Minimum working example

```python
import numpy as np
from causal_embedding.models.pipeline import fit_directions
from causal_embedding.simulations.dgp import gen_rank1, make_rank1_directions
from causal_embedding.utils.config import pipeline_defaults

# Mock data: quadratic single-index DGP (p = 30, n = 500)
alpha, beta = make_rank1_directions(p=30, q=5)
X, A, Y, _ = gen_rank1(n=500, alpha=alpha, beta=beta, seed=1)

cfg = pipeline_defaults()                 # paper settings (configs/default.yaml)
fit = fit_directions(X, A, Y, cfg, seed=1)

cos2 = lambda u, v: float((u @ v) ** 2 / ((u @ u) * (v @ v)))
print(f"prognostic direction: cos2 = {cos2(fit['alpha'], alpha):.3f}")
print(f"treatment direction:  cos2 = {cos2(fit['beta'], beta):.3f}")

# One-dimensional prognostic representation (directions refer to standardised X)
Xs = (X - X.mean(0)) / (X.std(0) + 1e-8)
prognostic_score = Xs @ fit['alpha']
```

This takes one to two minutes on two CPU threads and prints squared cosines
near 0.9 for both directions (0.921 and 0.870 when tested). For your own data, pass `X` (n × p), a binary `A`,
and `Y`. Change settings by editing the `cfg` dict, for example:

- `cfg['init']['method'] = 'lasso'` uses a LASSO warm start, the better choice
  when the mechanisms are close to linear.
- `cfg['joint']['rank'] = 3` widens the joint-score bottleneck.
- `cfg['dims'] = {'alpha': 2, 'beta': 2}` estimates 2-d subspaces. Set the
  ranks to match (`treatment.rank` 2, `joint.rank` 4) and use a warm start with
  several directions, e.g. `init.method = 'sir_save'` with
  `baselines.hybrid_weight`. See `configs/experiments/nonlinear_rank2.yaml`.

`fit_directions` returns:

| key | content |
|---|---|
| `alpha`, `beta` | unit prognostic / treatment directions (standardised covariates); p × k orthonormal matrices when `cfg['dims']` asks for k > 1 |
| `alpha0`, `beta0` | warm-start directions (SAVE or LASSO) |
| `H0` | H₀ matrices: `per_sample` (used), `difference_ctrl`, `difference_all` |
| `w_A`, `d` | treatment scores (all units), per-sample differences (controls) |
| `info` | selected epochs and validation losses |

- `cfg['init']['beta_method'] = 'lasso'` takes the treatment warm start from
  L1-logistic regression while `init.method` sets the outcome one;
  `cfg['init']['alpha_methods'] = ['save', 'lasso']` puts several outcome warm
  starts in the joint bottleneck (set `joint.rank` to 1 + their number).
- Correlated, non-Gaussian covariates (e.g. clinical measurements): transform
  each covariate to normal scores first, then set
  `cfg['whiten'] = {'shrinkage': 0.0, 'min_eig': 0.2}` and the same
  `cfg['baselines']['whiten']`. The networks and SAVE/SIR then run on whitened
  principal components with eigenvalue ≥ 0.2 (near-singular directions
  dropped), which the N(0, I) reference of the ISM objective needs; directions
  are still returned in standardised-covariate coordinates. Judge recovery by
  `utils.metrics.index_corr2` (Corr² of the indices), not by cosines. See
  `configs/experiments/wdbc_quadratic.yaml` and research note A11.
- `cfg['joint']['reference'] = {'density': 'gmm', 'max_components': 4,
  'covariance_type': 'tied'}` replaces the N(0, I) reference by a Gaussian
  mixture fitted to the (whitened) covariates.

To estimate the ATT adjusting for the learned index `X_std @ alpha`, use
`causal_embedding.models.att` (cross-fitted outcome regression, odds weighting
and AIPW, with the effective sample size of the control weights):

```python
from causal_embedding.models.att import cross_fit, att_from_nuisances
from causal_embedding.models.baselines import standardize
cfg_att = dict(folds=5, spline_knots=6, spline_logit_C=1.0, clip=1e-3)
z = standardize(X) @ fit['alpha']
m0, e = cross_fit(z, A, Y, 'index', cfg_att, seed=0)
print(att_from_nuisances(A, Y, m0, e))   # OR, IPW, AIPW, ess (ESS/n0), odiv, max_w
```

The R estimators of Clivio et al. are in `experiments/clivio/`.

## Package map

```text
src/causal_embedding/
├── default.yaml                 # symlink to configs/default.yaml (shipped defaults)
├── models/
│   ├── pipeline.py              # fit_directions (real data), run_pipeline (simulation + evaluation)
│   ├── propensity.py            # BCE propensity network, treatment scores w_A
│   ├── ism.py                   # implicit score matching: exact-QR / Hutchinson trace, Stiefel step
│   ├── score_ratio_reduction.py # ScoreRatioNet bottleneck network (Baptista et al.), ScoreRatioDR
│   ├── baselines.py             # SAVE, SIR, LASSO / L1-logistic directions; whitening
│   └── att.py                   # ATT given a representation: OR, odds-IPW, AIPW, ESS, overlap
├── simulations/
│   ├── dgp.py                   # linear (Clivio et al.) and nonlinear DGPs, oracle scores
│   └── semisynthetic.py         # WDBC covariates (data/raw/wdbc) + simulated treatment / outcomes
└── utils/                       # config merging and hashing, metrics, seeding and provenance
```

Extension points:

- New treatment-score models go in `models/propensity.py` and are selected in
  `pipeline.fit_treatment`.
- New warm starts go in `pipeline.initial_directions`.
- New DGPs go in `simulations/dgp.py`, together with the `simulate` dispatcher.

## AMS journal-experiment modules

Estimators of H = E0[d d'] (d = grad_v log q(y | v) on the control sample) for the AMS
journal experiments. Every method has the same interface,
`fit(V0, Y0, ctx, cfg, seed) -> dict(H=(p, p), d=(n0, p) or None, info=dict)`, where
`ctx = dict(ref=Reference or None, V_all, A_all, Y_all, k, oracle, truth)`; the directions
are the top-k eigenvectors of H (`utils.metrics.top_eigvecs`). `ctx['truth'] = {alpha,
beta}` (set by the runner) is used only by the W-net `init: oracle` /
`projection: fixed_oracle` ablation settings and by the `w_/b_init_*`, `*_final_*`
diagnostics, never by a default method; `residualized_oracle` (diagnostic) uses
`ctx['oracle']['m']` and `['noise_sd']`.

```text
src/causal_embedding/
├── simulations/ams_dgp.py      # DGP ams_mixture_v1 (non-Gaussian V = QZ, default p = 100), oracle
│                               #   scores, m(v) and noise_sd (make_oracle)
├── models/
│   ├── ism.py                  # (shared) train_ism / train_ism_fixed_val; optional history=
│   │                           #   list records the per-epoch (train, val) losses
│   ├── reference.py            # references rho: oracle_marginal, oracle_control, gaussian,
│   │                           #   external (FastICA + 1-D mixtures, or GMM, fitted on V_ext)
│   ├── ams_estimators.py       # oracle, baptista, original_ism, residualized,
│   │                           #   residualized_projected, residualized_oracle, sasaki_nn,
│   │                           #   ref_sasaki_nn; paused (in no round-2 grid): original_bce,
│   │                           #   opg_nn, direct_gaussian. W-net settings (W_NET) include
│   │                           #   init random|sir|save|dmave|oracle, epoch_scale and
│   │                           #   projection trainable|fixed_oracle (normalize_settings)
│   ├── lsgdr.py                # sasaki_rbf: LSGDR (Sasaki et al. 2015), MATLAB translation
│   ├── cim.py                  # yao_cim: CIM (Yao et al. 2019), from the paper
│   ├── dmave.py                # dmave: csMAVE (Xia 2007), CRAN MAVE translation
│   └── ams_registry.py         # method name -> fit callable, version, uses_reference;
│                               #   settings resolution over module defaults
└── utils/ams_config.py         # experiment configs (base chains, fast overrides), DGP sweep
                                #   axis grid.dgp, method variants (method_variants /
                                #   variant_grid labels), suites, job grid, data / fit hashes,
                                #   output layout, atomic I/O
scripts/run/run_ams.py          # runner: one or more configs / --suite, deduplicated by
                                #   (fit_hash, seed)
scripts/summarize/summarize_ams.py  # per-config validated tables (MCSEs, paired comparisons)
scripts/summarize/build_master.py   # suite -> round2/master_results.csv + per-experiment tables
```

Minimum working example (Baptista's one-network estimator vs the original two-network
method with the oracle marginal reference, toy size):

```python
from causal_embedding.simulations.ams_dgp import simulate_ams
from causal_embedding.models.reference import build_reference
from causal_embedding.models import ams_registry as reg
from causal_embedding.utils.metrics import subspace_cos2, top_eigvecs

data = simulate_ams({'p': 10, 'n': 600, 'n_ext': 2000}, seed=1)
ref = build_reference({'kind': 'oracle_marginal'}, data, seed=1)
c = data['A'] == 0
ctx = dict(ref=ref, V_all=data['X'], A_all=data['A'], Y_all=data['Y'], k=1,
           oracle=data['oracle'])
for m in ('baptista', 'original_ism', 'dmave'):
    out = reg.get_fit(m)(data['X'][c], data['Y'][c], ctx, reg.resolve(m), seed=1)
    print(m, subspace_cos2(top_eigvecs(out['H'], 1)[0], data['alpha']))
```

New AMS methods: implement the interface as `fit_<name>(V0, Y0, ctx, cfg, seed)` in a
module under `models/` that defines `DEFAULTS` (the method's settings; or a dict keyed by
method name) and `METHOD_VERSION` (or per-method `METHOD_VERSIONS = {name: int}`), add
`METHODS['<name>'] = MethodSpec('<module>', 'fit_<name>', uses_reference)` to
`ams_registry.py` (version and defaults are read from the module), add its documented
defaults to `configs/ams/default.yaml`, and list it in the experiment config's
`grid.methods`; the runner then fits only the new method and reuses all other fits. A
setting variant of an existing method needs no code: define it in the config
(`method_variants` or `variant_grid`, see `configs/ams/default.yaml`); its fit hash uses
the base method and resolved settings, so a variant equal to the default reuses the
plain method's fits. Bump
the method's version whenever its behaviour changes (also through shared defaults).
