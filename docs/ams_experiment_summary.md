# AMS simulation study: design and pilot results

## Round 2 (2026-12-14)

The full round-2 suite has been run: 6120 fits, 20 paired seeds, n = 1000,
p ∈ {5, 10, 20, 30, 50, 100}, 0 errors. Results and training diagnostics are in
[ams_round2_results.md](ams_round2_results.md), with tables in
`outputs/tables/ams/round2/`. Two pilot conclusions changed. At γ = 3, p = 20,
original_ism's edge over Baptista is about half the pilot effect and does not hold at
other p; residualized is the robust winner at p ≤ 30 (in alpha_cos2 and, more strongly,
in ATT error). All NN estimators fail at
p ≥ 50 because the W net cannot learn its projection there; dMAVE does not have this
problem. The pilot text below is kept for reference.

Status (2026-12-11): the pipeline is complete and tested. **All results below are 3-replicate
pilots at n = 1000**; the full grid (20 replicates, n ∈ {1000, 2000}) has not been run.
The tables are in `outputs/tables/ams/pilot_round1/` (moved from `partial/` in round 2) and
the fits in `outputs/ams/`. Round 2 (`configs/ams/paper/suite.yaml`, brief
`refs/notes/ams_round2_brief.md`) supersedes the experiment list in section 5 and reuses the
pilot cohorts and the fits of unchanged methods. How to run everything is in [README.md](../README.md#ams-journal-experiments).

## 1. Target and notation

All estimators use the control sample {(V_i, Y_i) : A_i = 0}.

- s = ∇_v log p(v | A=0), t = ∇_v log p(v | A=0, y), d = t − s = ∇_v log q(y | v).
- The reference ρ has score r. Then b = s − r and W = t − r = b + d.
- Target: **H = E0[d dᵀ] = E0[(W − b)(W − b)ᵀ]**. Every method returns Ĥ, and the
  directions are its top-k eigenvectors.

## 2. Data-generating process `ams_mixture_v1`

| Component | Specification |
|---|---|
| Covariates | V = QZ, Q Haar orthogonal; Z_j iid ½N(−0.8, 0.36) + ½N(0.8, 0.36) (non-Gaussian, Var = 1) |
| Treatment | logit e(V) = c + γ(βᵀV)², γ = 1, c set so that P(A=1) = 0.3 |
| Outcome | Y(0) = (αᵀV)² + ε, ε ~ N(0, 1); Y(1) = Y(0) + 0.5 |
| Geometry | k = 1, αᵀβ = 0.75 (so cos²(α, β) = 0.5625) |
| Dimension | p = 30 (main); sweep p ∈ {30, 50, 100} |
| Sample size | n ∈ {1000, 2000}; n0 ≈ 0.7n controls |
| External sample | V_ext ~ p_V, n_ext = 20000 (unlabelled; used only by the `external` reference) |

The treatment and outcome directions overlap, so a method that picks up b (which points along β)
in place of d (which points along α) still scores cos²(α, β) ≈ 0.56 on alpha. Read `alpha_cos2`
together with `beta_cos2` for that reason.

## 3. References ρ

| Label | ρ | b = s − r |
|---|---|---|
| `oracle_marginal` | p_V (true marginal) | rank 1, along β |
| `oracle_control` | p(v \| A=0) | 0 (Baptista = ours in population) |
| `external` | FastICA + per-source 2-component GMM fitted on V_ext | ≈ rank 1 + estimation error |
| `gaussian` | N(0, I) (misspecified) | ≈ full rank |

## 4. Methods

Methods share components and are not recoded. All score-ratio networks are `ScoreRatioNet`
trained with `ism.train_ism`, using a low-rank W_v with a Stiefel constraint, a tanh MLP and a
SAVE warm start. Wherever a method has a W network it is the same network: same settings, same
initial weights and same validation split.

| Name | Method | Ĥ |
|---|---|---|
| `original_ism` | Ours: ŵ and b̂ from two score-ratio ISM nets | Pn[(Ŵ − b̂)(Ŵ − b̂)ᵀ]; matrix-subtraction readout Pn[ŴŴᵀ] − Pn[b̂b̂ᵀ] recorded too |
| `original_bce` | Ours, workshop variant: b̂ = ∇ log(1 − ê) from a BCE propensity net (valid for ρ = p_V only) | Pn[(Ŵ − b̂)(Ŵ − b̂)ᵀ] |
| `residualized` | Ours: b̂ replaced by m̂_W(V), a 5-fold cross-fitted MLP regression of Ŵ on V | Pn[(Ŵ − m̂_W)(Ŵ − m̂_W)ᵀ] |
| `baptista` | Baptista et al.: one net W | Pn[ŴŴᵀ] |
| `sasaki_rbf` | Sasaki et al. 2015 LSGDR, translated from the authors' MATLAB (parity ≤ 4e-10) | Pn[d̂d̂ᵀ] |
| `sasaki_nn` | Sasaki's two-stage estimator with our low-rank net (ŝ by ISM, then d̂ with ref ŝ) | Pn[d̂d̂ᵀ] |
| `ref_sasaki_nn` | Reference-aware Sasaki: ŝ = r + b̂, then d̂ with ref ŝ | Pn[d̂d̂ᵀ] |
| `yao_cim` | Yao et al. 2019 CIM (KDE, f² surrogate), from the paper (code not public) | Σ π̂_ℓ J₂(p̂_ℓ) − J₂(p̂) |
| `dmave` | dMAVE / csMAVE, translated from CRAN `MAVE` (parity ≤ 7e-11) | B̂B̂ᵀ |
| `opg_nn` | Regression OPG (MLP m̂) | Pn[∇m̂ ∇m̂ᵀ] (central mean subspace) |
| `direct_gaussian` | Direct outcome model q = N(m̂(v), σ̂²) | Pn[d̂d̂ᵀ] |
| `oracle` | True d | Pn[ddᵀ] (ceiling) |

Reference-free methods are fitted once per cohort, not once per reference. `original_bce` is not
run with the gaussian reference.

## 5. Experiments

| Experiment | Question | Config | Grid |
|---|---|---|---|
| Main | All methods, p = 30 | `configs/ams/paper/main.yaml` | 12 methods × {oracle_marginal, external, gaussian} × n ∈ {1000, 2000} × 20 reps |
| Dimension sweep | Where does each method break down? | `main.yaml`, `dimension_p50.yaml`, `dimension_p100.yaml` | main grid at p ∈ {30, 50, 100} |
| Sasaki vs ours | Isolate the estimation strategy from the learner | `sasaki_vs_original.yaml` | sasaki_rbf, sasaki_nn, ref_sasaki_nn, original_ism (fits shared with main) |
| Baptista vs ours | Does subtracting b help? | `baptista_vs_original.yaml` | baptista, original_ism, residualized × {oracle_control, oracle_marginal, external, gaussian}; **p = 20, γ = 3** |
| Residualization | Score-net b̂ vs regression m̂_W vs BCE b̂; pointwise vs matrix subtraction | `residualization.yaml` | original_ism, residualized, original_bce (fits shared with main) |

The Baptista comparison uses its own DGP. With γ = 1, b is small next to d: the population
top eigenvector of E0[WWᵀ] is α up to cos² 0.995 for every reference, so the two methods
coincide. With γ = 3 that cos² drops to about 0.92.

Metrics per fit:
- `alpha_cos2` / `beta_cos2`: cos² between the top eigenvector of Ĥ and α / β.
- `h_norm_err` = ‖Ĥ/tr Ĥ − H₀/tr H₀‖_F, against the oracle Pn[ddᵀ].
- `score_mse`: relative MSE of d̂ against the true d.
- Network diagnostics `w_/b_/s_score_mse`. A value ≥ 1 means the network is no better than
  the zero field.
- ATT RMSE and bias (OR, IPW, AIPW) using the learned 1-D index.
- Benchmark ATTs: oracle index αᵀV, balancing index βᵀV, full covariates, unadjusted.

## 6. Pilot results (n = 1000, 3 replicates, medians)

### 6.1 Main experiment and dimension sweep: alpha cos² (reference `oracle_marginal`)

| Method | p = 30 | p = 50 | p = 100 |
|---|---|---|---|
| oracle | 1.00 | 1.00 | 1.00 |
| original_ism | 0.89 | 0.54* | 0.42* |
| original_bce | 0.92 | 0.53* | 0.13 |
| residualized | 0.93 | 0.11 | 0.07 |
| baptista | 0.92 | 0.29 | 0.13 |
| ref_sasaki_nn | 0.93 | 0.31 | 0.13 |
| sasaki_nn | 0.95 | 0.26 | 0.10 |
| sasaki_rbf | 0.00 | 0.01 | 0.00 |
| yao_cim | 0.93 | 0.81 | 0.13 |
| dmave | **0.97** | **0.92** | **0.82** |
| opg_nn | 0.05 | 0.05 | 0.00 |
| direct_gaussian | 0.04 | 0.05 | 0.00 |

\* These values pick up β, not α (see 6.2). The external and gaussian references give the same
picture: at p = 30 every score-ratio method falls in 0.93–0.94, and the ranking at p ≥ 50 is
unchanged.

AIPW ATT RMSE, oracle_marginal reference:

| p | dmave | yao_cim | original_ism | baptista | balancing index βᵀV | oracle index αᵀV | unadjusted |
|---|---|---|---|---|---|---|---|
| 30 | 0.05 | 0.20 | 0.41 | 0.40 | 0.31 | 0.12 | 0.82 |
| 50 | 0.04 | 0.17 | 0.21 | 0.70 | 0.20 | 0.04 | 0.84 |
| 100 | 0.28 | 0.78 | 0.61 | 0.87 | 0.63 | 0.06 | 0.80 |

### 6.2 Findings

1. **At p = 30 the score-ratio methods all work and are tied.** alpha cos² is about 0.93 for
   ours, Baptista and both Sasaki-NN variants. The W net beats the zero field there
   (w_score_mse 0.80). With γ = 1, b is too small for its subtraction to matter, as the
   population check predicted. dMAVE (0.97) and CIM (0.93) are as good or better.
2. **At p ≥ 50 the score-ratio W net fails** (w_score_mse 1.00–1.04 under every reference). Every method that relies
   on it alone collapses towards chance: Baptista, residualized and both Sasaki-NN variants.
3. **original_ism's apparent advantage at p ≥ 50 is an artifact.** Its top eigenvector has
   beta_cos2 ≈ 0.80 at p = 50, and its alpha_cos2 ≈ 0.54 matches cos²(α, β) = 0.56. With
   Ŵ ≈ 0, d̂ = Ŵ − b̂ ≈ −b̂, and b̂ points along β. The b net does learn (b_score_mse
   0.67–0.86). The same artifact explains its good ATT at p = 50: it is matching on the
   balancing score βᵀV. Its paired wins over Baptista and ref-Sasaki at p ≥ 50 (+0.23 to +0.33
   alpha cos²) must not be read as a methodological gain.
4. **dMAVE is the strongest competitor at every p**, and it is the only method still usable at
   p = 100. CIM is good up to p = 50 and fails at p = 100, where its KDE degenerates.
5. **Three baselines fail even at p = 30 and need investigation before the full run.**
   - `opg_nn` and `direct_gaussian` sit at chance level. A mean-regression gradient should find
     α when E[Y | V] = (αᵀV)², so this points to the regression MLP rather than to the method.
   - `sasaki_rbf` (the faithful LSGDR port) works at p = 10 but fails from p = 30 on. The MATLAB
     default kernel widths σ ∈ [3, 10] are probably too narrow, since inter-point distances grow
     like √(2p).
6. **Matrix subtraction is worse than pointwise subtraction.** The H_matrix readout of
   original_ism gives 0.85 against 0.89 for pointwise at p = 30, and 0.17 against 0.54 at p = 50.

### 6.3 Baptista vs ours (p = 20, γ = 3)

| Reference | baptista | original_ism | residualized | Δ alpha cos² (ours − B), wins | Δ h_norm_err (ours − B) |
|---|---|---|---|---|---|
| oracle_control (b = 0) | 0.904 | 0.907 | 0.907 | +0.000, 2/3 | −0.001 |
| oracle_marginal | 0.863 | 0.880 | 0.916 | +0.026, 3/3 | −0.032 |
| external | 0.889 | 0.928 | 0.939 | +0.044, 3/3 | −0.073 |
| gaussian | 0.849 | 0.947 | 0.952 | +0.052, 3/3 | −0.097 |

The Δ columns compare original_ism with Baptista. Residualized against Baptista gives
Δ alpha cos² of +0.043, +0.054 and +0.090 for oracle_marginal, external and gaussian, also 3/3
each.

- **As predicted, the two coincide under ρ = p(v | A=0)** (b = 0).
- **Under every other reference ours wins on every replicate.** The gain grows with how far ρ
  is from p(v | A=0): smallest for p_V, largest for the misspecified Gaussian.
- **Residualized is best in this setting.** It has the lowest score MSE, and its AIPW ATT RMSE
  is 0.25–0.47, against 0.76–0.90 for Baptista.

## 7. Open items before the full run

1. Fix or justify the failing baselines: `opg_nn` and `direct_gaussian` (regression net) and
   `sasaki_rbf` at p ≥ 30 (kernel width grid).
2. Decide how to report original_ism at p ≥ 50. Options: report it with the β-contamination
   explanation, or gate the ISM rows on w_score_mse < 1.
3. Run the full grid. Superseded by round 2: `JOBS=8 THREADS=4 bash
   experiments/run_ams_round2.sh` (p ∈ {5, …, 100}, n = 1000, 20 replicates; the dimension
   wrapper was removed).
4. Smaller items:
   - pytest is not a declared dependency;
   - ATT is computed only for k = 1;
   - the ICA reference is refit for every (n, replicate);
   - the package is still named `causal_embedding`.
