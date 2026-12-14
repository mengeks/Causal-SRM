# AMS simulation study, round 2: results and training diagnostics

Status (2026-12-14). Round 2 is complete: 20 paired seeds, all experiments in
`configs/ams/paper/suite.yaml`, 0 errors. This note reports only findings that an
independent verification pass reproduced from the round-2 tables. Claims the
verification corrected appear here in their corrected form, and refuted claims are
left out. The binding spec is `refs/notes/ams_round2_brief.md` (local only). Design,
notation and the round-1 pilot are in [ams_experiment_summary.md](ams_experiment_summary.md).

Conventions. "MCSE" = sd/sqrt(R). For differences it is the paired MCSE over seeds.
`*` marks |diff| > 2·MCSE, and [x] is the fraction of seeds where the first method is
better (ties count as not better). "o", "B", "r" and "m" stand for original_ism,
baptista, residualized and original_ism:matrix. Ablation cells have 5 seeds, so
their MCSEs are coarse. Statistics pooled over references treat the 3-4 references as
independent although they share the same 20 cohorts, so those MCSEs are optimistic.
Per-reference statistics are preferred throughout. Scratch scripts are under
`/tmp/round2_analysis/` (not part of the repo), and each table cites the script that
produced it. Numbers that come only from scratch recomputations outside the round-2
estimators and tables are marked "scratch; not in round-2 outputs".

## 1. Setup

DGP `ams_mixture_v1`: V = QZ with Z_j a two-component Gaussian mixture, logit e(V) =
c + γ(βᵀV)², Y(0) = (αᵀV)² + ε, k = 1, cos²(α, β) = 0.5625. `main` uses γ = 1, and
`baptista_vs_original` uses γ = 3. n = 1000 fixed (n0 ≈ 700 controls),
p ∈ {5, 10, 20, 30, 50, 100}, seeds 1-20. Seed s gives the same cohort for every method
at a given p (shared `data_hash`). References ρ: oracle_control (ρ = p0, so b = 0 and
W = d), oracle_marginal, external and gaussian. Methods without a reference are listed
under `none`. The main metric is alpha_cos2 = cos² between the top eigenvector of Ĥ and α
(chance ≈ 1/p). Any direction aligned with β scores up to ≈ 0.56 on alpha_cos2, so
beta_cos2 is reported wherever that artifact matters. All W-net readouts (baptista,
original_ism, original_ism:matrix, the three residualized variants) share one
bit-identical W fit per (reference, p, seed, γ) cell: the max |difference| in
w_score_mse, w_final_alpha_cos2 and the selected epoch is 0 over 1380 pairs. Their
differences therefore come only from the readout.

Run facts: 6120 unique fits (7500 rows in `master_results.csv` including the derived
`original_ism:matrix` rows), 7 experiments, 0 problems, 0 skipped. Wall time 5779 s
(≈ 1.6 h) on 16 workers × 2 threads. Manifest:
`outputs/ams/ams_mixture_v1/runs/20261214T195324Z_suite_2139650.json`. Tables:
`outputs/tables/ams/round2/` (`master_results.csv`, `master_membership.csv`,
`master_histories.jsonl`, `<experiment>_{summary,paired}.csv`).

## 2. Headline: alpha_cos2 in `main` (γ = 1)

Mean ± MCSE, R = 20, recomputed from `outputs/tables/ams/round2/main_summary.csv`
(`/tmp/round2_analysis/writer/headline.py`). Reference-based methods are shown at
oracle_control (b = 0, so this is the pure W-net readout). original_ism is also shown at
oracle_marginal, where its p ≥ 50 values carry the β artifact (§3.1, §3.2).

| method [ref] | p=5 | 10 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|---|
| dmave | .995±.001 | .990±.001 | .978±.002 | .966±.003 | .932±.004 | .753±.040 |
| yao_cim | .990±.001 | .984±.002 | .967±.003 | .926±.004 | .813±.013 | .141±.031 |
| sasaki_rbf | .953±.002 | .765±.018 | .523±.015 | .078±.014 | .017±.005 | .007±.002 |
| sasaki_nn | .992±.001 | .976±.002 | .954±.005 | .894±.037 | .564±.076 | .098±.036 |
| ref_sasaki_nn [o_ctrl] | .992±.001 | .981±.002 | .952±.005 | .861±.048 | .486±.074 | .101±.030 |
| baptista [o_ctrl] | .991±.002 | .979±.002 | .952±.005 | .873±.042 | .471±.072 | .099±.030 |
| original_ism [o_ctrl] | .991±.002 | .980±.002 | .952±.005 | .870±.044 | .497±.072 | .127±.030 |
| original_ism:matrix [o_ctrl] | .990±.002 | .979±.002 | .952±.005 | .868±.042 | .456±.073 | .095±.029 |
| residualized [o_ctrl] | .991±.002 | .980±.002 | .953±.005 | .880±.041 | .463±.074 | .085±.032 |
| residualized_projected [o_ctrl] | .991±.002 | .980±.002 | .952±.005 | .880±.041 | .428±.083 | .076±.031 |
| residualized_oracle [o_ctrl] | .991±.002 | .980±.002 | .952±.005 | .881±.040 | .436±.082 | .073±.031 |
| original_ism [o_marg] (β artifact at p≥50) | .989±.002 | .971±.004 | .944±.006 | .876±.030 | .598±.052 | .248±.044 |
| chance 1/p | .200 | .100 | .050 | .033 | .020 | .010 |
| P(w_score_mse < 1), baptista [o_ctrl] | 1 | 1 | 1 | .90 | .40 | .05 |

Under the other references the NN methods are within the same bands: .81-.89 at p=30
(the low end is original_ism:matrix), .39-.47 at p=50 and .05-.10 at p=100. The exception is original_ism (pointwise), which
reaches .60-.65 and .21-.25 under b ≠ 0 (see `main_summary.csv`).

The P(w_score_mse < 1) row is `frac_w_learned` in `main_summary.csv`, the share of fits
whose W net beats the zero field.

Reading. Up to p = 20 every method except sasaki_rbf recovers α (≥ .93 under every
reference; the low end is original_ism:matrix [external] .938). At p = 30 all NN methods
are at .86-.89. That is below dMAVE (.966), significantly under every reference (§3.5).
The gap to yao_cim (.926) is not significant (orig − yao −.036 to −.056, all < 2 MCSE).
At p = 50 and 100 all NN methods collapse together, while dMAVE degrades only at
p = 100. ATT results are in §3.6.

## 3. Punchlines

### 3.1 PL1: original_ism vs Baptista vs residualized across references and p

**Question.** Does the score-ratio estimator's advantage under misspecified references
hold across p, and does the round-1 pilot claim at p = 20 survive 20 replicates?

**Answer.** At γ = 3, p = 20, the pilot's direction holds but the effect is about half
the size: o − B = +.029±.010* (oracle_marginal), +.024±.009* (external), +.037±.010*
(gaussian), with o better on 70-80% of seeds. The pilot's +.026/+.044/+.052 were paired
*medians* on 3 seeds, and the pilot means were +.027/+.044/+.067. Round-2 seeds 1-3
reproduce the pilot's 36 values exactly (scratch; not in round-2 outputs). The advantage does not generalise across p. At
p = 5, 10 and 30, o − B is −.005 to −.035 and not significant. The large o − B "wins"
at p ≥ 50 are the β artifact: in failed-W fits, d̂ = Ŵ − b̂ ≈ −b̂. The robust result is
**residualized**, which beats Baptista at p ≤ 30 under every misspecified reference by
+.016 to +.048 (10 of 12 cells significant). In ATT error the same comparison is much
larger: −.11 to −.54 in |AIPW error|, 12 of 12 cells significant (§3.6).

Paired diff vs Baptista, γ = 3, misspecified references, mean ± paired MCSE [frac better]
(`outputs/tables/ams/round2/baptista_vs_original_paired.csv`; verification scripts
`/tmp/round2_analysis/PL1_verify/v1.py`, `v2.py`):

| ref | diff | p=5 | 10 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|---|---|
| oracle_marginal | o−B | −.018±.022 | −.035±.026 | +.029±.010* [.80] | −.015±.021 | +.169±.046* | +.398±.022* |
| | r−B | +.047±.005* | +.034±.007* | +.048±.010* | +.021±.012 | +.002±.014 | −.001±.007 |
| | m−B | +.021±.017 | +.009±.022 | +.045±.010* | −.050±.029 | −.074±.022* | −.017±.007* |
| external | o−B | −.010±.021 | −.020±.022 | +.024±.009* [.70] | −.023±.022 | +.154±.049* | +.395±.021* |
| | r−B | +.048±.005* | +.035±.006* | +.047±.010* | +.016±.010 | +.002±.016 | −.003±.010 |
| | m−B | +.028±.016 | +.027±.016 | +.040±.008* | −.075±.030* | −.086±.022* | −.015±.007* |
| gaussian | o−B | −.005±.011 | −.024±.022 | +.037±.010* [.75] | −.028±.021 | +.169±.051* | +.402±.031* |
| | r−B | +.027±.004* | +.034±.007* | +.048±.010* | +.024±.010* | +.018±.017 | +.008±.009 |
| | m−B | +.005±.012 | +.031±.012* | +.047±.008* | −.024±.022 | −.066±.017* | −.011±.006 |

Supporting facts (verified):
- **p ≥ 50 is an artifact.** Where W failed (w_score_mse ≥ 1), original_ism's alpha_cos2
  tracks the alpha content of its own b-net (per-fit corr .73, mean |o − b_final_alpha_cos2|
  = .028; γ = 3, b ≠ 0 references, n = 96 failed-W fits. Over all 261 b ≠ 0 failed-W
  original_ism fits: corr .69, mean |·| .071). At p = 100, γ = 3: o alpha .45-.46, o beta
  .76-.78, b-net beta .79, B beta .01. The matrix readout of the *same* fit is below
  Baptista at p ≥ 30 in all 9 misspecified cells, significantly in 6 (o_marg p50/100,
  external p30/50/100, gaussian p50; table, m−B rows). Pointwise and matrix readouts of one fit thus move in opposite
  directions. Under oracle_control (nothing to subtract), o ≈ B at p = 100 (+.015±.025).
- **The low-p left tail is a mild form of the same failure.** At p ≤ 30 the o − B means
  are dragged down by fits with o beta_cos2 > 0.9. These sit in the worst-Ŵ seeds of
  their cell: within-cell percentile rank of w_score_mse .74 vs .48 (Mann-Whitney
  p = 4e-8), shared-W w_final_alpha_cos2 .875 vs .937 (p = 3e-6). At γ = 3, p ≤ 30, all 12
  per-reference Spearman(o−B, w_score_mse) are negative (−.09 to −.52). Medians of o − B
  at p ≤ 30 run from −.004 to +.027. Baptista is on average *more* β-tilted than
  original_ism at p ≤ 20 in learned-W fits (beta .79-.83 vs .75-.78), so original_ism's
  problem is tail variance, not mean bias.
- **oracle_control, p = 20** (o − B = −.027±.019, n.s.): the loss comes from two b-net
  outlier fits (seeds 5 and 16, b_hat_sq_norm 2.34 and 2.95 vs cell median .012), whose
  target is b = 0.
- **γ = 1 (`main`).** o, B and r agree at p ≤ 30 under every reference (max |o−B| = .020,
  max |r−B| = .013). This matches the design statement that the top eigenvector of
  E0[WWᵀ] is α for every reference when γ = 1. At p ≥ 50, under b ≠ 0 references,
  o − B = +.14 to +.21*, again mostly from failed-W fits (oracle_control +.026/+.028, n.s.);
  matrix − B is significantly negative at p = 50 (−.054 to −.056).

**Cost of misspecification, method[ref] − method[o_ctrl], γ = 3** (paired over seeds,
`baptista_vs_original` rows of `master_results.csv`; `/tmp/round2_analysis/critic/s14.py`):
- Baptista loses −.039 to −.066 at p = 5 and −.058 to −.075 at p = 20 (all > 2 MCSE).
- original_ism loses −.045 to −.082 at p = 5 (all > 2 MCSE), ≈ 0 at p = 20 (−.020 to
  +.005) and −.057 to −.102 at p = 30 (all > 2 MCSE, the smallest at 2.1 MCSE).
- residualized loses only −.012 to −.018 at p = 5 (all > 2 MCSE) and −.012 to −.028 at
  p = 20 (only oracle_marginal > 2 MCSE).

Caveats. "W learned" means w_score_mse < 1. The beta-collapse threshold 0.9 is ad hoc,
and splits on learned versus failed W condition on an outcome of the shared W net. The
cheap fix for oracle_control is to skip b̂ (set it to 0) when ρ = p0, which makes o ≡ B
there (not run).

### 3.2 PL2: is the residualization gap caused by the regression step or by Ŵ?

**Answer.** By Ŵ. The three residualizations (MLP, projected, exact E[Ŵ|V]) agree to
within .035 at every p, and the exact conditional mean is never significantly better in
alpha_cos2 (largest gain +.002 at p = 30, n.s.).
In H error it is significantly *worse* at p = 50/100 (7 of 8 cells). All three are bounded
by the α content of span(W_v) **by construction**: `residualized` also regresses the 2
coordinates ŴQ (RESIDUAL.project = True), so every d̂ lies in span(W_v). That ceiling
falls from .99 (p = 5) to .10-.12 (p = 100). original_ism's significant lead at p ≥ 50
(trailing cells: residualized 7/8, projected 8/8, oracle 7/8) is β leakage through b̂.
It is not better α recovery.

Paired diffs at p = 50 / p = 100, mean ± paired MCSE (`outputs/tables/ams/round2/residualization_paired.csv`;
`/tmp/round2_analysis/PL2/pl2.py`, `/tmp/round2_analysis/PL2v/v1.py`):

| ref | resid − orig (alpha) | resid_oracle − resid (alpha) | proj − resid (alpha) | resid_oracle − resid (h_norm_err) |
|---|---|---|---|---|
| oracle_control | −.034±.024 / −.042±.016* | −.027±.015 / −.012±.010 | −.035±.017* / −.009±.007 | +.015±.008 / +.052±.011* |
| oracle_marginal | −.145±.059* / −.175±.042* | −.016±.011 / −.009±.008 | −.012±.010 / −.007±.005 | +.018±.007* / +.055±.011* |
| external | −.126±.054* / −.136±.048* | −.014±.015 / −.015±.008 | −.001±.009 / −.011±.005* | +.015±.007* / +.063±.012* |
| gaussian | −.213±.050* / −.148±.036* | −.007±.011 / −.017±.009 | −.004±.008 / −.014±.007 | +.019±.007* / +.032±.010* |

At p ≤ 30 every residualized − original diff is ≤ .02 in absolute value. No variant is
significantly behind at p = 30, and a few p = 10/20 cells show significant gains of
+.002/+.003.

Supporting facts: at p = 100, E[Ŵ|V] explains 90% of Ŵ's variance (resid_r2 of
residualized_oracle .896 under oracle_control; .123 at p = 5). Ŵ barely depends on Y, so
little d-signal is left to residualize. The MLP underfits E[Ŵ|V] (resid_r2 .65-.67) and
still does no worse. Inside span(W_v), residualization loses at most ≈ .06 relative to the
ceiling under oracle_control (−.059±.016 at p = 50, −.030±.009 at p = 100), and the ceiling itself is lost in W training (§4). original_ism exceeds the W_v
ceiling in 46% (p = 50) and 60% (p = 100) of fits. Fits with excess > 0.1 have W_v α
content .197/.085 but beta_cos2 .780/.473 (corr(excess, beta) .48/.84). The b-net's β
alignment comes from its SAVE-on-(V, A) initialization (b_init_beta_cos2 .772 at p = 50,
.490 at p = 100), so it is present even under oracle_control.

Caveat. A more accurate regression removes more of Ŵ, not less. Better regressors cannot
fix this.

### 3.3 PL3: Sasaki: estimation strategy or learner?

**Answer.** The learner, and specifically the bundle "rank-2 Stiefel-projected net plus
SAVE warm start". With that learner fixed, the marginal-score (sasaki_nn),
reference-aware (ref_sasaki_nn) and score-ratio (original_ism) versions are tied at
p ≤ 30 (1 of 16 sasaki_nn-vs-original cells and 4 of 16 sasaki_nn-vs-ref cells are
significant, all |diff| ≤ .033). They also collapse together at p ≥ 50. The strategy
contrast is weak by design: sasaki_nn's stage-1 score is no better than its own
Ledoit-Wolf Gaussian baseline (s_score_mse .32-.35 vs .32 for p ≥ 10), so sasaki_nn
effectively equals ref_sasaki_nn[gaussian]. No cell is significantly different from that
arm, but p = 50 is +.106±.060 (1.8 MCSE).
sasaki_rbf is already failing at p = 10 (8 of 20 fits > 0.8; mean .765) and is at
.52 at p = 20. At p = 30 it is .078±.014, still ≈ 3 MCSE above chance (.033). It is at
chance from p = 50.

alpha_cos2 and paired contrasts (`outputs/tables/ams/round2/sasaki_vs_original_{summary,paired}.csv`;
`/tmp/round2_analysis/PL3/b.py`, `/tmp/round2_analysis/PL3_verify/v1.py`-`v3.py`):

| | p=5 | 10 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|---|
| sasaki_rbf | .953±.002 | .765±.018 | .523±.015 | .078±.014 | .017±.005 | .007±.002 |
| sasaki_nn | .992±.001 | .976±.002 | .954±.005 | .894±.037 | .564±.076 | .098±.036 |
| ref_sasaki_nn [gaussian] | .989±.002 | .975±.002 | .956±.004 | .869±.042 | .458±.076 | .102±.034 |
| SAVE warm start, W_v α content (all NN arms) | .961±.005 | .946±.006 | .854±.021 | .773±.033 | .464±.053 | .114±.025 |
| sasaki_nn − sasaki_rbf | +.039±.002* | +.211±.018* | +.431±.016* | +.815±.035* | +.547±.077* | +.091±.036* |
| sasaki_nn − orig [o_ctrl] | +.001±.002 | −.004±.002 | +.002±.007 | +.024±.016 | +.067±.051 | −.028±.018 |
| sasaki_nn − orig [o_marg] | +.003±.002 | +.005±.004 | +.010±.007 | +.018±.018 | −.034±.065 | −.149±.041* |
| sasaki_nn − ref_sasaki_nn [gaussian] | +.003±.002 | +.001±.001 | −.002±.005 | +.025±.016 | +.106±.060 | −.003±.011 |

Supporting facts: the SAVE start alone already beats sasaki_rbf at every p ≥ 10
(p = 5: +.008±.006, n.s.). A
randomly initialised W net is at chance like RBF (training ablation, oracle_control,
baptista readout: .011/.022/.017 at p = 30/50/100; W_v α content .05/.06/.04). The
.18/.24/.07 that original_ism shows with random init is b̂ leakage, not W learning.
original_ism's p = 100 lead under b ≠ 0 references is β leakage: it vanishes under
oracle_control, paired beta sasaki_nn − orig [o_marg] = −.359±.079 (p = 50), −.263±.061
(p = 100), and orig and ref_sasaki_nn have the same W_v α content at p = 100 (.104 vs
.105). The evidence is clearest under oracle_marginal/external and weaker under gaussian
and at p = 50.

Caveats. The design is not a full 2 × 2: there is no reference-based RBF arm. LSGDR
already runs a 5-fold CV over σ (median × [3, 10]) and λ ∈ [1e-6, 10] with
bnum = min(n0, 100) centres. The selected σ/λ are not logged (bandwidth column NaN), so
"tuning does not rescue sasaki_rbf" cannot be checked from round-2 outputs.

### 3.4 PL4: yao_cim vs original_ism; pointwise vs matrix subtraction

**Answer.** yao_cim's p = 50 advantage is real. Paired, it beats every NN cell in
`main` by +.167 to +.428 (each > 2 MCSE): original_ism − yao_cim = −.316±.070*
(o_ctrl), −.215±.052*, −.214±.049*, −.167±.040* (gaussian), with original_ism better on
25-30% of seeds. At p ≥ 30, yao_cim reduces exactly to a linear sliced-precision
statistic. The KDE off-diagonal weight mass is ≤ 1.5e-4 of n at p = 30 and ≤ 1e-15 at
p = 100, and refit = stored = slice-precision, with top-eigenvector cos² = 1.000 on all
60 refits (scratch; not in round-2 outputs). Plain whitened 5-slice SAVE on the same
controls (scratch recomputation, not a round-2 estimator) beats yao_cim at p ≥ 50
(+.064±.012, +.577±.035). It is level at p = 30 (+.009±.005). The W net, however, is
warm-started from the repo's *weaker* SAVE (3 slices, Ledoit-Wolf slice covariances). In
this DGP a linear second-moment statistic already identifies α, so the W-net's deficit is
not one of capacity. Pointwise subtraction is never significantly worse than matrix
subtraction. Matrix subtraction loses +.21 to +.26 at p = 50 under b ≠ 0 references
(p = 100: +.15 to +.18), where tr(Ĥ_matrix) ≤ 0 in 11 of 20 seeds.

Linear statistics on the stored control cohorts, alpha_cos2 mean ± MCSE
(`/tmp/round2_analysis/PL4v/v3.py`; the SAVE variants are scratch recomputations, not
repo estimators run through `run_ams.py`):

| p | yao_cim (= slice-precision) | plain SAVE (5 slices, whitened; scratch) | repo SAVE (3 slices, LW) = W-net init, logged | dmave | original_ism [o_ctrl] | orig − yao, range over refs |
|---|---|---|---|---|---|---|
| 30 | .926±.004 | .935±.003 | .773±.033 | .966±.003 | .870±.044 | −.036 to −.056 (n.s.) |
| 50 | .813±.013 | .877±.005 | .464±.053 | .932±.004 | .497±.072 | −.167 to −.316* |
| 100 | .141±.031 | .719±.012 | .114±.025 | .753±.040 | .127±.030 | −.015 to +.106 |

The repo-SAVE column is the logged `w_init_alpha_cos2` (same as §3.3), fitted on the 80%
training split. A scratch recomputation of the same SAVE on all controls gives
.768/.456/.107. SAVE − yao (scratch): +.009±.005 (p = 30), +.064±.012*, +.577±.035*. At
p = 100 the only significant orig − yao cell is oracle_marginal (+.106±.053, 2.0 MCSE, and
partly β leakage).

Conjecture (not tested): yao_cim collapses at p = 100 (1/20 fits > .5, mean .141) while
dMAVE keeps 19/20 > .5 and scratch plain SAVE gets .719. yao_cim's slice-precision
statistic inverts 5 slice covariances, each from ≈ 140 controls (n0 ≈ 700 / 5) in
p = 100 dimensions. Sample-precision noise is then large, whereas SAVE uses the slice
covariances without inverting them.

Supporting facts:
- **The p = 50 gap is about the warm start, not random failure.** In `main` at p = 50,
  seeds whose W "trained" (w_score_mse < 1) started at W_v α content .58-.63 and ended at
  .73-.79. Failed seeds started at .31-.37 and ended at .26-.36. corr(init, w_score_mse) is
  −.40 to −.55. If seeds are split by init quality (init α > .5) instead of by outcome,
  yao is still ahead on the good-init half by +.11 to +.14 (1.5-2.2 MCSE). In the
  ablation (seeds 1-5, unpaired seed-1-5 means), at p = 50 oracle-init is within −.08 to
  +.02 of yao and dMAVE-init is −.03 (original_ism) to −.20 (baptista); at p = 100 they
  beat it by +.26 to +.50.
- **Matrix failure mode** (`/tmp/round2_analysis/PL4v/v1.py`): tr(Ĥ_matrix) ≤ 0
  (h_norm_err undefined) in 2-3/20 seeds at p = 30, 11/20 at p = 50 and 7-8/20 at p = 100
  under b ≠ 0 references, in 1/120 oracle_control fits, and never for pointwise. When
  tr ≤ 0, matrix alpha is .24 (p = 30) and .12 (p = 50). At p = 50 it coincides with W
  failure (26/29 failed-W vs 7/31 trained). The matrix h_norm_err means are unreliable
  (heavy tails up to 16.1±15.6).
- **β leakage in pointwise d̂ is present at every p** under b ≠ 0 references: beta_cos2
  .59-.60 at p = 5 and .64-.65 at p = 10-20, against .48-.56 under oracle_control. It is
  .66-.73 at p = 50.

Caveats. w_score_mse has no common scale across references (gaussian-ref fits are ≈ .62
even at p = 5), and at p = 50 it clusters at .99-1.01, so the < 1 gate is soft. The W net
trains on 80% of controls while yao/SAVE/dMAVE use all of them, a factor of 1.25 in n0.
The finding that a linear statistic suffices is specific to the symmetric (αᵀV)² outcome.

### 3.5 PL5: dMAVE vs the ISM W net

**Answer.** dMAVE beats original_ism and Baptista at every p ≥ 10 under every reference
(> 2 MCSE). At p = 5 under oracle_control the gap is 1.9 MCSE. The gap grows to
−.29 to −.49 at p = 50 and −.51 to −.69 at p = 100 (original_ism −.29 to −.44 / −.51 to
−.63; Baptista −.46 to −.49 / −.65 to −.69). The readout given the true projection
is not the bottleneck: with W_v frozen at span(α, β), the same W net beats dMAVE at
p = 30/50/100 (seeds 1-5). Learning W_v is the bottleneck: the joint empirical ISM
objective over (W_v, ψ) on ≈ 560 training controls prefers off-α projections at p ≥ 50
(§4).

Paired a − dmave, mean ± paired MCSE (z) (`outputs/tables/ams/round2/dmave_vs_original_paired.csv`;
`/tmp/round2_analysis/PL5v/t12.py`, `t4.py`):

| a [ref] | p=5 | 10 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|---|
| orig [o_ctrl] | −.004±.002 (−1.9) | −.010±.003 (−4.0) | −.026±.005 (−5.0) | −.096±.044 (−2.2) | −.435±.072 (−6.0) | −.626±.049 (−12.7) |
| orig [o_marg] | −.006±.002 (−3.3) | −.019±.003 (−5.8) | −.034±.006 (−6.1) | −.090±.030 (−3.0) | −.334±.052 (−6.4) | −.505±.062 (−8.1) |
| orig [external] | −.005±.002 (−2.9) | −.016±.002 (−7.2) | −.034±.005 (−7.0) | −.088±.028 (−3.2) | −.333±.049 (−6.7) | −.547±.059 (−9.2) |
| orig [gaussian] | −.007±.002 (−3.6) | −.020±.003 (−7.7) | −.026±.004 (−7.5) | −.075±.028 (−2.7) | −.286±.041 (−6.9) | −.512±.063 (−8.1) |
| baptista [o_ctrl] | −.004±.002 (−1.95) | −.011±.003 (−4.0) | −.026±.005 (−5.1) | −.093±.042 (−2.2) | −.461±.072 (−6.4) | −.654±.051 (−12.9) |
| baptista [o_ctrl], W_v fixed at oracle (ablation, seeds 1-5) | | | | +.029±.007* | +.072±.011* | +.183±.020* |

Under b ≠ 0 references, original_ism's p ≥ 50 alpha_cos2 is inflated by β (o_marg,
p = 50: alpha .598, beta .672, W_v α content .531). The dMAVE gaps for those references
are therefore lower bounds on the α-recovery gap.

How dMAVE gets there (scratch trace; not in round-2 outputs:
`/tmp/round2_analysis/PL5v/mytrace.py`, wrapping the unmodified `dmave_path`, whose final
values match `master_results.csv`). At p = 100 the first OPG
step does not rank α first (top-1 α content ≤ .08). Each step drops only the bottom 20%
of eigen-directions, so most α mass survives: span content ≈ .61-.80 at ip = 20 and
≈ .57-.80 at ip = 6-10. At ip ≤ 5 the MAVE steps usually isolate α: in most traced seeds
top-1 α content rises from ≤ .06 to ≈ .58-.78 within ip = 3-5, with finals .64-.87. They can also discard it: in seed 6 the span content goes
.62 → .36 → .22 → .02, giving a final .021. At p = 50 the span keeps ≈ .88-.93 at ip = 10
and isolation starts in the OPG steps (top-1 .28-.45 at ip = 6).

Caveats. Seeds 1-5 (used for the whole ablation and the trace) favour dMAVE: .814 vs
.753 over 20 seeds. The fixed-oracle W net is an oracle upper bound, not an estimator.

### 3.6 ATT

The ATT evaluation is unchanged from round 1. It uses only the top eigenvector of Ĥ
(`run_ams.py` `_att_learned`, B[:, 0]) as the index, so small α misalignment can cost a
lot of ATT accuracy, especially at γ = 3 where the propensity is strongly non-linear in
βᵀV.

AIPW ATT RMSE, `main` (γ = 1), reference methods at oracle_control
(`main_summary.csv`, `att_rmse_AIPW`; MCSE .04-.07 for the NN methods at p ≥ 30 and
.02-.04 for dmave/yao; `/tmp/round2_analysis/critic/s14.py`):

| p | NN methods | sasaki_nn | dmave | yao_cim | oracle index | unadjusted |
|---|---|---|---|---|---|---|
| 30 | .28-.30 | .237 | .128 | .213 | .093 | .817 |
| 50 | .62-.66 | .575 | .179 | .329 | .104 | .824 |
| 100 | .85-.87 | .859 | .357 | .816 | .093 | .857 |

"NN methods" = baptista, original_ism, original_ism:matrix, ref_sasaki_nn and the three
residualized variants. At p = 100 they are at the unadjusted level, and so is yao_cim.

γ = 3 (`baptista_vs_original_summary.csv` and `_paired.csv`;
`/tmp/round2_analysis/critic/s15.py`, `/tmp/round2_analysis/editor/v2.py`):
- With a misspecified reference, Baptista's AIPW ATT RMSE at p = 5 is .89-1.08, against
  1.01 unadjusted, although its alpha_cos2 there is .92-.95. Under oracle_control it is
  .298. residualized gets .41-.56 under the misspecified references.
- Paired |AIPW ATT error|, residualized − Baptista: −.49 to −.54 at p = 5, and −.11 to
  −.54 over p ≤ 30. All 12 misspecified cells at p ≤ 30 are significant (z −2.4 to −7.4).
  At p ≥ 50 the difference is −.06 to +.00 (1 of 6 cells significant).
- Paired |AIPW ATT error|, original_ism − Baptista at p = 50/100 under b ≠ 0 references:
  −.18 to −.42 (z −4.0 to −4.8, except gaussian p = 50 at z −1.6). The β-aligned index
  that inflates original_ism's alpha_cos2 there is the propensity direction, so for the
  ATT it helps (§5 item 4).

## 4. Training diagnostics: why W fails at high p, and why dMAVE succeeds

Sources: `/tmp/round2_analysis/train_opt_vs_stat/` + `verify_train_opt/` (diagnostic A:
optimisation vs statistics), `/tmp/round2_analysis/train_mech/` + `verify_train_mech/`
(diagnostic B: mechanism), `/tmp/round2_analysis/PL5/`, `PL5v/`. Ablation tables:
`outputs/tables/ams/round2/training_ablation{_summary,_labels_summary,_paired}.csv`;
loss curves: `master_histories.jsonl`.

**Table 4.1. Default W net (SAVE init), `main`, baptista at oracle_control, 20 seeds.**
(`verify_train_mech/v1.py`, `v5.py`.) Training is full-batch, so one epoch is one Adam step.

| | p=5 | 10 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|---|
| W_v α content, init → final | .96→.99 | .95→.98 | .85→.95 | .77→.90 | .46→.52 | .11→.11 |
| paired gain, final − init | +.034±.005* | +.035±.007* | +.101±.021* | +.126±.025* | +.057±.035 | +.000±.015 |
| w_score_mse, median (1 = zero field) | .30 | .41 | .58 | .73 | 1.01 | 1.07 |
| P(w_score_mse < 1) | 1 | 1 | 1 | .90 | .40 | .05 |
| median selected epoch | 186 | 146 | 152 | 115 | 32 | 18 |
| alpha_cos2 | .991 | .979 | .952 | .873 | .471 | .099 |

Pooled over the four references (80 fits per p, optimistic MCSE), the p = 50 gain is
+.064±.019. Training still adds a little at p = 50 and nothing at p = 100.

**Table 4.2. Training ablation, epoch_scale 1, p = 30 / 50 / 100.** 10 W fits per cell:
5 seeds × {baptista at oracle_control, original_ism at oracle_marginal}, seed-clustered
MCSE. (`verify_train_mech/v2.py`, `v3.py`.)

| W_v init / projection | W_v α content init → final | alpha_cos2 | mean w_mse | P(w_mse<1) | mean selected epoch | best val ISM |
|---|---|---|---|---|---|---|
| random, trainable | .06→.08 / .06→.06 / .04→.04 | o_ctrl only: .01/.02/.02 | 1.02/1.01/1.02 | 0/0/0 | 27/23/10 | −.01/+.01/+.02 |
| SAVE, trainable | .65→.78 / .50→.46 / .13→.10 | .80±.13 / .50±.11 / .15±.07 | .78/.95/1.05 | .8/.4/0 | 116/51/10 | −.45/−.15/−.01 |
| dMAVE, trainable | .97→.93 / .92→.87 / .79→.77 | .89±.03 / .72±.09 / .41±.12 | .82/.94/1.03 | .9/.9/.3 | 127/44/37 | −.47/−.23/−.09 |
| oracle, trainable | 1→.94 / 1→.92 / 1→.89 | .91±.03 / .80±.04 / .57±.05 | .75/.89/.94 | .9/1/.9 | 128/54/29 | −.64/−.28/−.13 |
| oracle, **fixed** | 1→1 | 1.00 / .99 / 1.00 | .27/.35/.28 | 1/1/1 | 230/255/185 | −1.36/−1.37/−1.06 |

Paired: fixed − oracle-trainable alpha +.089±.031* / +.191±.035* / +.426±.048* (10/10
pairs). dMAVE − SAVE init: +.09±.14 / +.21±.13 / +.26±.14 (n.s.). epoch_scale 4 − 1:
+.002±.007 / +.007±.022 / .000±.000 (40 trainable fits per p, seed-clustered MCSE), with
88% / 88% / 100% of fits bit-identical and no fit reaching max_epochs. Under
oracle_marginal, random init gives original_ism alpha .43/.46/.20 at p = 30/50/100 only
through b̂, which is why only the oracle_control value is shown.

**Table 4.3. Trainable minus frozen-oracle W_v at matched epochs (epoch_scale 4, seeds
1-5), Δtrain / Δval ISM.** A negative Δtrain with a positive Δval means the trainable
projection fits the training sample better than the truth and generalises worse.
(`verify_train_opt/v4.py`.)

| init, ref, p | ep20 | ep40 | ep80 |
|---|---|---|---|
| oracle, ctrl, 30 | −.01±.00 / +.00±.01 | −.04±.01 / +.04±.02 | −.13±.04 / +.12±.07 |
| oracle, ctrl, 50 | −.02±.00 / +.03±.01 | −.09±.01 / +.10±.03 | −.30±.06 / +.46±.10 |
| oracle, ctrl, 100 | −.03±.01 / −.02±.03 | −.02±.08 / +.16±.09 | −.35±.11 / +.65±.14 |
| dMAVE, ctrl, 100 | −.09±.04 / +.01±.03 | −.28±.07 / +.22±.05 | −.71±.18 / +1.11±.24 |
| SAVE, ctrl, 50 | +.03±.02 / +.09±.03 | +.09±.03 / +.21±.05 | +.12±.12 / +.54±.12 |
| SAVE, ctrl, 100 | −.11±.03 / +.08±.03 | −.17±.06 / +.39±.09 | −.28±.13 / +1.49±.47 |
| random, ctrl, 30 | +.09±.03 / +.07±.03 | +.19±.04 / +.20±.04 | +.44±.09 / +.52±.06 |
| random, ctrl, 100 | +.01±.02 / +.08±.03 | −.01±.02 / +.38±.05 | −.23±.15 / +1.30±.18 |

### 4.1 Why the W net fails at high p

**Established** (verified, consistent across diagnostics A, B and PL5):
1. *It is a W-net failure.* The pure-W readout (baptista at oracle_control) collapses
   .873 → .471 → .099 at p = 30/50/100. The b-net, the subtraction and the residualization
   step do not cause it (§3.1, §3.2).
2. *The readout given the right projection is fine.* With W_v frozen at the truth, ψ
   trains for 185-255 epochs, reaches w_score_mse .27-.35 and alpha .99-1.00 at every p,
   and beats dMAVE (§3.5). Neither the ISM loss nor its trace term is the problem. The W
   net uses `trace='exact_qr'` (2 deterministic probes), so there is no Hutchinson noise
   that scales with p, which refutes the brief's "divergence noise scales with p"
   hypothesis.
3. *The validation objective prefers the truth.* Frozen-oracle W_v reaches a lower best
   validation ISM than every trainable variant in 120/120 pairs (gap .58-1.53, 3.3-13
   MCSE). The two exceptions under longer patience are a single pathological fit counted
   twice, with w_score_mse 3.33.
4. *The training objective does not.* From an oracle or dMAVE start, a trainable W_v
   reaches a *lower* training ISM than the frozen truth at matched epochs while its
   validation ISM is *higher* (Table 4.3). This is overfitting of the p × 2 projection
   (2p entries; ψ has ≈ 370 parameters) on ≈ 560 training controls, and the train/val
   divergence grows with p (Δval at ep40 +.04 / +.10 / +.16 at p = 30/50/100; at ep20 the
   p = 100 value is −.02±.03). Validation reaches its minimum at ≈ 22 epochs at p = 100
   (99 at p = 30; mean over the four trainable inits; oracle-init 29 / 128) against
   185-255 epochs for the frozen fit (epoch_scale 1, mean). Early stopping then returns a ψ that has
   barely fitted (w_score_mse .87-1.01 for oracle-init fits at p = 100). Early stopping is
   protective, not causal: with 4× patience validation never recovers (100% of p = 100 fits
   identical), so removing it would make things worse.
5. *Two failure modes (supported; the split between them is a judgement, and (ii) rests
   on 5 seeds).* The main experiment's p = 100 result appears to be mostly the first. (i) **No signal in the start.** Random init has nothing to refine at any p
   (W_v α content ≈ .04-.08), and its training loss stays *above* the frozen truth at
   p = 30/50 (Table 4.3), so this part is an optimisation failure. The default SAVE start
   carries only .11 α content at p = 100. (ii) **Drift and overfitting from a good start.**
   An oracle start ends at W_v α .87-.94 but alpha_cos2 .57-.91, and a dMAVE start ends
   below dMAVE alone (.41 vs .81 on the same seeds 1-5 at p = 100). With SAVE init the
   regime depends on p: at p = 30/50 the trainable training loss stays above the frozen
   truth for 40-80 epochs (optimisation-limited, and training does add α at p ≤ 30,
   Table 4.1). At p = 100 it is below the truth from epoch 20 while validation is worse
   (overfitting from the start, on a start with almost no α).
6. *Init quality is necessary but not sufficient.* The success rate (alpha > .8 and
   w_mse < 1) is 0 for init α content < .2 at every p ≥ 30, and 0/10 at p = 100 even from the
   oracle start (`verify_train_mech/v4.py`). The repo's SAVE init is itself weak: whitened
   5-slice SAVE on the same controls gives .935/.877/.719 (scratch; not in round-2
   outputs) against the logged .773/.464/.114 for the 3-slice Ledoit-Wolf version used as
   the warm start (§3.4).

**Conjecture / not separated by the stored data:**
- The *speed* of the drift may come from Adam's per-coordinate normalisation (lr 3e-3 on
  all 2p W_v entries). The per-epoch projector change is .023/.030/.046 at p = 30/50/100
  (scratch; not in round-2 outputs), roughly ∝ lr·sqrt(2p). In a 5-seed scratch diagnostic
  (not in round-2 outputs), a 10× lower learning rate on W_v only
  raised oracle-init alpha at p = 100 from .557 to .957 (+.40±.14) and dMAVE-init alpha
  from .344 to .602 (+.26±.10). At p = 50 the dMAVE-init gain was +.28±.17 (n.s.)
  (`/tmp/round2_analysis/PL5/wv_drift.py`). A low learning rate is equivalent to
  regularising W_v toward its start, so this does not distinguish "Adam" from
  "parameter-count overfitting".
- The W net uses r′ = 2 while d is rank 1 under oracle_control, so one W_v column is free
  capacity. With oracle init that column is exactly β, and the early-stopped readout ends
  nearer β (beta .663 vs alpha .557 at p = 100). A rank-1 W net is untested.
- ψ appears to learn at p = 100 when span(W_v) keeps ≳ .85 of α (oracle default: span .868,
  4/5 learned) and not at ≈ .80 (dMAVE + low lr, scratch: span .803, 1/5 learned). This threshold
  is based on 5 seeds.
- A p/n effect is plausible but untested: n = 1000 in every run, and γ = 3 shows the same
  collapse.

### 4.2 Why dMAVE succeeds on the same data

**Established (code and data facts).** dMAVE uses the same (V0, Y0) controls, but it
never optimises a projection by gradient descent. Each OPG step averages closed-form
local-linear gradients (ridge I/n) of 57 whitened PCs of 198 quantile-indicator columns
of Y over ≈ 100 anchors, using all controls with no train/val split. The method is
deterministic, with no learning rate or early stopping. Given the right W_v the W net
beats dMAVE (baptista [o_ctrl], W_v fixed at oracle: +.029 / +.072 / +.183 at
p = 30/50/100, seeds 1-5; §3.5).

**Supported, not ablated.**
- Backward elimination (×0.8 per step) only requires α not to fall in the bottom 20% of
  directions, a much weaker requirement than ranking α first. In the scratch trace (not in
  round-2 outputs; few seeds, drawn from seeds that favour dMAVE) most α mass survives to
  ip ≈ 6 at p = 100, and the MAVE steps at ip ≤ 5 then usually isolate it (§3.5).
- In this DGP sliced second moments of V | Y already identify α (scratch plain SAVE .877
  at p = 50), so a low-variance averaged statistic is enough.
- The W net's high-p deficit is therefore a variance/estimation problem in learning W_v,
  not a capacity problem.

**Not established.** Which dMAVE ingredient matters most (indicator kernel, local
linearity, backward elimination, whitening) was not ablated. dMAVE has one catastrophic
failure at p = 100 (seed 6: .021). The other 19 seeds are .64-.87 (19/20 > .5).

### 4.3 Remedies

| remedy | status | evidence |
|---|---|---|
| more epochs / larger patience | **ruled out** | epoch_scale 4 − 1 = .000±.000 at p = 100, 100% identical fits |
| removing early stopping | **ruled out** (would hurt) | validation never recovers after its minimum |
| better regression in residualization | **ruled out** | exact E[Ŵ|V] is no better in alpha and worse in H error (§3.2) |
| dMAVE warm start, trainable W_v | **not supported** | +.09 to +.26 over SAVE (n.s.); .41 vs standalone dMAVE .81 on the same seeds at p = 100 |
| matrix subtraction instead of pointwise | **ruled out** | loses at p ≥ 50 (all 6 b ≠ 0 cells and both oracle_control cells significant). At p = 30 only o_marg is significant (+.067±.032); tr(Ĥ) ≤ 0 in up to 11/20 seeds |
| fixed (oracle) projection | supported as diagnostic only | +.09 / +.19 / +.43 over oracle-trainable; beats dMAVE |
| lower learning rate / penalty on W_v | suggestive, 5 seeds | +.40±.14 (oracle init), +.26±.10 (dMAVE init) at p = 100 (scratch; not in round-2 outputs) |
| stronger warm start (whitened SAVE without LW shrinkage) | untested | that SAVE alone gives .877/.719 at p = 50/100 (scratch) vs the logged .464/.114 for the current init |
| freeze W_v at a data-driven estimate (dMAVE/SAVE), train ψ only | untested | capped by that estimate's subspace quality |
| rank-1 W net under oracle_control | untested | removes the free W_v column |
| skip b̂ when ρ = p0 | untested, cheap | removes the oracle_control p = 20 outliers (§3.1) |
| larger n | untested | n = 1000 throughout |

## 5. Open issues and next steps

1. Run the untested data-driven remedies in §4.3 at p = 50/100 with 20 seeds: whitened
   SAVE init, frozen-estimate W_v + ψ, W_v learning-rate or penalty, rank-1 W net.
   The 5-seed ablation favours dMAVE (seeds 1-5: .814 vs .753 over 20).
2. Log the per-epoch W_v α/β content (currently only init and selected epoch) and the
   selected σ/λ of sasaki_rbf.
3. Replace the w_score_mse < 1 "learned" gate. Its scale differs by reference, and
   w_score_mse ≥ 1 does not imply alpha is missing (two p = 50 fits have w_mse 1.01 with
   alpha .83-.85).
4. Report beta_cos2 alongside alpha_cos2 for every pointwise original_ism result at
   p ≥ 30. Its p ≥ 50 "advantage" over Baptista, residualization and ref_sasaki_nn is the β
   artifact and should not be presented as a gain in α recovery. Caveat: for the ATT the
   β-aligned index is not an artifact. At γ = 3, p = 50/100, under b ≠ 0 references,
   original_ism has lower |AIPW ATT error| than Baptista by −.18 to −.42 (z −4.0 to −4.8,
   except gaussian p = 50, z −1.6), because βᵀV is the propensity direction (§3.6).
5. For the paper: the robust reference-correction result is residualized > Baptista at
   p ≤ 30 under misspecified references at γ = 3 (+.016 to +.048). In ATT terms,
   residualized − Baptista |AIPW error| is −.11 to −.54 at p ≤ 30 under misspecified
   references (12/12 significant; §3.6). original_ism's pointwise edge in alpha_cos2
   appears only at p = 20 there.
6. h_norm_err of original_ism:matrix is missing in 1-8 fits per cell at p = 100 and is
   heavy-tailed, so its means are not reportable. Use medians or drop them.
7. The n = 2000 arm of the original design has not been run.
